// Regression test, not a physics test: the Contractor on random fields (one
// rank) gives a finite result that matches a stored value, for the kernel sum
// and the 2+2 pieces; plus the index structure of P1 and P234, and the kernel
// sum on sparse blocks (a 4pt list) against the full one on masked blocks.

#include "hlbl/contract.hpp"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#include "check.hpp"
#include "sparse_check.hpp"
#include "hlbl/lattice.hpp"
#include "hlbl/mdarray.hpp"
#include "hlbl/provider.hpp"
#include "hlbl/sparse.hpp"

using namespace hlbl;

namespace {

std::vector<double> random_propagator(const Lattice& lat, uint64_t seed) {
  std::vector<double> buf(block_length(lat));
  fill_random_block(lat, seed, buf.data());
  return buf;
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int size = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  HLBL_CHECK(size == 1);  // single-rank test; see file header

  Lattice lat(MPI_COMM_WORLD, Vec4{1, 1, 1, 1}, Vec4{8, 4, 4, 4});

  QED_kernel_temps kqed_t;
  HLBL_CHECK(initialise(&kqed_t) == 0);

  auto h_src = random_propagator(lat, 1);
  auto h_y = random_propagator(lat, 2);
  DeviceBuffer<double> d_src(h_src.size()), d_y(h_y.size());
  d_src.copy_from_host(h_src.data(), h_src.size());
  d_y.copy_from_host(h_y.data(), h_y.size());

  Contractor contractor(lat, kqed_t);
  Vec4 gsx{0, 0, 0, 0};
  Vec4 yv{1, 1, 1, 1};
  auto result = contractor.kernel_sum(d_src.get(), d_y.get(), gsx, yv, 1.0);

  for (double v : result) HLBL_CHECK(std::isfinite(v));

  // Stored values, from the kernels of b677727 (before: 6.5973514693254831,
  // -6.9614442514884631). The tolerance allows for the order of the atomicAdd
  // sums changing from run to run.
  const double golden[2] = {6.1108971307943145e+00, -4.9351727205043510e+00};
  for (int f = 0; f < 2; ++f) {
    double rel =
        std::fabs(result[f] - golden[f]) / std::max(1.0, std::fabs(golden[f]));
    if (rel > 1e-10) {
      std::fprintf(stderr, "flavor %d: got %.17g, golden %.17g (rel diff %.3e)\n",
                   f, result[f], golden[f], rel);
    }
    HLBL_CHECK(rel <= 1e-10);
  }

  // 4pt lists: all sites in random order (= the full sum), the even sites, and
  // 64 random sites; sparse blocks against masked full blocks
  {
    auto near = [](double x, double ref) {
      return std::fabs(x - ref) <= 1e-10 * std::max(1.0, std::fabs(ref));
    };
    int const volume = static_cast<int>(lat.volume());
    std::vector<int> all(volume);
    std::iota(all.begin(), all.end(), 0);
    std::shuffle(all.begin(), all.end(), std::mt19937(7));
    SiteList const identity = make_site_list(all, {}, lat.global(), "identity");
    auto const ks1 = sparse_kernel_sum(lat, kqed_t, identity, h_src, h_y, gsx, yv, 1.0);
    for (int f = 0; f < 2; ++f) HLBL_CHECK(near(ks1[f], golden[f]));

    std::vector<int> even;
    for (int i = 0; i < volume; ++i) {
      Vec4 const g = global_coord(i, lat.global());
      if ((g[0] + g[1] + g[2] + g[3]) % 2 == 0) even.push_back(i);
    }
    std::vector<int> random(all.begin(), all.begin() + 77);  // 77 does not divide the volume
    for (const SiteList& list : {make_site_list(even, {}, lat.global(), "even"),
                                 make_site_list(random, {}, lat.global(), "random")}) {
      auto const sparse = sparse_kernel_sum(lat, kqed_t, list, h_src, h_y, gsx, yv, 1.0);
      auto const m_src = masked(h_src, lat, list), m_y = masked(h_y, lat, list);
      d_src.copy_from_host(m_src.data(), m_src.size());
      d_y.copy_from_host(m_y.data(), m_y.size());
      auto const full = contractor.kernel_sum(d_src.get(), d_y.get(), gsx, yv, 1.0);
      for (int f = 0; f < 2; ++f) {
        if (!near(sparse[f], full[f])) {
          std::fprintf(stderr, "4pt list (%zu sites), flavor %d: sparse %.17g, masked full %.17g\n",
                       list.site.size(), f, sparse[f], full[f]);
        }
        HLBL_CHECK(near(sparse[f], full[f]));
        HLBL_CHECK(std::fabs(full[f]) > 1e-3 * std::fabs(golden[f]));  // not trivially 0
      }
    }
  }

  // 2+2 pieces on 6^4: 1296 sites, not a multiple of the 256 threads of a
  // P2/P3/P4 block, as the kernel_p21 fix needs
  {
    Lattice lat6(MPI_COMM_WORLD, Vec4{1, 1, 1, 1}, Vec4{6, 6, 6, 6});
    Contractor c6(lat6, kqed_t);
    auto h_w = random_propagator(lat6, 3);
    DeviceBuffer<double> d_w(h_w.size());
    d_w.copy_from_host(h_w.data(), h_w.size());
    int const lmax = 6;
    Vec4 const w{1, 2, 3, 4}, a{3, 3, 3, 3}, b{0, 5, 1, 2};
    Pieces2p2 const ab = c6.pieces_2p2(d_w.get(), w, {a, b}, 1.0);
    HLBL_CHECK(ab.p1.size() == 64u * lmax && ab.p234.size() == 2u * kGeom2p2 * 64);
    double sum_p1 = 0, sum_p23 = 0, sum_p4 = 0;
    for (double v : ab.p1) {
      HLBL_CHECK(std::isfinite(v));
      sum_p1 += v;
    }
    for (std::size_t i = 0; i < ab.p234.size(); ++i) {
      HLBL_CHECK(std::isfinite(ab.p234[i]));
      // P2_0, P2_1, P3 or P4_0, P4_1
      (i / 64 % kGeom2p2 < 3 ? sum_p23 : sum_p4) += ab.p234[i];
    }

    auto near = [](double x, double ref) {
      return std::fabs(x - ref) <= 1e-10 * std::max(1.0, std::fabs(ref));
    };
    // sum_zeta P1[rho][sigma][nu][zeta] is Pi_{sigma nu} summed over all
    // sites, whatever rho the sites were binned along
    for (int sn = 0; sn < 16; ++sn) {
      double total[4] = {0, 0, 0, 0};
      for (int rho = 0; rho < 4; ++rho) {
        for (int z = 0; z < lmax; ++z) total[rho] += ab.p1[(rho * 16 + sn) * lmax + z];
      }
      for (int rho = 1; rho < 4; ++rho) HLBL_CHECK(near(total[rho], total[0]));
    }
    // P234[target][geometry][rho][sigma][nu]: only rho < sigma is filled,
    // except P4_1 (geometry 4): rho != sigma
    for (int t = 0; t < 2; ++t) {
      for (int geom = 0; geom < kGeom2p2; ++geom) {
        for (int rho = 0; rho < 4; ++rho) {
          for (int sigma = (geom == 4 ? rho : 0); sigma <= rho; ++sigma) {
            for (int nu = 0; nu < 4; ++nu) {
              HLBL_CHECK(ab.p234[(t * kGeom2p2 + geom) * 64 + rho * 16 + sigma * 4 + nu] == 0.0);
            }
          }
        }
      }
    }
    // a target's row does not depend on the other targets (and the rows are
    // in target order)
    Pieces2p2 const only_b = c6.pieces_2p2(d_w.get(), w, {b}, 1.0);
    for (int i = 0; i < kGeom2p2 * 64; ++i) {
      HLBL_CHECK(near(only_b.p234[i], ab.p234[kGeom2p2 * 64 + i]));
    }
    for (int i = 0; i < 64 * lmax; ++i) HLBL_CHECK(near(only_b.p1[i], ab.p1[i]));

    // 2+2 lists (README_sparse.md): all sites in random order with weight 1
    // give the full P234 and weight 2 twice it; the even and the odd sites
    // add up to it; P1 is the full one in every case
    {
      int const v6 = 6 * 6 * 6 * 6;
      std::vector<int> all(v6), even, odd;
      std::iota(all.begin(), all.end(), 0);
      std::shuffle(all.begin(), all.end(), std::mt19937(11));
      for (int i : all) {
        Vec4 const g = global_coord(i, lat6.global());
        ((g[0] + g[1] + g[2] + g[3]) % 2 == 0 ? even : odd).push_back(i);
      }
      Contractor c1(lat6, kqed_t), c2(lat6, kqed_t);
      c1.set_sparse_2p2(v6);
      c2.set_sparse_2p2(v6 / 2);
      SiteList const ones = make_site_list(all, std::vector<double>(v6, 1.0), lat6.global(), "ones");
      SiteList const twos = make_site_list(all, std::vector<double>(v6, 2.0), lat6.global(), "twos");
      Pieces2p2 const p_one = c1.pieces_2p2(d_w.get(), w, {a, b}, 1.0, &ones);
      Pieces2p2 const p_two = c1.pieces_2p2(d_w.get(), w, {a, b}, 1.0, &twos);
      std::vector<double> const half_ones(v6 / 2, 1.0);
      SiteList const even_list = make_site_list(even, half_ones, lat6.global(), "even");
      SiteList const odd_list = make_site_list(odd, half_ones, lat6.global(), "odd");
      Pieces2p2 const p_even = c2.pieces_2p2(d_w.get(), w, {a, b}, 1.0, &even_list);
      Pieces2p2 const p_odd = c2.pieces_2p2(d_w.get(), w, {a, b}, 1.0, &odd_list);
      for (std::size_t i = 0; i < ab.p234.size(); ++i) {
        HLBL_CHECK(near(p_one.p234[i], ab.p234[i]));
        HLBL_CHECK(near(p_two.p234[i], 2 * ab.p234[i]));
        HLBL_CHECK(near(p_even.p234[i] + p_odd.p234[i], ab.p234[i]));
      }
      for (const Pieces2p2* p : {&p_one, &p_two, &p_even, &p_odd}) {
        for (std::size_t i = 0; i < ab.p1.size(); ++i) HLBL_CHECK(near(p->p1[i], ab.p1[i]));
      }
      bool threw = false;  // a list of another size than set_sparse_2p2's
      try {
        c2.pieces_2p2(d_w.get(), w, {a, b}, 1.0, &ones);
      } catch (const std::runtime_error&) {
        threw = true;
      }
      HLBL_CHECK(threw);
    }

    // stored values from the first run (P4: from the run that added it)
    const double golden_2p2[3] = {1.9010328152022312e+03, -9.3714854604502837e-02,
                                  8.2386837480270175e-02};
    double const got[3] = {sum_p1, sum_p23, sum_p4};
    const char* const name[3] = {"sum P1", "sum P2_0, P2_1, P3", "sum P4_0, P4_1"};
    for (int k = 0; k < 3; ++k) {
      if (!near(got[k], golden_2p2[k])) {
        std::fprintf(stderr, "2+2 %s: got %.17g, golden %.17g\n", name[k], got[k],
                     golden_2p2[k]);
      }
      HLBL_CHECK(near(got[k], golden_2p2[k]));
    }
  }

  free_QED_temps(&kqed_t);
  std::printf("test_contract_random: all checks passed\n");
  MPI_Finalize();
  return 0;
}
