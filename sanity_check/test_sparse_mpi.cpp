// The sparse lists on 4 ranks, one GPU each (ctest -L mpi, inside an
// allocation): procs 2,2,1,1 on the 8x4x4x4 lattice of test_contract_random.
// Random fields do not depend on the process grid, so the full kernel sum is
// that test's stored value.
// - 4pt list: sparse blocks give the full kernel sum of masked blocks, also
//   for a list that some ranks own no site of.
// - 2+2 lists: their Pi rows move between ranks (MPI_Alltoallv on device
//   pointers). A list and its complement add up to the full P234, and a
//   weighted list gives what one rank alone gives.

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#include "check.hpp"
#include "hlbl/contract.hpp"
#include "hlbl/lattice.hpp"
#include "hlbl/mdarray.hpp"
#include "hlbl/provider.hpp"
#include "hlbl/sparse.hpp"
#include "sparse_check.hpp"

using namespace hlbl;

namespace {

bool near(double x, double ref) {
  return std::fabs(x - ref) <= 1e-10 * std::max(1.0, std::fabs(ref));
}

std::vector<double> random_propagator(const Lattice& lat, uint64_t seed) {
  std::vector<double> buf(block_length(lat));
  fill_random_block(lat, seed, buf.data());
  return buf;
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int size = 0, rank = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  HLBL_CHECK(size == 4);

  // one GPU per rank, by node-local rank, before KQED allocates on the device
  MPI_Comm node = MPI_COMM_NULL;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
  int local_rank = 0, devices = 0;
  MPI_Comm_rank(node, &local_rank);
  MPI_Comm_free(&node);
  check_cuda(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
  check_cuda(cudaSetDevice(local_rank % devices), "cudaSetDevice");

  Lattice lat(MPI_COMM_WORLD, Vec4{2, 2, 1, 1}, Vec4{4, 2, 4, 4});
  QED_kernel_temps kqed_t;
  HLBL_CHECK(initialise(&kqed_t) == 0);

  auto const h_src = random_propagator(lat, 1);
  auto const h_y = random_propagator(lat, 2);
  DeviceBuffer<double> d_src(h_src.size()), d_y(h_y.size());
  Vec4 const gsx{0, 0, 0, 0}, yv{1, 1, 1, 1};
  Contractor full(lat, kqed_t);
  auto full_sum = [&](const std::vector<double>& s, const std::vector<double>& y) {
    d_src.copy_from_host(s.data(), s.size());
    d_y.copy_from_host(y.data(), y.size());
    return full.kernel_sum(d_src.get(), d_y.get(), gsx, yv, 1.0);
  };

  // test_contract_random's stored values
  const double golden[2] = {6.1108971307943145e+00, -4.9351727205043510e+00};
  auto const ks = full_sum(h_src, h_y);
  for (int f = 0; f < 2; ++f) HLBL_CHECK(near(ks[f], golden[f]));

  // all sites (in random order), 64 random sites (uneven per rank), and the
  // sites with t < 4 (none on the ranks with process coordinate t = 1)
  int const volume = 8 * 4 * 4 * 4;
  std::vector<int> all(volume);
  std::iota(all.begin(), all.end(), 0);
  std::shuffle(all.begin(), all.end(), std::mt19937(5));
  SiteList const identity = make_site_list(all, {}, lat.global(), "identity");
  auto const ks1 = sparse_kernel_sum(lat, kqed_t, identity, h_src, h_y, gsx, yv, 1.0);
  for (int f = 0; f < 2; ++f) HLBL_CHECK(near(ks1[f], golden[f]));

  std::vector<int> early;
  for (int i = 0; i < volume; ++i) {
    if (global_coord(i, lat.global())[0] < 4) early.push_back(i);
  }
  SiteList const random = make_site_list(std::vector<int>(all.begin(), all.begin() + 77), {},
                                         lat.global(), "random");
  SiteList const half = make_site_list(early, {}, lat.global(), "t < 4");
  std::vector<int> const rows = rows_per_rank(half, lat.procs(), lat.local());
  HLBL_CHECK(*std::min_element(rows.begin(), rows.end()) == 0);
  for (const SiteList* list : {&random, &half}) {
    auto const sparse = sparse_kernel_sum(lat, kqed_t, *list, h_src, h_y, gsx, yv, 1.0);
    auto const ref = full_sum(masked(h_src, lat, *list), masked(h_y, lat, *list));
    for (int f = 0; f < 2; ++f) {
      if (rank == 0 && !near(sparse[f], ref[f])) {
        std::fprintf(stderr, "list of %zu sites, flavor %d: sparse %.17g, masked full %.17g\n",
                     list->site.size(), f, sparse[f], ref[f]);
      }
      HLBL_CHECK(near(sparse[f], ref[f]));
    }
  }

  // ---- 2+2: t < 4 (some ranks own none of it, so rows must move) and t >= 4,
  //      weight 1, against the full P234; P1 is always the full one
  Vec4 const w{1, 2, 3, 0};
  std::vector<Vec4> const targets{{3, 1, 1, 1}, {0, 3, 1, 2}};
  d_src.copy_from_host(h_src.data(), h_src.size());
  Pieces2p2 const p_full = full.pieces_2p2(d_src.get(), w, targets, 1.0);
  std::vector<int> late;
  for (int i = 0; i < volume; ++i) {
    if (global_coord(i, lat.global())[0] >= 4) late.push_back(i);
  }
  std::vector<double> const ones(volume / 2, 1.0);
  Contractor sparse(lat, kqed_t);
  sparse.set_sparse_2p2(early.size());
  SiteList const early_list = make_site_list(early, ones, lat.global(), "t < 4");
  SiteList const late_list = make_site_list(late, ones, lat.global(), "t >= 4");
  Pieces2p2 const p_early = sparse.pieces_2p2(d_src.get(), w, targets, 1.0, &early_list);
  Pieces2p2 const p_late = sparse.pieces_2p2(d_src.get(), w, targets, 1.0, &late_list);
  for (std::size_t i = 0; i < p_full.p234.size(); ++i) {
    HLBL_CHECK(near(p_early.p234[i] + p_late.p234[i], p_full.p234[i]));
  }
  for (std::size_t i = 0; i < p_full.p1.size(); ++i) HLBL_CHECK(near(p_early.p1[i], p_full.p1[i]));

  // ---- 2+2, weighted t < 4 list in shuffled order: as on one rank (rank 0
  //      alone, on MPI_COMM_SELF, with no exchange)
  std::vector<int> shuffled = early;
  std::shuffle(shuffled.begin(), shuffled.end(), std::mt19937(9));
  std::vector<double> weight;
  for (int i : shuffled) weight.push_back(1.0 + (i % 7) / 8.0);
  SiteList const weighted = make_site_list(shuffled, weight, lat.global(), "weighted");
  Pieces2p2 const p_weighted = sparse.pieces_2p2(d_src.get(), w, targets, 1.0, &weighted);
  if (rank == 0) {
    Lattice one(MPI_COMM_SELF, Vec4{1, 1, 1, 1}, lat.global());
    Contractor c1(one, kqed_t);
    c1.set_sparse_2p2(early.size());
    auto const h1 = random_propagator(one, 1);
    DeviceBuffer<double> d1(h1.size());
    d1.copy_from_host(h1.data(), h1.size());
    Pieces2p2 const p1 = c1.pieces_2p2(d1.get(), w, targets, 1.0, &weighted);
    for (std::size_t i = 0; i < p1.p234.size(); ++i) {
      HLBL_CHECK(near(p_weighted.p234[i], p1.p234[i]));
    }
  }

  free_QED_temps(&kqed_t);
  if (rank == 0) std::printf("test_sparse_mpi: all checks passed\n");
  MPI_Finalize();
  return 0;
}
