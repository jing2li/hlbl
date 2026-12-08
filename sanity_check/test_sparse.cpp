// Sparse site lists on one rank: reader and checks, broadcast, own rows per
// process grid, rows per rank, and the redistribution plan of 2+2 lists
// (plan_rows) on simulated process grids. Optional argument: a directory written by
// scripts/mock_sparse_sites.py from sanity_check/multi_chain.input with
// --f4 16 --f2 16; its lists must pass the reader.

#include "hlbl/sparse.hpp"

#include <mpi.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

#include "check.hpp"

using namespace hlbl;

namespace {

std::string write_file(const std::string& name, const std::string& text) {
  std::string const path =
      (std::filesystem::temp_directory_path() / ("hlbl_test_sparse_" + name)).string();
  std::ofstream(path) << text;
  return path;
}

// The error message of f(), or "" if it does not throw.
template <typename F>
std::string error_of(F f) {
  try {
    f();
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}

bool contains(const std::string& s, const std::string& part) {
  return s.find(part) != std::string::npos;
}

// n distinct random sites of a lattice of `volume` sites
std::vector<int> random_sites(int volume, int n, unsigned seed) {
  std::vector<int> all(volume);
  std::iota(all.begin(), all.end(), 0);
  std::shuffle(all.begin(), all.end(), std::mt19937(seed));
  all.resize(n);
  return all;
}

// Every site of `list` is on exactly one process, at the local index of its
// coordinates; rows are ascending; counts match rows_per_rank.
void check_own_rows(const SiteList& list, const Vec4& procs, const Vec4& local) {
  Vec4 global;
  for (int k = 0; k < 4; ++k) global[k] = procs[k] * local[k];
  std::vector<int> const count = rows_per_rank(list, procs, local);
  std::vector<int> seen;
  int rank = 0;
  for (int pt = 0; pt < procs[0]; ++pt)
    for (int px = 0; px < procs[1]; ++px)
      for (int py = 0; py < procs[2]; ++py)
        for (int pz = 0; pz < procs[3]; ++pz, ++rank) {
          Vec4 const pc{pt, px, py, pz};
          OwnRows const own = own_rows(list, procs, local, pc);
          HLBL_CHECK(own.coord.size() == 4 * own.index.size());
          HLBL_CHECK(static_cast<int>(own.index.size()) == count[rank]);
          HLBL_CHECK(std::is_sorted(own.index.begin(), own.index.end()));
          for (std::size_t i = 0; i < own.index.size(); ++i) {
            Vec4 g{own.coord[4 * i], own.coord[4 * i + 1], own.coord[4 * i + 2],
                   own.coord[4 * i + 3]};
            for (int k = 0; k < 4; ++k) HLBL_CHECK(g[k] / local[k] == pc[k]);
            int const index = (((g[0] % local[0]) * local[1] + g[1] % local[1]) * local[2] +
                               g[2] % local[2]) * local[3] + g[3] % local[3];
            HLBL_CHECK(own.index[i] == index);
            seen.push_back(global_index(g, global));
          }
        }
  std::vector<int> sites = list.site;
  std::sort(sites.begin(), sites.end());
  std::sort(seen.begin(), seen.end());
  HLBL_CHECK(seen == sites);
}

// MPI_Alltoallv of the plans of all ranks, simulated: rank a receives from
// o = 0..P-1 in turn o's rows for a, in o's send order; a row is (global
// site, weight). Every received row must be the site recv_coord names, with
// its weight; every site arrives once; sections are floor/ceil(N/P). With
// `no_moves`, every rank keeps its own rows.
void check_plan(const SiteList& list, const Vec4& procs, const Vec4& local, bool no_moves) {
  Vec4 global;
  for (int k = 0; k < 4; ++k) global[k] = procs[k] * local[k];
  int const n_ranks = procs[0] * procs[1] * procs[2] * procs[3];
  int const n = static_cast<int>(list.site.size());
  std::map<int, double> weight;
  for (int i = 0; i < n; ++i) weight[list.site[i]] = list.weight[i];
  std::vector<RowPlan> plan;
  std::vector<Vec4> pc;  // process coordinates of rank r, row-major
  for (int r = 0; r < n_ranks; ++r) {
    plan.push_back(plan_rows(list, procs, local, r));
    pc.push_back({r / (procs[1] * procs[2] * procs[3]), r / (procs[2] * procs[3]) % procs[1],
                  r / procs[3] % procs[2], r % procs[3]});
  }
  std::vector<int> seen;
  for (int a = 0; a < n_ranks; ++a) {
    std::vector<std::pair<int, double>> received;
    for (int o = 0; o < n_ranks; ++o) {
      HLBL_CHECK(plan[o].send_count[a] == plan[a].recv_count[o]);
      if (no_moves && o != a) HLBL_CHECK(plan[a].recv_count[o] == 0);
      int const first = std::accumulate(plan[o].send_count.begin(), plan[o].send_count.begin() + a, 0);
      for (int j = first; j < first + plan[o].send_count[a]; ++j) {
        int const li = plan[o].send_index[j];
        Vec4 const lc{li / (local[1] * local[2] * local[3]), li / (local[2] * local[3]) % local[1],
                      li / local[3] % local[2], li % local[3]};
        Vec4 g;
        for (int k = 0; k < 4; ++k) g[k] = pc[o][k] * local[k] + lc[k];
        received.emplace_back(global_index(g, global), plan[o].send_weight[j]);
      }
    }
    std::size_t const section = n / n_ranks + (a < n % n_ranks ? 1 : 0);
    HLBL_CHECK(received.size() == section && plan[a].recv_coord.size() == 4 * section);
    for (std::size_t j = 0; j < section; ++j) {
      Vec4 const g{plan[a].recv_coord[4 * j], plan[a].recv_coord[4 * j + 1],
                   plan[a].recv_coord[4 * j + 2], plan[a].recv_coord[4 * j + 3]};
      HLBL_CHECK(received[j].first == global_index(g, global));
      HLBL_CHECK(received[j].second == weight[received[j].first]);
      seen.push_back(received[j].first);
    }
  }
  std::vector<int> sites = list.site;
  std::sort(sites.begin(), sites.end());
  std::sort(seen.begin(), seen.end());
  HLBL_CHECK(seen == sites);
}

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int size = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  HLBL_CHECK(size == 1);  // single-rank test

  // ---- index <-> coordinates
  Vec4 const g8{8, 4, 4, 4};
  HLBL_CHECK(global_index({1, 2, 3, 0}, g8) == ((1 * 4 + 2) * 4 + 3) * 4);
  for (int i : {0, 1, 77, 511}) HLBL_CHECK(global_index(global_coord(i, g8), g8) == i);

  // ---- make_site_list checks (lattice 4x2x2x2 = 32 sites); any number of
  //      sites, at least one
  Vec4 const g4{4, 2, 2, 2};
  std::vector<int> good{0, 3, 5, 9, 12, 17, 22, 31};
  HLBL_CHECK(make_site_list(good, {}, g4, "list").site == good);
  HLBL_CHECK(make_site_list({0, 1, 2}, {}, g4, "list").site.size() == 3u);
  HLBL_CHECK(contains(error_of([&] { make_site_list({}, {}, g4, "list"); }), "list: no sites"));
  std::vector<int> twice = good;
  twice[1] = 0;
  HLBL_CHECK(contains(error_of([&] { make_site_list(twice, {}, g4, "list"); }),
                      "site (0,0,0,0) listed twice"));
  std::vector<int> outside = good;
  outside[7] = 32;
  HLBL_CHECK(contains(error_of([&] { make_site_list(outside, {}, g4, "list"); }),
                      "out of range"));
  HLBL_CHECK(contains(error_of([&] { make_site_list(good, {1.0}, g4, "list"); }),
                      "not one weight per site"));

  // ---- read_site_list: comments, blank lines, commas; then each error
  std::string const sites4 =
      "# t x y z\n0 0 0 0\n0,1,1,1\n\n1 0 1 0   # comment\n1 1 0 1\n"
      "2 0 0 1\n2 1 1 0\n3 0 1 1\n3 1 0 0\n";
  std::string const path4 = write_file("good4", sites4);
  SiteList const list4 = read_site_list(path4, g4, false);
  HLBL_CHECK(list4.site.size() == 8u && list4.weight.empty());
  HLBL_CHECK(list4.site[1] == global_index({0, 1, 1, 1}, g4));

  auto read_error = [&](const std::string& name, const std::string& text, bool weight) {
    std::string const path = write_file(name, text);
    return std::make_pair(path, error_of([&] { read_site_list(path, g4, weight); }));
  };
  {
    auto [path, e] = read_error("columns", "0 0 0 0\n0 0 1\n", false);
    HLBL_CHECK(contains(e, path + ":2: expected 't x y z'"));
  }
  {
    auto [path, e] = read_error("integer", "0 0 0 x\n", false);
    HLBL_CHECK(contains(e, path + ":1: not an integer: 'x'"));
  }
  {
    auto [path, e] = read_error("outside", "\n4 0 0 0\n", false);
    HLBL_CHECK(contains(e, path + ":2: site (4,0,0,0) outside the lattice"));
  }
  {
    auto [path, e] = read_error("empty", "# no sites\n\n", false);
    HLBL_CHECK(contains(e, path + ": no sites"));
  }
  HLBL_CHECK(read_site_list(write_file("three", "0 0 0 0\n1 1 1 1\n2 0 1 0\n"), g4, false)
                 .site.size() == 3u);  // 3 does not divide the volume 32
  HLBL_CHECK(contains(error_of([] { read_site_list("/nonexistent/sites.txt", {4, 2, 2, 2}, false); }),
                      "cannot read site file /nonexistent/sites.txt"));

  // 2+2 list: offsets with weights; components in [-L, L), taken mod L
  std::string sites4w;
  for (std::size_t i = 0; i < list4.site.size(); ++i) {
    Vec4 const g = global_coord(list4.site[i], g4);
    sites4w += std::to_string(g[0]) + " " + std::to_string(g[1]) + " " + std::to_string(g[2]) +
               " " + std::to_string(g[3]) + " " + std::to_string(0.5 * (i + 1)) + "\n";
  }
  SiteList const list4w = read_site_list(write_file("good4w", sites4w), g4, true);
  HLBL_CHECK(list4w.site == list4.site && list4w.weight.size() == 8u);
  HLBL_CHECK(list4w.weight[0] == 0.5 && list4w.weight[7] == 4.0);
  {
    auto [path, e] = read_error("weight", "0 0 0 0 1e\n", true);
    HLBL_CHECK(contains(e, path + ":1: not a number: '1e'"));
  }
  {
    auto [path, e] = read_error("noweight", "0 0 0 0\n", true);
    HLBL_CHECK(contains(e, path + ":1: expected 'dt dx dy dz weight'"));
  }
  {
    auto [path, e] = read_error("range", "-5 0 0 0 1\n", true);
    HLBL_CHECK(contains(e, path + ":1: offset (-5,0,0,0) outside [-L, L)"));
  }
  {
    auto [path, e] = read_error("wrap", "-1 0 0 0 1\n3 0 0 0 1\n", true);  // -1 = 3 mod 4
    HLBL_CHECK(contains(e, "site (3,0,0,0) listed twice"));
  }
  {
    // negative offsets wrap; shift_list gives the sites (w + d) mod L
    std::string text = "-1 0 0 0 0.5\n0 -1 -1 -1 1.5\n";
    for (int i = 2; i < 8; ++i) text += std::to_string(i % 4) + " 1 " + std::to_string(i / 4) + " 0 1\n";
    SiteList const off = read_site_list(write_file("offsets", text), g4, true);
    HLBL_CHECK(global_coord(off.site[0], g4) == (Vec4{3, 0, 0, 0}));
    HLBL_CHECK(global_coord(off.site[1], g4) == (Vec4{0, 1, 1, 1}));
    SiteList const at = shift_list(off, {1, 1, 0, 1}, g4);
    HLBL_CHECK(at.weight == off.weight && at.site.size() == 8u);
    HLBL_CHECK(global_coord(at.site[0], g4) == (Vec4{0, 1, 0, 1}));
    HLBL_CHECK(global_coord(at.site[1], g4) == (Vec4{1, 0, 1, 0}));
  }

  // ---- bcast_site_list: the list, or the reader's error
  SiteList const b = bcast_site_list(path4, g4, false, MPI_COMM_WORLD);
  HLBL_CHECK(b.site == list4.site);
  std::string const bad_path = write_file("bcast_bad", "0 0 0\n");
  HLBL_CHECK(contains(error_of([&] { bcast_site_list(bad_path, g4, false, MPI_COMM_WORLD); }),
                      bad_path + ":1: expected 't x y z'"));

  // ---- own rows and rows per rank: random and regular lists on 8x4x4x4
  int const v8 = 8 * 4 * 4 * 4;
  SiteList const random_list = make_site_list(random_sites(v8, 99, 1), {}, g8, "random");
  for (Vec4 procs : {Vec4{1, 1, 1, 1}, Vec4{2, 1, 1, 1}, Vec4{2, 2, 1, 1}, Vec4{2, 2, 2, 1}}) {
    Vec4 const local{8 / procs[0], 4 / procs[1], 4 / procs[2], 4 / procs[3]};
    check_own_rows(random_list, procs, local);
  }
  // all-even sites, F=16: every rank of an even-extent grid holds N/P
  std::vector<int> even;
  for (int i = 0; i < v8; ++i) {
    Vec4 const g = global_coord(i, g8);
    if (g[0] % 2 == 0 && g[1] % 2 == 0 && g[2] % 2 == 0 && g[3] % 2 == 0) even.push_back(i);
  }
  SiteList const regular = make_site_list(even, {}, g8, "regular");
  std::vector<int> const per_rank = rows_per_rank(regular, {2, 2, 1, 1}, {4, 2, 4, 4});
  HLBL_CHECK(per_rank.size() == 4u);
  for (int n : per_rank) HLBL_CHECK(n == 32 / 4);
  check_own_rows(regular, {2, 2, 1, 1}, {4, 2, 4, 4});

  // ---- plan_rows: weighted random, peaked (the first sites in global order,
  //      on few ranks) and regular lists on 1, 2, 4 and 8 processes
  {
    auto weights = [](const std::vector<int>& sites) {
      std::vector<double> w;
      for (int s : sites) w.push_back(1.0 + (s % 7) / 8.0);
      return w;
    };
    std::vector<int> first(v8 / 4);
    std::iota(first.begin(), first.end(), 0);
    std::vector<int> const rnd = random_sites(v8, v8 / 4, 2);
    SiteList const lists[] = {make_site_list(rnd, weights(rnd), g8, "random"),
                              make_site_list(first, weights(first), g8, "peaked")};
    for (Vec4 procs : {Vec4{1, 1, 1, 1}, Vec4{2, 1, 1, 1}, Vec4{2, 2, 1, 1}, Vec4{2, 2, 2, 1}}) {
      Vec4 const local{8 / procs[0], 4 / procs[1], 4 / procs[2], 4 / procs[3]};
      for (const SiteList& list : lists) check_plan(list, procs, local, procs == Vec4{1, 1, 1, 1});
    }
    // all-even sites: every rank of an even-extent grid owns exactly its section
    check_plan(make_site_list(even, weights(even), g8, "regular"), {2, 2, 1, 1}, {4, 2, 4, 4},
               true);
  }

  // ---- the mock lists on 6^4 (--f4 16: each site with probability 1/16,
  //      about 81; --f2 16: 81 offsets)
  if (argc > 1) {
    std::string const dir = argv[1];
    Vec4 const g6{6, 6, 6, 6};
    std::size_t const n4 = read_site_list(dir + "/sites_4pt.txt", g6, false).site.size();
    HLBL_CHECK(n4 > 0 && n4 < 6u * 6 * 6 * 6 / 4);
    SiteList const off = read_site_list(dir + "/sites_2p2.txt", g6, true);
    HLBL_CHECK(off.site.size() == 81u && off.weight.size() == 81u);
  }

  std::printf("test_sparse: all checks passed\n");
  MPI_Finalize();
  return 0;
}
