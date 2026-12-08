#pragma once

// Sparse site lists (see README_sparse.md).
//   4pt list   one uniform set: cached propagators keep only these sites, and
//              the 4-point kernel sum runs over them (x and z).
//   2+2 list   offsets d from the 2+2 source, with a weight each, shared by all
//              sources: P234 of the source w is summed over (w + d) mod L
//              (shift_list).
// A list holds any number (at least one) of distinct sites (offsets: distinct
// mod L).

#include <mpi.h>

#include <cstddef>
#include <string>
#include <vector>

#include "hlbl/lattice.hpp"
#include "hlbl/mdarray.hpp"
#include "hlbl/vec4.hpp"

namespace hlbl {

struct SiteList {
  std::vector<int> site;       // global index ((t*LX+x)*LY+y)*LZ+z, file order
                               // (2+2 offsets: of d mod L)
  std::vector<double> weight;  // 2+2 lists only; empty for the 4pt list
};

// Global index <-> global coordinates (t slowest, z fastest).
int global_index(const Vec4& g, const Vec4& global);
Vec4 global_coord(int index, const Vec4& global);

// Checks the sites (in [0, V), distinct, at least one) and that weight is
// empty or has one entry per site. `what` names the list in errors.
SiteList make_site_list(std::vector<int> site, std::vector<double> weight,
                        const Vec4& global, const std::string& what);

// Reads one entry per line, separated by blanks or commas; '#' starts a
// comment. The 4pt list: sites "t x y z" in [0, L). A 2+2 list (offsets):
// "dt dx dy dz weight", each offset component in [-L, L), taken mod L.
SiteList read_site_list(const std::string& path, const Vec4& global, bool offsets);

// read_site_list on rank 0 of `comm`, broadcast: every rank gets the list or
// throws the same error. A throw on one rank alone would hang a solver run
// (~Solver ends tmLQCD with a barrier the other ranks never reach).
SiteList bcast_site_list(const std::string& path, const Vec4& global, bool offsets,
                         MPI_Comm comm);

// The 2+2 list of the source w: the sites (w + d) mod L of the offsets d,
// with their weights.
SiteList shift_list(const SiteList& offsets, const Vec4& w, const Vec4& global);

// The sites of `list` on the process at proc_coords: local indices in
// ascending order, and the global coordinates of each row.
struct OwnRows {
  std::vector<int> index;  // local index ((t*LX+x)*LY+y)*LZ+z
  std::vector<int> coord;  // 4 per row: global t, x, y, z
};
OwnRows own_rows(const SiteList& list, const Vec4& procs, const Vec4& local,
                 const Vec4& proc_coords);

// Sites of `list` per process, indexed by the process coordinates in
// row-major order (t slowest), which is the Cartesian rank order.
std::vector<int> rows_per_rank(const SiteList& list, const Vec4& procs,
                               const Vec4& local);

// How the listed rows of a field move so that every rank holds an even share
// (2+2 lists). The list, sorted by owner rank (stable: file order within an
// owner), is cut into P sections of floor(N/P) or ceil(N/P) sites; rank r
// receives section r. `rank` is the row-major rank of the process.
struct RowPlan {
  std::vector<int> send_count;   // [P] own rows sent to each rank
  std::vector<int> recv_count;   // [P] rows received from each rank
  std::vector<int> send_index;   // local index of each own listed site, in send order
  std::vector<double> send_weight;  // its weight (empty for a list without weights)
  std::vector<int> recv_coord;   // 4 per received row: global t, x, y, z
};
RowPlan plan_rows(const SiteList& list, const Vec4& procs, const Vec4& local, int rank);

// The listed rows of Pi for a 2+2 list, weighted and spread evenly over the
// ranks. The buffers are allocated once, for lists of n_sites sites.
class SparsePi {
 public:
  SparsePi(const Lattice& lattice, std::size_t n_sites);

  // From the full Pi (device, 16 doubles per local site): row j of this rank
  // = weight * Pi at site j of its section of `list` (plan_rows). Returns the
  // number of rows. Collective; MPI_Alltoallv on device pointers (no MPI on
  // one rank).
  std::size_t fill(const double* d_pi, const SiteList& list);
  const double* rows() const { return d_rows_.get(); }    // 16 per row
  const int* coords() const { return d_coords_.get(); }   // 4 per row: global t, x, y, z

 private:
  const Lattice& lattice_;
  std::size_t n_;  // sites of a list
  DeviceBuffer<int> d_send_index_, d_coords_;
  DeviceBuffer<double> d_send_weight_, d_send_rows_, d_rows_;
};

}  // namespace hlbl
