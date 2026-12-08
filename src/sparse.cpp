#include "hlbl/sparse.hpp"

#include <algorithm>
#include <charconv>
#include <climits>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "sparse_kernels.cuh"

namespace hlbl {

namespace {

bool is_separator(char c) { return c == ' ' || c == '\t' || c == ',' || c == '\r'; }

// Splits `line` at blanks and commas into at most `max` tokens. Returns the
// number of tokens, or max + 1 if there are more.
int split(std::string_view line, std::string_view* out, int max) {
  int n = 0;
  std::size_t i = 0;
  while (true) {
    while (i < line.size() && is_separator(line[i])) ++i;
    if (i == line.size()) return n;
    std::size_t j = i;
    while (j < line.size() && !is_separator(line[j])) ++j;
    if (n == max) return max + 1;
    out[n++] = line.substr(i, j - i);
    i = j;
  }
}

template <typename T>
bool parse(std::string_view token, T& value) {
  auto const [end, ec] = std::from_chars(token.data(), token.data() + token.size(), value);
  return ec == std::errc() && end == token.data() + token.size();
}

std::string str(const Vec4& g) {
  return "(" + std::to_string(g[0]) + "," + std::to_string(g[1]) + "," +
         std::to_string(g[2]) + "," + std::to_string(g[3]) + ")";
}

}  // namespace

int global_index(const Vec4& g, const Vec4& global) {
  return ((g[0] * global[1] + g[1]) * global[2] + g[2]) * global[3] + g[3];
}

Vec4 global_coord(int index, const Vec4& global) {
  Vec4 g;
  for (int k = 3; k > 0; --k) {
    g[k] = index % global[k];
    index /= global[k];
  }
  g[0] = index;
  return g;
}

SiteList make_site_list(std::vector<int> site, std::vector<double> weight,
                        const Vec4& global, const std::string& what) {
  long long const volume =
      static_cast<long long>(global[0]) * global[1] * global[2] * global[3];
  if (volume > INT_MAX) throw std::runtime_error(what + ": lattice too large for int site indices");
  if (site.empty()) throw std::runtime_error(what + ": no sites");
  if (!weight.empty() && weight.size() != site.size()) {
    throw std::runtime_error(what + ": not one weight per site");
  }
  std::vector<bool> seen(static_cast<std::size_t>(volume));
  for (int s : site) {
    if (s < 0 || s >= volume) throw std::runtime_error(what + ": site index out of range");
    if (seen[s]) throw std::runtime_error(what + ": site " + str(global_coord(s, global)) + " listed twice");
    seen[s] = true;
  }
  return SiteList{std::move(site), std::move(weight)};
}

SiteList read_site_list(const std::string& path, const Vec4& global, bool offsets) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read site file " + path);
  std::string const text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

  int const columns = offsets ? 5 : 4;
  std::vector<int> site;
  std::vector<double> weight;
  std::string_view rest(text);
  for (int line_no = 1; !rest.empty(); ++line_no) {
    std::size_t const eol = rest.find('\n');
    std::string_view line = rest.substr(0, eol);
    rest = eol == std::string_view::npos ? std::string_view() : rest.substr(eol + 1);
    line = line.substr(0, line.find('#'));

    auto fail = [&](const std::string& msg) {
      throw std::runtime_error(path + ":" + std::to_string(line_no) + ": " + msg);
    };
    std::string_view token[5];
    int const n = split(line, token, columns);
    if (n == 0) continue;
    if (n != columns) fail(offsets ? "expected 'dt dx dy dz weight'" : "expected 't x y z'");
    Vec4 g;
    for (int k = 0; k < 4; ++k) {
      if (!parse(token[k], g[k])) fail("not an integer: '" + std::string(token[k]) + "'");
    }
    for (int k = 0; k < 4; ++k) {
      if (offsets && (g[k] < -global[k] || g[k] >= global[k])) {
        fail("offset " + str(g) + " outside [-L, L)");
      }
      if (!offsets && (g[k] < 0 || g[k] >= global[k])) {
        fail("site " + str(g) + " outside the lattice");
      }
    }
    site.push_back(global_index(mod_pos(g, global), global));
    if (offsets) {
      double w = 0;
      if (!parse(token[4], w)) fail("not a number: '" + std::string(token[4]) + "'");
      weight.push_back(w);
    }
  }
  return make_site_list(std::move(site), std::move(weight), global, path);
}

SiteList bcast_site_list(const std::string& path, const Vec4& global, bool offsets,
                         MPI_Comm comm) {
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  SiteList list;
  std::string error;
  if (rank == 0) {
    try {
      list = read_site_list(path, global, offsets);
    } catch (const std::exception& e) {
      error = e.what();
    }
  }
  // the error message (empty: the file is good), then the list
  int length = static_cast<int>(error.size());
  MPI_Bcast(&length, 1, MPI_INT, 0, comm);
  if (length > 0) {
    error.resize(length);
    MPI_Bcast(error.data(), length, MPI_CHAR, 0, comm);
    throw std::runtime_error(error);
  }
  int n = static_cast<int>(list.site.size());
  MPI_Bcast(&n, 1, MPI_INT, 0, comm);
  list.site.resize(n);
  MPI_Bcast(list.site.data(), n, MPI_INT, 0, comm);
  if (offsets) {
    list.weight.resize(n);
    MPI_Bcast(list.weight.data(), n, MPI_DOUBLE, 0, comm);
  }
  return list;
}

SiteList shift_list(const SiteList& offsets, const Vec4& w, const Vec4& global) {
  SiteList list{{}, offsets.weight};
  list.site.reserve(offsets.site.size());
  for (int d : offsets.site) {
    list.site.push_back(global_index(mod_pos(add(w, global_coord(d, global)), global), global));
  }
  return list;
}

OwnRows own_rows(const SiteList& list, const Vec4& procs, const Vec4& local,
                 const Vec4& proc_coords) {
  Vec4 global;
  for (int k = 0; k < 4; ++k) global[k] = procs[k] * local[k];
  std::vector<std::pair<int, int>> rows;  // (local index, global index)
  for (int s : list.site) {
    Vec4 const g = global_coord(s, global);
    if (g[0] / local[0] != proc_coords[0] || g[1] / local[1] != proc_coords[1] ||
        g[2] / local[2] != proc_coords[2] || g[3] / local[3] != proc_coords[3]) {
      continue;
    }
    int const index = (((g[0] % local[0]) * local[1] + g[1] % local[1]) * local[2] +
                       g[2] % local[2]) * local[3] + g[3] % local[3];
    rows.emplace_back(index, s);
  }
  std::sort(rows.begin(), rows.end());
  OwnRows own;
  own.index.reserve(rows.size());
  own.coord.reserve(4 * rows.size());
  for (const auto& [index, s] : rows) {
    own.index.push_back(index);
    Vec4 const g = global_coord(s, global);
    own.coord.insert(own.coord.end(), g.begin(), g.end());
  }
  return own;
}

std::vector<int> rows_per_rank(const SiteList& list, const Vec4& procs,
                               const Vec4& local) {
  Vec4 global;
  for (int k = 0; k < 4; ++k) global[k] = procs[k] * local[k];
  std::vector<int> count(static_cast<std::size_t>(procs[0]) * procs[1] * procs[2] * procs[3]);
  for (int s : list.site) {
    Vec4 const g = global_coord(s, global);
    int rank = 0;
    for (int k = 0; k < 4; ++k) rank = rank * procs[k] + g[k] / local[k];
    ++count[rank];
  }
  return count;
}

RowPlan plan_rows(const SiteList& list, const Vec4& procs, const Vec4& local, int rank) {
  Vec4 global;
  for (int k = 0; k < 4; ++k) global[k] = procs[k] * local[k];
  int const n_ranks = procs[0] * procs[1] * procs[2] * procs[3];
  int const n = static_cast<int>(list.site.size());

  // 1. owner rank of each site; stable counting sort by owner
  std::vector<int> owner(n), begin(n_ranks + 1, 0);
  for (int i = 0; i < n; ++i) {
    Vec4 const g = global_coord(list.site[i], global);
    int r = 0;
    for (int k = 0; k < 4; ++k) r = r * procs[k] + g[k] / local[k];
    owner[i] = r;
    ++begin[r + 1];
  }
  for (int r = 0; r < n_ranks; ++r) begin[r + 1] += begin[r];
  std::vector<int> sorted(n);  // list positions, by owner
  std::vector<int> next(begin.begin(), begin.end() - 1);
  for (int i = 0; i < n; ++i) sorted[next[owner[i]]++] = i;

  // 2. section a of the sorted list: [first(a), first(a + 1))
  auto first = [&](int a) { return a * (n / n_ranks) + std::min(a, n % n_ranks); };
  auto overlap = [](int a0, int a1, int b0, int b1) {
    return std::max(0, std::min(a1, b1) - std::max(a0, b0));
  };

  // 3. this rank's own sites are the run [begin[rank], begin[rank + 1]) of
  // the sorted list, and its section is [first(rank), first(rank + 1)).
  // MPI_Alltoallv places the rows from rank o at rdispl[o], in o's send order,
  // with o ascending: received row j is sorted entry first(rank) + j.
  RowPlan plan;
  plan.send_count.resize(n_ranks);
  plan.recv_count.resize(n_ranks);
  plan.send_index.reserve(begin[rank + 1] - begin[rank]);
  if (!list.weight.empty()) plan.send_weight.reserve(begin[rank + 1] - begin[rank]);
  plan.recv_coord.reserve(4 * (first(rank + 1) - first(rank)));
  for (int a = 0; a < n_ranks; ++a) {
    plan.send_count[a] = overlap(begin[rank], begin[rank + 1], first(a), first(a + 1));
    plan.recv_count[a] = overlap(first(rank), first(rank + 1), begin[a], begin[a + 1]);
  }
  for (int j = begin[rank]; j < begin[rank + 1]; ++j) {
    Vec4 const g = global_coord(list.site[sorted[j]], global);
    plan.send_index.push_back((((g[0] % local[0]) * local[1] + g[1] % local[1]) * local[2] +
                               g[2] % local[2]) * local[3] + g[3] % local[3]);
    if (!list.weight.empty()) plan.send_weight.push_back(list.weight[sorted[j]]);
  }
  for (int j = first(rank); j < first(rank + 1); ++j) {
    Vec4 const g = global_coord(list.site[sorted[j]], global);
    plan.recv_coord.insert(plan.recv_coord.end(), g.begin(), g.end());
  }
  return plan;
}

SparsePi::SparsePi(const Lattice& lattice, std::size_t n_sites)
    : lattice_(lattice), n_(n_sites) {
  std::size_t const n_ranks = static_cast<std::size_t>(lattice.procs()[0]) * lattice.procs()[1] *
                              lattice.procs()[2] * lattice.procs()[3];
  // plan_rows numbers the ranks row-major in the process coordinates
  const Vec4& pc = lattice.proc_coords();
  const Vec4& procs = lattice.procs();
  if (((pc[0] * procs[1] + pc[1]) * procs[2] + pc[2]) * procs[3] + pc[3] != lattice.cart_rank()) {
    throw std::runtime_error("SparsePi: the Cartesian ranks are not row-major");
  }
  // sent: at most the own sites; received: at most a section. At least one
  // element each, so that MPI never sees a null pointer.
  std::size_t const send = std::max<std::size_t>(std::min(lattice.volume(), n_), 1);
  std::size_t const recv = std::max<std::size_t>((n_ + n_ranks - 1) / n_ranks, 1);
  d_send_index_ = DeviceBuffer<int>(send);
  d_send_weight_ = DeviceBuffer<double>(send);
  d_send_rows_ = DeviceBuffer<double>(16 * send);
  d_rows_ = DeviceBuffer<double>(16 * recv);
  d_coords_ = DeviceBuffer<int>(4 * recv);
}

std::size_t SparsePi::fill(const double* d_pi, const SiteList& list) {
  if (list.site.size() != n_ || list.weight.size() != n_) {
    throw std::runtime_error("SparsePi::fill: a 2+2 list of " + std::to_string(list.site.size()) +
                             " weighted sites, expected " + std::to_string(n_));
  }
  int const n_ranks = static_cast<int>(lattice_.procs()[0] * lattice_.procs()[1] *
                                       lattice_.procs()[2] * lattice_.procs()[3]);
  RowPlan const plan = plan_rows(list, lattice_.procs(), lattice_.local(), lattice_.cart_rank());
  std::size_t const n_send = plan.send_index.size(), n_recv = plan.recv_coord.size() / 4;
  if (n_send > 0) {
    d_send_index_.copy_from_host(plan.send_index.data(), n_send);
    d_send_weight_.copy_from_host(plan.send_weight.data(), n_send);
  }
  if (n_recv > 0) d_coords_.copy_from_host(plan.recv_coord.data(), 4 * n_recv);

  // one rank: the own sites are the section, gather straight into the rows
  double* gathered = n_ranks == 1 ? d_rows_.get() : d_send_rows_.get();
  gather_rows(gathered, d_pi, d_send_index_.get(), d_send_weight_.get(), n_send, 1, 16, 0, 0);
  check_cuda(cudaGetLastError(), "gather_rows");
  check_cuda(cudaDeviceSynchronize(), "gather_rows");  // MPI does not see CUDA streams
  if (n_ranks == 1) return n_recv;

  // counts and displacements in doubles, 16 per row
  std::vector<int> send_count(n_ranks), send_displ(n_ranks), recv_count(n_ranks), recv_displ(n_ranks);
  for (int a = 0, s = 0, r = 0; a < n_ranks; ++a) {
    send_count[a] = 16 * plan.send_count[a];
    recv_count[a] = 16 * plan.recv_count[a];
    send_displ[a] = s;
    recv_displ[a] = r;
    s += send_count[a];
    r += recv_count[a];
  }
  MPI_Alltoallv(d_send_rows_.get(), send_count.data(), send_displ.data(), MPI_DOUBLE,
                d_rows_.get(), recv_count.data(), recv_displ.data(), MPI_DOUBLE,
                lattice_.cart_comm());
  return n_recv;
}

}  // namespace hlbl
