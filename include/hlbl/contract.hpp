#pragma once

// The connected kernel sum of one pair of point sources, using the GPU kernels
// of kernels/cuda_lattice.h (from cvc's hlbl_mII_invert_contract), and the
// 2+2 pieces of one source (kernels/hlbl_kernels, compute_2p2_gpu).

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

#include "cuda_lattice.h"  // vendored: Coord, Geom, Pair, cu_dzu_dzsu, cu_4pt_contraction
#include "hlbl/lattice.hpp"
#include "hlbl/mdarray.hpp"
#include "hlbl/sparse.hpp"
#include "hlbl/vec4.hpp"

namespace hlbl {

// Buffer sizes the kernels expect: dzu[6][12][24], dzsu[4][12][24],
// g_dzu[6][4][12][24], g_dzsu[4][4][12][24].
inline constexpr int kDzuLen = 6 * 12 * 24;
inline constexpr int kDzsuLen = 4 * 12 * 24;
inline constexpr int kGDzuLen = 6 * 4 * 12 * 24;
inline constexpr int kGDzsuLen = 4 * 4 * 12 * 24;
inline constexpr int kKernelN = CUDA_N_QED_KERNEL;  // 1: LLambda0.4 only
inline constexpr int kGeom2p2 = CUDA_N_QED_GEOM;    // 5: P2_0, P2_1, P3, P4_0, P4_1

// The 2+2 pieces of one source w, MPI-summed on every rank:
//   p1   [4][4][4][Lmax]        P1[rho][sigma][nu][zeta]: Pi_{sigma nu}(z)
//                               summed over the sites z with
//                               (z - w)_rho mod L_rho = zeta (0 for zeta >= L_rho)
//   p234 [targets][5][4][4][4]  P2_0, P2_1, P3, P4_0, P4_1 [rho][sigma][nu],
//                               rho < sigma (P4_1: rho != sigma)
// with Lmax the largest global extent.
struct Pieces2p2 {
  std::vector<double> p1;
  std::vector<double> p234;
};

// fwd_src and fwd_y are device propagator blocks (block_length()) of the
// sources x = gsx and y = gsx + yv: full blocks, or after set_sparse_4pt
// sparse blocks from sparsen(). Create one Contractor per run: it keeps its
// work buffers.
class Contractor {
 public:
  Contractor(const Lattice& lattice, QED_kernel_temps kqed_t);

  // Sparse 4pt list (README_sparse.md): from now on kernel_sum takes sparse
  // blocks, which keep this rank's sites of `list` only. Both sums of the
  // kernel sum (z and x) then run over the list. Call it on every rank.
  void set_sparse_4pt(const SiteList& list);
  bool sparse_4pt() const { return sparse4_; }

  // Doubles in a block kernel_sum takes: the full block_length(lattice), or
  // 2 * 12 * 24 per own site of the 4pt list (at least one site's worth).
  std::size_t block_length() const;

  // Sparse block from a full one: this rank's sites of the 4pt list, in the
  // layout of a full block with the own sites in place of the local volume.
  void sparsen(const double* d_full, double* d_sparse) const;

  // The kernel sum of both flavours, MPI-summed on every rank. xunit = m_mu a.
  std::array<double, 2> kernel_sum(const double* d_fwd_src,
                                    const double* d_fwd_y, const Vec4& gsx,
                                    const Vec4& yv, double xunit);

  // The 2+2 pieces of the source w = gsw for `targets` (global sites in
  // [0, L)), from the (full) device block of w. Flavour 0 only, as in cvc:
  // the two-point function is the same for both flavours. With `sites` (a
  // 2+2 list of the length given to set_sparse_2p2), P234 is the weighted sum
  // over the listed sites; P1 is always the full sum. Collective.
  Pieces2p2 pieces_2p2(const double* d_fwd, const Vec4& gsw,
                       const std::vector<Vec4>& targets, double xunit,
                       const SiteList* sites = nullptr);

  // Pre-allocates the buffers of 2+2 lists of n_sites sites (README_sparse.md).
  void set_sparse_2p2(std::size_t n_sites);

  // The 4-point kernel needs ~27 kB of stack per thread (the QED kernel), and
  // the CUDA driver reserves it for every thread slot at the first launch:
  // ~6.8 GiB on a GH200. This launches the connected kernels (and with
  // with_2p2 the 2+2 kernels, whose stack is smaller now) once on a 2^4
  // lattice, so the reservation happens before free memory is measured.
  // Returns the device memory taken on this rank.
  std::size_t reserve_kernel_memory(bool with_2p2 = false);

 private:
  const Lattice& lattice_;
  QED_kernel_temps kqed_t_;

  DeviceBuffer<double> d_dzu_{kDzuLen};
  DeviceBuffer<double> d_dzsu_{kDzsuLen};
  DeviceBuffer<double> d_g_dzu_{kGDzuLen};
  DeviceBuffer<double> d_g_dzsu_{kGDzsuLen};
  DeviceBuffer<double> d_kernel_sum_{kKernelN};

  // compute_2p2_gpu reads gsw, xunit and the process coordinates in device
  // code, so they live on the device
  DeviceBuffer<int> d_gsw_{4};
  DeviceBuffer<int> d_proc_coords_{4};
  DeviceBuffer<double> d_xunit_{2};
  // it copies P1 and P234 to the host asynchronously and sums them there in
  // place, so they are pinned; grown on first use
  PinnedBuffer<double> h_p1_, h_p234_;

  // the 2+2 lists' Pi rows, spread over the ranks
  std::unique_ptr<SparsePi> sparse_pi_;

  // the 4pt list: this rank's sites, as local indices (sparsen) and global
  // coordinates (the kernels); n4_ may be 0
  bool sparse4_ = false;
  std::size_t n4_ = 0;
  DeviceBuffer<int> d_index4_, d_sites4_;

  // rows of the blocks kernel_sum takes, and their coordinates (null: the
  // local index gives them)
  std::size_t rows() const { return sparse4_ ? n4_ : lattice_.volume(); }
  const int* row_sites() const { return sparse4_ ? d_sites4_.get() : nullptr; }

  // The z-sum of the two propagators over all ranks, with gammas applied.
  // Fills d_g_dzu_ and d_g_dzsu_.
  void compute_dzu_dzsu(const double* d_fwd_src, const double* d_fwd_y,
                         const Vec4& gsx, int iflavor);

  // Sum over x of the 4-point contraction times the QED kernel. Run
  // compute_dzu_dzsu for the same flavour first.
  double compute_4pt(const double* d_fwd_src, const double* d_fwd_y,
                      const Vec4& gsx, int iflavor, double xunit,
                      const Vec4& yv);
};

}  // namespace hlbl
