#pragma once

// Test helpers for the 4pt list (sparse propagator blocks).

#include <algorithm>
#include <array>
#include <cstddef>
#include <utility>
#include <vector>

#include "check.hpp"
#include "hlbl/contract.hpp"
#include "hlbl/lattice.hpp"
#include "hlbl/sparse.hpp"

// The block (host, block_length() doubles) with every site outside `list` set
// to zero. Every term of the kernel sum (z and x) has a propagator factor at
// the summed site, so the full kernel sum of masked blocks is the sum over the
// list: the reference for sparse blocks.
inline std::vector<double> masked(const std::vector<double>& block,
                                  const hlbl::Lattice& lat, const hlbl::SiteList& list) {
  std::vector<bool> keep(lat.volume());
  for (int i : hlbl::own_rows(list, lat.procs(), lat.local(), lat.proc_coords()).index) {
    keep[i] = true;
  }
  std::vector<double> out(block);
  for (std::size_t p = 0; p < 24; ++p) {
    for (std::size_t s = 0; s < lat.volume(); ++s) {
      if (!keep[s]) std::fill_n(out.begin() + (p * lat.volume() + s) * 24, 24, 0.0);
    }
  }
  return out;
}

// The kernel sum of the sparse blocks that Contractor::sparsen makes from the
// full host blocks h_src, h_y; checks the sparse blocks against a host gather
// on the way.
inline std::array<double, 2> sparse_kernel_sum(const hlbl::Lattice& lat, QED_kernel_temps kqed_t,
                                               const hlbl::SiteList& list,
                                               const std::vector<double>& h_src,
                                               const std::vector<double>& h_y,
                                               const hlbl::Vec4& gsx, const hlbl::Vec4& yv,
                                               double xunit) {
  hlbl::Contractor c(lat, kqed_t);
  c.set_sparse_4pt(list);
  hlbl::OwnRows const own = hlbl::own_rows(list, lat.procs(), lat.local(), lat.proc_coords());
  std::size_t const n = own.index.size();
  HLBL_CHECK(c.sparse_4pt() && c.block_length() == 2 * 12 * 24 * std::max<std::size_t>(n, 1));
  hlbl::DeviceBuffer<double> d_full(h_src.size()), d_src(c.block_length()), d_y(c.block_length());
  for (auto [h, d] : {std::pair{&h_src, &d_src}, std::pair{&h_y, &d_y}}) {
    d_full.copy_from_host(h->data(), h->size());
    c.sparsen(d_full.get(), d->get());
    std::vector<double> got(c.block_length());
    d->copy_to_host(got.data(), got.size());
    for (std::size_t p = 0; p < 24; ++p) {
      for (std::size_t j = 0; j < n; ++j) {
        for (int k = 0; k < 24; ++k) {
          HLBL_CHECK(got[(p * n + j) * 24 + k] ==
                     (*h)[(p * lat.volume() + own.index[j]) * 24 + k]);
        }
      }
    }
  }
  return c.kernel_sum(d_src.get(), d_y.get(), gsx, yv, xunit);
}
