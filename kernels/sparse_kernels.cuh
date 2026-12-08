#pragma once

// GPU kernels of the sparse code paths (hlbl's own, not vendored; see
// README_sparse.md). Host prototypes only, so any translation unit can
// include this.

#include <cstddef>

// For every plane p < planes, row j < n and c < width:
//   out[p*out_stride + j*width + c] = w_j * in[p*in_stride + index[j]*width + c]
// with w_j = weight[j], or 1 if weight is null. Propagator block -> sparse
// block: planes 24 ([flavour][source spin-colour]), width 24, strides 24 times
// the rows. Asynchronous on the default stream; n = 0 launches nothing.
void gather_rows(double* out, const double* in, const int* index,
                 const double* weight, std::size_t n, int planes, int width,
                 std::size_t in_stride, std::size_t out_stride);
