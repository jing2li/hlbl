#include "sparse_kernels.cuh"

#include <algorithm>

namespace {

__global__ void ker_gather_rows(double* out, const double* in, const int* index,
                                const double* weight, std::size_t n, int planes,
                                int width, std::size_t in_stride,
                                std::size_t out_stride) {
  std::size_t const total = static_cast<std::size_t>(planes) * n * width;
  for (std::size_t e = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
       e < total; e += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
    std::size_t const c = e % width;
    std::size_t const j = (e / width) % n;
    std::size_t const p = e / (width * n);
    double const v = in[p * in_stride + static_cast<std::size_t>(index[j]) * width + c];
    out[p * out_stride + j * width + c] = weight ? weight[j] * v : v;
  }
}

}  // namespace

void gather_rows(double* out, const double* in, const int* index,
                 const double* weight, std::size_t n, int planes, int width,
                 std::size_t in_stride, std::size_t out_stride) {
  if (n == 0) return;
  std::size_t const total = static_cast<std::size_t>(planes) * n * width;
  int const threads = 256;
  std::size_t const blocks = std::min<std::size_t>((total + threads - 1) / threads, 1 << 20);
  ker_gather_rows<<<static_cast<unsigned>(blocks), threads>>>(
      out, in, index, weight, n, planes, width, in_stride, out_stride);
}
