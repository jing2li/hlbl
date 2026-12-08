#ifndef _KERNELS_CUH_
#define _KERNELS_CUH_

extern "C" {
#include "KQED.h"
}
#include <mpi.h>

/* CUDA 2P2 BREAKDOWN */
/* Pi_d[16 * VOLUME] = Pi(x) of the propagator block fwd_y; synchronises. */
__host__ void compute_pi_gpu(double *fwd_y, double *Pi_d, int iflavor, unsigned const VOLUME);
/* P1 from the full Pi_d; P2_0, P2_1, P3, P4 summed over the n_x rows of pix_d.
 * Full: pix_d = Pi_d, xsites_d = NULL, n_x = VOLUME. Sparse: rows of a sparse
 * Pi with the global (t,x,y,z) of each row in xsites_d. */
__host__ void compute_2p2_gpu(double *Pi_d, double *pix_d, const int *xsites_d, unsigned const n_x,
     double *P1, double *P234, int const iflavor, int const gsw[4],
     const int *gycoords, int const n_y, const double xunit[2], QED_kernel_temps kqed_t,  unsigned const VOLUME,
     int const g_proc_coords[4], MPI_Comm g_cart_grid, unsigned const T, unsigned const LX, unsigned const LY, unsigned const LZ,
     unsigned const T_global, unsigned const LX_global, unsigned const LY_global, unsigned const LZ_global);
__global__ void kernel_pi(double* fwd_y, double * Pi, int iflavor, unsigned const VOLUME);
__global__ void kernel_p1(double *Pi, double *P1, int iflavor, int Lmax, int const * gsw, unsigned const VOLUME,
     int const g_proc_coords[4], unsigned const T, unsigned const LX, unsigned const LY, unsigned const LZ,
     unsigned const T_global, unsigned const LX_global, unsigned const LY_global, unsigned const LZ_global);

#endif /* _KERNELS_CUH_ */
