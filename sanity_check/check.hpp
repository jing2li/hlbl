#pragma once

// Minimal assertion macro for the tests: prints and exits with an error code.
// With MPI running it aborts all ranks, so a failure on one rank does not leave
// the others waiting in a collective.

#include <mpi.h>

#include <cstdio>
#include <cstdlib>

#define HLBL_CHECK(cond)                                                 \
  do {                                                                   \
    if (!(cond)) {                                                       \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      int mpi_on = 0, mpi_off = 0;                                       \
      MPI_Initialized(&mpi_on);                                          \
      MPI_Finalized(&mpi_off);                                           \
      if (mpi_on && !mpi_off) MPI_Abort(MPI_COMM_WORLD, 1);              \
      std::exit(1);                                                      \
    }                                                                    \
  } while (0)
