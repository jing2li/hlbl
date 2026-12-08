#!/bin/bash
#SBATCH --job-name=hlbl-ctest
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:20:00
#SBATCH --uenv=prgenv-gnu/25.06:rc5
#SBATCH --view=default
#
# All ctest cases on one GPU node. ctest runs in the batch shell itself, not
# under srun: inside a srun step the tests' MPI_Init hangs. The MPI test
# (label mpi) starts its own srun -n 4 in this allocation. Submit from the
# repository:
#
#   sbatch -A <account> -p debug --output=ctest.%j.out scripts/slurm/ctest.sbatch [ctest options]
set -u
ulimit -c 0
cd "$SLURM_SUBMIT_DIR"
ctest --test-dir build --output-on-failure "$@"
