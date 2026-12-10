# Sparsening in x: progress record

Branch `sparse_2p2` (off `main`). This file is the hand-off record: what is
decided, what is done, what is next. Update it after every step. These are
developer notes, kept out of the repo (untracked); the user guide is
README_sparse.md.

## Goal and decisions

**Goal**, in priority order:
1. **Part A.** Keep cached propagators only on a user-given sparse set (the
   "4pt list"), so a run fits on fewer nodes. This also makes the 4pt kernel
   sum cheaper.
2. **Part B.** Sum the 2+2 P234 over per-source sparse sets (the "2+2
   lists").

**Decisions (user):**
- **4pt list**:
  - One uniform, fixed set of absolute global sites in one file, any number
    of them. The user keeps each site with probability 1/F, e.g. 1/32. No
    factor is given: allocation follows each rank's own count.
  - The z-sum and the x-sum of the kernel sum both run over the set.
  - No propagator exchange: each rank keeps its own sites.
  - Raw sums.
- **2+2 list** (changed 2026-12-04 from one file per source):
  - One file of offsets d from the source, shared by every `2p2` source.
  - Columns `dt dx dy dz weight`, each component in [−L, L), taken mod L.
  - Key `sparse_2p2_sites` (absolute path); any number of offsets. The
    SparsePi buffers are sized from the file's length.
  - Source w sums P234 over (w + d) mod L: P234 = Σ weight · term(w + d).
  - P1 stays full.
  - The listed Π rows are redistributed evenly over the ranks with GPU-aware
    MPI on device pointers, blocking. GPU support is on by default.
- **Inputs**:
  - Sparse replaces full: with the keys, every 2+2 source is sparse.
  - Site-file paths in the input file are absolute.
- **Scripts**:
  - The cache-check script (scripts/hlbl_mII_hypercube_schedule.py) reads
    the 4pt list. It prints min/max points per rank and the cache memory they
    mean.
  - Mock site lists for tests: scripts/mock_sparse_sites.py.
- **No other features.**

## Design

### Data flow per source position (part A)

1. Solve into one full block, the solve target.
2. At a 2+2 source: full Π → P1; that source's sparse Π → P234 (part B).
3. `Contractor::sparsen` gathers the rank's own rows of the 4pt list into the
   cache entry. There is no communication.
4. Pairs: z-sum and x-sum over the rows of two cache entries, then the
   existing allreduces.

- A sparse block is `[2][12][n_own][24]`: the full layout with n_own rows in
  place of the local volume.
- n_own differs per rank (exactly N/P for a regular sub-lattice, a few % off
  for a random list). R = max n_own sets the memory.

### Code map

| piece | where | status |
|---|---|---|
| `SiteList`, `read_site_list`, `make_site_list`, `bcast_site_list`, `own_rows`, `rows_per_rank` | include/hlbl/sparse.hpp, src/sparse.cpp | done, `test_sparse` |
| mock lists | scripts/mock_sparse_sites.py (ctest fixture `mock_sparse_sites` writes build/sparse_mock from multi_chain.input, --f4 16 --f2 16) | done |
| kernels with `(sites, n_rows)` | kernels/cuda_lattice.cu/.h (`ker_dzu_dzsu`, `ker_4pt_contraction`, helper `global_site`) | done, VENDORED.md rows |
| `gather_rows` | kernels/sparse_kernels.cu/.cuh (hlbl's own) | done |
| `Contractor::set_sparse_4pt`, `block_length`, `sparsen` | include/hlbl/contract.hpp, src/contract.cpp | done, `test_contract_random` |
| full solve target + `sparsen` in `solve` | src/driver.cpp (`run_chains`, `run_chain`) | done |
| `estimate_memory(..., rows_4pt)` | src/driver.cpp | done |
| key `sparse_4pt_sites` (absolute path) | src/input.cpp, scripts/hlbl_mII_hypercube_schedule.py | done, test_input + compare_schedule |
| read list in `parse_args` (`Options::sites_4pt`), `set_sparse_4pt`, dummy-run peak | bin/hlbl_hypercube.cpp | done |
| min/max points per rank, cache GB (`read_site_list`, `sites_per_rank`, `memory_report(..., sites_4pt)`) | scripts/hlbl_mII_hypercube_schedule.py | done |
| `compute_pi_gpu`, split `compute_2p2_gpu(Pi_d, pix_d, xsites_d, n_x, ...)`, `site_x` | kernels/hlbl_kernels/kernels.cu/.cuh | done, VENDORED rows |
| `plan_rows`, `SparsePi` (`fill`: plan, `gather_rows`, sync, `MPI_Alltoallv` on device pointers), `shift_list` | include/hlbl/sparse.hpp, src/sparse.cpp | done |
| `Contractor::set_sparse_2p2`, `pieces_2p2(..., const SiteList* sites)` (Π allocated per call) | include/hlbl/contract.hpp, src/contract.cpp | done |
| key `sparse_2p2_sites`; `RunOptions::sites_2p2` (offsets, shifted per source in `run_chain`); `Options::sites_2p2` read in `parse_args`; `set_sparse_2p2(list length)`; SparsePi in `estimate_memory` and the planner's `buffers_2p2` (planner `count_entries`) | input.cpp, Python parser, driver.cpp, bin | done |

The full plan, with part B's design, is at
`~/.claude/plans/i-want-to-implement-prancy-nebula.md`. Its design section is
summarised here.

### Part B (2+2) summary

- **Kernel split**: `compute_pi_gpu` and `compute_2p2_gpu(Pi_d, pix_d,
  xsites_d, n_x, ...)`.
  - `kernel_p20/p21/p3/p4` loop over `n_x` rows of `pix_d`.
  - A helper `site_x` takes x − w from `xsites` (absolute coordinates) or,
    without it, from the local index.
  - `kernel_p1` keeps the full Π.
- **`plan_rows(list, local, procs, rank)`**:
  1. Sort the list by owner rank (row-major process index, stable).
  2. Cut it into P sections of ⌊N/P⌋ or ⌈N/P⌉.
  3. Compute `send_count[a]` = |own ∩ section a| and `recv_count[o]` =
     |section r ∩ own_o|.
  - `MPI_Alltoallv` then puts rank o's rows at `rdispl[o]` in o's order, so
    received row j is section entry j.
- **`SparsePi`**:
  - pre-allocated buffers, with m = min(V_local, N) and S = ⌈N/P⌉: send
    index, weights and rows (m); sparse Π and sites (S);
  - `fill` runs `plan_rows` → `gather_rows` (weighted) → sync → Alltoallv;
  - P = 1 skips MPI.
- **Weights**: multiplied into the gathered Π rows. The P kernels are linear
  in Π(x) and read it only at x.

## Commands

- **Build** (login node): `uenv run prgenv-gnu/25.06:rc5 --view=default -- scripts/do_cmake.sh`
- **Tests**, as a job (user's wish: lp211, not the login node), all 15
  including the 4-rank one, about 100 s:
  `sbatch -A lp211 -p debug --output=/users/ljingjin/hlbl_run/ctest/ctest.%j.out scripts/slurm/ctest.sbatch`
  - ctest runs in the batch shell: inside a 1-task `srun` the tests'
    `MPI_Init` hangs.
- **MPI test** (4 ranks, one node; label `mpi`; about 6 s):
  `salloc -A lp211 -p debug -N1 -t 00:10:00 --uenv=prgenv-gnu/25.06:rc5 --view=default bash -c 'ctest --test-dir build -L mpi --output-on-failure'`
  - Calling salloc from inside `uenv run` is refused.
- **Kernel resources**:
  `uenv run prgenv-gnu/25.06:rc5 --view=default -- cuobjdump --dump-resource-usage build/hlbl_hypercube`

## Baseline (main 5b360a2, built 2026-12-04)

| kernel | REG | STACK (B) |
|---|---|---|
| ker_4pt_contraction | 255 | 27112 |
| ker_dzu_dzsu | 255 | 320 |
| kernel_p20 / p21 / p3 | 255 | 16552 |
| kernel_p4 | 255 | 17448 |
| kernel_p1 | 45 | 48 |
| kernel_pi | 152 | 192 |

## Phases

**Part A: sparse propagator cache**
- [x] 0 Setup: branch, main built, kernel baseline above, baseline ctest
  10/10.
- [x] 1 Site files and mock lists, `test_sparse` (fixture `mock_sparse_sites`).
- [x] 2 Sparse 4pt kernels and Contractor (1 rank), `test_contract_random`:
  - F=1 shuffled = goldens; masked full = sparse (even list F=2, random
    F=8); `sparsen` = host gather, bitwise.
  - STACK: `ker_4pt_contraction` 27112 → 27096 B and `ker_dzu_dzsu`
    320 → 272 B, REG 255. `KERNEL_STACK_BYTES` (planner) and README.md
    updated to 27096.
- [x] 3 Cache, driver, input, cache-check script, docs, ctest
  `hypercube_random_fields_sparse` and `hypercube_dummy_run_sparse`.
  - They run in build/sparse_mock_4pt with the fixture
    `mock_sparse_sites_4pt`.
  - ctest 15/15.
- [x] 4 `test_sparse_mpi` (4 ranks) passed. Production dummy run, job
  5530415:
  - 4 nodes, grid 2,2,2,2, the multigrid's minimum;
  - /users/ljingjin/hlbl_run/sparse_n4_dummy: `job.sh` runs a copy of the
    binary, `hlbl.input` has mock 4pt and 2+2 lists at 1 in 16.
  - Results: memory estimate fits, 18.6 GiB needed of 64.9 GiB free (16
    sparse positions of 0.57 GiB, the full 9 GiB solve target, 2+2 buffers
    0.54 GiB); real peak fits.
  - Times (including QUDA tuning): one solve 38.8 s, one pair 0.47 s, one 2+2
    source with 1 target 1.62 s (Π exchange over 16 ranks included).
  - Without the 4pt list a position is 9 GiB per rank here, so 16 of them do
    not fit on 4 nodes.

**Part B: sparse Π for the 2+2**
- [x] 5 Kernel split, no result change: goldens pass.
- [x] 6 `plan_rows` (test_sparse, simulated Alltoallv on 1/2/4/8 ranks),
  `SparsePi`, sparse 2+2 on 1 rank (test_contract_random: identity, weight 2,
  even + odd = full, P1 full, wrong size throws).
- [x] 7 Multi-rank 2+2 in test_sparse_mpi:
  - t<4 + t≥4 = full; weighted shuffled list = one rank alone;
  - `ENVIRONMENT MPICH_GPU_SUPPORT_ENABLED=1`;
  - passed (job 5530392).
- [x] 8 2+2 input, driver, docs:
  - offsets reader and `shift_list` tests; test_input and compare_schedule
    cases; test_driver_random run with offsets;
  - mock fixture with `--f4 16 --f2 16`; README; example input.
  - Full ctest 15/15 in job 5530402 (lp211, debug).
- [x] 9 2+2 production run with mock lists: in job 5530415 (above).

Test references:
- **4pt, "masked full"**: zero both propagators outside the list, then run
  the full kernel sum. Every term has a propagator factor at the summed site,
  so it equals the sparse result.
- **Tolerance**: 1e-10·max(1, |ref|).

## Log

- 2026-12-04:
  - Branch `sparse_2p2` created from main.
  - Baseline build: OK.
  - Phase 0: baseline ctest 10/10 on the login node.
  - Phase 1:
    - sparse.hpp/.cpp, mock_sparse_sites.py (11 s for two 4M-site lists at
      128×64³), test_sparse;
    - CMake: src/sparse.cpp in hlbl_core, `mock_sparse_sites` fixture,
      `test_sparse`.
  - Phase 2:
    - kernels `(sites, n_rows)`, sparse_kernels.cu (`gather_rows`),
      Contractor sparse path, test_contract_random checks;
    - `reserve_kernel_memory` passes `(nullptr, 16)`;
    - ctest 12/12.
  - Phase 3:
    - driver solve target and `sparsen`; `estimate_memory(rows_4pt)`;
    - input keys in both parsers;
    - bin: `parse_args` reads the list, `set_sparse_4pt` in run and dummy
      run;
    - planner: `read_site_list` and `sites_per_rank`, about 4.5 s for a
      2M-site list at 128×64³; table columns `sites/rank min, max` and the
      line "4pt list on procs ...";
    - tests: test_driver_random sparse run vs masked full, test_input,
      compare_schedule, two hypercube ctests;
    - docs: README "4pt list", memory, tests, example input.
    - ctest 15/15.
  - Phase 4:
    - sanity_check/sparse_check.hpp (`masked`, `sparse_kernel_sum`, shared by
      three tests);
    - `HLBL_CHECK` calls `MPI_Abort` while MPI is up;
    - test_sparse_mpi: goldens, identity, a random list and t<4 (ranks with
      no row) on 4 ranks, passed; `-LE mpi` 15/15;
    - 4-node production dummy run submitted (job 5530318).

## Lessons (environment)

- Never rebuild build/ while a job runs its binary: the running
  hlbl_hypercube died with SIGBUS (job 5530318). Production jobs run a copy of
  the binary in their run directory.
- Job logs must go to a shared file system (/users/...), not /tmp.
- A file rewritten in place on /users from a compute node kept the old tail
  (mock input). mock_sparse_sites.py writes a temp file and renames it.
- debug partition: one running job per user (QOSMaxJobs).
- The planner crashes on multi_chain.input (procs 1,1,1,1 → 0 nodes with 4
  GPUs per node). This is on main too, so not from this work.

- 2026-12-04, lists of any length:
  - The user's 4pt lists keep each site with probability 1/F, so the count is
    not fixed.
  - Removed both factors everywhere: input keys, `SiteList::factor`, the
    factor parameters, `SparsePi::factor_`, the count rule, the parser
    checks and line fields, the tests' factor cases, and the docs.
  - `make_site_list` rejects an empty list.
  - `set_sparse_2p2` takes the list's length.
  - mock `--f4 F` keeps each site with probability 1/F, using geometric gaps
    (4 s for 2.1M sites at 128×64³).
  - `plan_rows` reserves its outputs.
  - Planner fix: the 2+2 list length had the name `n_2p2`, which `main()`
    also uses for the number of 2+2 sources; renamed `sites_2p2`.
  - Tests:
    - ctest 15/15 (job 5532162); test_input and compare_schedule again
      after the rename (job 5532235).
  - 4-node dummy run with Bernoulli mock lists, job 5532234:
    - 4pt list of 2,099,098 sites, 130,611 to 131,828 per rank; 2+2 list of
      2,097,152 offsets.
    - Fits: 18.6 GiB needed of 64.9 GiB free. One position 0.57 GiB, set by
      the rank with the most sites.
    - Solve 39.1 s, pair 0.47 s, 2+2 source 1.60 s.

- 2026-12-04, fixed mock lists for the planner: scripts/input/hlbl_sparse.input
  (the example with its two 2p2 lines uncommented) and sites_4pt.txt,
  sites_2p2.txt, written once by mock_sparse_sites.py --f4 4096 --f2 4096
  --seed 0 (95 KB and 234 KB; at 16 they were 94 MB, too big). The planner
  runs on it without errors (8,153 sites, 211 to 284 per rank on 4,2,2,2).

- 2026-12-07, random fields on several ranks per node, for the timing in
  ~/cvc_timing/sparsen:
  - bin/hlbl_hypercube.cpp: `cudaSetDevice` by node-local rank (before, every
    rank of a node used GPU 0);
  - src/provider.cpp: `MPI_Barrier` at the end of `RandomProvider::compute`,
    so the fill's rank skew is not in the timed calls;
  - ctest 15/15 (job 5555691).

- 2026-12-08, planner (scripts/hlbl_mII_hypercube_schedule.py): QUDA device and
  host memory, setup and invert-y measured at 1–64 nodes (`SOLVER_MEASURED`);
  pair and 2+2 times from the sparse runs at 1–16 nodes (`SPARSE_*`, from
  ~/cvc_timing/sparsen/scaling.txt), interpolated at the input's list sites
  per rank, "no data" outside the measurements; a run-time table per node
  count. On the F = 64 lists: 1 node does not fit (127.9 of 95.6 GiB per GPU),
  2 nodes are the cheapest that fit (0.88 node-h per config of 16 positions).
  ctest 15/15 (job 5572137).

- 2026-12-09, planner check on a real run: scripts/input/hlbl_sparse.input on
  2 nodes (procs 2,2,2,1), chain 0 with steps=1, the F = 64 lists, host cache,
  in /ritom/scratch/cscs/ljingjin/sparse_sample_n2 (job 5585319; env.sh of
  time_hlbl, nvidia-smi log). Planner: 2512 s, GPU 69.0 and host 46.3 GiB per
  rank (planner.txt there).
  - Completed, rc 0, 41:57. Measured against the planner: setup 597.6 s (595),
    solve median 60.4 s (61.2), pair median 0.223 s (0.224), cache peak 16
    positions (16). The one 2+2 call, the run's first, took 2.65 s; in the
    timing run the first call also cost ~1.6 s more than the median (1.67 s).
  - Memory: GPU peak 72.8–74.5 GiB (nvidia-smi) against 69.0: QUDA used
    43.6 GiB (table 42.8), the rest is not modelled (`--reserve-gb` 0), GPU 0
    of each node 1.7 GiB above the others. Host MaxRSS 28.0 GiB against 46.3:
    the planner's solver host is time_invert's (41.7 GiB), which includes cvc's
    host clover term (`init_clover`: 34 SU(3) matrices per site, 19.1 GiB) and
    a phased gauge-field copy (2.6 GiB). hlbl builds neither (QUDA makes the
    clover term). QUDA's host memory is the same in both (6.8 GiB).
  - Planner: solver host = time_invert's less those arrays
    (`CVC_HOST_BYTES_PER_SITE`, 5472 B per local site): 24.9 GiB at 2 nodes
    (measured 28.0); at 8 nodes 9.0 GiB beside the cache (an older 8-node run:
    83 GiB MaxRSS with a 72 GiB host cache, so 11).
  - The same run on 4 nodes (procs 2,2,2,2), sparse_sample_n4, job 5589302.
    Planner: 1535 s, GPU 38.6 and host 16.2 GiB per rank.
  - Completed, rc 0, 28:28. Host MaxRSS 17.5 GiB (average 16.8) against 16.2
    (the old model: 26.9). GPU peak 42.4–44.1 GiB against 38.6: the same
    3.8–5.5 GiB as on 2 nodes; QUDA 23.0 GiB (table 22.1). Setup 429.8 s
    against 259 (empty tune cache), solve median 39.7 s (40.8), pair median
    0.120 s (0.122), the one 2+2 call 1.37 s (first call; median 0.87).

- 2026-12-10, planner: removed `--sparsen` (the 4pt list replaces it); the
  solve target counts whenever a 4pt list is given, as in `estimate_memory`.
  Output on both example inputs unchanged; ctest compare_schedule passed
  (job 5597084).

- 2026-12-10, user guide:
  - README_sparse.md is now the user guide: what the lists compute, file
    formats, memory, run time, checks before a run, the 2- and 4-node runs
    against the planner (rechecked from the jobs' logs and sacct), status.
    These notes moved to README_sparse_dev.md, untracked.
  - Open: scripts/mock_sparse_sites.py is gone (removed from scripts/, never
    committed). CMakeLists.txt still runs it as the ctest fixture
    `mock_sparse_sites`, which test_sparse, hypercube_random_fields_sparse
    and hypercube_dummy_run_sparse need. README.md and both example inputs
    still name it.

## Next step

All phases are done. Committed up to 38f2d62 (2026-12-08, pushed); the later
changes are not (commit only when asked).
Timing at F = 16 … 1024: ~/cvc_timing/sparsen/README.md.
Possible follow-ups, none started:
- real site lists instead of the mock ones;
- timing at F = 8;
- a production run on 4 nodes.
