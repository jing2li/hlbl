# Sparse site lists

Two optional input keys make `hlbl_hypercube` sum over listed sites instead
of the whole lattice. Without them a run is unchanged. For the input file,
the checks and running on Alps, see README.md.

| key | list | effect |
|---|---|---|
| `sparse_4pt_sites` | 4pt list: global sites | cached propagators keep only these sites; the 4-point kernel sum runs over them |
| `sparse_2p2_sites` | 2+2 list: offsets from the source, with weights | P234 of every `2p2` source is summed over these offsets |

The 4pt list shrinks the propagator cache, so a run fits on fewer nodes, and
makes every pair cheaper. At 128×64³ on 4 nodes, 16 full positions take
144 GiB per rank, more than the 120 GiB of host memory a rank has; with a 4pt
list of 1 site in 64 they take 2.3 GiB.

## What is computed

**4pt list** S:
- The kernel sum runs over S in both its sums (z and x). The result equals
  the full kernel sum with every propagator set to zero outside S.
- Raw sums: no factor is applied.
- One list for the whole run: every pair of every chain.

**2+2 list**, offsets d with weights c(d):
- For the source w, P234 sums over the sites (w + d) mod L, each term times
  c(d). This equals the full P234 with Π replaced by c(d)·Π at each listed
  site w + d and by 0 elsewhere.
- P1 stays the full sum.
- One list for all `2p2` sources: with the key, every 2+2 is sparse.

## Files

One entry per line, numbers separated by blanks or commas. `#` starts a
comment; blank lines are skipped. Any number of entries, at least one. The
input file gives the path, which must be absolute.

4pt list: distinct global sites `t x y z`, each coordinate in [0, L).

```text
# t x y z
0 1 55 4
0 3 17 54
```

2+2 list: `dt dx dy dz weight`. Each offset component is in [−L, L) and is
taken mod L, so the offsets must be distinct mod L (for T = 128, dt = −1 and
dt = 127 are the same). The weight is any real number.

```text
# dt dx dy dz weight
0 0 0 0 1
-1 0 2 0 0.5
```

- Rank 0 reads both lists before the solver setup. A bad file stops every
  rank with the same message, e.g. `/path/sites_4pt.txt:12: expected 't x y z'`.
- The result file does not record the lists: keep them with the results.
- Example: `scripts/input/hlbl_sparse.input`, with the lists
  `scripts/input/sites_4pt.txt` and `scripts/input/sites_2p2.txt` (about 1
  site in 4096). Set the two paths to your checkout.

## How it works

For each source position:
1. The 24 solves fill one full block, the solve target.
2. At a `2p2` source: P1 from the full Π; P234 from the listed Π rows, which
   are weighted and spread evenly over the ranks.
3. Each rank copies its own sites of the 4pt list from the solve target into
   the cache. There is no communication.
4. Each pair runs the kernel sum over the cached sites of its two positions.

## Memory per rank

| item | bytes |
|---|---|
| one cached position | 4608 × 4pt list sites on the rank |
| solve target | 4608 × local sites (one full position) |
| 2+2 list, with `2p2` lines | 140 × min(local sites, N) + 144 × ⌈N/P⌉, for N offsets on P ranks |

- 4608 B per site: 2 flavours × 12 × 24 doubles.
- Each rank sizes its cache from its own sites, so the rank with the most
  sets the memory. A uniform list gives every rank about the same number.
- The solve target stays full. Beside QUDA it is the largest item: 18 GiB
  per rank at 128×64³ on 2 nodes.

## Run time

Solves are unchanged. One pair (both flavours) depends only on the 4pt list
sites per rank. Medians at 128×64³ on 1 to 16 nodes, one rank per GPU:

| 4pt list sites per rank | one pair [s] |
|---|---|
| 524,288 | 2.16 |
| 262,144 | 1.00 |
| 131,072 | 0.46–0.48 |
| 65,536 | 0.22–0.23 |
| 32,768 | 0.12 |
| 16,384 | 0.085–0.088 |
| 8,192 | 0.040–0.042 |
| ≤ 4,096 | 0.033–0.036 |

One 2+2 source with 16 targets, on 4 nodes: 3.0 s with a list of V/16
offsets, 0.87 s with V/64, 0.27 s with V/1024. It shrinks with the list,
down to a floor set by the local volume (full Π and P1): about 0.8 s on
1 node, 0.1 s on 16.

## Before a run

- `python3.11 scripts/hlbl_mII_hypercube_schedule.py --in hlbl.input` (no
  GPU) reads the 4pt list. Per node count it prints the fewest and the most
  list sites per rank (`sites/rank min, max`), judges the fit by the rank
  with the most, and interpolates the times above.
- `srun hlbl_hypercube --in hlbl.input --dummy-run --tune`, on the job's
  resources, reads both lists, estimates memory on the worst rank, then fills
  the cache with sparse positions, solves one position, contracts one pair
  and computes the 2+2 of the largest target list.
- The planner's GPU memory was 3.8–5.5 GiB below the measured peak (see
  Measured). Keep that margin, or add it with `--reserve-gb`.
- The 2+2 list needs GPU-aware MPI: Π rows move with `MPI_Alltoallv` on
  device memory. The `prgenv-gnu/25.06` uenv sets
  `MPICH_GPU_SUPPORT_ENABLED=1`.

## Measured

Real solves on cB211a.072.64 (128×64³), configuration 500: one chain of 2
windows (31 positions, 80 pairs), one 2+2 source with 2 targets,
`cache = host`, `QUDA_ENABLE_GDR=1` as in the measurements the planner uses.
4pt list: each site kept with probability 1/64. 2+2 list: V/64 offsets around
the source. The planner's value in brackets.

| | 2 nodes, procs 2,2,2,1 | 4 nodes, procs 2,2,2,2 |
|---|---|---|
| 4pt list sites per rank | 65,366–66,037 | 32,463–33,167 |
| wall time | 2517 s (2512) | 1708 s (1535) |
| setup | 598 s (595) | 430 s (259), empty tune cache |
| one position (24 solves), median | 60.4 s (61.2) | 39.7 s (40.8) |
| one pair, median | 0.223 s (0.224) | 0.120 s (0.122) |
| one 2+2 source, first call | 2.65 s (1.67) | 1.37 s (0.87) |
| GPU peak per rank | 72.8–74.5 GiB (69.0) | 42.4–44.1 GiB (38.6) |
| host MaxRSS per rank | 28.0 GiB (24.9) | 17.5 GiB (16.2) |

- The planner's 2+2 time is a median; the first call of a run is slower.
- On the GPU, QUDA took 0.8–0.9 GiB more than the planner's table; the rest
  of the gap is not modelled.

## Status

- Tested on random fields on 1 and 4 ranks: the 4pt list against the full
  kernel sum with propagators zeroed outside the list; 2+2 lists against the
  full P234 (all sites at weight 1; a list split in two); P1 unchanged. All
  agree to 10⁻¹⁰.
- Real solves: the two runs above.
- Not yet run with production lists: all runs so far used random lists.
