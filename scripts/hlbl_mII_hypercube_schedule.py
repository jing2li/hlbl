#!/usr/bin/env python3.11
"""
hlbl_mII_hypercube_schedule.py

Plans an hlbl_hypercube run from its input file, without a GPU, using a
Python reference of the sliding-hypercube schedule (scheme in the README).
Nothing physical is computed: inversion and kernel sum are placeholders. The
input file must be complete (as for hlbl_hypercube); its chains run one after
the other with one cache. It prints

  * each chain's schedule, with a brute-force check that it has every
    |y| = 2n pair among its sources exactly once, and the chain overlaps,
  * with `2p2` lines: which solves are followed by 2+2 (the first solve of
    each 2+2 source, in run order), and warnings for solved sites that are no
    2+2 source and for 2+2 sources no chain solves,
  * the memory per rank and the run time per config: the equation with every
    term for the file's process grid, and the totals per node count,
  * a PRECHECK block: warnings and errors (a cache that does not fit on the
    file's process grid). Exit status 1 on errors.

Pairs are unordered; see hlbl_mII_xy_exchange_note.tex. As in the driver, each
source is contracted right after its solve and each propagator is freed after
its last pair (cache peak 16).

Memory model (per rank, GiB)
    GPU:   cache (3 blocks with cache = host) + solve target + QUDA
           + kernel stack + 2+2 buffers + reserve
    host:  cache (cache = host only) + solver host

  cache         peak positions x 4608 B (2 flavours x 12 x 24 doubles) x local
                sites. With a 4pt list (sparse_4pt_sites) a cached position
                keeps only the list's sites, so the rank with the most of them
                sets the cache, and one full position per rank is the solve
                target.
  QUDA          QUDA's peak device memory (SOLVER_MEASURED). --solver-gb
                replaces it.
  kernel stack  the largest stack per thread of the kernels a run launches
                (--kernel-stack-bytes, with 2p2 lines also
                --kernel-stack-bytes-2p2) x --gpu-sms x --gpu-threads-per-sm:
                the CUDA driver reserves it for every thread slot
  reserve       --reserve-gb: CUDA context, cuBLAS, MPI buffers. 0 by default.
  2+2 buffers   with 2p2 lines: Pi (16 doubles per local site), P1 and P234 of
                the largest target list; with 2+2 lists (sites=) also their Pi
                rows, spread evenly over the ranks
  solver host   host memory beside the cache: time_invert's MaxRSS
                (SOLVER_MEASURED), less what only cvc allocates
                (CVC_HOST_BYTES_PER_SITE). --solver-host-gb replaces it.

With sparse_4pt_sites in the input file, the list is read and checked, and the
memory tables give the fewest and most list sites per rank for each process
grid.

Run-time model (per config)
    t = t_setup + N_prop x t_invert + N_pair x t_pair + N_2p2 x t_2p2

  t_setup, t_invert  time_invert at the same local volume (SOLVER_MEASURED):
                     the first solve (MG setup) and 24 solves
  t_pair             kernel sum of one pair, both flavours, at the 4pt list
                     sites per rank: one curve over the sparse runs at 1-16
                     nodes and F = 16-1024 (SPARSE_4PT_S). Without a list a
                     rank's sites are its local volume.
  t_2p2              one source with 16 targets at the same local volume
                     (SPARSE_2P2_S, 1-16 nodes), at the 2+2 list entries per
                     rank (without a list, the local volume)

  Log-log interpolation between measured points (loglog()); below them the
  first point (the measured floor), above them the line through the last two.
  SOLVER_MEASURED is taken from the measured lattice nearest in volume.
  --t-setup, --t-invert, --t-kernel-sum (per flavour: half a pair) and --t-2p2
  replace the model on the file's process grid; the table per node count uses
  the model only.

Usage (Python >= 3.8; the login node's python3 is 3.6)
    python3.11 hlbl_mII_hypercube_schedule.py --in hlbl.input
    python3.11 hlbl_mII_hypercube_schedule.py --in hlbl.input --show-pairs 1
    python3.11 hlbl_mII_hypercube_schedule.py --in hlbl.input --configs 100
    python3.11 hlbl_mII_hypercube_schedule.py --in hlbl.input \\
        --t-kernel-sum 2.8 --t-2p2 52        # measured times, e.g. --dummy-run
"""

import argparse
import array
import itertools
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, field

SIGN_VECTORS = tuple(itertools.product((-1, 1), repeat=4))
ZERO = (0, 0, 0, 0)
ONES = (1, 1, 1, 1)
N_SPIN_COLOR = 12          # point-source components per flavor
N_FLAVORS = 2              # twisted mass +mu and -mu, as hlbl_hypercube
GB = 1024.0 ** 3
HBARC_MEV_FM = 197.3269804  # as in include/hlbl/physics.hpp

# time_invert with the production multigrid solver, 4 ranks per node, per lattice
# and local volume (~/cvc_timing/cB/strong-invert, cC/strong-cC80-invert:
# memory.txt, overview.txt): QUDA's peak device allocation per rank (rank 0,
# "Device memory used") and the host memory per rank (sacct MaxRSS) in GiB; the
# medians of invert-y (24 solves of one position) and of solver-setup (the first
# solve) in s. cB 1 and 2 nodes: QUDA of 2026-11-26, verbose MG, empty tune
# cache; others October.
SOLVER_MEASURED = {   # lattice: {local sites: (device GiB, host GiB, invert-y s, setup s)}
    (128, 64, 64, 64): {                          # cB211a.072.64
        8388608: (82.84, 72.85, 101.86, 952.7),   # 1 node
        4194304: (42.78, 41.74, 61.18, 595.4),    # 2 nodes
        2097152: (22.07, 24.61, 40.82, 259.1),    # 4
        1048576: (11.38, 14.33, 30.33, 246.4),    # 8
        524288: (5.89, 8.48, 26.44, 237.3),       # 16
        262144: (3.04, 5.03, 26.06, 249.5),       # 32
        131072: (1.56, 3.40, 24.47, 199.3),       # 64
    },
    (160, 80, 80, 80): {                          # cC80
        5120000: (57.18, 49.35, 63.56, 951.4),    # 4 nodes
        4096000: (46.02, 42.15, 54.29, 863.0),    # 5
        2560000: (29.29, 29.86, 42.15, 699.4),    # 8
        2048000: (23.57, 24.38, 35.44, 630.3),    # 10
        1024000: (12.43, 14.57, 27.89, 521.4),    # 20
        512000: (6.37, 8.79, 23.39, 455.2),       # 40
    },
}

# hlbl_hypercube with random fields on 128x64^3, 4 ranks per node, grids 2,2,1,1,
# 2,2,2,1, 2,2,2,2, 4,2,2,2, 4,4,2,2 (~/cvc_timing/sparsen/scaling.txt): medians
# in s of one pair (kernel sum, both flavours) and of one 2+2 source with 16
# targets, per node count, with lists of 1 site in F: a 4pt list of
# SPARSE_4PT_SITES sites and a 2+2 list of V/F offsets.
SPARSE_VOLUME = 128 * 64 ** 3
SPARSE_RANKS_PER_NODE = 4
SPARSE_F = (16, 32, 64, 128, 256, 512, 1024)
SPARSE_4PT_SITES = (2099098, 1049814, 524937, 261991, 131078, 65662, 32730)
SPARSE_4PT_S = {
    1: (2.1637, 1.0020, 0.4595, 0.2202, 0.1186, 0.0847, 0.0395),
    2: (1.0048, 0.4670, 0.2244, 0.1202, 0.0856, 0.0413, 0.0355),
    4: (0.4784, 0.2243, 0.1217, 0.0866, 0.0412, 0.0359, 0.0336),
    8: (0.2300, 0.1204, 0.0871, 0.0412, 0.0359, 0.0339, 0.0333),
    16: (0.1202, 0.0882, 0.0417, 0.0361, 0.0342, 0.0335, 0.0332),
}
SPARSE_2P2_S = {
    1: (11.3530, 5.7369, 3.3249, 1.8930, 1.2770, 0.9424, 0.8015),
    2: (5.7452, 3.0212, 1.6666, 0.9690, 0.6523, 0.5254, 0.4618),
    4: (2.9633, 1.5801, 0.8746, 0.5288, 0.3547, 0.3416, 0.2718),
    8: (1.5062, 0.8293, 0.4795, 0.3237, 0.2386, 0.2013, 0.1861),
    16: (0.7788, 0.4398, 0.2638, 0.2100, 0.1660, 0.1416, 0.0965),
}

GPU_MEM_GB = 95.6         # nvidia-smi memory.total of a GH200: 97871 MiB

# Kernel stack (see "Memory model"): STACK of ker_4pt_contraction and of
# the largest of kernel_p20/p21/p3/p4 (2+2) in `cuobjdump --dump-resource-usage
# build/hlbl_hypercube` (build of sparse_2p2; 27112 at b677727, 41280
# before), and a GH200's SMs and threads per SM.
KERNEL_STACK_BYTES = 27096
KERNEL_STACK_BYTES_2P2 = 17448
GPU_SMS = 132
GPU_THREADS_PER_SM = 2048
# In time_invert's host memory but not in hlbl's: cvc's clover term (init_clover:
# 34 SU(3) matrices per site) and its phased gauge-field copy (4 SU(3) per site).
CVC_HOST_BYTES_PER_SITE = 34 * 18 * 8 + 72 * 8


# =====================================================================
# 4-vector helpers (plain tuples, lattice units)
# =====================================================================

def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def scale(s, a):
    return tuple(s * x for x in a)


def wrap(a, lattice):
    return tuple(x % L for x, L in zip(a, lattice))


def unordered(p, q):
    return frozenset((p, q))


# =====================================================================
# The schedule
# =====================================================================

def window_offsets(h):
    """A0 = {0} u {g in G : g != h}, in units of the stride, in solve order:
    that of h = (1,1,1,1), reflected by h. A reflection keeps the separations,
    so every h has the cache peak (16) of (1,1,1,1); G \\ {h} in SIGN_VECTORS
    order would peak at 17 to 25."""
    return [ZERO] + [tuple(hi * gi for hi, gi in zip(h, g))
                     for g in SIGN_VECTORS if g != ONES]


@dataclass
class Source:
    """One new propagator and the already-available propagators it pairs with."""
    position: tuple                               # unwrapped, lattice units
    partners: list = field(default_factory=list)  # earlier positions


@dataclass
class Step:
    index: int
    sources: list  # the propagators new in this window, in inversion order

    @property
    def n_new(self):
        return len(self.sources)

    @property
    def n_pairs(self):
        return sum(len(s.partners) for s in self.sources)


def build_schedule(h, stride, n_steps, origin=ZERO):
    """Windows 0..n_steps. Each new source is paired with every source already
    available (previous window + earlier sources of this window) that sits at a
    separation in stride*G."""
    offsets = window_offsets(h)
    separations = {scale(stride, g) for g in SIGN_VECTORS}

    steps = []
    previous_window = []
    for k in range(n_steps + 1):
        window = [add(origin, scale(stride, add(scale(k, h), a))) for a in offsets]
        available = list(previous_window)
        new_sources = []
        for p in window:
            if p in available:           # the one point shared with window k-1
                continue
            partners = [q for q in available if sub(p, q) in separations]
            new_sources.append(Source(p, partners))
            available.append(p)
        steps.append(Step(k, new_sources))
        previous_window = window
    return steps


def all_positions(steps):
    return [s.position for step in steps for s in step.sources]


def all_pairs(steps):
    return [(q, s.position) for step in steps for s in step.sources for q in s.partners]


def check_complete(steps, stride):
    """Brute force: every pair of scheduled sources at separation stride*G must be
    in the schedule exactly once. Fails if the window logic ever needs a
    propagator that was already dropped."""
    separations = {scale(stride, g) for g in SIGN_VECTORS}
    positions = all_positions(steps)
    assert len(set(positions)) == len(positions), "a propagator is scheduled twice"

    expected = {unordered(p, q) for p, q in itertools.combinations(positions, 2)
                if sub(p, q) in separations}
    scheduled = [unordered(p, q) for p, q in all_pairs(steps)]
    assert len(set(scheduled)) == len(scheduled), "a pair is scheduled twice"
    missing = expected - set(scheduled)
    assert not missing, f"{len(missing)} pairs at |y|=2n are not scheduled"
    assert set(scheduled) == expected


def max_steps_without_wrap(h, stride, lattice, origin=ZERO, cap=10000):
    """Largest n_steps for which no two sources land on the same lattice site
    after periodic wrapping, i.e. roughly one lap around the lattice."""
    offsets = window_offsets(h)
    seen = set()
    for k in range(cap):
        window = {wrap(add(origin, scale(stride, add(scale(k, h), a))), lattice)
                  for a in offsets}
        new = window if k == 0 else window - {wrap(add(origin, scale(stride * (k - 1), h)), lattice)}
        if new & seen:
            return k - 1
        seen |= new
    return cap


# =====================================================================
# Several chains: the input file of hlbl_hypercube
# =====================================================================
# Same grammar and error messages as `hlbl_hypercube --in`. timing and
# random_fields are checked and ignored.

@dataclass
class Chain:
    """Windows 0..steps of the schedule from `start` in direction `direction`.
    start, dir and stride are required."""
    start: tuple = ZERO
    direction: tuple = ZERO
    stride: int = 0
    steps: int = -1            # -1: as many as fit before sources wrap


@dataclass
class Source2p2:
    """One 2+2 source: after its first solve in the run, the 2+2 pieces of
    every target. Global sites in [0, L)."""
    source: tuple = ZERO
    targets: list = field(default_factory=list)
    line: int = 0              # line of the input file, for error messages


@dataclass
class Input:
    """Required keys are None (or empty) when not given; see check_required()."""
    chains: list = field(default_factory=list)
    sources_2p2: list = field(default_factory=list)  # optional: `2p2` lines
    lattice: tuple = None
    procs: tuple = None
    cache: str = None
    out: str = None
    muon_mass: float = None        # MeV
    lattice_spacing: float = None  # fm
    # optional, absolute paths (README_sparse.md): the 4pt list (cached
    # propagators keep only its sites) and the 2+2 list (offsets from the
    # source, shared by all 2p2 lines)
    sparse_4pt_sites: str = None
    sparse_2p2_sites: str = None


class InputError(ValueError):
    """A bad input file; the message starts with `file:line:`."""


def _int(text):
    t = text.strip()
    if not re.fullmatch(r"[+-]?[0-9]+", t):
        raise ValueError(f"not an integer: '{t}'")
    return int(t)


def _float(text):
    """Decimal notation only, like the C++ parser: no inf, nan, hex or '_'."""
    t = text.strip()
    if not re.fullmatch(r"[0-9+\-.eE]+", t):
        raise ValueError(f"not a number: '{t}'")
    try:
        return float(t)
    except ValueError:
        raise ValueError(f"not a number: '{t}'") from None


def _positive(text, name, unit):
    v = _float(text)
    if not math.isfinite(v) or v <= 0:
        raise ValueError(f"{name} must be a positive number ({unit})")
    return v


def _bool(text):
    t = text.strip().lower()
    if t in ("yes", "on", "true", "1"):
        return True
    if t in ("no", "off", "false", "0"):
        return False
    raise ValueError(f"not a yes/no value: '{text.strip()}'")


def parse_vec4(text):
    """'a,b,c,d' (commas or blanks)"""
    words = text.replace(",", " ").split()
    if len(words) != 4:
        raise ValueError(f"expected 4 integers: '{text}'")
    return tuple(_int(w) for w in words)


def validate_chain(c):
    """Raises ValueError unless the direction is a sign vector, the stride is
    positive and steps >= -1."""
    if any(d not in (1, -1) for d in c.direction):
        raise ValueError("dir must be a sign vector (+-1,+-1,+-1,+-1)")
    if c.stride <= 0:
        raise ValueError("stride must be positive")
    if c.steps < -1:
        raise ValueError("steps must be >= 0 (or auto)")


def _parse_chain(tokens):
    c = Chain()
    seen = set()
    for token in tokens:
        if "=" not in token:
            raise ValueError(f"expected key=value, got '{token}'")
        key, value = token.split("=", 1)
        if key in seen:
            raise ValueError(f"chain key '{key}' given twice")
        seen.add(key)
        if key == "start":
            c.start = parse_vec4(value)
        elif key == "dir":
            c.direction = parse_vec4(value)
        elif key == "stride":
            c.stride = _int(value)
        elif key == "steps":
            c.steps = -1 if value == "auto" else _int(value)
        else:
            raise ValueError(f"unknown chain key '{key}'")
    for required in ("start", "dir", "stride"):
        if required not in seen:
            raise ValueError(f"chain needs {required}=")
    validate_chain(c)
    return c


def _parse_targets(text):
    """'(t,x,y,z),(t,x,y,z),...'"""
    def bad():
        return ValueError(f"targets must be (t,x,y,z),(t,x,y,z),...: '{text}'")

    targets = []
    i = 0
    while True:
        if i >= len(text) or text[i] != "(":
            raise bad()
        close = text.find(")", i)
        if close < 0:
            raise bad()
        inner = text[i + 1:close]
        if "(" in inner:
            raise bad()
        targets.append(parse_vec4(inner))
        i = close + 1
        if i == len(text):
            return targets
        if text[i] != ",":
            raise bad()
        i += 1


def _parse_2p2(tokens):
    """`2p2 source=t,x,y,z targets=(t,x,y,z),...`; `tokens` are the words
    after "2p2"."""
    g = Source2p2()
    seen = set()
    for token in tokens:
        if "=" not in token:
            raise ValueError(f"expected key=value, got '{token}'")
        key, value = token.split("=", 1)
        if key in seen:
            raise ValueError(f"2p2 key '{key}' given twice")
        seen.add(key)
        if key == "source":
            g.source = parse_vec4(value)
        elif key == "targets":
            g.targets = _parse_targets(value)
        else:
            raise ValueError(f"unknown 2p2 key '{key}'")
    for required in ("source", "targets"):
        if required not in seen:
            raise ValueError(f"2p2 needs {required}=")
    targets = set()
    for t in g.targets:
        if t in targets:
            raise ValueError(f"2p2 target {fmt_vec4(t)} given twice")
        targets.add(t)
    return g


def _check_inside(p, lattice, what):
    if any(not 0 <= x < L for x, L in zip(p, lattice)):
        raise ValueError(f"2p2 {what} {fmt_vec4(p)} is outside the lattice {fmt_vec4(lattice)}")


def _set_global(inp, key, value):
    v = value.strip()
    if key == "cache":
        if v not in ("device", "host"):
            raise ValueError("cache must be device or host")
        inp.cache = v
    elif key == "random_fields":
        _bool(v)
    elif key == "out":
        inp.out = v or None
    elif key == "timing":
        pass
    elif key == "muon_mass":
        inp.muon_mass = _positive(v, key, "MeV")
    elif key == "lattice_spacing":
        inp.lattice_spacing = _positive(v, key, "fm")
    elif key == "lattice":
        inp.lattice = parse_vec4(v)
    elif key == "procs":
        inp.procs = parse_vec4(v)
    elif key == "sparse_4pt_sites":
        if not v.startswith("/"):
            raise ValueError("sparse_4pt_sites must be an absolute path")
        inp.sparse_4pt_sites = v
    elif key == "sparse_2p2_sites":
        if not v.startswith("/"):
            raise ValueError("sparse_2p2_sites must be an absolute path")
        inp.sparse_2p2_sites = v
    else:
        raise ValueError(f"unknown option '{key}'")


def parse_input(text, name="input"):
    """The chains and options of an input file. Raises InputError."""
    inp = Input()
    for number, line in enumerate(text.splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            words = line.split()
            if words[0] == "chain":
                inp.chains.append(_parse_chain(words[1:]))
            elif words[0] == "2p2":
                g = _parse_2p2(words[1:])
                if any(other.source == g.source for other in inp.sources_2p2):
                    raise ValueError(f"2p2 source {fmt_vec4(g.source)} given twice")
                g.line = number
                inp.sources_2p2.append(g)
            elif "=" in line:   # `key = value`, `key=value`
                key, value = line.split("=", 1)
                _set_global(inp, key.strip(), value)
            else:               # `key value`
                _set_global(inp, words[0], line[len(words[0]):])
        except ValueError as e:
            raise InputError(f"{name}:{number}: {e}") from None
    # 2+2 sites need the lattice, which may come after them; without one,
    # check_required() reports it missing
    if inp.lattice is not None:
        for g in inp.sources_2p2:
            try:
                _check_inside(g.source, inp.lattice, "source")
                for t in g.targets:
                    _check_inside(t, inp.lattice, "target")
            except ValueError as e:
                raise InputError(f"{name}:{g.line}: {e}") from None
    return inp


def parse_input_file(path):
    with open(path) as f:
        return parse_input(f.read(), path)


def check_required(inp, name):
    """Raises InputError ("<name>: missing ...") unless `inp` has chain lines,
    lattice, procs, muon_mass, lattice_spacing, out and cache."""
    missing = [key for key, given in (
        ("chain lines", inp.chains), ("lattice", inp.lattice), ("procs", inp.procs),
        ("muon_mass", inp.muon_mass), ("lattice_spacing", inp.lattice_spacing),
        ("out", inp.out), ("cache", inp.cache)) if not given]
    if missing:
        raise InputError(f"{name}: missing {', '.join(missing)}")


def footprint(steps, lattice):
    """What a chain touches: the wrapped source positions, as {position: window
    that solves it}, and the wrapped unordered pairs."""
    sources, pairs = {}, set()
    for step in steps:
        for src in step.sources:
            p = wrap(src.position, lattice)
            sources.setdefault(p, step.index)
            for q in src.partners:
                pairs.add(unordered(p, wrap(q, lattice)))
    return sources, pairs


MAX_OVERLAP_LINES = 20     # pairs of chains listed
MAX_SHARED_SOURCES = 10    # shared sources listed per pair of chains


def fmt_vec4(v):
    return "(" + ",".join(str(x) for x in v) + ")"


def overlap_report(footprints):
    """The overlap warning, from each chain's footprint(): the sources and pairs
    in more than one chain, and per pair of chains the first shared sources
    with the window of each chain that solves them. Empty if there is no
    overlap. Same lines as hlbl_hypercube."""
    source_count, pair_count = Counter(), Counter()
    for sources, pairs in footprints:
        source_count.update(sources.keys())
        pair_count.update(pairs)
    n_sources = sum(1 for n in source_count.values() if n > 1)
    n_pairs = sum(1 for n in pair_count.values() if n > 1)
    if not n_sources and not n_pairs:
        return []
    lines = [f"WARNING: {n_sources} source positions are in more than one chain "
             f"(solved once per chain) and {n_pairs} pairs are computed in more "
             f"than one chain"]
    shown = more = 0
    for (i, (si, pi)), (j, (sj, pj)) in itertools.combinations(enumerate(footprints), 2):
        shared = sorted(si.keys() & sj.keys())
        np_ = len(pi & pj)
        if not shared and not np_:
            continue
        if shown >= MAX_OVERLAP_LINES:
            more += 1
            continue
        shown += 1
        lines.append(f"chains {i} and {j} share {len(shared)} sources and {np_} pairs")
        for pos in shared[:MAX_SHARED_SOURCES]:
            lines.append(f"  source {fmt_vec4(pos)} in window {si[pos]} of chain {i} "
                         f"and window {sj[pos]} of chain {j}")
        if len(shared) > MAX_SHARED_SOURCES:
            lines.append(f"  ... and {len(shared) - MAX_SHARED_SOURCES} more sources")
    if more:
        lines.append(f"... and {more} more pairs of chains")
    return lines


MAX_SITES_2P2 = 10         # sites listed per 2+2 warning


@dataclass
class Plan2p2:
    """Which solves are followed by the 2+2 pieces: the first solve, in run
    order (chains, windows, solve order), of each 2+2 source; sites compared
    wrapped onto the lattice. As plan_2p2() in src/schedule.cpp."""
    at: list           # per chain: {unwrapped solve position: 2+2 source index}
    not_sources: list  # (wrapped site, chain, window): first solves of no 2+2 source
    unsolved: list     # indices of 2+2 sources no chain solves


def plan_2p2(schedules, sources, lattice):
    index = {}
    for i, s in enumerate(sources):
        index.setdefault(wrap(s, lattice), i)
    plan = Plan2p2([{} for _ in schedules], [], [])
    solved = set()
    for c, steps in enumerate(schedules):
        for step in steps:
            for src in step.sources:
                p = wrap(src.position, lattice)
                if p in solved:          # not the first solve
                    continue
                solved.add(p)
                if p in index:
                    plan.at[c].setdefault(src.position, index[p])
                else:
                    plan.not_sources.append((p, c, step.index))
    plan.unsolved = [i for i, s in enumerate(sources) if wrap(s, lattice) not in solved]
    return plan


def report_2p2(plan, sources):
    """The warnings about a Plan2p2 of the 2+2 sources `sources`; empty
    without sources or without anything to warn about. Same lines as
    report_2p2() in src/schedule.cpp."""
    lines = []
    if not sources:
        return lines
    n = len(plan.not_sources)
    if n:
        lines.append(f"WARNING: {n} solved source positions are not 2+2 sources "
                     f"(no 2+2 computed for them)")
        for p, chain, window in plan.not_sources[:MAX_SITES_2P2]:
            lines.append(f"  {fmt_vec4(p)} in window {window} of chain {chain}")
        if n > MAX_SITES_2P2:
            lines.append(f"  ... and {n - MAX_SITES_2P2} more")
    n = len(plan.unsolved)
    if n:
        lines.append(f"WARNING: {n} 2+2 sources are not solved by any chain "
                     f"(no 2+2 computed for them)")
        for i in plan.unsolved[:MAX_SITES_2P2]:
            lines.append(f"  {fmt_vec4(sources[i])}")
        if n > MAX_SITES_2P2:
            lines.append(f"  ... and {n - MAX_SITES_2P2} more")
    return lines


# =====================================================================
# Placeholders for the expensive parts
# =====================================================================

@dataclass(frozen=True)
class Propagator:
    """Stand-in. A real one holds, per flavor, (12, volume, 12) complex:
    12 spin-color point sources x sink spinor-color at every site."""
    site: tuple


def invert_propagator(site):
    """Placeholder for 12 * N_FLAVORS solves from a point source at `site`
    (the production `invert-y` block)."""
    return Propagator(site)


def kernel_sum(prop_x, prop_y, yv, flavor):
    """Placeholder for dzu/dzsu + the 4-point contraction summed against the QED
    kernel (the production `kernel-sum` region), source at x, y = yv."""
    return 0.0


# =====================================================================
# Running the schedule, with a propagator cache
# =====================================================================

class PropagatorCache:
    """Holds propagators; evicts one as soon as its last pair has been done."""

    def __init__(self, pending):
        self.pending = Counter(pending)  # position -> pairs still to do
        self.props = {}
        self.peak = 0

    def add(self, position, prop):
        self.props[position] = prop
        self.peak = max(self.peak, len(self.props))

    def __getitem__(self, position):
        return self.props[position]

    def pair_done(self, p, q):
        for pos in (p, q):
            self.pending[pos] -= 1
            if self.pending[pos] == 0:
                del self.props[pos]


@dataclass
class RunStats:
    n_propagators: int = 0
    n_solves: int = 0
    n_pairs: int = 0
    n_kernel_sums: int = 0
    peak_cache: int = 0
    per_step: list = field(default_factory=list)  # (step, new, pairs, cache after)


def run(steps, lattice):
    """Runs the schedule as the driver does: each source is contracted right
    after its solve."""
    pending = Counter()
    for older, newer in all_pairs(steps):
        pending[older] += 1
        pending[newer] += 1
    cache = PropagatorCache(pending)
    stats = RunStats()

    def invert(position):
        cache.add(position, invert_propagator(wrap(position, lattice)))
        stats.n_propagators += 1
        stats.n_solves += N_SPIN_COLOR * N_FLAVORS

    def contract(older, newer):
        yv = sub(newer, older)  # (+-n, +-n, +-n, +-n)
        for flavor in range(N_FLAVORS):
            kernel_sum(cache[older], cache[newer], yv, flavor)
            stats.n_kernel_sums += 1
        stats.n_pairs += 1
        cache.pair_done(older, newer)

    for k, step in enumerate(steps):
        for src in step.sources:
            invert(src.position)
            for q in src.partners:
                contract(q, src.position)
        stats.per_step.append((k, step.n_new, step.n_pairs, len(cache.props)))

    assert not cache.props, "propagators left in the cache after the last pair"
    stats.peak_cache = cache.peak
    return stats


def combine_stats(parts):
    """The RunStats of chains run one after the other with one cache: the counts
    add up, the cache peak is the largest (the cache is empty between chains)."""
    if len(parts) == 1:
        return parts[0]
    total = RunStats()
    for st in parts:
        total.n_propagators += st.n_propagators
        total.n_solves += st.n_solves
        total.n_pairs += st.n_pairs
        total.n_kernel_sums += st.n_kernel_sums
    total.peak_cache = max(st.peak_cache for st in parts)
    return total


# =====================================================================
# Reports
# =====================================================================

def print_pairs(steps, k, origin, stride):
    """The pairs closed in window k, in units of the stride relative to origin
    (same layout as the hand-written table)."""
    def rel(p):
        return tuple((x - o) // stride for x, o in zip(p, origin))

    step = steps[k]
    print(f"\nwindow {k}: {step.n_new} new propagators, {step.n_pairs} pairs (units of stride)")
    print(f"  {'new offset':<20} pairs with already available offsets")
    for src in step.sources:
        partners = ", ".join(str(rel(q)) for q in sorted(src.partners))
        print(f"  {str(rel(src.position)):<20} [{len(src.partners)}] {partners}")


def print_orientations(pairs):
    """How often each of the 8 orientations +-g of y is sampled, for a list of
    (older, newer) pairs."""
    counts = Counter()
    for older, newer in pairs:
        g = tuple(1 if c > 0 else -1 for c in sub(newer, older))
        counts[max(g, scale(-1, g))] += 1
    print("\norientation balance, y ~ +-g:")
    for g in sorted(counts):
        print(f"  {str(g):<20} {counts[g]}")


def read_site_list(path, lattice):
    """The 4pt list of a file ("t x y z" per line, blanks or commas, '#'
    comments), as four arrays (t, x, y, z). Checks it like hlbl_hypercube:
    sites on the lattice, distinct, at least one. Raises ValueError
    ("path:line: ...")."""
    T, X, Y, Z = lattice
    seen = bytearray(T * X * Y * Z)
    coords = tuple(array.array("h") for _ in range(4))
    with open(path) as f:
        for number, line in enumerate(f, 1):
            words = line.split("#", 1)[0].replace(",", " ").split()
            if not words:
                continue
            if len(words) != 4:
                raise ValueError(f"{path}:{number}: expected 't x y z'")
            try:
                t, x, y, z = (int(w) for w in words)
            except ValueError:
                raise ValueError(f"{path}:{number}: not an integer") from None
            if not (0 <= t < T and 0 <= x < X and 0 <= y < Y and 0 <= z < Z):
                raise ValueError(f"{path}:{number}: site ({t},{x},{y},{z}) outside the lattice")
            i = ((t * X + x) * Y + y) * Z + z
            if seen[i]:
                raise ValueError(f"{path}:{number}: site ({t},{x},{y},{z}) listed twice")
            seen[i] = 1
            for c, v in zip(coords, (t, x, y, z)):
                c.append(v)
    if not coords[0]:
        raise ValueError(f"{path}: no sites")
    return coords


def count_entries(path):
    """Entries of a site file: its lines without blanks and '#' comments."""
    with open(path) as f:
        return sum(1 for line in f if line.split("#", 1)[0].strip())


def sites_per_rank(coords, lattice, grid):
    """(fewest, most) sites of the list `coords` (read_site_list) on a rank of
    the process grid `grid`."""
    owners = [[c // (L // P) for c in range(L)] for L, P in zip(lattice, grid)]
    count = Counter(zip(*(map(o.__getitem__, c) for o, c in zip(owners, coords))))
    return (min(count.values()) if len(count) == math.prod(grid) else 0), max(count.values())


def find_process_grid(lattice, ranks, local_multiple):
    """An MPI grid (PT,PX,PY,PZ) with product `ranks` such that every local extent
    is a multiple of local_multiple = (T, X/Y/Z). Among the valid grids, the one
    with the most even local box. None if there is none."""
    mt, mx = local_multiple
    best = None
    divisors = [d for d in range(1, ranks + 1) if ranks % d == 0]
    for grid in itertools.product(divisors, repeat=4):
        if math.prod(grid) != ranks:
            continue
        local = [L // P for L, P in zip(lattice, grid)]
        if any(L % P for L, P in zip(lattice, grid)):
            continue
        if local[0] % mt or any(l % mx for l in local[1:]):
            continue
        spread = max(local) / min(local)
        if best is None or spread < best[0]:
            best = (spread, grid)
    return None if best is None else best[1]


def loglog(x, points):
    """y at x from (x, y) points sorted by x (at least two, distinct x): linear
    in log-log between neighbouring points; below the first point its y (the
    measured floor), above the last point the line through the last two."""
    if x <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1:
            break
    return y0 * (y1 / y0) ** (math.log(x / x0) / math.log(x1 / x0))


def solver_lattice(lattice):
    """The lattice of SOLVER_MEASURED nearest in volume to `lattice`."""
    return min(SOLVER_MEASURED, key=lambda L: abs(math.log(math.prod(L) / math.prod(lattice))))


def solver_measured(lattice, local_sites, column):
    """time_invert at this local volume on solver_lattice(lattice), by loglog()
    (column of SOLVER_MEASURED: 0 device GiB, 1 host GiB, 2 invert-y s, 3 setup
    s)."""
    rows = SOLVER_MEASURED[solver_lattice(lattice)]
    return loglog(local_sites, sorted((v, row[column]) for v, row in rows.items()))


# (4pt list sites per rank, s per pair) of every sparse run: the pair time
# depends only on the sites per rank, whatever the node count
PAIR_POINTS = sorted((sites / (SPARSE_RANKS_PER_NODE * nodes), t)
                     for nodes, row in SPARSE_4PT_S.items()
                     for sites, t in zip(SPARSE_4PT_SITES, row))


def pair_seconds(sites_per_rank):
    """Measured time of one pair (kernel sum, both flavours) at this many 4pt
    list sites per rank, by loglog()."""
    return loglog(sites_per_rank, PAIR_POINTS)


def seconds_2p2(local_sites, entries_per_rank):
    """Measured time of one 2+2 source (16 targets) at this local volume and
    this many 2+2 list entries per rank: loglog() in the entries at each
    measured local volume, then in the local volume."""
    points = []
    for nodes, row in SPARSE_2P2_S.items():
        local = SPARSE_VOLUME / (SPARSE_RANKS_PER_NODE * nodes)
        at_local = sorted((local / f, t) for f, t in zip(SPARSE_F, row))
        points.append((local, loglog(entries_per_rank, at_local)))
    return loglog(local_sites, sorted(points))


def memory_report(peak, lattice, procs, precision,
                  gpu_mem_gb, host_mem_gb, gpus_per_node,
                  nodes_scan, local_multiple, solver_gb=None, reserve_gb=0.0,
                  stack=(KERNEL_STACK_BYTES, GPU_SMS, GPU_THREADS_PER_SM),
                  solver_host_gb=None, cache_mode="device",
                  stack_2p2=None, max_targets_2p2=0, sites_4pt=None, sites_2p2=0):
    """Prints the memory per rank on `procs`, term by term, and per node count.
    Returns the need and the budget per rank, in bytes, of the run on `procs`
    with `cache_mode`, and the fit per node count of the table. peak: the
    positions cached at once; stack_2p2: stack per thread of the 2+2 kernels,
    None without 2p2 lines; max_targets_2p2: the largest target list;
    sites_4pt: the 4pt list (read_site_list) or None; sites_2p2: the entries
    of the 2+2 list, 0 without; solver_gb, solver_host_gb: None for the
    measured QUDA device and solver host memory."""
    volume = math.prod(lattice)
    bytes_complex = 16 if precision == "double" else 8
    kept_sites = volume if sites_4pt is None else len(sites_4pt[0])
    site_bytes = N_FLAVORS * N_SPIN_COLOR * N_SPIN_COLOR * bytes_complex  # one site of a position
    # the driver reserves the largest stack of the kernels launched
    stack_bytes = stack[0] if stack_2p2 is None else max(stack[0], stack_2p2)
    lmax = max(lattice)

    def rank_sites(grid, ranks):
        """(fewest, most) sites of a cached position on a rank."""
        if sites_4pt is None or grid is None:
            return kept_sites / ranks, kept_sites / ranks
        return sites_per_rank(sites_4pt, lattice, grid)

    def buffers_2p2(ranks):
        """compute_2p2_gpu's device buffers per rank, bytes: Pi (16 doubles per
        local site), P1, P234 and the targets; with 2+2 lists also SparsePi
        (140 B per own listed site, at most min(V_local, N), and 144 B per
        site of a section of ceil(N/P)). 0 without 2+2."""
        if not max_targets_2p2:
            return 0.0
        n = max_targets_2p2
        b = (16 * volume / ranks + 64 * lmax + 5 * 64 * n) * 8 + 16 * n
        if sites_2p2:
            b += 140 * min(volume // ranks, sites_2p2) + 144 * -(-sites_2p2 // ranks)
        return b

    def model(ranks, grid):
        """Per rank, bytes: one cached position on the rank with the most sites
        (block), the device memory beside the cache by term, and the host
        memory beside the cache."""
        local = volume // ranks
        quda = solver_gb if solver_gb is not None else solver_measured(lattice, local, 0)
        device = {  # a sparse cache needs one full position per rank as the solve target
            "solve target": site_bytes * local if sites_4pt is not None else 0.0,
            "QUDA": quda * GB,
            "kernel stack": stack_bytes * stack[1] * stack[2],
            "2+2 buffers": buffers_2p2(ranks),
            "reserve": reserve_gb * GB}
        if solver_host_gb is not None:
            host = solver_host_gb * GB
        else:   # time_invert's less what only cvc allocates
            host = solver_measured(lattice, local, 1) * GB - CVC_HOST_BYTES_PER_SITE * local
        return site_bytes * rank_sites(grid, ranks)[1], device, host

    def fit(block, device, host):
        """GPU: cache and the rest on the device. host: cache in pinned host
        memory beside the solver's, the device holds the rest and three blocks
        (two staging slots and the solve target, or with a sparse cache the
        block the solve target is sparsened into). -: neither."""
        rest = sum(device.values())
        if peak * block + rest <= gpu_mem_gb * GB and host <= host_mem_gb * GB:
            return "GPU"
        if 3 * block + rest <= gpu_mem_gb * GB and peak * block + host <= host_mem_gb * GB:
            return "host"
        return "-"

    # ---- the run on `procs`: every term, then the sums
    ranks = math.prod(procs)
    local = volume // ranks
    block, device, host = model(ranks, procs)
    fewest, most = rank_sites(procs, ranks)
    ref = "x".join(map(str, solver_lattice(lattice)))
    if sites_4pt is not None:
        sites = f"{most:,} list sites (fewest on a rank {fewest:,})"
    else:
        sites = f"{most:,.0f} sites"
    terms = {
        "cache": (peak * block, f"{peak} positions x {site_bytes} B x {sites}"),
        "3 blocks": (3 * block, f"3 x {site_bytes} B x {most:,.0f} sites"),
        "solve target": (device["solve target"], f"{site_bytes} B x {local:,} local sites"),
        "QUDA": (device["QUDA"], "--solver-gb" if solver_gb is not None else f"time_invert, {ref}"),
        "kernel stack": (device["kernel stack"],
                         f"{stack_bytes} B x {stack[1]} SMs x {stack[2]} threads"),
        "2+2 buffers": (device["2+2 buffers"], f"Pi, P1, P234 of {max_targets_2p2} targets"
                        + (f", {sites_2p2:,} Pi rows" if sites_2p2 else "")),
        "reserve": (device["reserve"], "--reserve-gb"),
        "solver host": (host, "--solver-host-gb" if solver_host_gb is not None else
                        f"time_invert MaxRSS, {ref}, less {CVC_HOST_BYTES_PER_SITE} B x {local:,}")}
    on_gpu = cache_mode == "device"
    gpu_keys = ["cache" if on_gpu else "3 blocks"] + [k for k, b in device.items() if b]
    host_keys = ["solver host"] if on_gpu else ["cache", "solver host"]

    print("\n" + "=" * 78)
    print(f"MEMORY per rank [GiB]: procs {'x'.join(map(str, procs))}, {ranks} ranks, "
          f"cache = {cache_mode}")
    print("=" * 78)
    for key in dict.fromkeys(["cache"] + gpu_keys + host_keys):
        b, text = terms[key]
        print(f"  {key:<13} {b / GB:7.2f}  {text}")
    need = {}
    for name, keys, budget in (("GPU ", gpu_keys, gpu_mem_gb), ("host", host_keys, host_mem_gb)):
        need[name] = sum(terms[k][0] for k in keys)
        values = " + ".join(f"{terms[k][0] / GB:.2f}" for k in keys) + " = " if len(keys) > 1 else ""
        print(f"  {name} = {' + '.join(keys)}")
        print(f"       = {values}{need[name] / GB:.2f} of {budget:g}")

    # ---- per node count
    print(f"\n  per node count ({gpus_per_node} ranks per node); total: all on the GPU; "
          f"fits: GPU, host (cache in host memory) or -")
    header = f"  {'nodes':>5} {'ranks':>5}  {'grid':<10} {'QUDA':>6}"
    if sites_4pt is not None:
        header += f"  {'sites/rank min':>14} {'max':>9}"
    print(header + f"  {'cache':>6} {'total':>6} {'fits':>4}")
    fits = {}
    for nodes in sorted(set(nodes_scan) | {ranks // gpus_per_node}):
        r = nodes * gpus_per_node
        grid = find_process_grid(lattice, r, local_multiple)
        blk, dev, hst = model(r, grid)
        # no process grid -> the solver cannot run there, whatever the memory says
        fits[nodes] = "-" if grid is None else fit(blk, dev, hst)
        grid_s = "none" if grid is None else "x".join(map(str, grid))
        line = f"  {nodes:>5} {r:>5}  {grid_s:<10} {dev['QUDA'] / GB:>6.2f}"
        if sites_4pt is not None:
            line += "  {:>14,.0f} {:>9,.0f}".format(*rank_sites(grid, r))
        print(line + f"  {peak * blk / GB:>6.1f} {(peak * blk + sum(dev.values())) / GB:>6.1f}"
                     f" {fits[nodes]:>4}")

    return {"ranks": ranks, "gpu_need": need["GPU "], "gpu_have": gpu_mem_gb * GB,
            "host_need": need["host"], "host_have": host_mem_gb * GB}, fits


def cost_report(stats, configs, lattice, procs, gpus_per_node, fits,
                kept_sites, entries_2p2, t_invert, t_kernel_sum, t_setup,
                n_2p2=0, n_targets_2p2=0, t_2p2=None):
    """Prints the run time per config on `procs`, term by term, and per node
    count. `stats`: the totals of the input file's chains. n_2p2: the 2+2
    sources computed (plan_2p2), with n_targets_2p2 targets in all.
    kept_sites: the sites of a cached position (the 4pt list; V without
    one); entries_2p2: the 2+2 list's entries (V without one). The t_*
    arguments replace the measured model on `procs` (None: the model); fits:
    the fit per node count, from memory_report."""
    volume = math.prod(lattice)
    ranks = math.prod(procs)
    nodes = ranks / gpus_per_node
    counts = (1, stats.n_propagators, stats.n_pairs, n_2p2)
    n_terms = 4 if n_2p2 else 3

    def model(r):
        """Measured (setup, invert-y, pair, 2+2) seconds on r ranks."""
        local = volume // r
        return (solver_measured(lattice, local, 3), solver_measured(lattice, local, 2),
                pair_seconds(kept_sites / r),
                seconds_2p2(local, entries_2p2 / r) if n_2p2 else 0.0)

    # ---- the run on `procs`: every term, then the sum
    given = (t_setup, t_invert, None if t_kernel_sum is None else 2 * t_kernel_sum, t_2p2)
    t = [m if g is None else g for m, g in zip(model(ranks), given)]
    ref = "x".join(map(str, solver_lattice(lattice)))
    sources = (("t_setup", "--t-setup", f"time_invert, {ref}, {volume // ranks:,} local sites"),
               ("t_invert", "--t-invert", "time_invert, 24 solves"),
               ("t_pair", "2 x --t-kernel-sum",
                f"sparse runs, {kept_sites / ranks:,.0f} 4pt sites per rank"),
               ("t_2p2", "--t-2p2",
                f"sparse runs, 16 targets, {entries_2p2 / ranks:,.0f} 2+2 sites per rank"))
    print("\n" + "=" * 78)
    print(f"RUN TIME per config [s]: procs {'x'.join(map(str, procs))}, {nodes:g} nodes")
    print("=" * 78)
    print(f"  {stats.n_propagators} propagators ({stats.n_solves} solves), {stats.n_pairs} pairs "
          f"({stats.n_kernel_sums} kernel sums)"
          + (f", {n_2p2} 2+2 sources ({n_targets_2p2} targets)" if n_2p2 else ""))
    for i, (name, option, measured) in enumerate(sources[:n_terms]):
        print(f"  {name:<9} {t[i]:>9.4g}  {measured if given[i] is None else option}")
    parts = [c * x for c, x in zip(counts, t)][:n_terms]
    total = sum(parts)
    print("  t = t_setup + N_prop x t_invert + N_pair x t_pair"
          + (" + N_2p2 x t_2p2" if n_2p2 else ""))
    print(f"    = {t[0]:.4g}" + "".join(f" + {c} x {x:.4g}"
                                    for c, x in zip(counts[1:n_terms], t[1:n_terms])))
    print(f"    = {' + '.join(f'{v:,.0f}' for v in parts)} = {total:,.0f} s = "
          f"{total / 3600:.2f} h -> {nodes * total / 3600:.2f} node-h")
    if configs != 1:
        print(f"  {configs} configs: {configs * nodes * total / 3600:,.1f} node-h")

    # ---- per node count, the model only
    print(f"\n  per node count (model only)")
    header = f"  {'nodes':>5} {'ranks':>5} {'setup':>8} {'invert-y':>9} {'pair':>8}"
    if n_2p2:
        header += f" {'2+2':>8}"
    print(header + f" {'h/config':>9} {'node-h':>8} {'fits':>5}")
    for n in sorted(fits):
        r = n * gpus_per_node
        m = model(r)
        total = sum(c * x for c, x in zip(counts, m))
        line = f"  {n:>5} {r:>5} {m[0]:>8.1f} {m[1]:>9.2f} {m[2]:>8.4g}"
        if n_2p2:
            line += f" {m[3]:>8.4g}"
        print(line + f" {total / 3600:>9.2f} {n * total / 3600:>8.2f} {fits[n]:>5}")


# =====================================================================
# main
# =====================================================================

def main():
    p = argparse.ArgumentParser(
        description="Plans an hlbl_hypercube run: schedules, memory and cost of its input file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    g = p.add_argument_group("schedule")
    g.add_argument("--in", dest="input", metavar="FILE", required=True,
                   help="input file of hlbl_hypercube (scripts/input/hlbl.input.example)")

    g = p.add_argument_group("machine")
    g.add_argument("--gpus-per-node", type=int, default=4)
    g.add_argument("--gpu-mem-gb", type=float, default=GPU_MEM_GB,
                   help="per GPU, as nvidia-smi memory.total (GH200: 97871 MiB)")
    g.add_argument("--host-mem-gb", type=float, default=120.0, help="per rank (GH200 Grace)")
    g.add_argument("--gpu-sms", type=int, default=GPU_SMS,
                   help="multiProcessorCount of the GPU (deviceQuery)")
    g.add_argument("--gpu-threads-per-sm", type=int, default=GPU_THREADS_PER_SM,
                   help="maxThreadsPerMultiProcessor of the GPU (deviceQuery)")
    g.add_argument("--precision", choices=("double", "single"), default="double",
                   help="storage precision of cached propagators")
    g.add_argument("--nodes-scan", type=int, nargs="*", default=[1, 2, 4, 8, 16, 32, 64],
                   help="node counts for the memory and cost tables")
    g.add_argument("--local-multiple", type=int, nargs=2, default=[32, 16], metavar=("T", "XYZ"),
                   help="local extents must be multiples of these (production MG blocking); "
                        "1 1 to disable")

    g = p.add_argument_group("solver memory beside the cache (per rank, see 'Memory model')")
    g.add_argument("--solver-gb", type=float, default=None,
                   help="QUDA's peak allocation per rank; default: measured (SOLVER_MEASURED)")
    g.add_argument("--kernel-stack-bytes", type=int, default=KERNEL_STACK_BYTES,
                   help="stack per thread of the 4-point kernel, reserved for every thread "
                        "slot of the GPU: the STACK column of ker_4pt_contraction in "
                        "`cuobjdump --dump-resource-usage build/hlbl_hypercube`")
    g.add_argument("--kernel-stack-bytes-2p2", type=int, default=KERNEL_STACK_BYTES_2P2,
                   help="stack per thread of the 2+2 kernels (with 2p2 lines): the STACK "
                        "column of kernel_p20/p21/p3/p4; the larger of the two stacks counts")
    g.add_argument("--reserve-gb", type=float, default=0.0,
                   help="flat extra per rank (CUDA context, cuBLAS and MPI buffers)")
    g.add_argument("--solver-host-gb", type=float, default=None,
                   help="host memory per rank beside the cache; default: time_invert's "
                        "MaxRSS (SOLVER_MEASURED) less cvc's clover term and gauge copy")

    g = p.add_argument_group("cost (seconds; default: the measurements, see 'Run-time model'; "
                             "for the file's process grid)")
    g.add_argument("--t-invert", type=float, default=None,
                   help="per source position, all flavors (the invert-y timer)")
    g.add_argument("--t-kernel-sum", type=float, default=None,
                   help="per kernel-sum call, one flavor (kernel-sum + dzu-dzsu: half a "
                        "pair); measure it with the same 4pt list")
    g.add_argument("--t-2p2", type=float, default=None,
                   help="per 2+2 source with all its targets, flavour 0 (the 2+2-total "
                        "region of time_2p2, or the 2+2 line of --dummy-run); measure it "
                        "with the largest target list of the run")
    g.add_argument("--t-setup", type=float, default=None,
                   help="per config, paid once however many chains run (gauge read, MG setup)")
    g.add_argument("--configs", type=int, default=1)

    g = p.add_argument_group("output")
    g.add_argument("--show-pairs", type=int, nargs="*", default=None, metavar="K",
                   help="print the pair table of these windows (default window 1)")
    g.add_argument("--show-steps", type=int, default=5, help="rows of the per-step table")
    args = p.parse_args()

    try:
        inp = parse_input_file(args.input)
        check_required(inp, args.input)
    except (OSError, InputError) as e:
        p.error(str(e))
    chains, lattice, procs, cache_mode = inp.chains, inp.lattice, inp.procs, inp.cache
    multi = len(chains) > 1
    if any(L % P for L, P in zip(lattice, procs)):
        p.error(f"procs {procs} does not divide lattice {lattice}")
    sites_4pt = None
    if inp.sparse_4pt_sites:
        try:
            sites_4pt = read_site_list(inp.sparse_4pt_sites, lattice)
        except (OSError, ValueError) as e:
            p.error(str(e))
    sites_2p2 = 0
    if inp.sparse_2p2_sites:
        try:
            sites_2p2 = count_entries(inp.sparse_2p2_sites)
        except OSError as e:
            p.error(str(e))

    # ---- what the PRECHECK block at the end lists
    xunit = inp.muon_mass / HBARC_MEV_FM * inp.lattice_spacing
    print(f"muon mass {inp.muon_mass:.10g} MeV, lattice spacing "
          f"{inp.lattice_spacing:.10g} fm: xunit = m_mu a = {xunit:.10g}")
    checks, warnings, errors = [f"physics inputs: xunit = m_mu a = {xunit:.10g}"], [], []

    # ---- one schedule per chain
    schedules, footprints, n_steps_of = [], [], []
    for c, chain in enumerate(chains):
        h, stride, origin = chain.direction, chain.stride, chain.start
        tag = f"chain {c}: " if multi else ""
        max_steps = max_steps_without_wrap(h, stride, lattice, origin)
        n_steps = max_steps if chain.steps < 0 else chain.steps
        print(f"chain {c}: start {fmt_vec4(origin)}, dir {fmt_vec4(h)}, stride {stride} "
              f"(|y| = {2 * stride}), {n_steps} steps ({n_steps + 1} windows)")
        if 2 * stride >= min(lattice):
            warnings.append(f"{tag}stride {stride} >= L/2: the minimum-image separation is "
                            f"not (+-n,+-n,+-n,+-n)")
        if n_steps > max_steps:
            warnings.append(f"{tag}{n_steps} steps wrap sources onto sites already used "
                            f"(at most {max_steps} do not)")

        steps = build_schedule(h, stride, n_steps, origin)
        check_complete(steps, stride)

        if args.show_pairs is not None:
            for k in (args.show_pairs or [min(1, n_steps)]):
                if 0 <= k <= n_steps:
                    print_pairs(steps, k, origin, stride)
        schedules.append(steps)
        n_steps_of.append(n_steps)
        footprints.append(footprint(steps, lattice))

    checks.append("schedules: every |y| = 2n pair among the scheduled sources once")
    overlap = overlap_report(footprints)
    if overlap:
        print()
        for line in overlap:
            print(line)
        warnings.append(overlap[0][len("WARNING: "):])
    print_orientations([pair for steps in schedules for pair in all_pairs(steps)])

    # ---- 2+2: the first solve of each 2p2 source, in run order
    n_2p2 = n_targets_2p2 = max_targets_2p2 = 0
    if inp.sources_2p2:
        sources = [g.source for g in inp.sources_2p2]
        p2p2 = plan_2p2(schedules, sources, lattice)
        computed = [i for at in p2p2.at for i in at.values()]
        n_2p2 = len(computed)
        n_targets_2p2 = sum(len(inp.sources_2p2[i].targets) for i in computed)
        counts = [len(g.targets) for g in inp.sources_2p2]
        max_targets_2p2 = max(counts)
        print(f"\n2+2: {len(sources)} sources in the file ({sum(counts)} targets, "
              f"{min(counts)} to {max_targets_2p2} per source); {n_2p2} computed, at their "
              f"first solve ({n_targets_2p2} targets)")
        if multi:
            for c, at in enumerate(p2p2.at):
                print(f"  chain {c}: {len(at)} sources")
        checks.append(f"2+2: {n_2p2} of {len(sources)} sources computed, each once")
        report = report_2p2(p2p2, sources)
        for line in report:
            print(line)
            if line.startswith("WARNING: "):
                warnings.append(line[len("WARNING: "):])

    # ---- counts: chains run one after the other with one cache
    per_chain = [run(steps, lattice) for steps in schedules]
    stats = combine_stats(per_chain)
    if not multi:
        print(f"\nper step (cache = positions held after the step):")
        print(f"  {'step':>5} {'new props':>9} {'pairs':>6} {'cache':>6}")
        rows = stats.per_step
        shown = rows if len(rows) <= args.show_steps + 1 else rows[:args.show_steps] + [None] + rows[-1:]
        for row in shown:
            print("  " + ("   ..." if row is None else f"{row[0]:>5} {row[1]:>9} {row[2]:>6} {row[3]:>6}"))
        print(f"  total: {stats.n_propagators} propagators, {stats.n_pairs} pairs "
              f"(16 + 15*K and 15 + 65*K for K = {n_steps_of[0]})")
    else:
        print(f"\nper chain:")
        print(f"  {'chain':>5} {'start':<18} {'direction':<15} {'stride':>6} {'steps':>5} "
              f"{'props':>6} {'pairs':>6} {'peak':>5}")
        for c, chain in enumerate(chains):
            st = per_chain[c]
            print(f"  {c:>5} {str(chain.start):<18} {str(chain.direction):<15} {chain.stride:>6} "
                  f"{n_steps_of[c]:>5} {st.n_propagators:>6} {st.n_pairs:>6} {st.peak_cache:>5}")
        print(f"  total: {len(chains)} chains, {stats.n_propagators} propagators, "
              f"{stats.n_pairs} pairs, cache peak {stats.peak_cache}")

    chosen, fits = memory_report(
        stats.peak_cache, lattice, procs, args.precision,
        args.gpu_mem_gb, args.host_mem_gb, args.gpus_per_node,
        args.nodes_scan, tuple(args.local_multiple), args.solver_gb, args.reserve_gb,
        (args.kernel_stack_bytes, args.gpu_sms, args.gpu_threads_per_sm),
        args.solver_host_gb, cache_mode,
        args.kernel_stack_bytes_2p2 if inp.sources_2p2 else None, max_targets_2p2, sites_4pt,
        sites_2p2)
    line = (f"memory at {math.prod(procs) / args.gpus_per_node:g} nodes ({math.prod(procs)} ranks), "
            f"cache = {cache_mode}: GPU {chosen['gpu_need'] / GB:.1f} of "
            f"{chosen['gpu_have'] / GB:.1f} GiB, host {chosen['host_need'] / GB:.1f} of "
            f"{chosen['host_have'] / GB:.1f} GiB per rank")
    if chosen["gpu_need"] <= chosen["gpu_have"] and chosen["host_need"] <= chosen["host_have"]:
        checks.append(line)
    else:
        errors.append(line + ": does not fit")
    volume = math.prod(lattice)
    kept_sites = volume if sites_4pt is None else len(sites_4pt[0])
    cost_report(stats, args.configs, lattice, procs, args.gpus_per_node,
                fits, kept_sites, sites_2p2 or volume,
                args.t_invert, args.t_kernel_sum, args.t_setup,
                n_2p2, n_targets_2p2, args.t_2p2)

    print("\n" + "=" * 78)
    print("PRECHECK")
    print("=" * 78)
    for line in checks:
        print(f"  ok       {line}")
    for line in warnings:
        print(f"  WARNING  {line}")
    for line in errors:
        print(f"  ERROR    {line}")
    if errors:
        print(f"\n{len(errors)} error(s): fix them before submitting")
        sys.exit(1)
    print("\nno errors; next: hlbl_hypercube --dummy-run on the resources of the run")


if __name__ == "__main__":
    main()
