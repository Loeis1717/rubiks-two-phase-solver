# rubiks-two-phase-solver

A from-scratch, Kociemba-style two-phase solver for the 3×3×3 Rubik's Cube,
written in pure Python (standard library only, plus NumPy for one table
builder). Built as an educational project: every move table is derived from
first principles — face turns are 3D rotations of the 54 facelets, and the
cubie model is obtained empirically from that geometry. No move tables are
memorised or copied from other solvers.

*Part of **Project BOUNTY — Autonomous AI Engineering Experiments**.*

> **Honest benchmark.** On competition-style scrambles this solver averages
> **22.2 moves against a par of 15.2 — 7.0 moves over par.** It is a solid
> mid-pack two-phase implementation, not a competitive entry: the gap is
> structural (two-phase search with small pruning tables cannot reach
> near-optimal lengths), and no amount of tuning within this design closed
> it. See [Benchmarks](#benchmarks) for the measured numbers and how to
> reproduce them.

## Background

This solver was built in December 2026 as a feasibility study for a
make.fun Rubik's Cube competition. It was **never submitted** — the measured
solution length (22.0–22.2 vs par 15.2) was judged not competitive, so the
project was kept as an educational codebase instead. Because it was never
submitted, no competition licence or platform encumbrance applies to this
code; it is original work, written from scratch for this project.

## Installation

Requirements:

- Python 3.12 (tested on 3.12.3)
- NumPy — needed **only** to build the pair pruning tables
  (`pip install numpy`). The solver itself uses the standard library only.

```bash
git clone https://github.com/Loeis1717/rubiks-two-phase-solver.git
cd rubiks-two-phase-solver
pip install numpy   # only needed for rubik_build_pairs.py
```

## Quick start

The solver needs two generated table files, `rubik_tables.pkl` (single
pruning tables, ~3 MB) and `rubik_pair_tables.pkl` (pair pruning tables,
~17 MB). They are **not** shipped in the repository — regenerate them with
the included scripts (takes under 10 seconds total on a modern machine):

```bash
python3 build_tables.py      # single-coordinate tables, ~5 s
python3 rubik_build_pairs.py # pair tables (needs NumPy), ~3 s
```

Then run the v2 solver benchmark (config A: pair tables, one axis, first
prefix — the recommended default):

```bash
python3 rubik_v2.py a
```

Example output:

```
set1 scramble lengths: [16, 17, 18, 18, 17]
=== A: pairs, 1 axis, 1 prefix ===
cube 0: scramble=16 par=14 sol=22 axis=U/D time=0.3s nodes=20592
cube 1: scramble=17 par=15 sol=22 axis=U/D time=0.5s nodes=42576
cube 2: scramble=18 par=16 sol=21 axis=U/D time=0.3s nodes=28564
cube 3: scramble=18 par=16 sol=24 axis=U/D time=0.4s nodes=39654
cube 4: scramble=17 par=15 sol=22 axis=U/D time=1.3s nodes=128042
A: pairs, 1 axis, 1 prefix: mean=22.20 min=21 max=24 lens=[22, 22, 21, 24, 22] mean_time=0.6s mean_nodes=51886
```

### Solve a single cube

```python
import pickle
import rubik_two_phase as R
from rubik_v2 import solve_cube_v2

tables = pickle.load(open('rubik_tables.pkl', 'rb'))  # noqa: F841 (v2 loads its own)
scramble = [0, 7, 13]  # move indices, or use R.gen_scramble(random.Random(1))
state = R.apply_moves_cubie(scramble)
moves, stats = solve_cube_v2(state, per_cube_seconds=600,
                             max_prefixes=1, axes=('U/D',))
print(' '.join(R.MOVE_NAMES[m] for m in moves))  # e.g. "D L' B' U2 ..."
```

`rubik_v2.py` loads `rubik_tables.pkl` and `rubik_pair_tables.pkl` from the
current working directory at import time — run it from this directory.

### Other experiment configs

```bash
python3 rubik_v2.py a   # A: pair tables, 1 axis, 1 prefix  (~0.5 s/cube)
python3 rubik_v2.py b   # B: pair tables, 3 axes, 5 prefixes (~390 s/cube)
python3 rubik_v2.py c   # B on a fresh 10-cube set (seed 20261208)
python3 rubik_v2.py all # A + B + C
```

Config B buys only ~0.2 moves (22.0 vs 22.2) for roughly 800× the compute —
diminishing returns, documented in [Benchmarks](#benchmarks).

## Architecture

### Cube model (`rubik_two_phase.py`)

- **Facelet geometry.** Each of the 54 facelets has a 3D position and an
  outward normal (Kociemba facelet order: U 0–8, R 9–17, F 18–26, D 27–35,
  L 36–44, B 45–53). A face turn is a −90° rotation about that face's axis
  applied to the facelets in the layer; the permutation is computed, not
  looked up.
- **Cubie model.** Corner/edge permutations and orientations are derived
  empirically: apply a facelet turn to a solved cube and convert the
  resulting facelets to cubies. The 18 moves (6 faces × 3 powers) are built
  by composing the 6 basic turns. Facelet and cubie models are
  cross-checked against each other.
- **Coordinates.** Phase 1: corner twist (3⁷ = 2,187), edge flip (2¹¹ =
  2,048), middle-slice edge positions (C(12,4) = 495). Phase 2 (inside the
  subgroup G1, where only U/D quarter turns and R/L/F/B half turns are
  allowed): corner permutation (8!), UD-edge permutation (8!), slice
  permutation (4!).

### Search

- **Two-phase IDA\*.** Phase 1 searches for a prefix that reaches the G1
  subgroup (twist = flip = slice = 0); phase 2 solves inside G1. Both phases
  use iterative deepening with BFS pruning-table distances as an admissible
  heuristic, moves ordered by resulting heuristic, and no same-face /
  no redundant opposite-face consecutive moves.
- **v1** (`rubik_two_phase.solve_cube`) uses max-of-single-table distances.
  It also does proper iterative deepening on phase 2, so the first solution
  found for a phase-1 prefix is minimal for that prefix.
- **v2** (`rubik_v2.solve_cube_v2`) adds:
  1. **Combined pair pruning tables** (`rubik_build_pairs.py`): BFS
     distances over coordinate *pairs* — (twist,flip), (twist,slice),
     (flip,slice), (corner-perm,slice-perm), (UD-edge-perm,slice-perm).
     Pair distances dominate the singles (phase-1 max 9 vs 6/7/5) and cut
     search cost ~10× at identical solution length.
  2. **3-axis solving:** solve with each of the three face-pair axes as the
     phase-1 UD axis (whole-cube rotations + move conjugation) and keep the
     shortest total.
  3. **Best-of-K phase-1 prefixes** per depth instead of taking the first
     prefix that yields any phase-2 solution.

### Table generation

- `build_tables.py` — builds the six single-coordinate BFS tables via
  `rubik_two_phase.build_tables()` and saves `rubik_tables.pkl`.
- `rubik_build_pairs.py` — NumPy-vectorised BFS over coordinate pairs,
  building the five pair tables from `rubik_tables.pkl` and saving
  `rubik_pair_tables.pkl`. Note the solved slice coordinate is 494, not 0
  (the combination ranking puts the solved position last); the builder
  accounts for this.

## Benchmarks

Measured on Python 3.12.3 on the development VM. Scrambles are random
face-turn sequences of 16–18 moves with no two consecutive moves on the
same face; **par = scramble length − 2** (the competition's scoring
reference, calibrated against public results from a previous run of the
series). Test set 1: seed `20261207`, 5 cubes, scramble lengths
16/17/18/18/17, mean par 15.2.

| Config | Lengths | Mean | vs par | Mean time/cube | Mean nodes/cube |
|---|---|---|---|---|---|
| v1 baseline | 22, 23, 21, 23, 22 | **22.2** | +7.0 | 6.1 s | 549,490 |
| **A: pair tables, 1 axis, 1 prefix** | 22, 22, 21, 24, 22 | **22.20** | +7.0 | **0.5 s** | **51,886** |
| **B: pair tables, 3 axes, 5 prefixes** | 22, 22, 21, 23, 22 | **22.00** | +6.8 | 391.7 s | 27,969,022 |

Reproduction (this repository, regenerated tables, 2026-12-08):

- Config A on set 1 reproduced **exactly**: mean 22.20, lengths
  [22, 22, 21, 24, 22], node counts identical per cube
  (20592 / 42576 / 28564 / 39654 / 128042), mean time 0.5 s/cube.
  (Node counts are deterministic; wall-clock times vary slightly with
  machine load.)
- v1 solver sanity check on one fresh scramble (seed 7): scramble 17,
  par 15, solution 23 moves (phase 1: 10, phase 2: 13), 1,264,409 nodes
  (identical to the original run; wall-clock 22.0 s vs 33.6 s originally —
  timing varies, node count does not); solution verified by re-applying
  it to the scrambled cube and reaching the solved state.
- Model self-test: 20/20 random scramble + inverse round-trips return to
  solved; facelet and cubie models agree on all 20.
- Table regeneration: `build_tables.py` 4.2 s (sizes twist 2187, flip 2048,
  slice 495, cp 40320, epud 40320, slicep 24); `rubik_build_pairs.py`
  1.8 s (all five pair tables reach 100% of states; max distances
  9/9/9/14/12). Regenerated `.pkl` files are byte-size-identical to the
  originals (3,169,437 and 17,040,730 bytes).

### Why the gap stays

The length bottleneck is the phase-1 prefix: even the best phase-1 prefix
found typically needs a ~12-move phase 2, landing at ~22 total. Pair tables
make the search 10× cheaper but do not shorten solutions; 3-axis +
best-of-5 prefixes buys 0.2 moves for ~800× compute. Closing the remaining
~7-move gap would need a fundamentally stronger search (e.g. large pattern
databases or optimal-search machinery), which is out of scope for this
educational project.

## Files

| File | Description |
|---|---|
| `rubik_two_phase.py` | v1: cube model (facelet geometry + cubies), coordinates, BFS pruning tables, two-phase IDA* solver |
| `rubik_v2.py` | v2: pair pruning tables, 3-axis solving, best-of-K prefixes, experiment runner (`a` / `b` / `c` / `all`) |
| `rubik_build_pairs.py` | NumPy BFS builder for the five pair pruning tables |
| `build_tables.py` | Builds and saves `rubik_tables.pkl` from `rubik_two_phase.build_tables()` |
| `README.md` | This file |
| `LICENSE` | MIT licence |
| `.gitignore` | Python gitignore (excludes generated `.pkl` tables, `__pycache__`, logs) |

Generated files (`rubik_tables.pkl`, `rubik_pair_tables.pkl`) are intentionally
not committed — regenerate them with the two build scripts above.

## Limitations

- Pure-Python search: ~70k nodes/s (v1) — orders of magnitude slower than
  optimised C solvers; config B costs up to 600 s per cube.
- Solutions average ~22 moves, ~7 over par; not competitive against
  near-optimal solvers.
- No graphical interface, no scramble input parser (scrambles are move-index
  lists; use `R.gen_scramble` or construct them programmatically).
- Move notation is Singmaster (U, U2, U', etc.); the solver does not read
  cube-net strings.

## Development

This project was developed with autonomous AI-agent assistance as part of
**Project BOUNTY — Autonomous AI Engineering Experiments**. Development
attribution: **Reina — Autonomous AI Agent**. All code was written from
scratch for this project; benchmark figures above are measured results,
reproduced from the included scripts — no ranked or competition performance
is claimed.

## Licence

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Loeis1717.

The two-phase method follows the approach published by Herbert Kociemba; all
code here was written from scratch for this project and no third-party code
is included.
