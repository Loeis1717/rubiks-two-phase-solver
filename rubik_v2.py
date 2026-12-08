#!/usr/bin/env python3
"""Rubik's Cube solver v2 — improvements over rubik_two_phase.py (v1):

1. Combined pair pruning tables (rubik_pair_tables.pkl): heuristic is
   max over PAIR distances instead of max over singles. Pair distances are
   >= the singles and typically much larger (phase-1 max 9 vs 6/7/5).
2. 3-axis solving: solve the cube with each of the three face-pair axes as
   the phase-1 UD axis (whole-cube rotations + move conjugation) and keep
   the shortest total. Different axes give structurally different phase-1
   prefixes, so the best of three is usually shorter than any single axis.
3. Best-of-K phase-1 prefixes per depth (v1 took the first prefix that
   yielded any phase-2 solution).

Pure Python stdlib (+ pickle). Reuses the cube model, move tables and
single pruning tables from rubik_two_phase.py.
"""
import pickle
import random
import sys
import time

import rubik_two_phase as R

TABLES = pickle.load(open('rubik_tables.pkl', 'rb'))
PAIRS = pickle.load(open('rubik_pair_tables.pkl', 'rb'))

TF = PAIRS['tf']    # twist*2048 + flip
TS = PAIRS['ts']    # twist*495 + slice
FS = PAIRS['fs']    # flip*495 + slice
CPS = PAIRS['cps']  # cp*24 + slicep
EPS = PAIRS['eps']  # epud*24 + slicep
TM, TD = TABLES['twist']
FM, FD = TABLES['flip']
SM, SD = TABLES['slice']
CM, CD = TABLES['cp']
EM, ED = TABLES['epud']
PM, PD = TABLES['slicep']
G1 = TABLES['g1']
OPPOSITE = R.OPPOSITE


class Budget:
    def __init__(self, deadline, max_nodes=None):
        self.deadline = deadline
        self.max_nodes = max_nodes
        self.nodes = 0
        self.aborted = False

    def tick(self):
        self.nodes += 1
        if (self.nodes & 0x3FFF) == 0 and time.time() > self.deadline:
            self.aborted = True
        if self.max_nodes and self.nodes >= self.max_nodes:
            self.aborted = True
        return not self.aborted


def h1(tw, fl, sl):
    return max(TF[tw * 2048 + fl], TS[tw * 495 + sl], FS[fl * 495 + sl])


def h2(cp_i, ep_i, sp_i):
    return max(CPS[cp_i * 24 + sp_i], EPS[ep_i * 24 + sp_i])


def phase1_search(tw, fl, sl, max_depth, budget, path=None):
    """IDA* to reach twist=flip=slice=0. Yields phase-1 move lists."""
    if path is None:
        path = []
    h = h1(tw, fl, sl)
    if h == 0:
        yield list(path)
        return
    if h > max_depth or budget.aborted:
        return
    if not budget.tick():
        return
    prev_face = path[-1] // 3 if path else -1
    cands = []
    for m in range(18):
        f = m // 3
        if f == prev_face:
            continue
        if prev_face >= 0 and f == OPPOSITE[prev_face] and f < prev_face:
            continue
        ntw, nfl, nsl = TM[tw][m], FM[fl][m], SM[sl][m]
        cands.append((h1(ntw, nfl, nsl), m, ntw, nfl, nsl))
    cands.sort()
    for _, m, ntw, nfl, nsl in cands:
        path.append(m)
        yield from phase1_search(ntw, nfl, nsl, max_depth - 1, budget, path)
        path.pop()
        if budget.aborted:
            return


def phase2_search(cp_i, ep_i, sp_i, max_depth, budget, path=None):
    """IDA* inside G1. Yields move lists (indices into G1)."""
    if path is None:
        path = []
    h = h2(cp_i, ep_i, sp_i)
    if h == 0:
        yield list(path)
        return
    if h > max_depth or budget.aborted:
        return
    if not budget.tick():
        return
    prev_face = G1[path[-1]] // 3 if path else -1
    cands = []
    for k in range(10):
        m = G1[k]
        f = m // 3
        if f == prev_face:
            continue
        if prev_face >= 0 and f == OPPOSITE[prev_face] and f < prev_face:
            continue
        ncp, nep, nsp = CM[cp_i][k], EM[ep_i][k], PM[sp_i][k]
        cands.append((h2(ncp, nep, nsp), k, ncp, nep, nsp))
    cands.sort()
    for _, k, ncp, nep, nsp in cands:
        path.append(k)
        yield from phase2_search(ncp, nep, nsp, max_depth - 1, budget, path)
        path.pop()
        if budget.aborted:
            return


def solve_axis(state, budget, total_cap=24, max_prefixes=1):
    """Best solution for one fixed phase-1 axis. Returns (moves, stats)."""
    cp, co, ep, eo = state
    tw, fl, sl = R.twist_of(co), R.flip_of(eo), R.slice_of(ep)
    best = None
    best_len = total_cap + 1
    nodes0 = budget.nodes
    p1_tried = 0
    h0 = h1(tw, fl, sl)
    for d1 in range(h0, 13):
        if budget.aborted or d1 >= best_len:
            break
        tried_this_depth = 0
        for p1 in phase1_search(tw, fl, sl, d1, budget):
            if budget.aborted:
                break
            tried_this_depth += 1
            p1_tried += 1
            st = state
            for m in p1:
                st = R.compose(st, R.MOVE_CUBIE[m])
            cp2, co2, ep2, eo2 = st
            assert co2 == (0,) * 8 and eo2 == (0,) * 12
            cp2_i = R.perm_index(cp2)
            ep2_i = R.perm_index(tuple(ep2[i] for i in range(8)))
            sp2_i = R.perm_index(tuple(e - 8 for e in ep2[8:12]))
            rem = total_cap - len(p1)
            hh2 = h2(cp2_i, ep2_i, sp2_i)
            if len(p1) + hh2 >= best_len:
                # this prefix cannot beat the incumbent even at its lower bound
                if tried_this_depth >= max_prefixes:
                    break
                continue
            found = None
            for d2 in range(hh2, rem + 1):
                if budget.aborted:
                    break
                for p2 in phase2_search(cp2_i, ep2_i, sp2_i, d2, budget):
                    found = p2
                    break
                if found is not None or budget.aborted:
                    break
            if found is not None:
                tot = len(p1) + len(found)
                if tot < best_len:
                    best_len = tot
                    best = p1 + [G1[k] for k in found]
            if tried_this_depth >= max_prefixes:
                break
        # end prefixes for this depth
    stats = {'nodes': budget.nodes - nodes0, 'p1_tried': p1_tried}
    return best, stats


# ---------------------------------------------------------------- 3-axis
def _rot_perm(axis):
    """Facelet perm for rotating the whole cube -90 deg about `axis`
    (same convention as R.facelet_perm: new[i] = old[p[i]])."""
    p = list(range(54))
    for i, (pos, nrm) in enumerate(R.GEOM):
        back = R._rot90(R._rot90(R._rot90(pos, axis), axis), axis)
        backn = R._rot90(R._rot90(R._rot90(nrm, axis), axis), axis)
        p[i] = R.POS2IDX[(back, backn)]
    return p


def _compose_perm(a, b):
    """Perm for applying a then b: new[i] = old[a[b[i]]]."""
    return [a[b[i]] for i in range(54)]


# facelet perms of the 18 moves
_MOVE_PERMS = []
for face in 'URFDLB':
    p = R.FACE_PERMS[face]
    _MOVE_PERMS.append(p)
    _MOVE_PERMS.append(_compose_perm(p, p))
    _MOVE_PERMS.append(_compose_perm(_compose_perm(p, p), p))
_PERM_TO_MOVE = {tuple(p): i for i, p in enumerate(_MOVE_PERMS)}


def _axis_transforms():
    """Return list of (name, rot_perm, move_map) where move_map maps a move
    index in the rotated frame to the equivalent move index in the
    original frame (conjugation by the rotation)."""
    axes = [(None, 'U/D'), ((1, 0, 0), 'F/B'), ((0, 0, 1), 'R/L')]
    out = []
    for axis, name in axes:
        if axis is None:
            out.append((name, list(range(54)), list(range(18))))
            continue
        r = _rot_perm(axis)
        rinv = [0] * 54
        for i, j in enumerate(r):
            rinv[j] = i
        mmap = []
        for mi, pm in enumerate(_MOVE_PERMS):
            # conjugated perm: perm_m[r[i]] = r[pm[i]]
            conj = [0] * 54
            for i in range(54):
                conj[r[i]] = r[pm[i]]
            mmap.append(_PERM_TO_MOVE[tuple(conj)])
        out.append((name, r, mmap))
    return out


AXES = _axis_transforms()


def rotate_cubie(state, rot_perm):
    """Rotate a cubie state by whole-cube rotation perm (via facelets)."""
    # cubie -> facelets
    f = [0] * 54
    cp, co, ep, eo = state
    # rebuild facelets from cubies: place each cubie's colours on its position
    for i in range(8):
        cubie = cp[i]
        cols = R.CORNER_COLOR[cubie]
        # orientation co[i]: which facelet of the position holds the U/D colour
        for o in range(3):
            f[R.CORNER_FACELET[i][(o + co[i]) % 3]] = cols[o]
    for i in range(12):
        e = ep[i]
        a, b = R.EDGE_COLOR[e]
        if eo[i] == 0:
            f[R.EDGE_FACELET[i][0]] = a
            f[R.EDGE_FACELET[i][1]] = b
        else:
            f[R.EDGE_FACELET[i][0]] = b
            f[R.EDGE_FACELET[i][1]] = a
    rot = [f[rot_perm[i]] for i in range(54)]
    return R.facelets_to_cubie(rot)


def solve_cube_v2(state, total_cap=24, per_cube_seconds=600,
                  max_prefixes=1, axes=('U/D',), max_nodes=None):
    """Solve with combined tables, optionally across several axes.
    Returns (moves, stats)."""
    t0 = time.time()
    budget = Budget(t0 + per_cube_seconds, max_nodes=max_nodes)
    best = None
    best_len = total_cap + 1
    best_axis = None
    stats = {'axes': {}}
    for name, rperm, mmap in AXES:
        if name not in axes:
            continue
        st = state if name == 'U/D' else rotate_cubie(state, rperm)
        moves, st_stats = solve_axis(st, budget, total_cap, max_prefixes)
        stats['axes'][name] = st_stats
        if moves is not None:
            back = [mmap[m] for m in moves]
            # verify in the original frame
            chk = R.apply_moves_cubie(back)
            # NOTE: apply_moves_cubie starts from solved; need scramble state
            chk = state
            for m in back:
                chk = R.compose(chk, R.MOVE_CUBIE[m])
            assert R.is_solved_cubie(chk), 'axis %s solution invalid' % name
            if len(back) < best_len:
                best_len = len(back)
                best = back
                best_axis = name
        if budget.aborted:
            break
    stats['time'] = time.time() - t0
    stats['nodes'] = budget.nodes
    stats['best_axis'] = best_axis
    stats['aborted'] = budget.aborted
    return best, stats


# ---------------------------------------------------------------- test sets
def test_set(seed, n):
    rng = random.Random(seed)
    return [R.gen_scramble(rng) for _ in range(n)]


def run_experiment(scrambles, label, **kw):
    print('=== %s ===' % label, flush=True)
    lens = []
    times = []
    nodes = []
    for i, sc in enumerate(scrambles):
        state = R.apply_moves_cubie(sc)
        par = len(sc) - 2
        moves, stats = solve_cube_v2(state, **kw)
        assert moves is not None, 'no solution for cube %d' % i
        # verify
        chk = state
        for m in moves:
            chk = R.compose(chk, R.MOVE_CUBIE[m])
        assert R.is_solved_cubie(chk)
        lens.append(len(moves))
        times.append(stats['time'])
        nodes.append(stats['nodes'])
        print(f"cube {i}: scramble={len(sc)} par={par} sol={len(moves)} "
              f"axis={stats['best_axis']} time={stats['time']:.1f}s "
              f"nodes={stats['nodes']}", flush=True)
    import statistics
    print(f"{label}: mean={statistics.mean(lens):.2f} "
          f"min={min(lens)} max={max(lens)} lens={lens} "
          f"mean_time={statistics.mean(times):.1f}s "
          f"mean_nodes={statistics.mean(nodes):.0f}", flush=True)
    return lens, times


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'
    set1 = test_set(20261207, 5)
    print('set1 scramble lengths:', [len(s) for s in set1], flush=True)
    if which in ('all', 'a'):
        # Config A: combined tables, single axis, first-prefix protocol
        run_experiment(set1, 'A: pairs, 1 axis, 1 prefix',
                       per_cube_seconds=600, max_prefixes=1, axes=('U/D',))
    if which in ('all', 'b'):
        # Config B: combined tables, 3 axes, best of 5 prefixes
        run_experiment(set1, 'B: pairs, 3 axes, 5 prefixes',
                       per_cube_seconds=600, max_prefixes=5,
                       axes=('U/D', 'F/B', 'R/L'))
    if which in ('all', 'c'):
        # Config B on a fresh 10-cube set for a more reliable mean
        set2 = test_set(20261208, 10)
        print('set2 scramble lengths:', [len(s) for s in set2], flush=True)
        run_experiment(set2, 'B on set2 (seed 20261208, 10 cubes)',
                       per_cube_seconds=600, max_prefixes=5,
                       axes=('U/D', 'F/B', 'R/L'))
