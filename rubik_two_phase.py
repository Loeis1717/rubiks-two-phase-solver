#!/usr/bin/env python3
"""Rubik's Cube two-phase solver (Kociemba-style), written from scratch.

Pure Python stdlib. Cube model is built from facelet geometry (no memorised
move tables): face turns are derived as 3D rotations of the 54 facelets, and
cubie move tables are obtained empirically by applying those rotations to a
solved cube and converting facelets -> cubies. Two-phase IDA* search uses
small BFS pruning tables (twist/flip/slice; corner-perm / UD-edge-perm /
slice-perm). Used for a feasibility measurement only, not for submission.
"""
import random
import sys
import time
from collections import deque

# ---------------------------------------------------------------- facelets
# Colors: U=0 R=1 F=2 D=3 L=4 B=5. Facelet string order (Kociemba):
# U 0-8, R 9-17, F 18-26, D 27-35, L 36-44, B 45-53.
# Within a face, row-major as seen from outside the face, with the "up"
# direction of the view = +y for F/B/R/L, and for U/D the back/front as noted.
# Geometry: for facelet index i, (pos, normal) in 3D.
FACE_BASE = {'U': 0, 'R': 9, 'F': 18, 'D': 27, 'L': 36, 'B': 45}

def _facelet_geom():
    """Return list of (pos, normal) for the 54 facelets.

    Positions are fixed by the Kociemba facelet tables (each corner's three
    facelets must share one 3D position). Note the D face: D7 is at DRB and
    D9 at DBL, i.e. the back row runs opposite to a naive row-major view.
    """
    pos = {
        'U': [(-1, 1, -1), (0, 1, -1), (1, 1, -1),
              (-1, 1, 0), (0, 1, 0), (1, 1, 0),
              (-1, 1, 1), (0, 1, 1), (1, 1, 1)],
        'R': [(1, 1, 1), (1, 1, 0), (1, 1, -1),
              (1, 0, 1), (1, 0, 0), (1, 0, -1),
              (1, -1, 1), (1, -1, 0), (1, -1, -1)],
        'F': [(-1, 1, 1), (0, 1, 1), (1, 1, 1),
              (-1, 0, 1), (0, 0, 1), (1, 0, 1),
              (-1, -1, 1), (0, -1, 1), (1, -1, 1)],
        'D': [(-1, -1, 1), (0, -1, 1), (1, -1, 1),
              (-1, -1, 0), (0, -1, 0), (1, -1, 0),
              (1, -1, -1), (0, -1, -1), (-1, -1, -1)],
        'L': [(-1, 1, -1), (-1, 1, 0), (-1, 1, 1),
              (-1, 0, -1), (-1, 0, 0), (-1, 0, 1),
              (-1, -1, -1), (-1, -1, 0), (-1, -1, 1)],
        'B': [(1, 1, -1), (0, 1, -1), (-1, 1, -1),
              (1, 0, -1), (0, 0, -1), (-1, 0, -1),
              (1, -1, -1), (0, -1, -1), (-1, -1, -1)],
    }
    nrm = {'U': (0, 1, 0), 'R': (1, 0, 0), 'F': (0, 0, 1),
           'D': (0, -1, 0), 'L': (-1, 0, 0), 'B': (0, 0, -1)}
    g = [None] * 54
    for face, plist in pos.items():
        b = FACE_BASE[face]
        for k, p in enumerate(plist):
            g[b + k] = (p, nrm[face])
    return g

GEOM = _facelet_geom()
POS2IDX = {v: i for i, v in enumerate(GEOM)}

def _rot90(v, axis):
    """Rotate vector v by -90 deg about `axis` (clockwise seen from outside,
    i.e. from the tip of the axis). Right-hand rule: +90 about axis looks
    counter-clockwise from the tip, so clockwise is -90."""
    x, y, z = v
    ax, ay, az = axis
    if ax == 1:    # about +x: (y,z) -> (z,-y) for -90
        return (x, z, -y)
    if ax == -1:   # about -x: -90 about -x == +90 about +x: (y,z)->(-z,y)
        return (x, -z, y)
    if ay == 1:
        return (-z, y, x)
    if ay == -1:
        return (z, y, -x)
    if az == 1:
        return (y, -x, z)
    return (-y, x, z)  # about -z

FACE_AXIS = {'U': (0, 1, 0), 'D': (0, -1, 0), 'F': (0, 0, 1),
             'B': (0, 0, -1), 'R': (1, 0, 0), 'L': (-1, 0, 0)}
FACE_LAYER = {'U': (1, 1), 'D': (1, -1), 'F': (2, 1),
              'B': (2, -1), 'R': (0, 1), 'L': (0, -1)}

def facelet_perm(face):
    """Permutation p: new_state[i] = old_state[p[i]] for a clockwise turn."""
    axis = FACE_AXIS[face]
    li, lv = FACE_LAYER[face]
    p = list(range(54))
    for i, (pos, nrm) in enumerate(GEOM):
        if pos[li] != lv:
            continue
        # source slot j: rotating j by the move lands on i; so rotate i
        # backwards (+90 about axis) to find j.
        back = _rot90(_rot90(_rot90(pos, axis), axis), axis)  # +90 = 3x -90
        backn = _rot90(_rot90(_rot90(nrm, axis), axis), axis)
        j = POS2IDX[(back, backn)]
        p[i] = j
    return p

FACE_PERMS = {f: facelet_perm(f) for f in 'URFDLB'}

def apply_facelet(state, perm):
    return [state[perm[i]] for i in range(54)]

SOLVED_FACELETS = [i // 9 for i in range(54)]

# ---------------------------------------------------------------- cubies
# Corner positions: URF UFL ULB UBR DFR DLF DBL DRB (0..7)
# Edge positions:   UR UF UL UB DR DF DL DB FR FL BL BR (0..11)
CORNER_FACELET = ((8, 9, 20), (6, 18, 38), (0, 36, 47), (2, 45, 11),
                  (29, 26, 15), (27, 44, 24), (35, 53, 42), (33, 17, 51))
EDGE_FACELET = ((5, 10), (7, 19), (3, 37), (1, 46),
                (32, 16), (28, 25), (30, 43), (34, 52),
                (23, 12), (21, 41), (50, 39), (48, 14))
CORNER_COLOR = ((0, 1, 2), (0, 2, 4), (0, 4, 5), (0, 5, 1),
                (3, 2, 1), (3, 4, 2), (3, 5, 4), (3, 1, 5))
EDGE_COLOR = ((0, 1), (0, 2), (0, 4), (0, 5),
              (3, 1), (3, 2), (3, 4), (3, 5),
              (2, 1), (2, 4), (5, 4), (5, 1))
SOLVED_CUBIE = (tuple(range(8)), (0,) * 8, tuple(range(12)), (0,) * 12)

def facelets_to_cubie(f):
    cp = [0] * 8
    co = [0] * 8
    for i in range(8):
        ori = 0
        for o in range(3):
            if f[CORNER_FACELET[i][o]] in (0, 3):
                ori = o
                break
        c1 = f[CORNER_FACELET[i][(ori + 1) % 3]]
        c2 = f[CORNER_FACELET[i][(ori + 2) % 3]]
        for j in range(8):
            if c1 == CORNER_COLOR[j][1] and c2 == CORNER_COLOR[j][2]:
                cp[i] = j
                co[i] = ori
                break
        else:
            raise ValueError('bad corner %d' % i)
    ep = [0] * 12
    eo = [0] * 12
    for i in range(12):
        a, b = f[EDGE_FACELET[i][0]], f[EDGE_FACELET[i][1]]
        for j in range(12):
            if a == EDGE_COLOR[j][0] and b == EDGE_COLOR[j][1]:
                ep[i] = j
                eo[i] = 0
                break
            if a == EDGE_COLOR[j][1] and b == EDGE_COLOR[j][0]:
                ep[i] = j
                eo[i] = 1
                break
        else:
            raise ValueError('bad edge %d' % i)
    return (tuple(cp), tuple(co), tuple(ep), tuple(eo))

def compose(a, b):
    """Cubie cube for doing move a then move b. State application convention:
    new_cp[i] = cp[a.cp[b.cp[i]]] etc. (verified empirically in self-test)."""
    acp, aco, aep, aeo = a
    bcp, bco, bep, beo = b
    cp = tuple(acp[bcp[i]] for i in range(8))
    co = tuple((aco[bcp[i]] + bco[i]) % 3 for i in range(8))
    ep = tuple(aep[bep[i]] for i in range(12))
    eo = tuple((aeo[bep[i]] + beo[i]) % 2 for i in range(12))
    return (cp, co, ep, eo)

def apply_cubie(state, mv):
    """Apply cubie move mv to state: new = state then mv."""
    return compose(state, mv)

# Derive the 6 basic cubie moves empirically from the facelet model.
def _derive_basic_moves():
    moves = {}
    for face, perm in FACE_PERMS.items():
        f = apply_facelet(SOLVED_FACELETS, perm)
        moves[face] = facelets_to_cubie(f)
    return moves

BASIC = _derive_basic_moves()
# 18 moves: index = face*3 + power, power 0 = 90 CW, 1 = 180, 2 = 270 CW.
FACES = 'URFDLB'
MOVE_NAMES = []
MOVE_CUBIE = []
for fi, face in enumerate(FACES):
    m = BASIC[face]
    m2 = compose(m, m)
    m3 = compose(m2, m)
    for pw, mm in enumerate((m, m2, m3)):
        MOVE_CUBIE.append(mm)
        MOVE_NAMES.append(face + ('', '2', "'")[pw])
OPPOSITE = [3, 4, 5, 0, 1, 2]  # face index opposite

def apply_moves_facelet(moves):
    st = list(SOLVED_FACELETS)
    for m in moves:
        name = MOVE_NAMES[m]
        face = name[0]
        times = 1 if len(name) == 1 else (2 if name[1] == '2' else 3)
        for _ in range(times):
            st = apply_facelet(st, FACE_PERMS[face])
    return st

def apply_moves_cubie(moves):
    st = SOLVED_CUBIE
    for m in moves:
        st = compose(st, MOVE_CUBIE[m])
    return st

def is_solved_cubie(st):
    return st == SOLVED_CUBIE

def inverse_move(m):
    face = m // 3
    pw = m % 3
    return face * 3 + (2 if pw == 0 else (0 if pw == 2 else 1))

def invert_seq(moves):
    out = []
    for m in reversed(moves):
        out.append(inverse_move(m))
    return out

# ---------------------------------------------------------------- coordinates
# Phase 1: twist (corner orientation, 3^7), flip (edge orientation, 2^11),
# slice (positions of the 4 middle-slice edges among 12 slots, C(12,4)=495).
# Phase 2 (inside G1): corner perm (8!), UD-edge perm (8!), slice perm (4!).

def _comb(n, k):
    if k < 0 or k > n:
        return 0
    r = 1
    for i in range(1, k + 1):
        r = r * (n - k + i) // i
    return r

def twist_of(co):
    v = 0
    for i in range(7):
        v += co[i] * (3 ** i)
    return v

def co_of_twist(v):
    co = [0] * 8
    s = 0
    for i in range(7):
        co[i] = v % 3
        v //= 3
        s += co[i]
    co[7] = (-s) % 3
    return tuple(co)

def flip_of(eo):
    v = 0
    for i in range(11):
        v += eo[i] * (2 ** i)
    return v

def eo_of_flip(v):
    eo = [0] * 12
    s = 0
    for i in range(11):
        eo[i] = v % 2
        v //= 2
        s += eo[i]
    eo[11] = s % 2
    return tuple(eo)

def slice_of(ep):
    pos = sorted(i for i in range(12) if ep[i] >= 8)
    return _slice_val_of_pos(pos)

def ep_of_slice(v):
    # unrank combination of 4 positions out of 12
    pos = _unrank_comb(v)
    ep = [0] * 12
    others = [e for e in range(8)]
    si = 0
    oi = 0
    for i in range(12):
        if si < 4 and pos[si] == i:
            ep[i] = 8 + si
            si += 1
        else:
            ep[i] = others[oi]
            oi += 1
    return tuple(ep)

def perm_index(p):
    """Lehmer code of permutation tuple p (values 0..n-1)."""
    n = len(p)
    idx = 0
    used = [False] * n
    for i, v in enumerate(p):
        c = 0
        for u in range(v):
            if not used[u]:
                c += 1
        idx = idx * (n - i) + c
        used[v] = True
    return idx

def perm_of_index(idx, n):
    avail = list(range(n))
    p = []
    for i in range(n):
        f = 1
        for j in range(1, n - i):
            f *= j
        q, idx = divmod(idx, f)
        p.append(avail.pop(q))
    return tuple(p)

# --- coordinate move application (state = tuple; move = cubie move) ---
def _apply_twist(co, mv):
    mcp, mco = mv[0], mv[1]
    return tuple((co[mcp[i]] + mco[i]) % 3 for i in range(8))

def _apply_flip(eo, mv):
    mep, meo = mv[2], mv[3]
    return tuple(eo[mep[i]] ^ meo[i] for i in range(12))

def _apply_slice(ep, mv):
    # ep: full edge permutation; slice edges are values 8..11.
    mep = mv[2]
    inv = [0] * 12
    for i, v in enumerate(mep):
        inv[v] = i
    newpos = sorted(inv[i] for i in range(12) if ep[i] >= 8)
    return newpos  # sorted tuple of 4 positions

def _apply_cp(cp, mv):
    mcp = mv[0]
    return tuple(cp[mcp[i]] for i in range(8))

def _apply_epud(ep8, mv):
    mep = mv[2]
    return tuple(ep8[mep[i]] for i in range(8))

def _apply_slicep(sp4, mv):
    mep = mv[2]
    return tuple(sp4[mep[8 + j] - 8] for j in range(4))

def _bfs_table(n_moves, init, apply_fn):
    """BFS over a coordinate's tuple-states. Returns (move_table, dist,
    states); table/dist are indexed by BFS first-seen order, state 0 = init."""
    index = {init: 0}
    states = [init]
    table = []
    dist = [0]
    q = deque([0])
    while q:
        i = q.popleft()
        st = states[i]
        row = []
        for m in range(n_moves):
            ns = apply_fn(st, m)
            j = index.get(ns)
            if j is None:
                j = len(states)
                index[ns] = j
                states.append(ns)
                dist.append(dist[i] + 1)
                q.append(j)
            row.append(j)
        table.append(row)
    return table, dist, states

def _reindex(table, dist, states, encode):
    """Re-express a BFS table by coordinate *value* (encode(state)), so the
    search can index tables directly by twist/flip/slice/perm values."""
    n = len(states)
    val_table = [None] * n
    val_dist = [0] * n
    for i, s in enumerate(states):
        val_dist[encode(s)] = dist[i]
    for i, s in enumerate(states):
        val_table[encode(s)] = [encode(states[j]) for j in table[i]]
    return val_table, val_dist

def _slice_val_of_pos(pos4):
    return sum(_comb(p, k + 1) for k, p in enumerate(sorted(pos4)))

def _unrank_comb(v, k=4, n=12):
    pos = []
    for p in range(n - 1, -1, -1):
        if k == 0:
            break
        c = _comb(p, k)
        if v >= c:
            v -= c
            pos.append(p)
            k -= 1
    pos.reverse()
    return tuple(pos)

def build_tables():
    """Build all pruning tables, indexed by coordinate value.
    Returns dict of (move_table, dist)."""
    t = {}
    tm, td, ts = _bfs_table(18, (0,) * 8,
                            lambda s, m: _apply_twist(s, MOVE_CUBIE[m]))
    t['twist'] = _reindex(tm, td, ts, twist_of)
    fm, fd, fs = _bfs_table(18, (0,) * 12,
                            lambda s, m: _apply_flip(s, MOVE_CUBIE[m]))
    t['flip'] = _reindex(fm, fd, fs, flip_of)
    sm, sd, ss = _bfs_table(18, (8, 9, 10, 11),
                            lambda s, m: tuple(_apply_slice(_slice_ep(s),
                                                            MOVE_CUBIE[m])))
    t['slice'] = _reindex(sm, sd, ss, _slice_val_of_pos)
    g1 = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16]  # U U2 U' D D2 D' R2 L2 F2 B2
    t['g1'] = g1
    cm, cd, cs = _bfs_table(10, tuple(range(8)),
                            lambda s, k: _apply_cp(s, MOVE_CUBIE[g1[k]]))
    t['cp'] = _reindex(cm, cd, cs, perm_index)
    em, ed, es = _bfs_table(10, tuple(range(8)),
                            lambda s, k: _apply_epud(s, MOVE_CUBIE[g1[k]]))
    t['epud'] = _reindex(em, ed, es, perm_index)
    pm, pd, ps = _bfs_table(10, (0, 1, 2, 3),
                            lambda s, k: _apply_slicep(s, MOVE_CUBIE[g1[k]]))
    t['slicep'] = _reindex(pm, pd, ps, perm_index)
    return t

def _slice_ep(pos4):
    """Full edge-permutation tuple with slice edges (8..11) at positions pos4,
    other edges in order. Only used to feed _apply_slice."""
    ep = [0] * 12
    others = list(range(8))
    oi = 0
    si = 0
    for i in range(12):
        if si < 4 and pos4[si] == i:
            ep[i] = 8 + si
            si += 1
        else:
            ep[i] = others[oi]
            oi += 1
    return tuple(ep)

# ---------------------------------------------------------------- IDA* search
class SearchBudget:
    def __init__(self, deadline):
        self.deadline = deadline
        self.nodes = 0
        self.aborted = False

    def tick(self):
        self.nodes += 1
        if (self.nodes & 0x3FFF) == 0 and time.time() > self.deadline:
            self.aborted = True
        return not self.aborted

def phase1_search(tw, fl, sl, tables, max_depth, budget, path=None):
    """IDA* to reach twist=flip=slice=0. Yields move lists (phase-1 prefix)."""
    (tm, td), (fm, fd), (sm, sd) = tables['twist'], tables['flip'], tables['slice']
    if path is None:
        path = []
    h = max(td[tw], fd[fl], sd[sl])
    if h == 0:
        yield list(path)
        return
    if h > max_depth or budget.aborted:
        return
    if not budget.tick():
        return
    prev_face = path[-1] // 3 if path else -1
    # order moves by resulting heuristic (cheap, improves search a lot)
    cands = []
    for m in range(18):
        f = m // 3
        if f == prev_face:
            continue
        if prev_face >= 0 and f == OPPOSITE[prev_face] and f < prev_face:
            continue
        ntw, nfl, nsl = tm[tw][m], fm[fl][m], sm[sl][m]
        cands.append((max(td[ntw], fd[nfl], sd[nsl]), m, ntw, nfl, nsl))
    cands.sort()
    for _, m, ntw, nfl, nsl in cands:
        path.append(m)
        yield from phase1_search(ntw, nfl, nsl, tables, max_depth - 1,
                                 budget, path)
        path.pop()
        if budget.aborted:
            return

def phase2_search(cp_i, ep_i, sp_i, tables, max_depth, budget, path=None):
    """IDA* inside G1 to solve. Yields move lists (indices into g1 list)."""
    (cm, cd), (em, ed), (pm, pd) = (tables['cp'], tables['epud'],
                                    tables['slicep'])
    g1 = tables['g1']
    if path is None:
        path = []
    h = max(cd[cp_i], ed[ep_i], pd[sp_i])
    if h == 0:
        yield list(path)
        return
    if h > max_depth or budget.aborted:
        return
    if not budget.tick():
        return
    prev_face = g1[path[-1]] // 3 if path else -1
    cands = []
    for k in range(10):
        m = g1[k]
        f = m // 3
        if f == prev_face:
            continue
        if prev_face >= 0 and f == OPPOSITE[prev_face] and f < prev_face:
            continue
        ncp, nep, nsp = cm[cp_i][k], em[ep_i][k], pm[sp_i][k]
        cands.append((max(cd[ncp], ed[nep], pd[nsp]), k, ncp, nep, nsp))
    cands.sort()
    for _, k, ncp, nep, nsp in cands:
        path.append(k)
        yield from phase2_search(ncp, nep, nsp, tables, max_depth - 1,
                                 budget, path)
        path.pop()
        if budget.aborted:
            return

def solve_cube(state, tables, total_cap=24, per_cube_seconds=120):
    """Two-phase solve. Returns (move list, stats) or (None, stats)."""
    deadline = time.time() + per_cube_seconds
    budget = SearchBudget(deadline)
    cp, co, ep, eo = state
    tw, fl, sl = twist_of(co), flip_of(eo), slice_of(ep)
    t0 = time.time()
    # phase 1: increasing depth from the heuristic lower bound
    h0 = max(tables['twist'][1][tw], tables['flip'][1][fl],
             tables['slice'][1][sl])
    tried_p1 = 0
    for d1 in range(h0, 13):
        if budget.aborted:
            break
        for p1 in phase1_search(tw, fl, sl, tables, d1, budget):
            tried_p1 += 1
            if tried_p1 > 200:
                break
            # apply p1 to get phase-2 start coords
            st = state
            for m in p1:
                st = compose(st, MOVE_CUBIE[m])
            cp2, co2, ep2, eo2 = st
            assert co2 == (0,) * 8 and eo2 == (0,) * 12
            cp2_i = perm_index(cp2)
            ep2_i = perm_index(tuple(ep2[i] for i in range(8)))
            sp2_i = perm_index(tuple(e - 8 for e in ep2[8:12]))
            rem = total_cap - len(p1)
            # iterative deepening on phase 2: first success is minimal for
            # this phase-1 prefix (plain DFS otherwise returns max-depth
            # solutions, which overstates length badly)
            h2 = max(tables['cp'][1][cp2_i], tables['epud'][1][ep2_i],
                     tables['slicep'][1][sp2_i])
            found = None
            for d2 in range(h2, rem + 1):
                if budget.aborted:
                    break
                for p2 in phase2_search(cp2_i, ep2_i, sp2_i, tables, d2,
                                        budget):
                    found = p2
                    break
                if found is not None or budget.aborted:
                    break
            if found is not None:
                moves = p1 + [tables['g1'][k] for k in found]
                stats = {'time': time.time() - t0, 'nodes': budget.nodes,
                         'p1_tried': tried_p1, 'p1_depth': len(p1),
                         'p2_depth': len(found)}
                return moves, stats
            if budget.aborted:
                break
        if budget.aborted:
            break
    stats = {'time': time.time() - t0, 'nodes': budget.nodes,
             'p1_tried': tried_p1, 'aborted': budget.aborted}
    return None, stats

# ---------------------------------------------------------------- scrambles
def gen_scramble(rng, length=None):
    """Random face-turn scramble, 16-18 moves, no cancelling neighbours
    (no two consecutive moves on the same face)."""
    if length is None:
        length = rng.randint(16, 18)
    seq = []
    prev_face = -1
    for _ in range(length):
        face = rng.randrange(6)
        while face == prev_face:
            face = rng.randrange(6)
        seq.append(face * 3 + rng.randrange(3))
        prev_face = face
    return seq

def scramble_to_text(seq):
    return ' '.join(MOVE_NAMES[m] for m in seq)
