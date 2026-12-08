#!/usr/bin/env python3
"""Rubik's v2: combined pair pruning tables via numpy-vectorised BFS.

Builds BFS distance tables over *pairs* of coordinates, which give a much
stronger admissible heuristic than max-of-singles:
  phase 1: (twist,flip) 2187*2048, (twist,slice) 2187*495, (flip,slice) 2048*495
  phase 2: (cp,slicep) 40320*24, (epud,slicep) 40320*24
Tables are saved to rubik_pair_tables.pkl as python lists (fast indexing in
the search) plus numpy arrays.
"""
import pickle
import time

import numpy as np


def build_pair_table(mt1, mt2, n1, n2, moves, name, solved1=0, solved2=0):
    """BFS over combined coordinate (c1, c2), index = c1*n2 + c2.
    mt1/mt2: move tables as np arrays shape (n, len(moves)). Distances are
    measured from the SOLVED combined coordinate (solved1, solved2) — note
    the solved slice coordinate is 494, not 0."""
    t0 = time.time()
    origin = solved1 * n2 + solved2
    dist = np.full(n1 * n2, -1, dtype=np.int16)
    dist[origin] = 0
    frontier = np.array([origin], dtype=np.int64)
    depth = 0
    total = 1
    while len(frontier):
        depth += 1
        c1 = frontier // n2
        c2 = frontier % n2
        new_parts = []
        for m in moves:
            idx = mt1[c1, m].astype(np.int64) * n2 + mt2[c2, m]
            mask = dist[idx] < 0
            idx2 = idx[mask]
            if len(idx2):
                dist[idx2] = depth
                new_parts.append(idx2)
        if not new_parts:
            break
        frontier = np.unique(np.concatenate(new_parts))
        total += len(frontier)
    print(f"{name}: states={n1*n2} reached={total} maxdist={depth-1} "
          f"time={time.time()-t0:.1f}s", flush=True)
    return dist


def main():
    t = pickle.load(open('rubik_tables.pkl', 'rb'))
    out = {}
    tm = np.array(t['twist'][0], dtype=np.int32)
    fm = np.array(t['flip'][0], dtype=np.int32)
    sm = np.array(t['slice'][0], dtype=np.int32)
    cm = np.array(t['cp'][0], dtype=np.int32)
    em = np.array(t['epud'][0], dtype=np.int32)
    pm = np.array(t['slicep'][0], dtype=np.int32)
    m18 = list(range(18))
    m10 = list(range(10))
    out['tf'] = build_pair_table(tm, fm, 2187, 2048, m18, 'twist+flip')
    out['ts'] = build_pair_table(tm, sm, 2187, 495, m18, 'twist+slice',
                                 solved2=494)
    out['fs'] = build_pair_table(fm, sm, 2048, 495, m18, 'flip+slice',
                                 solved2=494)
    out['cps'] = build_pair_table(cm, pm, 40320, 24, m10, 'cp+slicep')
    out['eps'] = build_pair_table(em, pm, 40320, 24, m10, 'epud+slicep')
    with open('rubik_pair_tables.pkl', 'wb') as f:
        pickle.dump({k: v.tolist() for k, v in out.items()}, f,
                    protocol=pickle.HIGHEST_PROTOCOL)
    print('saved rubik_pair_tables.pkl', flush=True)


if __name__ == '__main__':
    main()
