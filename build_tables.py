#!/usr/bin/env python3
"""Build the single-coordinate pruning tables for rubik_two_phase.py.

Runs the BFS table builder from rubik_two_phase and saves the result to
rubik_tables.pkl (the file rubik_v2.py and rubik_build_pairs.py load).
Regenerating from scratch takes roughly a minute on a modern machine;
the generated file is ~3 MB. Run from this directory:

    python3 build_tables.py
"""
import pickle
import time

import rubik_two_phase as R


def main():
    t0 = time.time()
    tables = R.build_tables()
    with open('rubik_tables.pkl', 'wb') as f:
        pickle.dump(tables, f, protocol=pickle.HIGHEST_PROTOCOL)
    sizes = {k: (len(v[0]) if isinstance(v, tuple) else len(v))
             for k, v in tables.items()}
    print('built rubik_tables.pkl in %.1fs; table sizes: %s'
          % (time.time() - t0, sizes), flush=True)


if __name__ == '__main__':
    main()
