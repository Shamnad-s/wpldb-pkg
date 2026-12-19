"""Command line for the wpldb package.

    python -m wpldb selftest                         # orthonormality + a toy LDB fit
    python -m wpldb evaluate --data-root data        # subject-disjoint 5-fold PAD evaluation

The evaluation expects data/<DATASET>/{real,real_attack,synthetic}/ image folders.
"""
import argparse

import numpy as np

from .ldb import WPLDB
from .transform import available_wavelets, energy_map, max_level_for, subbands_for


def _selftest():
    rng = np.random.default_rng(0)
    for wav in available_wavelets():
        for shape in [(256,), (64, 48)]:
            x = rng.standard_normal(shape)
            lvl = max_level_for(shape, wav, 3)
            em = energy_map(x, wav, lvl)
            leaves = sum(v for k, v in em.items() if len(k) == lvl)
            assert abs(leaves - 1.0) < 1e-6, f'{wav} {shape}: energy not preserved ({leaves})'
            subs = subbands_for(len(shape))
            for d in range(1, lvl):
                for k in [n for n in em if len(n) == d]:
                    kids = sum(em[k + s] for s in subs)
                    assert abs(kids - em[k]) < 1e-6, f'{wav} {shape}: node {k} != sum of children'
    print(f'orthonormal packet transform OK for 1-D and 2-D, wavelets {available_wavelets()}')

    rng = np.random.default_rng(1)
    X, y = [], []
    for i in range(60):
        img = rng.standard_normal((64, 48))
        if i % 2:
            img[::2, ::2] += rng.standard_normal((32, 24)) * 2.0
            y.append(1)
        else:
            y.append(0)
        X.append(img)
    ldb = WPLDB('db2', 3, 'kl', 8).fit(X, y)
    assert ldb.transform(X).shape == (60, ldb.n_features_)
    print(f'LDB fit/transform OK: basis {ldb.n_features_} nodes {ldb.nodes_}')
    print('wpldb self-check PASSED')
    return 0


def _evaluate(a):
    from .pad import discover, evaluate, to_csv
    found = discover(a.data_root, a.datasets)
    print(f'datasets: {a.datasets}   protocols: {a.protocols}   WP-LDB '
          f'(wavelet={a.wavelet}, level={a.level}, top_k={a.top_k})')
    ldb_kw = dict(wavelet=a.wavelet, level=a.level, measure=a.measure, top_k=a.top_k)
    results = evaluate(found, a.protocols, a.k, a.folds, a.subject_regex, a.seed, ldb_kw)
    if a.output:
        to_csv(results, a.output)
        print(f'\nresults written to {a.output}')
    return 0


def _steps(a):
    from .pad import discover, evaluate_steps, to_csv
    found = discover(a.data_root, a.datasets)
    print(f'Step 0..5 curriculum   datasets: {a.datasets}   WP-LDB '
          f'(wavelet={a.wavelet}, level={a.level}, top_k={a.top_k})  (metrics in %)')
    ldb_kw = dict(wavelet=a.wavelet, level=a.level, measure=a.measure, top_k=a.top_k)
    results = evaluate_steps(found, a.k, a.folds, a.subject_regex, a.seed, ldb_kw, per_fold=a.per_fold)
    if a.output:
        to_csv(results, a.output)
        print(f'\nresults written to {a.output}')
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog='wpldb',
                                description='WP-LDB feature extraction + PAD evaluation')
    sub = p.add_subparsers(dest='cmd')

    sub.add_parser('selftest', help='orthonormality + a toy LDB fit')

    from .pad import PROTOCOLS
    e = sub.add_parser('evaluate', help='subject-disjoint k-fold PAD evaluation with WP-LDB')
    e.add_argument('--data-root', default='data',
                   help='folder containing <DATASET>/{real,real_attack,synthetic}')
    e.add_argument('--datasets', nargs='+', default=['PLUS', 'IDIAP', 'SCUT'])
    e.add_argument('--protocols', nargs='+', default=list(PROTOCOLS), choices=PROTOCOLS)
    e.add_argument('--k', type=int, default=5, help='k for k-NN')
    e.add_argument('--folds', type=int, default=5)
    e.add_argument('--subject-regex', default=r'^(\d+)',
                   help='regex capturing the subject id in a file name')
    e.add_argument('--seed', type=int, default=0)
    e.add_argument('--output', default='', help='write the results table to this CSV')
    e.add_argument('--wavelet', default='db2')
    e.add_argument('--level', type=int, default=4)
    e.add_argument('--measure', default='kl', choices=['kl', 'l2', 'hellinger'])
    e.add_argument('--top-k', type=int, default=16)

    st = sub.add_parser('steps', help='Step 0..5 curriculum (reduce real training set, inject synthetic)')
    st.add_argument('--data-root', default='data',
                    help='folder containing <DATASET>/{real,real_attack,synthetic}')
    st.add_argument('--datasets', nargs='+', default=['PLUS', 'IDIAP', 'SCUT'])
    st.add_argument('--k', type=int, default=5, help='k for k-NN')
    st.add_argument('--folds', type=int, default=5)
    st.add_argument('--per-fold', action='store_true', help='also write one row per CV fold')
    st.add_argument('--subject-regex', default=r'^(\d+)',
                    help='regex capturing the subject id in a file name')
    st.add_argument('--seed', type=int, default=0)
    st.add_argument('--output', default='', help='write the step results table to this CSV')
    st.add_argument('--wavelet', default='db2')
    st.add_argument('--level', type=int, default=4)
    st.add_argument('--measure', default='kl', choices=['kl', 'l2', 'hellinger'])
    st.add_argument('--top-k', type=int, default=16)

    a = p.parse_args(argv)
    if a.cmd == 'evaluate':
        return _evaluate(a)
    if a.cmd == 'steps':
        return _steps(a)
    return _selftest()           # default / 'selftest'


if __name__ == '__main__':
    raise SystemExit(main())
