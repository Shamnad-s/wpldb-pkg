"""Run `python -m wpldb` for a quick self-check (orthonormality + a toy LDB fit)."""
import numpy as np

from .ldb import WPLDB
from .transform import SUBBANDS_2D, available_wavelets, energy_map, max_level_for, subbands_for


def _check_orthonormal():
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


def _check_ldb():
    rng = np.random.default_rng(1)
    X, y = [], []
    for i in range(60):
        img = rng.standard_normal((64, 48))
        if i % 2:
            img[::2, ::2] += rng.standard_normal((32, 24)) * 2.0     # class 1: extra fine detail
            y.append(1)
        else:
            y.append(0)
        X.append(img)
    ldb = WPLDB('db2', 3, 'kl', 8).fit(X, y)
    F = ldb.transform(X)
    assert F.shape == (60, ldb.n_features_)
    d = WPLDB.from_dict(ldb.to_dict())
    assert np.allclose(d.transform_one(X[0]), ldb.transform_one(X[0]))
    print(f'LDB fit/transform/serialize OK: basis {ldb.n_features_} nodes {ldb.nodes_}')


if __name__ == '__main__':
    _check_orthonormal()
    _check_ldb()
    print('wpldb self-check PASSED')
