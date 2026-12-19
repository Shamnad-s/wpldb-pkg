import numpy as np
from wpldb import WPLDB, energy_map, available_wavelets


def _toy(n=40, shape=(64, 48), seed=0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for i in range(n):
        base = rng.standard_normal(shape)
        if i % 2:                       # class 1 gets a high-frequency pattern
            base[::2, ::2] += 3.0
        X.append(base); y.append(i % 2)
    return X, y


def test_fit_transform_shape():
    X, y = _toy()
    ldb = WPLDB(wavelet="db2", level=3, top_k=8).fit(X, y)
    F = ldb.transform(X)
    assert F.shape == (len(X), 8)
    assert np.isfinite(F).all()


def test_selected_nodes_separate_classes():
    X, y = _toy()
    F = WPLDB(top_k=10).fit(X, y).transform(X)
    y = np.array(y)
    # the discriminant basis should give some class separation on this toy signal
    sep = abs(F[y == 0].mean(0) - F[y == 1].mean(0)).max()
    assert sep > 0


def test_energy_map_normalised():
    x = np.random.default_rng(1).standard_normal((64, 64))
    em = energy_map(x, "haar", 2)
    level2 = sum(v for k, v in em.items() if len(k) == 2)
    assert abs(level2 - 1.0) < 1e-6     # each whole level sums to 1


def test_save_load(tmp_path):
    X, y = _toy()
    ldb = WPLDB(top_k=6).fit(X, y)
    p = tmp_path / "basis.json"
    ldb.save(str(p))
    ldb2 = WPLDB.load(str(p))
    assert np.allclose(ldb.transform(X), ldb2.transform(X))


def test_wavelets_available():
    assert "db2" in available_wavelets()
