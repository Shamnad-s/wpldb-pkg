import numpy as np
from wpldb import CORAL, coral_align


def test_aligned_covariance_matches_target():
    rng = np.random.default_rng(0)
    # source and target with different covariances
    Xs = rng.standard_normal((400, 5)) @ np.diag([3, 1, 1, 1, 1])
    Xt = rng.standard_normal((400, 5)) @ np.diag([1, 1, 4, 1, 1])
    Xa = coral_align(Xs, Xt)
    Ca, Ct = np.cov(Xa, rowvar=False), np.cov(Xt, rowvar=False)
    # after alignment the source covariance should be close to the target covariance
    assert np.linalg.norm(Ca - Ct) < 0.3 * np.linalg.norm(Ct)


def test_shape_and_fit_transform():
    rng = np.random.default_rng(1)
    Xs, Xt = rng.standard_normal((50, 8)), rng.standard_normal((70, 8))
    A = CORAL().fit(Xs, Xt)
    out = A.transform(Xs)
    assert out.shape == Xs.shape and np.isfinite(out).all()


def test_identity_when_same_distribution():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((300, 4))
    Xa = coral_align(X, X)
    assert np.linalg.norm(np.cov(Xa, rowvar=False) - np.cov(X, rowvar=False)) < 1e-6
