import numpy as np
from wpldb import CORAL, coral_align


def test_aligns_mean_and_covariance():
    rng = np.random.default_rng(0)
    Xs = rng.standard_normal((400, 5)) @ np.diag([3, 1, 1, 1, 1]) + 5.0
    Xt = rng.standard_normal((400, 5)) @ np.diag([1, 1, 4, 1, 1]) - 2.0
    Xa = coral_align(Xs, Xt)
    assert np.linalg.norm(np.cov(Xa, rowvar=False) - np.cov(Xt, rowvar=False)) < 0.3 * np.linalg.norm(np.cov(Xt, rowvar=False))
    assert np.linalg.norm(Xa.mean(0) - Xt.mean(0)) < 0.1 * np.linalg.norm(Xt.mean(0) + 1)


def test_covariance_only_mode():
    rng = np.random.default_rng(5)
    Xs, Xt = rng.standard_normal((200, 4)), rng.standard_normal((200, 4))
    Xa = coral_align(Xs, Xt, recenter=False)
    assert Xa.shape == Xs.shape and np.isfinite(Xa).all()


def test_graceful_when_too_few_samples():
    rng = np.random.default_rng(1)
    src = rng.standard_normal((1, 6))
    tgt = rng.standard_normal((50, 6))
    out = coral_align(src, tgt)
    assert np.allclose(out, src)


def test_identity_when_same_distribution():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((300, 4))
    Xa = coral_align(X, X)
    assert np.linalg.norm(np.cov(Xa, rowvar=False) - np.cov(X, rowvar=False)) < 1e-6


def test_output_is_finite_on_degenerate_features():
    rng = np.random.default_rng(3)
    Xs = np.column_stack([rng.standard_normal(100), np.ones(100)])
    Xt = np.column_stack([rng.standard_normal(100), np.ones(100)])
    out = coral_align(Xs, Xt)
    assert np.isfinite(out).all()