"""CORAL — CORrelation ALignment (Sun, Feng & Saenko, AAAI 2016).

A second-order domain-adaptation preprocessing: it aligns the mean and covariance of a *source*
feature set to a *target* feature set, so a model trained on the source generalises better to the
target. No target labels are needed — only the target features' statistics.

    X_aligned = (X_s - mu_s) @ C_s^{-1/2} @ C_t^{1/2} + mu_t        (recenter=True, default)
    X_aligned =  X_s        @ C_s^{-1/2} @ C_t^{1/2}                (recenter=False, covariance only)

``C_s`` and ``C_t`` are trace-regularised covariances. With WP-LDB features this reduces the
distribution shift between synthetic and real images (e.g. align synthetic-attack features to the
real-attack statistics before training a PAD classifier). The alignment degrades gracefully: if a
covariance cannot be estimated, or the result is non-finite, the features are returned unchanged.
"""
import numpy as np

__all__ = ['CORAL', 'coral_align']


def _reg_cov(X, eps):
    """Trace-regularised covariance of X (rows = samples); None if fewer than 2 samples."""
    X = np.atleast_2d(np.asarray(X, float))
    n, d = X.shape
    if n < 2:
        return None
    C = np.atleast_2d(np.cov(X, rowvar=False))
    ridge = eps * (np.trace(C) / max(d, 1)) + eps
    return C + ridge * np.eye(d)


def _pow_sym(C, power, eps):
    """Matrix power of a symmetric PSD matrix via eigendecomposition (eigenvalues floored at eps)."""
    w, V = np.linalg.eigh(C)
    w = np.clip(w, eps, None)
    return (V * (w ** power)) @ V.T


class CORAL:
    """Correlation Alignment for feature mean/covariance domain adaptation."""

    def __init__(self, eps: float = 1e-6, recenter: bool = True):
        self.eps = float(eps)
        self.recenter = bool(recenter)
        self.A_ = None
        self.mu_s_ = None
        self.mu_t_ = None
        self.ok_ = False

    def fit(self, source, target):
        Xs = np.atleast_2d(np.asarray(source, float))
        Xt = np.atleast_2d(np.asarray(target, float))
        if Xs.shape[1] != Xt.shape[1]:
            raise ValueError('source and target must have the same number of features')
        self.mu_s_ = Xs.mean(0)
        self.mu_t_ = Xt.mean(0)
        Cs, Ct = _reg_cov(Xs, self.eps), _reg_cov(Xt, self.eps)
        if Cs is None or Ct is None:                       # not enough samples to align
            self.A_ = np.eye(Xs.shape[1])
            self.ok_ = False
        else:
            self.A_ = _pow_sym(Cs, -0.5, self.eps) @ _pow_sym(Ct, 0.5, self.eps)
            self.ok_ = True
        return self

    def transform(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        if self.A_ is None:
            raise RuntimeError('call fit(source, target) before transform()')
        if not self.ok_:                                   # covariance unavailable -> leave unchanged
            return X.copy()
        out = (X - self.mu_s_) @ self.A_ + self.mu_t_ if self.recenter else X @ self.A_
        if not np.isfinite(out).all():                     # numerical breakdown -> leave unchanged
            return X.copy()
        return out

    def fit_transform(self, source, target):
        return self.fit(source, target).transform(source)


def coral_align(source, target, eps: float = 1e-6, recenter: bool = True):
    """One-shot helper: return ``source`` aligned onto ``target``'s mean and covariance."""
    return CORAL(eps=eps, recenter=recenter).fit_transform(source, target)