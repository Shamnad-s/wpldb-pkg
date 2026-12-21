"""CORAL — CORrelation ALignment (Sun, Feng & Saenko, AAAI 2016).

A second-order domain-adaptation preprocessing: it aligns the covariance of a *source* feature set
to a *target* feature set, so a model trained on the source generalises better to the target. No
target labels are needed — only the target features' covariance.

    X_aligned = (X_s - mu_s) @ C_s^{-1/2} @ C_t^{1/2}   (+ mu_t when recenter=True)

where ``C_s`` and ``C_t`` are the regularised covariances of the source and target features. With
WP-LDB features this reduces the distribution shift between synthetic and real images (e.g. align
synthetic-attack features to the real-attack covariance before training a PAD classifier).
"""
import numpy as np

__all__ = ['CORAL', 'coral_align']


def _cov(X, eps):
    X = np.atleast_2d(np.asarray(X, float))
    d = X.shape[1]
    if X.shape[0] < 2:                       # not enough samples for a covariance
        return np.eye(d)
    C = np.cov(X, rowvar=False)
    C = np.atleast_2d(C)
    return C + eps * np.eye(d)


def _pow_sym(C, power, eps):
    """Matrix power of a symmetric PSD matrix via eigendecomposition."""
    w, V = np.linalg.eigh(C)
    w = np.clip(w, eps, None)
    return (V * (w ** power)) @ V.T


class CORAL:
    """Correlation Alignment for feature-covariance domain adaptation.

    Parameters
    ----------
    eps : float
        Ridge added to each covariance for numerical stability.
    recenter : bool
        If True, also shift the source mean onto the target mean.

    Attributes
    ----------
    A_ : ndarray (d, d)
        The alignment matrix ``C_s^{-1/2} @ C_t^{1/2}``.
    """

    def __init__(self, eps: float = 1e-5, recenter: bool = False):
        self.eps = float(eps)
        self.recenter = bool(recenter)
        self.A_ = None
        self.mu_s_ = None
        self.mu_t_ = None

    def fit(self, source, target):
        Xs = np.atleast_2d(np.asarray(source, float))
        Xt = np.atleast_2d(np.asarray(target, float))
        if Xs.shape[1] != Xt.shape[1]:
            raise ValueError('source and target must have the same number of features')
        self.mu_s_ = Xs.mean(0)
        self.mu_t_ = Xt.mean(0)
        self.A_ = _pow_sym(_cov(Xs, self.eps), -0.5, self.eps) @ _pow_sym(_cov(Xt, self.eps), 0.5, self.eps)
        return self

    def transform(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        if self.A_ is None:
            raise RuntimeError('call fit(source, target) before transform()')
        if self.recenter:
            return (X - self.mu_s_) @ self.A_ + self.mu_t_
        return X @ self.A_

    def fit_transform(self, source, target):
        return self.fit(source, target).transform(source)


def coral_align(source, target, eps: float = 1e-5, recenter: bool = False):
    """One-shot helper: return ``source`` aligned onto ``target``'s covariance."""
    return CORAL(eps=eps, recenter=recenter).fit_transform(source, target)
