"""Orthonormal wavelet packet transform for 1-D signals and 2-D images, in pure NumPy.

A wavelet *packet* transform recursively splits BOTH the low- and high-frequency sub-bands,
unlike the plain DWT which only splits the low-pass band. That yields a full tree of sub-bands:

* 1-D: a binary tree, children 'a' (approx) and 'd' (detail).
* 2-D: a quad-tree, children 'a' (approx), 'h' (horizontal), 'v' (vertical), 'd' (diagonal).

The transform here uses periodic extension and critical downsampling, so it is exactly
orthonormal: the energy of a node equals the summed energy of its children, and the whole level
sums to the signal energy (checked in the test-suite via Parseval's theorem).

Only NumPy is required.
"""
from typing import Dict, List, Tuple

import numpy as np

# Orthonormal decomposition low-pass filters (same coefficients as PyWavelets `dec_lo`).
WAVELETS: Dict[str, List[float]] = {
    'haar': [0.7071067811865476, 0.7071067811865476],
    'db1': [0.7071067811865476, 0.7071067811865476],
    'db2': [-0.12940952255092145, 0.22414386804185735, 0.8365163037378079, 0.48296291314469025],
    'db3': [0.035226291882100656, -0.08544127388224149, -0.13501102001039084, 0.4598775021193313,
            0.8068915093133388, 0.3326705529509569],
    'db4': [-0.010597401784997278, 0.032883011666982945, 0.030841381835986965, -0.18703481171888114,
            -0.02798376941698385, 0.6308807679295904, 0.7148465705525415, 0.23037781330885523],
    'sym4': [-0.07576571478927333, -0.02963552764599851, 0.49761866763201545, 0.8037387518059161,
             0.29785779560527736, -0.09921954357684722, -0.012603967262037833, 0.032223100604042702],
}

SUBBANDS_1D = ('a', 'd')
SUBBANDS_2D = ('a', 'h', 'v', 'd')
_EPS = 1e-12


def available_wavelets() -> List[str]:
    return sorted(WAVELETS)


def filters(wavelet: str) -> Tuple[np.ndarray, np.ndarray]:
    """(low-pass, high-pass) decomposition filters; high-pass is the QMF g[k]=(-1)^k h[L-1-k]."""
    if wavelet not in WAVELETS:
        raise ValueError(f'unknown wavelet {wavelet!r}; choose from {available_wavelets()}')
    lo = np.asarray(WAVELETS[wavelet], float)
    hi = lo[::-1].copy()
    hi[1::2] *= -1.0
    return lo, hi


def subbands_for(ndim: int) -> Tuple[str, ...]:
    if ndim == 1:
        return SUBBANDS_1D
    if ndim == 2:
        return SUBBANDS_2D
    raise ValueError('wpldb supports 1-D signals and 2-D images only')


def _down(x: np.ndarray, f: np.ndarray, axis: int) -> np.ndarray:
    """Convolve with f and downsample by 2 along `axis`, periodic: y[n] = sum_k f[k] x[2n+k]."""
    x = np.moveaxis(x, axis, 0)
    n = x.shape[0]
    if n % 2:                                       # keep length even
        x = np.concatenate([x, x[-1:]], 0)
        n += 1
    m, L = n // 2, len(f)
    idx = (2 * np.arange(m)[:, None] + np.arange(L)[None, :]) % n
    y = np.tensordot(f, x[idx], axes=(0, 1))        # sum_k f[k] * x[idx[:, k]]
    return np.moveaxis(y, 0, axis)


def split(block: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> Dict[str, np.ndarray]:
    """One wavelet-packet level: a block -> its child sub-bands (2 for 1-D, 4 for 2-D)."""
    if block.ndim == 1:
        return {'a': _down(block, lo, 0), 'd': _down(block, hi, 0)}
    low, high = _down(block, lo, 0), _down(block, hi, 0)
    return {'a': _down(low, lo, 1), 'h': _down(low, hi, 1),
            'v': _down(high, lo, 1), 'd': _down(high, hi, 1)}


def max_level_for(shape: Tuple[int, ...], wavelet: str, want: int) -> int:
    """Largest safe packet depth: every sub-band stays at least as long as the filter."""
    L = len(WAVELETS[wavelet])
    lvl, m = 0, min(shape)
    while lvl < want and m // 2 >= max(L, 2):
        m //= 2
        lvl += 1
    return max(lvl, 1)


def decompose(x: np.ndarray, wavelet: str, level: int) -> Dict[str, np.ndarray]:
    """Full wavelet-packet tree coefficients down to `level`. key = node path ('' is the root)."""
    lo, hi = filters(wavelet)
    x = np.asarray(x, float)
    out = {'': x}
    frontier = {'': x}
    for _ in range(level):
        nxt = {}
        for path, block in frontier.items():
            for sb, child in split(block, lo, hi).items():
                nxt[path + sb] = child
        out.update(nxt)
        frontier = nxt
    return out


def energy_map(x: np.ndarray, wavelet: str, level: int) -> Dict[str, float]:
    """Normalised sub-band energy of every node down to `level`.

    value = (sum of squared coefficients in the node) / (total signal energy), so the children
    of a node sum to it and each whole level sums to 1. Scale-independent, so inputs of
    different sizes are comparable.
    """
    x = np.asarray(x, float)
    total = float((x * x).sum()) + _EPS
    return {p: float((c * c).sum()) / total for p, c in decompose(x, wavelet, level).items()}
