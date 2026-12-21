"""wpldb - Wavelet Packet Local Discriminant Basis feature extraction, in pure NumPy.

Quick start
-----------
    import numpy as np
    from wpldb import WPLDB

    # X: a list of 2-D images (or 1-D signals); y: integer class labels
    ldb = WPLDB(wavelet='db2', level=4, measure='kl', top_k=12).fit(X, y)
    features = ldb.transform(X)          # (n_samples, top_k) sub-band log-energies
    print(ldb.nodes_)                    # which wavelet-packet sub-bands were selected

Save / load a fitted basis:
    ldb.save('basis.json'); ldb2 = WPLDB.load('basis.json')

Optional scikit-learn transformer (needs scikit-learn):
    from wpldb import WPLDBTransformer
"""
from .ldb import MEASURES, WPLDB, pairwise_discriminant
from .transform import (WAVELETS, available_wavelets, decompose, energy_map, filters,
                        max_level_for)
from .coral import CORAL, coral_align

# single source of truth: the installed distribution version (never drifts from pyproject.toml)
try:
    from importlib.metadata import PackageNotFoundError, version
    __version__ = version('wpldb')
except Exception:                      # running from source, not installed
    __version__ = '0.0.0'

__all__ = [
    'WPLDB', 'WPLDBTransformer', 'pairwise_discriminant', 'MEASURES',
    'WAVELETS', 'available_wavelets', 'filters', 'decompose', 'energy_map', 'max_level_for',
    'CORAL', 'coral_align',
    '__version__',
]


def __getattr__(name):                 # lazy, so scikit-learn stays an optional dependency
    if name == 'WPLDBTransformer':
        from ._sklearn import WPLDBTransformer
        return WPLDBTransformer
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
