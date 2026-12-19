"""Local Discriminant Basis (Saito & Coifman, 1995) on top of the wavelet packet transform.

Reference
---------
N. Saito and R. R. Coifman, "Local discriminant bases and their applications",
Journal of Mathematical Imaging and Vision 5 (1995) 337-358.

Idea
----
The wavelet packet tree is an over-complete dictionary holding many orthonormal bases. LDB
picks the single orthonormal basis whose sub-bands separate the labelled classes best:

  1. accumulate a per-class "time-frequency energy map": the mean normalised energy each node
     carries for each class;
  2. score every node by a discriminant measure between the class maps (relative entropy by
     default), summed over all class pairs for the multi-class case;
  3. prune the tree bottom-up into the basis that maximises the total discriminant power;
  4. rank the chosen nodes and keep the top-k sub-band log-energies as the feature vector.

Works for 1-D signals and 2-D images (see wpldb.transform). Pure NumPy.
"""
from itertools import combinations
from typing import Dict, List, Sequence

import numpy as np

from .transform import energy_map, max_level_for, subbands_for

_EPS = 1e-12
MEASURES = ('kl', 'l2', 'hellinger')

# Cache the (expensive) wavelet-packet energy map per image content. The step curriculum re-fits
# WP-LDB ~30x, and fit + transform both decompose the same images, so without this each image is
# decomposed dozens of times. Keyed by content hash, so identical prepped images are decomposed once.
_EMAP_CACHE = {}


def _energy_map_cached(x, wavelet, level):
    x = np.asarray(x, float)
    key = (wavelet, int(level), x.shape, hash(x.tobytes()))
    v = _EMAP_CACHE.get(key)
    if v is None:
        v = energy_map(x, wavelet, level)
        _EMAP_CACHE[key] = v
    return v


def pairwise_discriminant(values: Sequence[float], measure: str) -> float:
    """Total discriminant power of one node across classes (sum over class pairs)."""
    v = [x + _EPS for x in values]
    total = 0.0
    for a, b in combinations(v, 2):
        if measure == 'l2':
            total += (a - b) ** 2
        elif measure == 'hellinger':
            total += (np.sqrt(a) - np.sqrt(b)) ** 2
        else:                                            # symmetric relative entropy (J-divergence)
            total += a * np.log(a / b) + b * np.log(b / a)
    return float(total)


def _as_arrays(X) -> List[np.ndarray]:
    if isinstance(X, np.ndarray) and X.ndim >= 2 and X.dtype != object:
        return [np.asarray(x, float) for x in X]       # stacked samples along axis 0
    return [np.asarray(x, float) for x in X]            # sequence / object array of samples


class WPLDB:
    """Wavelet Packet Local Discriminant Basis feature extractor.

    Parameters
    ----------
    wavelet : one of wpldb.available_wavelets() (default 'db2')
    level   : maximum packet depth (default 4); clipped to what the data size allows
    measure : discriminant measure, 'kl' | 'l2' | 'hellinger' (default 'kl')
    top_k   : number of sub-bands kept as features (default 12)

    Scikit-learn style: fit(X, y) then transform(X). X is a sequence of equally-dimensional
    arrays (all 1-D, or all 2-D), or an ndarray stacked along axis 0. y are integer class labels.

    Attributes after fit: nodes_ (selected node paths, most discriminant first), scores_,
    level_ (depth actually used), ndim_, classes_, feature_names_.
    """

    def __init__(self, wavelet: str = 'db2', level: int = 4, measure: str = 'kl', top_k: int = 12):
        if measure not in MEASURES:
            raise ValueError(f'measure must be one of {MEASURES}, not {measure!r}')
        self.wavelet = wavelet
        self.level = int(level)
        self.measure = measure
        self.top_k = int(top_k)
        self.nodes_: List[str] = []
        self.scores_: List[float] = []

    # ------------------------------------------------------------------ fit
    def fit(self, X, y) -> 'WPLDB':
        imgs = _as_arrays(X)
        y = np.asarray(y)
        if len(imgs) != len(y):
            raise ValueError('X and y have different lengths')
        ndim = imgs[0].ndim
        if any(im.ndim != ndim for im in imgs):
            raise ValueError('all samples must have the same number of dimensions (all 1-D or all 2-D)')
        classes = list(np.unique(y))
        if len(classes) < 2:
            raise ValueError('need at least two classes to select a discriminant basis')
        subs = subbands_for(ndim)
        lvl = min(self.level, min(max_level_for(im.shape, self.wavelet, self.level) for im in imgs))

        sums = {c: {} for c in classes}
        counts = {c: 0 for c in classes}
        for im, label in zip(imgs, y):
            acc = sums[label]
            for k, v in _energy_map_cached(im, self.wavelet, lvl).items():
                if k:                                     # skip the root
                    acc[k] = acc.get(k, 0.0) + v
            counts[label] += 1
        keys = sorted({k for acc in sums.values() for k in acc}, key=lambda s: (len(s), s))
        maps = {c: {k: sums[c].get(k, 0.0) / max(counts[c], 1) for k in keys} for c in classes}
        disc = {k: pairwise_discriminant([maps[c][k] for c in classes], self.measure) for k in keys}

        # bottom-up pruning to an orthonormal basis (a disjoint cut of the packet tree)
        agg: Dict[str, float] = {}
        basis: Dict[str, List[str]] = {}
        for d in range(lvl, 0, -1):
            for k in [x for x in keys if len(x) == d]:
                children = [k + sb for sb in subs]
                have_children = any(c in agg for c in children)
                child_sum = sum(agg.get(c, 0.0) for c in children)
                if not have_children or disc[k] >= child_sum:
                    agg[k], basis[k] = disc[k], [k]       # keep this node, prune its subtree
                else:
                    agg[k], basis[k] = child_sum, [b for c in children for b in basis[c]]
        roots = [k for k in keys if len(k) == 1]
        selected = sorted({b for r in roots for b in basis[r]}, key=lambda k: disc[k], reverse=True)

        self.nodes_ = selected[:self.top_k]
        self.scores_ = [float(disc[k]) for k in self.nodes_]
        self.level_ = lvl
        self.ndim_ = ndim
        self.classes_ = classes
        self.energy_maps_ = maps
        return self

    # ------------------------------------------------------------------ transform
    @property
    def n_features_(self) -> int:
        return len(self.nodes_)

    @property
    def feature_names_(self) -> List[str]:
        return [f'wp[{n}]' for n in self.nodes_]

    def _check_fitted(self):
        if not self.nodes_:
            raise RuntimeError('WPLDB is not fitted; call fit(X, y) first')

    def transform_one(self, x: np.ndarray) -> np.ndarray:
        self._check_fitted()
        em = _energy_map_cached(x, self.wavelet, self.level_)
        return np.array([np.log(em.get(n, 0.0) + 1e-6) for n in self.nodes_], float)

    def transform(self, X) -> np.ndarray:
        self._check_fitted()
        return np.array([self.transform_one(x) for x in _as_arrays(X)], float).reshape(-1, self.n_features_)

    def fit_transform(self, X, y) -> np.ndarray:
        return self.fit(X, y).transform(X)

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        self._check_fitted()
        return {'wavelet': self.wavelet, 'level': self.level_, 'measure': self.measure,
                'top_k': self.top_k, 'ndim': self.ndim_, 'classes': [int(c) for c in self.classes_],
                'nodes': list(self.nodes_), 'scores': list(self.scores_)}

    @classmethod
    def from_dict(cls, d: dict) -> 'WPLDB':
        m = cls(d['wavelet'], d['level'], d['measure'], d['top_k'])
        m.nodes_ = list(d['nodes'])
        m.scores_ = list(d.get('scores', []))
        m.level_ = int(d['level'])
        m.ndim_ = int(d.get('ndim', 2))
        m.classes_ = list(d.get('classes', [0, 1]))
        return m

    def save(self, path: str) -> None:
        import json
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'WPLDB':
        import json
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def __repr__(self) -> str:
        state = f'{self.n_features_} nodes' if self.nodes_ else 'unfitted'
        return f'WPLDB(wavelet={self.wavelet!r}, level={self.level}, measure={self.measure!r}, top_k={self.top_k}; {state})'
