"""Shared helpers for the PAD step curriculum: the WP-LDB extractor, k-NN, sample labelling, CSV."""
from typing import List

import numpy as np

from ..ldb import WPLDB
from .data import subject_of

LABEL = {'real': 0, 'real_attack': 1, 'synthetic': 1}


class _WPLDB:
    """WP-LDB as a fit/transform feature extractor (DC removed per image)."""

    def __init__(self, **kw):
        self.kw = {k: v for k, v in kw.items() if k in ('wavelet', 'level', 'measure', 'top_k')}
        self.ldb = None

    @staticmethod
    def _prep(img):
        g = np.asarray(img, float)
        g = g.mean(-1) if g.ndim == 3 else g
        return g - g.mean()

    def fit(self, images, labels):
        self.ldb = WPLDB(**self.kw).fit([self._prep(im) for im in images], np.asarray(labels))
        return self

    def transform(self, images):
        return np.array([self.ldb.transform_one(self._prep(im)) for im in images], float)


def _knn(k):
    from sklearn.neighbors import KNeighborsClassifier
    return KNeighborsClassifier(n_neighbors=k)


def _samples(cats, regex):
    return {c: [(p, LABEL[c], subject_of(p, regex) if c != 'synthetic' else None) for p in paths]
            for c, paths in cats.items()}


def to_csv(results: List[dict], path: str) -> None:
    import csv
    if not results:
        return
    fields = list(dict.fromkeys(k for r in results for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(results)
