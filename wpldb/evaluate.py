"""Subject-disjoint 5-fold cross-validated PAD evaluation using WP-LDB features.

Two protocols (ISO/IEC 30107-3 metrics, per-fold StandardScaler, k-NN):

* ``baseline``   train and test on bona fide vs. REAL presentation attacks.
* ``synthetic``  train on bona fide vs. SYNTHETIC attacks, test on bona fide vs. REAL attacks
                 (can synthetic attacks stand in for real ones at training time?).

The WP-LDB basis is fit on the training fold only, so it never sees the test fold.
"""
from typing import Dict, List

import numpy as np

from ..ldb import WPLDB
from .data import load_gray, subject_folds, subject_of
from .metrics import mean_std, pad_scores

PROTOCOLS = ('baseline', 'synthetic')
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


def cross_validate(cats, protocol, k=5, n_folds=5, regex=r'^(\d+)', seed=0, ldb_kw=None, cache=None):
    """Run one protocol with subject-disjoint k-fold CV; return mean+-std of the ISO metrics."""
    ldb_kw = ldb_kw or {}
    cache = {} if cache is None else cache
    s = _samples(cats, regex)
    real, ra, syn = s['real'], s['real_attack'], s['synthetic']
    if not real or not ra:
        raise SystemExit('need images in real/ and real_attack/ (both protocols test on real attacks)')
    if protocol == 'synthetic' and not syn:
        raise SystemExit('synthetic protocol needs images in synthetic/')

    folds = subject_folds([sub for _, _, sub in real + ra], n_folds, seed)

    def img(p):
        if p not in cache:
            cache[p] = load_gray(p)
        return cache[p]

    from sklearn.preprocessing import StandardScaler
    rows = []
    for fi, test_subj in enumerate(folds):
        test_subj = set(test_subj.tolist())
        test = [(p, l) for p, l, sub in real + ra if sub in test_subj]
        train_real = [(p, 0) for p, l, sub in real if sub not in test_subj]
        if protocol == 'baseline':
            train_attack = [(p, 1) for p, l, sub in ra if sub not in test_subj]
        else:
            rng = np.random.default_rng(seed + fi)
            pool = [p for p, _, _ in syn]
            pick = rng.choice(len(pool), size=min(len(train_real), len(pool)), replace=False)
            train_attack = [(pool[i], 1) for i in pick]
        train = train_real + train_attack
        if not train or not test or len({l for _, l in train}) < 2:
            continue
        ex = _WPLDB(**ldb_kw)
        Xtr = ex.fit([img(p) for p, _ in train], [l for _, l in train]).transform([img(p) for p, _ in train])
        Xte = ex.transform([img(p) for p, _ in test])
        sc = StandardScaler().fit(Xtr)
        clf = _knn(min(k, len(train))).fit(sc.transform(Xtr), [l for _, l in train])
        yp = clf.predict(sc.transform(Xte))
        rows.append(pad_scores(np.array([l for _, l in test]), np.array(yp)))
    if not rows:
        raise SystemExit(f'{protocol}: no usable folds (check subjects / regex)')
    return mean_std(rows), len(rows)


def evaluate(found, protocols=PROTOCOLS, k=5, n_folds=5, regex=r'^(\d+)', seed=0, ldb_kw=None):
    """Every dataset x protocol; returns a list of result rows (dicts)."""
    results = []
    for ds, cats in found.items():
        cache = {}
        for protocol in protocols:
            m, nf = cross_validate(cats, protocol, k, n_folds, regex, seed, ldb_kw, cache)
            row = {'dataset': ds, 'protocol': protocol, 'folds': nf}
            row.update({key: round(m[key], 4) for key in ('APCER', 'BPCER', 'ACER', 'accuracy')})
            row['ACER_std'] = round(m['ACER_std'], 4)
            results.append(row)
            print(f'  {ds:6s} {protocol:9s}  ACER {m["ACER"]:.3f}+-{m["ACER_std"]:.3f}  '
                  f'APCER {m["APCER"]:.3f}  BPCER {m["BPCER"]:.3f}  acc {m["accuracy"]:.3f}', flush=True)
    return results


def to_csv(results: List[dict], path: str) -> None:
    import csv
    if not results:
        return
    fields = list(dict.fromkeys(k for r in results for k in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(results)
