"""Step 0..5 PAD curriculum with WP-LDB features.

For each held-out test fold (always tested on bona fide vs. REAL attack), the other 4 folds are the
training pool, sliced per step. "Real" = bona fide, "Fake" = real attack, "SynGAN" = synthetic:

    baseline (Step 0)  train 4/5  (Real + Fake)
    step1    (Step 1)  train 2/5  (Real + Fake)
    step2    (Step 2)  train 1/5  (Real + Fake)
    step3    (Step 3)  train 1/5 (Real + Fake) + 1/5 (Real + SynGAN)
    step4    (Step 4)  train 1/5 (Real + Fake) + 3/5 (Real + SynGAN)
    step5    (Step 5)  train 4/5 (Real + SynGAN)   (synthetic only)

Synthetic images carry no subject identity, so they are split into one chunk per training fold and
balanced to that fold's bona-fide count. Metrics are ISO/IEC 30107-3, reported as percentages.
"""
from typing import List

import numpy as np

from .data import load_gray, subject_folds
from .metrics import mean_std, pad_scores
from ._core import _WPLDB, _knn, _samples
from ..coral import CORAL

STEPS = ('baseline', 'step1', 'step2', 'step3', 'step4', 'step5')


def _by_fold(items, folds):
    groups = []
    for fs in folds:
        sset = set(fs.tolist())
        groups.append([(p, l) for p, l, sub in items if sub in sset])
    return groups


def run_steps(cats, k, n_folds, regex, seed, ldb_kw, cache, tag='', coral=False):
    s = _samples(cats, regex)
    real, ra, syn = s['real'], s['real_attack'], s['synthetic']
    if not real or not ra:
        raise SystemExit("the step curriculum needs both real/ and real_attack/ images")
    if not syn:
        raise SystemExit("the step curriculum needs synthetic/ images (steps 3-5)")

    if n_folds != 5:
        raise SystemExit('the step curriculum is defined for 5 folds (the "fifths"); use --folds 5')
    folds = subject_folds([sub for _, _, sub in real + ra], n_folds, seed)
    syn_paths = [p for p, _, _ in syn]

    def img(p):
        if p not in cache:
            cache[p] = load_gray(p)
        return cache[p]

    from sklearn.preprocessing import StandardScaler
    rows = {st: [] for st in STEPS}
    for ti in range(len(folds)):
        print(f'    {tag} fold {ti + 1}/{len(folds)} ...', flush=True)
        test_subj = set(folds[ti].tolist())
        test = [(p, l) for p, l, sub in real + ra if sub in test_subj]
        train_folds = [folds[j] for j in range(len(folds)) if j != ti]

        bf = _by_fold([(p, 0, sub) for p, _, sub in real], train_folds)
        fk = _by_fold([(p, 1, sub) for p, _, sub in ra], train_folds)

        rng = np.random.default_rng(seed + ti)
        chunks = np.array_split(rng.permutation(len(syn_paths)), len(train_folds))
        syn_fold = [[syn_paths[i] for i in ch] for ch in chunks]

        def real_fake(idxs):
            tr = []
            for j in idxs:
                tr += [(p, 0, 'real') for p, _ in bf[j]] + [(p, 1, 'ra') for p, _ in fk[j]]
            return tr

        def real_syn(idxs):
            tr = []
            for j in idxs:
                tr += [(p, 0, 'real') for p, _ in bf[j]]
                nb, pool = len(bf[j]), syn_fold[j]
                take = pool if len(pool) <= nb else [pool[i] for i in rng.choice(len(pool), nb, replace=False)]
                tr += [(p, 1, 'syn') for p in take]
            return tr

        compose = {
            'baseline': real_fake([0, 1, 2, 3]),
            'step1':    real_fake([0, 1]),
            'step2':    real_fake([0]),
            'step3':    real_fake([0]) + real_syn([1]),
            'step4':    real_fake([0]) + real_syn([1, 2, 3]),
            'step5':    real_syn([0, 1, 2, 3]),
        }
        for st, train in compose.items():
            if not train or len({l for _, l, _ in train}) < 2:
                continue
            ex = _WPLDB(**ldb_kw)
            tr_imgs = [img(p) for p, _, _ in train]
            ytr = [l for _, l, _ in train]
            srcs = [s for _, _, s in train]
            te_imgs, yte = [img(p) for p, _ in test], [l for _, l in test]
            Xtr = ex.fit(tr_imgs, ytr).transform(tr_imgs)
            Xte = ex.transform(te_imgs)
            if coral:
                syn_mask = np.array([s == 'syn' for s in srcs])
                # align synthetic-attack features to the real-attack covariance (target domain,
                # taken unsupervised from the real_attack images in the training folds)
                ra_imgs = [img(p) for j in range(len(train_folds)) for p, _ in fk[j]]
                if syn_mask.any() and len(ra_imgs) >= 2:
                    Xt = ex.transform(ra_imgs)
                    Xtr = Xtr.copy()
                    Xtr[syn_mask] = CORAL(recenter=True).fit(Xtr[syn_mask], Xt).transform(Xtr[syn_mask])
            sc = StandardScaler().fit(Xtr)
            clf = _knn(min(k, len(ytr))).fit(sc.transform(Xtr), ytr)
            rows[st].append(pad_scores(np.array(yte), np.array(clf.predict(sc.transform(Xte)))))
    return rows


def evaluate_steps(found, k=5, n_folds=5, regex=r'^(\d+)', seed=0, ldb_kw=None, per_fold=False, coral=False) -> List[dict]:
    ldb_kw = ldb_kw or {}
    results = []
    for ds, cats in found.items():
        cache = {}
        print(f'  [{ds}] running {n_folds}-fold x 6-step curriculum ...', flush=True)
        rows = run_steps(cats, k, n_folds, regex, seed, ldb_kw, cache, tag=ds, coral=coral)
        for st in STEPS:
            fr = rows[st]
            if not fr:
                continue
            m = mean_std(fr)
            base = {'dataset': ds, 'extractor': 'wpldb+coral' if coral else 'wpldb', 'experiment': st}
            if per_fold:
                for fi, one in enumerate(fr):
                    r = dict(base, fold=fi)
                    r.update({f'{key}_pct': round(100 * one[key], 2)
                              for key in ('APCER', 'BPCER', 'ACER', 'accuracy')})
                    results.append(r)
            r = dict(base, fold='mean', folds=len(fr))
            r.update({f'{key}_pct': round(100 * m[key], 2) for key in ('APCER', 'BPCER', 'ACER', 'accuracy')})
            r['ACER_std_pct'] = round(100 * m['ACER_std'], 2)
            results.append(r)
            print(f'  {ds:6s} {st:9s}  APCER {100*m["APCER"]:6.2f}  BPCER {100*m["BPCER"]:6.2f}  '
                  f'ACER {100*m["ACER"]:6.2f}  acc {100*m["accuracy"]:6.2f}', flush=True)
    return results