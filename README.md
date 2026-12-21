# wpldb

**Wavelet Packet Local Discriminant Basis (WP-LDB)** feature extraction, **CORAL** domain
alignment, plus a
**presentation-attack-detection (PAD) toolkit** built on it — data loaders, subject-disjoint
5-fold cross-validation, ISO/IEC 30107-3 metrics, and the **Step 0–5 curriculum**.

WP-LDB (Saito & Coifman, 1995) decomposes each signal/image with a wavelet-packet transform, then
selects the sub-bands whose energy best separates the classes (supervised), returning a short
fixed-length feature vector.

## Install

From GitHub (works now):
```bash
pip install "git+https://github.com/Shamnad-s/wpldb-pkg"
```
Or from a local copy of the repo:
```bash
pip install /path/to/wpldb-pkg or pip install wpldb
```



## 1 · As a feature extractor (library)
```python
from wpldb import WPLDB

# X: list of 2-D images (or 1-D signals); y: integer class labels
ldb = WPLDB(wavelet="db2", level=4, measure="kl", top_k=12).fit(X, y)
features = ldb.transform(X)       # (n_samples, top_k) sub-band log-energies
print(ldb.nodes_)                 # which wavelet-packet sub-bands were selected
ldb.save("basis.json"); WPLDB.load("basis.json")
```
Inside a scikit-learn pipeline:
```python
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from wpldb import WPLDBTransformer
clf = make_pipeline(WPLDBTransformer(top_k=16), LogisticRegression()).fit(train, labels)
```

## 2 · The Step 0–5 PAD curriculum (CLI)

Lay the data out as `data/<DATASET>/{real, real_attack, synthetic}/` (any image format):

```
data/
├── PLUS/   real/  real_attack/  synthetic/
├── IDIAP/  real/  real_attack/  synthetic/
└── SCUT/   real/  real_attack/  synthetic/
```

Run the curriculum — subject-disjoint **5-fold** CV with WP-LDB features and k-NN. It progressively
shrinks the real training set, then injects synthetic, always testing on real attacks:

```bash
wpldb steps --data-root data --datasets PLUS IDIAP SCUT --output steps.csv
# or:  python -m wpldb steps ...
```

| Experiment | Training set | Test set |
|---|---|---|
| baseline (Step 0) | 4/5 Real + Fake | 1/5 Real + Fake |
| step1 | 2/5 Real + Fake | 1/5 Real + Fake |
| step2 | 1/5 Real + Fake | 1/5 Real + Fake |
| step3 | 1/5 Real + Fake + 1/5 Real + SynGAN | 1/5 Real + Fake |
| step4 | 1/5 Real + Fake + 3/5 Real + SynGAN | 1/5 Real + Fake |
| step5 | 4/5 Real + SynGAN (synthetic only) | 1/5 Real + Fake |

"Real" = bona fide, "Fake" = real attack, "SynGAN" = synthetic. Metrics are **APCER / BPCER / ACER**
(ISO/IEC 30107-3), in percent. The curriculum needs exactly `--folds 5`. Set `--subject-regex` to
match your file names so folds stay subject-disjoint (default `^(\d+)`).

## 3 · CORAL domain alignment

Synthetic images have a distribution shift from real ones. **CORAL** (CORrelation ALignment)
is a second-order domain-adaptation preprocessing that aligns the covariance of synthetic features
to real features, reducing that shift:

```
X_aligned = (X_syn − μ_syn) · C_syn^(−1/2) · C_real^(1/2) + μ_real      (default)
X_aligned =  X_syn          · C_syn^(−1/2) · C_real^(1/2)               (recenter=False)
```

Add `--coral` to the step curriculum — in steps 3–5 it aligns the synthetic-attack WP-LDB features
to the **real-attack** covariance (taken unsupervised from the training folds) before training:

```bash
wpldb steps --data-root data --datasets PLUS IDIAP SCUT --coral --output steps_coral.csv
```

Or use CORAL on its own features, independent of the PAD pipeline:

```python
from wpldb import CORAL, coral_align

aligned = coral_align(source_features, target_features)        # one-shot
#  or reuse a fitted alignment:
cor = CORAL().fit(source_features, target_features)
aligned = cor.transform(source_features)
```

## 4 · Python API
```python
from wpldb.pad import discover, evaluate_steps

found = discover("data", ["PLUS", "IDIAP", "SCUT"])
rows  = evaluate_steps(found, k=5, n_folds=5)             # baseline, step1 … step5 per dataset
rows  = evaluate_steps(found, k=5, n_folds=5, coral=True) # same, with CORAL on steps 3–5
```

| Object | Purpose |
|---|---|
| `wpldb.WPLDB` | WP-LDB fit/transform estimator; `.nodes_`, `.save()/.load()` |
| `wpldb.WPLDBTransformer` | scikit-learn transformer wrapper |
| `wpldb.CORAL` / `coral_align` | CORAL covariance domain alignment |
| `wpldb.energy_map`, `decompose`, `available_wavelets` | low-level transform helpers |
| `wpldb.pad.discover` / `load_gray` / `subject_folds` | data loading + subject-disjoint folds |
| `wpldb.pad.evaluate_steps` | the Step 0–5 curriculum (5-fold CV), with optional `coral=True` |
| `wpldb.pad.pad_scores` | APCER / BPCER / ACER for one fold |

Wavelets: `haar`/`db1`, `db2`, `db3`, `db4`, `sym4`. Measures: `kl`, `l2`, `hellinger`.
Self-check: `python -m wpldb selftest`.

## Reference
Saito, N. & Coifman, R. R. (1995). *Local discriminant bases and their applications.*
Journal of Mathematical Imaging and Vision, 5(4), 337–358.

## License
MIT
