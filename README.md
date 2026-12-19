# wpldb

**Wavelet Packet Local Discriminant Basis (WP-LDB)** feature extraction, plus a small
**presentation-attack-detection (PAD) evaluation toolkit** built on it — data loaders,
subject-disjoint k-fold cross-validation, and ISO/IEC 30107-3 metrics.

WP-LDB (Saito & Coifman, 1995) decomposes each signal/image with a wavelet-packet transform, then
selects the sub-bands whose energy best separates the classes (supervised), returning a short
fixed-length feature vector.

## Install
```bash
pip install wpldb
```
Core needs NumPy, Pillow and scikit-learn. (If the name is taken on PyPI, install from source:
`pip install git+https://github.com/Shamnad-s/wpldb-pkg`.)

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

## 2 · As a PAD evaluation toolkit (CLI)

Lay the data out as `data/<DATASET>/{real, real_attack, synthetic}/` (any image format):

```
data/
├── PLUS/   real/  real_attack/  synthetic/
├── IDIAP/  real/  real_attack/  synthetic/
└── SCUT/   real/  real_attack/  synthetic/
```

Run subject-disjoint 5-fold cross-validation with WP-LDB features and k-NN:

```bash
wpldb evaluate --data-root data --datasets PLUS IDIAP SCUT --output results.csv
# or:  python -m wpldb evaluate ...
```

Two protocols, both **tested on bona fide vs. real attack**:
- `baseline` — trained on bona fide vs. real attack.
- `synthetic` — trained on bona fide vs. synthetic attack (can synthetic stand in for real?).

Metrics are **APCER / BPCER / ACER** (ISO/IEC 30107-3). Set `--subject-regex` to match your file
names so folds stay subject-disjoint (default `^(\d+)`).

## 3 · As a PAD toolkit (Python API)
```python
from wpldb.pad import discover, evaluate, cross_validate, pad_scores

found = discover("data", ["PLUS", "IDIAP", "SCUT"])
rows  = evaluate(found, protocols=("baseline", "synthetic"), k=5, n_folds=5)
```

## API
| Object | Purpose |
|---|---|
| `wpldb.WPLDB` | WP-LDB fit/transform estimator; `.nodes_`, `.save()/.load()` |
| `wpldb.WPLDBTransformer` | scikit-learn transformer wrapper |
| `wpldb.energy_map`, `decompose`, `available_wavelets` | low-level transform helpers |
| `wpldb.pad.discover` / `load_gray` / `subject_folds` | data loading + subject-disjoint folds |
| `wpldb.pad.cross_validate` / `evaluate` | k-fold PAD evaluation |
| `wpldb.pad.pad_scores` | APCER / BPCER / ACER for one fold |

Wavelets: `haar`/`db1`, `db2`, `db3`, `db4`, `sym4`. Measures: `kl`, `l2`, `hellinger`.
Self-check: `python -m wpldb selftest`.

## Reference
Saito, N. & Coifman, R. R. (1995). *Local discriminant bases and their applications.*
Journal of Mathematical Imaging and Vision, 5(4), 337–358.

## License
MIT
