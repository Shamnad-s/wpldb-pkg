# wpldb

**Wavelet Packet Local Discriminant Basis (WP-LDB)** feature extraction, in pure NumPy.

WP-LDB (Saito & Coifman, 1995) decomposes each signal/image with a wavelet-packet transform,
then selects the sub-bands whose energy best separates the classes (via a discriminant such as
relative entropy). It turns raw 1-D signals or 2-D images into a short, fixed-length feature
vector of discriminative sub-band log-energies — useful for texture, biometrics and signal
classification.

## Install
```bash
pip install wpldb                 # core (NumPy only)
pip install "wpldb[sklearn]"      # + scikit-learn transformer
```

## Quick start
```python
import numpy as np
from wpldb import WPLDB

# X: list of 2-D images (or 1-D signals); y: integer class labels
ldb = WPLDB(wavelet="db2", level=4, measure="kl", top_k=12).fit(X, y)
features = ldb.transform(X)       # (n_samples, top_k) sub-band log-energies
print(ldb.nodes_)                 # which wavelet-packet sub-bands were selected
```

Save / load a fitted basis:
```python
ldb.save("basis.json")
ldb2 = WPLDB.load("basis.json")
```

Use it inside a scikit-learn pipeline:
```python
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from wpldb import WPLDBTransformer

clf = make_pipeline(WPLDBTransformer(top_k=16), LogisticRegression())
clf.fit(train_images, train_labels)
```

## API
| Object | Purpose |
|---|---|
| `WPLDB(wavelet, level, measure, top_k)` | fit/transform estimator; `.nodes_`, `.scores_`, `.save()/.load()` |
| `WPLDBTransformer` | scikit-learn `TransformerMixin` wrapper (needs `scikit-learn`) |
| `energy_map(x, wavelet, level)` | normalised sub-band energies of one array |
| `decompose`, `filters`, `max_level_for`, `available_wavelets`, `WAVELETS` | low-level transform helpers |
| `pairwise_discriminant`, `MEASURES` | class-separation measures (`kl`, `l2`, `hellinger`) |

Wavelets available: `haar`/`db1`, `db2`, `db3`, `db4`, `sym4`. Measures: `kl`, `l2`, `hellinger`.

Self-check:
```bash
python -m wpldb
```

## Reference
Saito, N. & Coifman, R. R. (1995). *Local discriminant bases and their applications.*
Journal of Mathematical Imaging and Vision, 5(4), 337–358.

## License
MIT
