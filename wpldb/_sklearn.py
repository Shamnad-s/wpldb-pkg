"""Optional scikit-learn compatible wrapper. Imported lazily; scikit-learn is not required
unless you actually use this class."""
from .ldb import WPLDB

try:
    from sklearn.base import BaseEstimator, TransformerMixin
except ImportError as e:                                  # pragma: no cover
    raise ImportError("WPLDBTransformer needs scikit-learn: pip install 'wpldb[sklearn]'") from e


class WPLDBTransformer(BaseEstimator, TransformerMixin):
    """WPLDB as a scikit-learn transformer, usable inside a Pipeline.

    X is a sequence of equally-dimensional arrays (all 1-D signals, or all 2-D images), or an
    ndarray stacked along the first axis; y are class labels. Example:

        from sklearn.pipeline import make_pipeline
        from sklearn.linear_model import LogisticRegression
        clf = make_pipeline(WPLDBTransformer(top_k=16), LogisticRegression())
        clf.fit(train_images, train_labels)
    """

    def __init__(self, wavelet='db2', level=4, measure='kl', top_k=12):
        self.wavelet, self.level, self.measure, self.top_k = wavelet, level, measure, top_k

    def fit(self, X, y):
        self.ldb_ = WPLDB(self.wavelet, self.level, self.measure, self.top_k).fit(X, y)
        return self

    def transform(self, X):
        return self.ldb_.transform(X)

    def get_feature_names_out(self, input_features=None):
        import numpy as np
        return np.asarray(self.ldb_.feature_names_, dtype=object)
