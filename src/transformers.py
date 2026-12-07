import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class TopCountryEncoder(BaseEstimator, TransformerMixin):
    """
    Agrupa categorías poco frecuentes de país en 'Other' aprendiendo
    los top_n países únicamente durante fit() para prevenir data leakage.
    """

    def __init__(self, top_n: int = 15):
        self.top_n = top_n

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=object).ravel()
        counts = pd.Series(arr).value_counts()
        self.top_countries_ = counts.nlargest(self.top_n).index.tolist()
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=object).ravel()
        mapped = np.where(np.isin(arr, self.top_countries_), arr, "Other")
        return mapped.reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.asarray(["country"], dtype=object)
        return np.asarray(input_features, dtype=object)