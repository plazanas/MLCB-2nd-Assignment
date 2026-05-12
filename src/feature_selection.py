"""Model-agnostic feature selection wrappers for the rnCV pipeline.

Both selectors operate on raw DataFrames so the selected feature names are
interpretable. They handle NaN internally via median impute (used only for
the FS computation - the raw data is returned unchanged in transform()).
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, TransformerMixin

from mrmr import mrmr_classif


class StabilitySelector(BaseEstimator, TransformerMixin):
    """Bootstrap-based stability selection using Spearman correlation with the target."""

    def __init__(self, top_k=8, n_subsamples=50, subsample_size=0.8,
                 threshold=0.5, random_state=42):
        self.top_k = top_k
        self.n_subsamples = n_subsamples
        self.subsample_size = subsample_size
        self.threshold = threshold
        self.random_state = random_state

    def fit(self, X, y):
        X_df = X.copy()
        feature_names = list(X_df.columns)

        #Median-impute for FS computation only - we don't return the imputed version
        X_imp = X_df.fillna(X_df.median(numeric_only=True))
        X_arr = X_imp.values
        y_arr = np.asarray(y)

        rng = np.random.RandomState(self.random_state)
        n_samples = X_arr.shape[0]
        n_select  = int(self.subsample_size * n_samples)
        n_features = X_arr.shape[1]

        feature_counts = np.zeros(n_features)
        for _ in range(self.n_subsamples):
            #Random subsample without replacement
            indices = rng.choice(n_samples, size=n_select, replace=False)
            X_sub = X_arr[indices]
            y_sub = y_arr[indices]

            #Spearman correlation with the target, per feature
            corrs = np.zeros(n_features)
            for j in range(n_features):
                rho, _ = spearmanr(X_sub[:, j], y_sub)
                corrs[j] = 0.0 if np.isnan(rho) else abs(rho)

            #Increment the counter for the top-K features in this subsample
            top_idx = np.argsort(corrs)[-self.top_k:]
            feature_counts[top_idx] += 1

        self.selection_freq_ = dict(zip(feature_names, feature_counts / self.n_subsamples))

        #Keep features above the threshold; if too few pass, fall back to top-K by frequency
        passing = [f for f, freq in self.selection_freq_.items() if freq > self.threshold]
        if len(passing) < 2:
            sorted_feats = sorted(self.selection_freq_, key=self.selection_freq_.get, reverse=True)
            passing = sorted_feats[:self.top_k]
        self.selected_features_ = passing
        return self

    def transform(self, X):
        return X[self.selected_features_]


class MRMRSelector(BaseEstimator, TransformerMixin):
    """Minimum Redundancy Maximum Relevance feature selection (top-K by relevance / redundancy ratio)."""

    def __init__(self, top_k=8, random_state=42):
        self.top_k = top_k
        self.random_state = random_state

    def fit(self, X, y):
        X_df = X.copy()

        #Median-impute for FS computation only
        X_imp = X_df.fillna(X_df.median(numeric_only=True))
        y_series = pd.Series(np.asarray(y), name='target', index=X_imp.index)

        selected = mrmr_classif(
            X=X_imp,
            y=y_series,
            K=self.top_k,
            show_progress=False
        )
        self.selected_features_ = list(selected)

        #mRMR is fixed top-K; we record 1/0 per column so the rnCV class can still aggregate
        #"how often was this feature picked across outer folds"
        self.selection_freq_ = {
            f: 1.0 if f in selected else 0.0 for f in X_df.columns
        }
        return self

    def transform(self, X):
        return X[self.selected_features_]
