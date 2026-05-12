"""Repeated nested cross-validation for binary classification.

Outer N-fold for performance estimation, inner K-fold + Optuna for
hyperparameter tuning. All preprocessing lives inside an sklearn Pipeline
fitted only on training folds, so the test fold never leaks into anything.
"""

import numpy as np
import pandas as pd
from pathlib import Path

import optuna
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (
    matthews_corrcoef, roc_auc_score, balanced_accuracy_score,
    f1_score, recall_score, precision_score, average_precision_score,
    confusion_matrix
)

#Silence Optuna's per-trial logging (otherwise we'd get 17,500+ log lines)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def specificity_score(y_true, y_pred):
    """Specificity = TN / (TN + FP). Sklearn does not expose it directly."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0


def compute_all_metrics(y_true, y_pred, y_proba):
    """All 8 outer-fold metrics required by the assignment."""
    return {
        'MCC':         matthews_corrcoef(y_true, y_pred),
        'AUC':         roc_auc_score(y_true, y_proba),
        'BA':          balanced_accuracy_score(y_true, y_pred),
        'F1':          f1_score(y_true, y_pred),
        'Recall':      recall_score(y_true, y_pred),
        'Specificity': specificity_score(y_true, y_pred),
        'Precision':   precision_score(y_true, y_pred, zero_division=0),
        'PR-AUC':      average_precision_score(y_true, y_proba),
    }


def bootstrap_median_ci(values, n_boot=2000, ci=0.95, random_state=42):
    """Bootstrap CI on the median of a sample."""
    rng = np.random.RandomState(random_state)
    values = np.asarray(values)
    boot_medians = np.array([
        np.median(rng.choice(values, size=len(values), replace=True))
        for _ in range(n_boot)
    ])
    alpha = (1 - ci) / 2
    lower = float(np.percentile(boot_medians, alpha * 100))
    upper = float(np.percentile(boot_medians, (1 - alpha) * 100))
    return lower, upper


def build_preprocessor(feature_types):
    """Build a ColumnTransformer that applies type-specific preprocessing.

    Fitted on the training fold only, then used (.transform) on val/test -
    that's how we prevent leakage.
    """
    transformers = []

    cont = feature_types.get('continuous', [])
    if cont:
        #Continuous: median impute (robust to outliers) + standard scaling
        transformers.append((
            'cont',
            Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler',  StandardScaler())
            ]),
            cont
        ))

    ordinal = feature_types.get('ordinal', [])
    if ordinal:
        #Ordinal: median impute only - keep integer order, no scaling/encoding
        transformers.append((
            'ord',
            SimpleImputer(strategy='median'),
            ordinal
        ))

    nominal = feature_types.get('nominal', [])
    if nominal:
        #Nominal: most-frequent impute + one-hot encoding
        transformers.append((
            'nom',
            Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', OneHotEncoder(handle_unknown='ignore'))
            ]),
            nominal
        ))

    binary = feature_types.get('binary', [])
    if binary:
        #Binary: already 0/1 with no NaN, just pass through
        transformers.append(('bin', 'passthrough', binary))

    return ColumnTransformer(transformers, remainder='drop')


#Inner-loop optimization metrics that the user can pick from
INNER_METRIC_FUNCS = {
    'mcc':               matthews_corrcoef,
    'balanced_accuracy': balanced_accuracy_score,
    'f1':                f1_score,
    'roc_auc':           roc_auc_score,
}


class RepeatedNestedCV:
    """Repeated nested CV: outer N-fold (perf estimation) + inner K-fold + Optuna (HP tuning)."""

    def __init__(self,
                 estimators_specs,
                 feature_types,
                 R=10, N=5, K=3,
                 inner_metric='mcc',
                 n_optuna_trials=50,
                 random_state=42,
                 results_dir='../models',
                 feature_selector_factory=None):

        if inner_metric not in INNER_METRIC_FUNCS:
            raise ValueError(
                f"Unsupported inner_metric '{inner_metric}'. "
                f"Choose from {list(INNER_METRIC_FUNCS)}."
            )

        self.estimators_specs = estimators_specs
        self.feature_types = feature_types
        self.R = R
        self.N = N
        self.K = K
        self.inner_metric = inner_metric
        self.n_optuna_trials = n_optuna_trials
        self.random_state = random_state
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        #Optional FS step. None means no feature selection (full feature set).
        self.feature_selector_factory = feature_selector_factory

    def _filter_feature_types(self, selected_cols):
        """Keep only the columns that survived feature selection."""
        sel = set(selected_cols)
        return {
            ftype: [c for c in cols if c in sel]
            for ftype, cols in self.feature_types.items()
        }

    def _inner_score(self, y_true, y_pred):
        """Compute the configured inner-loop metric."""
        return INNER_METRIC_FUNCS[self.inner_metric](y_true, y_pred)

    def _objective(self, trial, X_outer_train, y_outer_train, spec, inner_seed, ft_subset):
        """Optuna objective - mean inner-CV score for the trial's hyperparameters."""
        #Sample a hyperparameter combination from this algorithm's search space
        params = spec['hp_space'](trial)

        #Fresh pipeline per trial: preprocess -> estimator. Fitted inside each inner fold.
        preprocessor = build_preprocessor(ft_subset)
        estimator    = spec['factory'](params, random_state=self.random_state)
        pipe = Pipeline([('pre', preprocessor), ('est', estimator)])

        #K-fold CV on the outer-train partition only - test fold never seen here
        inner_cv = StratifiedKFold(n_splits=self.K, shuffle=True, random_state=inner_seed)
        scores = []
        for tr_idx, val_idx in inner_cv.split(X_outer_train, y_outer_train):
            X_tr  = X_outer_train.iloc[tr_idx]
            X_val = X_outer_train.iloc[val_idx]
            y_tr  = y_outer_train[tr_idx]
            y_val = y_outer_train[val_idx]

            pipe.fit(X_tr, y_tr)
            y_pred = pipe.predict(X_val)
            scores.append(self._inner_score(y_val, y_pred))

        return float(np.mean(scores))

    def _evaluate_outer_fold(self, X_train, y_train, X_test, y_test,
                             spec, inner_seed, use_inner_loop):
        """Train and evaluate one outer fold. Returns the 8 metrics + the chosen hyperparameters."""

        #Optional FS - fit on outer-train only, then subset both train and test.
        #Keeps FS leakage-free: the test fold never participates in selection.
        if self.feature_selector_factory is not None:
            selector = self.feature_selector_factory()
            selector.fit(X_train, y_train)
            selected_cols = list(selector.selected_features_)
            X_train = X_train[selected_cols]
            X_test  = X_test[selected_cols]
            ft_subset = self._filter_feature_types(selected_cols)
            selection_freq = getattr(selector, 'selection_freq_', None)
        else:
            selected_cols = list(X_train.columns)
            ft_subset = self.feature_types
            selection_freq = None

        if use_inner_loop:
            #Optuna search runs on the outer-train partition only
            study = optuna.create_study(
                direction='maximize',
                sampler=optuna.samplers.TPESampler(seed=inner_seed)
            )
            study.optimize(
                lambda trial: self._objective(trial, X_train, y_train, spec, inner_seed, ft_subset),
                n_trials=self.n_optuna_trials,
                show_progress_bar=False
            )
            best_params = study.best_params
        else:
            #Baseline mode - skip tuning, use the algorithm's defaults
            best_params = {}

        #Refit pipeline on the full outer-train with the chosen hyperparameters
        preprocessor = build_preprocessor(ft_subset)
        estimator    = spec['factory'](best_params, random_state=self.random_state)
        final_pipe = Pipeline([('pre', preprocessor), ('est', estimator)])
        final_pipe.fit(X_train, y_train)

        #Evaluate on the held-aside outer-test fold
        y_pred = final_pipe.predict(X_test)
        if hasattr(final_pipe.named_steps['est'], 'predict_proba'):
            y_proba = final_pipe.predict_proba(X_test)[:, 1]
        else:
            y_proba = final_pipe.decision_function(X_test)

        metrics = compute_all_metrics(y_test, y_pred, y_proba)
        metrics['best_params'] = best_params
        metrics['selected_features'] = selected_cols
        if selection_freq is not None:
            metrics['selection_freq'] = selection_freq
        return metrics

    def fit_evaluate(self, X, y, use_inner_loop=True, save_partial=True, verbose=True):
        """Run the full repeated nested CV. Returns a long-format DataFrame of per-fold results."""
        X = X.reset_index(drop=True)
        y = np.asarray(y)

        all_results = []
        mode_tag = 'rncv' if use_inner_loop else 'baseline'

        for spec in self.estimators_specs:
            algo_name = spec['name']
            if verbose:
                print(f"\n=== {algo_name} ({mode_tag}, inner={self.inner_metric}) ===")

            algo_results = []
            for r in range(self.R):
                #Different seed per round so we get different fold assignments each round
                round_seed = self.random_state + r * 1000
                outer_cv = StratifiedKFold(
                    n_splits=self.N, shuffle=True, random_state=round_seed
                )

                for fold_idx, (tr_idx, te_idx) in enumerate(outer_cv.split(X, y)):
                    #Distinct seed for the inner loop so it doesn't reuse the outer split's seed
                    inner_seed = round_seed + fold_idx + 1

                    X_train = X.iloc[tr_idx]
                    X_test  = X.iloc[te_idx]
                    y_train = y[tr_idx]
                    y_test  = y[te_idx]

                    metrics = self._evaluate_outer_fold(
                        X_train, y_train, X_test, y_test,
                        spec, inner_seed, use_inner_loop
                    )
                    metrics['algorithm']  = algo_name
                    metrics['round']      = r
                    metrics['outer_fold'] = fold_idx
                    algo_results.append(metrics)

                    if verbose:
                        print(
                            f"  R={r+1}/{self.R} fold={fold_idx+1}/{self.N}: "
                            f"MCC={metrics['MCC']:.3f} "
                            f"AUC={metrics['AUC']:.3f} "
                            f"BA={metrics['BA']:.3f}"
                        )

            all_results.extend(algo_results)

            #Save a per-algorithm pickle so progress is preserved if a later algorithm crashes
            if save_partial:
                fname = self.results_dir / (
                    f"results_{algo_name}_{mode_tag}_inner-{self.inner_metric}.pkl"
                )
                pd.DataFrame(algo_results).to_pickle(fname)
                if verbose:
                    print(f"  -> saved {fname}")

        return pd.DataFrame(all_results)

    def summarize(self, results_df, ci_level=0.95):
        """Per-algorithm, per-metric summary: median, mean, std, bootstrap CI on the median."""
        metric_cols = ['MCC', 'AUC', 'BA', 'F1', 'Recall',
                       'Specificity', 'Precision', 'PR-AUC']
        rows = []
        for algo in results_df['algorithm'].unique():
            sub = results_df[results_df['algorithm'] == algo]
            for m in metric_cols:
                vals = sub[m].values
                lo, hi = bootstrap_median_ci(
                    vals, ci=ci_level, random_state=self.random_state
                )
                rows.append({
                    'algorithm': algo,
                    'metric':    m,
                    'median':    float(np.median(vals)),
                    'mean':      float(np.mean(vals)),
                    'std':       float(np.std(vals)),
                    f'ci_lower_{int(ci_level*100)}': lo,
                    f'ci_upper_{int(ci_level*100)}': hi,
                })
        return pd.DataFrame(rows)
