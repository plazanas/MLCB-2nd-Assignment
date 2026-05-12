"""Algorithm specs for the rnCV runner.

Each spec is a dict with a name, a factory(params, random_state) callable
that builds a fresh estimator, and an hp_space(trial) callable that samples
hyperparameters from an Optuna trial.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier


# 1. Logistic Regression with Elastic Net
# saga is the only solver that supports elasticnet
# C = inverse regularization strength; l1_ratio = mix between L1 (=1) and L2 (=0)

def _logreg_factory(params, random_state):
    return LogisticRegression(
        penalty='elasticnet',
        solver='saga',
        max_iter=5000,
        random_state=random_state,
        **params
    )

def _logreg_space(trial):
    return {
        'C':        trial.suggest_float('C', 0.001, 100.0, log=True),
        'l1_ratio': trial.suggest_float('l1_ratio', 0.0, 1.0),
    }

LOGREG_EN_SPEC = {
    'name':     'logreg_en',
    'factory':  _logreg_factory,
    'hp_space': _logreg_space,
}


# 2. Gaussian Naive Bayes
# var_smoothing controls numerical stability (added to variance to avoid div-by-zero)

def _gnb_factory(params, random_state):
    #GNB has no random_state - we ignore the argument for signature consistency
    return GaussianNB(**params)

def _gnb_space(trial):
    return {
        'var_smoothing': trial.suggest_float('var_smoothing', 1e-12, 1e-6, log=True),
    }

GNB_SPEC = {
    'name':     'gnb',
    'factory':  _gnb_factory,
    'hp_space': _gnb_space,
}


# 3. Linear Discriminant Analysis
# lsqr solver is required for shrinkage (svd does not support it)
# shrinkage = 0 -> standard LDA; shrinkage = 1 -> diagonal covariance

def _lda_factory(params, random_state):
    #LDA has no random_state - ignore for signature consistency
    return LinearDiscriminantAnalysis(solver='lsqr', **params)

def _lda_space(trial):
    return {
        'shrinkage': trial.suggest_float('shrinkage', 0.0, 1.0),
    }

LDA_SPEC = {
    'name':     'lda',
    'factory':  _lda_factory,
    'hp_space': _lda_space,
}


# 4. Random Forest
# Bagged decision trees. class_weight='balanced' helps with the mild class imbalance.

def _rf_factory(params, random_state):
    return RandomForestClassifier(
        random_state=random_state,
        n_jobs=-1,
        **params
    )

def _rf_space(trial):
    return {
        'n_estimators':       trial.suggest_int('n_estimators', 100, 500, step=50),
        'max_depth':          trial.suggest_int('max_depth', 3, 20),
        'min_samples_split':  trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf':   trial.suggest_int('min_samples_leaf', 1, 10),
        'max_features':       trial.suggest_categorical('max_features', ['sqrt', 'log2']),
        'class_weight':       trial.suggest_categorical('class_weight', [None, 'balanced']),
    }

RF_SPEC = {
    'name':     'rf',
    'factory':  _rf_factory,
    'hp_space': _rf_space,
}


# 5. LightGBM
# Gradient boosting with leaf-wise tree growth. Fast on small tabular data.

def _lgbm_factory(params, random_state):
    return LGBMClassifier(
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
        **params
    )

def _lgbm_space(trial):
    return {
        'n_estimators':      trial.suggest_int('n_estimators', 100, 500, step=50),
        'learning_rate':     trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'num_leaves':        trial.suggest_int('num_leaves', 15, 127),
        'max_depth':         trial.suggest_int('max_depth', 3, 12),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 30),
        'reg_alpha':         trial.suggest_float('reg_alpha', 1e-8, 1.0, log=True),
        'reg_lambda':        trial.suggest_float('reg_lambda', 1e-8, 1.0, log=True),
        'class_weight':      trial.suggest_categorical('class_weight', [None, 'balanced']),
    }

LGBM_SPEC = {
    'name':     'lgbm',
    'factory':  _lgbm_factory,
    'hp_space': _lgbm_space,
}


# 6. XGBoost
# Classic gradient boosting. Robust default for tabular data.

def _xgb_factory(params, random_state):
    return XGBClassifier(
        random_state=random_state,
        n_jobs=-1,
        verbosity=0,
        eval_metric='logloss',
        **params
    )

def _xgb_space(trial):
    return {
        'n_estimators':     trial.suggest_int('n_estimators', 100, 500, step=50),
        'learning_rate':    trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'max_depth':        trial.suggest_int('max_depth', 3, 12),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'subsample':        trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_alpha':        trial.suggest_float('reg_alpha', 1e-8, 1.0, log=True),
        'reg_lambda':       trial.suggest_float('reg_lambda', 1e-8, 1.0, log=True),
    }

XGB_SPEC = {
    'name':     'xgb',
    'factory':  _xgb_factory,
    'hp_space': _xgb_space,
}


# 7. CatBoost
# Gradient boosting with native categorical handling.
# Note: CatBoost uses random_seed (not random_state) and we silence it with verbose=0.

def _catboost_factory(params, random_state):
    return CatBoostClassifier(
        random_seed=random_state,
        verbose=0,
        allow_writing_files=False,
        **params
    )

def _catboost_space(trial):
    return {
        'iterations':          trial.suggest_int('iterations', 100, 500, step=50),
        'depth':               trial.suggest_int('depth', 3, 10),
        'learning_rate':       trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'l2_leaf_reg':         trial.suggest_float('l2_leaf_reg', 1.0, 10.0),
        'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0),
    }

CATBOOST_SPEC = {
    'name':     'catboost',
    'factory':  _catboost_factory,
    'hp_space': _catboost_space,
}


#Full list - imported by the modeling notebooks
ALL_ALGORITHMS = [
    LOGREG_EN_SPEC,
    GNB_SPEC,
    LDA_SPEC,
    RF_SPEC,
    LGBM_SPEC,
    XGB_SPEC,
    CATBOOST_SPEC,
]
