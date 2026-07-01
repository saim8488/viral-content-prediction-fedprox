"""Train + evaluate models with optional imbalance handling.

Imbalance strategies (per RQ3 in proposal):
- "none": no rebalancing
- "smote": SMOTE oversampling on minority class (training fold only)
- "under": random undersampling of majority class
- "cost": cost-sensitive (class_weight='balanced' / scale_pos_weight)
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import BernoulliNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from xgboost import XGBClassifier

from . import config as C
from . import evaluate as EV


@dataclass
class TrainResult:
    name: str
    model: object
    result: EV.Result
    cv_f1_mean: float
    cv_f1_std: float
    curves: dict


def _build_estimator(model_name: str, imb: str):
    if model_name == "logreg":
        kw = dict(max_iter=2000, n_jobs=-1, random_state=C.SEED)
        if imb == "cost":
            kw["class_weight"] = "balanced"
        return LogisticRegression(**kw)
    if model_name == "dtree":
        kw = dict(random_state=C.SEED, max_depth=12)
        if imb == "cost":
            kw["class_weight"] = "balanced"
        return DecisionTreeClassifier(**kw)
    if model_name == "nb":
        return BernoulliNB()
    if model_name == "rf":
        kw = dict(n_estimators=300, n_jobs=-1, random_state=C.SEED,
                   max_depth=None, min_samples_leaf=2)
        if imb == "cost":
            kw["class_weight"] = "balanced"
        return RandomForestClassifier(**kw)
    if model_name == "xgb":
        kw = dict(n_estimators=400, max_depth=6, learning_rate=0.08,
                   subsample=0.85, colsample_bytree=0.85,
                   eval_metric="logloss", random_state=C.SEED,
                   n_jobs=-1, tree_method="hist")
        if imb == "cost":
            kw["scale_pos_weight"] = 9.0  # ~ neg/pos ratio at 10% prevalence
        return XGBClassifier(**kw)
    raise ValueError(model_name)


def _resample(X, y, imb: str):
    if imb in ("none", "cost"):
        return X, y
    if imb == "smote":
        # SMOTE works on dense; keep sparse path on dense conversion only when
        # feature dim is small enough for the dataset
        sm = SMOTE(random_state=C.SEED, k_neighbors=5)
        if sparse.issparse(X):
            X = X.toarray()
        return sm.fit_resample(X, y)
    if imb == "under":
        ru = RandomUnderSampler(random_state=C.SEED)
        return ru.fit_resample(X, y)
    raise ValueError(imb)


def _to_matrix_for_model(X, model_name: str):
    """NB and SMOTE-fit dense; tree models accept sparse."""
    if sparse.issparse(X) and model_name in ("nb",):
        return X.toarray()
    return X


def train_and_eval(model_name: str, imb: str,
                    X_train, y_train, X_test, y_test,
                    cv_folds: int = C.CV_FOLDS) -> TrainResult:
    name = f"{model_name}|{imb}"

    # CV F1 (on training side, with resampling applied per-fold to avoid leakage)
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=C.SEED)
    f1s = []
    y_train_np = np.asarray(y_train)
    for tr_idx, va_idx in skf.split(np.zeros(len(y_train_np)), y_train_np):
        X_tr = X_train[tr_idx] if sparse.issparse(X_train) else X_train[tr_idx]
        X_va = X_train[va_idx] if sparse.issparse(X_train) else X_train[va_idx]
        y_tr, y_va = y_train_np[tr_idx], y_train_np[va_idx]
        X_tr_r, y_tr_r = _resample(X_tr, y_tr, imb)
        est = _build_estimator(model_name, imb)
        est.fit(_to_matrix_for_model(X_tr_r, model_name), y_tr_r)
        pred = est.predict(_to_matrix_for_model(X_va, model_name))
        from sklearn.metrics import f1_score
        f1s.append(f1_score(y_va, pred, zero_division=0))

    # Final model on all training data
    X_tr_r, y_tr_r = _resample(X_train, np.asarray(y_train), imb)
    est = _build_estimator(model_name, imb)
    est.fit(_to_matrix_for_model(X_tr_r, model_name), y_tr_r)
    Xt = _to_matrix_for_model(X_test, model_name)
    y_pred = est.predict(Xt)
    if hasattr(est, "predict_proba"):
        y_score = est.predict_proba(Xt)[:, 1]
    elif hasattr(est, "decision_function"):
        y_score = est.decision_function(Xt)
    else:
        y_score = y_pred.astype(float)
    res = EV.evaluate(name, y_test, y_pred, y_score)
    curves = EV.get_curves(y_test, y_score)
    return TrainResult(name=name, model=est, result=res,
                        cv_f1_mean=float(np.mean(f1s)),
                        cv_f1_std=float(np.std(f1s)),
                        curves=curves)


def grid(models: Iterable[str], imbalances: Iterable[str],
         X_train, y_train, X_test, y_test):
    out = []
    for m in models:
        for ib in imbalances:
            tr = train_and_eval(m, ib, X_train, y_train, X_test, y_test)
            print(f"  {tr.name:>14}  F1={tr.result.f1:.3f}  ROC-AUC={tr.result.roc_auc:.3f}  "
                  f"PR-AUC={tr.result.pr_auc:.3f}  recall={tr.result.recall:.3f}  "
                  f"CV-F1={tr.cv_f1_mean:.3f}±{tr.cv_f1_std:.3f}")
            out.append(tr)
    return out
