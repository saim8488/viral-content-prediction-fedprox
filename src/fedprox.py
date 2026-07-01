"""Novelty E: FedProx — Federated Proximal ensembling across countries.

Each country (US, GB, CA) acts as a federated client.  FedProx adds a
proximal regularisation term  mu/2 * ||w - w_global||^2  to the local
training objective, reducing client drift in heterogeneous data
(Li et al., 2020 — "Federated Optimization in Heterogeneous Networks").

Strategies compared:
  pooled_lr        — centralised LR on all countries (upper bound)
  local_lr         — independent per-country LR (no data sharing)
  fedavg_lr        — federated averaging  (mu = 0)
  fedprox_mu0.1    — FedProx  (mu = 0.1)
  fedprox_mu1.0    — FedProx  (mu = 1.0, stronger regularisation)
  fed_xgb_ensemble — prediction-level federation of per-country XGBoost
"""
from __future__ import annotations
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from . import config as C
from . import features as F
from . import evaluate as EV


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def _dense(X):
    return X.toarray() if sparse.issparse(X) else np.asarray(X)


def _class_weights(y):
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.ones(len(y))
    w_pos = len(y) / (2.0 * n_pos)
    w_neg = len(y) / (2.0 * n_neg)
    return np.where(y == 1, w_pos, w_neg)


def _fedprox_round(clients, w_global, b_global, mu, lr=0.05, epochs=50):
    """One FedProx communication round for logistic regression.

    Returns updated (w_global, b_global) via weighted parameter averaging.
    """
    weights, biases, sizes = [], [], []
    for X, y in clients:
        w = w_global.copy()
        b = b_global
        n = len(y)
        cw = _class_weights(y)
        for _ in range(epochs):
            z = X @ w + b
            p = _sigmoid(z)
            err = (p - y) * cw
            gw = (X.T @ err) / n + mu * (w - w_global)
            gb = err.mean()
            w -= lr * gw
            b -= lr * gb
        weights.append(w)
        biases.append(b)
        sizes.append(n)
    total = sum(sizes)
    w_agg = sum(w * (n / total) for w, n in zip(weights, sizes))
    b_agg = sum(b * (n / total) for b, n in zip(biases, sizes))
    return w_agg, b_agg


ROUNDS = 10
LR_RATE = 0.05
LOCAL_EPOCHS = 50


def run_fedprox(df, y):
    """Run the full FedProx experiment.

    Returns list of (EV.Result, curves_dict) tuples.
    """
    countries = C.COUNTRIES

    splits = {}
    for c in countries:
        mask = df["country"].values == c
        idx = np.where(mask)[0]
        tr, te = train_test_split(idx, test_size=C.TEST_SIZE,
                                  random_state=C.SEED, stratify=y.iloc[idx])
        splits[c] = (tr, te)

    all_tr = np.concatenate([splits[c][0] for c in countries])
    all_te = np.concatenate([splits[c][1] for c in countries])

    feat_df = F.make_feature_frame(df, include_engagement=True)
    scaler, ohe, num_cols, cat_cols = F.fit_struct_pipeline(feat_df, all_tr)

    X_all_tr = _dense(F.transform_struct(feat_df.iloc[all_tr], scaler, ohe,
                                         num_cols, cat_cols))
    X_all_te = _dense(F.transform_struct(feat_df.iloc[all_te], scaler, ohe,
                                         num_cols, cat_cols))
    y_all_tr = y.iloc[all_tr].values
    y_all_te = y.iloc[all_te].values

    per_c_tr, per_c_te = {}, {}
    for c in countries:
        per_c_tr[c] = (
            _dense(F.transform_struct(feat_df.iloc[splits[c][0]], scaler, ohe,
                                      num_cols, cat_cols)),
            y.iloc[splits[c][0]].values,
        )
        per_c_te[c] = (
            _dense(F.transform_struct(feat_df.iloc[splits[c][1]], scaler, ohe,
                                      num_cols, cat_cols)),
            y.iloc[splits[c][1]].values,
        )

    out = []
    nf = X_all_tr.shape[1]
    clients = [per_c_tr[c] for c in countries]

    # 1. Pooled LR (centralised upper bound)
    lr = LogisticRegression(max_iter=2000, random_state=C.SEED,
                            class_weight="balanced")
    lr.fit(X_all_tr, y_all_tr)
    yp = lr.predict(X_all_te)
    ys = lr.predict_proba(X_all_te)[:, 1]
    out.append((EV.evaluate("pooled_lr", y_all_te, yp, ys),
                EV.get_curves(y_all_te, ys)))

    # 2. Local-only LR (per-country, no data sharing)
    lpreds = np.zeros(len(y_all_te))
    lscores = np.zeros(len(y_all_te))
    off = 0
    for c in countries:
        Xc, yc = per_c_tr[c]
        Xt, yt = per_c_te[c]
        lrc = LogisticRegression(max_iter=2000, random_state=C.SEED,
                                 class_weight="balanced")
        lrc.fit(Xc, yc)
        n = len(yt)
        lpreds[off:off + n] = lrc.predict(Xt)
        lscores[off:off + n] = lrc.predict_proba(Xt)[:, 1]
        off += n
    out.append((EV.evaluate("local_lr", y_all_te, lpreds.astype(int), lscores),
                EV.get_curves(y_all_te, lscores)))

    # 3. FedAvg (mu = 0)
    w, b = np.zeros(nf), 0.0
    for _ in range(ROUNDS):
        w, b = _fedprox_round(clients, w, b, mu=0.0,
                              lr=LR_RATE, epochs=LOCAL_EPOCHS)
    ys = _sigmoid(X_all_te @ w + b)
    yp = (ys >= 0.5).astype(int)
    out.append((EV.evaluate("fedavg_lr", y_all_te, yp, ys),
                EV.get_curves(y_all_te, ys)))

    # 4. FedProx (mu = 0.1)
    w, b = np.zeros(nf), 0.0
    for _ in range(ROUNDS):
        w, b = _fedprox_round(clients, w, b, mu=0.1,
                              lr=LR_RATE, epochs=LOCAL_EPOCHS)
    ys = _sigmoid(X_all_te @ w + b)
    yp = (ys >= 0.5).astype(int)
    out.append((EV.evaluate("fedprox_mu0.1", y_all_te, yp, ys),
                EV.get_curves(y_all_te, ys)))

    # 5. FedProx (mu = 1.0, stronger regularisation)
    w, b = np.zeros(nf), 0.0
    for _ in range(ROUNDS):
        w, b = _fedprox_round(clients, w, b, mu=1.0,
                              lr=LR_RATE, epochs=LOCAL_EPOCHS)
    ys = _sigmoid(X_all_te @ w + b)
    yp = (ys >= 0.5).astype(int)
    out.append((EV.evaluate("fedprox_mu1.0", y_all_te, yp, ys),
                EV.get_curves(y_all_te, ys)))

    # 6. Federated XGBoost ensemble (prediction-level averaging)
    xgb_scores, xgb_sizes = [], []
    for c in countries:
        Xc, yc = per_c_tr[c]
        model = XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.08,
            subsample=0.85, colsample_bytree=0.85, scale_pos_weight=9.0,
            eval_metric="logloss", random_state=C.SEED,
            n_jobs=-1, tree_method="hist",
        )
        model.fit(Xc, yc)
        xgb_scores.append(model.predict_proba(X_all_te)[:, 1])
        xgb_sizes.append(len(yc))
    total = sum(xgb_sizes)
    ys = sum(s * (n / total) for s, n in zip(xgb_scores, xgb_sizes))
    yp = (ys >= 0.5).astype(int)
    out.append((EV.evaluate("fed_xgb_ensemble", y_all_te, yp, ys),
                EV.get_curves(y_all_te, ys)))

    return out
