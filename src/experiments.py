"""Experiment orchestrator.

Runs:
  1. Baselines (LR, DT, NB) on the 'preview' feature set with no imbalance handling.
  2. Advanced (RF, XGB) x 4 imbalance strategies on 'preview'.
  3. Novelty A: 'minimal' feature set (no engagement features) -- pre-publication only.
  4. Novelty B: 'full' feature set (minimal + engagement + NLP TF-IDF).
  5. Novelty C: cross-country transfer (train US, test GB / CA).
  6. Novelty D: temporal split (early months train -> later months test) and
                 quantification of concept drift vs random split.
  7. Novelty E: FedProx federated ensembling across countries.
  8. Novelty F: Stacking ensemble (LR + RF + XGB meta-learner).

All results are saved to outputs/reports/results.json with curves and metrics.
"""
from __future__ import annotations
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import train_test_split

from . import config as C
from . import data_loader as DL
from . import features as F
from . import target as T
from . import modeling as M
from . import evaluate as EV
from . import fedprox as FP


# --------------------------- helpers -------------------------------------------

def _build_features(df: pd.DataFrame, mode: str, train_idx, test_idx):
    """Return (X_train, X_test, feature_names, transformers) for a given feature mode.

    mode in {'minimal','preview','nlp','full'}
    """
    include_eng = mode in ("preview", "full")
    feat_df = F.make_feature_frame(df, include_engagement=include_eng)

    scaler, ohe, num_cols, cat_cols = F.fit_struct_pipeline(feat_df, train_idx)
    X_struct_tr = F.transform_struct(feat_df.loc[train_idx], scaler, ohe, num_cols, cat_cols)
    X_struct_te = F.transform_struct(feat_df.loc[test_idx], scaler, ohe, num_cols, cat_cols)

    if mode in ("nlp", "full"):
        title_v, tags_v, desc_v = F.fit_text_vectorizers(df, train_idx)
        X_text_tr = F.transform_text(df.loc[train_idx], title_v, tags_v, desc_v)
        X_text_te = F.transform_text(df.loc[test_idx], title_v, tags_v, desc_v)
        X_tr = sparse.hstack([X_struct_tr, X_text_tr]).tocsr()
        X_te = sparse.hstack([X_struct_te, X_text_te]).tocsr()
        names = F.feature_set_names(num_cols, ohe.categories_, include_text=True,
                                     title_v=title_v, tags_v=tags_v, desc_v=desc_v)
    else:
        X_tr, X_te = X_struct_tr, X_struct_te
        names = F.feature_set_names(num_cols, ohe.categories_, include_text=False)

    return X_tr, X_te, names


def _split_random(df: pd.DataFrame, y: pd.Series):
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=C.TEST_SIZE, random_state=C.SEED,
                                stratify=y)
    return tr, te


def _split_temporal(df: pd.DataFrame, y: pd.Series, frac=0.75):
    """Train on the earlier 75% of first_trending_dt, test on the latest 25%."""
    order = df["first_trending_dt"].sort_values().index.to_numpy()
    cut = int(len(order) * frac)
    tr = order[:cut]
    te = order[cut:]
    return tr, te


def _serialize(tr_results, extra=None):
    out = []
    for tr in tr_results:
        d = tr.result.to_dict()
        d["cv_f1_mean"] = tr.cv_f1_mean
        d["cv_f1_std"] = tr.cv_f1_std
        d["curves"] = tr.curves
        out.append(d)
    payload = {"runs": out}
    if extra:
        payload.update(extra)
    return payload


def _save_model(model, name: str):
    path = C.MOD / (name.replace("|", "_") + ".pkl")
    with open(path, "wb") as f:
        pickle.dump(model, f)


# --------------------------- experiments ---------------------------------------

def run_baselines_and_advanced(df, y):
    print("\n=== EXPERIMENT 1+2: baselines + advanced x imbalance (preview features) ===")
    tr_idx, te_idx = _split_random(df, y)
    X_tr, X_te, names = _build_features(df, "preview", tr_idx, te_idx)
    y_tr, y_te = y.iloc[tr_idx].values, y.iloc[te_idx].values

    # Baselines: no rebalancing
    base = M.grid(["logreg", "dtree", "nb"], ["none"], X_tr, y_tr, X_te, y_te)
    # Advanced x imbalance grid
    adv = M.grid(["rf", "xgb"], ["none", "smote", "under", "cost"],
                  X_tr, y_tr, X_te, y_te)
    runs = base + adv
    # save best XGB-cost model + feature names
    for r in runs:
        _save_model(r.model, f"preview_{r.name}")
    return runs, names


def run_novelty_A_pre_publication(df, y):
    print("\n=== NOVELTY A: pre-publication-only features (no first-day engagement) ===")
    tr_idx, te_idx = _split_random(df, y)
    X_tr, X_te, names = _build_features(df, "minimal", tr_idx, te_idx)
    y_tr, y_te = y.iloc[tr_idx].values, y.iloc[te_idx].values
    runs = M.grid(["logreg", "rf", "xgb"], ["none", "smote", "cost"],
                   X_tr, y_tr, X_te, y_te)
    for r in runs:
        _save_model(r.model, f"minimal_{r.name}")
    return runs, names


def run_novelty_B_nlp(df, y):
    print("\n=== NOVELTY B: NLP TF-IDF (title + tags + description) ===")
    tr_idx, te_idx = _split_random(df, y)
    # NLP-only on top of minimal (no engagement leak): isolates text contribution
    X_tr, X_te, names = _build_features(df, "nlp", tr_idx, te_idx)
    y_tr, y_te = y.iloc[tr_idx].values, y.iloc[te_idx].values
    runs = M.grid(["logreg", "xgb"], ["none", "cost"],
                   X_tr, y_tr, X_te, y_te)
    for r in runs:
        _save_model(r.model, f"nlp_{r.name}")
    return runs, names


def run_novelty_C_cross_country(df, y):
    print("\n=== NOVELTY C: cross-country transfer (train US, test GB / CA) ===")
    out = []
    countries = ["US", "GB", "CA"]
    for train_c in countries:
        train_mask = df["country"].values == train_c
        for test_c in countries:
            test_mask = df["country"].values == test_c
            tr_idx = np.where(train_mask)[0]
            te_idx = np.where(test_mask)[0]
            # for in-country, hold out 20% as test from same country
            if train_c == test_c:
                from sklearn.model_selection import train_test_split
                tr_idx, te_idx = train_test_split(tr_idx, test_size=C.TEST_SIZE,
                                                   random_state=C.SEED,
                                                   stratify=y.iloc[tr_idx])
            X_tr, X_te, _ = _build_features(df, "preview", tr_idx, te_idx)
            y_tr, y_te = y.iloc[tr_idx].values, y.iloc[te_idx].values
            tr = M.train_and_eval("xgb", "cost", X_tr, y_tr, X_te, y_te)
            tag = f"{train_c}->{test_c}"
            tr.result.name = f"xgb_cost|{tag}"
            tr.name = tr.result.name
            print(f"  transfer {tag:>8}  F1={tr.result.f1:.3f}  ROC-AUC={tr.result.roc_auc:.3f}  "
                  f"recall={tr.result.recall:.3f}")
            out.append(tr)
    return out


def run_novelty_D_temporal(df, y):
    print("\n=== NOVELTY D: temporal split + concept drift quantification ===")
    rng_idx_tr, rng_idx_te = _split_random(df, y)
    tmp_idx_tr, tmp_idx_te = _split_temporal(df, y)

    # random split (already done in baseline) - rerun on the 'preview' set just for comparison
    Xr_tr, Xr_te, _ = _build_features(df, "preview", rng_idx_tr, rng_idx_te)
    yr_tr, yr_te = y.iloc[rng_idx_tr].values, y.iloc[rng_idx_te].values
    rng = M.train_and_eval("xgb", "cost", Xr_tr, yr_tr, Xr_te, yr_te)
    rng.result.name = "xgb_cost|random"
    rng.name = rng.result.name
    print(f"  random split   F1={rng.result.f1:.3f}  ROC-AUC={rng.result.roc_auc:.3f}  "
          f"PR-AUC={rng.result.pr_auc:.3f}")

    Xt_tr, Xt_te, _ = _build_features(df, "preview", tmp_idx_tr, tmp_idx_te)
    yt_tr, yt_te = y.iloc[tmp_idx_tr].values, y.iloc[tmp_idx_te].values
    tmp = M.train_and_eval("xgb", "cost", Xt_tr, yt_tr, Xt_te, yt_te)
    tmp.result.name = "xgb_cost|temporal"
    tmp.name = tmp.result.name
    print(f"  temporal split F1={tmp.result.f1:.3f}  ROC-AUC={tmp.result.roc_auc:.3f}  "
          f"PR-AUC={tmp.result.pr_auc:.3f}")

    drift = {
        "f1_drop": float(rng.result.f1 - tmp.result.f1),
        "roc_drop": float(rng.result.roc_auc - tmp.result.roc_auc),
        "pr_drop": float(rng.result.pr_auc - tmp.result.pr_auc),
    }
    return [rng, tmp], drift


def run_novelty_E_fedprox(df, y):
    print("\n=== NOVELTY E: FedProx federated ensembling ===")
    results = FP.run_fedprox(df, y)
    out = []
    for r, curves in results:
        tr = M.TrainResult(name=r.name, model=None, result=r,
                           cv_f1_mean=0.0, cv_f1_std=0.0, curves=curves)
        print(f"  {r.name:>20}  F1={r.f1:.3f}  ROC-AUC={r.roc_auc:.3f}  "
              f"recall={r.recall:.3f}")
        out.append(tr)
    return out


def run_novelty_F_stacking(df, y):
    print("\n=== NOVELTY F: Stacking Ensemble (LR + RF + XGB -> meta-LR) ===")
    from sklearn.ensemble import StackingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier

    tr_idx, te_idx = _split_random(df, y)
    X_tr, X_te, names = _build_features(df, "preview", tr_idx, te_idx)
    y_tr, y_te = y.iloc[tr_idx].values, y.iloc[te_idx].values

    if sparse.issparse(X_tr):
        X_tr_d, X_te_d = X_tr.toarray(), X_te.toarray()
    else:
        X_tr_d, X_te_d = X_tr, X_te

    stacker = StackingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=2000, class_weight="balanced",
                                      random_state=C.SEED)),
            ("rf", RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                          class_weight="balanced",
                                          random_state=C.SEED)),
            ("xgb", XGBClassifier(n_estimators=400, max_depth=6,
                                   learning_rate=0.08, subsample=0.85,
                                   colsample_bytree=0.85, scale_pos_weight=9.0,
                                   eval_metric="logloss", random_state=C.SEED,
                                   n_jobs=-1, tree_method="hist")),
        ],
        final_estimator=LogisticRegression(max_iter=2000, random_state=C.SEED),
        cv=C.CV_FOLDS,
        stack_method="predict_proba",
        n_jobs=-1,
    )
    stacker.fit(X_tr_d, y_tr)
    yp = stacker.predict(X_te_d)
    ys = stacker.predict_proba(X_te_d)[:, 1]
    r = EV.evaluate("stacking|lr+rf+xgb", y_te, yp, ys)
    curves = EV.get_curves(y_te, ys)
    stack_tr = M.TrainResult(name=r.name, model=stacker, result=r,
                             cv_f1_mean=0.0, cv_f1_std=0.0, curves=curves)

    runs = [stack_tr]
    for mname in ["logreg", "rf", "xgb"]:
        runs.append(M.train_and_eval(mname, "cost", X_tr, y_tr, X_te, y_te))

    for run in runs:
        print(f"  {run.name:>20}  F1={run.result.f1:.3f}  "
              f"ROC-AUC={run.result.roc_auc:.3f}  recall={run.result.recall:.3f}")
    return runs


def feature_importance(model, names, top=25):
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    elif hasattr(model, "coef_"):
        imp = np.abs(model.coef_).ravel()
    else:
        return []
    order = np.argsort(imp)[::-1][:top]
    return [{"feature": str(names[i]), "importance": float(imp[i])} for i in order]


def _checkpoint(all_runs):
    """Save partial results to results.json after each section, so a late
    failure doesn't lose earlier work."""
    with open(C.REP / "results.json", "w", encoding="utf-8") as f:
        json.dump(all_runs, f, indent=2, default=str)


def main():
    df = DL.load_all()
    y = T.make_target(df)
    print(f"loaded {len(df):,} videos | viral rate = {y.mean():.3%}")

    all_runs = {}

    runs1, names_preview = run_baselines_and_advanced(df, y)
    all_runs["baseline_preview"] = _serialize(runs1)
    _checkpoint(all_runs)

    runsA, names_min = run_novelty_A_pre_publication(df, y)
    all_runs["novelty_A_minimal"] = _serialize(runsA)
    _checkpoint(all_runs)

    runsB, names_nlp = run_novelty_B_nlp(df, y)
    all_runs["novelty_B_nlp"] = _serialize(runsB)
    _checkpoint(all_runs)

    runsC = run_novelty_C_cross_country(df, y)
    all_runs["novelty_C_cross_country"] = _serialize(runsC)
    _checkpoint(all_runs)

    runsD, drift = run_novelty_D_temporal(df, y)
    all_runs["novelty_D_temporal"] = _serialize(runsD, extra={"drift": drift})
    _checkpoint(all_runs)

    runsE = run_novelty_E_fedprox(df, y)
    all_runs["novelty_E_fedprox"] = _serialize(runsE)
    _checkpoint(all_runs)

    runsF = run_novelty_F_stacking(df, y)
    all_runs["novelty_F_stacking"] = _serialize(runsF)
    _checkpoint(all_runs)

    # Feature importance from best model (XGBoost cost on preview)
    best = next((r for r in runs1 if r.name == "xgb|cost"), None)
    if best is not None:
        all_runs["feature_importance_top25"] = feature_importance(best.model, names_preview)

    out_path = C.REP / "results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_runs, f, indent=2, default=str)
    print(f"\n[done] results -> {out_path}")

    # Also dump a flat CSV summary for quick inspection / Power BI / Excel.
    rows = []
    for section, payload in all_runs.items():
        if not isinstance(payload, dict) or "runs" not in payload:
            continue
        for r in payload["runs"]:
            rows.append({
                "section": section,
                "run": r["name"],
                **{k: r[k] for k in ("accuracy", "precision", "recall", "f1",
                                       "roc_auc", "pr_auc", "cost",
                                       "tn", "fp", "fn", "tp",
                                       "cv_f1_mean", "cv_f1_std")
                    if k in r}
            })
    pd.DataFrame(rows).to_csv(C.REP / "results_summary.csv", index=False)
    print(f"[done] csv     -> {C.REP / 'results_summary.csv'}")

    return all_runs


if __name__ == "__main__":
    main()
