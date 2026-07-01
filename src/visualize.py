"""Plots and dashboard generation from results.json."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from . import config as C

sns.set_theme(context="paper", style="whitegrid")

PALETTE = {
    "logreg|none": "#1f77b4", "dtree|none": "#aec7e8", "nb|none": "#9467bd",
    "rf|none": "#2ca02c", "rf|smote": "#98df8a", "rf|under": "#bcbd22", "rf|cost": "#17becf",
    "xgb|none": "#d62728", "xgb|smote": "#ff9896", "xgb|under": "#e377c2", "xgb|cost": "#ff7f0e",
    "logreg|cost": "#1f77b4",
    "pooled_lr": "#4C78A8", "local_lr": "#72B7B2", "fedavg_lr": "#F58518",
    "fedprox_mu0.1": "#E45756", "fedprox_mu1.0": "#54A24B", "fed_xgb_ensemble": "#EECA3B",
    "stacking|lr+rf+xgb": "#B07AA1",
}


def _color(name):
    return PALETTE.get(name, "#666")


def fig_metric_bar(runs, metric, title, path):
    df = pd.DataFrame([{"run": r["name"], metric: r[metric]} for r in runs])
    df = df.sort_values(metric)
    fig, ax = plt.subplots(figsize=(7, max(3, len(df) * 0.3)))
    colors = [_color(n) for n in df["run"]]
    ax.barh(df["run"], df[metric], color=colors)
    for i, v in enumerate(df[metric]):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=8)
    ax.set_title(title)
    ax.set_xlabel(metric)
    ax.set_xlim(0, max(df[metric]) * 1.15)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_roc_curves(runs, title, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    for r in runs:
        c = r.get("curves") or {}
        if "fpr" not in c:
            continue
        ax.plot(c["fpr"], c["tpr"],
                 label=f"{r['name']}  AUC={r['roc_auc']:.3f}",
                 color=_color(r["name"]), linewidth=1.5)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_pr_curves(runs, title, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    for r in runs:
        c = r.get("curves") or {}
        if "precision" not in c:
            continue
        ax.plot(c["recall"], c["precision"],
                 label=f"{r['name']}  AP={r['pr_auc']:.3f}",
                 color=_color(r["name"]), linewidth=1.5)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_confusion(run, path):
    cm = np.array([[run["tn"], run["fp"]], [run["fn"], run["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                 xticklabels=["pred 0", "pred 1"],
                 yticklabels=["true 0", "true 1"], ax=ax)
    ax.set_title(f"Confusion: {run['name']}")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_feature_importance(items, path, top=20):
    if not items:
        return
    items = items[:top]
    fig, ax = plt.subplots(figsize=(7, max(3, top * 0.28)))
    names = [it["feature"] for it in items][::-1]
    vals = [it["importance"] for it in items][::-1]
    ax.barh(names, vals, color="#406A8C")
    for i, v in enumerate(vals):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=7)
    ax.set_title("XGBoost feature importance (top-20)")
    ax.set_xlabel("importance")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_imbalance_strategy(runs, path):
    """RF vs XGB across {none, smote, under, cost} on F1 + PR-AUC."""
    rows = []
    for r in runs:
        if "|" not in r["name"]:
            continue
        m, ib = r["name"].split("|")
        if m in ("rf", "xgb"):
            rows.append({"model": m.upper(), "imbalance": ib,
                          "F1": r["f1"], "PR-AUC": r["pr_auc"], "Recall": r["recall"]})
    if not rows:
        return
    d = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=False)
    for ax, metric in zip(axes, ["F1", "PR-AUC", "Recall"]):
        sns.barplot(data=d, x="imbalance", y=metric, hue="model", ax=ax,
                     palette={"RF": "#2ca02c", "XGB": "#d62728"})
        ax.set_title(metric)
        ax.set_ylim(0, max(d[metric]) * 1.15)
    fig.suptitle("Imbalance handling: RF vs XGBoost")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_cross_country_heatmap(runs, path):
    rows = []
    for r in runs:
        if "->" not in r["name"]:
            continue
        _, tag = r["name"].split("|")
        tr, te = tag.split("->")
        rows.append({"train": tr, "test": te, "f1": r["f1"], "roc_auc": r["roc_auc"]})
    if not rows:
        return
    d = pd.DataFrame(rows)
    pivot_f1 = d.pivot(index="train", columns="test", values="f1")
    pivot_roc = d.pivot(index="train", columns="test", values="roc_auc")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.heatmap(pivot_f1, annot=True, fmt=".3f", cmap="YlGnBu", ax=axes[0])
    axes[0].set_title("F1: train -> test country")
    sns.heatmap(pivot_roc, annot=True, fmt=".3f", cmap="YlGnBu", ax=axes[1])
    axes[1].set_title("ROC-AUC: train -> test country")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_temporal_drift(runs, drift, path):
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    metrics = ["f1", "roc_auc", "pr_auc"]
    labels = ["F1", "ROC-AUC", "PR-AUC"]
    rng = next(r for r in runs if r["name"].endswith("random"))
    tmp = next(r for r in runs if r["name"].endswith("temporal"))
    x = np.arange(len(metrics))
    w = 0.35
    ax.bar(x - w / 2, [rng[m] for m in metrics], w, label="random split", color="#406A8C")
    ax.bar(x + w / 2, [tmp[m] for m in metrics], w, label="temporal split", color="#D5635C")
    for i, m in enumerate(metrics):
        ax.text(i - w / 2, rng[m] + 0.005, f"{rng[m]:.3f}", ha="center", fontsize=8)
        ax.text(i + w / 2, tmp[m] + 0.005, f"{tmp[m]:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("score")
    ax.set_title(f"Concept drift: F1↓{drift['f1_drop']:.3f}  ROC↓{drift['roc_drop']:.3f}  PR↓{drift['pr_drop']:.3f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_fedprox_comparison(runs, path):
    """Grouped bar chart comparing FedProx strategies on F1 + ROC-AUC."""
    if not runs:
        return
    rows = [{"strategy": r["name"], "F1": r["f1"], "ROC-AUC": r["roc_auc"],
             "Recall": r["recall"]} for r in runs]
    d = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, metric in zip(axes, ["F1", "ROC-AUC", "Recall"]):
        colors = [_color(n) for n in d["strategy"]]
        bars = ax.bar(range(len(d)), d[metric], color=colors)
        ax.set_xticks(range(len(d)))
        ax.set_xticklabels(d["strategy"], rotation=35, ha="right", fontsize=8)
        for i, v in enumerate(d[metric]):
            ax.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=7)
        ax.set_title(metric)
        ax.set_ylim(0, max(d[metric]) * 1.15)
    fig.suptitle("Novelty E: FedProx federated ensembling", fontsize=12, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_stacking_comparison(runs, path):
    """Bar chart comparing stacking ensemble vs individual models."""
    if not runs:
        return
    rows = [{"model": r["name"], "F1": r["f1"], "ROC-AUC": r["roc_auc"],
             "PR-AUC": r["pr_auc"]} for r in runs]
    d = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, metric in zip(axes, ["F1", "ROC-AUC", "PR-AUC"]):
        colors = [_color(n) for n in d["model"]]
        ax.bar(range(len(d)), d[metric], color=colors)
        ax.set_xticks(range(len(d)))
        ax.set_xticklabels(d["model"], rotation=25, ha="right", fontsize=9)
        for i, v in enumerate(d[metric]):
            ax.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
        ax.set_title(metric)
        ax.set_ylim(0, max(d[metric]) * 1.15)
    fig.suptitle("Novelty F: Stacking Ensemble vs individual models", fontsize=12, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_methodology_diagram(path):
    """Generate the proposed-methodology diagram (referenced in proposal section 6)."""
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.5)
    ax.axis("off")

    boxes = [
        (0.3, 3.5, 1.7, 1.2, "Data Ingestion\n(US/GB/CA CSVs\n+ category JSONs)", "#7691B0"),
        (2.2, 3.5, 1.7, 1.2, "Cleaning &\nDeduplication\n(one row/video)", "#7691B0"),
        (4.1, 3.5, 1.9, 1.2, "EDA\nDistributions, class\nbalance, correlations", "#A8C5DC"),
        (6.2, 3.5, 1.9, 1.2, "Feature Engineering\nTemporal • Content •\nNLP TF-IDF • Channel", "#A8C5DC"),
        (8.3, 3.5, 2.4, 1.2, "Target Definition\nviral = top 10% views\nper (country, category)", "#D5B6B4"),
        (0.3, 1.6, 1.7, 1.2, "Baselines\nLR • Decision Tree\n• Naive Bayes", "#C8D9C0"),
        (2.2, 1.6, 1.7, 1.2, "Imbalance\nSMOTE • Under-\nsample • Cost-sens.", "#C8D9C0"),
        (4.1, 1.6, 1.9, 1.2, "Advanced Models\nRandom Forest\nXGBoost", "#C8D9C0"),
        (6.2, 1.6, 1.9, 1.2, "Validation\nRandom split (5-fold CV)\nTemporal split", "#E8D8B5"),
        (8.3, 1.6, 2.4, 1.2, "Novelty Experiments\nA pre-pub • B NLP • C xfer\nD drift • E FedProx • F Stack", "#E8D8B5"),
        (3.5, 0.1, 4.0, 1.0, "Reporting & Dashboard\nROC • PR • Confusion • Importance • IEEE Report",
         "#D5635C"),
    ]
    from matplotlib.patches import FancyBboxPatch
    for (x, y, w, h, txt, c) in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                                       fc=c, ec="black", lw=0.6))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                 fontsize=8.5, weight="bold" if c == "#D5635C" else "normal")

    arrows = [
        ((2.0, 4.1), (2.2, 4.1)),
        ((3.9, 4.1), (4.1, 4.1)),
        ((6.0, 4.1), (6.2, 4.1)),
        ((8.1, 4.1), (8.3, 4.1)),
        ((1.15, 3.5), (1.15, 2.8)),
        ((2.0, 2.2), (2.2, 2.2)),
        ((3.9, 2.2), (4.1, 2.2)),
        ((6.0, 2.2), (6.2, 2.2)),
        ((8.1, 2.2), (8.3, 2.2)),
        ((5.05, 1.6), (5.05, 1.1)),
    ]
    for (x0, y0), (x1, y1) in arrows:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                     arrowprops=dict(arrowstyle="->", lw=1.4, color="#333"))
    ax.set_title("Proposed Methodology — Predictive Analytics for YouTube Virality",
                 fontsize=12, weight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_dashboard(results: dict, path: Path):
    """Single-file HTML dashboard."""
    sections = []

    def _table(runs):
        rows = []
        for r in runs:
            rows.append(
                f"<tr><td>{r['name']}</td>"
                f"<td>{r['accuracy']:.3f}</td>"
                f"<td>{r['precision']:.3f}</td>"
                f"<td>{r['recall']:.3f}</td>"
                f"<td>{r['f1']:.3f}</td>"
                f"<td>{r['roc_auc']:.3f}</td>"
                f"<td>{r['pr_auc']:.3f}</td>"
                f"<td>{r['cost']:.0f}</td>"
                f"<td>{r.get('cv_f1_mean','-'):.3f}±{r.get('cv_f1_std',0):.3f}</td>"
                f"</tr>"
            )
        return ("<table><tr><th>run</th><th>acc</th><th>prec</th>"
                "<th>recall</th><th>F1</th><th>ROC-AUC</th><th>PR-AUC</th>"
                "<th>cost</th><th>CV-F1</th></tr>" + "".join(rows) + "</table>")

    head = """<!doctype html><meta charset='utf-8'>
<title>YouTube Virality Predictor — Dashboard</title>
<style>
 body { font-family: 'Segoe UI', Tahoma, sans-serif; margin: 2rem; background: #fafbfc; color: #222; }
 h1 { border-bottom: 2px solid #406A8C; padding-bottom: .5rem; }
 h2 { margin-top: 2.5rem; color: #406A8C; }
 .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
 img { max-width: 100%; border: 1px solid #ddd; border-radius: 6px; background: white; }
 table { border-collapse: collapse; font-size: 0.85rem; margin-top: .5rem; }
 th, td { border: 1px solid #ccc; padding: 4px 8px; text-align: right; }
 th { background: #eef2f6; }
 td:first-child, th:first-child { text-align: left; font-family: monospace; }
 .summary { background: #fff; padding: 1rem; border-left: 4px solid #406A8C; margin: 1rem 0; }
 code { background: #eef; padding: 0 4px; border-radius: 3px; }
</style>
"""
    body = ["<h1>Predictive Analytics for YouTube Virality — Results Dashboard</h1>"]

    base_runs = results.get("baseline_preview", {}).get("runs", [])
    A_runs = results.get("novelty_A_minimal", {}).get("runs", [])
    B_runs = results.get("novelty_B_nlp", {}).get("runs", [])
    D_runs = results.get("novelty_D_temporal", {}).get("runs", [])
    drift = results.get("novelty_D_temporal", {}).get("drift", {})

    best_overall = max(base_runs, key=lambda r: r["f1"]) if base_runs else None
    best_pre_pub = max(A_runs, key=lambda r: r["f1"]) if A_runs else None
    best_nlp = max(B_runs, key=lambda r: r["f1"]) if B_runs else None

    body.append("<div class='summary'>"
                "<b>Dataset:</b> YouTube Trending (US/GB/CA, Nov 2017 – Jun 2018), 34,050 unique videos. "
                "<b>Target:</b> top 10% by max-views within (country, category). "
                "<b>Split:</b> stratified 80/20 (random) and chronological (temporal)."
                "</div>")

    if best_overall and best_pre_pub:
        body.append("<div class='summary' style='border-color:#D5635C'>")
        body.append("<b>Headline findings.</b><ul>")
        body.append(f"<li>Best preview-feature run: <code>{best_overall['name']}</code> — "
                     f"F1 = {best_overall['f1']:.3f}, ROC-AUC = {best_overall['roc_auc']:.3f}, "
                     f"PR-AUC = {best_overall['pr_auc']:.3f}.</li>")
        body.append(f"<li>Best <i>pre-publication-only</i> run (Novelty A, no engagement features): "
                     f"<code>{best_pre_pub['name']}</code> — F1 = {best_pre_pub['f1']:.3f}, "
                     f"ROC-AUC = {best_pre_pub['roc_auc']:.3f}. The drop from {best_overall['f1']:.3f} "
                     f"to {best_pre_pub['f1']:.3f} quantifies how much performance prior work over-claims by "
                     "feeding outcome signals back as features.</li>")
        if best_nlp:
            body.append(f"<li>Best NLP-augmented run (Novelty B): <code>{best_nlp['name']}</code> — "
                         f"F1 = {best_nlp['f1']:.3f}.</li>")
        if drift:
            body.append(f"<li>Concept drift (Novelty D, random→temporal split): "
                         f"F1 ↓ {drift.get('f1_drop',0):.3f}, ROC-AUC ↓ {drift.get('roc_drop',0):.3f}, "
                         f"PR-AUC ↓ {drift.get('pr_drop',0):.3f}.</li>")
        body.append("</ul></div>")

    body.append("<h2>1. Exploratory Data Analysis</h2><div class='grid'>")
    for f in ["eda_class_balance.png", "eda_views_dist.png", "eda_engagement_corr.png",
              "eda_publish_hour.png", "eda_category_viral.png", "eda_country_volume.png",
              "eda_temporal_trend.png"]:
        body.append(f"<img src='../figures/{f}'>")
    body.append("</div>")

    body.append("<h2>2. Methodology Pipeline</h2>")
    body.append("<img src='../figures/methodology_diagram.png'>")

    body.append("<h2>3. Baselines + Advanced Models (preview features, random split)</h2>")
    body.append(_table(results["baseline_preview"]["runs"]))
    body.append("<div class='grid'>")
    body.append("<img src='../figures/preview_f1_bar.png'>")
    body.append("<img src='../figures/preview_pr_auc_bar.png'>")
    body.append("<img src='../figures/preview_roc_curves.png'>")
    body.append("<img src='../figures/preview_pr_curves.png'>")
    body.append("<img src='../figures/preview_imbalance.png'>")
    body.append("<img src='../figures/preview_confusion_best.png'>")
    body.append("</div>")

    body.append("<h2>4. Novelty A — Pre-publication-only feature isolation</h2>")
    body.append("<p>Tests whether the model can predict virality using <b>only metadata</b> available "
                 "before any view/like/comment is observed. Most prior work includes early-engagement "
                 "features (which are themselves outcomes), inflating reported performance.</p>")
    body.append(_table(results["novelty_A_minimal"]["runs"]))
    body.append("<div class='grid'>")
    body.append("<img src='../figures/novelty_A_f1_bar.png'>")
    body.append("<img src='../figures/novelty_A_roc_curves.png'>")
    body.append("</div>")

    body.append("<h2>5. Novelty B — NLP TF-IDF (title + tags + description)</h2>")
    body.append("<p>Adds 200 title + 100 tag + 100 description TF-IDF features on top of the metadata "
                 "set. Quantifies the marginal value of textual content over structural metadata alone.</p>")
    body.append(_table(results["novelty_B_nlp"]["runs"]))
    body.append("<div class='grid'>")
    body.append("<img src='../figures/novelty_B_f1_bar.png'>")
    body.append("<img src='../figures/novelty_B_roc_curves.png'>")
    body.append("</div>")

    body.append("<h2>6. Novelty C — Cross-country transfer</h2>")
    body.append("<p>Tests whether a model fitted on one country generalises across markets — "
                 "essential for deployment in a region without labelled trending data.</p>")
    body.append(_table(results["novelty_C_cross_country"]["runs"]))
    body.append("<img src='../figures/novelty_C_heatmap.png'>")

    body.append("<h2>7. Novelty D — Temporal concept drift</h2>")
    drift = results["novelty_D_temporal"].get("drift", {})
    body.append(f"<p>Random vs temporal split. Drop in F1 = {drift.get('f1_drop',0):.3f}, "
                 f"ROC-AUC = {drift.get('roc_drop',0):.3f}, PR-AUC = {drift.get('pr_drop',0):.3f}. "
                 "Larger drops → stronger concept drift in viral patterns over time.</p>")
    body.append(_table(results["novelty_D_temporal"]["runs"]))
    body.append("<img src='../figures/novelty_D_drift.png'>")

    E_runs = results.get("novelty_E_fedprox", {}).get("runs", [])
    if E_runs:
        body.append("<h2>8. Novelty E — FedProx federated ensembling</h2>")
        body.append("<p>Each country (US, GB, CA) acts as a federated client. FedProx adds a "
                     "proximal regularisation term that penalises local-model divergence from "
                     "the global model during training, handling statistical heterogeneity "
                     "across markets without centralising raw data.</p>")
        body.append(_table(E_runs))
        body.append("<div class='grid'>")
        body.append("<img src='../figures/novelty_E_fedprox.png'>")
        body.append("<img src='../figures/novelty_E_roc_curves.png'>")
        body.append("</div>")

    F_runs = results.get("novelty_F_stacking", {}).get("runs", [])
    if F_runs:
        body.append("<h2>9. Novelty F — Stacking Ensemble</h2>")
        body.append("<p>A two-level stacking ensemble combines out-of-fold predictions from "
                     "Logistic Regression, Random Forest, and XGBoost through a logistic "
                     "regression meta-learner, exploiting model diversity for improved "
                     "generalisation.</p>")
        body.append(_table(F_runs))
        body.append("<div class='grid'>")
        body.append("<img src='../figures/novelty_F_stacking.png'>")
        body.append("<img src='../figures/novelty_F_roc_curves.png'>")
        body.append("</div>")

    body.append("<h2>10. Feature Importance (best XGBoost)</h2>")
    body.append("<img src='../figures/feature_importance.png'>")

    body.append("<hr><p style='color:#888'>Generated by <code>src/visualize.py</code>. "
                 "All figures are saved separately in <code>outputs/figures/</code>.</p>")

    path.write_text(head + "\n".join(body), encoding="utf-8")


def make_all():
    res_path = C.REP / "results.json"
    if not res_path.exists():
        print("results.json not found - run experiments first")
        return
    with open(res_path, "r", encoding="utf-8") as f:
        results = json.load(f)

    fig_methodology_diagram(C.FIG / "methodology_diagram.png")

    base = results["baseline_preview"]["runs"]
    fig_metric_bar(base, "f1", "F1 — preview features (random split)",
                    C.FIG / "preview_f1_bar.png")
    fig_metric_bar(base, "pr_auc", "PR-AUC — preview features",
                    C.FIG / "preview_pr_auc_bar.png")
    fig_roc_curves(base, "ROC — baselines + advanced (preview features)",
                    C.FIG / "preview_roc_curves.png")
    fig_pr_curves(base, "Precision-Recall — preview features",
                   C.FIG / "preview_pr_curves.png")
    fig_imbalance_strategy(base, C.FIG / "preview_imbalance.png")

    best = max(base, key=lambda r: r["f1"])
    fig_confusion(best, C.FIG / "preview_confusion_best.png")

    A = results["novelty_A_minimal"]["runs"]
    fig_metric_bar(A, "f1", "F1 — pre-publication-only features",
                    C.FIG / "novelty_A_f1_bar.png")
    fig_roc_curves(A, "ROC — pre-publication-only", C.FIG / "novelty_A_roc_curves.png")

    B = results["novelty_B_nlp"]["runs"]
    fig_metric_bar(B, "f1", "F1 — NLP-augmented features",
                    C.FIG / "novelty_B_f1_bar.png")
    fig_roc_curves(B, "ROC — NLP-augmented", C.FIG / "novelty_B_roc_curves.png")

    Cr = results["novelty_C_cross_country"]["runs"]
    fig_cross_country_heatmap(Cr, C.FIG / "novelty_C_heatmap.png")

    D = results["novelty_D_temporal"]["runs"]
    drift = results["novelty_D_temporal"].get("drift", {})
    fig_temporal_drift(D, drift, C.FIG / "novelty_D_drift.png")

    E = results.get("novelty_E_fedprox", {}).get("runs", [])
    fig_fedprox_comparison(E, C.FIG / "novelty_E_fedprox.png")
    if E:
        fig_roc_curves(E, "ROC — FedProx strategies", C.FIG / "novelty_E_roc_curves.png")

    Fstk = results.get("novelty_F_stacking", {}).get("runs", [])
    fig_stacking_comparison(Fstk, C.FIG / "novelty_F_stacking.png")
    if Fstk:
        fig_roc_curves(Fstk, "ROC — Stacking vs individual", C.FIG / "novelty_F_roc_curves.png")

    fi = results.get("feature_importance_top25", [])
    fig_feature_importance(fi, C.FIG / "feature_importance.png")

    write_dashboard(results, C.DASH / "index.html")
    print(f"dashboard -> {C.DASH/'index.html'}")


if __name__ == "__main__":
    make_all()
