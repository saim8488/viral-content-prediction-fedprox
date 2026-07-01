"""Exploratory Data Analysis: figures and a JSON summary written to outputs/."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from . import config as C
from . import data_loader as DL
from . import target as T

sns.set_theme(context="paper", style="whitegrid")


def fig_class_balance(df: pd.DataFrame, y: pd.Series, path):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    counts = pd.Series({"non-viral (0)": (y == 0).sum(),
                         "viral (1)": (y == 1).sum()})
    sns.barplot(x=counts.index, y=counts.values, ax=ax, palette=["#7691B0", "#D5635C"])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    ax.set_title("Class balance (per-category 90th percentile)")
    ax.set_ylabel("video count")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_views_distribution(df: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    sns.histplot(np.log10(df["max_views"].clip(lower=1)), bins=60, ax=ax, color="#406A8C")
    ax.set_xlabel("log10(max views)")
    ax.set_title("Max views distribution (log scale)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_engagement_corr(df: pd.DataFrame, path):
    cols = ["first_day_views", "first_day_likes", "first_day_dislikes",
            "first_day_comments", "max_views", "max_likes", "max_comments",
            "n_trending_days"]
    sub = df[cols].apply(lambda s: np.log1p(s.clip(lower=0)))
    corr = sub.corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1,
                ax=ax, cbar_kws={"shrink": 0.7}, annot_kws={"size": 8})
    ax.set_title("Engagement metric correlation (log1p)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_publish_hour_vs_viral(df: pd.DataFrame, y: pd.Series, path):
    work = df.copy()
    work["viral"] = y.values
    work["publish_hour"] = work["publish_dt"].dt.hour
    rate = work.groupby("publish_hour")["viral"].agg(["mean", "size"]).reset_index()
    fig, ax1 = plt.subplots(figsize=(7, 3.5))
    sns.barplot(x=rate["publish_hour"], y=rate["size"], ax=ax1, color="#C7CFD7")
    ax1.set_ylabel("video count")
    ax2 = ax1.twinx()
    sns.lineplot(x=rate["publish_hour"], y=rate["mean"], ax=ax2, color="#D5635C", marker="o")
    ax2.set_ylabel("viral rate")
    ax2.grid(False)
    ax1.set_xlabel("publish hour (UTC)")
    ax1.set_title("Volume and viral rate by publish hour")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_category_viral_rate(df: pd.DataFrame, y: pd.Series, path):
    work = df.copy()
    work["viral"] = y.values
    by = work.groupby("category_name")["viral"].agg(["mean", "size"]).reset_index()
    by = by.sort_values("size", ascending=False).head(15).sort_values("mean")
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(y=by["category_name"], x=by["mean"], ax=ax, palette="mako")
    for i, (m, s) in enumerate(zip(by["mean"], by["size"])):
        ax.text(m, i, f" {m*100:.1f}%  (n={s:,})", va="center", fontsize=8)
    ax.set_xlabel("viral rate within category")
    ax.set_title("Viral rate by category (top-15 by volume)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_country_volume(df: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    counts = df["country"].value_counts()
    sns.barplot(x=counts.index, y=counts.values, ax=ax, palette="crest")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("unique videos")
    ax.set_title("Videos per country (after deduplication)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_temporal_trend(df: pd.DataFrame, y: pd.Series, path):
    work = df.copy()
    work["viral"] = y.values
    work["month"] = work["first_trending_dt"].dt.to_period("M").astype(str)
    by = work.groupby("month")["viral"].agg(["mean", "size"]).reset_index()
    by = by[by["size"] >= 50]
    fig, ax1 = plt.subplots(figsize=(8, 3.5))
    sns.barplot(x=by["month"], y=by["size"], ax=ax1, color="#C7CFD7")
    ax1.set_ylabel("video count")
    ax2 = ax1.twinx()
    sns.lineplot(x=by["month"], y=by["mean"], ax=ax2, color="#D5635C", marker="o")
    ax2.set_ylabel("viral rate")
    ax2.grid(False)
    ax1.set_xlabel("first-trending month")
    ax1.set_title("Volume and viral rate over time")
    plt.setp(ax1.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run_eda(save_summary=True):
    df = DL.load_all()
    y = T.make_target(df)
    summary = {
        "n_videos": int(len(df)),
        "by_country": df["country"].value_counts().to_dict(),
        "by_category_top10": df["category_name"].value_counts().head(10).to_dict(),
        "trending_date_range": [str(df["first_trending_dt"].min()),
                                  str(df["first_trending_dt"].max())],
        "publish_date_range": [str(df["publish_dt"].min()),
                                 str(df["publish_dt"].max())],
        "viral_class_counts": T.class_counts(y),
        "max_views": {
            "min": int(df["max_views"].min()),
            "median": int(df["max_views"].median()),
            "p90": int(np.percentile(df["max_views"], 90)),
            "max": int(df["max_views"].max()),
        },
    }
    print(json.dumps(summary, indent=2, default=str))
    fig_class_balance(df, y, C.FIG / "eda_class_balance.png")
    fig_views_distribution(df, C.FIG / "eda_views_dist.png")
    fig_engagement_corr(df, C.FIG / "eda_engagement_corr.png")
    fig_publish_hour_vs_viral(df, y, C.FIG / "eda_publish_hour.png")
    fig_category_viral_rate(df, y, C.FIG / "eda_category_viral.png")
    fig_country_volume(df, C.FIG / "eda_country_volume.png")
    fig_temporal_trend(df, y, C.FIG / "eda_temporal_trend.png")
    if save_summary:
        with open(C.REP / "eda_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=str)
    return df, y, summary


if __name__ == "__main__":
    run_eda()
