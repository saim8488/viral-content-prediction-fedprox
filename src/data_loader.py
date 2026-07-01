"""Load and clean YouTube Trending datasets.

Each raw CSV has one row per (video, trending_day). We keep:
  - first_trend: the row representing the FIRST day this video appeared on trending
                 (its features at that moment proxy pre/early-publication state)
  - max_views, max_likes, max_comments: aggregated across all trending days
                                         (used ONLY to define the viral target)

This separation prevents target leakage: features come from first_trend,
target comes from max_* aggregates.
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import numpy as np
from . import config as C


def _parse_trending_date(s: pd.Series) -> pd.Series:
    # raw format: YY.DD.MM, e.g. 17.14.11 = 14 Nov 2017
    return pd.to_datetime("20" + s.str[:2] + "-" + s.str[6:8] + "-" + s.str[3:5],
                          errors="coerce")


def load_country(code: str) -> pd.DataFrame:
    csv = C.DATA / f"{code}videos.csv"
    df = pd.read_csv(csv, encoding="utf-8", on_bad_lines="skip")
    df["country"] = code
    df["trending_dt"] = _parse_trending_date(df["trending_date"])
    df["publish_dt"] = pd.to_datetime(df["publish_time"], errors="coerce", utc=True)
    df["description"] = df["description"].fillna("")
    df["tags"] = df["tags"].fillna("[none]")
    return df


def load_categories(code: str) -> dict:
    with open(C.DATA / f"{code}_category_id.json", "r", encoding="utf-8") as f:
        items = json.load(f)["items"]
    return {int(it["id"]): it["snippet"]["title"] for it in items}


def collapse_to_video(df: pd.DataFrame) -> pd.DataFrame:
    """One row per video: first-trend snapshot + max engagement aggregates."""
    df = df.sort_values(["video_id", "trending_dt"])
    first = df.groupby("video_id", as_index=False).first()
    agg = df.groupby("video_id", as_index=False).agg(
        max_views=("views", "max"),
        max_likes=("likes", "max"),
        max_dislikes=("dislikes", "max"),
        max_comments=("comment_count", "max"),
        n_trending_days=("trending_dt", "nunique"),
        first_trending_dt=("trending_dt", "min"),
        last_trending_dt=("trending_dt", "max"),
    )
    out = first.merge(agg, on="video_id", suffixes=("", "_agg"))
    # rename for clarity
    out = out.rename(columns={
        "views": "first_day_views",
        "likes": "first_day_likes",
        "dislikes": "first_day_dislikes",
        "comment_count": "first_day_comments",
    })
    return out


def load_all(countries=None) -> pd.DataFrame:
    countries = countries or C.COUNTRIES
    parts = []
    for c in countries:
        d = load_country(c)
        d = collapse_to_video(d)
        cats = load_categories(c)
        d["category_name"] = d["category_id"].map(cats).fillna("Unknown")
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    df = load_all()
    print(f"total videos: {len(df):,}")
    print(df.groupby("country").size())
    print(df[["video_id", "country", "category_name", "first_day_views",
              "max_views", "n_trending_days"]].head())
