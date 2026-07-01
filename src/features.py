"""Feature engineering. Builds four configurable feature sets:

- minimal:  pre-publication metadata only (no engagement, no NLP) -> Novelty A
- preview:  minimal + first-trending-day engagement (matches typical prior work)
- nlp:      minimal + TF-IDF on title/tags/description -> Novelty B
- full:     minimal + engagement + NLP

Channel prior is computed in a temporally-safe way: for each video published
at time T by channel C, count C's other videos that first appeared on
trending strictly before T. This avoids target leakage.
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from . import config as C

EMOJI_RE = re.compile(
    "[" "\U0001F300-\U0001F6FF" "\U0001F900-\U0001F9FF" "\U00002600-\U000027BF" "]+",
    flags=re.UNICODE,
)
URL_RE = re.compile(r"https?://\S+|www\.\S+")


def base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cheap engineered columns derivable from raw row alone."""
    out = pd.DataFrame(index=df.index)
    pdt = df["publish_dt"]
    out["publish_hour"] = pdt.dt.hour.fillna(12).astype(int)
    out["publish_dow"] = pdt.dt.dayofweek.fillna(0).astype(int)
    out["publish_month"] = pdt.dt.month.fillna(1).astype(int)
    out["publish_year"] = pdt.dt.year.fillna(2018).astype(int)

    title = df["title"].fillna("").astype(str)
    out["title_len"] = title.str.len()
    out["title_words"] = title.str.split().str.len().fillna(0).astype(int)
    out["title_caps_ratio"] = title.apply(
        lambda t: sum(c.isupper() for c in t) / max(len(t), 1)
    )
    out["title_has_number"] = title.str.contains(r"\d", regex=True).astype(int)
    out["title_has_emoji"] = title.apply(lambda t: int(bool(EMOJI_RE.search(t))))
    out["title_excl_count"] = title.str.count("!")
    out["title_q_count"] = title.str.count(r"\?")

    tags = df["tags"].fillna("[none]").astype(str)
    out["tag_count"] = tags.apply(lambda t: 0 if t in ("[none]", "") else t.count("|") + 1)
    out["tag_chars"] = tags.str.len()

    desc = df["description"].fillna("").astype(str)
    out["desc_len"] = desc.str.len()
    out["desc_words"] = desc.str.split().str.len().fillna(0).astype(int)
    out["desc_url_count"] = desc.apply(lambda d: len(URL_RE.findall(d)))

    out["comments_disabled"] = df["comments_disabled"].astype(int)
    out["ratings_disabled"] = df["ratings_disabled"].astype(int)
    out["category_id"] = df["category_id"].astype(int)
    out["country"] = df["country"].astype(str)
    return out


def add_channel_prior(df: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """For each video, count its channel's earlier trending appearances.

    Earlier = first_trending_dt < this video's publish_dt. This is leak-free
    because it only uses public timeline information available before the
    current video was published.
    """
    work = df[["channel_title", "publish_dt", "first_trending_dt"]].copy()
    work["pub_ts"] = work["publish_dt"].astype("int64") // 10**9
    work["ftrend_ts"] = work["first_trending_dt"].astype("int64") // 10**9
    out = base.copy()
    counts = []
    for ch, grp in work.groupby("channel_title"):
        ftrends = grp["ftrend_ts"].sort_values().to_numpy()
        for idx, pub_ts in zip(grp.index, grp["pub_ts"]):
            counts.append((idx, int(np.searchsorted(ftrends, pub_ts, side="left"))))
    counts.sort(key=lambda x: x[0])
    prior = np.zeros(len(out), dtype=int)
    for idx, cnt in counts:
        prior[work.index.get_loc(idx)] = cnt
    out["channel_prior"] = prior
    return out


def engagement_features(df: pd.DataFrame) -> pd.DataFrame:
    """First-trending-day engagement (signal of early traction). Excluded
    from the 'minimal' feature set to test true pre-publication prediction.
    """
    out = pd.DataFrame(index=df.index)
    fv = df["first_day_views"].clip(lower=0).fillna(0)
    fl = df["first_day_likes"].clip(lower=0).fillna(0)
    fc = df["first_day_comments"].clip(lower=0).fillna(0)
    fd = df["first_day_dislikes"].clip(lower=0).fillna(0)
    out["log_fd_views"] = np.log1p(fv)
    out["log_fd_likes"] = np.log1p(fl)
    out["log_fd_comments"] = np.log1p(fc)
    out["log_fd_dislikes"] = np.log1p(fd)
    out["fd_like_ratio"] = fl / fv.replace(0, 1)
    out["fd_comment_ratio"] = fc / fv.replace(0, 1)
    out["fd_dislike_ratio"] = fd / fv.replace(0, 1)
    return out


# Column groupings for ColumnTransformer
NUMERIC_BASE = [
    "publish_hour", "publish_dow", "publish_month", "publish_year",
    "title_len", "title_words", "title_caps_ratio", "title_has_number",
    "title_has_emoji", "title_excl_count", "title_q_count",
    "tag_count", "tag_chars",
    "desc_len", "desc_words", "desc_url_count",
    "comments_disabled", "ratings_disabled",
    "channel_prior",
]
CATEGORICAL = ["category_id", "country"]
ENGAGEMENT = [
    "log_fd_views", "log_fd_likes", "log_fd_comments", "log_fd_dislikes",
    "fd_like_ratio", "fd_comment_ratio", "fd_dislike_ratio",
]


def make_feature_frame(df: pd.DataFrame, include_engagement: bool) -> pd.DataFrame:
    base = base_features(df)
    base = add_channel_prior(df, base)
    if include_engagement:
        base = pd.concat([base, engagement_features(df)], axis=1)
    return base


def fit_text_vectorizers(df: pd.DataFrame, train_idx):
    """Fit TF-IDF vectorizers on the training subset only (leak-free)."""
    title_v = TfidfVectorizer(max_features=C.TFIDF_TITLE_MAX, ngram_range=(1, 2),
                               lowercase=True, stop_words="english", min_df=5)
    tags_v = TfidfVectorizer(max_features=C.TFIDF_TAGS_MAX, ngram_range=(1, 1),
                              lowercase=True, token_pattern=r"[^|]+", min_df=5)
    desc_v = TfidfVectorizer(max_features=C.TFIDF_DESC_MAX, ngram_range=(1, 1),
                              lowercase=True, stop_words="english", min_df=10)
    title_v.fit(df.loc[train_idx, "title"].fillna("").astype(str))
    tags_v.fit(df.loc[train_idx, "tags"].fillna("").astype(str))
    desc_v.fit(df.loc[train_idx, "description"].fillna("").str.slice(0, 500).astype(str))
    return title_v, tags_v, desc_v


def transform_text(df: pd.DataFrame, title_v, tags_v, desc_v):
    Xt = title_v.transform(df["title"].fillna("").astype(str))
    Xg = tags_v.transform(df["tags"].fillna("").astype(str))
    Xd = desc_v.transform(df["description"].fillna("").str.slice(0, 500).astype(str))
    return sparse.hstack([Xt, Xg, Xd]).tocsr()


def fit_struct_pipeline(feat_df: pd.DataFrame, train_idx):
    """Fit OneHot + StandardScaler on training subset; returns transformers and
    a dense-ready transform function."""
    num_cols = [c for c in feat_df.columns if c not in CATEGORICAL]
    cat_cols = [c for c in CATEGORICAL if c in feat_df.columns]
    scaler = StandardScaler()
    scaler.fit(feat_df.loc[train_idx, num_cols].astype(float).values)
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    ohe.fit(feat_df.loc[train_idx, cat_cols])
    return scaler, ohe, num_cols, cat_cols


def transform_struct(feat_df: pd.DataFrame, scaler, ohe, num_cols, cat_cols):
    Xn = scaler.transform(feat_df[num_cols].astype(float).values)
    Xc = ohe.transform(feat_df[cat_cols])
    return sparse.hstack([sparse.csr_matrix(Xn), Xc]).tocsr()


def feature_set_names(scaler_num_cols, ohe_categories, include_text=False,
                       title_v=None, tags_v=None, desc_v=None):
    names = list(scaler_num_cols)
    for col, cats in zip(CATEGORICAL, ohe_categories):
        names.extend([f"{col}={v}" for v in cats])
    if include_text:
        names.extend([f"title:{w}" for w in title_v.get_feature_names_out()])
        names.extend([f"tag:{w}" for w in tags_v.get_feature_names_out()])
        names.extend([f"desc:{w}" for w in desc_v.get_feature_names_out()])
    return names
