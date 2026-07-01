"""Viral target definition.

A video is labelled `viral` (1) if its `max_views` reaches the top
(100 - VIRAL_PERCENTILE)% of its (country, category) cohort. This is the
operationalisation called out in section 6.2 of the proposal:

    "binary target ... whether the number of views ... is above the 90th
     percentile of the number of views in its respective category of content."
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import config as C


def make_target(df: pd.DataFrame, percentile: int = C.VIRAL_PERCENTILE) -> pd.Series:
    grp = df.groupby(["country", "category_id"])["max_views"]
    threshold = grp.transform(lambda s: np.percentile(s, percentile))
    y = (df["max_views"] >= threshold).astype(int)
    y.name = "viral"
    return y


def class_counts(y: pd.Series) -> dict:
    vc = y.value_counts().to_dict()
    return {"viral": int(vc.get(1, 0)), "non_viral": int(vc.get(0, 0)),
            "viral_rate": float(vc.get(1, 0) / max(len(y), 1))}
