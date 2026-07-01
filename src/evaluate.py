"""Evaluation utilities: metrics + curves."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve,
)


@dataclass
class Result:
    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    cost: float  # cost-based score: FN penalised 5x heavier than FP
    tn: int
    fp: int
    fn: int
    tp: int

    def to_dict(self):
        return asdict(self)


def evaluate(name: str, y_true, y_pred, y_score, fn_cost: float = 5.0,
             fp_cost: float = 1.0) -> Result:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    cost = fn * fn_cost + fp * fp_cost
    return Result(
        name=name,
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred, zero_division=0),
        recall=recall_score(y_true, y_pred, zero_division=0),
        f1=f1_score(y_true, y_pred, zero_division=0),
        roc_auc=roc_auc_score(y_true, y_score) if len(np.unique(y_true)) > 1 else float("nan"),
        pr_auc=average_precision_score(y_true, y_score) if len(np.unique(y_true)) > 1 else float("nan"),
        cost=float(cost),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
    )


def get_curves(y_true, y_score):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    prec, rec, _ = precision_recall_curve(y_true, y_score)
    return {"fpr": fpr.tolist(), "tpr": tpr.tolist(),
            "precision": prec.tolist(), "recall": rec.tolist()}
