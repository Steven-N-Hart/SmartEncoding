"""The task metrics (main text, Table 1) and the Youden threshold.

- A binary task: the AUROC of the score of class 1.
- T5 (PAM50): the macro AUROC, the mean of the one-against-the-rest AUROCs of the classes.

`frame_metric` takes the rows of the prediction store (one patient each) with `y_true`
and the `score_<class>` columns, and skips the rows without a label.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def auroc(y, score) -> float:
    y, score = np.asarray(y, dtype=int), np.asarray(score, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def macro_auroc(y, scores: np.ndarray) -> float:
    """y: the class index of each row; scores: one column for each class."""
    y = np.asarray(y, dtype=int)
    values = [auroc(y == c, scores[:, c]) for c in range(scores.shape[1])]
    return float(np.mean(values))


def youden_threshold(y, score) -> float:
    """The threshold t that maximizes sensitivity + specificity - 1 for the rule score >= t;
    ties go to the highest t."""
    y, score = np.asarray(y, dtype=int), np.asarray(score, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan")
    fpr, tpr, thresholds = roc_curve(y, score, drop_intermediate=False)
    keep = np.isfinite(thresholds)
    j = (tpr - fpr)[keep]
    return float(thresholds[keep][int(np.argmax(j))])


def score_columns(frame: pd.DataFrame, classes) -> list[str]:
    return [f"score_{c}" for c in classes]


def frame_metric(frame: pd.DataFrame, classes) -> float:
    """The task metric of the labelled rows of a prediction table."""
    labelled = frame[frame["y_true"].notna()]
    cls = [str(c) for c in classes]
    y = labelled["y_true"].astype(str).map({c: i for i, c in enumerate(cls)}).to_numpy()
    scores = labelled[score_columns(labelled, classes)].to_numpy(dtype=float)
    if len(cls) == 2:
        return auroc(y, scores[:, 1])
    return macro_auroc(y, scores)
