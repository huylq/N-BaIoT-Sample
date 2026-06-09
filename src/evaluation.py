from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, task_name: str) -> dict:
    average = "binary" if task_name == "binary" else "macro"
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=average, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=average, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
    }


def confusion_matrix_table(confusion: np.ndarray, class_names: list[str]) -> pd.DataFrame:
    return pd.DataFrame(confusion, index=class_names, columns=class_names)


def dataset_profile_tables(master_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    by_device = master_df.groupby("device").size().reset_index(name="samples")
    by_label = master_df.groupby("label").size().reset_index(name="samples")
    by_device_label = master_df.groupby(["device", "label"]).size().reset_index(name="samples")
    missing = pd.DataFrame({
        "column": master_df.columns,
        "missing_values": [int(master_df[c].isna().sum()) for c in master_df.columns],
    })
    return {
        "device_distribution": by_device,
        "label_distribution": by_label,
        "device_label_distribution": by_device_label,
        "missing_values": missing,
    }


def attach_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_count: int) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(class_count)))
