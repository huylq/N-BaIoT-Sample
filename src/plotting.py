from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save_current(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_class_distribution(master_df: pd.DataFrame, output_path: Path) -> None:
    counts = master_df.groupby(["device", "label"]).size().unstack(fill_value=0)
    counts.plot(kind="bar", figsize=(10, 5))
    plt.title("Class Distribution by Device")
    plt.ylabel("Samples")
    plt.xlabel("Device")
    _save_current(output_path)


def plot_confusion_matrix(confusion: np.ndarray, class_names: list[str], output_path: Path, title: str) -> None:
    plt.figure(figsize=(7, 6))
    plt.imshow(confusion, aspect="auto")
    plt.colorbar()
    plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    plt.yticks(range(len(class_names)), class_names)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    for row in range(confusion.shape[0]):
        for col in range(confusion.shape[1]):
            plt.text(col, row, int(confusion[row, col]), ha="center", va="center")
    _save_current(output_path)


def plot_round_curves(round_rows: list[dict], output_path: Path, title: str) -> None:
    if not round_rows:
        return
    grouped = {}
    for row in round_rows:
        grouped.setdefault(row["mode"], []).append(row)
    plt.figure(figsize=(8, 5))
    for mode, rows in grouped.items():
        rounds = [r["round"] for r in rows]
        f1_values = [r["metrics"]["f1"] for r in rows]
        plt.plot(rounds, f1_values, marker="o", label=mode)
    plt.title(title)
    plt.xlabel("Round")
    plt.ylabel("F1 score")
    plt.legend()
    _save_current(output_path)


def plot_trust_scores(round_rows: list[dict], output_path: Path, title: str) -> None:
    if not round_rows:
        return
    plt.figure(figsize=(8, 5))
    grouped = {}
    for row in round_rows:
        if row["mode"] != "trust_fed":
            continue
        for client in row["clients"]:
            grouped.setdefault(client["device"], {"rounds": [], "trust": []})
            grouped[client["device"]]["rounds"].append(row["round"])
            grouped[client["device"]]["trust"].append(client["trust_score"])
    for device, payload in grouped.items():
        plt.plot(payload["rounds"], payload["trust"], marker="o", label=device)
    plt.title(title)
    plt.xlabel("Round")
    plt.ylabel("Trust score")
    plt.legend()
    _save_current(output_path)


def plot_cross_device_bars(rows: list[dict], output_path: Path, title: str) -> None:
    if not rows:
        return
    scenarios = [row["scenario"] for row in rows]
    scores = [row["metrics"]["f1"] for row in rows]
    plt.figure(figsize=(9, 4))
    plt.bar(scenarios, scores)
    plt.title(title)
    plt.ylabel("F1 score")
    plt.xticks(rotation=25, ha="right")
    _save_current(output_path)
