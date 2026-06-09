from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .utils import l2_norm


@dataclass
class ClientSecurityRecord:
    device: str
    train_samples: int
    val_loss: float
    delta_norm: float
    cosine_to_mean: float
    trust_score: float
    admitted: bool
    rejection_reason: str


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(np.dot(a, b) / denom)


def compute_trust_score(val_loss: float, delta_norm: float, cosine_to_mean: float) -> float:
    loss_term = 1.0 / (1.0 + val_loss)
    similarity_term = max(0.0, (cosine_to_mean + 1.0) / 2.0)
    norm_term = 1.0 / (1.0 + 0.1 * delta_norm)
    return float(loss_term * similarity_term * norm_term)


def zero_trust_admission(
    train_samples: int,
    trust_score: float,
    delta_norm: float,
    security_cfg: dict,
) -> tuple[bool, str]:
    if train_samples < security_cfg["min_client_train_samples"]:
        return False, "insufficient_train_samples"
    if delta_norm > security_cfg["max_delta_norm"]:
        return False, "delta_norm_exceeded"
    if trust_score < security_cfg["min_trust_score"]:
        return False, "trust_below_threshold"
    return True, "accepted"


class AuditChain:
    def __init__(self, output_path: Path) -> None:
        self.output_path = output_path
        self.previous_hash = "GENESIS"
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        if self.output_path.exists():
            self.output_path.unlink()

    def append(self, payload: dict) -> str:
        record = dict(payload)
        record["previous_hash"] = self.previous_hash
        record_json = json.dumps(record, sort_keys=True)
        current_hash = hashlib.sha256(record_json.encode("utf-8")).hexdigest()
        record["current_hash"] = current_hash
        with self.output_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        self.previous_hash = current_hash
        return current_hash
