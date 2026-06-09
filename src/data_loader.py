from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


@dataclass
class DeviceSplits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


class DataRepository:
    def __init__(self, config: dict, master_df: pd.DataFrame) -> None:
        self.config = config
        self.master_df = master_df
        self.feature_columns = [c for c in master_df.columns if c not in ["device", "label", "binary_label", "source_file"]]
        self.multiclass_encoder = LabelEncoder().fit(master_df["label"])

    @classmethod
    def from_config(cls, config: dict) -> "DataRepository":
        raw_dir = Path(config["paths"]["raw_data_dir"])
        frames: List[pd.DataFrame] = []
        for csv_path in sorted(raw_dir.glob("*.csv")):
            device, label = cls._parse_metadata(csv_path.name)
            frame = pd.read_csv(csv_path)
            frame["device"] = device
            frame["label"] = label
            frame["binary_label"] = "benign" if label == "benign" else "malicious"
            frame["source_file"] = csv_path.name
            frames.append(frame)
        if not frames:
            raise FileNotFoundError(f"No CSV files found in {raw_dir}")
        master_df = pd.concat(frames, ignore_index=True)
        return cls(config=config, master_df=master_df)

    @staticmethod
    def _parse_metadata(filename: str) -> tuple[str, str]:
        name = filename.lower()
        device = "Danmini_Doorbell" if name.startswith("danmini_doorbell") else "PT_737E_Security_Camera"
        if "benign" in name:
            label = "benign"
        elif "gafg" in name and "scan" in name:
            label = "gafgyt_scan"
        elif "gafgyt_tcp" in name:
            label = "gafgyt_tcp"
        elif "gafgyt_udp" in name:
            label = "gafgyt_udp"
        elif "mirai_ack" in name:
            label = "mirai_ack"
        elif "mirai_syn" in name:
            label = "mirai_syn"
        elif "mirai_udp" in name:
            label = "mirai_udp"
        else:
            raise ValueError(f"Cannot infer label from filename: {filename}")
        return device, label

    def build_device_splits(self, task_name: str) -> Dict[str, DeviceSplits]:
        split_cfg = self.config["split"]
        test_size = split_cfg["val"] + split_cfg["test"]
        relative_test = split_cfg["test"] / test_size
        result: Dict[str, DeviceSplits] = {}

        for device, device_df in self.master_df.groupby("device"):
            y = self.encode_labels(device_df, task_name)
            train_idx, temp_idx = train_test_split(
                np.arange(len(device_df)),
                test_size=test_size,
                stratify=y,
                random_state=self.config["random_seed"],
            )
            temp_y = y[temp_idx]
            val_idx, test_idx = train_test_split(
                temp_idx,
                test_size=relative_test,
                stratify=temp_y,
                random_state=self.config["random_seed"],
            )
            result[device] = DeviceSplits(
                train=device_df.iloc[train_idx].reset_index(drop=True),
                val=device_df.iloc[val_idx].reset_index(drop=True),
                test=device_df.iloc[test_idx].reset_index(drop=True),
            )
        return result

    def pooled_scaler(self, splits: Dict[str, DeviceSplits]) -> tuple[np.ndarray, np.ndarray]:
        counts, means, variances = [], [], []
        for device_splits in splits.values():
            values = device_splits.train[self.feature_columns].to_numpy(dtype=np.float64)
            counts.append(values.shape[0])
            means.append(values.mean(axis=0))
            variances.append(values.var(axis=0))
        counts_arr = np.array(counts, dtype=np.float64)
        total = counts_arr.sum()
        pooled_mean = sum(count * mean for count, mean in zip(counts_arr, means)) / total
        second_moment = sum(count * (var + mean ** 2) for count, var, mean in zip(counts_arr, variances, means)) / total
        pooled_var = np.maximum(second_moment - pooled_mean ** 2, 1e-8)
        pooled_std = np.sqrt(pooled_var)
        return pooled_mean, pooled_std

    def transform_features(self, frame: pd.DataFrame, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
        values = frame[self.feature_columns].to_numpy(dtype=np.float64)
        return (values - mean) / std

    def encode_labels(self, frame: pd.DataFrame, task_name: str) -> np.ndarray:
        if task_name == "binary":
            return (frame["label"] != "benign").astype(int).to_numpy(dtype=int)
        return self.multiclass_encoder.transform(frame["label"])

    def class_names(self, task_name: str) -> list[str]:
        if task_name == "binary":
            return ["benign", "malicious"]
        return list(self.multiclass_encoder.classes_)
