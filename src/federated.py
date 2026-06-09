from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .data_loader import DataRepository, DeviceSplits
from .evaluation import attach_confusion_matrix, compute_metrics
from .model import ModelState, SoftmaxRegressor
from .security import AuditChain, ClientSecurityRecord, compute_trust_score, cosine_similarity, zero_trust_admission


class ExperimentRunner:
    def __init__(self, config: dict, repo: DataRepository) -> None:
        self.config = config
        self.repo = repo
        self.model_cfg = config["model"]
        self.seed = config["random_seed"]

    def run_all(self) -> dict:
        results = {"tasks": {}, "summary": {}}
        for task_name, task_cfg in self.config["tasks"].items():
            if not task_cfg["enabled"]:
                continue
            task_output = self.run_task(task_name)
            results["tasks"][task_name] = task_output
            results["summary"][task_name] = task_output["comparison_table"].to_dict(orient="records")
        return results

    def run_task(self, task_name: str) -> dict:
        splits = self.repo.build_device_splits(task_name)
        mean, std = self.repo.pooled_scaler(splits)
        class_names = self.repo.class_names(task_name)
        n_classes = len(class_names)

        centralized = self.run_centralized(task_name, splits, mean, std, n_classes)
        local_rows = self.run_local_only(task_name, splits, mean, std, n_classes)
        cross_rows = self.run_cross_device(task_name, splits, mean, std, n_classes)
        fedavg_result = self.run_federated(task_name, splits, mean, std, n_classes, mode="fedavg")
        trustfed_result = self.run_federated(task_name, splits, mean, std, n_classes, mode="trust_fed")

        comparison_rows = [
            {"method": "centralized", **centralized["metrics"]},
            {"method": "fedavg", **fedavg_result["metrics"]},
            {"method": "trust_fed", **trustfed_result["metrics"]},
        ]
        for row in local_rows:
            comparison_rows.append({"method": row["scenario"], **row["metrics"]})
        for row in cross_rows:
            comparison_rows.append({"method": row["scenario"], **row["metrics"]})

        return {
            "class_names": class_names,
            "centralized": centralized,
            "local_rows": local_rows,
            "cross_device_rows": cross_rows,
            "fedavg": fedavg_result,
            "trust_fed": trustfed_result,
            "federated_rounds": fedavg_result["rounds"] + trustfed_result["rounds"],
            "comparison_table": pd.DataFrame(comparison_rows),
        }

    def _task_data(self, frame: pd.DataFrame, task_name: str, mean: np.ndarray, std: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = self.repo.transform_features(frame, mean, std)
        y = self.repo.encode_labels(frame, task_name)
        return x, y

    def _evaluate_model(self, model: SoftmaxRegressor, frame: pd.DataFrame, task_name: str, mean: np.ndarray, std: np.ndarray, n_classes: int) -> dict:
        x, y = self._task_data(frame, task_name, mean, std)
        predictions = model.predict(x)
        metrics = compute_metrics(y, predictions, task_name)
        confusion = attach_confusion_matrix(y, predictions, n_classes)
        return {"metrics": metrics, "predictions": predictions, "truth": y, "confusion_matrix": confusion}

    def run_centralized(self, task_name: str, splits: Dict[str, DeviceSplits], mean: np.ndarray, std: np.ndarray, n_classes: int) -> dict:
        train_df = pd.concat([s.train for s in splits.values()], ignore_index=True)
        test_df = pd.concat([s.test for s in splits.values()], ignore_index=True)
        x_train, y_train = self._task_data(train_df, task_name, mean, std)
        model = SoftmaxRegressor(len(self.repo.feature_columns), n_classes, seed=self.seed)
        model.fit(
            x_train,
            y_train,
            epochs=self.model_cfg["centralized_epochs"],
            learning_rate=self.model_cfg["learning_rate"],
            batch_size=self.model_cfg["batch_size"],
            l2=self.model_cfg["l2"],
            seed=self.seed,
        )
        result = self._evaluate_model(model, test_df, task_name, mean, std, n_classes)
        if self.config["export"]["write_models"]:
            model_path = Path(self.config["paths"]["models_dir"]) / f"centralized_{task_name}.npz"
            np.savez(model_path, weights=model.weights, bias=model.bias)
        return result

    def run_local_only(self, task_name: str, splits: Dict[str, DeviceSplits], mean: np.ndarray, std: np.ndarray, n_classes: int) -> List[dict]:
        rows = []
        for device, device_splits in splits.items():
            x_train, y_train = self._task_data(device_splits.train, task_name, mean, std)
            model = SoftmaxRegressor(len(self.repo.feature_columns), n_classes, seed=self.seed)
            model.fit(
                x_train,
                y_train,
                epochs=self.model_cfg["local_epochs"],
                learning_rate=self.model_cfg["learning_rate"],
                batch_size=self.model_cfg["batch_size"],
                l2=self.model_cfg["l2"],
                seed=self.seed,
            )
            evaluation = self._evaluate_model(model, device_splits.test, task_name, mean, std, n_classes)
            rows.append({"scenario": f"local_only_{device}", "device": device, **evaluation})
        return rows

    def run_cross_device(self, task_name: str, splits: Dict[str, DeviceSplits], mean: np.ndarray, std: np.ndarray, n_classes: int) -> List[dict]:
        devices = list(splits.keys())
        rows = []
        for source in devices:
            target = [d for d in devices if d != source][0]
            x_train, y_train = self._task_data(splits[source].train, task_name, mean, std)
            model = SoftmaxRegressor(len(self.repo.feature_columns), n_classes, seed=self.seed)
            model.fit(
                x_train,
                y_train,
                epochs=self.model_cfg["local_epochs"],
                learning_rate=self.model_cfg["learning_rate"],
                batch_size=self.model_cfg["batch_size"],
                l2=self.model_cfg["l2"],
                seed=self.seed,
            )
            evaluation = self._evaluate_model(model, splits[target].test, task_name, mean, std, n_classes)
            rows.append({
                "scenario": f"cross_device_{source}_to_{target}",
                "source_device": source,
                "target_device": target,
                **evaluation,
            })
        return rows

    def run_federated(
        self,
        task_name: str,
        splits: Dict[str, DeviceSplits],
        mean: np.ndarray,
        std: np.ndarray,
        n_classes: int,
        mode: str,
    ) -> dict:
        rounds = []
        global_model = SoftmaxRegressor(len(self.repo.feature_columns), n_classes, seed=self.seed)
        audit_path = Path(self.config["paths"]["audit_dir"]) / f"audit_{mode}_{task_name}.jsonl"
        audit_chain = AuditChain(audit_path)

        for round_idx in range(1, self.model_cfg["federated_rounds"] + 1):
            global_state = global_model.get_state()
            client_updates = []
            for offset, (device, device_splits) in enumerate(splits.items()):
                local_model = global_model.copy()
                x_train, y_train = self._task_data(device_splits.train, task_name, mean, std)
                x_val, y_val = self._task_data(device_splits.val, task_name, mean, std)
                local_model.fit(
                    x_train,
                    y_train,
                    epochs=self.model_cfg["federated_local_epochs"],
                    learning_rate=self.model_cfg["learning_rate"],
                    batch_size=self.model_cfg["batch_size"],
                    l2=self.model_cfg["l2"],
                    seed=self.seed + round_idx + offset,
                )
                delta = local_model.flattened_delta(global_state)
                val_loss = local_model.cross_entropy(x_val, y_val)
                client_updates.append({
                    "device": device,
                    "state": local_model.get_state(),
                    "train_samples": len(x_train),
                    "val_loss": val_loss,
                    "delta": delta,
                    "delta_norm": float(np.linalg.norm(delta)),
                })

            mean_delta = np.mean([item["delta"] for item in client_updates], axis=0)
            security_rows = []
            aggregation_states = []
            aggregation_weights = []

            for item in client_updates:
                cosine_to_mean = cosine_similarity(item["delta"], mean_delta)
                trust_score = compute_trust_score(item["val_loss"], item["delta_norm"], cosine_to_mean)
                admitted, reason = zero_trust_admission(
                    train_samples=item["train_samples"],
                    trust_score=trust_score,
                    delta_norm=item["delta_norm"],
                    security_cfg=self.config["security"],
                )
                security_record = ClientSecurityRecord(
                    device=item["device"],
                    train_samples=item["train_samples"],
                    val_loss=float(item["val_loss"]),
                    delta_norm=float(item["delta_norm"]),
                    cosine_to_mean=float(cosine_to_mean),
                    trust_score=float(trust_score),
                    admitted=bool(admitted),
                    rejection_reason=reason,
                )
                security_rows.append(security_record)

                if admitted:
                    if mode == "fedavg":
                        weight = float(item["train_samples"])
                    else:
                        weight = float(item["train_samples"] * max(trust_score, 1e-6))
                    aggregation_states.append(item["state"])
                    aggregation_weights.append(weight)

            if not aggregation_states:
                # fallback: keep previous global state if all clients are rejected
                aggregation_states = [global_state]
                aggregation_weights = [1.0]

            normalized_weights = np.array(aggregation_weights, dtype=np.float64)
            normalized_weights = normalized_weights / normalized_weights.sum()
            global_model.weights = sum(weight * state.weights for weight, state in zip(normalized_weights, aggregation_states))
            global_model.bias = sum(weight * state.bias for weight, state in zip(normalized_weights, aggregation_states))

            test_frame = pd.concat([device_splits.test for device_splits in splits.values()], ignore_index=True)
            evaluation = self._evaluate_model(global_model, test_frame, task_name, mean, std, n_classes)
            round_payload = {
                "round": round_idx,
                "task": task_name,
                "mode": mode,
                "metrics": evaluation["metrics"],
                "clients": [asdict(record) for record in security_rows],
            }
            audit_chain.append(round_payload)
            rounds.append({**round_payload, "confusion_matrix": evaluation["confusion_matrix"].tolist()})

        final_metrics = rounds[-1]["metrics"]
        final_confusion = np.array(rounds[-1]["confusion_matrix"], dtype=int)
        if self.config["export"]["write_models"]:
            model_path = Path(self.config["paths"]["models_dir"]) / f"{mode}_{task_name}.npz"
            np.savez(model_path, weights=global_model.weights, bias=global_model.bias)
        return {"metrics": final_metrics, "rounds": rounds, "confusion_matrix": final_confusion}
