from __future__ import annotations

import json
from pathlib import Path


def build_runtime_config() -> dict:
    project_root = Path(__file__).resolve().parent
    raw_dir = project_root / "data" / "raw"
    output_root = project_root / "outputs"

    config = {
        "project_name": "NBaIoT_FL_2Device_Pilot",
        "random_seed": 42,
        "paths": {
            "project_root": str(project_root),
            "raw_data_dir": str(raw_dir),
            "output_root": str(output_root),
            "tables_dir": str(output_root / "tables"),
            "figures_dir": str(output_root / "figures"),
            "audit_dir": str(output_root / "audit"),
            "models_dir": str(output_root / "models"),
            "logs_dir": str(output_root / "logs"),
        },
        "devices": [
            "Danmini_Doorbell",
            "PT_737E_Security_Camera",
        ],
        "tasks": {
            "binary": {"enabled": True, "class_names": ["benign", "malicious"]},
            "multiclass": {
                "enabled": True,
                "class_names": [
                    "benign",
                    "gafgyt_scan",
                    "gafgyt_tcp",
                    "gafgyt_udp",
                    "mirai_ack",
                    "mirai_syn",
                    "mirai_udp",
                ],
            },
        },
        "split": {"train": 0.60, "val": 0.20, "test": 0.20},
        "model": {
            "learning_rate": 0.05,
            "batch_size": 128,
            "l2": 1e-4,
            "centralized_epochs": 80,
            "local_epochs": 80,
            "federated_rounds": 8,
            "federated_local_epochs": 2,
        },
        "security": {
            "min_client_train_samples": 128,
            "min_trust_score": 0.05,
            "max_delta_norm": 500.0,
        },
        "export": {
            "write_models": True,
            "write_figures": True,
            "write_excel": True,
        },
    }
    return config


def validate_raw_files(raw_dir: Path) -> list[str]:
    files = sorted(p.name for p in raw_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")
    return files


def main() -> None:
    config = build_runtime_config()
    raw_dir = Path(config["paths"]["raw_data_dir"])
    files = validate_raw_files(raw_dir)

    for key, path_str in config["paths"].items():
        path = Path(path_str)
        if key.endswith("_dir") or key == "output_root":
            path.mkdir(parents=True, exist_ok=True)

    config["detected_files"] = files
    runtime_path = Path(config["paths"]["output_root"]) / "runtime_config.json"
    runtime_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Runtime configuration saved to: {runtime_path}")
    print(f"Detected {len(files)} CSV files.")


if __name__ == "__main__":
    main()
