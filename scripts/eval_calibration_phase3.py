"""Compare raw and calibrated predictions on the held-out tail of train-19."""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.data.schema import LABEL_COLS
from src.eval.calibration import IsotonicCalibrator, LogitBiasCalibrator, PlattCalibrator
from src.eval.metrics import evaluate_predictions

METRICS = {"gauc": "GAUC", "auc": "AUC", "logloss": "LogLoss", "pcoc": "PCOC", "qece": "QECE", "ece": "ECE"}
CALIBRATORS = {"LogitBias": LogitBiasCalibrator, "Platt": PlattCalibrator, "Isotonic": IsotonicCalibrator}


def evaluate_archive(path):
    config_path = path.with_name("config.yaml")
    if config_path.is_file():
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if [Path(name).name for name in config["val_shards"]] != ["train-19.parquet"]:
            raise ValueError(f"{path} must contain ordered train-19 validation predictions")
    results = []
    with np.load(path, allow_pickle=False) as data:
        users = data["user_group_id"]
        split = users.size // 5
        if users.ndim != 1 or not split:
            raise ValueError(f"{path} needs at least five rows in train-19 row order")
        if "probs_last" not in data:
            raise ValueError(f"{path} must contain last-click predictions")
        for view in LABEL_COLS:
            if f"probs_{view}" not in data:
                continue
            labels = data[f"labels_{view}"]
            probs = data[f"probs_{view}"]
            if (
                labels.shape != users.shape or probs.shape != users.shape
                or not np.all((labels[:split] == 0) | (labels[:split] == 1))
                or not np.all((probs[:split] >= 0) & (probs[:split] <= 1))
            ):
                raise ValueError(f"{path} has invalid or misaligned {view} predictions")
            held_out = (users[split:], labels[split:])
            metrics = {"Raw": evaluate_predictions(*held_out, probs[split:])}
            for name, calibrator in CALIBRATORS.items():
                fitted = calibrator().fit(probs[:split], labels[:split])
                metrics[name] = evaluate_predictions(*held_out, fitted.predict(probs[split:]))
            results.append({
                "run_name": path.parent.name, "view": view, "fit_rows": split, "eval_rows": users.size - split,
                "metrics": {
                    method: {key: scores[key] if isfinite(scores[key]) else None for key in METRICS}
                    for method, scores in metrics.items()
                },
            })
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args(argv)
    results = [row for path in args.predictions for row in evaluate_archive(path)]
    for row in results:
        print(f"{row['run_name']} ({row['view']}) | fit {row['fit_rows']:,} | held out {row['eval_rows']:,}")
        print(f"{'Method':<12}" + "".join(f"{label:>12}" for label in METRICS.values()))
        for name, values in row["metrics"].items():
            formatted = [f"{value:.6f}" if value is not None else "—" for value in values.values()]
            print(f"{name:<12}" + "".join(f"{value:>12}" for value in formatted))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
