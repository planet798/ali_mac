"""Smoke-test Phase 3 CUDA training, prediction export, and calibration on train-19."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.prepare_encoded_shards import prepare_shards
from src.data.encoder import FeatureEncoder
from src.training.trainer import peak_memory

BATCHES = 3
RSS_LIMIT = 4096
VRAM_LIMIT = 2048
MODELS = {
    "GatedMoAE": ["--weight-mode", "aux_clip"],
    "ImprovedMoAE": ["--empty-history-gate", "--use-seq-pos-emb", "--dcn-layers", "2", "--use-field-senet"],
}


def _run(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Phase 3 smoke requires CUDA")
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, GPU {torch.cuda.get_device_name()}", flush=True)
    config = yaml.safe_load((ROOT / "configs/phase2_local_smoke.yaml").read_text(encoding="utf-8"))
    rows = config["batch_size"] * BATCHES
    raw = ROOT / "data/train/train-19.parquet"
    with TemporaryDirectory(prefix="mac_phase3_") as temp:
        directory = Path(temp)
        encoded = directory / "encoded"
        metadata = prepare_shards([raw], encoded, FeatureEncoder(**config["encoder"]), max_rows=2 * rows)
        rss = peak_memory(torch.device("cpu"))["peak_rss_mib"]
        if metadata["shards"][0]["num_rows"] != 2 * rows or rss >= RSS_LIMIT:
            raise RuntimeError("The encode step missed its row count or RSS budget")
        print(f"Encoded {2 * rows:,} real train-19 rows | peak RSS {rss:.2f} MiB", flush=True)
        print(f"Train rows 0-{rows - 1:,} | validation rows {rows:,}-{2 * rows - 1:,} ({BATCHES} batches each)", flush=True)
        config.update(
            encoded_dir=str(encoded), max_train_batches=BATCHES, val_skip_batches=BATCHES,
            max_val_batches=BATCHES, amp=True, aux_views=["first", "mta", "linear", "cartesian9"],
            lr_schedule="cosine", save_val_preds=True, save_ckpt=False,
        )
        config_path = directory / "config.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        results_dir = directory / "results"
        prediction_paths = []
        for name, flags in MODELS.items():
            print(f"\n{name}", flush=True)
            _run("scripts/train.py", "--config", config_path, "--results-dir", results_dir,
                 "--model", name, "--run-name", name, *flags)
            experiment = results_dir / "experiments" / name
            metrics = json.loads((experiment / "metrics.json").read_text(encoding="utf-8"))
            if (
                metrics["train"]["steps"] != BATCHES or metrics["train"]["num_samples"] != rows
                or any(view["num_samples"] != rows for view in metrics["validation"].values())
                or metrics["peak_rss_mib"] >= RSS_LIMIT or not 0 < metrics["peak_gpu_reserved_mib"] < VRAM_LIMIT
            ):
                raise RuntimeError(f"{name} missed a smoke batch count or memory budget")
            path = experiment / "val_preds.npz"
            with np.load(path, allow_pickle=False) as preds:
                for key, dtype in (("user_group_id", np.int64), ("labels_last", np.int8), ("probs_last", np.float32)):
                    if preds[key].shape != (rows,) or preds[key].dtype != dtype:
                        raise RuntimeError(f"Unexpected prediction export for {name}: {key}")
            prediction_paths.append(path)
            print(f"PASS: {name} batch counts, memory budgets, and validation export", flush=True)

        calibration_path = directory / "calibration.json"
        print("\nCalibration on disjoint validation rows", flush=True)
        _run("scripts/eval_calibration_phase3.py", *prediction_paths, "--output-json", calibration_path)
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        for row in calibration:
            metrics = row["metrics"]
            if (
                row["fit_rows"] != rows // 5 or row["eval_rows"] != rows - rows // 5
                or set(metrics) != {"Raw", "LogitBias", "Platt", "Isotonic"}
                or any(value is None for scores in metrics.values() for value in scores.values())
                or any(abs(metrics[name]["gauc"] - metrics["Raw"]["gauc"]) >= 1e-12 for name in ("LogitBias", "Platt"))
            ):
                raise RuntimeError(f"Calibration output failed smoke checks: {row}")
        if len(calibration) != len(MODELS):
            raise RuntimeError("Calibration did not return both model results")
    print("PASS: calibration checks passed and temporary smoke files were removed.", flush=True)


if __name__ == "__main__":
    main()
