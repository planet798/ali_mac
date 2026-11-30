"""Benchmark real train-19 reads and smoke-test all six PyMAL models on CUDA."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.prepare_encoded_shards import prepare_shards
from src.data.dataset import MACStreamingDataset
from src.data.encoded_dataset import MACEncodedDataset
from src.data.encoder import FeatureEncoder
from src.models import MODEL_REGISTRY
from src.training.trainer import peak_memory

BATCHES_PER_SPLIT = 5
RAM_BUDGET_MIB = 4096
GPU_BUDGET_MIB = 2048


def benchmark(name, dataset, expected_rows):
    started = perf_counter()
    rows = sum(batch["user_group_id"].numel() for batch in dataset)
    elapsed = perf_counter() - started
    if rows != expected_rows:
        raise RuntimeError(f"{name} returned {rows:,} rows, expected {expected_rows:,}")
    print(f"{name:<20} {rows / elapsed:>12,.2f} samples/sec ({rows:,} rows, {elapsed:.6f} s)")


def smoke_model(name, config_path, run_name):
    aux_views = [] if name == "BASE" else ["first", "mta", "linear"]
    if name in ("NATAL", "MoAE"):
        aux_views.append("cartesian")
    result = subprocess.run(
        [
            sys.executable, str(ROOT / "scripts/train.py"), "--config", str(config_path),
            "--model", name, "--aux-views", *aux_views, "--run-name", run_name,
        ],
        cwd=ROOT, capture_output=True, text=True,
    )
    if result.returncode:
        raise RuntimeError(f"{name} failed\n{result.stdout}{result.stderr}")
    path = ROOT / "results/experiments" / run_name / "metrics.json"
    metrics = json.loads(path.read_text(encoding="utf-8"))
    batch_size = yaml.safe_load(config_path.read_text(encoding="utf-8"))["batch_size"]
    expected = BATCHES_PER_SPLIT * batch_size
    if (
        metrics["train"]["steps"] != BATCHES_PER_SPLIT
        or metrics["train"]["num_samples"] != expected
        or any(scores["num_samples"] != expected for scores in metrics["validation"].values())
        or metrics["peak_rss_mib"] >= RAM_BUDGET_MIB
        or metrics["peak_gpu_reserved_mib"] >= GPU_BUDGET_MIB
    ):
        raise RuntimeError(f"{name} missed its smoke batch count or memory budget: {metrics}")
    return metrics


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("The Phase 2 smoke test requires CUDA")
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, GPU {torch.cuda.get_device_name()}")
    config = yaml.safe_load((ROOT / "configs/phase2_local_smoke.yaml").read_text(encoding="utf-8"))
    batch_size = config["batch_size"]
    max_batches = BATCHES_PER_SPLIT * 2
    num_rows = max_batches * batch_size
    raw = ROOT / "data/train/train-19.parquet"
    encoder = FeatureEncoder(**config["encoder"])
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="tmp_phase2_smoke_", dir=results_dir) as temp:
        directory = Path(temp)
        metadata = prepare_shards([raw], directory, encoder, max_rows=num_rows)
        if metadata["shards"][0]["num_rows"] != num_rows:
            raise RuntimeError("The real train-19 shard is too short for this smoke")
        encoded = directory / raw.name
        print(f"Encoded size {encoded.stat().st_size:,} bytes")
        print("CPU read benchmark on the same first 20,480 train-19 rows")
        benchmark("MACStreamingDataset", MACStreamingDataset([raw], encoder, batch_size, max_batches), num_rows)
        benchmark("MACEncodedDataset", MACEncodedDataset([encoded], batch_size), num_rows)
        rss = peak_memory(torch.device("cpu"))["peak_rss_mib"]
        print(f"Encode + read benchmark peak RSS {rss:.2f} MiB", flush=True)
        if rss >= RAM_BUDGET_MIB:
            raise RuntimeError("Encoding or read benchmark exceeded the RSS budget")

        config["encoded_dir"] = str(directory)
        config_path = directory / "smoke.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        print(f"Train and validation use disjoint {BATCHES_PER_SPLIT}-batch slices ({BATCHES_PER_SPLIT * batch_size:,} rows each)")
        print("Per-model CUDA peaks show PyTorch allocated/reserved MiB")
        print(
            f"{'Model':<11} {'Params':>10} {'TrainLoss':>10} {'Val AUC':>9} {'Val GAUC':>9}"
            f" {'Val LL':>9} {'Val PCOC':>9} {'Val QECE':>9} {'GPU MiB':>16} {'RSS MiB':>9} {'Samples/s':>11}",
            flush=True,
        )
        for name in MODEL_REGISTRY:
            metrics = smoke_model(name, config_path, f"{directory.name.removeprefix('tmp_')}_{name}")
            train, val = metrics["train"], metrics["validation"]["last"]
            gpu = f"{metrics['peak_gpu_allocated_mib']:.2f}/{metrics['peak_gpu_reserved_mib']:.2f}"
            print(
                f"{name:<11} {metrics['num_parameters']:>10,} {train['loss']:>10.6f} "
                f"{val['auc']:>9.6f} {val['gauc']:>9.6f} {val['logloss']:>9.6f} "
                f"{val['pcoc']:>9.6f} {val['qece']:>9.6f} {gpu:>16} "
                f"{metrics['peak_rss_mib']:>9.2f} {train['samples_per_second']:>11,.2f}",
                flush=True,
            )
    print("PASS: all six models finished and temporary encoded shards were removed.")


if __name__ == "__main__":
    main()
