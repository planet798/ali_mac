"""Run or resume the eight Phase 2B validation experiments in separate processes."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from time import time_ns
from typing import NamedTuple

import yaml

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.phase2b_io import copy_atomic

RESULTS_DIR = ROOT / "results"
COLAB_CONFIG = ROOT / "configs/phase2_slice7d_colab.yaml"
STANDARD_AUX = ("first", "mta", "linear")
CAT_AUX = (*STANDARD_AUX, "cartesian")
PROTOCOL_FIELDS = (
    "seed", "batch_size", "amp", "deterministic", "val_shards", "train_shards", "lr", "hidden_dim",
    "max_train_batches", "max_val_batches", "val_skip_batches", "emb_lr_mult", "warmup_ratio", "device",
)


class Experiment(NamedTuple):
    variant: str
    model: str
    aux_views: tuple[str, ...]
    lamda: float = 0.30

    @property
    def name(self):
        return f"slice7d_last_{self.variant}_s2026"


RUNS = (
    Experiment("BASE", "BASE", ()),
    Experiment("ShareBottom", "ShareBottom", STANDARD_AUX),
    Experiment("MMoE", "MMoE", STANDARD_AUX),
    Experiment("PLE", "PLE", STANDARD_AUX),
    Experiment("NATAL", "NATAL", CAT_AUX),
    Experiment("MoAE", "MoAE", CAT_AUX),
    Experiment("MoAE_noCAT", "MoAE", STANDARD_AUX),
    Experiment("MoAE_woMAL", "MoAE", CAT_AUX, 0.0),
)


def read_completed_metrics(directory, main_view="last"):
    try:
        metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        score = metrics["validation"][main_view]["gauc"]
    except (FileNotFoundError, ValueError, TypeError, KeyError):
        return None
    return metrics if type(score) in (int, float) and 0 <= score <= 1 else None


def protocol_values(config):
    return {key: config.get(key) for key in PROTOCOL_FIELDS} | {
        "encoding.hash_buckets": (config.get("encoding") or {}).get("hash_buckets"),
    }


def _command(args, experiment, run_name):
    config_path = args.config.relative_to(ROOT) if args.config.is_relative_to(ROOT) else args.config
    command = [
        sys.executable, "scripts/train.py", "--config", config_path.as_posix(),
        "--model", experiment.model, "--main-view", "last", "--aux-views", *experiment.aux_views,
        "--lamda", str(experiment.lamda), "--run-name", run_name,
    ]
    if args.results_dir != RESULTS_DIR:
        command.extend(("--results-dir", str(args.results_dir)))
    for key in ("amp", "deterministic", "save_ckpt"):
        value = getattr(args, key)
        if value is not None:
            command.append("--" + ("" if value else "no-") + key.replace("_", "-"))
    for key in ("max_train_batches", "max_val_batches"):
        value = getattr(args, key)
        if value is not None:
            command.extend(("--" + key.replace("_", "-"), str(value)))
    return command


def _expected_settings(command, extra_keys=()):
    from scripts import train
    from src.data.encoder import FeatureEncoder

    parser, options = train.parse_args(command[2:])
    path = ROOT / options.pop("config")
    for key in ("eval_test", "confirm_frozen_test", "official_refit", "results_dir"):
        options.pop(key, None)
    config = train.load_config(path, options, parser)
    if config.get("encoder", {}).get("mode") == "hash":
        config["encoding"] = {"hash_buckets": FeatureEncoder(**config["encoder"]).get_vocab_sizes()}
    for key in ("train_shards", "val_shards"):
        if not config.get(key) or any(Path(name).name.lower() == "test.parquet" for name in config[key]):
            parser.error(f"{key} must contain training-day shards only")
    keys = ("model", "main_view", "aux_views", "lamda", *extra_keys)
    return protocol_values(config) | {key: config[key] for key in keys}


def _check_protocol(directory, expected):
    path = directory / "config.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else None
    if not isinstance(config, dict):
        raise ValueError(f"Completed run has no readable config.yaml: {directory}")
    actual = config | protocol_values(config)
    differences = [key for key, value in expected.items() if actual.get(key) != value]
    if differences:
        raise ValueError(
            f"{directory} has a different protocol ({', '.join(differences)}). "
            "Use the original options or a separate results and sync directory."
        )


def _mirror_run(source, target, main_view, artifacts):
    target.mkdir(parents=True, exist_ok=True)
    complete = read_completed_metrics(target, main_view) is not None
    if not complete:
        copy_atomic(source / "config.yaml", target / "config.yaml")
    for name in artifacts:
        if (source / name).is_file() and (not complete or not (target / name).is_file()):
            copy_atomic(source / name, target / name)
    if not complete:
        copy_atomic(source / "metrics.json", target / "metrics.json")


def _archive_interrupted(directory, results_dir):
    archive = results_dir / "interrupted"
    archive.mkdir(exist_ok=True)
    target = archive / f"{directory.name}_{time_ns()}"
    if directory.resolve().parent != results_dir / "experiments" or target.resolve().parent != archive:
        raise ValueError(f"Interrupted run is outside its managed location: {directory}")
    directory.rename(target)
    print(f"Archived interrupted run at {target}", flush=True)


def _preflight(args):
    args.amp, args.save_ckpt = True, False
    args.max_train_batches = args.max_val_batches = 20
    name = f"slice7d_preflight_MoAE_{time_ns()}"
    command = _command(args, RUNS[5], name)
    expected = _expected_settings(command)
    if args.dry_run:
        _print_command(command)
        return 0
    print("Preflight: MoAE, 20 train + 20 validation batches, AMP on", flush=True)
    result = subprocess.run(command, cwd=ROOT, check=False)
    if result.returncode:
        print(
            "Preflight failed. If CUDA reports an unsupported deterministic kernel, retry with "
            "--no-deterministic and use that flag for every suite invocation.", file=sys.stderr,
        )
        return result.returncode
    metrics = read_completed_metrics(args.results_dir / "experiments" / name)
    expected_rows = 20 * expected["batch_size"]
    if (
        metrics is None or metrics["train"]["steps"] != 20
        or metrics["train"]["num_samples"] != expected_rows
        or metrics["validation"]["last"]["num_samples"] != expected_rows
        or not 0 < metrics["peak_gpu_reserved_mib"] < 15 * 1024
    ):
        raise ValueError("Preflight requires 20 full batches per split and peak reserved VRAM below 15 GiB")
    print(
        f"Preflight passed: {metrics['train']['samples_per_second']:,.2f} samples/sec, "
        f"{metrics['peak_gpu_reserved_mib']:.2f} MiB peak reserved VRAM, "
        f"deterministic={expected['deterministic']}",
        flush=True,
    )
    return 0


def _print_command(command):
    print(subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command), flush=True)


def _run_suite(args):
    plans = {run.name: _command(args, run, run.name) for run in RUNS}
    settings = {name: _expected_settings(command) for name, command in plans.items()}
    return execute_plans(args, plans, settings, artifacts=("model.pt",) if args.sync_ckpt else ())


def execute_plans(args, plans, settings, *, artifacts=()):
    local_root = args.results_dir / "experiments"
    sync_root = args.sync_dir / "experiments" if args.sync_dir else None
    completed = set()
    synced = set()
    for name, expected in settings.items():
        for base, known in ((local_root, completed), (sync_root, synced)):
            if base is not None and (not args.dry_run or args.resume or args.sync_dir):
                if read_completed_metrics(base / name, expected["main_view"]) is not None:
                    _check_protocol(base / name, expected)
                    known.add(name)

    selected = [name for name in plans if args.only is None or name in args.only]
    for index, name in enumerate(selected, start=1):
        prefix = f"[{index}/{len(selected)}]"
        directory = local_root / name
        sync = sync_root / name if sync_root else None
        expected = settings[name]
        main_view = expected["main_view"]
        needs_predictions = expected.get("save_val_preds", False)
        if name in synced or (args.resume and name in completed):
            print(f"{prefix} {name} complete. {'Would skip' if args.dry_run else 'Skipping'} training.", flush=True)
            if not args.dry_run and sync:
                if name in completed:
                    _mirror_run(directory, sync, main_view, artifacts)
                    if artifacts:
                        _mirror_run(sync, directory, main_view, artifacts)
                else:
                    if directory.exists():
                        _archive_interrupted(directory, args.results_dir)
                    _mirror_run(sync, directory, main_view, artifacts)
                if needs_predictions and "val_preds.npz" in artifacts and not (sync / "val_preds.npz").is_file():
                    print(f"{prefix} {name} has no saved predictions to sync", file=sys.stderr, flush=True)
            continue
        if args.dry_run:
            _print_command(plans[name])
            continue
        if directory.exists():
            if not args.resume:
                raise ValueError(f"{directory} already exists. Use --resume or a separate results directory.")
            _archive_interrupted(directory, args.results_dir)

        print(f"{prefix} Starting {name}", flush=True)
        result = subprocess.run(plans[name], cwd=ROOT, check=False)
        if result.returncode:
            print(f"{prefix} {name} failed (exit {result.returncode})", file=sys.stderr, flush=True)
            return result.returncode
        if read_completed_metrics(directory, main_view) is None:
            raise ValueError(f"{name} finished without valid validation metrics")
        _check_protocol(directory, expected)
        if needs_predictions and not (directory / "val_preds.npz").is_file():
            raise ValueError(f"{name} finished without the requested validation predictions")
        if sync:
            _mirror_run(directory, sync, main_view, artifacts)
        print(f"{prefix} Finished {name}" + (f" and synced to {sync}" if sync else ""), flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=COLAB_CONFIG)
    parser.add_argument("--only", nargs="+", choices=[run.name for run in RUNS])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--preflight", action="store_true", help="Check AMP, CUDA compatibility, and VRAM on 20 batches per split")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--sync-dir", type=Path)
    parser.add_argument("--sync-ckpt", action="store_true")
    for flag in ("deterministic", "amp", "save-ckpt"):
        parser.add_argument(f"--{flag}", action=argparse.BooleanOptionalAction)
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-val-batches", type=int)
    args = parser.parse_args(argv)
    args.config = args.config.resolve()
    args.results_dir = args.results_dir.resolve()
    if args.sync_dir:
        args.sync_dir = args.sync_dir.resolve()
        if args.sync_dir == args.results_dir:
            parser.error("--sync-dir must differ from --results-dir")
    try:
        return _preflight(args) if args.preflight else _run_suite(args)
    except (OSError, ValueError) as error:
        print(f"Phase 2B: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
