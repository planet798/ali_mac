"""Train a MAC model on encoded shards or score a locked checkpoint."""

import argparse
import json
from math import isfinite
from pathlib import Path
import re
import sys
from time import perf_counter, time_ns

import torch
from torch.utils.tensorboard import SummaryWriter
import yaml

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.data.encoded_dataset import MACEncodedDataset
from src.data.schema import CAT_VIEW_CLASSES, LABEL_COLS
from src.models import MODEL_REGISTRY, build_model
from src.models.improved import GatedMoAE, ImprovedMoAE, MODEL_DEFAULTS
from src.training.losses import WEIGHT_MODES
from src.training.trainer import LR_SCHEDULES, MALTrainer, evaluate, peak_memory, set_seed

RESULTS_DIR = ROOT / "results"
DEFAULTS = {
    "model": "MoAE", "main_view": "last", "aux_views": [], "hidden_dim": 16,
    "lr": 0.004, "lamda": 0.3, "batch_size": 4096, "seed": 2026, "amp": False,
    "deterministic": True,
    "max_train_batches": None, "max_val_batches": None, "val_skip_batches": 0,
    "run_name": None, "save_ckpt": False, "allow_official_refit": False,
    "emb_lr_mult": 10.0, "warmup_ratio": 0.05, "log_every": 100, "device": "cuda",
    "lr_schedule": "constant", "min_lr_ratio": 0.05, "weight_mode": "none", "save_val_preds": False,
    **MODEL_DEFAULTS,
}
MODEL_KEYS = ("model", "hidden_dim", "main_view", "aux_views")
PHASE3_BOOLEAN_KEYS = ("save_val_preds", *(key for key, value in MODEL_DEFAULTS.items() if type(value) is bool))
AUX_VIEWS = (*LABEL_COLS, *CAT_VIEW_CLASSES)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False, argument_default=argparse.SUPPRESS,
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--model", choices=MODEL_REGISTRY)
    parser.add_argument("--main-view", choices=LABEL_COLS)
    parser.add_argument("--aux-views", nargs="*", choices=AUX_VIEWS)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--lamda", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction)
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-val-batches", type=int)
    parser.add_argument("--run-name")
    parser.add_argument("--results-dir", type=Path, help="Write results outside the default results directory")
    parser.add_argument("--save-ckpt", action=argparse.BooleanOptionalAction)
    parser.add_argument("--lr-schedule", choices=LR_SCHEDULES)
    parser.add_argument("--min-lr-ratio", type=float)
    parser.add_argument("--weight-mode", choices=WEIGHT_MODES)
    parser.add_argument("--dcn-layers", type=int)
    parser.add_argument("--dcn-rank", type=int)
    for key in PHASE3_BOOLEAN_KEYS:
        parser.add_argument("--" + key.replace("_", "-"), action=argparse.BooleanOptionalAction)
    parser.add_argument("--eval-test", action="store_true", default=False)
    parser.add_argument("--confirm-frozen-test", action="store_true", default=False)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--official-refit", action="store_true", default=False)
    args = vars(parser.parse_args(argv))
    if args["eval_test"] != args["confirm_frozen_test"]:
        parser.error("--eval-test and --confirm-frozen-test must be passed together")
    if args["eval_test"] and "checkpoint" not in args:
        parser.error("--eval-test requires --checkpoint from a finished training run")
    if args["official_refit"] and args["eval_test"]:
        parser.error("--official-refit and --eval-test are separate runs")
    if "checkpoint" in args and not args["eval_test"]:
        parser.error("--checkpoint is only used with --eval-test")
    return parser, args


def load_config(path, overrides, parser):
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        parser.error("The config must be a YAML mapping")
    unknown = settings.keys() - DEFAULTS.keys() - {
        "encoded_dir", "encoder", "train_shards", "val_shards", "test_shards",
    }
    if unknown:
        parser.error(f"Unknown config keys: {', '.join(sorted(unknown))}")
    for key in ("deterministic", *PHASE3_BOOLEAN_KEYS):
        if key in settings and type(settings[key]) is not bool:
            parser.error(f"{key} must be a boolean")
    config = DEFAULTS | settings | overrides
    if config["model"] not in MODEL_REGISTRY or config["main_view"] not in LABEL_COLS:
        parser.error("Invalid model or main_view")
    model_cls = MODEL_REGISTRY[config["model"]]
    if model_cls is GatedMoAE and "use_gated_fusion" not in settings and "use_gated_fusion" not in overrides:
        config["use_gated_fusion"] = True
    if not model_cls.supports_aux_views:
        config["aux_views"] = []
    views = config["aux_views"]
    if (
        not isinstance(views, list) or any(view not in AUX_VIEWS for view in views)
        or len(set(views)) != len(views) or config["main_view"] in views
    ):
        parser.error("aux_views must be unique valid views and exclude main_view")
    for key in ("batch_size", "hidden_dim", "log_every", "max_train_batches", "max_val_batches"):
        value = config[key]
        if value is None and key.startswith("max_"):
            continue
        if type(value) is not int or value < 1:
            parser.error(f"{key} must be a positive integer")
    if not isinstance(config.get("encoded_dir"), str) or not config["encoded_dir"]:
        parser.error("encoded_dir is required")
    if config["run_name"] is not None and not re.fullmatch(r"[A-Za-z0-9_-]+", config["run_name"]):
        parser.error("run_name may contain only letters, digits, underscores and hyphens")
    for key, choices in (("lr_schedule", LR_SCHEDULES), ("weight_mode", WEIGHT_MODES)):
        if config[key] not in choices:
            parser.error(f"{key} must be one of {', '.join(choices)}")
    ratio = config["min_lr_ratio"]
    if type(ratio) not in (int, float) or not 0 <= ratio <= 1:
        parser.error("min_lr_ratio must be a number between 0 and 1")
    for key, minimum in (("dcn_layers", 0), ("dcn_rank", 1)):
        if type(config[key]) is not int or config[key] < minimum:
            parser.error(f"{key} must be an integer >= {minimum}")
    if not issubclass(model_cls, ImprovedMoAE) and any(config[key] != value for key, value in MODEL_DEFAULTS.items()):
        parser.error("Phase 3 model flags require ImprovedMoAE or GatedMoAE")
    if config["stop_grad_aux"] and not config["use_gated_fusion"]:
        parser.error("stop_grad_aux requires gated fusion")
    if config["save_val_preds"] and "last" not in (config["main_view"], *views):
        parser.error("save_val_preds requires a last-click tower")
    return config


def _shard_paths(config, key):
    directory = Path(config["encoded_dir"])
    return [(directory / name).resolve() for name in config.get(key, [])]


def _encoding(paths, *, frozen=False):
    """Check split provenance and read the compact metadata, once per directory."""
    if not paths:
        raise ValueError("The requested split has no encoded shards")
    manifests = {}
    encoding = None
    for path in paths:
        if path.parent not in manifests:
            with (path.parent / "metadata.json").open(encoding="utf-8") as file:
                manifests[path.parent] = json.load(file)
        manifest = manifests[path.parent]
        shard = next((item for item in manifest["shards"] if item["file"] == path.name), None)
        if shard is None:
            raise ValueError(f"{path} is missing from its encoding manifest")
        is_test = "test.parquet" in {path.name.lower(), Path(shard["source_file"]).name.lower()}
        if is_test != frozen:
            raise ValueError(f"{path} is in the wrong split for this run")
        current = {key: manifest[key] for key in ("mode", "vocab_sizes")}
        if current["mode"] == "hash":
            current["hash_buckets"] = manifest["hash_buckets"]
        if encoding is not None and current != encoding:
            raise ValueError("All shards must use the same encoding")
        encoding = current
    return encoding


def _training_data(config, refit):
    train_paths = sorted(_shard_paths(config, "train_shards"), key=lambda path: path.name)
    val_paths = _shard_paths(config, "val_shards")
    if not train_paths or not val_paths:
        raise ValueError("Both training and validation shards are required")
    if refit and config["max_train_batches"] is not None:
        raise ValueError("Official refit uses every training and validation batch")
    encoding = _encoding(train_paths + val_paths)
    if set(train_paths) & set(val_paths):
        if (
            refit or train_paths != val_paths or config["max_train_batches"] is None
            or config["max_train_batches"] > config["val_skip_batches"]
        ):
            raise ValueError("Training and validation must use disjoint shards or disjoint smoke batches")
    if refit:
        train_paths = sorted(train_paths + val_paths, key=lambda path: path.name)
    train = MACEncodedDataset(train_paths, config["batch_size"], config["max_train_batches"])
    val = None if refit else MACEncodedDataset(
        val_paths, config["batch_size"], config["max_val_batches"],
        skip_batches=config["val_skip_batches"],
    )
    if not len(train) or (val is not None and not len(val)):
        raise ValueError("Training and validation splits must contain rows")
    return train, val, encoding


def run(config, *, official_refit=False, checkpoint_path=None, results_dir=None):
    started = perf_counter()
    results_dir = RESULTS_DIR if results_dir is None else results_dir
    if official_refit and not config["allow_official_refit"]:
        raise ValueError("Official refit is enabled only in the full-cloud configuration")
    if checkpoint_path is not None:
        test_paths = _shard_paths(config, "test_shards")
        encoding = _encoding(test_paths, frozen=True)
        test = MACEncodedDataset(test_paths, config["batch_size"])
        if not len(test):
            raise ValueError("The frozen test split must contain rows")
    else:
        train, val, encoding = _training_data(config, official_refit)

    device = torch.device(config["device"])
    if config["amp"] and device.type != "cuda":
        raise ValueError("AMP requires a CUDA device")
    set_seed(config["seed"], deterministic=config["deterministic"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model_keys = (*MODEL_KEYS, *MODEL_DEFAULTS) if issubclass(MODEL_REGISTRY[config["model"]], ImprovedMoAE) else MODEL_KEYS
    model_config = {key: config[key] for key in model_keys}
    model_args = {key: value for key, value in model_config.items() if key != "model"}
    with torch.device(device):
        model = build_model(config["model"], encoding["vocab_sizes"], **model_args)
    checkpoint_info = {"model_config": model_config, "encoding": encoding}
    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if any(checkpoint[key] != value for key, value in checkpoint_info.items()):
            raise ValueError("The checkpoint must match the model settings and test encoding")
        model.load_state_dict(checkpoint["state_dict"])

    run_name = config["run_name"] or f"{config['model']}_{config['main_view']}_{time_ns()}"
    experiment_dir = results_dir / "experiments" / run_name
    experiment_dir.mkdir(parents=True, exist_ok=False)
    run_config = config | {
        "model_config": model_config,
        "run_name": run_name, "encoding": encoding, "official_refit": official_refit,
        "checkpoint": str(checkpoint_path) if checkpoint_path is not None else None,
    }
    (experiment_dir / "config.yaml").write_text(yaml.safe_dump(run_config), encoding="utf-8")
    metrics = {"num_parameters": sum(parameter.numel() for parameter in model.parameters())}
    with SummaryWriter(results_dir / "runs" / run_name) as writer:
        if checkpoint_path is not None:
            eval_split, eval_data = "test", test
        else:
            trainer = MALTrainer(
                model, device, writer, **{
                    key: config[key]
                    for key in (
                        "lr", "lamda", "amp", "emb_lr_mult", "warmup_ratio", "log_every",
                        "lr_schedule", "min_lr_ratio", "weight_mode",
                    )
                },
            )
            metrics["train"] = trainer.train(train)
            eval_split, eval_data = "validation", val
        if eval_data is not None:
            eval_started = perf_counter()
            predictions_path = experiment_dir / "val_preds.npz" if (
                config["save_val_preds"] and eval_split == "validation"
            ) else None
            metrics[eval_split] = evaluate(model, eval_data, device, config["amp"], predictions_path=predictions_path)
            metrics[f"{eval_split}_seconds"] = perf_counter() - eval_started
            for view, scores in metrics[eval_split].items():
                for name, value in scores.items():
                    if isfinite(value):
                        writer.add_scalar(f"{eval_split}/{view}/{name}", value, 1)
                print(f"{eval_split} {view}  " + "  ".join(
                    f"{name}={scores[name]:.6f}" for name in ("auc", "gauc", "logloss", "pcoc", "qece")
                ), flush=True)
                metrics[eval_split][view] = {
                    name: value if isfinite(value) else None for name, value in scores.items()
                }
        if checkpoint_path is None and config["save_ckpt"]:
            torch.save(checkpoint_info | {"state_dict": model.state_dict()}, experiment_dir / "model.pt")
    metrics.update(peak_memory(device))
    metrics["runtime_seconds"] = perf_counter() - started
    (experiment_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(
        f"Runtime {metrics['runtime_seconds']:.3f} s  "
        f"Peak RSS {metrics['peak_rss_mib']:.2f} MiB  "
        f"Peak CUDA allocated/reserved {metrics['peak_gpu_allocated_mib']:.2f}/"
        f"{metrics['peak_gpu_reserved_mib']:.2f} MiB",
        flush=True,
    )
    return metrics


def main(argv=None):
    parser, args = parse_args(argv)
    config_path = args.pop("config")
    official_refit = args.pop("official_refit")
    args.pop("eval_test")
    args.pop("confirm_frozen_test")
    checkpoint = args.pop("checkpoint", None)
    results_dir = args.pop("results_dir", None)
    config = load_config(config_path, args, parser)
    run(config, official_refit=official_refit, checkpoint_path=checkpoint, results_dir=results_dir)


if __name__ == "__main__":
    main()
