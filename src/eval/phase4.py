"""Shared checkpoint inference, slices, and calibration transfer for Phase 4."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path, PureWindowsPath

import numpy as np
import pyarrow.parquet as pq
import torch

from src.data.encoded_dataset import ENCODED_SCHEMA, MACEncodedDataset
from src.data.schema import LABEL_COLS
from src.eval.calibration import PlattCalibrator
from src.eval.metrics import evaluate_predictions
from src.models import build_model
from src.training.trainer import MODEL_INPUTS

VAL_SHARD = "train-19.parquet"
TEST_SHARD = "test.parquet"
GATE_VIEWS = ("first", "mta", "linear", "cartesian9")
GATE_LAYERS = ("L0", "L1", "L2")
MODEL_SPECS = {
    "BASE": ("BASE", ()),
    "MoAE_CAT16": ("MoAE", ("first", "mta", "linear", "cartesian")),
    "GatedMoAE_sg": ("GatedMoAE", GATE_VIEWS),
}
BUCKETS = {
    "user_clicks": ("1", "2-5", "6-20", "21+"),
    "history": ("empty", "non_empty"),
    "ad_frequency": ("1-5", "6-50", "51+"),
}
ATTRIBUTION = ("neg", "assisted_only", "last_single", "last_multi_order")
QUANTILES = {"p10": 0.1, "p25": 0.25, "p50": 0.5, "p75": 0.75, "p90": 0.9}
METRICS = {"gauc": "GAUC", "auc": "AUC", "logloss": "LogLoss", "pcoc": "PCOC", "qece": "QECE", "ece": "ECE"}
SLICE_METRICS = ("gauc", "auc", "logloss", "pcoc", "qece")


def add_scoring_args(parser):
    for model in ("base", "moae", "gated"):
        parser.add_argument(f"--{model}-ckpt", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, help="Defaults to enabled on CUDA")


def scoring_options(parser, args):
    device = torch.device(args.device)
    amp = device.type == "cuda" if args.amp is None else args.amp
    if amp and device.type != "cuda":
        parser.error("--amp requires a CUDA device")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    paths = dict(zip(MODEL_SPECS, (args.base_ckpt, args.moae_ckpt, args.gated_ckpt)))
    return paths, device, amp


def shard_info(path, expected):
    """Check the encoded manifest's split provenance before opening the parquet."""
    manifest = json.loads(path.with_name("metadata.json").read_text(encoding="utf-8"))
    entry = next((item for item in manifest["shards"] if item["file"] == path.name), None)
    if path.name != expected or entry is None or PureWindowsPath(entry["source_file"]).name != expected:
        raise ValueError(f"{path} must be a manifest-backed encoded {expected} shard")
    encoding = {key: manifest[key] for key in ("mode", "vocab_sizes")}
    if encoding["mode"] == "hash":
        encoding["hash_buckets"] = manifest["hash_buckets"]
    with pq.ParquetFile(path) as parquet:
        rows = parquet.metadata.num_rows
        if not parquet.schema_arrow.equals(ENCODED_SCHEMA):
            raise ValueError(f"{path} does not match the encoded MAC schema")
    if not rows or rows != entry["num_rows"]:
        raise ValueError(f"{path} must have a nonempty row count matching its encoding manifest")
    return encoding, rows


def checkpoint_ids(paths):
    ids = {}
    for model, path in paths.items():
        digest = sha256()
        with path.open("rb") as file:
            while block := file.read(1024 * 1024):
                digest.update(block)
        ids[model] = {"path": str(path.resolve()), "sha256": digest.hexdigest()}
    return ids


def load_models(paths, encoding, device):
    models = {}
    for name, path in paths.items():
        checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        config = dict(checkpoint["model_config"])
        model_name, views = MODEL_SPECS[name]
        model_type = config.pop("model")
        if (
            checkpoint["encoding"] != encoding
            or model_type != model_name
            or config["main_view"] != "last"
            or tuple(sorted(config["aux_views"])) != tuple(sorted(views))
            or (name == "GatedMoAE_sg" and not (config["use_gated_fusion"] and config["stop_grad_aux"]))
        ):
            raise ValueError(f"{path} must match the {name} model configuration and shard encoding")
        # The state dict supplies every parameter, so no initialized weight copy is needed.
        with torch.device("meta"):
            model = build_model(model_type, encoding["vocab_sizes"], **config)
        model.load_state_dict(checkpoint["state_dict"], assign=True)
        models[name] = model.to(device).eval()
    return models


def frequency_bins(ids, bounds):
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    return np.searchsorted(bounds, counts[inverse]).astype(np.uint8)


def user_bins_for_gates(path, rows, batch_size):
    # Gate buckets need final user frequencies before the first scoring batch.
    users = np.empty(rows, dtype=np.int64)
    start = 0
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=batch_size, columns=["user_group_id"]):
            stop = min(start + batch.num_rows, rows)
            users[start:stop] = batch.column(0).to_numpy()[:stop - start]
            start = stop
            if start == rows:
                break
    return frequency_bins(users, (1, 5, 20))


def attribution_masks(last, linear, weights):
    return {
        "neg": linear == 0,
        "assisted_only": (linear == 1) & (last == 0),
        "last_single": (last == 1) & (weights <= 1),
        "last_multi_order": (last == 1) & (weights > 1),
    }


class GateStats:
    """Accumulate moments for the whole validation stream and its gate buckets."""

    def __init__(self):
        self.groups = {
            "overall": ("all",),
            "history": BUCKETS["history"],
            "user_clicks": BUCKETS["user_clicks"],
            "attribution": ("neg", "assisted_only", "last"),
        }
        self.moments = {
            (group, bucket): (np.zeros((3, 4)), np.zeros((3, 4)), 0)
            for group, buckets in self.groups.items() for bucket in buckets
        }

    def update(self, gates, data, user_bins):
        last, linear = data["last"], data["linear"]
        masks = {
            "overall": (slice(None),),
            "history": (data["empty_history"], ~data["empty_history"]),
            "user_clicks": tuple(user_bins == i for i in range(len(BUCKETS["user_clicks"]))),
            "attribution": (linear == 0, (linear == 1) & (last == 0), last == 1),
        }
        for group, buckets in self.groups.items():
            for bucket, mask in zip(buckets, masks[group]):
                key = group, bucket
                values = gates[mask]
                total, squared, count = self.moments[key]
                self.moments[key] = total + values.sum(axis=0), squared + np.square(values).sum(axis=0), count + len(values)

    def summary(self):
        groups = {}
        for group, buckets in self.groups.items():
            groups[group] = {}
            for bucket in buckets:
                total, squared, count = self.moments[group, bucket]
                mean = total / count if count else None
                std = np.sqrt(np.maximum(squared / count - mean ** 2, 0)) if count else None
                groups[group][bucket] = {
                    "count": count,
                    "mean": mean.tolist() if count else None,
                    "std": std.tolist() if count else None,
                }
        return {"layers": GATE_LAYERS, "views": GATE_VIEWS, **groups}


@torch.inference_mode()
def infer(path, rows, models, device, amp, batch_size, *, max_batches=None, user_bins=None):
    """Keep compact per-click data and only the current batch of gates in memory."""
    data = {
        "user_group_id": np.empty(rows, np.int64),
        "ad_feat0": np.empty(rows, np.int32),
        "empty_history": np.empty(rows, bool),
        "last_weight": np.empty(rows, np.float32),
        **{view: np.empty(rows, np.int8) for view in LABEL_COLS},
        **{model: np.empty(rows, np.float32) for model in models},
    }
    stats = GateStats() if user_bins is not None else None
    gates = []

    def capture_gate(_module, _inputs, logits):
        # Match the fusion layer's sigmoid, including its autocast dtype.
        gates.append(logits.detach().sigmoid())

    with ExitStack() as hooks:
        if stats is not None:
            fusion = models["GatedMoAE_sg"].fusion
            order = [models["GatedMoAE_sg"].aux_views.index(view) for view in GATE_VIEWS]
            for gate in fusion.gates:
                hooks.enter_context(gate.register_forward_hook(capture_gate))
        start = 0
        for batch in MACEncodedDataset([path], batch_size, max_batches):
            stop = start + len(batch["user_group_id"])
            span = slice(start, stop)
            current = {name: values[span] for name, values in data.items()}
            current["user_group_id"][:] = batch["user_group_id"].numpy()
            current["ad_feat0"][:] = batch["ad_feats"][:, 0].numpy()
            current["last_weight"][:] = batch["labels_weight"]["last"].numpy()
            seq0 = batch["seq_feats"][:, 0]
            current["empty_history"][:] = (
                (batch["mm_feats"] == 0).all(dim=(1, 2)) & (seq0 == seq0[:, :1]).all(dim=1)
            ).numpy()
            for view in LABEL_COLS:
                current[view][:] = batch["labels_bin"][view].numpy()
            inputs = [batch[name].to(device) for name in MODEL_INPUTS]
            for name, model in models.items():
                with torch.amp.autocast("cuda", enabled=amp):
                    logits = model(*inputs)["last"]
                current[name][:] = logits.float().softmax(dim=1)[:, 1].cpu().numpy()
            if stats is not None:
                values = torch.stack(gates, dim=1).cpu().numpy()[:, :, order].astype(np.float64)
                stats.update(values, current, user_bins[span])
                gates.clear()
            start = stop
    if start != rows:
        raise ValueError(f"{path} yielded {start:,} rows, expected {rows:,}")
    return data, stats


def slice_inputs(data, user_bins, start=0):
    ad_bins = frequency_bins(data["ad_feat0"], (5, 50))
    return {
        "user_clicks": user_bins[start:],
        "history": (~data["empty_history"][start:]).astype(np.uint8),
        "ad_frequency": ad_bins[start:],
    }


def metrics(users, labels, probs):
    if not labels.size:
        return dict.fromkeys((*METRICS, "pos_rate", "pred_mean")) | {
            "num_samples": 0, "valid_users": 0, "valid_clicks": 0,
        }
    scores = evaluate_predictions(users, labels, probs)
    if not scores["valid_users"]:
        scores["gauc"] = None
    return {key: value if value is not None and isfinite(value) else None for key, value in scores.items()}


def slice_metrics(bins, users, labels, predictions):
    result = {}
    for group, buckets in BUCKETS.items():
        result[group] = {}
        for index, bucket in enumerate(buckets):
            mask = bins[group] == index
            bucket_users, bucket_labels = users[mask], labels[mask]
            result[group][bucket] = {}
            for model, methods in predictions.items():
                result[group][bucket][model] = {}
                for method, probs in methods.items():
                    scores = metrics(bucket_users, bucket_labels, probs[mask])
                    scores.pop("ece")
                    result[group][bucket][model][method] = scores
    return result


def attribution_scores(data, start, predictions):
    groups = attribution_masks(*(data[key][start:] for key in ("last", "linear", "last_weight")))
    scores = {}
    for group, mask in groups.items():
        scores[group] = {}
        for model, methods in predictions.items():
            scores[group][model] = {}
            for method, probs in methods.items():
                values = probs[mask]
                if values.size:
                    q = np.quantile(values, list(QUANTILES.values()))
                    scores[group][model][method] = {
                        "count": int(values.size), "mean": float(values.mean()), **dict(zip(QUANTILES, q.tolist())),
                    }
                else:
                    scores[group][model][method] = {"count": 0, **dict.fromkeys(("mean", *QUANTILES))}
    return scores


def platt_params(calibrator):
    return {"coef": float(calibrator.slope_), "intercept": float(calibrator.bias_)}


def load_transfer(path, checkpoints, amp):
    artifact = json.loads(path.read_text(encoding="utf-8"))
    transfer = artifact.get("full_train_19")
    if artifact.get("source_shard") != VAL_SHARD or not transfer or transfer["rows"] < 1:
        raise ValueError("--platt-params must contain a full train-19 fit from Phase 4A")
    if artifact["amp"] != amp or any(
        artifact["checkpoints"][name]["sha256"] != info["sha256"] for name, info in checkpoints.items()
    ):
        raise ValueError("Platt parameters must match the locked checkpoints and --amp setting")
    calibrators = {}
    for name in MODEL_SPECS:
        params = transfer["models"][name]
        fitted = PlattCalibrator()
        fitted.slope_, fitted.bias_ = params["coef"], params["intercept"]
        if not isfinite(fitted.slope_) or fitted.slope_ <= 0 or not isfinite(fitted.bias_):
            raise ValueError(f"Invalid Platt parameters for {name}")
        calibrators[name] = fitted
    return calibrators, transfer["rows"]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_report(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fmt(value, digits=6):
    return "—" if value is None else f"{value:.{digits}f}"


def metrics_table(rows, keys=METRICS):
    return [
        "| Group | Model | Method | Clicks | GAUC users | " + " | ".join(METRICS[key] for key in keys) + " |",
        "| --- | --- | --- | ---: | ---: |" + " ---: |" * len(keys),
        *(
            f"| {group} | {model} | {method} | {scores['num_samples']:,} | {scores['valid_users']:,} | "
            + " | ".join(fmt(scores[key]) for key in keys) + " |"
            for group, model, method, scores in rows
        ),
    ]


def slice_rows(slices):
    for group, buckets in slices.items():
        for bucket, models in buckets.items():
            for model, methods in models.items():
                for method, scores in methods.items():
                    yield f"{group} / {bucket}", model, method, scores


def attribution_table(attribution):
    keys = ("mean", *QUANTILES)
    return [
        "| Attribution | Model | Method | Clicks | " + " | ".join(key.upper() for key in keys) + " |",
        "| --- | --- | --- | ---: |" + " ---: |" * len(keys),
        *(
            f"| {group} | {model} | {method} | {stats['count']:,} | "
            + " | ".join(fmt(stats[key]) for key in keys)
            for group, models in attribution.items() for model, methods in models.items()
            for method, stats in methods.items()
        ),
    ]
