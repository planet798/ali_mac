"""Score the encoded frozen test once with locked models and train-19 Platt fits."""

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.eval.calibration import PlattCalibrator
from src.eval.phase4 import (
    SLICE_METRICS, TEST_SHARD, VAL_SHARD, add_scoring_args, attribution_scores, attribution_table, checkpoint_ids, frequency_bins,
    infer, load_models, load_transfer, metrics, metrics_table, platt_params, scoring_options,
    shard_info, slice_inputs, slice_metrics, slice_rows, write_json, write_report,
)
from src.training.trainer import peak_memory


def report_lines(summary):
    protocol = summary["protocol"]
    return [
        "# Phase 4B — Frozen Test Results",
        "",
        f"Scored **{protocol['test_rows']:,}** encoded frozen test clicks with "
        f"{protocol['device']} (AMP {protocol['amp']}).",
        f"Platt parameters were fit before test inference on **{protocol['platt_fit_rows']:,}** "
        "ordered validation clicks from train-19.",
        "",
        "## Overall last-click metrics",
        "",
        *metrics_table(
            ("Frozen test", model, method, scores)
            for model, methods in summary["metrics"].items() for method, scores in methods.items()
        ),
        "",
        "## Core test slices",
        "",
        "Frequency buckets use user and encoded ad_feat0 counts within the scored test shard. "
        "GAUC is undefined for users with a single click and for buckets without within-user positive–negative pairs.",
        "",
        *metrics_table(slice_rows(summary["slices"]), SLICE_METRICS),
        "",
        "## Attribution scores",
        "",
        *attribution_table(summary["attribution"]),
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--test-shard", type=Path, required=True)
    parser.add_argument("--confirm-frozen-test", action="store_true")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--platt-params", type=Path, help="Phase 4A platt_params.json with the full train-19 fit")
    source.add_argument("--val-shard", type=Path, help="Fit Platt on the full encoded train-19 shard before test scoring")
    add_scoring_args(parser)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/phase4_test")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/PHASE4_FINAL_TEST_REPORT.md")
    args = parser.parse_args(argv)
    if not args.confirm_frozen_test:
        parser.error("--confirm-frozen-test is required before opening the frozen test shard")
    if args.test_shard.resolve() == ROOT / "data/test/test.parquet":
        parser.error("--test-shard must point to an encoded frozen shard")
    paths, device, amp = scoring_options(parser, args)
    try:
        encoding, rows = shard_info(args.test_shard, TEST_SHARD)
        if args.val_shard is not None:
            val_encoding, fit_rows = shard_info(args.val_shard, VAL_SHARD)
            if val_encoding != encoding:
                raise ValueError("Validation and frozen test must use the same encoding")
        checkpoints = checkpoint_ids(paths)
        if args.platt_params is not None:
            calibrators, fit_rows = load_transfer(args.platt_params, checkpoints, amp)
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    models = load_models(paths, encoding, device)
    if args.val_shard is not None:
        validation, _ = infer(args.val_shard, fit_rows, models, device, amp, args.batch_size)
        calibrators = {name: PlattCalibrator().fit(validation[name], validation["last"]) for name in models}
        del validation

    # Both calibration paths have finished before reading the first test batch.
    data, _ = infer(args.test_shard, rows, models, device, amp, args.batch_size)
    del models
    predictions = {name: {"Raw": data[name], "Platt": calibrator.predict(data[name])}
                   for name, calibrator in calibrators.items()}
    users, labels = data["user_group_id"], data["last"]
    bins = slice_inputs(data, frequency_bins(users, (1, 5, 20)))
    summary = {
        "protocol": {
            "test_shard": str(args.test_shard.resolve()), "test_rows": rows, "device": str(device), "amp": amp,
            "platt_fit_shard": VAL_SHARD, "platt_fit_rows": fit_rows,
            "platt_source": str((args.platt_params or args.val_shard).resolve()),
        },
        "checkpoints": checkpoints,
        "platt_params": {name: platt_params(calibrator) for name, calibrator in calibrators.items()},
        "metrics": {name: {method: metrics(users, labels, probs) for method, probs in methods.items()}
                    for name, methods in predictions.items()},
        "slices": slice_metrics(bins, users, labels, predictions),
        "attribution": attribution_scores(data, 0, predictions),
        **peak_memory(device),
    }
    write_report(args.report, report_lines(summary))
    write_json(args.output_dir / "phase4_test_summary.json", summary)
    print(f"Phase 4B scored {rows:,} frozen test clicks with Platt fits from {fit_rows:,} validation clicks.")
    return summary


if __name__ == "__main__":
    main()
