"""Analyze train-19 errors, calibration and attribution gates with locked models."""

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.eval.calibration import IsotonicCalibrator, LogitBiasCalibrator, PlattCalibrator
from src.eval.phase4 import (
    MODEL_SPECS, SLICE_METRICS, VAL_SHARD, add_scoring_args, attribution_scores, attribution_table, checkpoint_ids,
    fmt, infer, load_models, metrics, metrics_table, platt_params, scoring_options, shard_info,
    slice_inputs, slice_metrics, slice_rows, user_bins_for_gates, write_json, write_report,
)
from src.eval.phase4_figures import FIGURES, save_figures
from src.training.trainer import peak_memory

CALIBRATORS = {"LogitBias": LogitBiasCalibrator, "Platt": PlattCalibrator, "Isotonic": IsotonicCalibrator}


def reliability_bins(labels, probs):
    # Stable ordering makes equal-frequency bins reproducible even when scores tie.
    ranked = np.argsort(probs, kind="stable")
    return [
        {"count": int(rows.size), "mean_pred": float(probs[rows].mean()), "mean_true": float(labels[rows].mean())}
        for rows in np.array_split(ranked, 10) if rows.size
    ]


def calibration_analysis(data, split, full_shard):
    users, labels = data["user_group_id"][split:], data["last"]
    calibration, held_out_platt, prefix_params, full_params = {}, {}, {}, {}
    for name in MODEL_SPECS:
        raw = data[name]
        scores, reliability = {}, {}
        for method, cls in {"Raw": None, **CALIBRATORS}.items():
            predicted = raw[split:]
            if cls is not None:
                fitted = cls().fit(raw[:split], labels[:split])
                predicted = fitted.predict(predicted)
                if method == "Platt":
                    held_out_platt[name] = {method: predicted}
                    prefix_params[name] = platt_params(fitted)
            scores[method] = metrics(users, labels[split:], predicted)
            reliability[method] = reliability_bins(labels[split:], predicted)
        calibration[name] = {"metrics": scores, "reliability": reliability}
        if full_shard:
            full_params[name] = platt_params(PlattCalibrator().fit(raw, labels))
    return calibration, held_out_platt, prefix_params, full_params


def relative_uplift(slices):
    result = {}
    for group, buckets in slices.items():
        result[group] = {}
        for bucket, models in buckets.items():
            base = models["BASE"]["Platt"]
            result[group][bucket] = {
                model: {
                    key: 100 * (scores["Platt"][key] / base[key] - 1)
                    if base[key] and scores["Platt"][key] is not None else None
                    for key in ("gauc", "auc")
                }
                for model, scores in models.items() if model != "BASE"
            }
    return result


def report_lines(summary, figures, report_path):
    protocol = summary["protocol"]
    lines = [
        "# Phase 4A — Validation Error Analysis",
        "",
        f"Scored **{protocol['scored_rows']:,}** of **{protocol['shard_rows']:,}** encoded train-19 clicks "
        f"with {protocol['device']} (AMP {protocol['amp']}).",
        f"Calibrators fit on the first **{protocol['fit_rows']:,}** ordered clicks. Metrics and score slices use the "
        f"remaining **{protocol['held_out_rows']:,}** clicks.",
        "User and ad frequency buckets use counts from all scored validation rows. Ad counts use encoded ad_feat0 IDs.",
        "",
        "## Held-out calibration",
        "",
        *metrics_table(
            ("Held-out tail", model, method, scores)
            for model, entry in summary["calibration"].items() for method, scores in entry["metrics"].items()
        ),
    ]
    lines += [
        "",
        "## Held-out feature slices",
        "",
        "GAUC is undefined for users with a single click and for buckets without within-user positive–negative pairs.",
        "",
        *metrics_table(slice_rows(summary["slices"]), SLICE_METRICS),
        "",
        "## Held-out attribution scores",
        "",
        *attribution_table(summary["attribution"]),
    ]
    lines += [
        "",
        "## GatedMoAE_sg fusion weights",
        "",
        "Gate moments use all scored validation clicks. Each cell gives the mean and population standard deviation.",
        "",
        "| Slice | Bucket | Clicks | Layer | first | mta | linear | cartesian9 |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    gates = summary["gates"]
    for group in ("overall", "history", "user_clicks", "attribution"):
        for bucket, stats in gates[group].items():
            for index, layer in enumerate(gates["layers"]):
                cells = " | ".join(
                    f"{fmt(mean, 4)} ± {fmt(std, 4)}" for mean, std in zip(stats["mean"][index], stats["std"][index])
                ) if stats["count"] else "— | — | — | —"
                lines.append(f"| {group} | {bucket} | {stats['count']:,} | {layer} | {cells} |")
    lines += ["", "## Figures", ""]
    parent = report_path.resolve().parent
    for filename in FIGURES:
        path = figures.resolve() / filename
        target = Path(os.path.relpath(path, parent)).as_posix() if path.anchor == parent.anchor else path.as_uri()
        lines += [f"![{filename}](<{target}>)", ""]
    lines += ["## Platt transfer", ""]
    if protocol["full_shard"]:
        lines.append("platt_params.json records the prefix fit for Phase 4A and a separate full train-19 fit for Phase 4B.")
    else:
        lines.append("This partial run exports only the scored prefix fit. Phase 4B requires a full train-19 fit.")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--val-shard", required=True, type=Path)
    add_scoring_args(parser)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/phase4_val")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "reports/figures")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/PHASE4_ERROR_ANALYSIS.md")
    args = parser.parse_args(argv)
    paths, device, amp = scoring_options(parser, args)
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max-batches must be positive")
    try:
        encoding, shard_rows = shard_info(args.val_shard, VAL_SHARD)
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    rows = min(shard_rows, args.batch_size * args.max_batches) if args.max_batches else shard_rows
    split = rows // 5
    if not split:
        parser.error("Phase 4A needs at least five ordered validation rows")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    checkpoints = checkpoint_ids(paths)
    user_bins = user_bins_for_gates(args.val_shard, rows, args.batch_size)
    models = load_models(paths, encoding, device)
    data, gates = infer(
        args.val_shard, rows, models, device, amp, args.batch_size, max_batches=args.max_batches, user_bins=user_bins,
    )
    del models
    calibration, predictions, prefix, full = calibration_analysis(data, split, rows == shard_rows)
    slices = slice_metrics(slice_inputs(data, user_bins, split), data["user_group_id"][split:], data["last"][split:], predictions)
    summary = {
        "protocol": {
            "shard": str(args.val_shard.resolve()), "shard_rows": shard_rows, "scored_rows": rows,
            "fit_rows": split, "held_out_rows": rows - split, "full_shard": rows == shard_rows,
            "device": str(device), "amp": amp, "gate_rows": rows,
        },
        "checkpoints": checkpoints,
        "calibration": calibration,
        "slices": slices,
        "relative_uplift_pct_vs_base": relative_uplift(slices),
        "attribution": attribution_scores(data, split, predictions),
        "gates": gates.summary(),
    }
    params = {
        "source_shard": VAL_SHARD, "source_path": str(args.val_shard.resolve()), "amp": amp,
        "checkpoints": checkpoints,
        "first_20_percent": {"rows": split, "models": prefix},
        "full_train_19": {"rows": rows, "models": full} if full else None,
    }
    save_figures(args.figures_dir, summary)
    summary.update(peak_memory(device))
    write_report(args.report, report_lines(summary, args.figures_dir, args.report))
    write_json(args.output_dir / "platt_params.json", params)
    write_json(args.output_dir / "phase4_val_summary.json", summary)
    print(f"Phase 4A scored {rows:,} validation clicks and evaluated the {rows - split:,}-click tail.")
    return summary


if __name__ == "__main__":
    main()
