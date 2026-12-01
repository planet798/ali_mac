"""Report Phase 3 ablations, Phase 2B anchors, and held-out calibration."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.eval_calibration_phase3 import METRICS, evaluate_archive
from scripts.run_phase2b_suite import read_completed_metrics
from scripts.run_phase3_suite import RUNS

ANCHORS = tuple(f"slice7d_last_{variant}_s2026" for variant in ("BASE", "MoAE", "MoAE_noCAT"))
PAIRINGS = dict(zip(RUNS, (None, RUNS[0], RUNS[1], RUNS[2], RUNS[1], RUNS[1], RUNS[1], None, RUNS[7])))


def _result(directory, view):
    metrics = read_completed_metrics(directory, view) or {}
    scores = metrics.get("validation", {}).get(view, {})
    return {
        "run_name": directory.name, "status": "COMPLETE" if metrics else "PENDING",
        **{key: scores.get(key) for key in METRICS},
        "runtime_seconds": metrics.get("runtime_seconds"), "peak_vram_mib": metrics.get("peak_gpu_reserved_mib"),
    }


def _delta(score, baseline):
    return 100 * (score - baseline) if score is not None and baseline is not None else None


def summarize(experiments_dir, anchors_dir=None, calibration=None):
    anchors_dir = experiments_dir if anchors_dir is None else anchors_dir
    anchors = [_result(anchors_dir / name, "last") for name in ANCHORS]
    runs = {run: _result(experiments_dir / run.name, run.main_view) for run in RUNS}
    for run, row in runs.items():
        row["variant"] = run.variant
        row["main_view"] = run.main_view
        paired = PAIRINGS[run]
        row["paired_reference"] = paired.variant if paired else None
        row["delta_gauc_pt_vs_pair"] = _delta(row["gauc"], runs[paired]["gauc"]) if paired else None
        if run.main_view == "last":
            row["delta_gauc_pt_vs_phase2b_moae"] = _delta(row["gauc"], anchors[1]["gauc"])
            row["delta_gauc_pt_vs_moae_cos"] = _delta(row["gauc"], runs[RUNS[0]]["gauc"])

    if calibration is None:
        calibration = [
            result for run in RUNS if (path := experiments_dir / run.name / "val_preds.npz").is_file()
            for result in evaluate_archive(path)
        ]
    return {
        "completed": sum(row["status"] == "COMPLETE" for row in runs.values()), "total": len(RUNS),
        "anchors": anchors, "runs": list(runs.values()), "calibration": calibration,
    }


def _table(headers, rows):
    return ["| " + " | ".join(row) + " |" for row in (headers, ["---"] * len(headers), *rows)]


def _scores(row, columns):
    return [format(row[key], fmt) if row.get(key) is not None else "—" for key, fmt in columns]


def render(summary):
    score_cols = [(key, ".6f") for key in ("gauc", "logloss", "pcoc", "qece")]
    resource_cols = [("runtime_seconds", ",.2f"), ("peak_vram_mib", ",.2f")]
    score_headers = ["GAUC", "LogLoss", "PCOC", "QECE", "Runtime (s)", "Peak VRAM (MiB)"]
    last_rows = [
        [f"Phase 2B {row['run_name'].removeprefix('slice7d_last_').removesuffix('_s2026')}", row["status"],
         *_scores(row, score_cols + resource_cols), "—", "—", "—", "—"]
        for row in summary["anchors"]
    ]
    first_rows = []
    for row in summary["runs"]:
        values = [row["variant"], row["status"], *_scores(row, score_cols + resource_cols)]
        if row["main_view"] == "last":
            last_rows.append(values + _scores(row, [
                ("delta_gauc_pt_vs_phase2b_moae", "+.4f"), ("delta_gauc_pt_vs_moae_cos", "+.4f"),
            ]) + [row["paired_reference"] or "—", *_scores(row, [("delta_gauc_pt_vs_pair", "+.4f")])])
        else:
            first_rows.append(values + _scores(row, [("delta_gauc_pt_vs_pair", "+.4f")]))

    lines = [
        "# Phase 3 `slice_7d` Ablation Report", "",
        f"**{summary['completed']} of {summary['total']} Phase 3 runs complete.**", "",
        "## Table 1 — Last-click ablations", "",
        *_table(["Variant", "Status", *score_headers, "ΔGAUC vs Phase 2B MoAE (pt)",
                 "ΔGAUC vs MoAE_cos (pt)", "Paired reference", "ΔGAUC vs pair (pt)"], last_rows), "",
        "`MoAE_seqFix` combines empty-history gating and positional embeddings. "
        "`MoAE_dcnv2` combines DCNv2 and field-wise SENET. Peak VRAM is PyTorch reserved memory.", "",
        "## Table 2 — First-click stress test", "",
        *_table(["Variant", "Status", *score_headers, "ΔGAUC vs first-click MoAE (pt)"], first_rows), "",
        "## Table 3 — Post-hoc calibration", "",
    ]
    if summary["calibration"]:
        lines.extend([
            "Each calibrator fits the first 20% of `train-19` in row order. All methods use the same held-out tail.", "",
            *_table(["Run", "View", "Fit rows", "Held-out rows", "Method", *METRICS.values()], [
                [row["run_name"], row["view"], str(row["fit_rows"]), str(row["eval_rows"]), method,
                 *_scores(values, [(key, ".6f") for key in METRICS])]
                for row in summary["calibration"] for method, values in row["metrics"].items()
            ]),
        ])
    else:
        lines.append("Pending saved validation predictions.")
    return "\n".join([*lines, ""])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--experiments-dir", type=Path, default=ROOT / "results/experiments")
    parser.add_argument("--anchors-dir", type=Path)
    parser.add_argument("--calibration-json", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT / "reports/PHASE3_ABLATION_REPORT.md")
    parser.add_argument("--output-json", type=Path, default=ROOT / "results/phase3_summary.json")
    args = parser.parse_args(argv)
    calibration = json.loads(args.calibration_json.read_text(encoding="utf-8")) if args.calibration_json else None
    summary = summarize(args.experiments_dir, args.anchors_dir, calibration)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render(summary), encoding="utf-8")
    args.output_json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.report} and {args.output_json} ({summary['completed']}/{summary['total']} complete)")


if __name__ == "__main__":
    main()
