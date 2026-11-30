"""Generate a Markdown and JSON report from complete and pending Phase 2B runs."""

import argparse
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.run_phase2b_suite import RUNS, protocol_values, read_completed_metrics

VIEWS = ("last", "first", "mta", "linear")
METRICS = ("auc", "gauc", "logloss", "pcoc", "qece", "ece")
PARITY_TOLERANCE_PT = 0.10
PAPER = "https://arxiv.org/html/2603.02184v1#S6"
TRAIN_DAYS = [f"train-{day:02d}.parquet" for day in range(12, 19)]


def _trend_checks(rows):
    gauc = {row["variant"]: row["gauc"] for row in rows}
    checks = []

    def record(label, pairs):
        ready = [(gauc[left], gauc[right]) for left, right in pairs]
        if any(left is None or right is None for left, right in ready):
            status = "PENDING"
        else:
            status = "MATCH" if all(left > right for left, right in ready) else "DIFFERS"
        checks.append({"check": label, "status": status})

    record("MoAE > NATAL > PLE/MMoE > ShareBottom > BASE", [
        ("MoAE", "NATAL"), ("NATAL", "PLE"), ("NATAL", "MMoE"),
        ("PLE", "ShareBottom"), ("MMoE", "ShareBottom"), ("ShareBottom", "BASE"),
    ])
    record("MoAE > MoAE_noCAT", [("MoAE", "MoAE_noCAT")])
    record("MoAE > MoAE_woMAL", [("MoAE", "MoAE_woMAL")])
    delta = next(row["delta_gauc_pt"] for row in rows if row["variant"] == "MoAE_woMAL")
    status = "PENDING" if delta is None else "MATCH" if abs(delta) <= PARITY_TOLERANCE_PT else "DIFFERS"
    checks.append({"check": f"MoAE_woMAL ≈ BASE (within {PARITY_TOLERANCE_PT:.2f} GAUC pt)", "status": status})
    return checks


def summarize(experiments_dir):
    rows = []
    warnings = []
    protocols = {}
    for run in RUNS:
        directory = experiments_dir / run.name
        metrics = read_completed_metrics(directory)
        config = {}
        if metrics is not None:
            path = directory / "config.yaml"
            if path.is_file():
                config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            values = protocol_values(config)
            protocols[run.name] = values
            required = ("seed", "batch_size", "amp", "deterministic", "encoding.hash_buckets", "val_shards")
            missing = [key for key in required if values[key] is None]
            if missing:
                warnings.append(f"{run.name} is missing protocol settings: {', '.join(missing)}.")
            expected = {"model": run.model, "main_view": "last", "aux_views": list(run.aux_views), "lamda": run.lamda}
            for key, value in expected.items():
                if key in config and config[key] != value:
                    warnings.append(f"{run.name} has {key}={config[key]!r}, expected {value!r}.")
        metrics = metrics or {}
        scores = metrics.get("validation", {})
        primary = scores.get("last", {})
        train = metrics.get("train", {})
        aux = config.get("aux_views", list(run.aux_views))
        lamda = config.get("lamda", run.lamda)
        rows.append({
            "run_name": run.name, "variant": run.variant, "model": config.get("model", run.model),
            "status": "COMPLETE" if metrics else "PENDING", "aux_views": aux, "lamda": lamda,
            "params": metrics.get("num_parameters"), **{key: primary.get(key) for key in METRICS},
            "train_seconds": train.get("seconds"), "samples_per_second": train.get("samples_per_second"),
            "peak_vram_mib": metrics.get("peak_gpu_reserved_mib"),
            "view_gauc": {view: scores.get(view, {}).get("gauc") if view == "last" or (lamda != 0 and view in aux)
                          else None for view in VIEWS},
        })

    base = rows[0]["gauc"]
    for row in rows:
        row["delta_gauc_pt"] = round(100 * (row["gauc"] - base), 10) if base is not None and row["gauc"] is not None else None
    if protocols:
        first_run, reference = next(iter(protocols.items()))
        for name, values in protocols.items():
            different = [key for key, value in values.items() if value != reference[key]]
            if different:
                warnings.append(f"{name} differs from {first_run} on {', '.join(different)}.")
    full_split = bool(protocols) and all(
        values["train_shards"] == TRAIN_DAYS and values["val_shards"] == ["train-19.parquet"]
        and values["max_train_batches"] is None and values["max_val_batches"] is None
        and values["val_skip_batches"] == 0 for values in protocols.values()
    )
    if protocols and not full_split:
        warnings.append("At least one completed run uses a smoke or custom split instead of the full Phase 2B split.")
    return {
        "completed": len(protocols), "total": len(RUNS), "runs": rows,
        "protocols": protocols, "warnings": warnings, "trends": _trend_checks(rows),
    }


def _table_row(values):
    return "| " + " | ".join(values) + " |"


def _format(value, fmt):
    return format(value, fmt) if value is not None else "—"


def render(summary):
    columns = (
        ("Params", "params", ",d"), ("AUC", "auc", ".6f"), ("GAUC", "gauc", ".6f"),
        ("ΔGAUC vs BASE (pt)", "delta_gauc_pt", "+.3f"), ("LogLoss", "logloss", ".6f"),
        ("PCOC", "pcoc", ".6f"), ("QECE", "qece", ".6f"), ("ECE", "ece", ".6f"),
        ("Train Time (s)", "train_seconds", ",.2f"), ("Throughput (samp/s)", "samples_per_second", ",.2f"),
        ("Peak VRAM (MiB)", "peak_vram_mib", ",.2f"),
    )
    headers = ["Model / Variant", "Aux Views", "lamda", *(label for label, _, _ in columns)]
    lines = [
        "# Phase 2B `slice_7d` Baseline Report", "",
        f"**{summary['completed']} of {summary['total']} runs complete.**", "",
        "## Table 1 — Primary target (`last`) validation (`train-19`)", "",
        _table_row(headers), _table_row(["---"] * 2 + ["---:"] * (len(headers) - 2)),
    ]
    for row in summary["runs"]:
        name = row["variant"] if row["status"] == "COMPLETE" else f"{row['variant']} (PENDING)"
        lines.append(_table_row([
            name, ", ".join(row["aux_views"]) or "—", f"{row['lamda']:.2f}",
            *(_format(row[key], fmt) for _, key, fmt in columns),
        ]))
    lines.extend([
        "", "Peak VRAM is PyTorch's peak reserved memory.", "",
        "## Table 2 — Multi-view GAUC", "",
        _table_row(["Model / Variant", "last (Primary)", "first (Aux)", "mta (Aux)", "linear (Aux)"]),
        _table_row(["---", "---:", "---:", "---:", "---:"]),
    ])
    for row in summary["runs"]:
        lines.append(_table_row([
            row["variant"], *(_format(row["view_gauc"][view], ".6f") for view in VIEWS),
        ]))
    lines.extend([
        "", "Auxiliary GAUC is shown for views with auxiliary supervision.", "",
        "## Automated verification checks", "",
    ])
    if summary["warnings"]:
        lines.extend(f"- **WARNING** {warning}" for warning in summary["warnings"])
    elif summary["completed"] >= 2:
        lines.append("- **PASS** Completed runs share the same seed, batch size, AMP, determinism, hash buckets, and validation shards.")
    else:
        lines.append("- **PENDING** Protocol comparison requires two completed runs.")
    lines.extend(f"- **{check['status']}** `{check['check']}`" for check in summary["trends"])
    lines.extend([
        "", "The requested ranking check uses strict inequalities. The paper reports a tie between MMoE and ShareBottom at the printed last-click GAUC precision.",
        "", "Phase 2B uses seven training days (`train-12` through `train-18`) with `large_hash` and validates on `train-19`. "
        f"Paper Table 4 used 20 training days with full `vocab` encoding and scored `test.parquet`. [MAC paper]({PAPER})", "",
    ])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--experiments-dir", type=Path, default=ROOT / "results/experiments")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/PHASE2B_BASELINE_REPORT.md")
    parser.add_argument("--output-json", type=Path, default=ROOT / "results/phase2b_summary.json")
    args = parser.parse_args(argv)
    summary = summarize(args.experiments_dir)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render(summary), encoding="utf-8")
    args.output_json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for warning in summary["warnings"]:
        print(f"WARNING {warning}", file=sys.stderr)
    print(f"Wrote {args.report} and {args.output_json} ({summary['completed']}/{summary['total']} complete)")


if __name__ == "__main__":
    main()
