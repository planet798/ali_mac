"""Run or resume the nine Phase 3B slice_7d ablations."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.run_phase2b_suite import CAT_AUX, RESULTS_DIR, _expected_settings, execute_plans
from src.models.improved import MODEL_DEFAULTS

COLAB_CONFIG = ROOT / "configs/phase3_slice7d_colab.yaml"
CAT9_AUX = ("first", "mta", "linear", "cartesian9")
FIRST_AUX = ("last", "mta", "linear", "cartesian9")
PHASE3_SETTINGS = (*MODEL_DEFAULTS, "lr_schedule", "min_lr_ratio", "weight_mode", "save_val_preds")


@dataclass(frozen=True)
class Experiment:
    variant: str
    model: str = "MoAE"
    main_view: str = "last"
    aux_views: tuple[str, ...] = CAT9_AUX
    lr: float = 0.004
    lamda: float = 0.30
    flags: tuple[str, ...] = ()

    @property
    def name(self):
        return f"p3_{self.main_view}_{self.variant}_cos_s2026"


RUNS = (
    Experiment("MoAE", aux_views=CAT_AUX, flags=("--save-val-preds",)),
    Experiment("MoAE_cat9"),
    Experiment("GatedMoAE_cat9", model="GatedMoAE", flags=("--save-val-preds",)),
    Experiment("GatedMoAE_sg", model="GatedMoAE", flags=("--stop-grad-aux",)),
    Experiment("MoAE_wAuxClip", flags=("--weight-mode", "aux_clip")),
    Experiment("MoAE_seqFix", model="ImprovedMoAE", flags=("--empty-history-gate", "--use-seq-pos-emb")),
    Experiment("MoAE_dcnv2", model="ImprovedMoAE",
               flags=("--dcn-layers", "2", "--dcn-rank", "32", "--use-field-senet", "--save-val-preds")),
    Experiment("MoAE_allAux", main_view="first", aux_views=FIRST_AUX, lr=0.003, lamda=0.10),
    Experiment("GatedMoAE_allAux", model="GatedMoAE", main_view="first", aux_views=FIRST_AUX, lr=0.003, lamda=0.10),
)


def _command(args, run):
    config = args.config.relative_to(ROOT) if args.config.is_relative_to(ROOT) else args.config
    command = [
        sys.executable, "scripts/train.py", "--config", config.as_posix(), "--model", run.model,
        "--main-view", run.main_view, "--aux-views", *run.aux_views, "--lr", str(run.lr),
        "--lamda", str(run.lamda), "--lr-schedule", "cosine", "--run-name", run.name, *run.flags,
    ]
    if "--save-val-preds" not in run.flags:
        command.append("--no-save-val-preds")
    if args.results_dir != RESULTS_DIR:
        command.extend(("--results-dir", str(args.results_dir)))
    if args.deterministic is not None:
        command.append("--deterministic" if args.deterministic else "--no-deterministic")
    return command


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=COLAB_CONFIG)
    parser.add_argument("--only", nargs="+", choices=[run.name for run in RUNS])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--sync-dir", type=Path)
    parser.add_argument("--sync-preds", action="store_true", help="Sync exported val_preds.npz with completed runs")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction)
    args = parser.parse_args(argv)
    args.config = args.config.resolve()
    args.results_dir = args.results_dir.resolve()
    if args.sync_dir:
        args.sync_dir = args.sync_dir.resolve()
        if args.sync_dir == args.results_dir:
            parser.error("--sync-dir must differ from --results-dir")
    elif args.sync_preds:
        parser.error("--sync-preds requires --sync-dir")
    try:
        plans = {run.name: _command(args, run) for run in RUNS if args.only is None or run.name in args.only}
        settings = {name: _expected_settings(command, PHASE3_SETTINGS) for name, command in plans.items()}
        return execute_plans(args, plans, settings, artifacts=("val_preds.npz",) if args.sync_preds else ())
    except (OSError, ValueError) as error:
        print(f"Phase 3B: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
