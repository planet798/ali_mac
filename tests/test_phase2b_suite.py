import json
from pathlib import Path
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml

from scripts import prepare_slice7d_colab as prepare
from scripts import run_phase2b_suite as suite
from scripts import summarize_phase2b as report
from scripts.prepare_encoded_shards import prepare_shards
from src.data.encoder import FeatureEncoder, STATIC_COLS
from src.data.schema import AD_COLS, LABEL_COLS, MM_COLS, SEQ_COLS, SEQ_LEN, USER_COLS
from src.models import build_model
from src.training.losses import compute_mal_loss

ROOT = Path(__file__).resolve().parents[1]
BASE = "slice7d_last_BASE_s2026"
WO_MAL = "slice7d_last_MoAE_woMAL_s2026"


def _raw_shard(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = ["a", "b", "a", "b"]
    columns = {col: rows for col in [*STATIC_COLS, "user_id"]}
    columns.update({col: [[token] * SEQ_LEN for token in rows] for col in SEQ_COLS})
    columns.update({col: [[0.1] * SEQ_LEN for token in rows] for col in MM_COLS})
    columns.update({col: [1.0, 0.0, 0.0, 1.0] for col in LABEL_COLS})
    pq.write_table(pa.table(columns), path)


def test_moae_zero_lamda_backpropagates_primary_loss():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = build_model("MoAE", dict.fromkeys(STATIC_COLS, 8), aux_views=suite.CAT_AUX)
        batch = 4
        inputs = (
            torch.ones((batch, len(USER_COLS)), dtype=torch.long),
            torch.ones((batch, len(AD_COLS)), dtype=torch.long),
            torch.rand((batch, len(MM_COLS), SEQ_LEN)),
            torch.ones((batch, len(SEQ_COLS), SEQ_LEN), dtype=torch.long),
        )
        labels = {view: torch.tensor([0, 1, 0, 1]) for view in LABEL_COLS}
        total, main, aux = compute_mal_loss(model(*inputs), labels, "last", suite.CAT_AUX, lamda=0.0)
        torch.testing.assert_close(total, main, rtol=0, atol=0)
        assert torch.isfinite(total) and all(torch.isfinite(loss) for loss in aux.values())
        total.backward()
        assert all(torch.isfinite(param.grad).all() for param in model.parameters() if param.grad is not None)
        assert model.towers["last"].fc5.weight.grad.abs().sum() > 0
        assert model.towers["first"].fc5.weight.grad.count_nonzero() == 0
        torch.optim.Adam(model.parameters()).step()
    finally:
        torch.set_num_threads(threads)


def test_prepare_dry_run_only_plans_training_days(tmp_path, capsys):
    raw, encoded = tmp_path / "raw", tmp_path / "encoded"
    prepare.main(["--dry-run", "--cleanup-raw", "--raw-dir", str(raw), "--encoded-dir", str(encoded)])
    output = capsys.readouterr().out
    assert [line.split()[0] for line in output.splitlines() if line.startswith("  train/")] == [
        f"train/train-{day:02d}.parquet" for day in range(12, 20)
    ]
    assert "test.parquet" not in output and "Estimated peak" in output
    assert not raw.exists() and not encoded.exists()


def test_incremental_prepare_cleanup_and_restore(tmp_path, monkeypatch, capsys):
    raw, encoded = tmp_path / "raw", tmp_path / "encoded"
    sync, cache = tmp_path / "drive", tmp_path / "hf-cache"
    preexisting = raw / "train-12.parquet"
    _raw_shard(preexisting)
    cache.mkdir()
    (cache / "keep.txt").write_text("unrelated cache")
    downloads = []

    def fake_download(*, filename, local_dir, cache_dir, **hub_options):
        downloads.append(filename)
        assert hub_options["repo_id"] == prepare.REPO_ID and hub_options["revision"] == prepare.REVISION
        cache_dir.mkdir(parents=True)
        (cache_dir / "blob").write_bytes(b"cache")
        path = local_dir / filename
        _raw_shard(path)
        return str(path)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    monkeypatch.setenv("HF_XET_CACHE", "test-original-cache")
    monkeypatch.setenv("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
    old_workers = pa.cpu_count()
    options = [
        "--raw-dir", str(raw), "--sync-encoded-dir", str(sync), "--hf-cache-dir", str(cache),
        "--cleanup-raw", "--workers", "1",
    ]
    try:
        prepare.main([*options, "--encoded-dir", str(encoded), "--days", "19"])
        assert downloads == ["train/train-19.parquet"]
        assert [entry["file"] for entry in json.loads((encoded / "metadata.json").read_text())["shards"]] == [
            "train-19.parquet"
        ]
        prepare.main([*options, "--encoded-dir", str(encoded), "--days", "12", "19"])
        assert "Skipping train-19.parquet" in capsys.readouterr().out
        assert downloads == ["train/train-19.parquet"]
        assert preexisting.is_file() and not list((raw / ".phase2b-downloads").rglob("*.parquet"))
        assert [path.name for path in cache.iterdir()] == ["keep.txt"]
        metadata = json.loads((encoded / "metadata.json").read_text())
        assert metadata["mode"] == "hash" and metadata["hash_buckets"] == metadata["vocab_sizes"]
        assert [(entry["file"], entry["num_rows"]) for entry in metadata["shards"]] == [
            ("train-12.parquet", 4), ("train-19.parquet", 4),
        ]
        restored = tmp_path / "restored"
        prepare.main([*options, "--encoded-dir", str(restored), "--days", "12", "19"])
        assert "Restored train-19.parquet" in capsys.readouterr().out
        assert downloads == ["train/train-19.parquet"]
        for name in ("metadata.json", "vocab_sizes.json", "train-12.parquet", "train-19.parquet"):
            assert (restored / name).read_bytes() == (encoded / name).read_bytes() == (sync / name).read_bytes()
    finally:
        pa.set_cpu_count(old_workers)


def test_dry_run_validates_eight_experiments(capsys):
    assert suite.main(["--dry-run", "--no-deterministic", "--amp", "--no-save-ckpt"]) == 0
    commands = [line.split("scripts/train.py", 1)[1].split() for line in capsys.readouterr().out.splitlines()]
    variants = ["BASE", "ShareBottom", "MMoE", "PLE", "NATAL", "MoAE", "MoAE_noCAT", "MoAE_woMAL"]
    assert len(commands) == len(variants)
    for command, variant in zip(commands, variants):
        assert command[command.index("--run-name") + 1] == f"slice7d_last_{variant}_s2026"
        assert command[command.index("--model") + 1] == variant.split("_")[0]
        assert float(command[command.index("--lamda") + 1]) == (0.0 if variant == "MoAE_woMAL" else 0.30)
        aux = command[command.index("--aux-views") + 1:command.index("--lamda")]
        assert aux == ([] if variant == "BASE" else list(suite.CAT_AUX if variant in ("MoAE", "NATAL", "MoAE_woMAL") else suite.STANDARD_AUX))
        assert {"--no-deterministic", "--amp", "--no-save-ckpt"}.issubset(command)


def test_suite_restarts_interrupt_and_restores_synced_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    paths = [tmp_path / "raw" / f"train-{day:02d}.parquet" for day in (18, 19)]
    for path in paths:
        _raw_shard(path)
    encoded = tmp_path / "encoded"
    buckets = dict.fromkeys(STATIC_COLS, 8)
    prepare_shards(paths, encoded, FeatureEncoder(hash_buckets=buckets))
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "encoded_dir": str(encoded), "encoder": {"mode": "hash", "hash_buckets": buckets},
        "train_shards": [paths[0].name], "val_shards": [paths[1].name], "device": "cpu", "batch_size": 4,
    }))
    results, sync = tmp_path / "results", tmp_path / "drive"
    run_options = ["--config", str(config), "--resume", "--no-amp", "--no-save-ckpt"]
    assert suite.main([*run_options, "--results-dir", str(results), "--only", BASE]) == 0
    interrupted = results / "experiments" / WO_MAL
    interrupted.mkdir()
    (interrupted / "marker.txt").write_text("save this interrupted attempt")
    capsys.readouterr()
    sync_options = [*run_options, "--sync-dir", str(sync)]
    assert suite.main([*sync_options, "--results-dir", str(results), "--only", BASE, WO_MAL]) == 0
    output = capsys.readouterr().out
    assert f"{BASE} complete. Skipping training." in output
    assert f"Starting {WO_MAL}" in output and "Archived interrupted run" in output
    assert len(list((results / "interrupted").glob(f"{WO_MAL}_*/marker.txt"))) == 1

    fresh = tmp_path / "fresh"
    assert suite.main([*sync_options, "--results-dir", str(fresh), "--only", BASE, WO_MAL]) == 0
    output = capsys.readouterr().out
    assert output.count("Skipping training") == 2 and "Starting" not in output
    for name in (BASE, WO_MAL):
        for file in ("config.yaml", "metrics.json"):
            assert (fresh / "experiments" / name / file).read_bytes() == (sync / "experiments" / name / file).read_bytes()
    assert suite.main([*sync_options, "--results-dir", str(fresh), "--only", BASE, "--no-deterministic"]) == 1
    assert "different protocol (deterministic)" in capsys.readouterr().err


def test_summarizer_formats_partial_results_and_warns(tmp_path, capsys):
    experiments = tmp_path / "experiments"
    for index, run in enumerate((suite.RUNS[0], suite.RUNS[5])):
        directory = experiments / run.name
        directory.mkdir(parents=True)
        (directory / "metrics.json").write_text(json.dumps({
            "num_parameters": 1035, "train": {"seconds": 1.2, "samples_per_second": 304.5},
            "peak_gpu_reserved_mib": 256.0,
            "validation": {"last": {"gauc": (0.74, 0.76)[index], "auc": 0.82, "logloss": 0.3,
                                    "ece": 0.03, "qece": 0.04, "pcoc": 0.99}, "first": {"gauc": 0.71}},
        }))
        (directory / "config.yaml").write_text(yaml.safe_dump({
            "seed": 2026 + index, "batch_size": 4096, "amp": True, "deterministic": index == 0,
            "encoding": {"hash_buckets": {"ad_feat0": 16}}, "train_shards": report.TRAIN_DAYS,
            "val_shards": ["train-19.parquet"], "val_skip_batches": 0,
        }))
    markdown, output = tmp_path / "report.md", tmp_path / "summary.json"
    report.main(["--experiments-dir", str(experiments), "--report", str(markdown), "--output-json", str(output)])
    summary = json.loads(output.read_text(encoding="utf-8"))
    text = markdown.read_text(encoding="utf-8")
    assert summary["completed"] == 2 and len(summary["runs"]) == 8
    assert summary["runs"][5]["delta_gauc_pt"] == pytest.approx(2.0)
    assert "| BASE | 0.740000 | — | — | — |" in text
    assert "| MoAE | 0.760000 | 0.710000 | — | — |" in text
    assert "**WARNING**" in text and "seed, deterministic" in capsys.readouterr().err
    assert "MoAE_noCAT (PENDING)" in text and "+2.000" in text


def test_colab_notebook_has_valid_cells():
    path = ROOT / "notebooks/phase2b_colab_slice7d.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4 and len(notebook["cells"]) >= 7
    for cell in notebook["cells"]:
        assert cell["source"]
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), str(path), "exec")
