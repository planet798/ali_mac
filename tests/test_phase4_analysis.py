import json

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from scripts import analyze_phase4_val, eval_frozen_test_phase4
from scripts.prepare_encoded_shards import prepare_shards, write_shard_manifest
from src.data.encoded_dataset import MACEncodedDataset
from src.data.encoder import FeatureEncoder
from src.data.schema import AD_COLS, MM_COLS, SEQ_COLS, SEQ_LEN, USER_COLS
from src.eval.calibration import PlattCalibrator
from src.models import build_model
from src.models.improved import MODEL_DEFAULTS
from src.training.trainer import MODEL_INPUTS

MODELS = ("BASE", "MoAE_CAT16", "GatedMoAE_sg")
VOCAB = dict.fromkeys(USER_COLS + AD_COLS, 256)
ROWS = 120


@pytest.fixture(scope="module", autouse=True)
def small_tensor_threads():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def make_shard(root, name, *, test_labels=False):
    root.mkdir()
    rng = np.random.default_rng(2026)
    users = ["singleton_a", "singleton_b", *["few"] * 4, *["medium"] * 12, *["many"] * (ROWS - 18)]
    users = rng.permutation(users)
    ads = rng.permutation(["popular"] * 68 + ["medium_ad"] * 41 + [f"ad_{i}" for i in range(11)])
    columns = {col: [str(value) for value in rng.integers(1, 31, ROWS)] for col in VOCAB}
    columns.update(user_id=users, ad_feat0=ads)
    for col in SEQ_COLS:
        columns[col] = [["1", *(["2"] if row % 3 == 1 else ["1"]), *(["1"] * (SEQ_LEN - 2))] for row in range(ROWS)]
    for col in MM_COLS:
        columns[col] = [[0.2 if row % 3 == 2 else 0.0] * SEQ_LEN for row in range(ROWS)]
    last = np.resize(np.array([1.0, 0.0, 2.0, 0.0, 0.0]), ROWS)
    if test_labels:
        last = (last == 0).astype(float)
    linear = np.maximum(last > 0, np.arange(ROWS) % 5 == 1).astype(float)
    columns.update(last=last, first=(last > 0).astype(float), mta=linear, linear=linear)
    raw = root / name
    pq.write_table(pa.table(columns), raw)
    encoded = root / "encoded"
    prepare_shards([raw], encoded, FeatureEncoder("hash", hash_buckets=VOCAB))
    return encoded / name


@pytest.fixture
def inputs(tmp_path):
    val = make_shard(tmp_path / "validation", "train-19.parquet")
    encoding = {"mode": "hash", "vocab_sizes": VOCAB, "hash_buckets": VOCAB}
    ckpt_paths, options = {}, ["--device", "cpu", "--no-amp", "--batch-size", "13"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(81)
        for label, option, model, aux in (
            ("BASE", "base", "BASE", []),
            ("MoAE_CAT16", "moae", "MoAE", ["first", "mta", "linear", "cartesian"]),
            ("GatedMoAE_sg", "gated", "GatedMoAE", ["first", "mta", "linear", "cartesian9"]),
        ):
            config = {"main_view": "last", "aux_views": aux, "hidden_dim": 16}
            if model == "GatedMoAE":
                config.update(MODEL_DEFAULTS, use_gated_fusion=True, stop_grad_aux=True)
            model_path = tmp_path / f"{label}.pt"
            torch.save({
                "model_config": {"model": model, **config}, "encoding": encoding,
                "state_dict": build_model(model, VOCAB, **config).state_dict(),
            }, model_path)
            ckpt_paths[label] = model_path
            options += [f"--{option}-ckpt", str(model_path)]
    return val, ckpt_paths, options


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def analyzed(tmp_path, inputs):
    val, _, scoring = inputs
    results, figures, report = tmp_path / "val_results", tmp_path / "figures", tmp_path / "val.md"
    analyze_phase4_val.main([
        "--val-shard", str(val), "--output-dir", str(results), "--figures-dir", str(figures),
        "--report", str(report), *scoring,
    ])
    return results, figures, report


def test_validation_outputs_and_gate_counts(inputs, analyzed):
    val, paths, _ = inputs
    results, figures, report = analyzed
    summary = read_json(results / "phase4_val_summary.json")
    params = read_json(results / "platt_params.json")
    fit_rows = ROWS // 5
    tail_rows = ROWS - fit_rows
    assert summary["protocol"]["fit_rows"] == params["first_20_percent"]["rows"] == fit_rows
    assert summary["protocol"]["held_out_rows"] == tail_rows
    assert params["full_train_19"]["rows"] == ROWS
    assert tuple(params["full_train_19"]["models"]) == MODELS
    assert all(
        params["first_20_percent"]["models"][name] != params["full_train_19"]["models"][name] for name in MODELS
    )
    for model in summary["calibration"].values():
        assert set(model["metrics"]) == {"Raw", "LogitBias", "Platt", "Isotonic"}
        for bins in model["reliability"].values():
            counts = [bucket["count"] for bucket in bins]
            assert len(counts) == 10 and sum(counts) == tail_rows and max(counts) - min(counts) <= 1
            assert all(0 <= bucket["mean_pred"] <= 1 and 0 <= bucket["mean_true"] <= 1 for bucket in bins)
    for buckets in summary["slices"].values():
        assert sum(scored["BASE"]["Platt"]["num_samples"] for scored in buckets.values()) == tail_rows
    singleton = summary["slices"]["user_clicks"]["1"]["BASE"]["Platt"]
    assert singleton["gauc"] is None and "ece" not in singleton
    assert sum(group["BASE"]["Platt"]["count"] for group in summary["attribution"].values()) == tail_rows

    gates = summary["gates"]
    all_gates = gates["overall"]["all"]
    assert all_gates["count"] == ROWS
    assert gates["history"]["empty"]["count"] == ROWS // 3
    assert [stats["count"] for stats in gates["user_clicks"].values()] == [2, 4, 12, ROWS - 18]
    for group in ("history", "user_clicks", "attribution"):
        assert sum(bucket["count"] for bucket in gates[group].values()) == ROWS
        for bucket in gates[group].values():
            if bucket["count"]:
                mean, std = np.array(bucket["mean"]), np.array(bucket["std"])
                assert mean.shape == std.shape == (3, 4)
                assert ((0 < mean) & (mean < 1)).all() and ((0 <= std) & (std < 0.5)).all()

    saved = torch.load(paths["GatedMoAE_sg"], weights_only=True)
    config = saved["model_config"]
    reference = build_model(config["model"], VOCAB, record_gates=True, **{
        key: value for key, value in config.items() if key != "model"
    }).eval()
    reference.load_state_dict(saved["state_dict"])
    expected = np.zeros((3, 4))
    raw, labels = [], []
    with torch.inference_mode():
        for batch in MACEncodedDataset([val], batch_size=13):
            output = reference(*(batch[key] for key in MODEL_INPUTS))
            expected += torch.stack(reference.fusion.last_gate_summary).numpy() * len(batch["user_group_id"])
            raw.append(output["last"].float().softmax(dim=1)[:, 1].numpy())
            labels.append(batch["labels_bin"]["last"].numpy())
    np.testing.assert_allclose(all_gates["mean"], expected / ROWS, atol=1e-7)
    raw, labels = np.concatenate(raw), np.concatenate(labels)
    for scope, rows in (("first_20_percent", fit_rows), ("full_train_19", ROWS)):
        fit = PlattCalibrator().fit(raw[:rows], labels[:rows])
        assert params[scope]["models"]["GatedMoAE_sg"] == pytest.approx({
            "coef": fit.slope_, "intercept": fit.bias_,
        })
    assert "Held-out attribution scores" in report.read_text(encoding="utf-8")
    assert {path.name for path in figures.glob("*.png")} == {
        "phase4_calibration.png", "phase4_slices.png", "phase4_gates.png",
    }
    for path in figures.glob("*.png"):
        with Image.open(path) as image:
            assert image.info["dpi"] == pytest.approx((180, 180), abs=0.1)
            image.verify()


def test_frozen_guards_before_opening_parquet(tmp_path, inputs, capsys):
    val, _, scoring = inputs
    test = make_shard(tmp_path / "frozen", "test.parquet")
    options = [*scoring, "--platt-params", str(tmp_path / "missing.json")]
    with pytest.raises(SystemExit) as failure:
        eval_frozen_test_phase4.main(["--test-shard", str(test), *options])
    assert failure.value.code == 2
    assert "--confirm-frozen-test is required before opening" in capsys.readouterr().err
    wrong = tmp_path / "wrong_source"
    wrong.mkdir()
    write_shard_manifest(wrong, FeatureEncoder("hash", hash_buckets=VOCAB), [
        {"file": "test.parquet", "source_file": str(val), "num_rows": ROWS},
    ])
    for path in (val, val.with_name("test.parquet"), wrong / "test.parquet"):
        with pytest.raises(SystemExit) as failure:
            eval_frozen_test_phase4.main(["--confirm-frozen-test", "--test-shard", str(path), *options])
        assert failure.value.code == 2
        assert "must be a manifest-backed encoded test.parquet" in capsys.readouterr().err


def test_partial_validation_cannot_supply_frozen_platt(tmp_path, inputs, capsys):
    val, _, scoring = inputs
    out = tmp_path / "smoke"
    analyze_phase4_val.main([
        "--val-shard", str(val), "--max-batches", "2", "--output-dir", str(out),
        "--figures-dir", str(out), "--report", str(out / "report.md"), *scoring,
    ])
    params = out / "platt_params.json"
    assert read_json(params)["full_train_19"] is None
    test = make_shard(tmp_path / "frozen", "test.parquet")
    with pytest.raises(SystemExit):
        eval_frozen_test_phase4.main([
            "--confirm-frozen-test", "--test-shard", str(test), "--platt-params", str(params), *scoring,
        ])
    assert "must contain a full train-19 fit" in capsys.readouterr().err


def test_frozen_end_to_end_with_saved_and_live_platt(tmp_path, inputs, analyzed):
    val, _, scoring = inputs
    params = analyzed[0] / "platt_params.json"
    expected = read_json(params)["full_train_19"]["models"]
    test = make_shard(tmp_path / "frozen", "test.parquet")
    relabeled_test = make_shard(tmp_path / "relabeled", "test.parquet", test_labels=True)

    def run(name, shard, source_flag, source):
        output, report = tmp_path / name, tmp_path / f"{name}.md"
        eval_frozen_test_phase4.main([
            "--confirm-frozen-test", "--test-shard", str(shard), source_flag, str(source),
            "--output-dir", str(output), "--report", str(report), *scoring,
        ])
        assert "Frozen Test Results" in report.read_text(encoding="utf-8")
        return read_json(output / "phase4_test_summary.json")

    saved = run("saved", test, "--platt-params", params)
    live = run("live", test, "--val-shard", val)
    relabeled = run("relabeled_results", relabeled_test, "--val-shard", val)
    assert saved["platt_params"] == live["platt_params"] == relabeled["platt_params"] == expected
    assert saved["metrics"] == live["metrics"]
    assert saved["protocol"]["platt_fit_shard"] == val.name
    assert saved["protocol"]["platt_fit_rows"] == saved["protocol"]["test_rows"] == ROWS
    for model in MODELS:
        for method in ("Raw", "Platt"):
            scores, shifted = saved["metrics"][model][method], relabeled["metrics"][model][method]
            assert set(scores) >= {"gauc", "auc", "logloss", "pcoc", "qece", "ece"}
            assert scores["pred_mean"] == shifted["pred_mean"]
            assert scores["pos_rate"] != shifted["pos_rate"]
        for group in saved["slices"].values():
            assert sum(bucket[model]["Platt"]["num_samples"] for bucket in group.values()) == ROWS
