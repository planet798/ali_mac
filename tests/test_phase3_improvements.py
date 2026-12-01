import json
from pathlib import Path
import shlex
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from scripts import eval_calibration_phase3, run_phase3_suite, summarize_phase3, train
from scripts.prepare_encoded_shards import prepare_shards
from src.data.encoder import FeatureEncoder
from src.data.schema import AD_COLS, LABEL_COLS, MM_COLS, SEQ_COLS, SEQ_LEN, USER_COLS
from src.eval.metrics import compute_gauc
from src.models import build_model
from src.models.base import MACBackbone
from src.models.improved import CrossNetV2, FieldSENET
from src.training.losses import VALID_CAT9_RAW, build_cat9_labels, build_sample_weights, compute_mal_loss
from src.training.trainer import MALTrainer, evaluate

ROOT = Path(__file__).resolve().parents[1]
VOCAB_SIZES = dict.fromkeys(USER_COLS + AD_COLS, 8)
BIT_ORDER = ("last", "first", "linear", "mta")
CAT9 = ("first", "mta", "linear", "cartesian9")


@pytest.fixture(scope="module", autouse=True)
def small_tensor_threads():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def sklearn_gauc(users, labels, probs):
    order = np.argsort(users)
    groups = np.split(order, np.flatnonzero(np.diff(users[order])) + 1)
    weighted_auc = valid_users = valid_clicks = 0
    for group in groups:
        targets = labels[group]
        if 0 < targets.sum() < targets.size:
            weighted_auc += group.size * roc_auc_score(targets, probs[group])
            valid_users += 1
            valid_clicks += group.size
    return weighted_auc / valid_clicks if valid_clicks else 0.0, valid_users, valid_clicks


def benchmark_gauc():
    rng = np.random.default_rng(2026)
    rows, groups = 200_000, 10_000
    users = np.repeat(np.arange(groups, dtype=np.int64) * 243001 - 2**62, rows // groups)
    labels = (rng.random(rows) < 0.12).astype(np.int8)
    probs = rng.integers(0, 20, rows).astype(np.float32) / 20
    order = rng.permutation(rows)
    args = users[order], labels[order], probs[order]
    start = perf_counter()
    expected = sklearn_gauc(*args)
    serial_seconds = perf_counter() - start
    start = perf_counter()
    actual = compute_gauc(*args)
    vector_seconds = perf_counter() - start
    error = abs(actual[0] - expected[0])
    assert actual[1:] == expected[1:] and error < 1e-12
    return {
        "clicks": rows, "users": groups, "valid_users": actual[1], "valid_clicks": actual[2],
        "sklearn_gauc": expected[0], "vector_gauc": actual[0], "max_abs_diff": error,
        "sklearn_seconds": serial_seconds, "vector_seconds": vector_seconds,
        "speedup": serial_seconds / vector_seconds,
    }


@pytest.mark.parametrize("scores", ["tied", "constant", "continuous"])
def test_gauc_matches_sklearn_with_single_class_users(scores):
    rng = np.random.default_rng(17)
    users = rng.integers(-60, 61, 4000)
    labels = rng.integers(0, 2, users.size, dtype=np.int8)
    labels[users < -30] = 0
    labels[users > 30] = 1
    probs = {"tied": rng.integers(0, 5, users.size), "constant": np.ones(users.size),
             "continuous": rng.random(users.size)}[scores]
    actual = compute_gauc(users, labels, probs)
    expected = sklearn_gauc(users, labels, probs)
    assert actual[1:] == expected[1:]
    assert abs(actual[0] - expected[0]) < 1e-12
    assert compute_gauc(users, np.ones_like(labels), probs) == (0.0, 0, 0)
    assert compute_gauc(users[:0], labels[:0], probs[:0]) == (0.0, 0, 0)


def test_gauc_200k_ties_parity_and_timing():
    result = benchmark_gauc()
    print(json.dumps(result))
    assert result["speedup"] > 1


def test_cat9_bijection_and_loss():
    valid = torch.tensor(VALID_CAT9_RAW)
    labels = {view: (valid >> bit) & 1 for bit, view in enumerate(BIT_ORDER)}
    torch.testing.assert_close(build_cat9_labels(labels, strict=True), torch.arange(9))
    raw = torch.arange(16)
    all_labels = {view: (raw >> bit) & 1 for bit, view in enumerate(BIT_ORDER)}
    with pytest.raises(ValueError, match="Invalid CAT9"):
        build_cat9_labels(all_labels, strict=True)
    invalid = ~torch.isin(raw, valid)
    assert (build_cat9_labels(all_labels)[invalid] == 0).all()
    model = build_model("MoAE", VOCAB_SIZES, aux_views=("cartesian9",))
    logits = model(*_inputs(9))
    assert logits["cartesian9"].shape == (9, 9)
    loss, _, aux = compute_mal_loss(logits, labels, "last", ("cartesian9",))
    torch.testing.assert_close(aux["cartesian9"], F.cross_entropy(logits["cartesian9"], torch.arange(9)))
    loss.backward()
    assert model.towers["cartesian9"].fc5.weight.grad.abs().sum() > 0


def test_continuous_sample_weights():
    labels = dict.fromkeys(LABEL_COLS, torch.tensor([1, 1, 1, 1, 1, 0]))
    raw = dict.fromkeys(LABEL_COLS, torch.tensor([0.0, 0.05, 0.5, 1.0, 37.0, 0.25]))
    assert build_sample_weights(labels, None, "last", CAT9) is None
    clipped = build_sample_weights(labels, raw, "last", CAT9, "aux_clip")
    assert set(clipped) == {"first", "mta", "linear"}
    for weights in clipped.values():
        torch.testing.assert_close(weights, torch.tensor([0.1, 0.1, 0.5, 1.0, 1.0, 1.0]))
    logged = build_sample_weights(labels, raw, "last", CAT9, "all_log1p")
    assert set(logged) == set(LABEL_COLS)
    expected = torch.tensor([0.0, np.log2(1.05), np.log2(1.5), 1.0, np.log2(38), 1.0], dtype=torch.float32)
    for weights in logged.values():
        torch.testing.assert_close(weights, expected)


def _inputs(rows):
    rng = torch.Generator().manual_seed(11)
    return (
        torch.randint(8, (rows, 6), generator=rng), torch.randint(8, (rows, 10), generator=rng),
        torch.rand(rows, 2, SEQ_LEN, generator=rng), torch.randint(8, (rows, 3, SEQ_LEN), generator=rng),
    )


def _assert_parameter_groups(model):
    embeddings = {id(param) for param in model.embedding_parameters()}
    dense = {id(param) for param in model.dense_parameters()}
    assert embeddings.isdisjoint(dense)
    assert embeddings | dense == {id(param) for param in model.parameters()}


def test_improved_defaults_match_moae():
    torch.manual_seed(31)
    baseline = build_model("MoAE", VOCAB_SIZES, aux_views=CAT9)
    torch.manual_seed(31)
    improved = build_model("ImprovedMoAE", VOCAB_SIZES, aux_views=CAT9)
    inputs = _inputs(8)
    torch.testing.assert_close(improved(*inputs), baseline(*inputs), rtol=0, atol=0)


def test_improved_history_gate_position_and_gradients():
    model = build_model(
        "ImprovedMoAE", VOCAB_SIZES, aux_views=CAT9, empty_history_gate=True, use_seq_pos_emb=True,
        dcn_layers=2, dcn_rank=32, use_field_senet=True,
    )
    inputs = users, ads, mm, seq_ids = _inputs(5)
    mm[:2] = 0
    seq_ids[0, 0] = 6
    seq_ids[2, 0] = 6
    assert model.seq_pos_emb.shape == (1, SEQ_LEN, 16) and torch.count_nonzero(model.seq_pos_emb) == 0
    assert model.fused_dim == 336 and model.cross_net.down[0].out_features == 32
    assert isinstance(model.public_experts[0].senet, FieldSENET)
    with torch.no_grad():
        model.empty_seq_emb.fill_(0.3)
        model.empty_mm_emb.fill_(0.7)
        _, ad_embeddings, histories = model.embeddings(users, ads, seq_ids)
        flat_ads = ad_embeddings.flatten(1).unsqueeze(1)
        raw, raw_mm = MACBackbone._history_features(model, flat_ads, histories, mm, seq_ids)
        (attention,), similarity = model._history_features(flat_ads, histories, mm, seq_ids)
        torch.testing.assert_close(attention[:1], model.empty_seq_emb)
        torch.testing.assert_close(similarity[:1], model.empty_mm_emb)
        torch.testing.assert_close(attention[1:], torch.cat(raw, dim=1)[1:])
        torch.testing.assert_close(similarity[1:], raw_mm[1:])
        model.seq_pos_emb[0, 0] = torch.arange(16) * 0.1
        (changed,), _ = model._history_features(flat_ads, histories, mm, seq_ids)
        torch.testing.assert_close(changed[:1], attention[:1])
        assert not torch.allclose(changed[1:], attention[1:])
    logits = model(*inputs)
    assert {view: out.shape for view, out in logits.items()} == {
        "last": (5, 2), "first": (5, 2), "mta": (5, 2), "linear": (5, 2), "cartesian9": (5, 9),
    }
    assert all(torch.isfinite(value).all() for value in logits.values())
    labels = dict.fromkeys(LABEL_COLS, torch.tensor([0, 1, 0, 1, 0]))
    compute_mal_loss(logits, labels, "last", CAT9)[0].backward()
    for parameter in (model.empty_seq_emb, model.empty_mm_emb, model.seq_pos_emb, model.cross_net.up[1].weight):
        assert parameter.grad.abs().sum() > 0
    _assert_parameter_groups(model)


def test_dcnv2_and_field_senet_use_cross_and_field_dimensions():
    cross = CrossNetV2(2, 2, 1)
    fields = FieldSENET(2, 2)
    with torch.no_grad():
        for down, up in zip(cross.down, cross.up):
            down.weight.fill_(1)
            up.weight.fill_(1)
            up.bias.zero_()
        for param in fields.parameters():
            param.zero_()
        fields.fc[2].bias[:] = torch.tensor([0.0, np.log(3.0)])
    torch.testing.assert_close(cross(torch.tensor([[1.0, 2.0]])), torch.tensor([[16.0, 32.0]]))
    torch.testing.assert_close(fields(torch.tensor([[2.0, 4.0, 8.0, 12.0]])), torch.tensor([[1.0, 2.0, 6.0, 9.0]]))


@pytest.mark.parametrize("stop_grad_aux", [False, True])
def test_gated_fusion_controls_aux_gradients_and_records_gates(stop_grad_aux):
    torch.manual_seed(23)
    model = build_model("GatedMoAE", VOCAB_SIZES, aux_views=CAT9, stop_grad_aux=stop_grad_aux, record_gates=True)
    inputs = _inputs(6)
    labels = dict.fromkeys(LABEL_COLS, torch.arange(6) % 2)
    logits = model(*inputs)
    _, main, aux = compute_mal_loss(logits, labels, "last", CAT9)
    assert logits["cartesian9"].shape == (6, 9) and all(torch.isfinite(out).all() for out in logits.values())
    main.backward(retain_graph=True)
    tower = model.towers["first"]
    if stop_grad_aux:
        assert tower.fc2.weight.grad is None
    else:
        assert tower.fc2.weight.grad.abs().sum() > 0
    assert model.fusion.gates[0].weight.grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    aux["first"].backward()
    assert tower.fc2.weight.grad.abs().sum() > 0
    assert len(model.fusion.last_gate_summary) == 3
    for means in model.fusion.last_gate_summary:
        assert means.shape == (4,) and not means.requires_grad and ((means > 0) & (means < 1)).all()
    assert build_model("GatedMoAE", VOCAB_SIZES, aux_views=CAT9).fusion.last_gate_summary == []
    _assert_parameter_groups(model)


def test_cosine_scheduler_for_both_parameter_groups():
    model = build_model("MoAE", VOCAB_SIZES)
    trainer = MALTrainer(model, torch.device("cpu"), None, lr=0.004, lamda=0.3, lr_schedule="cosine")
    scheduler = trainer._scheduler(100)
    curve = [scheduler.get_last_lr()]
    for _ in range(100):
        trainer.optimizer.step()
        scheduler.step()
        curve.append(scheduler.get_last_lr())
    for values, base in zip(np.asarray(curve).T, (0.04, 0.004)):
        assert values[[0, 5, -1]] == pytest.approx(np.array([0.0001, 1.0, 0.05]) * base)
        assert (np.diff(values[:6]) > 0).all() and (np.diff(values[5:]) < 0).all()


def test_prediction_archive_has_last_and_main_in_input_row_order(tmp_path):
    model = build_model("ImprovedMoAE", VOCAB_SIZES, main_view="first", aux_views=("last", "cartesian9"))
    users, ads, mm, seqs = _inputs(8)
    user_ids = torch.tensor([8, 2, 1, 2, 1, 5, 1, 3])
    labels = {"first": torch.arange(8) % 2, "last": torch.arange(8) // 2 % 2}
    batch = {"user_feats": users, "ad_feats": ads, "mm_feats": mm, "seq_feats": seqs,
             "user_group_id": user_ids, "labels_bin": labels}
    path = tmp_path / "val_preds.npz"
    assert set(evaluate(model, [batch], torch.device("cpu"), predictions_path=path)) == {"first", "last"}
    with np.load(path) as data, torch.inference_mode():
        expected = model(users, ads, mm, seqs)
        assert data["user_group_id"].dtype == np.int64
        np.testing.assert_array_equal(data["user_group_id"], user_ids.numpy())
        for view in labels:
            assert data[f"labels_{view}"].dtype == np.int8 and data[f"probs_{view}"].dtype == np.float32
            np.testing.assert_array_equal(data[f"labels_{view}"], labels[view].numpy())
            np.testing.assert_allclose(data[f"probs_{view}"], expected[view].softmax(1)[:, 1].numpy())


def test_calibration_uses_held_out_tail_and_preserves_logit_ranking(tmp_path, capsys):
    rng = np.random.default_rng(45)
    rates = np.repeat(np.arange(1, 13), 100)
    targets = np.tile(np.arange(100), 12) < rates
    order = np.concatenate([rng.permutation(np.tile(np.arange(rates.size), 10)) for _ in range(5)])
    probs = expit(logit(rates[order] / 100) - 0.3).astype(np.float32)
    users = rng.integers(0, 1000, probs.size)
    predictions = tmp_path / "val_preds.npz"
    np.savez(predictions, user_group_id=users, labels_last=targets[order].astype(np.int8), probs_last=probs)
    output = tmp_path / "calibration.json"
    eval_calibration_phase3.main([str(predictions), "--output-json", str(output)])
    assert "held out 48,000" in capsys.readouterr().out
    [result] = json.loads(output.read_text(encoding="utf-8"))
    assert (result["fit_rows"], result["eval_rows"]) == (12000, 48000)
    metrics = result["metrics"]
    raw = metrics["Raw"]
    assert raw["pcoc"] == pytest.approx(0.75, abs=0.02)
    for method in ("LogitBias", "Platt", "Isotonic"):
        scores = metrics[method]
        assert scores["pcoc"] == pytest.approx(1.0, abs=1e-4)
        assert scores["logloss"] < raw["logloss"] and scores["qece"] < raw["qece"]
        if method != "Isotonic":
            assert scores["gauc"] == raw["gauc"] and scores["auc"] == raw["auc"]


def test_calibration_fits_only_the_earlier_rows_when_prevalence_shifts(tmp_path):
    path = tmp_path / "val_preds.npz"
    labels = np.r_[np.tile([1, 0, 0, 0, 0], 20), np.tile([1, 1, 0, 0, 0], 80)]
    np.savez(path, user_group_id=np.zeros(500, dtype=np.int64), labels_last=labels, probs_last=np.full(500, 0.1))
    [result] = eval_calibration_phase3.evaluate_archive(path)
    assert result["metrics"]["Raw"]["pcoc"] == pytest.approx(0.25)
    assert result["metrics"]["LogitBias"]["pcoc"] == pytest.approx(0.5)


def test_suite_dry_run_matrix_and_phase2b_encoder(capsys):
    assert run_phase3_suite.main(["--dry-run", "--no-deterministic"]) == 0
    commands = [shlex.split(line.split("scripts/train.py ", 1)[1]) for line in capsys.readouterr().out.splitlines()]
    expected = [
        ("last_MoAE", "MoAE", "cartesian", {"--save-val-preds"}),
        ("last_MoAE_cat9", "MoAE", "cartesian9", {"--no-save-val-preds"}),
        ("last_GatedMoAE_cat9", "GatedMoAE", "cartesian9", {"--save-val-preds"}),
        ("last_GatedMoAE_sg", "GatedMoAE", "cartesian9", {"--stop-grad-aux"}),
        ("last_MoAE_wAuxClip", "MoAE", "cartesian9", {"--weight-mode", "aux_clip"}),
        ("last_MoAE_seqFix", "ImprovedMoAE", "cartesian9", {"--empty-history-gate", "--use-seq-pos-emb"}),
        ("last_MoAE_dcnv2", "ImprovedMoAE", "cartesian9", {"--dcn-layers", "2", "--dcn-rank", "32",
                                                        "--use-field-senet", "--save-val-preds"}),
        ("first_MoAE_allAux", "MoAE", "cartesian9", {"--lr", "0.003", "--lamda", "0.1"}),
        ("first_GatedMoAE_allAux", "GatedMoAE", "cartesian9", {"--lr", "0.003", "--lamda", "0.1"}),
    ]
    assert len(commands) == len(expected)
    for command, (variant, model, cat, flags) in zip(commands, expected):
        assert command[command.index("--run-name") + 1] == f"p3_{variant}_cos_s2026"
        assert command[command.index("--model") + 1] == model
        main = variant.split("_")[0]
        assert command[command.index("--main-view") + 1] == main
        other = "last" if main == "first" else "first"
        assert command[command.index("--aux-views") + 1:command.index("--lr")] == [other, "mta", "linear", cat]
        assert {"--lr-schedule", "cosine", "--no-deterministic", *flags} <= set(command)
    phase3 = yaml.safe_load(run_phase3_suite.COLAB_CONFIG.read_text())
    phase2 = yaml.safe_load((ROOT / "configs/phase2_slice7d_colab.yaml").read_text())
    for key in ("encoder", "encoded_dir", "train_shards", "val_shards", "batch_size", "amp"):
        assert phase3[key] == phase2[key]
    assert not phase3["save_ckpt"] and not phase3["save_val_preds"]


@pytest.mark.parametrize("override", ["use_field_senet: 'true'", "dcn_layers: 1.0", "min_lr_ratio: true", "weight_mode: false"])
def test_phase3_yaml_rejects_wrong_types(tmp_path, override):
    config = tmp_path / "run.yaml"
    config.write_text(f"encoded_dir: unused\nmodel: ImprovedMoAE\n{override}\n")
    parser, _ = train.parse_args(["--config", str(config)])
    with pytest.raises(SystemExit):
        train.load_config(config, {}, parser)


def test_suite_resumes_and_summarizes_real_tiny_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    raw = [tmp_path / f"train-{day}.parquet" for day in (18, 19)]
    users = ["a", "a", "b", "b"] * 20
    columns = {column: users for column in ["user_id", *VOCAB_SIZES]}
    columns.update({column: [[user] * SEQ_LEN for user in users] for column in SEQ_COLS})
    columns.update({column: [[0.15] * SEQ_LEN] * len(users) for column in MM_COLS})
    columns.update({column: [0.0, 1.0, 0.0, 0.5] * 20 for column in LABEL_COLS})
    for path in raw:
        pq.write_table(pa.table(columns), path)
    encoder = {"mode": "hash", "hash_buckets": VOCAB_SIZES}
    encoded = tmp_path / "encoded"
    prepare_shards(raw, encoded, FeatureEncoder(**encoder))
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "encoded_dir": str(encoded), "encoder": encoder, "batch_size": 8, "device": "cpu",
        "train_shards": [raw[0].name], "val_shards": [raw[1].name],
    }))
    initial, restored, sync = (tmp_path / name for name in ("initial", "restored", "drive"))
    last = run_phase3_suite.RUNS[0].name
    first = run_phase3_suite.RUNS[-1].name
    options = ["--config", str(config), "--resume", "--sync-dir", str(sync), "--sync-preds", "--only", last, first]
    assert run_phase3_suite.main([*options, "--results-dir", str(initial)]) == 0
    capsys.readouterr()
    assert run_phase3_suite.main([*options, "--results-dir", str(restored)]) == 0
    assert capsys.readouterr().out.count("Skipping training") == 2
    experiments = restored / "experiments"
    for name, files in ((last, ("config.yaml", "metrics.json", "val_preds.npz")), (first, ("config.yaml", "metrics.json"))):
        for file in files:
            assert (experiments / name / file).read_bytes() == (initial / "experiments" / name / file).read_bytes()
    first_config = yaml.safe_load((experiments / first / "config.yaml").read_text())
    assert first_config["model_config"]["use_gated_fusion"] is True
    assert first_config["model_config"]["main_view"] == "first"
    anchors = tmp_path / "anchors"
    anchor = anchors / "slice7d_last_MoAE_s2026"
    anchor.mkdir(parents=True)
    (anchor / "metrics.json").write_text(json.dumps({"validation": {"last": {"gauc": 0.7}}}))
    report, output = tmp_path / "phase3.md", tmp_path / "phase3.json"
    summarize_phase3.main(["--experiments-dir", str(experiments), "--anchors-dir", str(anchors),
                           "--report", str(report), "--output-json", str(output)])
    summary = json.loads(output.read_text())
    assert summary["completed"] == 2
    row = summary["runs"][0]
    assert row["delta_gauc_pt_vs_moae_cos"] == 0
    assert row["delta_gauc_pt_vs_phase2b_moae"] == pytest.approx(100 * (row["gauc"] - 0.7))
    assert [result["run_name"] for result in summary["calibration"]] == [last]
    assert "Table 3 — Post-hoc calibration" in report.read_text(encoding="utf-8")


def test_phase3_notebook_has_valid_nbformat4_cells():
    path = ROOT / "notebooks/phase3_colab_slice7d.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4 and notebook["nbformat_minor"] >= 5
    assert len({cell["id"] for cell in notebook["cells"]}) == len(notebook["cells"])
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        assert source and cell["cell_type"] in ("code", "markdown")
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and cell["outputs"] == []
            compile(source, str(path), "exec")
