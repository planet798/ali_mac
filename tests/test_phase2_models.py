import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch.nn import functional as F
import yaml

from scripts import download_data, prepare_encoded_shards, train
from src.data.dataset import MACStreamingDataset, encode_raw_batch
from src.data.encoded_dataset import ENCODED_SCHEMA, MACEncodedDataset
from src.data.encoder import FeatureEncoder
from src.data.schema import AD_COLS, LABEL_COLS, MM_COLS, PAD_TOKEN, SEQ_COLS, USER_COLS
from src.models import MODEL_REGISTRY, build_model
from src.training.losses import build_cat_labels, compute_mal_loss

STATIC_COLS = USER_COLS + AD_COLS
VOCAB_SIZES = dict.fromkeys(STATIC_COLS, 7)
AUX_VIEWS = ("first", "mta", "linear", "cartesian")


@pytest.fixture(scope="module", autouse=True)
def small_tensor_threads():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous_threads)


@pytest.fixture
def inputs():
    generator = torch.Generator().manual_seed(23)
    users = torch.randint(7, (8, 6), generator=generator)
    ads = torch.randint(7, (8, 10), generator=generator)
    mm = torch.rand((8, 2, 20), generator=generator) * 2 - 1
    seq = torch.randint(7, (8, 3, 20), generator=generator)
    users[0] = 0
    ads[0] = 0
    seq[0] = 0
    return users, ads, mm, seq


@pytest.mark.parametrize(("name", "main", "aux"), [
    *((name, "last", AUX_VIEWS) for name in MODEL_REGISTRY),
    ("NATAL", "first", ("last",)), ("MoAE", "first", ("last",)),
    ("NATAL", "last", ()), ("MoAE", "last", ()),
])
def test_model_logits_and_gradients(name, main, aux, inputs):
    torch.manual_seed(11)
    model = build_model(name, VOCAB_SIZES, main_view=main, aux_views=aux)
    logits = model(*inputs)
    expected_views = {main} if name == "BASE" else {main, *aux}
    assert set(logits) == expected_views
    for view, output in logits.items():
        assert output.shape == (8, 16 if view == "cartesian" else 2)
        assert torch.isfinite(output).all()

    embeddings = list(model.embedding_parameters())
    dense = list(model.dense_parameters())
    assert len(embeddings) + len(dense) == len(list(model.parameters()))
    assert {id(p) for p in embeddings}.isdisjoint(id(p) for p in dense)
    assert {id(p) for p in embeddings + dense} == {id(p) for p in model.parameters()}
    labels = {view: torch.arange(8) % 2 for view in LABEL_COLS}
    compute_mal_loss(logits, labels, main, aux)[0].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in embeddings + dense)
    assert any(p.grad.count_nonzero() > 0 for p in embeddings)
    assert any(p.grad.count_nonzero() > 0 for p in dense)
    for table in model.embeddings.tables.values():
        assert table.padding_idx is None
        assert table.weight.grad[0].count_nonzero() > 0


@pytest.mark.parametrize("name", MODEL_REGISTRY)
def test_matches_official_pymal_forward(name, inputs, monkeypatch):
    reference = Path(__file__).resolve().parents[1] / "reference/PyMAL"
    if not (reference / "model" / f"{name}.py").is_file():
        pytest.skip("The local PyMAL reference checkout is unavailable")
    monkeypatch.syspath_prepend(str(reference))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    official_class = getattr(importlib.import_module(f"model.{name}"), name)
    aux = [] if name == "BASE" else list(AUX_VIEWS)
    vocabs = {view: dict.fromkeys(range(size)) for view, size in VOCAB_SIZES.items()}
    torch.manual_seed(7)
    official = official_class(vocabs, 6, 10, 3, 16, "last", aux).eval()
    model = build_model(name, VOCAB_SIZES, aux_views=aux).eval()

    model.embeddings.tables.load_state_dict(official.EmbeddingTable.embs_table.state_dict())
    model.picture.load_state_dict(official.DeepSetPic.state_dict())
    model.text.load_state_dict(official.DeepSetText.state_dict())
    model.fused_norm.load_state_dict(official.fused_norm.state_dict())
    for i, attention in enumerate(model.cross_attention):
        attention.load_state_dict(official.CrossAtten[str(i)].state_dict())
        model.query_projections[i].load_state_dict(official.FC[f"queryproj{i}"].state_dict())
    for view, tower in model.towers.items():
        for layer in ("fc2", "fc3", "fc4", "fc5"):
            getattr(tower, layer).load_state_dict(official.FC[view + layer].state_dict())
    if name in ("BASE", "ShareBottom", "NATAL"):
        model.expert.load_state_dict(official.EXPERT["expert"].state_dict())
    else:
        shared = model.experts if name == "MMoE" else model.public_experts
        for i, expert in enumerate(shared):
            expert.load_state_dict(official.EXPERT[f"expert{i}"].state_dict())
        for view, gate in model.gates.items():
            gate.load_state_dict(official.FC[f"{view}gate"].state_dict())
        if name in ("PLE", "MoAE"):
            for view, experts in model.private_experts.items():
                for i, expert in enumerate(experts):
                    expert.load_state_dict(official.EXPERT[f"expert{view}{i}"].state_dict())
    if name in ("NATAL", "MoAE"):
        for i, layer in enumerate(model.fusion.layers, start=2):
            layer.load_state_dict(official.FC[f"fusion{i}"].state_dict())

    with torch.inference_mode():
        torch.testing.assert_close(model.pre_forward(*inputs), official.pre_forward(*inputs))
        actual, expected = model(*inputs), official(*inputs)
        assert actual.keys() == expected.keys()
        for view in actual:
            torch.testing.assert_close(actual[view].softmax(dim=1), expected[view])


def test_cartesian_labels():
    labels = {
        "last": torch.tensor([1, 1, 0]), "first": torch.tensor([0, 1, 0]),
        "linear": torch.tensor([1, 1, 0]), "mta": torch.tensor([0, 1, 0]),
    }
    assert build_cat_labels(labels).tolist() == [5, 15, 0]
    for bit, view in enumerate(("last", "first", "linear", "mta")):
        one_bit = {key: torch.tensor([int(key == view)]) for key in LABEL_COLS}
        assert build_cat_labels(one_bit).item() == 2 ** bit


def test_loss_matches_pymal_and_supports_sample_weights():
    generator = torch.Generator().manual_seed(6)
    logits = {view: torch.randn(3, width, generator=generator) for view, width in [
        ("last", 2), ("first", 2), ("cartesian", 16),
    ]}
    labels = {view: torch.tensor(values) for view, values in zip(
        LABEL_COLS, ([1, 1, 0], [0, 1, 0], [0, 1, 0], [1, 1, 0]),
    )}
    aux = ("first", "cartesian")
    total, main, auxiliary = compute_mal_loss(logits, labels, "last", aux)
    targets = labels | {"cartesian": torch.tensor([5, 15, 0])}
    expected = {
        view: -(output.softmax(dim=1)[torch.arange(3), targets[view]] + 1e-8).log()
        for view, output in logits.items()
    }
    assert main.item() == pytest.approx(expected["last"].mean().item(), abs=1e-5)
    for view in aux:
        assert auxiliary[view].item() == pytest.approx(expected[view].mean().item(), abs=1e-5)
    assert total.item() == pytest.approx((main + 0.3 * sum(auxiliary.values())).item())

    weights = {"last": torch.tensor([0.0, 1.0, 2.0]), "cartesian": torch.tensor([2.0, 0.0, 0.5])}
    total, main, auxiliary = compute_mal_loss(logits, labels, "last", aux, sample_weights=weights)
    for view, value in {"last": main, **auxiliary}.items():
        losses = F.cross_entropy(logits[view], targets[view], reduction="none")
        weighted = losses * weights[view] if view in weights else losses
        torch.testing.assert_close(value, weighted.mean())
    torch.testing.assert_close(total, main + 0.3 * sum(auxiliary.values()))


@pytest.mark.parametrize("mode", ["hash", "vocab"])
def test_arrow_encoding_matches_token_lists(tmp_path, mode):
    col = AD_COLS[0]
    for name in (col, "user_id"):
        (tmp_path / f"{name}.json").write_text(json.dumps({"a": 3, "\u00e9": 7, "": 9, PAD_TOKEN: 10}))
    encoder = FeatureEncoder(mode, vocab_dir=tmp_path)
    tokens = pa.array(["a", None, "\u00e9", "", PAD_TOKEN, "a", "unknown", None])
    narrow_dict = pa.DictionaryArray.from_arrays(
        pa.array([0, 127, None, 127], type=pa.int8()),
        pa.array([str(i) for i in range(127)] + [None]),
    )
    for array in (
        tokens, tokens.slice(2, 4), pa.nulls(3, type=pa.string()), pa.nulls(3), tokens.slice(0, 0),
        pa.chunked_array([tokens.slice(0, 3), tokens.slice(3)]),
        pa.chunked_array([pa.nulls(1), pa.nulls(2)]), pa.chunked_array([], type=pa.string()),
        narrow_dict, pa.chunked_array([tokens.slice(0, 3).dictionary_encode(), tokens.slice(3).dictionary_encode()]),
    ):
        values = array.to_pylist()
        for actual, expected in (
            (encoder.encode_arrow(col, array), encoder.encode(col, values)),
            (encoder.encode_user_group_id_arrow(array), encoder.encode_user_group_id(values)),
        ):
            assert actual.dtype == np.int64 and actual.shape == (len(array),)
            np.testing.assert_array_equal(actual, expected)


def _write_raw(path, *, full_sequences=False):
    columns = {col: ["a", "b", PAD_TOKEN, "unknown"] for col in STATIC_COLS}
    columns["user_id"] = ["a", "a", PAD_TOKEN, "b"]
    sequences = [["a", None] * 10, ["b"] * 20, [""] * 20, [PAD_TOKEN] * 20] if full_sequences else [
        ["a", None], ["b"] * 21, None, [PAD_TOKEN] * 20,
    ]
    columns.update({col: sequences for col in SEQ_COLS})
    columns.update({col: [[0.125, None], [0.7] * 20, [-0.25] * 20, []] for col in MM_COLS})
    columns.update({col: [1.0, 0.0, 0.125 + 0.01 * i, -1.0] for i, col in enumerate(LABEL_COLS)})
    pq.write_table(pa.table(columns), path)


def _assert_identical(left, right):
    assert left.keys() == right.keys()
    for name, tensor in left.items():
        other = right[name]
        if isinstance(tensor, dict):
            _assert_identical(tensor, other)
        else:
            assert tensor.shape == other.shape and tensor.dtype == other.dtype
            if tensor.dtype == torch.float32:
                tensor, other = tensor.view(torch.int32), other.view(torch.int32)
            assert torch.equal(tensor, other), name


@pytest.mark.parametrize("mode", ["hash", "vocab"])
def test_encoded_shards_match_raw_bit_for_bit(tmp_path, monkeypatch, mode):
    raw = tmp_path / "raw.parquet"
    _write_raw(raw)
    vocab_dir = tmp_path / "vocabs"
    if mode == "vocab":
        vocab_dir.mkdir()
        for col in [*STATIC_COLS, "user_id"]:
            (vocab_dir / f"{col}.json").write_text(json.dumps({PAD_TOKEN: 0, "a": 1, "b": 3}))
    directory = tmp_path / "encoded"
    monkeypatch.setattr(sys, "argv", [
        "prepare_encoded_shards.py", "--input-files", str(raw), "--output-dir", str(directory),
        "--mode", mode, "--vocab-dir", str(vocab_dir), "--max-rows", "3",
    ])
    prepare_encoded_shards.main()
    encoder = FeatureEncoder(mode=mode, vocab_dir=vocab_dir)
    metadata = json.loads((directory / "metadata.json").read_text())
    assert metadata["mode"] == mode
    assert metadata["source_files"] == [str(raw)]
    assert metadata["shards"] == [{"file": raw.name, "source_file": str(raw), "num_rows": 3}]
    assert metadata["vocab_sizes"] == encoder.get_vocab_sizes()
    assert json.loads((directory / "vocab_sizes.json").read_text()) == encoder.get_vocab_sizes()
    path = directory / raw.name
    assert pq.read_schema(path).equals(ENCODED_SCHEMA)
    assert pq.read_metadata(path).row_group(0).column(0).compression == "ZSTD"

    raw_batches = list(MACStreamingDataset([raw], encoder, batch_size=2))
    numeric = MACEncodedDataset([path], batch_size=2)
    assert len(numeric) == 2
    first, tail = numeric
    _assert_identical(first, raw_batches[0])
    truncated = {key: value[:1] if not isinstance(value, dict) else {
        view: labels[:1] for view, labels in value.items()
    } for key, value in raw_batches[1].items()}
    _assert_identical(tail, truncated)


def test_parallel_encoding_matches_sequential(tmp_path):
    paths = [tmp_path / name for name in ("train-19.pq", "train-19.parquet")]
    _write_raw(paths[0], full_sequences=True)
    _write_raw(paths[1])
    encoder = FeatureEncoder(hash_buckets=dict.fromkeys(STATIC_COLS, 8))
    full_batch, = pq.read_table(paths[0]).to_batches()
    columns = encode_raw_batch(full_batch, encoder)
    for col in SEQ_COLS:
        expected = [encoder.encode(col, row) for row in full_batch[col].to_pylist()]
        np.testing.assert_array_equal(columns[col], expected)

    sequential, parallel = tmp_path / "sequential", tmp_path / "parallel"
    expected = prepare_encoded_shards.prepare_shards(paths, sequential, encoder)
    actual = prepare_encoded_shards.prepare_shards(paths, parallel, encoder, workers=2)
    assert expected == actual
    assert actual["source_files"] == [str(path) for path in paths]
    assert [shard["file"] for shard in actual["shards"]] == [path.name for path in paths]
    for name in ("metadata.json", "vocab_sizes.json", *(path.name for path in paths)):
        assert (parallel / name).read_bytes() == (sequential / name).read_bytes()
    assert not list(parallel.glob("*.tmp"))

    with pytest.raises(FileNotFoundError):
        prepare_encoded_shards.prepare_shards([paths[0], tmp_path / "missing.parquet"], parallel, encoder, workers=2)
    assert not (parallel / "metadata.json").exists()
    assert not list(parallel.glob("*.tmp"))
    with pytest.raises(ValueError, match="vocab mode.*duplicate.*JSON dictionaries"):
        prepare_encoded_shards.prepare_shards(paths, parallel, FeatureEncoder("vocab", vocab_dir=tmp_path), workers=2)


def test_encoding_row_limit_keeps_sequential_path(tmp_path, monkeypatch):
    def unexpected_pool(*args, **kwargs):
        pytest.fail("Encoding with a global row limit must use the sequential path")

    monkeypatch.setattr(prepare_encoded_shards, "ProcessPoolExecutor", unexpected_pool)
    paths = [tmp_path / name for name in ("train-19.parquet", "train-18.parquet")]
    for path in paths:
        _write_raw(path)
    output = tmp_path / "encoded"
    metadata = prepare_encoded_shards.prepare_shards(paths, output, FeatureEncoder(), max_rows=5, workers=2)
    assert [shard["num_rows"] for shard in metadata["shards"]] == [4, 1]
    assert [pq.read_metadata(output / path.name).num_rows for path in paths] == [4, 1]


def test_slice_download_flags(monkeypatch, capsys):
    shards = [f"train/train-{day:02d}.parquet" for day in range(12, 20)]
    defaults = download_data.preset_files("slice_7d")
    assert len(defaults) == 26
    assert defaults == [*shards, "test/test.parquet", *(
        f"vocabs/{col}.json" for col in sorted(["user_id", *STATIC_COLS])
    )]
    assert download_data.preset_files("slice_7d", skip_vocabs=True) == [*shards, "test/test.parquet"]
    assert download_data.preset_files("slice_7d", skip_test=True) == [*shards, *defaults[9:]]
    assert download_data.preset_files("slice_7d", skip_vocabs=True, skip_test=True) == shards
    monkeypatch.setattr(sys, "argv", ["download_data.py", "--preset", "slice_7d", "--skip-vocabs", "--skip-test", "--dry-run"])
    download_data.main()
    assert capsys.readouterr().out.splitlines() == shards


@pytest.mark.parametrize(("arguments", "message"), [
    (["--batch-size-typo", "2048"], "unrecognized arguments"),
    (["--batch-siz", "2048"], "unrecognized arguments"),
    (["--eval-test"], "must be passed together"),
    (["--confirm-frozen-test"], "must be passed together"),
    (["--eval-test", "--confirm-frozen-test"], "requires --checkpoint"),
])
def test_train_cli_rejects_invalid_flags(arguments, message, capsys):
    with pytest.raises(SystemExit) as error:
        train.main(["--config", "unused.yaml", *arguments])
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_train_rejects_non_boolean_deterministic_yaml(tmp_path, capsys):
    config = tmp_path / "config.yaml"
    config.write_text("deterministic: 'false'\n")
    with pytest.raises(SystemExit) as error:
        train.main(["--config", str(config), "--deterministic"])
    assert error.value.code == 2
    assert "deterministic must be a boolean" in capsys.readouterr().err


def test_train_and_frozen_eval_are_separate(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    paths = [raw / f"{name}.parquet" for name in ("train-18", "train-19", "test")]
    for path in paths:
        _write_raw(path)
    encoded = tmp_path / "encoded"
    encoder = FeatureEncoder(hash_buckets=dict.fromkeys(STATIC_COLS, 8))
    prepare_encoded_shards.prepare_shards(paths[:2], encoded, encoder)
    # The training CLI must succeed before the frozen test shard is encoded.
    config = {
        "encoded_dir": str(encoded), "train_shards": [paths[0].name], "val_shards": [paths[1].name],
        "test_shards": ["frozen/test.parquet"], "model": "NATAL", "aux_views": ["first", "cartesian"],
        "device": "cpu", "batch_size": 3, "save_ckpt": True, "run_name": "fit",
        "allow_official_refit": True,
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(train, "RESULTS_DIR", tmp_path / "results")
    train.main(["--config", str(config_path), "--no-deterministic"])
    experiment_dir = train.RESULTS_DIR / "experiments"
    assert yaml.safe_load((experiment_dir / "fit/config.yaml").read_text())["deterministic"] is False
    assert not torch.are_deterministic_algorithms_enabled() and torch.backends.cudnn.benchmark
    trained = json.loads((experiment_dir / "fit/metrics.json").read_text())
    assert trained["train"]["steps"] == 2
    assert trained["train"]["num_samples"] == 4
    assert set(trained["validation"]) == {"last", "first"}
    assert "test" not in trained
    assert list((train.RESULTS_DIR / "runs/fit").glob("events.out.tfevents.*"))
    config_path.write_text(yaml.safe_dump(config | {"deterministic": False}))
    train.main(["--config", str(config_path), "--official-refit", "--run-name", "refit", "--deterministic"])
    assert yaml.safe_load((experiment_dir / "refit/config.yaml").read_text())["deterministic"] is True
    assert torch.are_deterministic_algorithms_enabled() and not torch.backends.cudnn.benchmark
    refit = json.loads((experiment_dir / "refit/metrics.json").read_text())
    assert refit["train"]["steps"] == 4
    assert refit["train"]["num_samples"] == 8
    assert "validation" not in refit and "test" not in refit

    prepare_encoded_shards.prepare_shards(paths[2:], encoded / "frozen", encoder)
    locked = experiment_dir / "refit/model.pt"
    config_path.write_text(yaml.safe_dump(config))
    train.main([
        "--config", str(config_path), "--eval-test", "--confirm-frozen-test",
        "--checkpoint", str(locked), "--run-name", "score",
    ])
    assert yaml.safe_load((experiment_dir / "score/config.yaml").read_text())["deterministic"] is True
    scored = json.loads((experiment_dir / "score/metrics.json").read_text())
    assert set(scored["test"]) == {"last", "first"}
    assert "train" not in scored and "validation" not in scored

    config["val_shards"] = config["test_shards"]
    config_path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="wrong split"):
        train.main(["--config", str(config_path)])
