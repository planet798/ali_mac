import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

from src.data.dataset import MACStreamingDataset
from src.data.encoder import FeatureEncoder
from src.data.schema import (
    AD_COLS,
    ALL_COLS,
    LABEL_COLS,
    MM_COLS,
    PAD_TOKEN,
    SEQ_COLS,
    SEQ_LEN,
    SEQ_TO_AD_COL,
    USER_COLS,
    USER_ID_COL,
)


def test_schema():
    assert len(set(ALL_COLS)) == len(ALL_COLS) == 26
    assert len(USER_COLS) == 6
    assert len(AD_COLS) == 10
    assert USER_ID_COL not in USER_COLS
    assert SEQ_TO_AD_COL == {
        "ad_feat0_seq": "ad_feat0",
        "ad_feat1_seq": "ad_feat1",
        "ad_feat2_seq": "ad_feat2",
    }
    assert len(MM_COLS) == 2
    assert LABEL_COLS == ["last", "first", "mta", "linear"]
    assert SEQ_LEN == 20


def test_hash_encoder():
    encoder = FeatureEncoder(hash_buckets={"ad_feat0": 8})
    tokens = [None, "", PAD_TOKEN, "a", "b", "中文"]
    encoded = encoder.encode("ad_feat0", tokens)
    np.testing.assert_array_equal(encoder.encode("ad_feat0_seq", tokens), encoded)
    np.testing.assert_array_equal(
        FeatureEncoder(hash_buckets={"ad_feat0": 8}).encode("ad_feat0", tokens), encoded
    )
    assert encoded.dtype == np.int64
    assert encoded[:3].tolist() == [0, 0, 0]
    assert np.all((encoded[3:] > 0) & (encoded[3:] < 8))
    sizes = encoder.get_vocab_sizes()
    assert set(sizes) == set(USER_COLS + AD_COLS)
    assert sizes["ad_feat0"] == 8
    user_ids = ["same", "other", "same", None, PAD_TOKEN]
    groups = encoder.encode_user_group_id(user_ids)
    np.testing.assert_array_equal(FeatureEncoder().encode_user_group_id(user_ids), groups)
    assert groups.dtype == np.int64
    assert groups[0] == groups[2] != groups[1]
    assert groups[3:].tolist() == [0, 0]


def test_vocab_encoder(tmp_path):
    encoder = FeatureEncoder(mode="vocab", vocab_dir=tmp_path)
    vocab = {PAD_TOKEN: 0, "known": 1, "sparse": 4}
    (tmp_path / "ad_feat0.json").write_text(json.dumps(vocab), encoding="utf-8")
    tokens = ["known", "sparse", "missing", None, "", PAD_TOKEN]
    assert encoder.encode("ad_feat0_seq", tokens).tolist() == [1, 4, 0, 0, 0, 0]

    (tmp_path / "user_id.json").write_text(json.dumps(vocab), encoding="utf-8")
    assert encoder.encode_user_group_id(tokens).tolist() == [1, 4, 0, 0, 0, 0]
    for col in USER_COLS + AD_COLS[1:]:
        (tmp_path / f"{col}.json").write_text('{"a": 1}', encoding="utf-8")
    assert encoder.get_vocab_sizes() == {
        **dict.fromkeys(USER_COLS + AD_COLS, 2),
        "ad_feat0": 5,
    }


def test_streaming_dataset(tmp_path):
    data = {col: ["a", "b", PAD_TOKEN] for col in USER_COLS + AD_COLS}
    data[USER_ID_COL] = ["same", "same", "other"]
    data.update({col: [["a"], ["b"] * 21, None] for col in SEQ_COLS})
    data.update({col: [[0.25], [0.5] * 21, []] for col in MM_COLS})
    data.update({col: [0.0, 0.25 + 0.125 * i, 1.0] for i, col in enumerate(LABEL_COLS)})
    path = tmp_path / "tiny.parquet"
    pq.write_table(pa.table(data), path, row_group_size=2)

    encoder = FeatureEncoder()
    dataset = MACStreamingDataset([str(path), str(path)], encoder, batch_size=2, max_batches=3)
    first, tail, second_file = list(DataLoader(dataset, batch_size=None, num_workers=0))
    assert set(first) == {
        "user_group_id", "user_feats", "ad_feats", "seq_feats", "mm_feats",
        "labels_bin", "labels_weight",
    }
    for batch, rows in [(first, 2), (tail, 1), (second_file, 2)]:
        for key, shape, dtype in [
            ("user_group_id", (rows,), torch.int64),
            ("user_feats", (rows, 6), torch.long),
            ("ad_feats", (rows, 10), torch.long),
            ("seq_feats", (rows, 3, 20), torch.long),
            ("mm_feats", (rows, 2, 20), torch.float32),
        ]:
            assert batch[key].shape == shape
            assert batch[key].dtype == dtype
        assert set(batch["labels_weight"]) == set(batch["labels_bin"]) == set(LABEL_COLS)
        for col in LABEL_COLS:
            weight, binary = batch["labels_weight"][col], batch["labels_bin"][col]
            assert weight.shape == binary.shape == (rows,)
            assert weight.dtype == torch.float32
            assert binary.dtype == torch.long
            assert torch.equal(binary, (weight > 0).long())

    assert first["user_group_id"][0] == first["user_group_id"][1]
    assert first["user_group_id"][0] != tail["user_group_id"][0]
    for i, col in enumerate(LABEL_COLS):
        assert first["labels_weight"][col].tolist() == [0.0, 0.25 + 0.125 * i]
    assert torch.equal(first["seq_feats"][:, :, 0], first["ad_feats"][:, :3])
    assert torch.count_nonzero(first["seq_feats"][0, :, 1:]) == 0
    assert torch.all(first["seq_feats"][1] == first["ad_feats"][1, :3, None])
    assert torch.count_nonzero(tail["seq_feats"]) == 0
    assert torch.all(first["mm_feats"][0, :, 0] == 0.25)
    assert torch.count_nonzero(first["mm_feats"][0, :, 1:]) == 0
    assert torch.all(first["mm_feats"][1] == 0.5)
    assert torch.count_nonzero(tail["mm_feats"]) == 0
