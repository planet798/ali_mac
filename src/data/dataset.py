"""Stream pre-batched tensors from raw MAC parquet shards."""

from itertools import islice

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset

from .encoder import FeatureEncoder
from .schema import (
    AD_COLS, ALL_COLS, LABEL_COLS, MM_COLS, SEQ_COLS, SEQ_LEN, USER_COLS, USER_ID_COL,
)

USER_GROUP_COL = "user_group_id"


def encode_raw_batch(batch, encoder):
    """Return encoded NumPy columns, keeping the first 20 values of each sequence."""
    columns = {USER_GROUP_COL: encoder.encode_user_group_id_arrow(batch[USER_ID_COL])}
    for col in USER_COLS + AD_COLS:
        columns[col] = encoder.encode_arrow(col, batch[col])
    for col in SEQ_COLS:
        sequences = batch[col]
        if _full_sequences(sequences):
            ids = encoder.encode_arrow(col, pc.list_flatten(sequences))
        else:
            tokens = []
            for sequence in sequences.to_pylist():
                sequence = (sequence or [])[:SEQ_LEN]
                tokens.extend(sequence)
                tokens.extend([None] * (SEQ_LEN - len(sequence)))
            ids = encoder.encode(col, tokens)
        columns[col] = ids.reshape(batch.num_rows, SEQ_LEN)
    for col in MM_COLS:
        sequences = batch[col]
        if _full_sequences(sequences):
            values = pc.list_flatten(sequences).to_numpy(zero_copy_only=False)
            values = values.reshape(batch.num_rows, SEQ_LEN)
        else:
            values = np.zeros((batch.num_rows, SEQ_LEN), dtype=np.float32)
            for row, sequence in enumerate(sequences.to_pylist()):
                sequence = (sequence or [])[:SEQ_LEN]
                values[row, :len(sequence)] = sequence
        columns[col] = values.astype(np.float32, copy=False)
    for col in LABEL_COLS:
        columns[col] = batch[col].to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    return columns


def _full_sequences(column):
    return not column.null_count and pc.all(pc.equal(pc.list_value_length(column), SEQ_LEN)).as_py()


def tensor_batch(columns):
    """Build the shared batch contract from raw-encoded or compact numeric columns."""
    weights = {col: torch.from_numpy(columns[col].copy()) for col in LABEL_COLS}
    return {
        USER_GROUP_COL: torch.from_numpy(columns[USER_GROUP_COL].copy()),
        "user_feats": torch.from_numpy(np.stack([columns[col] for col in USER_COLS], axis=1, dtype=np.int64)),
        "ad_feats": torch.from_numpy(np.stack([columns[col] for col in AD_COLS], axis=1, dtype=np.int64)),
        "seq_feats": torch.from_numpy(np.stack([columns[col] for col in SEQ_COLS], axis=1, dtype=np.int64)),
        "mm_feats": torch.from_numpy(np.stack([columns[col] for col in MM_COLS], axis=1)),
        "labels_bin": {col: (weight > 0).long() for col, weight in weights.items()},
        "labels_weight": weights,
    }


class MACStreamingDataset(IterableDataset):
    """Yield tensor batches for DataLoader(batch_size=None, num_workers=0)."""

    def __init__(
        self,
        parquet_paths: list[str],
        encoder: FeatureEncoder,
        batch_size: int = 4096,
        max_batches: int | None = None,
    ):
        self.parquet_paths = parquet_paths
        self.encoder = encoder
        self.batch_size = batch_size
        self.max_batches = max_batches

    def _record_batches(self):
        for path in self.parquet_paths:
            with pq.ParquetFile(path) as parquet:
                yield from parquet.iter_batches(batch_size=self.batch_size, columns=ALL_COLS)

    def __iter__(self):
        if torch.utils.data.get_worker_info() is not None:
            raise ValueError("MACStreamingDataset requires DataLoader(num_workers=0)")
        for batch in islice(self._record_batches(), self.max_batches):
            yield tensor_batch(encode_raw_batch(batch, self.encoder))
