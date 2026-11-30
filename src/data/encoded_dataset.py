"""Read compact, numeric MAC parquet batches without a vocabulary encoder."""

from itertools import islice
from math import ceil

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from torch.utils.data import IterableDataset, get_worker_info

from .dataset import USER_GROUP_COL, tensor_batch
from .schema import AD_COLS, LABEL_COLS, MM_COLS, SEQ_COLS, SEQ_LEN, USER_COLS

ENCODED_SCHEMA = pa.schema([
    (USER_GROUP_COL, pa.int64()),
    *((col, pa.int32()) for col in USER_COLS + AD_COLS),
    *((col, pa.list_(pa.int32(), SEQ_LEN)) for col in SEQ_COLS),
    *((col, pa.list_(pa.float32(), SEQ_LEN)) for col in MM_COLS),
    *((col, pa.float32()) for col in LABEL_COLS),
])


class MACEncodedDataset(IterableDataset):
    """Yield the raw dataset's tensor contract from numeric Arrow batches."""

    def __init__(self, parquet_paths, batch_size=4096, max_batches=None, *, skip_batches=0):
        self.parquet_paths = parquet_paths
        self.batch_size = batch_size
        self.max_batches = max_batches
        self.skip_batches = skip_batches

    def __len__(self):
        # Each shard yields its own final partial batch.
        batches = sum(
            ceil(pq.read_metadata(path).num_rows / self.batch_size) for path in self.parquet_paths
        )
        remaining = max(0, batches - self.skip_batches)
        return remaining if self.max_batches is None else min(remaining, self.max_batches)

    def _record_batches(self):
        for path in self.parquet_paths:
            with pq.ParquetFile(path) as parquet:
                if not parquet.schema_arrow.equals(ENCODED_SCHEMA):
                    raise ValueError(f"{path} does not match the encoded MAC schema")
                yield from parquet.iter_batches(batch_size=self.batch_size, columns=ENCODED_SCHEMA.names)

    def __iter__(self):
        if get_worker_info() is not None:
            raise ValueError("MACEncodedDataset requires DataLoader(num_workers=0)")
        stop = None if self.max_batches is None else self.skip_batches + self.max_batches
        for batch in islice(self._record_batches(), self.skip_batches, stop):
            columns = {}
            for name, column in zip(batch.schema.names, batch.columns):
                if pa.types.is_fixed_size_list(column.type):
                    columns[name] = pc.list_flatten(column).to_numpy().reshape(batch.num_rows, SEQ_LEN)
                else:
                    columns[name] = column.to_numpy()
            yield tensor_batch(columns)
