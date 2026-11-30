"""Encode MAC categorical features and user IDs."""

from functools import partial
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .schema import AD_COLS, PAD_TOKEN, SEQ_TO_AD_COL, USER_COLS, USER_ID_COL

STATIC_COLS = USER_COLS + AD_COLS
DEFAULT_HASH_BUCKETS = {
    **dict.fromkeys(STATIC_COLS, 1024),
    "ad_feat0": 65536,
    "ad_feat2": 32768,
    "context_feat0": 65536,
}


def _encode_dictionary(array, encode_tokens):
    if len(array) == 0:
        return np.empty(0, dtype=np.int64)
    if pa.types.is_null(array.type):
        return np.zeros(len(array), dtype=np.int64)
    if pa.types.is_dictionary(array.type):
        # Re-encode with fresh indices so the null sentinel fits even if the
        # input dictionary uses a narrow index type.
        array = pc.dictionary_decode(array)
    if isinstance(array, pa.ChunkedArray):
        array = array.combine_chunks()

    encoded = pc.dictionary_encode(array)
    dict_ids = encode_tokens(encoded.dictionary.to_pylist())
    if encoded.null_count == 0:
        return dict_ids[encoded.indices.to_numpy(zero_copy_only=False)]

    lut = np.empty(len(dict_ids) + 1, dtype=np.int64)
    lut[:-1] = dict_ids
    lut[-1] = 0
    indices = pc.fill_null(encoded.indices, len(dict_ids)).to_numpy(zero_copy_only=False)
    return lut[indices]


class FeatureEncoder:
    """Reserve embedding index zero for padding and unknown categories."""

    def __init__(
        self,
        mode: str = "hash",
        *,
        hash_buckets: dict[str, int] | None = None,
        vocab_dir: str | Path | None = None,
    ):
        if mode not in ("hash", "vocab"):
            raise ValueError(f"Unknown encoder mode: {mode}")
        if mode == "vocab" and vocab_dir is None:
            raise ValueError("vocab mode requires vocab_dir")
        self.mode = mode
        self._buckets = DEFAULT_HASH_BUCKETS | (hash_buckets or {})
        if self._buckets.keys() != DEFAULT_HASH_BUCKETS.keys() or any(
            type(size) is not int or size < 2 for size in self._buckets.values()
        ):
            raise ValueError("hash_buckets must map static columns to integers >= 2")
        self._vocab_dir = Path(vocab_dir) if mode == "vocab" else None
        self._vocabs = {}
        self._vocab_sizes = {}

    def _load_vocab(self, col):
        if col not in self._vocabs:
            with (self._vocab_dir / f"{col}.json").open(encoding="utf-8") as file:
                vocab = json.load(file)
            self._vocabs[col] = vocab
            self._vocab_sizes[col] = max(vocab.values(), default=0) + 1
        return self._vocabs[col]

    def encode(self, col: str, values: list[str | None]) -> np.ndarray:
        """Encode B tokens as int64 [B], sharing IDs for sequences and their ad columns."""
        col = SEQ_TO_AD_COL.get(col, col)
        if self.mode == "hash":
            span = self._buckets[col] - 1
            ids = (
                1 + zlib.crc32(token.encode("utf-8")) % span
                if token and token != PAD_TOKEN else 0
                for token in values
            )
        else:
            vocab = self._load_vocab(col)
            ids = (
                vocab.get(token, 0) if token and token != PAD_TOKEN else 0
                for token in values
            )
        return np.fromiter(ids, dtype=np.int64, count=len(values))

    def encode_arrow(self, col: str, array: pa.Array) -> np.ndarray:
        """Encode each distinct Arrow token once, then gather its int64 ID."""
        return _encode_dictionary(array, partial(self.encode, col))

    def get_vocab_sizes(self) -> dict[str, int]:
        """Return the embedding row count for each of the 16 static columns."""
        if self.mode == "hash":
            return self._buckets.copy()
        for col in STATIC_COLS:
            self._load_vocab(col)
        return {col: self._vocab_sizes[col] for col in STATIC_COLS}

    def encode_user_group_id(self, user_ids: list[str | None]) -> np.ndarray:
        """Return int64 [B] GAUC groups from signed hashes or user vocab IDs."""
        if self.mode == "vocab":
            return self.encode(USER_ID_COL, user_ids)
        ids = (
            int.from_bytes(
                hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(),
                "little",
                signed=True,
            )
            if token and token != PAD_TOKEN else 0
            for token in user_ids
        )
        return np.fromiter(ids, dtype=np.int64, count=len(user_ids))

    def encode_user_group_id_arrow(self, array: pa.Array) -> np.ndarray:
        """Encode distinct Arrow user IDs and gather their int64 GAUC groups."""
        return _encode_dictionary(array, self.encode_user_group_id)
