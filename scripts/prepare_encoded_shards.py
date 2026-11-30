"""Convert local MAC parquet shards to compact model-ready parquet files."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.download_data import FIRST_TRAIN_SHARD
from src.data.dataset import encode_raw_batch
from src.data.encoded_dataset import ENCODED_SCHEMA
from src.data.encoder import FeatureEncoder
from src.data.schema import ALL_COLS, SEQ_LEN

ENCODING_BATCH_SIZE = 65536


def _prepare_shard(path, output_dir, encoder, max_rows=None, *, invalidate_manifest=False):
    output_path = output_dir / path.name
    with NamedTemporaryFile(suffix=".parquet.tmp", dir=output_dir, delete=False) as temp:
        temp_path = Path(temp.name)
    num_rows = 0
    try:
        with pq.ParquetFile(path) as raw, pq.ParquetWriter(
            temp_path, ENCODED_SCHEMA, compression="zstd"
        ) as writer:
            for batch in raw.iter_batches(batch_size=ENCODING_BATCH_SIZE, columns=ALL_COLS):
                if max_rows is not None:
                    batch = batch.slice(0, max_rows - num_rows)
                columns = encode_raw_batch(batch, encoder)
                arrays = []
                for field in ENCODED_SCHEMA:
                    values = columns[field.name]
                    if pa.types.is_fixed_size_list(field.type):
                        flat = pa.array(values.ravel(), type=field.type.value_type)
                        arrays.append(pa.FixedSizeListArray.from_arrays(flat, SEQ_LEN))
                    else:
                        arrays.append(pa.array(values, type=field.type))
                writer.write_batch(pa.RecordBatch.from_arrays(arrays, schema=ENCODED_SCHEMA))
                num_rows += batch.num_rows
                if num_rows == max_rows:
                    break
        if invalidate_manifest:
            (output_dir / "metadata.json").unlink(missing_ok=True)
        temp_path.replace(output_path)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Encoded {num_rows:,} rows from {path.name} to {output_path}", flush=True)
    return {"file": output_path.name, "source_file": str(path), "num_rows": num_rows}


def prepare_shards(input_files, output_dir, encoder, *, max_rows=None, workers=1):
    """Write one ZSTD parquet per input, with an optional global row limit."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be an integer >= 1")
    if workers > 1 and encoder.mode == "vocab":
        raise ValueError("workers > 1 is unavailable in vocab mode: processes duplicate multi-GB JSON dictionaries in RAM")
    paths = [Path(path).resolve() for path in input_files]
    output_dir = Path(output_dir).resolve()
    if len({path.name for path in paths}) != len(paths):
        raise ValueError("Input shards must have distinct filenames")
    if any(path == output_dir / path.name for path in paths):
        raise ValueError("Output shards must be separate from the raw input shards")
    output_dir.mkdir(parents=True, exist_ok=True)
    if workers > 1 and len(paths) > 1 and max_rows is None:
        # Any worker can replace its shard first. Invalidate before dispatch.
        (output_dir / "metadata.json").unlink(missing_ok=True)
        encode = partial(_prepare_shard, output_dir=output_dir, encoder=encoder)
        with ProcessPoolExecutor(max_workers=min(workers, len(paths))) as pool:
            shards = list(pool.map(encode, paths))
    else:
        shards = []
        remaining = max_rows
        for path in paths:
            if remaining == 0:
                break
            shard = _prepare_shard(path, output_dir, encoder, remaining, invalidate_manifest=not shards)
            shards.append(shard)
            if remaining is not None:
                remaining -= shard["num_rows"]

    return write_shard_manifest(output_dir, encoder, shards)


def write_shard_manifest(output_dir, encoder, shards):
    """Publish metadata last so it describes only verified, published shards."""
    vocab_sizes = encoder.get_vocab_sizes()
    metadata = {
        "mode": encoder.mode,
        "vocab_sizes": vocab_sizes,
        "source_files": [shard["source_file"] for shard in shards],
        "shards": shards,
    }
    if encoder.mode == "hash":
        metadata["hash_buckets"] = vocab_sizes
    for name, value in [("vocab_sizes.json", vocab_sizes), ("metadata.json", metadata)]:
        path = output_dir / name
        temp_path = path.with_suffix(".json.tmp")
        try:
            temp_path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--preset", choices=FIRST_TRAIN_SHARD)
    inputs.add_argument("--input-files", nargs="+", type=Path)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--config", type=Path, help="Use encoder and encoded_dir from a Phase 2 config")
    parser.add_argument("--mode", choices=("hash", "vocab"))
    parser.add_argument("--vocab-dir", type=Path)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8")) if args.config else {}
    output_dir = args.output_dir or config.get("encoded_dir")
    if output_dir is None:
        parser.error("--output-dir or a config with encoded_dir is required")
    if args.max_rows is not None and args.max_rows < 1:
        parser.error("--max-rows must be positive")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    paths = args.input_files or [
        args.data_dir / "train" / f"train-{day:02d}.parquet"
        for day in range(FIRST_TRAIN_SHARD[args.preset], 20)
    ]
    encoder_options = config.get("encoder", {})
    mode = args.mode or encoder_options.get("mode", "hash")
    encoder = FeatureEncoder(
        mode, hash_buckets=encoder_options.get("hash_buckets") if mode == "hash" else None,
        vocab_dir=args.vocab_dir or encoder_options.get("vocab_dir") or args.data_dir / "vocabs",
    )
    prepare_shards(paths, output_dir, encoder, max_rows=args.max_rows, workers=args.workers)


if __name__ == "__main__":
    main()
