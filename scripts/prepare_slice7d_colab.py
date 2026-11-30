"""Prepare the eight Phase 2B shards one at a time and resume from verified manifests."""

import argparse
import json
import os
from pathlib import Path, PureWindowsPath
from shutil import rmtree
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.download_data import HUB_ENDPOINT, REPO_ID, REVISION, preset_files
from scripts.phase2b_io import copy_atomic
from scripts.prepare_encoded_shards import _prepare_shard, write_shard_manifest
from src.data.encoded_dataset import ENCODED_SCHEMA
from src.data.encoder import FeatureEncoder

COLAB_CONFIG = ROOT / "configs/phase2_slice7d_colab.yaml"
HUB_FILES = {
    day: name for day, name in enumerate(preset_files("slice_7d", skip_vocabs=True, skip_test=True), 12)
}
# File sizes from the train tree at the pinned revision; the encoded ratio is an estimate.
RAW_BYTES = (2803890563, 2758482917, 2790252551, 2863177650, 2806482246, 2981551266, 3245791381, 3250905217)


def _verified_parquet(path, rows):
    try:
        with pq.ParquetFile(path) as shard:
            return shard.metadata.num_rows == rows and shard.schema_arrow.equals(ENCODED_SCHEMA)
    except (OSError, pa.ArrowInvalid):
        return False


def _read_shards(directory, encoder):
    manifest_path = directory / "metadata.json"
    if not manifest_path.exists():
        return {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("mode") != encoder.mode or manifest.get("hash_buckets") != encoder.get_vocab_sizes():
        raise ValueError(f"{manifest_path} uses different encoding settings. Choose a fresh encoded directory.")
    names = {Path(filename).name for filename in HUB_FILES.values()}
    return {
        entry["file"]: entry for entry in manifest["shards"]
        if entry["file"] in names and PureWindowsPath(entry["source_file"]).name == entry["file"]
        and _verified_parquet(directory / entry["file"], entry["num_rows"])
    }


def _publish(directory, encoder, shards):
    write_shard_manifest(directory, encoder, [shards[name] for name in sorted(shards)])


def _remove_owned_dir(path, parent):
    resolved = path.resolve()
    if resolved.parent != parent.resolve() or resolved.name != path.name:
        raise ValueError(f"Refusing to remove a directory outside its managed location: {path}")
    if path.exists():
        rmtree(path)


def _download_shard(filename, download_dir, cache_dir):
    # Keep Hub and Xet scratch space inside this job's managed cache.
    os.environ["HF_XET_CACHE"] = str(cache_dir / "xet")
    os.environ["HF_XET_CHUNK_CACHE_SIZE_BYTES"] = "0"
    from huggingface_hub import hf_hub_download

    print(f"Downloading {filename} at {REVISION[:8]}", flush=True)
    return Path(hf_hub_download(
        repo_id=REPO_ID, repo_type="dataset", endpoint=HUB_ENDPOINT, revision=REVISION,
        filename=filename, local_dir=download_dir, cache_dir=cache_dir / "hub",
    ))


def _encode_verified(raw, output_dir, encoder):
    staging = output_dir / ".phase2b-stage"
    _remove_owned_dir(staging, output_dir)
    staging.mkdir(parents=True)
    try:
        rows = pq.read_metadata(raw).num_rows
        entry = _prepare_shard(raw, staging, encoder)
        staged = staging / raw.name
        if entry["num_rows"] != rows or not _verified_parquet(staged, rows):
            raise ValueError(f"Encoded parquet verification failed for {raw.name}")
        staged.replace(output_dir / raw.name)
        return entry
    finally:
        _remove_owned_dir(staging, output_dir)


def prepare_slice(args, encoder, parser):
    raw_dir, encoded_dir = args.raw_dir.resolve(), args.encoded_dir.resolve()
    sync_dir = args.sync_encoded_dir.resolve() if args.sync_encoded_dir else None
    if encoded_dir == raw_dir or sync_dir in (raw_dir, encoded_dir):
        parser.error("Raw, encoded, and sync directories must be distinct")
    managed_downloads = raw_dir / ".phase2b-downloads" / REVISION[:8]
    cache_parent = args.hf_cache_dir.resolve() if args.hf_cache_dir else managed_downloads
    cache_dir = cache_parent / f"phase2b-cache-{REVISION[:8]}"
    local = _read_shards(encoded_dir, encoder)
    remote = _read_shards(sync_dir, encoder) if sync_dir else {}
    if args.dry_run:
        raw_sizes = [RAW_BYTES[day - 12] for day in args.days]
        encoded_size = sum(raw_sizes) * 0.35
        peak = encoded_size + (max(raw_sizes) if args.cleanup_raw else sum(raw_sizes))
        print(f"Phase 2B shard plan ({args.workers} Arrow encoding threads, one shard at a time)")
        for day in args.days:
            filename = HUB_FILES[day]
            name = Path(filename).name
            if name in local:
                action = "skip verified local encoding"
            elif name in remote:
                action = "restore verified Drive encoding"
            elif (raw_dir / name).is_file():
                action = "encode existing raw shard (keep raw)"
            else:
                action = "download, encode, verify" + (", clean managed raw/cache" if args.cleanup_raw else "")
            print(f"  {filename}  {action}")
        print(f"Estimated encoded size: {encoded_size / 1e9:.2f} GB")
        print(f"Estimated peak from an empty workspace: {peak / 1e9:.2f} GB")
        if not args.cleanup_raw:
            print(f"Estimated peak with --cleanup-raw: {(encoded_size + max(raw_sizes)) / 1e9:.2f} GB")
        return

    pa.set_cpu_count(args.workers)
    _remove_owned_dir(encoded_dir / ".phase2b-stage", encoded_dir)
    for day in args.days:
        filename = HUB_FILES[day]
        name = Path(filename).name
        download_dir = managed_downloads / Path(name).stem
        if name in local:
            print(f"Skipping {name} (verified local encoding)", flush=True)
        elif name in remote:
            encoded_dir.mkdir(parents=True, exist_ok=True)
            copy_atomic(sync_dir / name, encoded_dir / name)
            if not _verified_parquet(encoded_dir / name, remote[name]["num_rows"]):
                raise ValueError(f"Restored parquet verification failed for {name}")
            local[name] = remote[name]
            _publish(encoded_dir, encoder, local)
            print(f"Restored {name} from {sync_dir}", flush=True)
        else:
            raw = raw_dir / name
            if not raw.is_file():
                raw = _download_shard(filename, download_dir, cache_dir)
            local[name] = _encode_verified(raw, encoded_dir, encoder)
            # A downloaded file's local pathname disappears after cleanup.
            if raw != raw_dir / name:
                local[name]["source_file"] = filename
            _publish(encoded_dir, encoder, local)

        if args.cleanup_raw:
            _remove_owned_dir(download_dir, managed_downloads)
            _remove_owned_dir(cache_dir, cache_parent)

        if sync_dir and name not in remote:
            sync_dir.mkdir(parents=True, exist_ok=True)
            copy_atomic(encoded_dir / name, sync_dir / name)
            if not _verified_parquet(sync_dir / name, local[name]["num_rows"]):
                raise ValueError(f"Synced parquet verification failed for {name}")
            remote[name] = local[name]
            _publish(sync_dir, encoder, remote)
            print(f"Synced {name} to {sync_dir}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=COLAB_CONFIG)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/train")
    parser.add_argument("--encoded-dir", type=Path, help="Override the encoded directory in the config")
    parser.add_argument("--hf-cache-dir", type=Path, help="Parent of the job's disposable Hugging Face cache")
    parser.add_argument("--days", nargs="+", type=int, choices=HUB_FILES, default=list(HUB_FILES))
    parser.add_argument("--workers", type=int, default=2, help="Arrow threads per shard (shards run sequentially)")
    parser.add_argument("--cleanup-raw", action="store_true")
    parser.add_argument("--sync-encoded-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    args.days = sorted(set(args.days))
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["encoder"]["mode"] != "hash":
        parser.error("The slice_7d shard builder requires hash encoding")
    args.encoded_dir = args.encoded_dir or ROOT / config["encoded_dir"]
    prepare_slice(args, FeatureEncoder(**config["encoder"]), parser)


if __name__ == "__main__":
    main()
