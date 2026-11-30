"""Download selected files from the official MAC dataset."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.data.schema import AD_COLS, USER_COLS, USER_ID_COL

REPO_ID = "alimamaTech/MAC"
HUB_ENDPOINT = "https://huggingface.co"
REVISION = "b90bc07d1b3f8de1b5d488a03d17ebd6477aebdb"
FIRST_TRAIN_SHARD = {"local_dev": 19, "slice_7d": 12, "full": 0}


def preset_files(preset, *, skip_vocabs=False, skip_test=False):
    files = [f"train/train-{day:02d}.parquet" for day in range(FIRST_TRAIN_SHARD[preset], 20)]
    if not skip_test:
        files.append("test/test.parquet")
    if not skip_vocabs:
        files.extend(f"vocabs/{col}.json" for col in sorted([USER_ID_COL, *USER_COLS, *AD_COLS]))
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=FIRST_TRAIN_SHARD, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-vocabs", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    args = parser.parse_args()

    files = preset_files(args.preset, skip_vocabs=args.skip_vocabs, skip_test=args.skip_test)
    if args.dry_run:
        print("\n".join(files))
        return

    from huggingface_hub import hf_hub_download

    for filename in files:
        print(filename, flush=True)
        hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            endpoint=HUB_ENDPOINT,
            revision=REVISION,
            filename=filename,
            local_dir=ROOT / "data",
        )


if __name__ == "__main__":
    main()
