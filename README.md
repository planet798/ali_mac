# MAC CVR Phase 0

The local pipeline streams MAC parquet batches and keeps both binary conversion
labels and continuous attribution weights. The CUDA smoke test trains a small
embedding model for five steps. The official PyMAL checkout lives in the
gitignored `reference/PyMAL/` directory. Project code lives in `src/` and `scripts/`.

## Run on Windows

```powershell
conda create -n mac_cvr python=3.10 pip -y
conda activate mac_cvr
python -m pip install -r requirements.txt
python scripts/download_data.py --preset local_dev --dry-run
python scripts/download_data.py --preset local_dev
pytest -v tests/test_phase0_data.py
python scripts/smoke_test_phase0.py
```

`local_dev` fetches the last training shard, the test shard, and 17 vocab files
(about 7.4 GB). The larger `slice_7d` and `full` presets are for cloud runs.
The local smoke configuration uses hashing and never opens the vocab JSONs.
Vocab mode loads dictionaries on demand. Use a higher-memory machine when
encoding with the official large vocabularies. Avoid running PyMAL's
`preprocess.py` on this machine.

## Phase 2A

Run the tests and the six-model CUDA smoke from the repository root.

```powershell
conda run -n mac_cvr pytest -v
conda run --no-capture-output -n mac_cvr python -u scripts/smoke_test_phase2.py
```

The smoke encodes 20,480 rows from `train-19` and uses five disjoint batches
each for training and validation. To run one model directly, first prepare the
local slice with `python scripts/prepare_encoded_shards.py --preset local_dev
--config configs/phase2_local_smoke.yaml --max-rows 20480`, then run
`python scripts/train.py --config configs/phase2_local_smoke.yaml --model BASE`.

### Cloud runs

Use the same config for encoding and training.

| Preset | Config | Training days | Validation |
| --- | --- | --- | --- |
| `slice_7d` | `configs/phase2_slice7d_colab.yaml` | `train-12` through `train-18` | `train-19` |
| `full` | `configs/phase2_full21d_cloud.yaml` | `train-00` through `train-18` | `train-19` |

```bash
python scripts/download_data.py --preset slice_7d --skip-vocabs --skip-test
python scripts/prepare_encoded_shards.py --preset slice_7d --config configs/phase2_slice7d_colab.yaml --workers 2
python scripts/train.py --config configs/phase2_slice7d_colab.yaml --run-name slice7d_moae
```

`--skip-vocabs` omits vocab JSONs and `--skip-test` omits the frozen test shard.
`--workers` defaults to 1. Multiple workers process separate hash-mode shards
when no row limit is set. Training defaults to deterministic algorithms. Use
`--no-deterministic` to benchmark with that setting disabled.

Training reads numeric parquet and small encoding manifests. Hash encoding
requires no vocab dictionaries. Colab's hash tables contain 4,800,512 rows,
about 1.14 GiB for float32 weights, gradients and Adam moments. Activations,
optimizer temporaries and CUDA overhead use additional VRAM. Full vocab
**encoding** caches the official dictionaries for the duration of the job and
needs a high-RAM machine. Use 16 GiB or more as a starting allocation for
encoding. The training job uses only the emitted vocabulary sizes.

After choosing settings on `train-19`, use `--official-refit --save-ckpt` with
the full-cloud config to fit `train-00` through `train-19` in order. Frozen
test scoring is a separate checkpoint-only run that requires `--eval-test`
and `--confirm-frozen-test`. Prepare the frozen shard explicitly with
`--input-files data/test/test.parquet`, the same config, and `--output-dir`
set to its `encoded_dir/frozen` directory. For scoring, use the same model and
view settings as the checkpoint and pass its path with `--checkpoint`.

Metrics, resolved settings and optional model weights are written to
`results/experiments/<run_name>/`. TensorBoard events are written to
`results/runs/<run_name>/`.
