"""Stream five real MAC batches and train a small CUDA smoke model."""

from pathlib import Path
import sys
from time import perf_counter

import psutil
import torch
from torch import nn
from torch.utils.data import DataLoader
import yaml

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.data.dataset import MACStreamingDataset
from src.data.encoder import FeatureEncoder
from src.data.schema import AD_COLS, LABEL_COLS, USER_COLS

MIB = 1024 ** 2


class SmokeModel(nn.Module):
    def __init__(self, vocab_sizes, embedding_dim):
        super().__init__()
        self.embeddings = nn.ModuleList(
            nn.Embedding(vocab_sizes[col], embedding_dim, padding_idx=0)
            for col in USER_COLS + AD_COLS
        )
        self.head = nn.Linear(embedding_dim, 1)

    def forward(self, user_feats, ad_feats):
        features = torch.cat((user_feats, ad_feats), dim=1)
        embedded = torch.stack(
            [embedding(features[:, i]) for i, embedding in enumerate(self.embeddings)], dim=1
        )
        return self.head(embedded.mean(dim=1)).squeeze(1)


def print_first_batch(batch):
    for key, value in batch.items():
        entries = value.items() if isinstance(value, dict) else [(None, value)]
        for name, tensor in entries:
            label = f"{key}.{name}" if name is not None else key
            print(f"{label}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}")

    for col in LABEL_COLS:
        labels = batch["labels_bin"][col]
        weights = batch["labels_weight"][col][labels.bool()]
        ratio = labels.float().mean().item()
        stats = (
            f"{weights.min().item():.8g}/{weights.mean().item():.8g}/{weights.max().item():.8g}"
            if weights.numel() else "n/a"
        )
        print(f"{col}: positive_ratio={ratio:.8f}, nonzero_weight_min/mean/max={stats}")
    mm = batch["mm_feats"]
    valid = mm[~mm.isnan()]
    bounds = f"{valid.min().item():.8g}/{valid.max().item():.8g}" if valid.numel() else "n/a"
    print(f"mm_feats: min/max={bounds}, NaN_count={mm.isnan().sum().item()}")


def main():
    with (ROOT / "configs/local_smoke.yaml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not torch.cuda.is_available():
        raise RuntimeError("The Phase 0 smoke test requires CUDA")
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, GPU {torch.cuda.get_device_name(0)}")
    torch.manual_seed(config["seed"])
    torch.cuda.reset_peak_memory_stats()
    encoder = FeatureEncoder(**config["encoder"])
    dataset = MACStreamingDataset(
        [str(ROOT / path) for path in config["parquet_paths"]],
        encoder,
        batch_size=config["batch_size"],
        max_batches=config["max_batches"],
    )
    loader = DataLoader(dataset, batch_size=None, num_workers=0)
    model = SmokeModel(encoder.get_vocab_sizes(), config["embedding_dim"]).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    criterion = nn.BCEWithLogitsLoss()

    torch.cuda.synchronize()
    started = perf_counter()
    samples = steps = 0
    for batch in loader:
        if steps == 0:
            print_first_batch(batch)
        target = batch["labels_bin"]["last"].to(device="cuda", dtype=torch.float32)
        optimizer.zero_grad()
        logits = model(batch["user_feats"].cuda(), batch["ad_feats"].cuda())
        loss = criterion(logits, target)
        loss.backward()
        optimizer.step()
        steps += 1
        samples += target.numel()
        print(f"step {steps}: samples={target.numel()}, loss={loss.item():.8f}")

    torch.cuda.synchronize()
    elapsed = perf_counter() - started
    if steps != config["max_batches"]:
        raise RuntimeError(f"Expected {config['max_batches']} batches, got {steps}")
    print(f"Peak RSS RAM: {getattr(psutil.Process().memory_info(), 'peak_wset', psutil.Process().memory_info().rss) / MIB:.2f} MiB")
    print(f"Peak GPU allocated: {torch.cuda.max_memory_allocated() / MIB:.2f} MiB")
    print(f"Peak GPU reserved: {torch.cuda.max_memory_reserved() / MIB:.2f} MiB")
    print(f"Streaming + training throughput: {samples / elapsed:.2f} samples/sec ({samples} samples, {elapsed:.3f} s)")


if __name__ == "__main__":
    main()
