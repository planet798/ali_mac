"""Chronological one-epoch training and full-split metrics for Phase 2."""

import os
import random
from time import perf_counter

import numpy as np
import psutil
import torch
from torch.optim.lr_scheduler import ConstantLR, LinearLR, SequentialLR

from src.eval.metrics import evaluate_predictions

from .losses import compute_mal_loss

MIB = 1024 ** 2
MODEL_INPUTS = ("user_feats", "ad_feats", "mm_feats", "seq_feats")


def set_seed(seed: int, deterministic: bool = True):
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(deterministic)


def _forward(model, batch, device, amp):
    inputs = [batch[name].to(device) for name in MODEL_INPUTS]
    with torch.amp.autocast("cuda", enabled=amp):
        return model(*inputs)


@torch.inference_mode()
def evaluate(model, dataset, device, amp=False):
    model.eval()
    views = [view for view in model.views if view != "cartesian"]
    users = []
    labels = {view: [] for view in views}
    probabilities = {view: [] for view in views}
    for batch in dataset:
        logits = _forward(model, batch, device, amp)
        users.append(batch["user_group_id"].numpy())
        for view in views:
            labels[view].append(batch["labels_bin"][view].numpy().astype(np.int8))
            probabilities[view].append(logits[view].float().softmax(dim=1)[:, 1].cpu().numpy())
    all_users = np.concatenate(users)
    return {
        view: evaluate_predictions(all_users, np.concatenate(labels[view]), np.concatenate(probabilities[view]))
        for view in views
    }


def peak_memory(device):
    if os.name == "nt":
        rss = psutil.Process().memory_info().peak_wset / MIB
    else:
        import resource
        import sys

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss = peak / (MIB if sys.platform == "darwin" else 1024)
    return {
        "peak_rss_mib": rss,
        "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated(device) / MIB if device.type == "cuda" else 0.0,
        "peak_gpu_reserved_mib": torch.cuda.max_memory_reserved(device) / MIB if device.type == "cuda" else 0.0,
    }


class MALTrainer:
    """Fit a model on ordered, pre-batched shards and log one epoch."""

    def __init__(
        self, model, device, writer, *, lr, lamda, amp=False, emb_lr_mult=10.0,
        warmup_ratio=0.05, log_every=100,
    ):
        self.model = model
        self.device = device
        self.writer = writer
        self.lamda = lamda
        self.amp = amp
        self.warmup_ratio = warmup_ratio
        self.log_every = log_every
        self.optimizer = torch.optim.Adam([
            {"params": model.embedding_parameters(), "lr": lr * emb_lr_mult},
            {"params": model.dense_parameters(), "lr": lr},
        ])
        self.scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def train(self, dataset):
        total_steps = len(dataset)
        warmup_steps = max(1, int(total_steps * self.warmup_ratio))
        warmup = LinearLR(self.optimizer, start_factor=0.0001, total_iters=warmup_steps)
        constant = ConstantLR(self.optimizer, factor=1.0)
        scheduler = SequentialLR(self.optimizer, [warmup, constant], [warmup_steps])

        self.model.train()
        started = perf_counter()
        rows = total_loss = 0
        for step, batch in enumerate(dataset, start=1):
            self.optimizer.zero_grad(set_to_none=True)
            logits = _forward(self.model, batch, self.device, self.amp)
            labels = {view: targets.to(self.device) for view, targets in batch["labels_bin"].items()}
            with torch.amp.autocast("cuda", enabled=self.amp):
                loss, main_loss, aux_losses = compute_mal_loss(
                    logits, labels, self.model.main_view, self.model.aux_views, self.lamda
                )
            self.scaler.scale(loss).backward()
            scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scaler.get_scale() >= scale:
                scheduler.step()

            batch_rows = batch["user_group_id"].numel()
            loss_value = loss.item()
            rows += batch_rows
            total_loss += loss_value * batch_rows
            self.writer.add_scalar("train/loss", loss_value, step)
            self.writer.add_scalar("train/main_loss", main_loss.item(), step)
            for view, aux_loss in aux_losses.items():
                self.writer.add_scalar(f"train/{view}_loss", aux_loss.item(), step)
            if step == 1 or step % self.log_every == 0 or step == total_steps:
                speed = rows / (perf_counter() - started)
                print(f"Train {step}/{total_steps}  loss={loss_value:.6f}  {speed:,.2f} samples/sec", flush=True)
        elapsed = perf_counter() - started
        return {
            "loss": total_loss / rows, "steps": total_steps, "num_samples": rows,
            "seconds": elapsed, "samples_per_second": rows / elapsed,
        }
