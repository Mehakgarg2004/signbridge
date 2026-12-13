"""Train the sign classifier.

    python -m signbridge.train --config configs/default.yaml [--set train.epochs=50 ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from .data import KeypointDataset, pad_collate, read_manifest
from .features import FEATURE_DIM
from .model import build_model


def load_config(path: str, overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(open(path))
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    return cfg


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_with_warmup(opt, total_steps: int, warmup_steps: int):
    def fn(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    return torch.optim.lr_scheduler.LambdaLR(opt, fn)


@torch.no_grad()
def run_eval(model, loader, device, criterion=None):
    model.eval()
    n = correct1 = correct5 = 0
    loss_sum = 0.0
    all_pred, all_true = [], []
    for x, mask, y in loader:
        x, mask, y = x.to(device), mask.to(device), y.to(device)
        logits = model(x, mask)
        if criterion is not None:
            loss_sum += criterion(logits, y).item() * y.size(0)
        k = min(5, logits.size(1))
        top = logits.topk(k, dim=1).indices
        correct1 += (top[:, 0] == y).sum().item()
        correct5 += (top == y[:, None]).any(1).sum().item()
        n += y.size(0)
        all_pred.append(top[:, 0].cpu())
        all_true.append(y.cpu())
    return {
        "loss": loss_sum / max(n, 1),
        "top1": correct1 / max(n, 1),
        "top5": correct5 / max(n, 1),
        "pred": torch.cat(all_pred).numpy() if all_pred else np.array([]),
        "true": torch.cat(all_true).numpy() if all_true else np.array([]),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="override, e.g. train.epochs=20")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    set_seed(cfg.get("seed", 42))

    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(out / "config.yaml", "w"))
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dcfg, tcfg = cfg["data"], cfg["train"]

    df = read_manifest(dcfg["manifest"])
    labels = sorted(df["label"].unique())
    label2id = {l: i for i, l in enumerate(labels)}
    json.dump(labels, open(out / "labels.json", "w"), indent=1)
    tr, va = df[df.split == "train"], df[df.split == "val"]
    if len(va) == 0:
        raise SystemExit("manifest has no 'val' rows")
    print(f"[data] {len(labels)} classes | train {len(tr)} | val {len(va)} | device {device}")

    train_ds = KeypointDataset(tr, label2id, dcfg["max_len"], augment=True, cache=dcfg.get("cache", True),
                               seed=cfg.get("seed", 42), aug_kwargs=dcfg.get("augment"))
    val_ds = KeypointDataset(va, label2id, dcfg["max_len"], augment=False, cache=dcfg.get("cache", True))
    nw = tcfg.get("num_workers", 4)
    train_dl = DataLoader(train_ds, tcfg["batch_size"], shuffle=True, collate_fn=pad_collate,
                          num_workers=nw, drop_last=len(train_ds) > tcfg["batch_size"],
                          persistent_workers=nw > 0, pin_memory=device == "cuda")
    val_dl = DataLoader(val_ds, tcfg["batch_size"], shuffle=False, collate_fn=pad_collate,
                        num_workers=nw, persistent_workers=nw > 0)

    model = build_model(cfg, FEATURE_DIM, len(labels)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] {n_params / 1e6:.2f}M parameters")

    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and "cls" not in n]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2 or "cls" in n]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tcfg["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}], lr=tcfg["lr"])
    total = tcfg["epochs"] * max(1, len(train_dl))
    sched = cosine_with_warmup(opt, total, int(total * tcfg.get("warmup_frac", 0.05)))
    criterion = nn.CrossEntropyLoss(label_smoothing=tcfg.get("label_smoothing", 0.0))
    use_amp = tcfg.get("amp", True) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    wb = None
    if tcfg.get("wandb"):
        import wandb
        wb = wandb.init(project="signbridge", config=cfg, dir=str(out))

    log_f = open(out / "log.csv", "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_top1", "val_top5", "lr", "sec"])

    best, bad_epochs = -1.0, 0
    for epoch in range(1, tcfg["epochs"] + 1):
        model.train()
        t0 = time.time()
        loss_sum = correct = n = 0
        for x, mask, y in train_dl:
            x, mask, y = x.to(device, non_blocking=True), mask.to(device), y.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x, mask)
                loss = criterion(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), tcfg.get("grad_clip", 1.0))
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += y.size(0)

        ev = run_eval(model, val_dl, device, criterion)
        lr = opt.param_groups[0]["lr"]
        row = [epoch, loss_sum / n, correct / n, ev["loss"], ev["top1"], ev["top5"], lr, time.time() - t0]
        log.writerow([f"{v:.5g}" if isinstance(v, float) else v for v in row])
        log_f.flush()
        print(f"ep {epoch:3d} | train loss {row[1]:.3f} acc {row[2]:.3f} | "
              f"val loss {ev['loss']:.3f} top1 {ev['top1']:.3f} top5 {ev['top5']:.3f} | {row[7]:.1f}s")
        if wb:
            wb.log(dict(zip(["epoch", "train/loss", "train/acc", "val/loss", "val/top1", "val/top5", "lr"], row[:7])))

        if ev["top1"] > best:
            best, bad_epochs = ev["top1"], 0
            torch.save({
                "state_dict": model.state_dict(),
                "model_config": model.config,
                "labels": labels,
                "max_len": dcfg["max_len"],
                "feature_dim": FEATURE_DIM,
                "epoch": epoch,
                "val_top1": ev["top1"],
                "val_top5": ev["top5"],
                "config": cfg,
            }, out / "best.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= tcfg.get("patience", 30):
                print(f"[early stop] no val improvement for {bad_epochs} epochs")
                break

    log_f.close()
    print(f"[done] best val top-1 = {best:.4f} -> {out / 'best.pt'}")
    if wb:
        wb.finish()
    return best


if __name__ == "__main__":
    main()
