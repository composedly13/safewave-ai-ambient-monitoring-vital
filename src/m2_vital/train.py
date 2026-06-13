"""Training loop for M2 vital-signs regression (PulseFi LSTM -> [RR, HR]).

- loss   : Huber (cfg.train.huber_delta) or MAE over the 2-vector [RR, HR]
- metrics: HR MAE (bpm) and RR MAE (brpm), reported separately + their sum
- gating : the dataset already drops sub-threshold-SNR windows; we log the per-node
           heart-band SNR distribution at startup so cfg.snr.gate_db can be retuned
- select : early stop on cfg.train.primary_metric (val_mae_sum, lower better);
           best state_dict checkpointed to {paths.out_dir}/best.pt
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from .config import Config, load_config
from .dataset import VitalWindowDataset, build_split


def _torch():
    import torch  # local import keeps the module importable without torch
    return torch


# ── SNR logging (spec item 3: per-node SNR distribution) ─────────────────────

def log_snr_distribution(cfg: Config) -> None:
    d = build_split(cfg, "train")
    if not len(d.snr_db):
        print("[snr] train split is empty — no windows survived the gate / labels")
        return
    q = np.percentile(d.snr_db, [10, 50, 90])
    print(f"[snr] kept train windows: {len(d.snr_db)} | gate>={cfg.snr.gate_db}dB | "
          f"SNR dB p10/50/90={q[0]:.1f}/{q[1]:.1f}/{q[2]:.1f}")
    per_node: Dict[str, list] = defaultdict(list)
    for g, s in zip(d.groups, d.snr_db):
        per_node[g].append(s)
    for g in sorted(per_node):
        arr = np.asarray(per_node[g])
        print(f"[snr]   {g}: n={len(arr):4d}  median={np.median(arr):.1f}dB  min={arr.min():.1f}dB")


# ── metrics ──────────────────────────────────────────────────────────────────

def evaluate(model, dl) -> Tuple[float, float]:
    """Return (rr_mae, hr_mae) over a dataloader. Empty loader → (nan, nan)."""
    torch = _torch()
    model.eval()
    preds, tgts = [], []
    with torch.no_grad():
        for x, y in dl:
            preds.append(model(x).cpu().numpy())
            tgts.append(y.cpu().numpy())
    if not preds:
        return float("nan"), float("nan")
    P = np.concatenate(preds)
    T = np.concatenate(tgts)
    rr_mae = float(np.mean(np.abs(P[:, 0] - T[:, 0])))
    hr_mae = float(np.mean(np.abs(P[:, 1] - T[:, 1])))
    return rr_mae, hr_mae


# ── train ──────────────────────────────────────────────────────────────────--

def train(config_path: str) -> dict:
    cfg = load_config(config_path)
    torch = _torch()
    from .model import build_model

    log_snr_distribution(cfg)

    n_feats = cfg.tensor.feats_per_frame + (1 if cfg.snr.as_feature else 0)
    tr = build_split(cfg, "train")
    va = build_split(cfg, "val")
    if not len(tr.Y):
        raise RuntimeError("train split is empty — check data/raw, vital_labels.csv, and snr.gate_db")
    print(f"[data] train={len(tr.Y)} val={len(va.Y)} windows | feats/frame={n_feats}")

    train_dl = torch.utils.data.DataLoader(
        VitalWindowDataset(tr.X, tr.Y), batch_size=cfg.train.batch_size, shuffle=True, drop_last=False
    )
    val_dl = torch.utils.data.DataLoader(
        VitalWindowDataset(va.X, va.Y), batch_size=cfg.train.batch_size, shuffle=False
    )

    model = build_model(cfg.model, n_feats)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    if cfg.train.loss == "huber":
        loss_fn = torch.nn.SmoothL1Loss(beta=cfg.train.huber_delta)
    else:
        loss_fn = torch.nn.L1Loss()

    out_dir = Path(cfg.paths.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best.pt"

    best = float("inf")
    best_epoch = -1
    patience = 0
    history = []

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        running = 0.0
        n = 0
        for x, y in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            running += float(loss) * len(x)
            n += len(x)
        train_loss = running / max(n, 1)

        rr_mae, hr_mae = evaluate(model, val_dl)
        mae_sum = (rr_mae + hr_mae) if np.isfinite(rr_mae) and np.isfinite(hr_mae) else float("nan")
        # selection metric: fall back to train loss when there is no val set
        score = mae_sum if np.isfinite(mae_sum) else train_loss
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "rr_mae": rr_mae, "hr_mae": hr_mae, "val_mae_sum": mae_sum})
        print(f"[ep {epoch:3d}] train_loss={train_loss:.3f} | "
              f"val RR_MAE={rr_mae:.2f} HR_MAE={hr_mae:.2f} sum={mae_sum:.2f}")

        if score < best - 1e-6:
            best = score
            best_epoch = epoch
            patience = 0
            torch.save({"state_dict": model.state_dict(), "cfg_path": config_path,
                        "n_feats": n_feats, "epoch": epoch,
                        "metrics": history[-1]}, ckpt_path)
        else:
            patience += 1
            if patience >= cfg.train.early_stop_patience:
                print(f"[early-stop] no improvement in {patience} epochs (best ep {best_epoch})")
                break

    summary = {"best_epoch": best_epoch, "best_score": best, "checkpoint": str(ckpt_path),
               "history": history}
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] best ep {best_epoch} score={best:.3f} -> {ckpt_path}")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/m2_vital.yaml")
    train(p.parse_args().config)
