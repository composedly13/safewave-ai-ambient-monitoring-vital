"""Training loop for M2 vital-signs regression.  [STUB — implemented in feature/m2-vital PR]

Planned:
  - build train/val DataLoaders via dataset.make_dataloaders(cfg)
  - loss = Huber (cfg.train.huber_delta) or MAE over the 2-vector [RR, HR]
  - metrics each epoch: HR MAE (bpm) and RR MAE (brpm), reported separately
  - log the per-node heart-band SNR distribution (gate-tuning aid; dataset returns it)
  - early stopping on cfg.train.primary_metric (val HR MAE + RR MAE); checkpoint best to runs/
"""
from __future__ import annotations

import argparse

from .config import load_config


def train(config_path: str) -> None:
    cfg = load_config(config_path)
    raise NotImplementedError(
        "train.py is a scaffold stub — implemented in the feature/m2-vital PR. "
        f"(config loaded OK: loss={cfg.train.loss}, primary_metric={cfg.train.primary_metric}, "
        f"snr_gate={cfg.snr.gate_db}dB)"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/m2_vital.yaml")
    train(p.parse_args().config)
