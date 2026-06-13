"""Export trained PyTorch model -> ONNX (opset 17).  [STUB — feature/m2-vital PR]

Planned:
  - load best checkpoint state_dict into model.build_model(cfg.model)
  - torch.onnx.export with dummy (1, 1000, 128), input name cfg.export.input_name
    ('signal_features'), output 'vital_signs' = [RR, HR], opset 17;
    T as a dynamic axis when cfg.export.dynamic_time_axis
  - parity check: torch (RR,HR) vs onnxruntime (RR,HR) within tolerance
  - emit the rp5 patch bundle (replaces the random ViFiVitalModel):
      1. scripts/export_m2_frenel_vital_onnx.py  — PulseFi LSTM + THIS state_dict
      2. ai/experts/m2_frenel_vital.py._preprocess — flat 256 → (T,128) window
      3. ai/main.py — NEW resp/heart accumulation buffer feeding (T,128) per node
    (see scripts/README.md for the before/after of each edit)
"""
from __future__ import annotations

import argparse

from .config import load_config


def export(config_path: str, ckpt: str) -> None:
    cfg = load_config(config_path)
    raise NotImplementedError(
        "export.py is a scaffold stub — implemented in the feature/m2-vital PR. "
        f"(target: {cfg.export.onnx_path}, opset={cfg.export.opset}, "
        f"in={cfg.export.input_name}, out={cfg.export.output_name}=[RR,HR])"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/m2_vital.yaml")
    p.add_argument("--ckpt", required=True, help="path to trained checkpoint (.pt)")
    a = p.parse_args()
    export(a.config, a.ckpt)
