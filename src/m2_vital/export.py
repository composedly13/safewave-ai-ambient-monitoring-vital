"""Export trained PyTorch model -> ONNX (opset 17) + emit the rp5 patch bundle.

Produces:
  1. {paths.out_dir}/m2_frenel_vital.onnx          — the deliverable rp5 loads
  2. parity check: torch (RR,HR) vs onnxruntime (RR,HR) within tolerance
  3. {paths.out_dir}/rp5_patch/export_m2_frenel_vital_onnx.py
        self-contained rp5-side export script (inline PulseFi LSTM + loads this
        repo's state_dict), HR scaled 40-180 (fixes rp5's 40-200), output [RR, HR]
  4. {paths.out_dir}/rp5_patch/PREPROCESS_AND_MAIN.md
        the _preprocess (flat256 -> (T,128)) and main.py accumulation before/after

The model emits (B,2)=[RR,HR]; rp5 _infer_onnx reads output[0]=RR, output[1]=HR.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .config import Config, load_config


def _torch():
    import torch
    return torch


def _load_model(cfg: Config, ckpt: str, n_feats: int):
    torch = _torch()
    from .model import build_model
    model = build_model(cfg.model, n_feats)
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state["state_dict"] if "state_dict" in state else state)
    model.eval()
    return model


def export_onnx(cfg: Config, model, onnx_path: Path) -> None:
    torch = _torch()
    n_feats = cfg.tensor.feats_per_frame + (1 if cfg.snr.as_feature else 0)
    dummy = torch.randn(1, cfg.tensor.window_frames, n_feats, dtype=torch.float32)
    if cfg.export.dynamic_time_axis:
        dynamic = {cfg.export.input_name: {0: "batch", 1: "time"},
                   cfg.export.output_name: {0: "batch"}}
    else:
        dynamic = {cfg.export.input_name: {0: "batch"},
                   cfg.export.output_name: {0: "batch"}}
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, (dummy,), str(onnx_path),
        export_params=True, opset_version=cfg.export.opset, do_constant_folding=True,
        input_names=[cfg.export.input_name], output_names=[cfg.export.output_name],
        dynamic_axes=dynamic,
    )
    print(f"[export] wrote {onnx_path} (opset {cfg.export.opset}, "
          f"in={cfg.export.input_name}, out={cfg.export.output_name}=[RR,HR])")


def parity_check(cfg: Config, model, onnx_path: Path, atol: float = 1e-4) -> bool:
    torch = _torch()
    import onnxruntime as ort
    n_feats = cfg.tensor.feats_per_frame + (1 if cfg.snr.as_feature else 0)
    x = np.random.randn(2, cfg.tensor.window_frames, n_feats).astype(np.float32)
    with torch.no_grad():
        torch_out = model(torch.from_numpy(x)).numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_out = np.asarray(sess.run(None, {cfg.export.input_name: x})[0])
    max_diff = float(np.max(np.abs(torch_out - onnx_out)))
    ok = max_diff <= atol
    print(f"[parity] max|torch-onnx|={max_diff:.2e} (atol={atol:.0e}) -> {'OK' if ok else 'FAIL'}")
    print(f"[parity] sample torch RR/HR={torch_out[0].round(1)}  onnx RR/HR={onnx_out[0].round(1)}")
    return ok


def emit_rp5_patch(cfg: Config, ckpt: str, patch_dir: Path) -> None:
    """Write a self-contained rp5-side export script + the preprocess/main.py notes."""
    patch_dir.mkdir(parents=True, exist_ok=True)
    m = cfg.model
    script = f'''"""M2 ONNX export for rp5 — REPLACES the random ViFiVitalModel.

Self-contained: inline PulseFi LSTM matching the safewave-m2-train model, loads the
trained state_dict, exports (1, {cfg.tensor.window_frames}, {cfg.tensor.feats_per_frame}) -> [RR, HR] (opset {cfg.export.opset}).
Point --ckpt at best.pt from the M2 training repo.
"""
import argparse
from pathlib import Path
import torch
import torch.nn as nn

WINDOW_FRAMES = {cfg.tensor.window_frames}
FEATS_PER_FRAME = {cfg.tensor.feats_per_frame}
RR_RANGE = ({cfg.label.rr_min}, {cfg.label.rr_max})
HR_RANGE = ({cfg.label.hr_min}, {cfg.label.hr_max})   # 40-180 (rp5 previously mis-scaled HR to 200)


class PulseFiVitalLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(FEATS_PER_FRAME, {m.lstm_hidden}, num_layers={m.lstm_layers},
                            batch_first=True, bidirectional={m.bidirectional},
                            dropout={m.dropout} if {m.lstm_layers} > 1 else 0.0)
        feat = {m.lstm_hidden} * (2 if {m.bidirectional} else 1)
        self.dropout = nn.Dropout({m.dropout})
        self.rr_head = nn.Linear(feat, 1)
        self.hr_head = nn.Linear(feat, 1)

    def _scale(self, raw, lo, hi):
        return torch.sigmoid(raw) * (hi - lo) + lo

    def forward(self, x):                      # x: (B, T, {cfg.tensor.feats_per_frame})
        out, _ = self.lstm(x)
        feat = self.dropout(out[:, -1, :])
        rr = self._scale(self.rr_head(feat), *RR_RANGE)
        hr = self._scale(self.hr_head(feat), *HR_RANGE)
        return torch.cat([rr, hr], dim=1)      # (B, 2) = [RR, HR]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="best.pt from the M2 training repo")
    ap.add_argument("--out", default="volumes/models/m2_frenel_vital_onnx/m2_frenel_vital.onnx")
    ap.add_argument("--opset", type=int, default={cfg.export.opset})
    a = ap.parse_args()

    model = PulseFiVitalLSTM()
    state = torch.load(a.ckpt, map_location="cpu")
    model.load_state_dict(state["state_dict"] if "state_dict" in state else state)
    model.eval()

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, WINDOW_FRAMES, FEATS_PER_FRAME)
    torch.onnx.export(model, (dummy,), str(out), export_params=True, opset_version=a.opset,
                      do_constant_folding=True, input_names=["{cfg.export.input_name}"],
                      output_names=["{cfg.export.output_name}"],
                      dynamic_axes={{"{cfg.export.input_name}": {{0: "batch", 1: "time"}},
                                    "{cfg.export.output_name}": {{0: "batch"}}}})
    print(f"[M2] exported {{out}} (out=[RR, HR])")


if __name__ == "__main__":
    main()
'''
    (patch_dir / "export_m2_frenel_vital_onnx.py").write_text(script, encoding="utf-8")

    notes = f'''# rp5 inference-side edits (ship together with the new ONNX)

Three edits switch rp5 from the random `ViFiVitalModel` to this trained LSTM.

## 1. scripts/export_m2_frenel_vital_onnx.py
Replace with `export_m2_frenel_vital_onnx.py` in this folder (inline PulseFi LSTM,
loads the trained state_dict, HR 40-180, output [RR, HR], opset {cfg.export.opset}).

## 2. ai/experts/m2_frenel_vital.py._preprocess  (flat 256 -> (T,128))

Before:
```python
def _preprocess(self, signal_data):
    data = np.asarray(signal_data, dtype=np.float32).reshape(-1)
    target = 256
    if data.size == 0:
        return np.zeros(target, dtype=np.float32)
    if data.size < target:
        data = np.pad(data, (0, target - data.size), mode="constant")
    else:
        data = data[:target]
    return data
```

After:
```python
WINDOW_FRAMES = {cfg.tensor.window_frames}     # HARD CONTRACT: == M2 training window_frames
FEATS_PER_FRAME = {cfg.tensor.feats_per_frame}    # data_resp64 || data_heart64

def _preprocess(self, signal_data):
    data = np.asarray(signal_data, dtype=np.float32).reshape(-1)
    F, T = self.FEATS_PER_FRAME, self.WINDOW_FRAMES
    n = data.size // F
    if n == 0:
        return np.zeros((T, F), dtype=np.float32)
    data = data[: n * F].reshape(n, F)         # (frames, 128), frame-major
    if n < T:
        data = np.vstack([np.zeros((T - n, F), np.float32), data])
    else:
        data = data[-T:]
    return data
```
And `_infer_onnx` feed: `data.reshape(1, -1)` -> `data[np.newaxis, ...]`  (1, T, 128).

## 3. ai/main.py  — NEW per-node resp||heart accumulation buffer
The current loop processes each CSI message independently (no windowing). Add a
rolling buffer of the last {cfg.tensor.window_frames} frames per node, each frame =
data_resp64 || data_heart64 in **frame-major** order (matches patch #2). Feed the
filled buffer to the vital expert. Until this exists the LSTM has no real sequence.
'''
    (patch_dir / "PREPROCESS_AND_MAIN.md").write_text(notes, encoding="utf-8")
    print(f"[patch] wrote rp5 bundle -> {patch_dir}/")


def export(config_path: str, ckpt: str) -> None:
    cfg = load_config(config_path)
    n_feats = cfg.tensor.feats_per_frame + (1 if cfg.snr.as_feature else 0)
    model = _load_model(cfg, ckpt, n_feats)

    onnx_path = Path(cfg.export.onnx_path)
    export_onnx(cfg, model, onnx_path)
    ok = parity_check(cfg, model, onnx_path)
    emit_rp5_patch(cfg, ckpt, Path(cfg.paths.out_dir) / "rp5_patch")
    if not ok:
        raise RuntimeError("ONNX parity check failed — torch and onnxruntime disagree")
    print("[export] done — m2_frenel_vital.onnx ready for rp5")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/m2_vital.yaml")
    p.add_argument("--ckpt", required=True, help="path to trained checkpoint (.pt)")
    a = p.parse_args()
    export(a.config, a.ckpt)
