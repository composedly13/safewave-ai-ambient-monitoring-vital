"""Typed config loaded from configs/m2_vital.yaml.

Hard contracts (input framing, output order, SNR gate, ONNX I/O) are validated on
load so a typo can't silently desync the training pipeline from the rp5 inference
repo. M2 estimates breathing-rate (RR) and heart-rate (HR) from bandpassed CSI.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml

# rp5 db_spec_v2 — the framing the whole M2 pipeline is built around.
#   data_resp(0.1-0.6 Hz) 64 ch  ‖  data_heart(0.8-3.0 Hz) 64 ch  = 128 feats/frame.
#   window = 1000 frames (10 s @ 100 Hz): one full period of the 0.1 Hz (6 brpm) floor.
CONTRACT_FEATS = 128
CONTRACT_WINDOW_FRAMES = 1000
CONTRACT_SAMPLE_RATE = 100
# rp5 _infer_onnx reads output[0]=RR, output[1]=HR. This order is FIXED.
CONTRACT_OUTPUT_ORDER = ["RR", "HR"]


@dataclass
class TensorCfg:
    resp_channels: int          # data_resp band channels (0.1-0.6 Hz)
    heart_channels: int         # data_heart band channels (0.8-3.0 Hz)
    feats_per_frame: int        # resp ‖ heart concat = 128
    window_frames: int          # 1000 (10 s @ 100 Hz)
    sample_rate_hz: int         # 100 — ESP tx rate == CSI_FS == M2 train fs (db_spec #3)


@dataclass
class NormalizeCfg:
    # resp/heart are already bandpassed on ESP. We per-frame peak-normalize each
    # band block SEPARATELY so the two bands' scales don't mix.
    mode: str                   # {per_frame_peak, zscore_per_channel, none}
    eps: float


@dataclass
class WindowCfg:
    stride_frames: int          # hop between consecutive windows
    drop_last_partial: bool     # discard a trailing window shorter than window_frames


@dataclass
class SnrCfg:
    # Heart-band peak SNR per node window, computed on the RAW (pre-normalization)
    # heart block. Gate drops windows where the cardiac peak isn't above background
    # — the far-node "152 bpm harmonic" failure mode the validation surfaced.
    gate_db: float              # keep window iff SNR_dB >= gate_db (confirmed: 6.0)
    band_low_hz: float          # 0.8
    band_high_hz: float         # 3.0
    aggregate: str              # combine 64 channels' power spectra {mean, median, max}
    as_feature: bool            # False: gate-only (exclude). True: also append SNR to input.
    warn_drop_frac: float       # log a warning if > this fraction of windows get gated out


@dataclass
class LabelCfg:
    hr_min: float               # 40  (BPM)  — rp5 clamp
    hr_max: float               # 180 (BPM)
    rr_min: float               # 6   (brpm)
    rr_max: float               # 40  (brpm)
    match: str                  # window->interval rule {center, majority}
    weak_sources: List[str]     # label_source values treated as weak (e.g. fft_weak)
    weak_excluded_splits: List[str]  # weak labels forbidden here (e.g. [val, test])


@dataclass
class SplitCfg:
    by: str                     # {subject, session} — grouping unit (no leakage)
    val_frac: float
    test_frac: float
    seed: int


@dataclass
class ModelCfg:
    # PulseFi-style LSTM over the (T,128) sequence (db_spec: M2 = PulseFi LSTM).
    lstm_hidden: int
    lstm_layers: int
    bidirectional: bool
    dropout: float


@dataclass
class TrainCfg:
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    loss: str                   # {huber, mae}
    huber_delta: float          # used when loss == huber
    early_stop_patience: int
    primary_metric: str         # e.g. val_mae_sum (HR MAE + RR MAE)
    report_metrics: List[str]


@dataclass
class PathsCfg:
    raw_dir: str
    labels_csv: str
    cache_dir: str
    out_dir: str


@dataclass
class ExportCfg:
    opset: int
    input_name: str             # rp5 _infer_onnx feed name
    output_name: str
    onnx_path: str
    dynamic_time_axis: bool      # export T as a dynamic axis (variable window length)


@dataclass
class Config:
    tensor: TensorCfg
    normalize: NormalizeCfg
    window: WindowCfg
    snr: SnrCfg
    label: LabelCfg
    split: SplitCfg
    model: ModelCfg
    train: TrainCfg
    paths: PathsCfg
    export: ExportCfg
    _raw: dict = field(default_factory=dict, repr=False)

    # ── validation ────────────────────────────────────────────────────────────
    def validate(self) -> "Config":
        t = self.tensor
        if t.resp_channels + t.heart_channels != t.feats_per_frame:
            raise ValueError(
                f"resp_channels + heart_channels ({t.resp_channels}+{t.heart_channels}) "
                f"must equal feats_per_frame ({t.feats_per_frame})"
            )
        if t.feats_per_frame != CONTRACT_FEATS:
            raise ValueError(
                f"feats_per_frame contract violation: got {t.feats_per_frame}, must be "
                f"{CONTRACT_FEATS} (data_resp64 ‖ data_heart64)."
            )
        if t.window_frames != CONTRACT_WINDOW_FRAMES:
            raise ValueError(
                f"window_frames contract violation: got {t.window_frames}, must be "
                f"{CONTRACT_WINDOW_FRAMES}. Train == infer window length is mandatory — "
                "changing this means changing rp5 _preprocess WINDOW_FRAMES in lockstep."
            )
        if t.sample_rate_hz != CONTRACT_SAMPLE_RATE:
            raise ValueError(
                f"sample_rate_hz must be {CONTRACT_SAMPLE_RATE} (ESP tx == CSI_FS == M2 fs; db_spec #3)"
            )
        if self.normalize.mode not in ("per_frame_peak", "zscore_per_channel", "none"):
            raise ValueError("normalize.mode invalid")
        nyq = t.sample_rate_hz / 2.0
        s = self.snr
        if not (0.0 < s.band_low_hz < s.band_high_hz <= nyq):
            raise ValueError(f"snr band must satisfy 0 < low < high <= {nyq} Hz")
        if s.aggregate not in ("mean", "median", "max"):
            raise ValueError("snr.aggregate must be one of {mean, median, max}")
        lb = self.label
        if not (lb.hr_min < lb.hr_max and lb.rr_min < lb.rr_max):
            raise ValueError("label ranges must have min < max")
        if lb.match not in ("center", "majority"):
            raise ValueError("label.match must be 'center' or 'majority'")
        if self.split.by not in ("subject", "session"):
            raise ValueError("split.by must be 'subject' or 'session'")
        if self.train.loss not in ("huber", "mae"):
            raise ValueError("train.loss must be 'huber' or 'mae'")
        if self.export.opset != 17:
            raise ValueError("export.opset must be 17 (rp5 ONNX contract)")
        # Output order is fixed in code (model emits cat([RR, HR])); assert the doc record matches.
        declared = self._raw.get("export", {}).get("output_order", CONTRACT_OUTPUT_ORDER)
        if list(declared) != CONTRACT_OUTPUT_ORDER:
            raise ValueError(
                f"export.output_order must be {CONTRACT_OUTPUT_ORDER} — rp5 reads output[0]=RR, output[1]=HR"
            )
        return self


def load_config(path: str | Path) -> Config:
    """Parse + validate the YAML config."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg = Config(
        tensor=TensorCfg(**raw["tensor"]),
        normalize=NormalizeCfg(**raw["normalize"]),
        window=WindowCfg(**raw["window"]),
        snr=SnrCfg(**raw["snr"]),
        label=LabelCfg(**raw["label"]),
        split=SplitCfg(**raw["split"]),
        model=ModelCfg(**raw["model"]),
        train=TrainCfg(**raw["train"]),
        paths=PathsCfg(**raw["paths"]),
        export=ExportCfg(**{k: v for k, v in raw["export"].items() if k != "output_order"}),
        _raw=raw,
    )
    return cfg.validate()
