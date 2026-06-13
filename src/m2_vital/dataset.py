"""Data loader: vital_labels.csv + raw CSI CSVs  →  (N, 1000, 128) windows + (RR, HR).

Pipeline per session file:
  1. read csv_YYYYMMDD_HHMM.csv, keep resp_0..63 ‖ heart_0..63, group by node_id, sort by ts_ms
  2. slide 1000-frame windows (stride)
  3. compute heart-band peak SNR per node window; GATE OUT windows below snr.gate_db
  4. label each surviving window with (RR, HR) from the vital_labels.csv interval
     covering its center timestamp; normalize the (resp|heart) block for the model

Window unit = ONE node × 1000 frames  → tensor (1000, 128). No 5-node fusion — a
far node's bogus-peak window would poison regression, so it's gated, not concatenated.
Split unit = subject (or session), so no subject/session leaks across train/val/test.

The numpy functions (load/normalize/window/snr/label) are torch-free and unit-testable.
Only `VitalWindowDataset` and the dataloader helpers pull in torch.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import Config
from . import snr as snr_mod

RESP_COLS = [f"resp_{i}" for i in range(64)]
HEART_COLS = [f"heart_{i}" for i in range(64)]


# ── session reading ──────────────────────────────────────────────────────────

@dataclass
class NodeStream:
    node_id: str
    ts_ms: np.ndarray      # (T,) int64, sorted ascending
    resp: np.ndarray       # (T, 64) float32, bandpassed 0.1-0.6 Hz (from ESP)
    heart: np.ndarray      # (T, 64) float32, bandpassed 0.8-3.0 Hz (from ESP)


def load_session(csv_path: Path) -> List[NodeStream]:
    """Read one collection CSV → one NodeStream per node_id (M2 = per-node)."""
    df = pd.read_csv(csv_path)
    needed = ["node_id", "ts_ms"] + RESP_COLS + HEART_COLS
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path.name}: missing columns {missing[:5]}{'...' if len(missing) > 5 else ''}")

    streams: List[NodeStream] = []
    for node_id, g in df.groupby("node_id"):
        g = g.sort_values("ts_ms")
        streams.append(
            NodeStream(
                node_id=str(node_id),
                ts_ms=g["ts_ms"].to_numpy(dtype=np.int64),
                resp=g[RESP_COLS].to_numpy(dtype=np.float32),
                heart=g[HEART_COLS].to_numpy(dtype=np.float32),
            )
        )
    return streams


# ── normalization ────────────────────────────────────────────────────────────

def normalize_block(block: np.ndarray, mode: str, eps: float) -> np.ndarray:
    """Normalize a (T, 64) band block. Applied to resp and heart SEPARATELY so the
    two bands' scales never mix. SNR is computed BEFORE this on the raw heart block."""
    x = block.astype(np.float32).copy()
    if mode == "none":
        return x
    if mode == "per_frame_peak":
        peak = np.max(np.abs(x), axis=1, keepdims=True)         # (T, 1)
        return x / np.maximum(peak, eps)
    if mode == "zscore_per_channel":
        mu = x.mean(axis=0, keepdims=True)
        sd = x.std(axis=0, keepdims=True)
        return (x - mu) / np.maximum(sd, eps)
    raise ValueError(f"unknown normalize mode '{mode}'")


# ── windowing + SNR gating ───────────────────────────────────────────────────

def window_starts(n_frames: int, window: int, stride: int) -> List[int]:
    if n_frames < window:
        return []
    return list(range(0, n_frames - window + 1, stride))


@dataclass
class WindowMeta:
    start: int
    center_ts_ms: int
    snr_db: float
    hr_candidate: float    # peak-derived weak HR (BPM)


def make_windows(
    stream: NodeStream, cfg: Config, intervals: "List[LabelInterval]",
) -> Tuple[np.ndarray, np.ndarray, List[WindowMeta]]:
    """One node stream → (W, 1000, 128) windows + (W, 2)=[RR,HR] + per-window meta.

    Windows are kept only when (a) heart-band SNR clears the gate AND (b) a label
    interval covers the window. Returns empty arrays if nothing survives.
    """
    W = cfg.tensor.window_frames
    starts = window_starts(len(stream.ts_ms), W, cfg.window.stride_frames)

    X, Y, metas = [], [], []
    for s in starts:
        sl = slice(s, s + W)
        heart_raw = stream.heart[sl]                       # (W, 64) raw — SNR first
        snr_db, hr_cand = snr_mod.window_snr(heart_raw, cfg)
        if not snr_mod.passes_gate(snr_db, cfg):
            continue

        center_ts = int(stream.ts_ms[s + W // 2])
        label = label_for_window(center_ts, stream.node_id, intervals, cfg)
        if label is None:
            continue
        rr, hr = label.rr, label.hr

        resp_n = normalize_block(stream.resp[sl], cfg.normalize.mode, cfg.normalize.eps)
        heart_n = normalize_block(heart_raw, cfg.normalize.mode, cfg.normalize.eps)
        win = np.concatenate([resp_n, heart_n], axis=1)    # (W, 128) resp ‖ heart
        if cfg.snr.as_feature:
            # broadcast the scalar SNR as an extra constant channel (opt-in; off by default)
            win = np.concatenate([win, np.full((W, 1), snr_db, np.float32)], axis=1)

        X.append(win.astype(np.float32))
        Y.append((rr, hr))
        metas.append(WindowMeta(start=s, center_ts_ms=center_ts, snr_db=snr_db, hr_candidate=hr_cand))

    feats = cfg.tensor.feats_per_frame + (1 if cfg.snr.as_feature else 0)
    if not X:
        return (np.empty((0, W, feats), np.float32), np.empty((0, 2), np.float32), [])
    return np.stack(X), np.asarray(Y, dtype=np.float32), metas


# ── label table (interval-based, piecewise-constant HR/RR) ────────────────────

@dataclass
class LabelInterval:
    csv_file: str
    subject_id: str
    node_id: Optional[str]      # None → applies to any node in the file (subject to SNR gate)
    ts_start_ms: int
    ts_end_ms: int
    rr: float
    hr: float
    label_source: str
    split: Optional[str]


def read_labels(cfg: Config) -> List[LabelInterval]:
    df = pd.read_csv(cfg.paths.labels_csv, dtype=str).fillna("")
    lb = cfg.label
    out: List[LabelInterval] = []
    for _, r in df.iterrows():
        ts0, ts1 = int(r["ts_start_ms"]), int(r["ts_end_ms"])
        if ts1 <= ts0:
            raise ValueError(f"{r['csv_file']}: ts_end_ms must be > ts_start_ms")
        hr, rr = float(r["hr_bpm"]), float(r["rr_brpm"])
        if not (lb.hr_min <= hr <= lb.hr_max):
            raise ValueError(f"{r['csv_file']}: hr_bpm {hr} outside [{lb.hr_min},{lb.hr_max}]")
        if not (lb.rr_min <= rr <= lb.rr_max):
            raise ValueError(f"{r['csv_file']}: rr_brpm {rr} outside [{lb.rr_min},{lb.rr_max}]")
        out.append(LabelInterval(
            csv_file=r["csv_file"].strip(),
            subject_id=r.get("subject_id", "").strip(),
            node_id=(r.get("node_id", "").strip() or None),
            ts_start_ms=ts0, ts_end_ms=ts1, rr=rr, hr=hr,
            label_source=r.get("label_source", "").strip().lower(),
            split=(r.get("split", "").strip().lower() or None),
        ))
    _check_no_overlap(out)
    return out


def _check_no_overlap(intervals: List[LabelInterval]) -> None:
    """Within (csv_file, node scope) the intervals must not overlap (ambiguous label)."""
    by_key: Dict[Tuple[str, Optional[str]], List[LabelInterval]] = {}
    for it in intervals:
        by_key.setdefault((it.csv_file, it.node_id), []).append(it)
    for key, group in by_key.items():
        group = sorted(group, key=lambda x: x.ts_start_ms)
        for a, b in zip(group, group[1:]):
            if b.ts_start_ms < a.ts_end_ms:
                raise ValueError(f"overlapping label intervals for {key}: {a.ts_end_ms} > {b.ts_start_ms}")


def label_for_window(
    center_ts: int, node_id: str, intervals: List[LabelInterval], cfg: Config
) -> Optional[LabelInterval]:
    """First interval whose [start,end) covers center_ts and whose node scope matches."""
    for it in intervals:
        if it.node_id is not None and it.node_id != node_id:
            continue
        if it.ts_start_ms <= center_ts < it.ts_end_ms:
            return it
    return None


# ── subject/session split (weak labels barred from val/test) ──────────────────

def _group_of(it: LabelInterval, by: str) -> str:
    return it.subject_id if by == "subject" else it.csv_file


def assign_splits(intervals: List[LabelInterval], cfg: Config) -> Dict[str, str]:
    """Map group → {train,val,test}. Explicit per-row `split` wins; rest auto by seed."""
    rng = np.random.default_rng(cfg.split.seed)
    by = cfg.split.by
    fixed = {_group_of(it, by): it.split for it in intervals if it.split}
    pool = sorted({_group_of(it, by) for it in intervals if not it.split})
    rng.shuffle(pool)
    n = len(pool)
    n_test = int(round(n * cfg.split.test_frac))
    n_val = int(round(n * cfg.split.val_frac))
    out = dict(fixed)
    for i, gid in enumerate(pool):
        out[gid] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return out


def _is_weak(it: LabelInterval, cfg: Config) -> bool:
    return it.label_source in set(cfg.label.weak_sources)


# ── build a split into arrays ────────────────────────────────────────────────

@dataclass
class SplitData:
    X: np.ndarray          # (N, 1000, 128[+1])
    Y: np.ndarray          # (N, 2) = [RR, HR]
    groups: List[str]      # subject|session id per window
    snr_db: np.ndarray     # (N,) per-window heart-band SNR (for logging / tuning)


def build_split(cfg: Config, split: str) -> SplitData:
    intervals = read_labels(cfg)
    split_of = assign_splits(intervals, cfg)
    raw_dir = Path(cfg.paths.raw_dir)

    # weak labels (e.g. fft_weak) are forbidden in the splits listed in config.
    if split in set(cfg.label.weak_excluded_splits):
        intervals = [it for it in intervals if not _is_weak(it, cfg)]

    by = cfg.split.by
    files = sorted({it.csv_file for it in intervals if split_of[_group_of(it, by)] == split})

    Xs, Ys, groups, snrs = [], [], [], []
    for csv_file in files:
        file_intervals = [it for it in intervals if it.csv_file == csv_file]
        for stream in load_session(raw_dir / csv_file):
            Xw, Yw, metas = make_windows(stream, cfg, file_intervals)
            if len(Xw) == 0:
                continue
            gid = file_intervals[0].subject_id if by == "subject" else csv_file
            Xs.append(Xw)
            Ys.append(Yw)
            groups.extend([f"{gid}:{stream.node_id}"] * len(Xw))
            snrs.extend(m.snr_db for m in metas)

    feats = cfg.tensor.feats_per_frame + (1 if cfg.snr.as_feature else 0)
    if not Xs:
        return SplitData(
            X=np.empty((0, cfg.tensor.window_frames, feats), np.float32),
            Y=np.empty((0, 2), np.float32), groups=[], snr_db=np.empty((0,), np.float32),
        )
    return SplitData(
        X=np.concatenate(Xs), Y=np.concatenate(Ys), groups=groups,
        snr_db=np.asarray(snrs, dtype=np.float32),
    )


# ── torch glue (imported lazily so numpy logic stays torch-free) ──────────────

def _torch():
    import torch  # noqa: WPS433 — local import keeps numpy path dependency-free
    return torch


class VitalWindowDataset:
    """torch.utils.data.Dataset over prebuilt (T,128) windows + (RR,HR) targets.
    Duck-typed to avoid a hard torch import at module load."""

    def __init__(self, X: np.ndarray, Y: np.ndarray):
        self.X = X.astype(np.float32)
        self.Y = Y.astype(np.float32)   # (N, 2) = [RR, HR]

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, i: int):
        torch = _torch()
        return torch.from_numpy(self.X[i]), torch.from_numpy(self.Y[i])


def make_dataloaders(cfg: Config):
    """Convenience: build train/val DataLoaders. (Full training lands in feature/m2-vital.)"""
    torch = _torch()
    tr = build_split(cfg, "train")
    va = build_split(cfg, "val")
    train_dl = torch.utils.data.DataLoader(
        VitalWindowDataset(tr.X, tr.Y), batch_size=cfg.train.batch_size, shuffle=True, drop_last=False
    )
    val_dl = torch.utils.data.DataLoader(
        VitalWindowDataset(va.X, va.Y), batch_size=cfg.train.batch_size, shuffle=False
    )
    return train_dl, val_dl


if __name__ == "__main__":
    # Smoke check: per-split window counts + SNR distribution (gate-tuning aid).
    import sys
    from .config import load_config

    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "configs/m2_vital.yaml")
    for split in ("train", "val", "test"):
        d = build_split(cfg, split)
        if len(d.snr_db):
            q = np.percentile(d.snr_db, [10, 50, 90])
            snr_str = f"SNR dB p10/50/90={q[0]:.1f}/{q[1]:.1f}/{q[2]:.1f}"
        else:
            snr_str = "SNR n/a"
        print(f"{split:5s}: {len(d.Y):6d} windows | groups={len(set(d.groups))} | gate>={cfg.snr.gate_db}dB | {snr_str}")
