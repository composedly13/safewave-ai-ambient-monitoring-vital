"""Heart-band peak SNR — the node-selection / gating signal for M2.

Validation finding: with 5 nodes collecting simultaneously, only nodes near the
subject carry a real cardiac peak. Far nodes let motion + breathing harmonics
dominate the 0.8-3.0 Hz band and produce bogus peaks (e.g. a 152 bpm reading while
another node at the same instant reads correctly). Per-node concat would let those
outliers poison training, so we score each node window and gate on it.

Definition (per node window, on the RAW pre-normalization heart block):
  1. linearly detrend each of the 64 channels, take its power spectrum
  2. AVERAGE the 64 channels' power spectra (periodogram averaging) — this preserves
     the true frequency (a per-frame L2/abs collapse would RECTIFY the signal and
     double the frequency) and flattens the noise floor so the gate discriminates
  3. restrict to the 0.8-3.0 Hz bins
  4. SNR_dB = 10·log10( P_peak / median(P_background) )
       P_peak       = power at the dominant in-band bin
       P_background = the remaining in-band bins (median = robust to a second peak)
  5. peak bin frequency × 60 → candidate HR (used as a weak label / sanity check)

torch-free and unit-testable on purpose.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def band_power_spectrum(heart_frames: np.ndarray, fs: float, aggregate: str) -> Tuple[np.ndarray, np.ndarray]:
    """(T, C) heart block → (freqs, power) with power aggregated across channels.

    Each channel is linearly detrended (removes slow drift that leaks into the low
    end of the band) before its periodogram; the per-channel power spectra are then
    combined across channels by `aggregate` ∈ {mean, median, max}.
    """
    h = np.asarray(heart_frames, dtype=np.float64)
    if h.ndim != 2:
        raise ValueError(f"heart_frames must be (T, C); got {h.shape}")
    T = h.shape[0]
    if T < 4:
        return np.empty((0,)), np.empty((0,))

    t = np.arange(T, dtype=np.float64)
    # per-channel least-squares line, subtracted (vectorized linear detrend)
    A = np.vstack([t, np.ones_like(t)]).T          # (T, 2)
    coef, *_ = np.linalg.lstsq(A, h, rcond=None)   # (2, C)
    detrended = h - A @ coef                        # (T, C)

    power = np.abs(np.fft.rfft(detrended, axis=0)) ** 2   # (F, C)
    freqs = np.fft.rfftfreq(T, d=1.0 / fs)
    if aggregate == "mean":
        agg = power.mean(axis=1)
    elif aggregate == "median":
        agg = np.median(power, axis=1)
    elif aggregate == "max":
        agg = power.max(axis=1)
    else:
        raise ValueError(f"unknown aggregate '{aggregate}'")
    return freqs, agg


def peak_snr_db(
    freqs: np.ndarray, power: np.ndarray, low_hz: float, high_hz: float
) -> Tuple[float, float]:
    """Return (snr_db, peak_hz) of the dominant in-band bin.

    Empty band / degenerate spectrum → (-inf, 0.0) so the gate rejects it.
    """
    if freqs.size == 0:
        return float("-inf"), 0.0
    band = (freqs >= low_hz) & (freqs <= high_hz)
    if not np.any(band):
        return float("-inf"), 0.0

    band_power = power[band]
    band_freqs = freqs[band]
    peak_idx = int(np.argmax(band_power))
    peak_power = float(band_power[peak_idx])
    if band_power.size <= 1 or peak_power <= 0.0:
        return float("-inf"), float(band_freqs[peak_idx])

    background = np.delete(band_power, peak_idx)
    bg = float(np.median(background))
    if bg <= 0.0:
        return float("-inf"), float(band_freqs[peak_idx])

    snr_db = 10.0 * np.log10(peak_power / bg)
    return float(snr_db), float(band_freqs[peak_idx])


def window_snr(heart_block: np.ndarray, cfg) -> Tuple[float, float]:
    """(snr_db, candidate_hr_bpm) for one node window's heart block (T, 64)."""
    freqs, power = band_power_spectrum(heart_block, cfg.tensor.sample_rate_hz, cfg.snr.aggregate)
    snr_db, peak_hz = peak_snr_db(freqs, power, cfg.snr.band_low_hz, cfg.snr.band_high_hz)
    return snr_db, peak_hz * 60.0


def passes_gate(snr_db: float, cfg) -> bool:
    """Inclusion gate: keep windows whose cardiac peak clears the dB threshold."""
    return np.isfinite(snr_db) and snr_db >= cfg.snr.gate_db
