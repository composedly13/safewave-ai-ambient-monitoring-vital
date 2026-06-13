# data/ — labels + raw CSI

## Layout
```
data/
├── vital_labels.csv     # csv_file ↔ ts-interval ↔ (HR, RR)  (TRACKED in git)
├── raw/                 # csv_YYYYMMDD_HHMM.csv collection files  (GIT-IGNORED)
└── windows_cache/       # optional cached (N,1000,128) windows  (GIT-IGNORED)
```
Drop the raw collection CSVs from the rp5 collector into `data/raw/`.
Only `vital_labels.csv` is committed — raw CSI is large and may be private.

## `vital_labels.csv` schema  (one row per (file, ts-interval) of constant HR/RR)

| column         | required | meaning |
|----------------|----------|---------|
| `csv_file`     | yes | filename under `data/raw/` (e.g. `csv_20260612_1430.csv`) |
| `subject_id`   | yes | person ID — the **split grouping unit** (no subject leaks train↔val↔test) |
| `node_id`      | no  | blank → label applies to **all** nodes in the file (each still subject to the SNR gate); set it to bind the label to one node (e.g. only the node the subject sat next to) |
| `ts_start_ms`  | yes | interval start (epoch ms) — matches the `ts_ms` column in the raw CSV |
| `ts_end_ms`    | yes | interval end (epoch ms), exclusive; must be `> ts_start_ms` |
| `hr_bpm`       | yes | ground-truth heart rate over the interval (40–180) |
| `rr_brpm`      | yes | ground-truth breathing rate over the interval (6–40) |
| `label_source` | yes | provenance: `pulseox` / `strap` / `belt` / `metronome` / `fft_weak` |
| `split`        | no  | force `train` / `val` / `test`. Blank → auto split by `subject_id`. |

### How a row becomes window labels
- HR/RR are **piecewise-constant**: split a session into multiple rows when the rate changes.
- A 1000-frame window is labeled by the interval covering its **center timestamp**
  (`label.match: center`). Windows with no covering interval are dropped.
- Windows are also dropped when their heart-band peak **SNR < `snr.gate_db`** (6 dB) — see
  `src/m2_vital/snr.py`. So a labeled interval only yields windows from nodes that
  actually saw the subject's pulse.

### Ground-truth capture (regression needs real labels)
- **HR**: chest strap / pulse-oximeter recorded simultaneously, synced by `ts_ms`.
- **RR**: respiration belt, or metronome-guided breathing (e.g. fixed 15 brpm).
- **Weak fallback**: `label_source = fft_weak` uses the heart-band FFT peak as a weak
  label. These are allowed in **train only** — `weak_excluded_splits: [val, test]`
  forces val/test to use real-device labels (a model trained only on FFT just relearns
  the FFT). The loader raises if a weak label lands in an excluded split.

## Raw CSV format (from rp5 collector)
Columns: `stream_id, node_id, ts_ms, raw_0..63, resp_0..63, heart_0..63`.
**M2 uses `resp_0..63` ‖ `heart_0..63`** (128 feats/frame); `raw_0..63` belongs to M1.
The resp/heart bands are **already Butterworth-bandpassed on the ESP** — do NOT re-filter
(db_spec: scipy filtering removed from the RPi path). Loader groups rows by `node_id`
and windows each node's stream independently (M2 = per-node; no 5-node early fusion).

See `configs/m2_vital.yaml` for `window_frames`, `stride_frames`, `snr.gate_db`, etc.
