# SafeWave-AI · M2 vital-signs training

Trains the M2 (breathing-rate + heart-rate) model from self-collected CSI data and
exports `m2_frenel_vital.onnx` for the **rp5 inference repo** to load. rp5 already has
an export script, but it ships a *randomly initialized* `ViFiVitalModel` (flat 256-dim
FC) with no training code — its output is meaningless. This repo fills that gap with a
real, trained PulseFi-style LSTM.

## Hard contracts (do NOT change — derived from rp5 db_spec_v2 + inference code)

| Contract | Value | Why |
|----------|-------|-----|
| Input tensor | `(B, 1000, 128)` | per frame `data_resp64 ‖ data_heart64`; 1000 frames = 10 s @ 100 Hz (one full period of the 0.1 Hz / 6 brpm floor). |
| Bands | resp 0.1–0.6 Hz, heart 0.8–3.0 Hz | **already Butterworth-bandpassed on the ESP** — never re-filter (db_spec removed scipy from RPi). |
| Output | `vital_signs` `(B,2) = [RR, HR]` | rp5 `_infer_onnx` reads `output[0]=breathing_rate`, `output[1]=heart_rate`. Order FIXED. |
| Ranges | RR 6–40 brpm, HR 40–180 bpm | scaled-sigmoid heads make out-of-range output structurally impossible. (rp5 export currently mis-scales HR to 200 — fixed by our patch.) |
| Sample rate | 100 Hz | ESP tx == CSI_FS == M2 train fs (db_spec checklist #3). |
| Node handling | 1 node × 1000 frames, **SNR-gated** | M2 is per-node. **No 5-node early fusion** — far nodes are gated out, not concatenated. |
| ONNX | opset 17, input `signal_features` | rp5 ONNX I/O contract. |

## Node selection / SNR gating (the M2-specific problem)
5 nodes collect at once but only nodes near the subject carry a real cardiac peak. Far
nodes let motion + breathing harmonics dominate 0.8–3.0 Hz and produce bogus peaks (a
node reading 152 bpm while another reads correctly at the same instant). So each node
window gets a **heart-band peak SNR** and windows below the gate are **excluded**:

`SNR_dB = 10·log10(P_peak / median(P_background))` over the 0.8–3.0 Hz bins, measured on
the **raw** (pre-normalization) heart block. **Gate = 6 dB** (peak ≥ 4× background;
confirmed). `train.py` logs the per-node SNR distribution first so the threshold can be
retuned on real data. Recommend adding a `vital_snr` field to rp5 `node:{N}:health`.

## Repo layout
```
safewave-ai-ambient-monitoring-M2/
├── README.md                     this file
├── pyproject.toml                package metadata (pip install -e .)
├── requirements.txt              pinned deps (torch, onnx, pandas, sklearn…)
├── .gitignore                    raw CSI / artifacts ignored; vital_labels.csv tracked
├── configs/
│   └── m2_vital.yaml             all knobs; hard contracts validated on load
├── data/
│   ├── README.md                 vital_labels.csv schema + raw CSV format
│   ├── vital_labels.csv          file↔interval↔(HR,RR) map (TRACKED)
│   └── raw/                      collection CSVs csv_*.csv (git-ignored)
├── scripts/
│   └── README.md                 entry points + rp5 patch bundle (before/after)
└── src/
    └── m2_vital/
        ├── __init__.py
        ├── config.py             typed config + contract validation
        ├── snr.py                heart-band peak SNR gate (torch-free)
        ├── dataset.py            vital_labels.csv + CSV → (N,1000,128) + (RR,HR), SNR-gated
        ├── model.py              PulseFi LSTM → [RR, HR] (B,2)
        ├── train.py              train loop            [stub → feature/m2-vital]
        └── export.py             torch → ONNX opset 17 [stub → feature/m2-vital]
runs/                             checkpoints + exported onnx (git-ignored)
```

## Quickstart
```bash
pip install -e .
# put collection CSVs in data/raw/, fill data/vital_labels.csv, then:
python -m m2_vital.model                            # model shape + param + range sanity
python -m m2_vital.dataset configs/m2_vital.yaml    # per-split window counts + SNR distribution
```

## ⚠️ rp5 sync requirement (must land together)
Switching rp5 from the random `ViFiVitalModel` to this trained LSTM needs **three** edits
in the inference repo, in the same change (see `scripts/README.md` for full before/after):

1. `scripts/export_m2_frenel_vital_onnx.py` — PulseFi LSTM + load this repo's `state_dict`; HR 200→180.
2. `ai/experts/m2_frenel_vital.py._preprocess` — flat 256 → `(T, 128)` window (+ `_infer_onnx` feed reshape).
3. `ai/main.py` — **new** rolling per-node `resp‖heart` accumulation buffer feeding `(T,128)`.
   The current loop has **no windowing at all**, so this is a new feature, not a tweak — the
   single biggest gap between db_spec_v2 and the shipped inference code.

Ship a subset → ONNX shape mismatch or a model fed garbage framing → inference fails.

## Branches
`chore/scaffold` → `develop` → `feature/m2-vital`. PR per stage.
This is the `chore/scaffold` deliverable: structure + config + SNR gate + data loader.
