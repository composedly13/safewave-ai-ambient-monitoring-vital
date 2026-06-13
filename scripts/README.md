# scripts/ — operational entry points

The training pipeline is driven through the package, not standalone scripts:

```bash
pip install -e .                                    # installs deps + m2_vital package
python -m m2_vital.config configs/m2_vital.yaml     # (implicit) validates hard contracts on load
python -m m2_vital.model                            # model shape + param + output-range sanity
python -m m2_vital.dataset configs/m2_vital.yaml    # per-split window counts + SNR distribution
python -m m2_vital.train  --config configs/m2_vital.yaml          # [feature/m2-vital]
python -m m2_vital.export --config configs/m2_vital.yaml --ckpt runs/best.pt   # [feature/m2-vital]
```

## rp5 patch bundle (produced by `m2_vital.export`, lands in feature/m2-vital)

Switching rp5's M2 from the random `ViFiVitalModel` (flat `(B,256)` FC) to this
trained PulseFi LSTM requires **three** edits in the inference repo, shipped together.
Ship a subset → ONNX shape mismatch or wrong framing → inference fails.

### 1. `scripts/export_m2_frenel_vital_onnx.py` — model + weights
- Replace `ViFiVitalModel` (256→FC) with the PulseFi LSTM, dummy input `(1, 1000, 128)`,
  load **this repo's trained `state_dict`** instead of random init.
- Fix the HR scale **40–200 → 40–180** to match the rp5 fallback clamp and our config.
- Keep opset 17, output `vital_signs` = `[RR, HR]`.

### 2. `ai/experts/m2_frenel_vital.py._preprocess` — flat 256 → (T, 128) window

**Before**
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

**After**
```python
WINDOW_FRAMES = 1000     # HARD CONTRACT: must equal M2 training window_frames
FEATS_PER_FRAME = 128    # data_resp64 ‖ data_heart64

def _preprocess(self, signal_data):
    data = np.asarray(signal_data, dtype=np.float32).reshape(-1)
    F, T = self.FEATS_PER_FRAME, self.WINDOW_FRAMES
    n = data.size // F                       # drop a partial trailing frame
    if n == 0:
        return np.zeros((T, F), dtype=np.float32)
    data = data[: n * F].reshape(n, F)       # (frames, 128) — frame-major
    if n < T:                                # left zero-pad, newest frame at the end
        data = np.vstack([np.zeros((T - n, F), np.float32), data])
    else:
        data = data[-T:]                     # keep the most recent T frames
    return data
```
And `_infer_onnx`'s feed changes from `data.reshape(1, -1)` (1,256) to
`data[np.newaxis, ...]` (1, T, 128).

### 3. `ai/main.py` — NEW resp/heart accumulation buffer  ⚠️ not a tweak, a new feature
The current loop processes each CSI message independently and never accumulates
(`_decode_csi_payload` → flat array → `_preprocess` truncates). There is **no windowing
today**. The M2 model needs a rolling per-node buffer of the last `T` frames, each frame
being `data_resp64 ‖ data_heart64` in **frame-major** order (matching patch #2's reshape).
Until this buffer exists, the LSTM has no real sequence to consume.

> **Layout contract:** the flat array handed to `_preprocess` is frame-major
> (`frame0[0..127], frame1[0..127], …`). If rp5 ever emits channel-major, patch #2's
> reshape axis flips — keep the two in lockstep.
