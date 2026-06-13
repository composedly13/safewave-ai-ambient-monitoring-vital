"""M2 vital-signs model: PulseFi-style LSTM (db_spec M2 = PulseFi LSTM).

Input  : (B, T, 128)  — per frame: data_resp64 ‖ data_heart64 (bandpassed on ESP).
Flow   : LSTM encodes the temporal periodicity of breathing (0.1-0.6 Hz) and heart
         (0.8-3.0 Hz) over the window → last hidden state → FC → two regression heads.
Output : (B, 2) = [RR, HR]  — ORDER FIXED. rp5 _infer_onnx reads output[0]=RR, [1]=HR.
         Each head is a scaled sigmoid into its physical range (RR 6-40, HR 40-180),
         mirroring the rp5 ViFi head so out-of-range predictions are structurally impossible.

Differs from rp5's ViFiVitalModel (a flat (B,256) FC over random weights): we model
the (T,128) sequence. The export PR ships the matching rp5 _preprocess patch
(flat 256 → (T,128) window) so inference framing lines up.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .config import ModelCfg


class PulseFiVitalLSTM(nn.Module):
    def __init__(
        self,
        cfg: ModelCfg,
        n_feats: int = 128,
        rr_range: tuple[float, float] = (6.0, 40.0),
        hr_range: tuple[float, float] = (40.0, 180.0),
    ):
        super().__init__()
        self.rr_lo, self.rr_hi = rr_range
        self.hr_lo, self.hr_hi = hr_range

        self.lstm = nn.LSTM(
            input_size=n_feats,
            hidden_size=cfg.lstm_hidden,
            num_layers=cfg.lstm_layers,
            batch_first=True,
            bidirectional=cfg.bidirectional,
            dropout=cfg.dropout if cfg.lstm_layers > 1 else 0.0,
        )
        feat_dim = cfg.lstm_hidden * (2 if cfg.bidirectional else 1)
        self.dropout = nn.Dropout(cfg.dropout)
        self.rr_head = nn.Linear(feat_dim, 1)
        self.hr_head = nn.Linear(feat_dim, 1)

    def _scale(self, raw: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
        return torch.sigmoid(raw) * (hi - lo) + lo

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, 128)
        out, _ = self.lstm(x)            # (B, T, H[*2])
        feat = self.dropout(out[:, -1, :])
        rr = self._scale(self.rr_head(feat), self.rr_lo, self.rr_hi)  # (B, 1)
        hr = self._scale(self.hr_head(feat), self.hr_lo, self.hr_hi)  # (B, 1)
        return torch.cat([rr, hr], dim=1)   # (B, 2) = [RR, HR]  — order FIXED


def build_model(cfg: ModelCfg, n_feats: int = 128) -> PulseFiVitalLSTM:
    return PulseFiVitalLSTM(cfg, n_feats)


if __name__ == "__main__":
    # Sanity: shapes + param count + output-range check.
    from .config import load_config
    cfg = load_config("configs/m2_vital.yaml")
    n_feats = cfg.tensor.feats_per_frame + (1 if cfg.snr.as_feature else 0)
    net = build_model(cfg.model, n_feats)
    x = torch.zeros(4, cfg.tensor.window_frames, n_feats)
    y = net(x)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"input  {tuple(x.shape)}  ->  output {tuple(y.shape)}  (cols = [RR, HR])")
    print(f"RR in [{y[:,0].min():.1f},{y[:,0].max():.1f}]  HR in [{y[:,1].min():.1f},{y[:,1].max():.1f}]")
    print(f"params: {n_params:,}")
