#!/usr/bin/env python
"""M2 결정론적 스펙트럼 추정기를 ONNX(opset 17)로 내보내고 검증한다.

이 그래프에는 **학습된 가중치가 하나도 없다.** 전부 상수다:
  - 선형 추세제거의 설계행렬 A(3000x2)와 유사역행렬 B(2x3000)
  - DFT의 cos/sin 기저 (151x3000 두 개)
둘 다 frozen Linear weight 로 박혀 있고, torch.fft 는 쓰지 않는다.
그래서 이 파일을 다시 돌리면 비트 단위로 같은 ONNX가 나온다.

목적은 성능이 아니라 **팀 병합용 입출력 계약 확정**이다.
왜 bpm 값을 믿으면 안 되는지는 docs/M2_HANDOFF.md 의 "유의사항" 을 먼저 읽을 것.

실행:
  python scripts/export_m2_spectrum.py            # 내보내기 + 검증 4종
  python scripts/export_m2_spectrum.py --no-verify
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 계약 상수와 전처리는 scripts/m2_runtime.py 가 단일 기준이다. 여기서 다시 정의하지 않는다
# — 두 벌로 두면 반드시 어긋나고, 그때 ONNX 는 런타임이 안 주는 입력으로 검증된다.
from m2_runtime import (  # noqa: E402
    BIN_HZ, BPM_PER_BIN, DEFAULT_ONNX, FS_HZ, GUARD_SUBCARRIERS,
    HEART_BIN_HI, HEART_BIN_LO, INPUT_NAME, N_BINS, N_LIVE_SUB, N_NODES,
    N_SUB, N_TIME, OUTPUT_NAMES, RESP_BIN_HI, RESP_BIN_LO,
    preprocess_window as _preprocess,
)

EPS_MAG = 1e-12      # sqrt(re^2+im^2+eps) — 0에서의 기울기 폭발 방지
EPS_SNR = 1e-12
DB_PER_LN = 20.0 / math.log(10.0)   # 20*log10(r) = 8.6859 * ln(r)

OPSET = 17


# ─────────────────────────────────────────────────────────────────────────────
# 고정 가중치 생성
# ─────────────────────────────────────────────────────────────────────────────
def detrend_matrices() -> Tuple[np.ndarray, np.ndarray]:
    """선형 추세제거용 (A, B). A=(3000,2) 설계행렬, B=(2,3000) 유사역행렬.

    추세 = A @ (B @ x). 3000x3000 투영행렬(36 MB)을 만들지 않는 이유가 이것이다.
    float64 로 풀고 float32 로 떨어뜨린다.
    """
    t = np.arange(N_TIME, dtype=np.float64)
    A = np.stack([t, np.ones_like(t)], axis=1)     # (3000, 2)
    B = np.linalg.pinv(A)                          # (2, 3000)
    return A.astype(np.float32), B.astype(np.float32)


def dft_bases() -> Tuple[np.ndarray, np.ndarray]:
    """bin 0..150 만 뽑는 실수 DFT 기저 (151,3000) 두 개.

    X[k] = sum_n x[n] * exp(-j2*pi*k*n/N)
      re[k] = sum_n x[n]*cos(2*pi*k*n/N)
      im[k] = sum_n x[n]*sin(2*pi*k*n/N)   (부호는 크기에 영향 없음)
    """
    n = np.arange(N_TIME, dtype=np.float64)
    k = np.arange(N_BINS, dtype=np.float64)
    ang = 2.0 * np.pi * np.outer(k, n) / N_TIME    # (151, 3000)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def channel_mask() -> np.ndarray:
    """가드 제외 52채널만 1 인 (64,1) 마스크.

    가드 채널은 이미 0 이지만 크기 계산에 sqrt(0+0+1e-12)=1e-6 가 남는다.
    그대로 64로 나누면 편향이 생기므로 마스크로 지우고 52로 나눈다.
    """
    m = np.ones((N_SUB, 1), dtype=np.float32)
    m[list(GUARD_SUBCARRIERS), 0] = 0.0
    return m


# ─────────────────────────────────────────────────────────────────────────────
# 그래프
# ─────────────────────────────────────────────────────────────────────────────
class M2SpectrumEstimator(nn.Module):
    """(1,3,64,3000) → 스펙트럼·bpm·SNR. 학습 파라미터 없음(전부 buffer/frozen)."""

    def __init__(self) -> None:
        super().__init__()
        A, B = detrend_matrices()
        cos_b, sin_b = dft_bases()

        # Linear(in, out, bias=False).weight 는 (out, in) 이다.
        self.trend_coef = nn.Linear(N_TIME, 2, bias=False)        # x @ B^T
        self.trend_expand = nn.Linear(2, N_TIME, bias=False)      # coef @ A^T
        self.dft_re = nn.Linear(N_TIME, N_BINS, bias=False)
        self.dft_im = nn.Linear(N_TIME, N_BINS, bias=False)

        with torch.no_grad():
            self.trend_coef.weight.copy_(torch.from_numpy(B))      # (2,3000)
            self.trend_expand.weight.copy_(torch.from_numpy(A))    # (3000,2)
            self.dft_re.weight.copy_(torch.from_numpy(cos_b))      # (151,3000)
            self.dft_im.weight.copy_(torch.from_numpy(sin_b))      # (151,3000)
        for p in self.parameters():
            p.requires_grad_(False)

        self.register_buffer("chan_mask", torch.from_numpy(channel_mask()))  # (64,1)

    # ── 대역 하나에서 (bpm, snr_db) 뽑기 ──────────────────────────────────
    @staticmethod
    def _band_stats(spec: torch.Tensor, lo: int, hi: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """spec (1,3,151) 의 [lo,hi) 구간에서 ArgMax bpm 과 peak/median SNR.

        SNR 은 '크기 스펙트럼의 20*log10' 이다. 같은 양의 파워비 dB 와 같은 값이라
        snr.py 의 6 dB 게이트와 눈금이 맞는다. (채널 결합 방식 차이는 HANDOFF 4절 참조)

        median 은 ONNX 에 Median 연산이 없어서 TopK 내림차순 정렬 + 고정 Slice 로 구한다.
        포물선 보간은 넣지 않는다 — ArgMax bin 그대로다.
        """
        band = spec[..., lo:hi]                    # (1,3,n)
        n = hi - lo

        idx = torch.argmax(band, dim=-1)           # (1,3) int64, 동점이면 앞쪽
        bpm = (idx.to(spec.dtype) + float(lo)) * BPM_PER_BIN

        vals, _ = torch.topk(band, k=n, dim=-1, largest=True, sorted=True)   # 내림차순
        peak = vals[..., 0:1]

        # 배경 = peak 을 뺀 n-1 개 (vals[1:]). 그 중앙값.
        m = n - 1
        if m % 2 == 1:                  # 홀수 → 가운데 하나
            j = 1 + (m - 1) // 2
            med = vals[..., j:j + 1]
        else:                           # 짝수 → 가운데 둘의 평균
            j = 1 + m // 2 - 1
            med = (vals[..., j:j + 1] + vals[..., j + 1:j + 2]) * 0.5

        ratio = (peak + EPS_SNR) / (med + EPS_SNR)
        snr_db = DB_PER_LN * torch.log(ratio)
        return bpm, snr_db.squeeze(-1)

    def forward(self, csi_window: torch.Tensor):
        # csi_window: (1, 3, 64, 3000) — 프레임별 피크 정규화 + 가드 0 이 적용된 상태
        coef = self.trend_coef(csi_window)          # (1,3,64,2)
        trend = self.trend_expand(coef)             # (1,3,64,3000)
        detrended = csi_window - trend

        re = self.dft_re(detrended)                 # (1,3,64,151)
        im = self.dft_im(detrended)
        mag = torch.sqrt(re * re + im * im + EPS_MAG)

        mag = mag * self.chan_mask                  # 가드 제거 (64,1) 브로드캐스트
        spec = mag.sum(dim=-2) / float(N_LIVE_SUB)  # (1,3,151) 52채널 평균 크기

        resp_bpm, resp_snr = self._band_stats(spec, RESP_BIN_LO, RESP_BIN_HI)
        heart_bpm, heart_snr = self._band_stats(spec, HEART_BIN_LO, HEART_BIN_HI)

        # 계약대로 batch 축을 뗀다: (3,151), (3,).
        # squeeze(0) 이 아니라 고정 크기 reshape 을 쓴다. squeeze 는 batch>1 일 때
        # ORT 가 경고만 내고 (B,3,151) 을 그대로 흘려보내 계약을 조용히 깬다.
        # 고정 reshape 은 원소 수가 안 맞으면 런타임 오류를 낸다 — 시끄럽게 실패하는 쪽이 맞다.
        return (
            spec.reshape(N_NODES, N_BINS),
            resp_bpm.reshape(N_NODES),
            resp_snr.reshape(N_NODES),
            heart_bpm.reshape(N_NODES),
            heart_snr.reshape(N_NODES),
        )


# ─────────────────────────────────────────────────────────────────────────────
def export(onnx_path: str) -> M2SpectrumEstimator:
    model = M2SpectrumEstimator().eval()
    dummy = torch.zeros(1, N_NODES, N_SUB, N_TIME, dtype=torch.float32)
    os.makedirs(os.path.dirname(os.path.abspath(onnx_path)), exist_ok=True)
    torch.onnx.export(
        model,
        (dummy,),
        onnx_path,
        input_names=[INPUT_NAME],
        output_names=list(OUTPUT_NAMES),
        # dynamic_axes 없음 — batch 를 1 로 고정한다. 창 단위 스트리밍 추정기라
        # 배치 추론을 지원하지 않고, 출력 계약에도 batch 축이 없다.
        opset_version=OPSET,
        do_constant_folding=True,
    )
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 검증
# ─────────────────────────────────────────────────────────────────────────────
def verify(model: M2SpectrumEstimator, onnx_path: str) -> bool:
    import onnxruntime as ort

    ok = True
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    # ── 1. 로드 + shape ─────────────────────────────────────────────────
    print("[1] onnxruntime 로드 및 shape")
    inp = sess.get_inputs()[0]
    print(f"    입력  {inp.name:<14} {inp.shape} {inp.type}")
    rng = np.random.default_rng(1337)
    rnd = rng.standard_normal((1, N_NODES, N_SUB, N_TIME)).astype(np.float32)
    rnd[:, :, list(GUARD_SUBCARRIERS), :] = 0.0
    outs = sess.run(None, {INPUT_NAME: rnd})
    expect = {"resp_spectrum": (N_NODES, N_BINS), "resp_bpm": (N_NODES,),
              "resp_snr_db": (N_NODES,), "heart_bpm": (N_NODES,), "heart_snr_db": (N_NODES,)}
    for meta, arr in zip(sess.get_outputs(), outs):
        want = expect[meta.name]
        good = tuple(arr.shape) == want and arr.dtype == np.float32
        ok &= good
        print(f"    출력  {meta.name:<14} 선언={meta.shape} 실제={arr.shape} {arr.dtype}"
              f"  기대={want}  {'OK' if good else '불일치!'}")

    # ── 1b. batch>1 은 거부돼야 한다 ───────────────────────────────────
    # batch 를 1 로 고정했으므로 ORT 가 입력 검증 단계에서 거부한다.
    # 그래도 그래프 안쪽의 고정 reshape 은 남겨 뒀다 — 이중 방어다.
    print("\n[1b] batch>1 거부 확인 (창 단위 스트리밍 추정기, 배치 추론 미지원)")
    try:
        sess.run(None, {INPUT_NAME: np.zeros((2, N_NODES, N_SUB, N_TIME), dtype=np.float32)})
        print("     batch=2 가 통과해버렸다 — 계약이 조용히 깨진다!  실패!")
        ok = False
    except Exception as exc:
        print(f"     batch=2 → {type(exc).__name__} 로 거부됨  OK")
        print(f"     ({str(exc).splitlines()[-1][:90]}...)")

    # ── 2. torch vs ORT ────────────────────────────────────────────────
    print("\n[2] PyTorch vs onnxruntime 최대 절대오차 (허용 1e-4)")
    with torch.no_grad():
        t_outs = model(torch.from_numpy(rnd))
    worst = 0.0
    for name, t, o in zip(OUTPUT_NAMES, t_outs, outs):
        d = float(np.max(np.abs(t.numpy() - o)))
        worst = max(worst, d)
        print(f"    {name:<14} max|diff| = {d:.3e}")
    passed = worst < 1e-4
    ok &= passed
    print(f"    → 전체 최대 {worst:.3e}  {'통과' if passed else '실패'}")

    # ── 3. 합성 사인파 ──────────────────────────────────────────────────
    t = np.arange(N_TIME) / FS_HZ
    live = [c for c in range(N_SUB) if c not in GUARD_SUBCARRIERS]
    half_bin = BPM_PER_BIN / 2.0
    cases = (0.20, 7.0 / 30.0, 0.30, 0.25)

    print(f"\n[3a] 합성 사인파를 그래프에 직접 입력 → 기저 행렬 검증")
    print(f"     bin 간격 {BPM_PER_BIN:.1f} 회/분 → 보간 없는 ArgMax 의 이론 최대 오차 = 반 bin {half_bin:.1f}")
    for f_hz in cases:
        g = np.zeros((1, N_NODES, N_SUB, N_TIME), dtype=np.float32)
        g[:, :, live, :] = np.sin(2 * np.pi * f_hz * t).astype(np.float32)[None, None, None, :]
        got = sess.run(None, {INPUT_NAME: g})[1]              # resp_bpm
        exp_bpm = f_hz * 60.0
        err = float(np.max(np.abs(got - exp_bpm)))
        k = f_hz * N_TIME / FS_HZ                              # 이 주파수의 정확한 bin 위치
        on_bin = abs(k - round(k)) < 1e-9
        # bin 중심이면 오차 0 이어야 하고, 아니면 반 bin 까지가 원리적 한계다.
        tol = 1e-6 if on_bin else half_bin + 1e-6
        good = err <= tol
        ok &= good
        note = f"bin {k:.1f} 중심" if on_bin else f"bin {k:.1f} (비정수)"
        print(f"     {f_hz:.4f} Hz ({note:<16}) 기대 {exp_bpm:5.1f} → 실제 {got}"
              f"  오차 {err:.1f}  허용 {tol:.1f}  {'OK' if good else '실패!'}")
    print(f"     ※ 0.25 Hz 는 bin {0.25*N_TIME/FS_HZ:.1f} 로 정확히 두 bin 사이에 걸린다.")
    print(f"       15.0 회/분은 {BPM_PER_BIN:.1f}의 배수가 아니므로 ArgMax 로는 나올 수 없고")
    print(f"       14.0 또는 16.0 만 가능하다. 오차 {half_bin:.1f} 이 이 설계의 한계다.")
    print( "       bin 중심 주파수 세 개가 오차 0 으로 맞으므로 기저 행렬은 정확하다.")

    print("\n[3b] 같은 사인파를 전처리(프레임 피크 정규화)를 거쳐 입력 — 중요한 발견")
    frames = np.zeros((N_NODES, N_TIME, N_SUB), dtype=np.float32)
    frames[:, :, live] = (1.0 + 0.5 * np.sin(2 * np.pi * 0.25 * t)).astype(np.float32)[None, :, None]
    pre_cm = _preprocess(frames)
    got = sess.run(None, {INPUT_NAME: pre_cm})[1]
    resid = float(np.abs(pre_cm[0, 0, live, :]).std(axis=1).max())
    print(f"     정규화 후 채널별 시간축 표준편차 최대 = {resid:.3e}  (사인파가 남아 있으면 >0)")
    print(f"     resp_bpm = {got}  ← 신호가 지워져 빈 대역의 첫 bin 만 남는다")
    print("     프레임 피크 정규화는 프레임마다 최댓값으로 나누는 연산이라, 모든 채널이 똑같이")
    print("     흔들리는 '공통모드' 변조를 정확히 0 으로 만든다. 계약상 전처리가 이렇게 정의돼")
    print("     있으므로, 공통모드로만 실리는 호흡 성분은 이 파이프라인에서 원리적으로 못 본다.")

    print("\n[3c] 채널별로 다르게 실린(차동) 변조는 전처리를 통과하는가")
    gain = np.linspace(-1.0, 1.0, len(live)).astype(np.float32)
    frames = np.zeros((N_NODES, N_TIME, N_SUB), dtype=np.float32)
    frames[:, :, live] = (1.0 + 0.3 * np.outer(
        np.sin(2 * np.pi * 0.30 * t).astype(np.float32), gain))[None, :, :]
    got = sess.run(None, {INPUT_NAME: _preprocess(frames)})[1]
    # 0.30 Hz 는 bin 9 정중앙이지만, 피크 정규화가 비선형이라 반 bin 여유를 준다.
    err_3c = float(np.max(np.abs(got - 18.0)))
    good = err_3c <= half_bin + 1e-6
    ok &= good
    print(f"     0.30 Hz 차동 변조 기대 18.0 → 실제 {got}  오차 {err_3c:.1f}  {'OK' if good else '실패!'}")
    print("     차동 성분은 살아남는다. 즉 전처리 자체는 정상이고, 실제 CSI 호흡이 서브캐리어마다")
    print("     다르게 실리는 한 이 경로로 검출 가능하다.")

    # ── 4. 실제 창 ─────────────────────────────────────────────────────
    print("\n[4] out/vital_spectrum.csv 를 만든 실제 창으로 비교")
    ok &= _verify_real_window(sess, model)
    return ok


def _numpy_reference(pre: np.ndarray) -> dict:
    """ONNX 와 같은 정의를 numpy 로 독립 구현 — 그래프가 의도대로 도는지 교차검증."""
    A, B = detrend_matrices()
    cos_b, sin_b = dft_bases()
    x = pre[0].astype(np.float64)                       # (3,64,3000)
    trend = np.einsum("tk,nck->nct", A.astype(np.float64), np.einsum("kt,nct->nck", B.astype(np.float64), x))
    d = x - trend
    re = np.einsum("bt,nct->ncb", cos_b.astype(np.float64), d)
    im = np.einsum("bt,nct->ncb", sin_b.astype(np.float64), d)
    mag = np.sqrt(re ** 2 + im ** 2 + EPS_MAG)
    mask = channel_mask().astype(np.float64)[:, 0]
    spec = (mag * mask[None, :, None]).sum(axis=1) / N_LIVE_SUB     # (3,151)

    out = {"resp_spectrum": spec}
    for tag, lo, hi in (("resp", RESP_BIN_LO, RESP_BIN_HI), ("heart", HEART_BIN_LO, HEART_BIN_HI)):
        band = spec[:, lo:hi]
        idx = band.argmax(axis=1)
        out[f"{tag}_bpm"] = (idx + lo) * BPM_PER_BIN
        snr = []
        for r in range(band.shape[0]):
            s = np.sort(band[r])[::-1]
            bg = s[1:]
            snr.append(DB_PER_LN * math.log((s[0] + EPS_SNR) / (float(np.median(bg)) + EPS_SNR)))
        out[f"{tag}_snr_db"] = np.array(snr)
    return out


def _verify_real_window(sess, model: M2SpectrumEstimator) -> bool:
    import pandas as pd

    res_csv = os.path.join(_REPO_ROOT, "out", "vital_spectrum.csv")
    if not os.path.isfile(res_csv):
        print(f"    건너뜀 — {res_csv} 가 없다. 먼저 scripts/vital_spectrum.py 를 돌려라.")
        return True

    res = pd.read_csv(res_csv)
    row = res.iloc[0]
    rawdir = r"D:\safewave-ai-ambient-monitoring-pose\data\raw_main"
    src = os.path.join(rawdir, str(row["csv_file"]))
    if not os.path.isfile(src):
        print(f"    건너뜀 — 원본 CSV 없음: {src}")
        return True

    cols = ["node_id", "ts_ms"] + [f"raw_{i}" for i in range(N_SUB)]
    df = pd.read_csv(src, usecols=cols)
    start = int(round(float(row["win_start_sec"]) * FS_HZ))

    frames = np.zeros((N_NODES, N_TIME, N_SUB), dtype=np.float32)
    node_ids = sorted(df["node_id"].unique())
    for i, node in enumerate(node_ids[:N_NODES]):
        g = df[df["node_id"] == node].sort_values("ts_ms")
        blk = g[[f"raw_{j}" for j in range(N_SUB)]].to_numpy(np.float32)
        frames[i] = blk[start:start + N_TIME]

    pre = _preprocess(frames)
    outs = sess.run(None, {INPUT_NAME: pre})
    got = dict(zip(OUTPUT_NAMES, outs))
    ref = _numpy_reference(pre)
    with torch.no_grad():
        t_outs = dict(zip(OUTPUT_NAMES, (o.numpy() for o in model(torch.from_numpy(pre)))))

    print(f"    창: {row['csv_file']}  win_start={row['win_start_sec']}s  ({N_TIME}프레임)")
    print(f"    창 길이가 vital_spectrum.csv 와 같아져서 이제 bin 격자까지 동일하다.")
    ok = True
    # 실제 데이터는 resp_spectrum 크기가 ~20 까지 올라간다(DFT 를 1/N 로 정규화하지 않으므로).
    # 3000항 float32 누적의 순서 차이만으로 절대오차가 1e-4 근처까지 뜬다. 그래서 여기서는
    # 상대오차로 판정하고 절대오차는 같이 찍어 숨기지 않는다.
    # (지시된 1e-4 절대 기준은 검증 [2] 에서 무작위 입력으로 이미 통과했다.)
    REL_TOL = 1e-5
    print(f"    (a) torch vs ORT — 둘 다 float32. 판정은 상대오차 < {REL_TOL:.0e}")
    for name in OUTPUT_NAMES:
        d = float(np.max(np.abs(t_outs[name] - got[name])))
        scale = max(float(np.max(np.abs(t_outs[name]))), 1e-9)
        rel = d / scale
        good = rel < REL_TOL
        ok &= good
        flag = "" if d < 1e-4 else "   ← 절대 1e-4 초과(float32 누적 한계)"
        print(f"        {name:<14} max|diff|={d:.3e}  상대={rel:.3e}  "
              f"{'OK' if good else '실패!'}{flag}")

    print(f"\n    (b) ORT vs numpy(float64) 독립구현 — 정의가 같은지 교차검증")
    for name in OUTPUT_NAMES:
        scale = max(float(np.max(np.abs(ref[name]))), 1e-9)
        rel = float(np.max(np.abs(got[name] - ref[name]))) / scale
        good = rel < REL_TOL
        ok &= good
        print(f"        {name:<14} 상대오차 = {rel:.3e}  {'OK' if good else '실패!'}")

    # (c) 같은 창·같은 bin 격자이므로 vital_spectrum.csv 와 직접 대조할 수 있다.
    #     남은 차이는 두 가지뿐: 채널 결합(64ch 파워평균 vs 52ch 크기평균),
    #     그리고 피크 정밀화(CSV 는 포물선 보간, ONNX 는 ArgMax bin).
    same = res[(res["csv_file"] == row["csv_file"]) &
               (res["win_start_sec"] == row["win_start_sec"])]
    print()
    print("    (c) vital_spectrum.csv 와 같은 창 대조 (ONNX 는 ArgMax, CSV 는 포물선 보간)")
    print(f"        {'node':>5} │ {'ONNX rr':>8}{'CSV rr':>8}{'차':>6} │"
          f" {'ONNX hr':>8}{'CSV hr':>8}{'차':>6} │ {'ONNX hrSNR':>11}{'CSV hrSNR':>10}")
    print("        " + "─" * 80)
    half_bin = BPM_PER_BIN / 2.0
    for i, node_id in enumerate(node_ids[:N_NODES]):
        r = same[same["node_id"] == node_id]
        if r.empty:
            continue
        r = r.iloc[0]
        d_rr = float(got["resp_bpm"][i]) - float(r["rr_bpm"])
        d_hr = float(got["heart_bpm"][i]) - float(r["hr_bpm"])
        print(f"        {int(node_id):>5} │ {got['resp_bpm'][i]:>8.1f}{r['rr_bpm']:>8.1f}{d_rr:>+6.1f} │"
              f" {got['heart_bpm'][i]:>8.1f}{r['hr_bpm']:>8.1f}{d_hr:>+6.1f} │"
              f" {got['heart_snr_db'][i]:>11.2f}{r['hr_snr_db']:>10.2f}")
    print(f"        ※ bpm 차가 반 bin({half_bin:.1f}) 안이면 포물선 보간 유무로 설명된다.")
    print( "          SNR 차는 채널 결합 방식 차이다 (HANDOFF 4절).")
    return ok


# ─────────────────────────────────────────────────────────────────────────────
def main(argv=None) -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    ap = argparse.ArgumentParser(description="M2 결정론적 스펙트럼 추정기 ONNX 내보내기")
    ap.add_argument("--onnx", default=DEFAULT_ONNX)
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args(argv)

    print(f"torch {torch.__version__}  opset {OPSET}")
    print(f"입력 계약 : {INPUT_NAME} (1,{N_NODES},{N_SUB},{N_TIME}) float32, dynamic 축 없음(batch 고정 1)")
    print(f"bin 간격  : {BIN_HZ:.6f} Hz ({BPM_PER_BIN:.1f} 회/분)  |  bin 0..{N_BINS-1}"
          f"  |  호흡 bin {RESP_BIN_LO}..{RESP_BIN_HI-1}({RESP_BIN_HI-RESP_BIN_LO}개)"
          f"  심박 bin {HEART_BIN_LO}..{HEART_BIN_HI-1}({HEART_BIN_HI-HEART_BIN_LO}개)")
    print(f"학습 파라미터 : 없음 (상수 {2*N_TIME + 2*N_BINS*N_TIME:,} 개 = 추세 {2*N_TIME:,} + DFT {2*N_BINS*N_TIME:,})")
    print()

    model = export(args.onnx)
    size_mb = os.path.getsize(args.onnx) / 1e6
    print(f"내보냄: {args.onnx}  ({size_mb:.2f} MB)")
    print()

    if args.no_verify:
        return 0
    ok = verify(model, args.onnx)
    print()
    print("=" * 70)
    print("검증 전체 통과" if ok else "검증 실패 — 위 '실패' 항목을 보라")
    print("=" * 70)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
