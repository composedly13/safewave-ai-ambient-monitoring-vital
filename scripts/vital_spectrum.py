#!/usr/bin/env python
"""M2 생체신호 — 스펙트럼 방식 타당성 검증 (학습 없음 / 라벨 없음).

무엇을 하는가
  CSI raw 시계열을 노드별로 100 Hz 균일 격자에 올리고, 창 단위 파워 스펙트럼에서
  호흡 대역(0.1-0.6 Hz)과 심박 대역(0.8-3.0 Hz)의 지배 피크를 찾아 RR/HR 후보를 낸다.
  그리고 "사람이 있는 녹화"와 "빈 방 녹화"를 대조해 그 피크가 진짜 생체신호인지 판정한다.

왜 이렇게 하는가
  기준 장비(맥박 산소측정기)가 없어 (HR, RR) 정답이 없다. 정답 없이 확인할 수 있는 것은
  "빈 방에서는 안 뜨고 사람이 있을 때만 뜨는가" 하나뿐이다. 이 스크립트는 그것만 본다.

쓰지 않는 것
  m2_vital 의 dataset / train / model / export 는 건드리지 않는다. snr.py 는 수정 없이
  import 해서 쓴다 (band_power_spectrum, peak_snr_db).

사용 예
  python scripts/vital_spectrum.py
  python scripts/vital_spectrum.py --pattern "*_normal_empty.csv" --window-sec 60
"""
from __future__ import annotations

import argparse
import fnmatch
import math
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# src/ 를 import 경로에 올린다 (레포를 설치하지 않아도 돌게).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_REPO_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from m2_vital.snr import band_power_spectrum, peak_snr_db  # noqa: E402  (경로 설정 후 import)

# ─────────────────────────────────────────────────────────────────────────────
# 고정 상수 — 펌웨어 biquad_coeffs.h / configs/m2_vital.yaml 과 같은 값.
# 결과를 좋게 보이려고 바꾸지 말 것. 바꿨다면 보고서에 적을 것.
# ─────────────────────────────────────────────────────────────────────────────
RESP_LOW_HZ, RESP_HIGH_HZ = 0.1, 0.6      # 호흡 6-36 회/분
HEART_LOW_HZ, HEART_HIGH_HZ = 0.8, 3.0    # 심박 48-180 bpm
GATE_DB = 6.0                              # configs/m2_vital.yaml snr.gate_db
FS_HZ = 100.0
MAX_GAP_MS = 100.0                         # 이보다 큰 구멍을 품은 창은 폐기

# 생리적으로 말이 되는 범위 — 판정의 보조 지표로만 쓴다 (게이트가 아니다).
RR_PLAUSIBLE = (10.0, 24.0)    # 회/분, 안정 시 성인
HR_PLAUSIBLE = (50.0, 110.0)   # bpm, 안정 시 성인

# 판정 규칙의 통과율 문턱 — 저자가 정한 값이며 데이터를 보고 고르지 않았다.
PASS_HI = 0.50   # 이 이상이면 "뜬다"
PASS_LO = 0.20   # 이 이하면 "안 뜬다"

TS_WRAP = 1 << 32   # ts_ms 는 Unix ms 의 하위 32비트


# ─────────────────────────────────────────────────────────────────────────────
# 파일 이름 → 태그
# ─────────────────────────────────────────────────────────────────────────────
_NAME_RE = re.compile(r"^csi_\d{8}_\d{4}_(?P<tag>.+)$")


def tag_from_filename(path: str) -> str:
    """csi_20260916_1353_normal_empty.csv → 'normal_empty'. 형식이 다르면 'unknown'."""
    stem = os.path.splitext(os.path.basename(path))[0]
    m = _NAME_RE.match(stem)
    return m.group("tag") if m else "unknown"


# ─────────────────────────────────────────────────────────────────────────────
# 시간축 정리
# ─────────────────────────────────────────────────────────────────────────────
def unwrap_ts_ms(ts: np.ndarray) -> np.ndarray:
    """ts_ms 가 2^32 에서 되감기면 이어 붙인다.

    ts_ms 는 Unix ms 의 하위 32비트라 약 49.7일마다 0으로 돌아간다. 한 파일이
    1분 남짓이라 실제로 걸릴 확률은 낮지만, 걸렸을 때 조용히 틀리는 쪽이 더 나쁘다.
    """
    t = ts.astype(np.int64)
    if t.size < 2:
        return t
    d = np.diff(t)
    # 큰 음수 점프 = 되감기. 되감기 지점 이후를 전부 밀어 올린다.
    jumps = np.where(d < -(TS_WRAP // 2))[0]
    if jumps.size:
        bump = np.zeros_like(t)
        for j in jumps:
            bump[j + 1:] += TS_WRAP
        t = t + bump
    return t


@dataclass
class NodeSeries:
    """한 파일·한 노드의 균일 격자 시계열."""
    node_id: int
    data: np.ndarray            # (T, 64) 100 Hz 균일 격자
    t0_ms: int                  # 격자 0번 샘플의 원본 ts_ms
    gap_starts_sec: np.ndarray  # 보간으로 메운 구멍들의 시작 시각 (격자 기준, 초)
    gap_lens_ms: np.ndarray     # 그 구멍들의 길이 (ms)
    n_raw: int                  # 원본 샘플 수
    dur_sec: float


def resample_uniform(
    ts_ms: np.ndarray, block: np.ndarray, fs: float
) -> Optional[NodeSeries]:
    """(정렬 안 된 ts, (N,64)) → 균일 격자 (T,64). 빠진 샘플은 선형 보간.

    ts_ms 는 보드 장치 시계라 9/10/11 ms 로 흔들린다 (ms 반올림). 격자에 다시
    올려야 FFT 의 주파수 축이 실제 시간과 맞는다.
    """
    order = np.argsort(ts_ms, kind="stable")
    ts = unwrap_ts_ms(ts_ms[order])
    x = block[order].astype(np.float64)

    # 같은 ts 가 두 번 오면 (ms 반올림 충돌) 첫 개만 남긴다.
    keep = np.concatenate(([True], np.diff(ts) > 0))
    ts, x = ts[keep], x[keep]
    if ts.size < 2:
        return None

    step_ms = 1000.0 / fs
    t0, t1 = int(ts[0]), int(ts[-1])
    n_grid = int(math.floor((t1 - t0) / step_ms)) + 1
    if n_grid < 2:
        return None
    grid = t0 + np.arange(n_grid, dtype=np.float64) * step_ms

    # 채널별 선형 보간. np.interp 는 1D 뿐이라 채널 루프 (64회, 비용 무시 가능).
    out = np.empty((n_grid, x.shape[1]), dtype=np.float64)
    tsf = ts.astype(np.float64)
    for c in range(x.shape[1]):
        out[:, c] = np.interp(grid, tsf, x[:, c])

    # 구멍 = 연속 원본 샘플 사이 간격이 샘플 주기의 1.5배를 넘는 곳.
    d = np.diff(tsf)
    gap_mask = d > step_ms * 1.5
    gap_starts_sec = (tsf[:-1][gap_mask] - t0) / 1000.0
    gap_lens_ms = d[gap_mask]

    return NodeSeries(
        node_id=-1,
        data=out,
        t0_ms=t0,
        gap_starts_sec=gap_starts_sec,
        gap_lens_ms=gap_lens_ms,
        n_raw=int(ts.size),
        dur_sec=(t1 - t0) / 1000.0,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 피크 정밀화
# ─────────────────────────────────────────────────────────────────────────────
def parabolic_peak_hz(
    freqs: np.ndarray, power: np.ndarray, peak_hz: float, low_hz: float, high_hz: float
) -> float:
    """빈(bin) 격자보다 정밀한 피크 주파수 — 포물선 보간.

    30초 창의 빈 간격은 1/30 Hz = 2 회/분이다. 보간이 없으면 RR/HR 이 2 단위로
    끊긴다. 피크 빈과 좌우 이웃의 log 파워에 포물선을 맞춰 꼭짓점을 구한다.
    (log 를 쓰는 건 스펙트럼 피크가 로그 스케일에서 포물선에 가깝기 때문 — 표준 기법)

    이웃이 대역 밖이어도 그대로 쓴다 (스펙트럼은 대역과 무관하게 연속이다).
    결과만 대역 안으로 자른다.
    """
    if freqs.size < 3:
        return float(peak_hz)
    k = int(np.argmin(np.abs(freqs - peak_hz)))
    if k <= 0 or k >= freqs.size - 1:
        return float(peak_hz)

    tiny = np.finfo(np.float64).tiny
    yl, yc, yr = (math.log(max(float(power[i]), tiny)) for i in (k - 1, k, k + 1))
    denom = yl - 2.0 * yc + yr
    if not np.isfinite(denom) or denom >= 0.0:
        # 꼭짓점이 최대가 아니다 (평평하거나 오목). 보간하지 않는다.
        return float(peak_hz)

    delta = 0.5 * (yl - yr) / denom
    if not np.isfinite(delta):
        return float(peak_hz)
    delta = float(np.clip(delta, -0.5, 0.5))   # 이웃 빈을 넘어가면 보간이 아니다

    df = float(freqs[1] - freqs[0])
    refined = float(freqs[k]) + delta * df
    return float(np.clip(refined, low_hz, high_hz))


# ─────────────────────────────────────────────────────────────────────────────
# 창 단위 분석
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class WindowRow:
    csv_file: str
    tag: str
    node_id: int
    win_start_sec: float
    rr_bpm: float
    rr_snr_db: float
    hr_bpm: float
    hr_snr_db: float
    n_gaps: int
    motion_idx: float


@dataclass
class Stats:
    """진행 중 집계 — 무엇을 왜 버렸는지 끝에 보고하기 위해."""
    files_read: int = 0
    nodes_seen: int = 0
    windows_kept: int = 0
    windows_dropped_gap: int = 0
    windows_dropped_short: int = 0
    drop_log: List[str] = field(default_factory=list)


def analyze_node(
    series: NodeSeries,
    csv_file: str,
    tag: str,
    node_id: int,
    fs: float,
    win_frames: int,
    stride_frames: int,
    aggregate: str,
    max_gap_ms: float,
    stats: Stats,
) -> List[WindowRow]:
    """한 노드의 균일 격자 시계열을 창으로 잘라 창마다 RR/HR 후보를 낸다."""
    rows: List[WindowRow] = []
    T = series.data.shape[0]
    if T < win_frames:
        stats.windows_dropped_short += 1
        stats.drop_log.append(
            f"{csv_file} node{node_id}: {T} 프레임 < 창 {win_frames} 프레임 → 창 없음"
        )
        return rows

    step_sec = 1.0 / fs
    big_gap = series.gap_lens_ms > max_gap_ms

    for start in range(0, T - win_frames + 1, stride_frames):
        w0 = start * step_sec
        w1 = (start + win_frames) * step_sec

        # 이 창에 걸치는 구멍들
        in_win = (series.gap_starts_sec >= w0) & (series.gap_starts_sec < w1)
        n_gaps = int(np.count_nonzero(in_win))
        if np.any(in_win & big_gap):
            worst = float(series.gap_lens_ms[in_win & big_gap].max())
            stats.windows_dropped_gap += 1
            stats.drop_log.append(
                f"{csv_file} node{node_id} t={w0:.1f}s: {worst:.0f}ms 구멍 (>{max_gap_ms:.0f}ms) → 폐기"
            )
            continue

        block = series.data[start:start + win_frames]

        freqs, power = band_power_spectrum(block, fs, aggregate)
        if freqs.size == 0:
            continue

        rr_snr, rr_bin_hz = peak_snr_db(freqs, power, RESP_LOW_HZ, RESP_HIGH_HZ)
        hr_snr, hr_bin_hz = peak_snr_db(freqs, power, HEART_LOW_HZ, HEART_HIGH_HZ)
        rr_hz = parabolic_peak_hz(freqs, power, rr_bin_hz, RESP_LOW_HZ, RESP_HIGH_HZ)
        hr_hz = parabolic_peak_hz(freqs, power, hr_bin_hz, HEART_LOW_HZ, HEART_HIGH_HZ)

        # 움직임 지표: 프레임 간 변화량의 평균. 태그에 '정적 구간'이 따로 없어서,
        # 나중에 정적/동적 창을 갈라 보려면 이런 값이 있어야 한다. 게이트가 아니다.
        motion = float(np.mean(np.abs(np.diff(block, axis=0))))

        rows.append(WindowRow(
            csv_file=csv_file,
            tag=tag,
            node_id=node_id,
            win_start_sec=round(w0, 3),
            rr_bpm=rr_hz * 60.0,
            rr_snr_db=rr_snr,
            hr_bpm=hr_hz * 60.0,
            hr_snr_db=hr_snr,
            n_gaps=n_gaps,
            motion_idx=motion,
        ))
        stats.windows_kept += 1

    return rows


def process_file(
    path: str,
    source: str,
    fs: float,
    win_frames: int,
    stride_frames: int,
    aggregate: str,
    max_gap_ms: float,
    stats: Stats,
) -> List[WindowRow]:
    """CSV 하나를 읽어 노드별로 분석. 파일 단위로만 메모리에 올린다."""
    cols = ["node_id", "ts_ms"] + [f"{source}_{i}" for i in range(64)]
    try:
        df = pd.read_csv(path, usecols=cols)
    except ValueError as exc:
        stats.drop_log.append(f"{os.path.basename(path)}: 컬럼 없음 ({exc}) → 건너뜀")
        return []

    stats.files_read += 1
    csv_file = os.path.basename(path)
    tag = tag_from_filename(path)
    feat_cols = [f"{source}_{i}" for i in range(64)]

    rows: List[WindowRow] = []
    for node_id, g in df.groupby("node_id", sort=True):
        stats.nodes_seen += 1
        series = resample_uniform(
            g["ts_ms"].to_numpy(np.int64), g[feat_cols].to_numpy(np.float64), fs
        )
        if series is None:
            stats.drop_log.append(f"{csv_file} node{node_id}: 샘플 부족 → 건너뜀")
            continue
        rows.extend(analyze_node(
            series, csv_file, tag, int(node_id), fs,
            win_frames, stride_frames, aggregate, max_gap_ms, stats,
        ))

    del df
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# 요약 / 판정
# ─────────────────────────────────────────────────────────────────────────────
def _fmt_q(vals: np.ndarray) -> str:
    if vals.size == 0:
        return "        —        "
    q1, med, q3 = np.percentile(vals, [25, 50, 75])
    return f"{med:6.1f} [{q1:5.1f}-{q3:5.1f}]"


def print_summary(df: pd.DataFrame, gate_db: float, win_sec: float) -> None:
    print()
    print("=" * 96)
    print(f"태그 × 노드 요약   (게이트 SNR ≥ {gate_db:.1f} dB, 창 {win_sec:.0f}초)")
    print("=" * 96)
    hdr = (f"{'tag':<16}{'node':>5}{'창수':>6} │ "
           f"{'호흡통과':>8} {'RR 중앙[IQR] 회/분':>22} │ "
           f"{'심박통과':>8} {'HR 중앙[IQR] bpm':>22}")
    print(hdr)
    print("─" * 96)

    for tag in sorted(df["tag"].unique()):
        sub_tag = df[df["tag"] == tag]
        for node in sorted(sub_tag["node_id"].unique()):
            s = sub_tag[sub_tag["node_id"] == node]
            n = len(s)
            rr_ok = s[s["rr_snr_db"] >= gate_db]
            hr_ok = s[s["hr_snr_db"] >= gate_db]
            print(f"{tag:<16}{node:>5}{n:>6} │ "
                  f"{len(rr_ok)/n*100 if n else 0:7.0f}% {_fmt_q(rr_ok['rr_bpm'].to_numpy()):>22} │ "
                  f"{len(hr_ok)/n*100 if n else 0:7.0f}% {_fmt_q(hr_ok['hr_bpm'].to_numpy()):>22}")
        # 태그 합계
        n = len(sub_tag)
        rr_ok = sub_tag[sub_tag["rr_snr_db"] >= gate_db]
        hr_ok = sub_tag[sub_tag["hr_snr_db"] >= gate_db]
        print(f"{'  └ 전체':<16}{'':>5}{n:>6} │ "
              f"{len(rr_ok)/n*100 if n else 0:7.0f}% {_fmt_q(rr_ok['rr_bpm'].to_numpy()):>22} │ "
              f"{len(hr_ok)/n*100 if n else 0:7.0f}% {_fmt_q(hr_ok['hr_bpm'].to_numpy()):>22}")
        print("─" * 96)


def print_motion(df: pd.DataFrame) -> None:
    """태그별 움직임 지표 분포. '정적 구간' 태그가 없어서 참고용으로 같이 낸다."""
    print()
    print("움직임 지표 (프레임 간 평균 변화량 — 작을수록 정적)")
    print(f"{'tag':<16}{'창수':>6}{'최소':>9}{'25%':>9}{'중앙':>9}{'75%':>9}{'최대':>9}")
    print("─" * 67)
    for tag in sorted(df["tag"].unique()):
        m = df[df["tag"] == tag]["motion_idx"].to_numpy()
        q = np.percentile(m, [0, 25, 50, 75, 100])
        print(f"{tag:<16}{m.size:>6}" + "".join(f"{v:>9.4f}" for v in q))


def _rate(sub: pd.DataFrame, col: str, gate_db: float) -> Tuple[int, float]:
    n = len(sub)
    if n == 0:
        return 0, float("nan")
    return n, float((sub[col] >= gate_db).mean())


def _in_range(sub: pd.DataFrame, col: str, snr_col: str, gate_db: float,
              lo: float, hi: float) -> float:
    ok = sub[sub[snr_col] >= gate_db]
    if len(ok) == 0:
        return float("nan")
    return float(((ok[col] >= lo) & (ok[col] <= hi)).mean())


def print_verdict(
    df: pd.DataFrame, gate_db: float, pos_tag: str, neg_tag: str
) -> Dict[str, str]:
    """양성(사람 있음) vs 음성(빈 방) 대조 판정. 호흡·심박 따로."""
    print()
    print("=" * 96)
    print(f"판정 — 양성 '{pos_tag}' vs 음성 '{neg_tag}'")
    print(f"  통과율 {PASS_HI*100:.0f}% 이상 = 뜬다 / {PASS_LO*100:.0f}% 이하 = 안 뜬다 / 사이 = 애매")
    print("=" * 96)

    pos = df[df["tag"] == pos_tag]
    neg = df[df["tag"] == neg_tag]
    verdicts: Dict[str, str] = {}

    if len(pos) == 0 or len(neg) == 0:
        print(f"  양성 창 {len(pos)}개 / 음성 창 {len(neg)}개 — 한쪽이 비어 판정 불가.")
        print("  --pattern 에 두 태그가 모두 들어가야 한다 (기본 '*_normal_*.csv').")
        return {"resp": "판정불가", "heart": "판정불가"}

    for key, label, snr_col, val_col, (plo, phi) in (
        ("resp", "호흡 (0.1-0.6 Hz)", "rr_snr_db", "rr_bpm", RR_PLAUSIBLE),
        ("heart", "심박 (0.8-3.0 Hz)", "hr_snr_db", "hr_bpm", HR_PLAUSIBLE),
    ):
        n_pos, r_pos = _rate(pos, snr_col, gate_db)
        n_neg, r_neg = _rate(neg, snr_col, gate_db)
        ir_pos = _in_range(pos, val_col, snr_col, gate_db, plo, phi)
        ir_neg = _in_range(neg, val_col, snr_col, gate_db, plo, phi)

        print()
        print(f"[{label}]")
        print(f"  양성 {pos_tag:<14} 창 {n_pos:4d}  게이트 통과 {r_pos*100:5.1f}%"
              f"   통과분 중 {plo:.0f}-{phi:.0f} 범위 {ir_pos*100:5.1f}%")
        print(f"  음성 {neg_tag:<14} 창 {n_neg:4d}  게이트 통과 {r_neg*100:5.1f}%"
              f"   통과분 중 {plo:.0f}-{phi:.0f} 범위 {ir_neg*100:5.1f}%")

        pos_up = r_pos >= PASS_HI
        pos_down = r_pos <= PASS_LO
        neg_up = r_neg >= PASS_HI
        neg_down = r_neg <= PASS_LO

        if pos_up and neg_down:
            v = "진짜 신호 — 사람 있을 때만 뜬다. M2 진행 가능"
        elif pos_up and neg_up:
            v = "잡음 — 빈 방에서도 똑같이 뜬다. 이 지표는 폐기"
        elif pos_down and neg_down:
            v = "신호 약함 — 양쪽 다 안 뜬다. 창 길이·노드 선택 재검토"
        else:
            v = (f"애매 — 양성 {r_pos*100:.0f}% / 음성 {r_neg*100:.0f}%. "
                 f"대조가 갈리지 않음, 데이터 추가 필요")
        print(f"  → {v}")
        verdicts[key] = v

    # 노드별로도 갈라 본다 — 먼 노드는 가짜 피크를 낸다는 게 snr.py 의 실측 기록.
    print()
    print("노드별 게이트 통과율 (양성 → 음성)")
    print(f"{'node':>5}{'호흡 양성':>11}{'호흡 음성':>11}{'심박 양성':>11}{'심박 음성':>11}")
    print("─" * 50)
    for node in sorted(set(pos["node_id"]) | set(neg["node_id"])):
        p = pos[pos["node_id"] == node]
        q = neg[neg["node_id"] == node]
        def pct(s: pd.DataFrame, c: str) -> str:
            return f"{(s[c] >= gate_db).mean()*100:9.1f}%" if len(s) else "        —"
        print(f"{node:>5}{pct(p,'rr_snr_db'):>11}{pct(q,'rr_snr_db'):>11}"
              f"{pct(p,'hr_snr_db'):>11}{pct(q,'hr_snr_db'):>11}")

    return verdicts


# ─────────────────────────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="CSI 스펙트럼에서 호흡수/심박수 후보를 뽑고 빈 방과 대조 판정한다.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--rawdir", default=r"D:\safewave-ai-ambient-monitoring-pose\data\raw_main",
                   help="CSV 폴더 (읽기만 한다)")
    p.add_argument("--pattern", default="*_normal_*.csv",
                   help="파일 선택 글롭. 1.5GB 전부 읽지 않도록 기본은 normal 만")
    p.add_argument("--out", default=os.path.join(_REPO_ROOT, "out", "vital_spectrum.csv"),
                   help="창 단위 결과 CSV 경로")
    p.add_argument("--window-sec", type=float, default=30.0,
                   help="창 길이(초). 30초면 주파수 해상도 2 회/분")
    p.add_argument("--stride-sec", type=float, default=10.0, help="창 보폭(초)")
    p.add_argument("--fs", type=float, default=FS_HZ, help="샘플링 주파수(Hz)")
    p.add_argument("--gate-db", type=float, default=GATE_DB, help="SNR 게이트(dB)")
    p.add_argument("--aggregate", default="mean", choices=["mean", "median", "max"],
                   help="64채널 파워 스펙트럼 결합 방식")
    p.add_argument("--source", default="raw", choices=["raw", "resp", "heart"],
                   help="쓸 컬럼 묶음. raw = ESP 대역통과 전, resp/heart = ESP 대역통과 후")
    p.add_argument("--max-gap-ms", type=float, default=MAX_GAP_MS,
                   help="이보다 큰 구멍을 품은 창은 폐기")
    p.add_argument("--pos-tag", default="normal_active", help="판정의 양성 태그")
    p.add_argument("--neg-tag", default="normal_empty", help="판정의 음성 태그")
    p.add_argument("--limit-files", type=int, default=0,
                   help="앞에서 N개 파일만 (0 = 전부). 빠른 시험용")
    return p


def _force_utf8_stdio() -> None:
    """Windows 콘솔 기본 코드페이지(cp949)에서 한글/괘선이 깨지지 않게 UTF-8 로 고정."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    _force_utf8_stdio()
    args = build_parser().parse_args(argv)

    if not os.path.isdir(args.rawdir):
        print(f"[오류] 폴더가 없다: {args.rawdir}", file=sys.stderr)
        return 2

    files = sorted(
        os.path.join(args.rawdir, f)
        for f in os.listdir(args.rawdir)
        if fnmatch.fnmatch(f, args.pattern)
    )
    if args.limit_files > 0:
        files = files[:args.limit_files]
    if not files:
        print(f"[오류] '{args.pattern}' 에 맞는 파일이 없다: {args.rawdir}", file=sys.stderr)
        return 2

    win_frames = int(round(args.window_sec * args.fs))
    stride_frames = int(round(args.stride_sec * args.fs))
    if win_frames < 4 or stride_frames < 1:
        print("[오류] 창/보폭이 너무 짧다.", file=sys.stderr)
        return 2

    df_res = args.fs / win_frames * 60.0
    print(f"파일 {len(files)}개  |  컬럼 '{args.source}_0..63'  |  "
          f"창 {args.window_sec:.0f}초({win_frames}프레임) 보폭 {args.stride_sec:.0f}초  |  "
          f"주파수 해상도 {df_res:.2f} 회/분  |  게이트 {args.gate_db:.1f} dB")
    print()

    stats = Stats()
    rows: List[WindowRow] = []
    for i, path in enumerate(files, 1):
        print(f"  [{i:2d}/{len(files)}] {os.path.basename(path)}", flush=True)
        rows.extend(process_file(
            path, args.source, args.fs, win_frames, stride_frames,
            args.aggregate, args.max_gap_ms, stats,
        ))

    if not rows:
        print("\n[오류] 창이 하나도 안 나왔다. 아래 사유를 보라.", file=sys.stderr)
        for line in stats.drop_log[:40]:
            print("  " + line, file=sys.stderr)
        return 1

    df = pd.DataFrame([r.__dict__ for r in rows])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False, float_format="%.4f")

    print()
    print(f"파일 {stats.files_read}개 / 노드 {stats.nodes_seen}개 읽음 → 창 {stats.windows_kept}개 저장")
    print(f"버린 창: 구멍 {stats.windows_dropped_gap}개, 길이부족 {stats.windows_dropped_short}건")
    if stats.drop_log:
        print("버린 사유 (앞 20줄):")
        for line in stats.drop_log[:20]:
            print("  " + line)
        if len(stats.drop_log) > 20:
            print(f"  … 외 {len(stats.drop_log)-20}줄")
    print(f"저장: {args.out}")

    print_summary(df, args.gate_db, args.window_sec)
    print_motion(df)
    print_verdict(df, args.gate_db, args.pos_tag, args.neg_tag)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
