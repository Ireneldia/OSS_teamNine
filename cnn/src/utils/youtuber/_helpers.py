"""
src/utils/youtuber/_helpers.py
──────────────────────────────
유튜버(단테) 신호 계산용 공용 헬퍼.
모든 함수는 dt_idx(신호일) 포함 "과거만" 사용 → lookahead 없음.
"""

import numpy as np


def ma(arr: np.ndarray, dt_idx: int, period: int):
    """dt_idx 포함 직전 period 봉 단순이평. 과거 부족하면 None."""
    if dt_idx + 1 < period:
        return None
    return float(arr[dt_idx - period + 1: dt_idx + 1].mean())


def all_ma(close: np.ndarray, dt_idx: int, periods):
    """여러 period 이평을 한 번에. 하나라도 부족하면 None."""
    out = {}
    for p in periods:
        m = ma(close, dt_idx, p)
        if m is None:
            return None
        out[p] = m
    return out


def safe_div(a, b):
    """0/inf/nan 방어 나눗셈."""
    if b is None or b == 0 or not np.isfinite(b):
        return 0.0
    v = a / b
    return float(v) if np.isfinite(v) else 0.0


def recent_high(high: np.ndarray, dt_idx: int, lookback: int):
    if dt_idx + 1 < lookback:
        return None
    return float(high[dt_idx - lookback + 1: dt_idx + 1].max())


def recent_low(low: np.ndarray, dt_idx: int, lookback: int):
    if dt_idx + 1 < lookback:
        return None
    return float(low[dt_idx - lookback + 1: dt_idx + 1].min())


def vol_mean(volume: np.ndarray, dt_idx: int, lookback: int):
    """dt 직전(dt 제외) lookback 봉 평균 거래량."""
    if dt_idx < lookback:
        return None
    seg = volume[dt_idx - lookback: dt_idx]
    m = float(seg.mean())
    return m if m > 0 else None