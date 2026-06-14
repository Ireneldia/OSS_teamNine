"""
src/utils/youtuber/yeongmaegongpa.py
────────────────────────────────────
단테 "영매공파" 핵심 셋업을 연속값(정도) 지표로 코드화 (그룹1).

길1(연속값) 방식: 0/1 플래그가 아니라 "정도"를 그대로 넘겨 CNN 이 경계를 학습.
모든 지표는 dt_idx 포함 과거만 사용 → lookahead 없음. 과거 부족 시 0.0.

지표:
  yt_역배열도   : 장기 이평 역배열 강도 = (MA224-MA112)/MA112 + (MA448-MA224)/MA224
  yt_112거리    : (close-MA112)/MA112   (0 근처=건접, 부호=이평 위/아래)
  yt_60거리     : (close-MA60)/MA60     (단기 추세 강도)
  yt_단기정배열 : (MA5-MA20)/MA20 + (MA20-MA60)/MA60
  yt_매집강도   : volume / 최근20일 평균거래량   (거래량 배수)
  yt_양봉강도   : (close-open)/open            (당일 캔들 몸통)
  yt_볼린저수렴도: 밴드폭/중심 = 2*std/mean      (작을수록 수렴)
  yt_공구리폭   : 최근10일 (max high - min low)/min low   (작을수록 박스 횡보)
"""

import numpy as np
from config import (
    YT_MA_SHORT, YT_MA_MID, YT_MA_TREND, YT_MA_112, YT_MA_224, YT_MA_448,
    YT_VOL_SPIKE_LOOKBACK, YT_BB_PERIOD, YT_BB_STD, YT_BOX_LOOKBACK,
)
from ._helpers import all_ma, ma, safe_div, recent_high, recent_low, vol_mean

# 이 모듈이 제공하는 연속값 컬럼 (config 와 일치해야 함)
COLUMNS = [
    "yt_역배열도",
    "yt_112거리",
    "yt_60거리",
    "yt_단기정배열",
    "yt_매집강도",
    "yt_양봉강도",
    "yt_볼린저수렴도",
    "yt_공구리폭",
]


def compute(o, h, l, c, v, dt_idx) -> dict:
    out = {k: 0.0 for k in COLUMNS}

    m = all_ma(c, dt_idx, [YT_MA_SHORT, YT_MA_MID, YT_MA_TREND,
                           YT_MA_112, YT_MA_224, YT_MA_448])
    if m is not None:
        out["yt_역배열도"] = (safe_div(m[YT_MA_224] - m[YT_MA_112], m[YT_MA_112])
                            + safe_div(m[YT_MA_448] - m[YT_MA_224], m[YT_MA_224]))
        out["yt_112거리"] = safe_div(c[dt_idx] - m[YT_MA_112], m[YT_MA_112])
        out["yt_60거리"] = safe_div(c[dt_idx] - m[YT_MA_TREND], m[YT_MA_TREND])
        out["yt_단기정배열"] = (safe_div(m[YT_MA_SHORT] - m[YT_MA_MID], m[YT_MA_MID])
                             + safe_div(m[YT_MA_MID] - m[YT_MA_TREND], m[YT_MA_TREND]))

    base_vol = vol_mean(v, dt_idx, YT_VOL_SPIKE_LOOKBACK)
    if base_vol is not None:
        out["yt_매집강도"] = safe_div(v[dt_idx], base_vol)

    if o[dt_idx] > 0:
        out["yt_양봉강도"] = safe_div(c[dt_idx] - o[dt_idx], o[dt_idx])

    if dt_idx + 1 >= YT_BB_PERIOD:
        seg = c[dt_idx - YT_BB_PERIOD + 1: dt_idx + 1]
        mean_, std_ = float(seg.mean()), float(seg.std())
        out["yt_볼린저수렴도"] = safe_div(2 * YT_BB_STD * std_, mean_)

    rh = recent_high(h, dt_idx, YT_BOX_LOOKBACK)
    rl = recent_low(l, dt_idx, YT_BOX_LOOKBACK)
    if rh is not None and rl is not None:
        out["yt_공구리폭"] = safe_div(rh - rl, rl)

    return out