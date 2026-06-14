"""
src/utils/youtuber/independent.py
─────────────────────────────────
단테의 독립 보조 셋업을 연속값 지표로 코드화 (그룹2). 추세선(9번)은 제외.

지표:
  yt_224거리   : (close-MA224)/MA224         (1년선 대비 위치, 돌파 정도)
  yt_이격도    : (최근60일 고점 - MA224)/MA224 (급등 이격 → 이평때리기 전제)
  yt_종가위치  : (close-low)/(high-low)        (종가가 고가쪽=1, 장대양봉성)
  yt_눌림깊이  : (최근10일 고점 - close)/최근고점 (돌파 후 눌린 정도)
"""

import numpy as np
from config import YT_MA_224
from ._helpers import ma, safe_div, recent_high

COLUMNS = [
    "yt_224거리",
    "yt_이격도",
    "yt_종가위치",
    "yt_눌림깊이",
]


def compute(o, h, l, c, v, dt_idx) -> dict:
    out = {k: 0.0 for k in COLUMNS}

    m224 = ma(c, dt_idx, YT_MA_224)
    if m224 is not None:
        out["yt_224거리"] = safe_div(c[dt_idx] - m224, m224)
        rh60 = recent_high(h, dt_idx, 60)
        if rh60 is not None:
            out["yt_이격도"] = safe_div(rh60 - m224, m224)

    rng = h[dt_idx] - l[dt_idx]
    out["yt_종가위치"] = safe_div(c[dt_idx] - l[dt_idx], rng) if rng > 0 else 0.0

    rh10 = recent_high(h, dt_idx, 10)
    if rh10 is not None:
        out["yt_눌림깊이"] = safe_div(rh10 - c[dt_idx], rh10)

    return out