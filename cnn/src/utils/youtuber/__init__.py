"""
src/utils/youtuber/__init__.py
──────────────────────────────
유튜버(단테) 신호 통합 인터페이스. patterns/ 와 동일한 컨벤션:
외부에서는 이 파일만 import → from src.utils.youtuber import detect_youtuber_flags

구성:
  yeongmaegongpa.py : 그룹1 (영매공파 8개 연속 지표)
  independent.py    : 그룹2 (독립 4개 연속 지표)
  _helpers.py       : 이평/롤링 공용

길1(연속값) 방식 — 0/1 플래그가 아니라 "정도"를 넘겨 CNN 이 경계(수치)를 학습.
"""

import pandas as pd

from . import yeongmaegongpa as g1
from . import independent as g2

# 전체 컬럼 (config 의 YT_GROUP1/2_COLUMNS 와 반드시 일치해야 함)
GROUP1_COLUMNS = g1.COLUMNS
GROUP2_COLUMNS = g2.COLUMNS
ALL_COLUMNS = GROUP1_COLUMNS + GROUP2_COLUMNS


def detect_youtuber_flags(df: pd.DataFrame, dt_idx: int) -> dict:
    """
    df: 종목 전체 시계열 (date, open, high, low, close, volume), 시간순.
    dt_idx: 신호일(차트 윈도우 마지막 봉)의 df 내 인덱스.

    Returns:
        dict { 'yt_*': float }  — 그룹1+2 전체 연속 지표.
        (이름은 detect_youtuber_flags 로 유지하지만 값은 0/1 아닌 연속값)
    """
    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    v = df["volume"].to_numpy(dtype=float)

    out = {}
    out.update(g1.compute(o, h, l, c, v, dt_idx))
    out.update(g2.compute(o, h, l, c, v, dt_idx))
    return out


__all__ = ["detect_youtuber_flags", "GROUP1_COLUMNS", "GROUP2_COLUMNS", "ALL_COLUMNS"]