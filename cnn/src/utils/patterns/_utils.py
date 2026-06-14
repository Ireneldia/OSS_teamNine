"""
src/utils/patterns/_utils.py
────────────────────────────
패턴 검출에 공통으로 쓰이는 도구들.

함수 목록:
- normalize(prices)            : 0~1 정규화
- find_pips(prices, n)         : Perceptually Important Points 추출 (Chung 2001)
- calculate_dif(prices, s, l)  : 단기-장기 이평선 차이 (DIF = sMA - lMA)
- fit_trendline(idx, val)      : 선형회귀 추세선 (slope, intercept, r2)

PIP와 DIF는 Oh et al. (2022) "An Investment Model Based on a
Head-And-Shoulder Pattern with Multiple Moving Average Technical
Indicators for Future Markets" 논문에서 사용하는 핵심 도구.
"""

import numpy as np


def normalize(prices: np.ndarray) -> np.ndarray:
    """가격 시계열을 0~1로 정규화."""
    p_min, p_max = prices.min(), prices.max()
    return (prices - p_min) / (p_max - p_min + 1e-9)


# ═══════════════════════════════════════════════════════════════
# PIP (Perceptually Important Points) — Chung (2001)
# ═══════════════════════════════════════════════════════════════
def _vertical_distance(p1, p2, p):
    """
    P1-P2 직선에서 P까지의 vertical distance (수직 거리).
    Oh et al. (2022) 논문 식 (4) 참조:
        VD(p, p_c) = | y1 + (y2-y1) * (xc-x1)/(x2-x1) - y3 |
    """
    x1, y1 = p1
    x2, y2 = p2
    x, y = p
    if x2 - x1 == 0:
        return abs(x - x1)
    # 직선 위 같은 x좌표의 y값
    y_line = y1 + (y2 - y1) * (x - x1) / (x2 - x1)
    return abs(y_line - y)


def find_pips(prices: np.ndarray, n: int = 7) -> list:
    """
    Perceptually Important Points 추출.

    Args:
        prices: 정규화 안 해도 됨 (내부에서 처리)
        n: 추출할 PIP 개수 (헤숄/역헤숄: 7개)

    Returns:
        리스트 of (인덱스, 가격) 튜플, 인덱스 오름차순 정렬

    알고리즘 (Chung 2001, Oh et al. 2022 논문 사용):
        1. 시작점, 끝점을 PIP로 추가
        2. 기존 PIP들로 만든 선분에서 가장 멀리 떨어진 점 찾음
        3. 그 점을 PIP에 추가
        4. n개 될 때까지 반복
    """
    if len(prices) < n:
        return []

    # 시작/끝점
    pips = [(0, prices[0]), (len(prices) - 1, prices[-1])]

    while len(pips) < n:
        # 현재 PIP들을 인덱스 기준 정렬
        pips_sorted = sorted(pips, key=lambda x: x[0])

        max_dist = -1.0
        best_pt = None

        # 인접한 두 PIP 사이에서 가장 먼 점 찾기
        for i in range(len(pips_sorted) - 1):
            p1 = pips_sorted[i]
            p2 = pips_sorted[i + 1]
            i1, i2 = p1[0], p2[0]
            if i2 - i1 < 2:
                continue  # 사이에 점 없음

            # i1+1 ~ i2-1 사이의 모든 점 검사
            for k in range(i1 + 1, i2):
                pt = (k, prices[k])
                d = _vertical_distance(p1, p2, pt)
                if d > max_dist:
                    max_dist = d
                    best_pt = pt

        if best_pt is None:
            break  # 더 이상 추가 못 함
        pips.append(best_pt)

    # 인덱스 오름차순 정렬해서 반환
    return sorted(pips, key=lambda x: x[0])


# ═══════════════════════════════════════════════════════════════
# DIF (5MA - 20MA) — Oh et al. (2022)
# ═══════════════════════════════════════════════════════════════
def calculate_dif(prices: np.ndarray, short: int = 5, long: int = 20) -> np.ndarray:
    """
    단기 이평선 - 장기 이평선 차이 (DIF).

    Args:
        prices: 가격 시계열 (1-D array)
        short:  단기 기간 (기본 5)
        long:   장기 기간 (기본 20)

    Returns:
        DIF 시계열 (앞 long-1개는 NaN)
    """
    prices = np.asarray(prices, dtype=float)
    n = len(prices)

    ma_short = np.full(n, np.nan)
    ma_long = np.full(n, np.nan)

    for i in range(short - 1, n):
        ma_short[i] = prices[i - short + 1:i + 1].mean()
    for i in range(long - 1, n):
        ma_long[i] = prices[i - long + 1:i + 1].mean()

    return ma_short - ma_long


def is_dif_uptrend(dif: np.ndarray, start_idx: int, end_idx: int,
                   min_slope: float = 0.0) -> bool:
    """
    DIF가 [start_idx, end_idx] 구간에서 상승 추세인지 판단.

    Args:
        dif: calculate_dif() 결과
        start_idx, end_idx: 검사 구간
        min_slope: 최소 기울기 (기본 0 = 상승만 체크)

    Returns:
        True면 상승 추세
    """
    segment = dif[start_idx:end_idx + 1]
    valid = segment[~np.isnan(segment)]
    if len(valid) < 3:
        return False
    # 단순 회귀로 기울기 확인
    x = np.arange(len(valid))
    slope = np.polyfit(x, valid, 1)[0]
    return slope > min_slope


def is_dif_downtrend(dif: np.ndarray, start_idx: int, end_idx: int,
                     min_slope: float = 0.0) -> bool:
    """DIF가 하락 추세인지 (헤숄용 — 본 연구에선 역헤숄만 적용하지만 참고용)."""
    segment = dif[start_idx:end_idx + 1]
    valid = segment[~np.isnan(segment)]
    if len(valid) < 3:
        return False
    x = np.arange(len(valid))
    slope = np.polyfit(x, valid, 1)[0]
    return slope < -min_slope


# ═══════════════════════════════════════════════════════════════
# 추세선 회귀 (삼각형/직사각형 공통)
# ═══════════════════════════════════════════════════════════════
def fit_trendline(indices, values):
    """
    선형회귀: y = mx + b.
    Returns:
        (slope, intercept, r2)
    """
    if len(indices) < 2:
        return 0.0, 0.0, 0.0
    x = np.array(indices, dtype=float)
    y = np.array(values, dtype=float)
    x_mean, y_mean = x.mean(), y.mean()
    cov_xy = ((x - x_mean) * (y - y_mean)).sum()
    var_x = ((x - x_mean) ** 2).sum() + 1e-9
    slope = cov_xy / var_x
    intercept = y_mean - slope * x_mean
    y_pred = slope * x + intercept
    ss_res = ((y - y_pred) ** 2).sum()
    ss_tot = ((y - y_mean) ** 2).sum() + 1e-9
    r2 = 1.0 - ss_res / ss_tot
    return slope, intercept, r2