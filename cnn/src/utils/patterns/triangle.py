"""
src/utils/patterns/triangle.py
──────────────────────────────
삼각형 패턴 3종.
- 상승 삼각형 (Ascending) — 상승 신호
- 하락 삼각형 (Descending) — 하락 신호
- 대칭 삼각형 (Symmetrical) — 중립

알고리즘: 추세선 회귀 기반 (기존 방식 유지).
"""

import numpy as np
from scipy.signal import find_peaks
from ._utils import normalize, fit_trendline


def _detect_triangle(prices: np.ndarray, kind: str,
                     min_pivots: int = 3,
                     flat_slope_threshold: float = 0.001,
                     min_slope_threshold: float = 0.001,
                     min_r2: float = 0.1) -> bool:
    """
    삼각형 패턴 통합 검출 함수.

    Args:
        kind: 'ascending' | 'descending' | 'symmetrical'

    조건:
        - 피크 3개 이상, 밸리 3개 이상
        - 추세선 R² >= min_r2 (느슨)
        - 종류별 기울기 조건
    """
    n = len(prices)
    if n < 20:
        return False

    p = normalize(prices)
    peaks, _ = find_peaks(p, distance=3, prominence=0.01)
    valleys, _ = find_peaks(-p, distance=3, prominence=0.01)

    if len(peaks) < min_pivots or len(valleys) < min_pivots:
        return False

    upper_slope, _, upper_r2 = fit_trendline(peaks, p[peaks])
    lower_slope, _, lower_r2 = fit_trendline(valleys, p[valleys])

    if upper_r2 < min_r2 or lower_r2 < min_r2:
        return False

    if kind == "ascending":
        return (abs(upper_slope) < flat_slope_threshold
                and lower_slope > min_slope_threshold)
    if kind == "descending":
        return (upper_slope < -min_slope_threshold
                and abs(lower_slope) < flat_slope_threshold)
    if kind == "symmetrical":
        return (upper_slope < -min_slope_threshold
                and lower_slope > min_slope_threshold)
    return False


def detect_ascending_triangle(prices: np.ndarray) -> bool:
    """상승 삼각형: 위 평평, 아래 상승."""
    return _detect_triangle(prices, "ascending")


def detect_descending_triangle(prices: np.ndarray) -> bool:
    """하락 삼각형: 위 하락, 아래 평평."""
    return _detect_triangle(prices, "descending")


def detect_symmetrical_triangle(prices: np.ndarray) -> bool:
    """대칭 삼각형: 위 하락, 아래 상승 (수렴)."""
    return _detect_triangle(prices, "symmetrical")