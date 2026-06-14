"""
src/utils/patterns/rectangle.py
───────────────────────────────
직사각형 (Rectangle) — 박스권 횡보, 중립.

알고리즘: 추세선 회귀 기반 (위/아래 둘 다 평평).
"""

import numpy as np
from scipy.signal import find_peaks
from ._utils import normalize, fit_trendline


def detect_rectangle(prices: np.ndarray, min_pivots: int = 3,
                     flat_threshold: float = 0.001,
                     width_threshold: float = 0.03) -> bool:
    """
    직사각형: 위·아래 모두 평평한 추세선 (박스권).

    조건:
        - 상단/하단 추세선 둘 다 기울기 거의 0
        - 박스 폭(고점 평균 - 저점 평균)이 의미 있게 큼
    """
    n = len(prices)
    if n < 20:
        return False

    p = normalize(prices)
    peaks, _ = find_peaks(p, distance=3, prominence=0.01)
    valleys, _ = find_peaks(-p, distance=3, prominence=0.01)

    if len(peaks) < min_pivots or len(valleys) < min_pivots:
        return False

    upper_slope, _, _ = fit_trendline(peaks, p[peaks])
    lower_slope, _, _ = fit_trendline(valleys, p[valleys])

    if abs(upper_slope) > flat_threshold or abs(lower_slope) > flat_threshold:
        return False

    # 박스 폭 충분해야
    if p[peaks].mean() - p[valleys].mean() < width_threshold:
        return False

    return True