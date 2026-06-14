"""
src/utils/patterns/double.py
────────────────────────────
더블탑 (Double Top) — 하락 반전.
더블바텀 (Double Bottom) — 상승 반전.

알고리즘: scipy.signal.find_peaks 기반 (기존 방식 유지).
"""

import numpy as np
from scipy.signal import find_peaks
from config import PATTERN_PEAK_PROMINENCE
from ._utils import normalize


def detect_double_top(prices: np.ndarray, peak_distance: int = 5,
                      sim_tol: float = 0.03) -> bool:
    """
    더블탑 검출.

    조건:
    - 2개 이상의 피크
    - 가장 높은 두 피크가 충분히 떨어져 있음
    - 두 피크 높이 비슷 (sim_tol 이내)
    """
    p = normalize(prices)
    peaks, _ = find_peaks(p, distance=peak_distance,
                          prominence=PATTERN_PEAK_PROMINENCE)
    if len(peaks) < 2:
        return False

    # 가장 높은 두 피크
    top2 = np.argsort(p[peaks])[-2:]
    top2_peaks = np.sort(peaks[top2])

    # 충분히 떨어져 있어야
    if top2_peaks[1] - top2_peaks[0] < peak_distance * 2:
        return False

    # 높이 비슷
    return abs(p[top2_peaks[0]] - p[top2_peaks[1]]) <= sim_tol


def detect_double_bottom(prices: np.ndarray, peak_distance: int = 5,
                         sim_tol: float = 0.03) -> bool:
    """더블바텀: 가격 부호 반전해서 같은 검출기 사용."""
    return detect_double_top(-prices, peak_distance, sim_tol)