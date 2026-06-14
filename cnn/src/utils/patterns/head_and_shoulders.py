"""
src/utils/patterns/head_and_shoulders.py
────────────────────────────────────────
헤드앤숄더 (Head and Shoulders) 패턴 — 하락 반전 신호.

알고리즘: scipy.signal.find_peaks 기반 (기존 방식 유지)
이유: 본 연구에서 PIP+DIF는 Oh et al. (2022)에서 검증된
      역헤드앤숄더에만 적용. 일반 헤숄은 기존 방식 유지.
"""

import numpy as np
from scipy.signal import find_peaks
from config import (
    PATTERN_PEAK_PROMINENCE,
    PATTERN_SHOULDER_TOL,
    PATTERN_HEAD_DOMINANCE,
)
from ._utils import normalize


def detect_head_and_shoulders(prices: np.ndarray, peak_distance: int = 5) -> bool:
    """
    헤드앤숄더 검출 (하락 반전 신호).

    조건:
    - 3개의 피크 (왼쪽 어깨, 머리, 오른쪽 어깨)
    - 머리가 두 어깨보다 충분히 높음 (PATTERN_HEAD_DOMINANCE 이상)
    - 두 어깨 높이 비슷함 (PATTERN_SHOULDER_TOL 이내)
    """
    p = normalize(prices)
    peaks, props = find_peaks(p, distance=peak_distance,
                              prominence=PATTERN_PEAK_PROMINENCE)
    if len(peaks) < 3:
        return False

    # 가장 두드러진 3개 피크만
    if len(peaks) > 3:
        top3 = np.argsort(props["prominences"])[-3:]
        peaks = np.sort(peaks[top3])

    left, head, right = peaks[0], peaks[1], peaks[2]
    pl, ph, pr = p[left], p[head], p[right]

    # 머리가 어깨보다 충분히 높음
    if ph - pl < PATTERN_HEAD_DOMINANCE or ph - pr < PATTERN_HEAD_DOMINANCE:
        return False

    # 두 어깨 높이 비슷
    if abs(pl - pr) > PATTERN_SHOULDER_TOL:
        return False

    return True