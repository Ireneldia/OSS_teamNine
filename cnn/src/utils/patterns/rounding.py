"""
src/utils/patterns/rounding.py
──────────────────────────────
라운딩 탑 (Rounding Top) — 부드러운 ∩ 곡선, 하락 반전.
라운딩 바텀 (Rounding Bottom) — 부드러운 ∪ 곡선, 상승 반전.

알고리즘: 2차 다항식 피팅 (기존 방식 유지).
"""

import numpy as np
from ._utils import normalize


def detect_rounding_top(prices: np.ndarray, r2_threshold: float = 0.7,
                        min_curvature: float = 0.2) -> bool:
    """
    라운딩 탑: 가격이 부드러운 ∩ 곡선 형태.
    2차 다항식 y = ax² + bx + c 로 피팅.

    조건:
        - a < 0 (위로 볼록)
        - |a| 충분히 큼 (min_curvature) — 거의 직선이면 라운딩 아님
        - R² >= threshold (피팅 잘 됨)
        - 정점이 윈도우 중앙 부근
    """
    n = len(prices)
    if n < 20:
        return False

    x = np.arange(n)
    p = normalize(prices)

    coeffs = np.polyfit(x, p, 2)
    a, b, c = coeffs
    if a >= 0:
        return False

    # 곡률 정규화
    scaled_curvature = abs(a) * n * n
    if scaled_curvature < min_curvature:
        return False

    # 적합도 R²
    p_pred = a * x**2 + b * x + c
    ss_res = np.sum((p - p_pred) ** 2)
    ss_tot = np.sum((p - p.mean()) ** 2) + 1e-9
    r2 = 1 - ss_res / ss_tot
    if r2 < r2_threshold:
        return False

    # 정점이 중앙 부근
    vertex_x = -b / (2 * a)
    if vertex_x < n * 0.25 or vertex_x > n * 0.75:
        return False

    return True


def detect_rounding_bottom(prices: np.ndarray,
                           r2_threshold: float = 0.7) -> bool:
    """라운딩 바텀: 가격을 뒤집어서 같은 검출기."""
    return detect_rounding_top(-prices, r2_threshold=r2_threshold)