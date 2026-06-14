"""
src/utils/patterns/inverse_head_and_shoulders.py
────────────────────────────────────────────────
역 헤드앤숄더 (Inverse Head and Shoulders / Head-and-Shoulders Bottom) 패턴.
상승 반전 신호.

알고리즘: PIP + DIF (Oh et al. 2022)
- "An Investment Model Based on a Head-And-Shoulder Pattern with
   Multiple Moving Average Technical Indicators for Future Markets"
- Quantitative Bio-Science Vol. 41, No. 2, pp. 107-115 (2022)

논문 방식:
1. PIP (Perceptually Important Points)로 7개 점 추출
2. 7개 점이 역헤숄 구조 만족하는지 6가지 조건 체크
3. DIF (5MA-20MA)가 머리 이후 상승 추세인지 검증
"""

import numpy as np
from ._utils import find_pips, calculate_dif, is_dif_uptrend


# ═══════════════════════════════════════════════════════════════
# Oh et al. (2022) 논문의 6가지 조건
# ═══════════════════════════════════════════════════════════════
# 7개 PIP 인덱스 매핑 (논문 Table 1):
#   TP[1] = 시작점 (0)
#   TP[2] = 왼쪽 어깨 골 위로 첫 정점 = 왼쪽 어깨
#   TP[3] = 왼쪽 골
#   TP[4] = 머리 (최저점)        ← 역헤숄에선 가장 낮은 점
#   TP[5] = 오른쪽 골
#   TP[6] = 오른쪽 어깨
#   TP[7] = 끝점
#
# 역헤숄(헤숄 바텀) 조건:
#   C1: TP[4] < TP[2] AND TP[4] < TP[6]  (머리가 어깨보다 낮음)
#   C2: TP[2] < TP[1] AND TP[2] < TP[3]  (왼쪽 어깨가 시작점, 왼쪽 골보다 낮음)
#   C3: TP[6] < TP[5] AND TP[6] < TP[7]  (오른쪽 어깨가 오른쪽 골, 끝점보다 낮음)
#   C4: TP[3] < TP[1]                    (왼쪽 골이 시작점보다 낮음)
#   C5: TP[5] < TP[7]                    (오른쪽 골이 끝점보다 낮음)
#
# (논문은 헤숄 '바텀'이라 부르지만 본질은 역헤숄 = inverse head-and-shoulders)
# ═══════════════════════════════════════════════════════════════


def _check_pip_conditions(pips):
    """
    7개 PIP가 역헤숄 구조의 6가지 조건을 만족하는지 체크.

    Args:
        pips: [(idx, price), ...] 7개. 인덱스 오름차순 정렬됨.

    Returns:
        bool — 조건 만족 여부
    """
    if len(pips) != 7:
        return False

    # 가격만 추출 (TP[1]~TP[7])
    prices = [p[1] for p in pips]
    tp1, tp2, tp3, tp4, tp5, tp6, tp7 = prices

    # C1: 머리가 양 어깨보다 낮음
    if not (tp4 < tp2 and tp4 < tp6):
        return False

    # C2: 왼쪽 어깨 < 시작점 AND 왼쪽 어깨 < 왼쪽 골 ⚠️
    # 논문 표기: TP[2]>TP[1] AND TP[2]>TP[3] (헤숄 기준)
    # 역헤숄: 부호 반대
    if not (tp2 < tp1 and tp2 < tp3):
        return False

    # C3: 오른쪽 어깨 < 오른쪽 골 AND 오른쪽 어깨 < 끝점
    if not (tp6 < tp5 and tp6 < tp7):
        return False

    # C4: 왼쪽 골 < 시작점
    if not (tp3 < tp1):
        return False

    # C5: 오른쪽 골 < 끝점
    if not (tp5 < tp7):
        return False

    # 추가: 두 어깨 높이 비슷 (논문엔 명시 X, 헤숄 정의의 본질)
    shoulder_tol = 0.15  # 정규화 가격 기준 15%
    if abs(tp2 - tp6) / (max(prices) - min(prices) + 1e-9) > shoulder_tol:
        return False

    return True


def _check_dif_uptrend(prices, head_idx):
    """
    머리 이후 DIF (5MA - 20MA)가 상승 추세인지 검증.

    Args:
        prices: 원본 가격 시계열 (정규화 X)
        head_idx: 머리(TP[4])의 인덱스

    Returns:
        bool
    """
    # DIF 계산을 위해 충분한 length 필요
    if head_idx >= len(prices) - 5:
        return False  # 머리 이후 데이터 부족

    dif = calculate_dif(prices, short=5, long=20)

    # 머리부터 끝까지 DIF 상승 추세
    return is_dif_uptrend(dif, head_idx, len(prices) - 1)


def detect_inverse_head_and_shoulders(prices: np.ndarray) -> bool:
    """
    역 헤드앤숄더 검출 (Oh et al. 2022 방법).

    Args:
        prices: 원본 가격 시계열 (1-D numpy array)

    Returns:
        bool — 역헤숄 패턴 검출 여부
    """
    # 1. 데이터 길이 확인
    if len(prices) < 30:  # PIP 7개 + DIF(20) 계산 위해 최소 길이
        return False

    # 2. PIP 7개 추출
    pips = find_pips(prices, n=7)
    if len(pips) != 7:
        return False

    # 3. 7-point 구조 조건 체크
    if not _check_pip_conditions(pips):
        return False

    # 4. DIF 상승 추세 검증 (머리 이후)
    head_idx = pips[3][0]  # TP[4] = 4번째 PIP (0-indexed: 3)
    if not _check_dif_uptrend(prices, head_idx):
        return False

    return True