"""
src/utils/patterns/__init__.py
──────────────────────────────
패턴 검출 모듈 통합 인터페이스.

외부 (chart_labeler.py 등)에서는 이 파일만 import:
    from src.utils.patterns import detect_pattern, PATTERN_DIRECTION

[변경] config.TARGET_PATTERNS 화이트리스트 적용.
  - 타깃(B_outcome=익절=상승)과 방향이 맞는 상승 패턴만 검출.
  - 하락/중립 패턴은 검출 함수·파일은 그대로 두되(삭제 X) 결과에서 제외("none").
  - 하락 패턴이 상승 패턴을 가로채지 않도록, 화이트리스트에 든 패턴만 검사함.

검출 알고리즘:
- 헤숄 (head_and_shoulders.py): find_peaks 방식
- 역헤숄 (inverse_head_and_shoulders.py): PIP+DIF 방식 ⭐ Oh et al. (2022)
- 더블탑/바텀, 라운딩, 삼각형, 직사각형
"""

from .head_and_shoulders import detect_head_and_shoulders
from .inverse_head_and_shoulders import detect_inverse_head_and_shoulders
from .double import detect_double_top, detect_double_bottom
from .rounding import detect_rounding_top, detect_rounding_bottom
from .triangle import (
    detect_ascending_triangle,
    detect_descending_triangle,
    detect_symmetrical_triangle,
)
from .rectangle import detect_rectangle

from config import TARGET_PATTERNS


# ═══════════════════════════════════════════════════════════════
# 패턴 이름 → 검출 함수 (우선순위 순서 유지)
#   우선순위: 추세선 기반 → 강한 반전 → 부드러운 반전
# ═══════════════════════════════════════════════════════════════
_DETECTORS_IN_PRIORITY = [
    # 1) 추세선 기반 (구조 명확)
    ("ascending_triangle",          detect_ascending_triangle),
    ("descending_triangle",         detect_descending_triangle),
    ("symmetrical_triangle",        detect_symmetrical_triangle),
    ("rectangle",                   detect_rectangle),
    # 2) 강한 반전 (피크 패턴)
    ("head_and_shoulders",          detect_head_and_shoulders),
    ("inverse_head_and_shoulders",  detect_inverse_head_and_shoulders),
    ("double_top",                  detect_double_top),
    ("double_bottom",               detect_double_bottom),
    # 3) 부드러운 반전 (노이즈 많음 → 마지막)
    ("rounding_top",                detect_rounding_top),
    ("rounding_bottom",             detect_rounding_bottom),
]


# ═══════════════════════════════════════════════════════════════
# 통합 패턴 검출 (화이트리스트 적용)
# ═══════════════════════════════════════════════════════════════
def detect_pattern(window_close):
    """
    통합 차트 패턴 감지 (단일 패턴명 — 사후 분석/표시용).

    config.TARGET_PATTERNS 에 든 패턴만 검사하고, 우선순위 순으로
    가장 먼저 매칭되는 패턴명을 반환. 매칭 없으면 "none".

    ※ 하락/중립 패턴은 _DETECTORS_IN_PRIORITY 에 함수는 있지만
      TARGET_PATTERNS 에 없으면 건너뜀 → 상승 패턴을 가로채지 않음.
    """
    target = set(TARGET_PATTERNS)
    for name, detector in _DETECTORS_IN_PRIORITY:
        if name not in target:
            continue
        if detector(window_close):
            return name
    return "none"


def detect_pattern_flags(window_close):
    """
    멀티-핫 패턴 검출 (CNN late-fusion 입력용).

    detect_pattern 과 달리 우선순위로 하나만 고르지 않고, TARGET_PATTERNS
    각각을 독립적으로 판정해 0/1 로 반환. → 동시 출현을 보존하므로
    "각 패턴이 떴을 때 익절되나"의 검증 표본이 누락되지 않음.

    Returns:
        dict { 패턴명: 0|1 }  (TARGET_PATTERNS 순서)
    """
    target = set(TARGET_PATTERNS)
    flags = {}
    for name, detector in _DETECTORS_IN_PRIORITY:
        if name in target:
            flags[name] = int(bool(detector(window_close)))
    return flags


# ═══════════════════════════════════════════════════════════════
# 패턴 방향 매핑 (참고용 — 검출 제외와 무관하게 전체 유지)
# ═══════════════════════════════════════════════════════════════
PATTERN_DIRECTION = {
    "head_and_shoulders":         "down",
    "double_top":                 "down",
    "rounding_top":               "down",
    "descending_triangle":        "down",

    "inverse_head_and_shoulders": "up",
    "double_bottom":              "up",
    "rounding_bottom":            "up",
    "ascending_triangle":         "up",

    "symmetrical_triangle":       None,  # 중립
    "rectangle":                  None,  # 중립
    "none":                       None,
}


__all__ = [
    "detect_pattern",
    "detect_pattern_flags",
    "PATTERN_DIRECTION",
    "detect_head_and_shoulders",
    "detect_inverse_head_and_shoulders",
    "detect_double_top",
    "detect_double_bottom",
    "detect_rounding_top",
    "detect_rounding_bottom",
    "detect_ascending_triangle",
    "detect_descending_triangle",
    "detect_symmetrical_triangle",
    "detect_rectangle",
]