"""
config.py
─────────
프로젝트 전역 설정.

[변경 사항 - 팀 앙상블 정합성 패치]
이전: CNN이 자체 Triple Barrier(+15%/-3.5%, 20일 고정)로 라벨을 직접 생성.
이후: 팀(LSTM) 라벨 파일(B_outcome / Chandelier)을 (종목, 날짜)로 join해서 사용.
      → 세 모델(LSTM/XGBoost/CNN)이 "동일한 타깃"을 예측하도록 통일.

팀 앙상블 출력 형식(LSTM과 동일):
  date, ticker, prob_익절, label_binary
"""

from pathlib import Path

# ═══════════════════════════════════════════════════════════════
# 경로
# ═══════════════════════════════════════════════════════════════
# cnn/config.py → 저장소 루트(oss-project)는 한 단계 위.
# data/ 는 모델 폴더(cnn, lstm, ...)들이 공유하므로 루트 기준으로 잡는다.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CHART_DIR = PROCESSED_DIR / "charts"
META_DIR = PROCESSED_DIR / "meta"

# ★ 팀(LSTM) 라벨 파일 폴더.
#   labels.zip 안의 종목별 <종목코드>.parquet 들을 여기에 풀어두면 됨.
#   예) data/processed/labels/000490.parquet, 014160.parquet, ...
LABELS_DIR = PROCESSED_DIR / "labels"

for d in [DATA_DIR, RAW_DIR, PROCESSED_DIR, CHART_DIR, META_DIR, LABELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# 모델 저장 경로 — 실험(스위치)에 따라 파일명이 자동으로 갈림.
#   베이스라인(이미지만)     → cnn2d_base.pt
#   +패턴                    → cnn2d_pattern.pt
#   +패턴+유튜버 / +유튜버    → cnn2d_pattern_yt.pt / cnn2d_yt.pt
# 이렇게 분리해야 실험끼리 가중치가 덮어써지지 않고, 나중에 셋 다 불러와 비교 가능.
# (이 줄은 USE_PATTERN_FEATURES / USE_YOUTUBE_FEATURES 정의 뒤에서 조립됨 → 파일 하단 참조)


# ═══════════════════════════════════════════════════════════════
# 데이터 입력 모드
# ═══════════════════════════════════════════════════════════════
# data/raw/stocks/<종목코드>.parquet  ← 평평한 종목 모드
# data/raw/used_tickers.csv           ← 사용할 종목 리스트


# ═══════════════════════════════════════════════════════════════
# 데이터 기간
# ═══════════════════════════════════════════════════════════════
DATE_START = "2008-01-01"
DATE_END = "2026-04-30"


# ═══════════════════════════════════════════════════════════════
# 라벨 (팀 LSTM 라벨 파일 사용)
# ═══════════════════════════════════════════════════════════════
SEQ_LEN = 60                # 입력 윈도우 길이 (dt-59 ~ dt, dt 포함)

# 차트 윈도우의 "끝나는 날(dt)"을 팀 라벨 파일의 어느 날짜 컬럼에 붙일지.
#   - "dt"       : 라벨 파일의 신호일(dt)과 매칭   ← 기본값(권장)
#   - "entry_dt" : 라벨 파일의 진입일(entry_dt)과 매칭
# ※ 친구에게 "차트 입력 윈도우가 끝나는 날 = 라벨의 dt냐 entry_dt냐"만 확인해서
#    그 답대로 이 값만 바꾸면 됨. (코드 다른 곳은 손댈 필요 없음)
LABEL_JOIN_KEY = "dt"

# label_binary 정의: 팀과 동일하게 B_outcome == 1 → 1(익절), 그 외(-1,0) → 0
# (B_outcome 가 NA인 행 = 신호 없음/미해결 → 학습에서 제외)


# ═══════════════════════════════════════════════════════════════
# 차트 패턴 검출 (사후 분석용 — patterns/ 폴더가 사용)
# ═══════════════════════════════════════════════════════════════
PATTERN_PEAK_PROMINENCE = 0.05
PATTERN_SHOULDER_TOL = 0.15
PATTERN_HEAD_DOMINANCE = 0.15

# ───────────────────────────────────────────────────────────────
# 검증 대상 패턴 화이트리스트
# ───────────────────────────────────────────────────────────────
# 타깃(B_outcome = 익절 = 상승)과 방향이 맞는 "상승 패턴"만 검증 대상으로 사용.
# 하락(헤숄/더블탑/라운딩탑/디센딩) · 중립(대칭삼각형/직사각형) 패턴은
# 검출 코드는 그대로 두되(파일 삭제 X) 여기서 제외 → detect_pattern 이 "none" 처리.
# 나중에 3-class 나 하락 검증으로 확장하면 이 리스트만 늘리면 됨.
TARGET_PATTERNS = [
    "inverse_head_and_shoulders",  # 역헤드앤숄더
    "double_bottom",               # 더블바텀
    "rounding_bottom",             # 라운딩바텀
    "ascending_triangle",          # 어센딩 트라이앵글
]

# ───────────────────────────────────────────────────────────────
# 부가 입력 피처 (late-fusion) — 베이스라인 vs +기법 ablation 스위치
# ───────────────────────────────────────────────────────────────
# CNN 입력 = 캔들 이미지 + (선택) 아래 피처 벡터.
#   [연구 기준 베이스라인] = 이미지 + 패턴 (= 알려진 차트 기법)
#       USE_PATTERN_FEATURES=True, USE_YOUTUBE_FEATURES=False → 태그 'pattern'
#   [+유튜버] = 베이스라인 + 단테 피처
#       USE_PATTERN_FEATURES=True, USE_YOUTUBE_FEATURES=True  → 태그 'pattern_yt12'
#   검증 = (pattern_yt12 정확도) − (pattern 정확도) = 유튜버의 증분.
#   ※ (선택) USE_PATTERN=False(이미지만, 'base')도 돌리면 "패턴 자체 기여"도 부록 가능.
# ★★★ 이 두 스위치만 바꾸면 실험이 전환됨 ★★★
USE_PATTERN_FEATURES = True
USE_YOUTUBE_FEATURES = False   # 베이스라인 먼저 → 그다음 True 로 +유튜버

# 패턴 플래그 컬럼명 (meta 에 flag_<패턴> 으로 저장됨, TARGET_PATTERNS 와 1:1)
PATTERN_FLAG_COLUMNS = [f"flag_{p}" for p in TARGET_PATTERNS]

# ───────────────────────────────────────────────────────────────
# 유튜버(단테) 기법 피처 — 영매공파 + 독립 셋업, 연속값(길1), 그룹 단위 토글
# ───────────────────────────────────────────────────────────────
# 자막에서 추출한 단테 셋업을 "연속 지표"로 코드화 (src/utils/youtuber/).
# 0/1 고정 임계값이 아니라 정도(거리·배수 등)를 넘겨 CNN 이 경계(수치)를 학습.
# 그룹 단위로 켜고 끌 수 있어 "영매공파만 vs 전체" 비교 가능.
USE_YT_GROUP1 = True   # 그룹1: 영매공파 핵심 (단테 "이거면 끝")
USE_YT_GROUP2 = True   # 그룹2: 독립 보조 셋업

# 그룹1 — 영매공파 요소 (연속값 지표, 길1 방식)
YT_GROUP1_COLUMNS = [
    "yt_역배열도",      # 장기 이평 역배열 강도
    "yt_112거리",       # (close-MA112)/MA112
    "yt_60거리",        # (close-MA60)/MA60
    "yt_단기정배열",    # 5/20/60 단기 정배열 정도
    "yt_매집강도",      # 거래량 / 최근평균
    "yt_양봉강도",      # (close-open)/open
    "yt_볼린저수렴도",  # 밴드폭/중심 (작을수록 수렴)
    "yt_공구리폭",      # 최근 횡보폭 (작을수록 박스)
]
# 그룹2 — 독립 보조 셋업 (연속값, 추세선=9번 제외)
YT_GROUP2_COLUMNS = [
    "yt_224거리",       # (close-MA224)/MA224
    "yt_이격도",        # 급등 이격 정도
    "yt_종가위치",      # (close-low)/(high-low)
    "yt_눌림깊이",      # 돌파 후 눌린 정도
]

# 실제 사용할 유튜버 컬럼 (그룹 토글로 조립). 손대지 말 것.
YOUTUBE_FEATURE_COLUMNS = (
    (YT_GROUP1_COLUMNS if USE_YT_GROUP1 else [])
    + (YT_GROUP2_COLUMNS if USE_YT_GROUP2 else [])
)

# ── 단테 기법 계산 파라미터 (이평 기간 등). 연속값 방식이라 0/1 컷 임계값은 대부분 제거됨 ──
# 남은 값은 "어떤 이평/기간을 쓰나" 같은 구조 파라미터 (단테가 112/224/448 명시).
YT_MA_SHORT = 5
YT_MA_MID = 20
YT_MA_TREND = 60      # 단테 "60일선 = 추세선"
YT_MA_112 = 112       # 단테 112일선
YT_MA_224 = 224       # 단테 224일선(1년선)
YT_MA_448 = 448
YT_VOL_SPIKE_LOOKBACK = 20    # 매집강도: 최근 20일 평균 거래량 기준
YT_BB_PERIOD = 20             # 볼린저 기간
YT_BB_STD = 2.0               # 볼린저 표준편차
YT_BOX_LOOKBACK = 10          # 공구리폭: 최근 10일 횡보 측정 구간

# 실제로 모델에 들어갈 부가 피처 컬럼 (스위치로 조립됨). 손대지 말 것.
FEATURE_COLUMNS = (
    (PATTERN_FLAG_COLUMNS if USE_PATTERN_FEATURES else [])
    + (YOUTUBE_FEATURE_COLUMNS if USE_YOUTUBE_FEATURES else [])
)

# 실험 식별자 → 모델 가중치/예측 파일명 자동 분리 (실험끼리 안 섞이게)
#   예: base / pattern / yt1 / yt12 / pattern_yt12 ...
def _experiment_tag(use_pattern, use_youtube, g1, g2) -> str:
    parts = []
    if use_pattern:
        parts.append("pattern")
    if use_youtube:
        yt = "yt"
        if g1:
            yt += "1"
        if g2:
            yt += "2"
        parts.append(yt)
    return "_".join(parts) if parts else "base"

EXPERIMENT_TAG = _experiment_tag(
    USE_PATTERN_FEATURES, USE_YOUTUBE_FEATURES, USE_YT_GROUP1, USE_YT_GROUP2
)
# 예: cnn2d_base.pt / cnn2d_pattern.pt / cnn2d_yt12.pt / cnn2d_pattern_yt12.pt
CNN2D_MODEL_PATH = PROCESSED_DIR / f"cnn2d_{EXPERIMENT_TAG}.pt"


# ═══════════════════════════════════════════════════════════════
# 차트 렌더링
# ═══════════════════════════════════════════════════════════════
IMG_SIZE = 128              # ResNet18 입력 크기
INCLUDE_VOLUME = True


# ═══════════════════════════════════════════════════════════════
# 데이터 분할 (시간순 — 팀 LSTM walk-forward와 동일 경계)
# ═══════════════════════════════════════════════════════════════
# ★★★★★ 여기 하나만 바꾸면 train/val/test 경계가 전부 바뀜 ★★★★★
#   FIRST_TEST_YEAR = 2018 이면:
#       train = DATE_START ~ (2017-01-01 - PURGE_DAYS)
#       val   = 2017-01-01 ~ 2017-12-31   (직전 1년)
#       test  = 2018-01-01 ~ DATE_END     (이 해부터 끝까지 = 앙상블 공통 예측구간)
#   → 팀(LSTM)의 first_test_year 와 같은 값으로 맞추면 (date,ticker) 키가 겹쳐서
#     앙상블 inner join 이 됨. 팀과 합의한 값으로 설정할 것.
FIRST_TEST_YEAR = 2018      # ← 이 변수 하나가 분할 전체를 결정

PURGE_DAYS = 60             # train 과 val 사이 purge (LSTM walk_forward와 동일)
VAL_YEARS = 1              # 검증 구간 길이(년)

# [DEPRECATED] 아래 비율 분할은 더 이상 사용하지 않음(날짜 기준 분할로 대체).
#  - 팀 LSTM 은 연도 경계 walk-forward 라서 비율 분할이면 test 날짜가 안 겹침.
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15


# ═══════════════════════════════════════════════════════════════
# 학습 하이퍼파라미터
# ═══════════════════════════════════════════════════════════════
BATCH_SIZE = 32
LR = 1e-4                   # 일반 LR

# Phase 1: 헤드만 학습
EPOCHS_FROZEN = 5
LR_HEAD = 1e-3              # Phase 1은 더 큰 LR (헤드만이라 안전)

# Phase 2: 전체 fine-tune
EPOCHS_FINETUNE = 10
LR_FINETUNE = 1e-4          # Phase 2는 작은 LR (사전학습 망가지지 않게)

PHASE1_EPOCHS = EPOCHS_FROZEN     # 별칭 (호환성)
PHASE2_EPOCHS = EPOCHS_FINETUNE   # 별칭 (호환성)

EARLY_STOP_PATIENCE = 5


# ═══════════════════════════════════════════════════════════════
# 모델 출력 (팀 앙상블 통일 형식 — LSTM 의 test_predictions.parquet 와 동일 스키마)
# ═══════════════════════════════════════════════════════════════
NUM_CLASSES = 2

# 앙상블(선형회귀)에 실제로 필요한 건 prob + label 뿐.
# LSTM 출력과 컬럼명을 1:1로 맞춰서 앙상블 담당이 그대로 merge 할 수 있게 함.
OUTPUT_COLUMNS = [
    "date",         # datetime - 신호일 (= LSTM 'date')
    "ticker",       # str       - 6자리 zero-padded 종목코드 (= LSTM 'ticker')
    "prob_익절",     # float     - CNN 양성(익절) 확률 0~1 (= LSTM 'prob_익절')
    "label_binary", # int       - 실제 익절 여부 (= LSTM 'label_binary')
]

RESNET_VARIANT = "resnet18"