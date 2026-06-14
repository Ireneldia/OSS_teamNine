# 터틀 트레이딩 익절/손절 예측 — 3-모델 앙상블 (XGBoost · LSTM · CNN)

> 공개SW(오픈소스SW) 팀 프로젝트 — 9조
> 한국 주식의 "터틀 트레이딩" 진입 거래가 **익절로 끝날지, 손절로 끝날지**를 세 가지 독립 모델로 예측하고, 그 확률을 선형 앙상블해서 매매 전략으로 검증한다.

---

## 1. 무엇을 푸는가

한 종목을 **오늘 진입(매수)하면, 익절선에 먼저 닿을까(=익절) 손절선에 먼저 닿을까(=손절)?** 를 맞히는 이진 분류 문제다.

- 진입가 = **다음 날 시가** (`open[t+1]`)
- 손절선 = 진입가 − **2 × ATR(20)** (Faith 2003, "The Original Turtle Trading Rules")
- 익절선 = 누적 최고가 − **3 × ATR** (Chandelier Exit, Le Beau & Lucas 1992)
- 진입 시점부터 시계열 끝까지 시뮬레이션해서 **먼저 닿는 쪽**으로 정답(label) 결정
  - `label_binary = 1` → 익절, `0` → 손절(또는 끝까지 미도달)

세 모델 모두 이 **동일한 타깃**을 예측하며, 출력은 모두 "익절 확률" `P(익절) ∈ [0, 1]` 로 통일되어 있다. 그래서 확률을 그대로 합칠 수 있다.

---

## 2. 핵심 아이디어 — 같은 문제를 세 가지 시선으로

| 모델 | 입력을 보는 방식 | 무엇을 학습하나 |
|---|---|---|
| **XGBoost** | 표(테이블) — 가격·거래량·기술지표 수십 개 | 피처 간 비선형 규칙 |
| **LSTM** | 시계열 — 최근 30일치 피처 시퀀스 | 시간 순서·추세의 흐름 |
| **CNN** | 이미지 — 캔들차트 그림(ResNet18) | 사람이 보는 차트의 시각적 모양 |

서로 다른 표현(표/시퀀스/이미지)을 보기 때문에 실수하는 지점이 다르고, 그래서 **합치면 더 안정적**이라는 게 앙상블의 전제다.

또한 각 모델을 **두 가지 피처 변종**으로 학습한다:
- **baseline** — 가격·기술지표만
- **youtube** — baseline + **유튜버 매매기법 시그널** (주식 유튜버 15명의 자막에서 추출한 5개 기법군: 영매공파·정배열 눌림목·수렴 후 돌파 등)

→ "유튜버 기법이 실제로 예측력을 더하는가?"를 baseline 대비 증분으로 검증할 수 있다.

---

## 3. 전체 파이프라인

```mermaid
flowchart TD
    A["원시 OHLCV<br/>230 종목 · data/raw/stocks/*.parquet"] --> B["labels/<br/>Turtle Trading 라벨링<br/>익절(1)/손절(0) 공통 타깃"]
    A --> X["xgboost/<br/>테이블 피처 + 유튜버 시그널"]
    A --> L["lstm/<br/>시계열 시퀀스"]
    A --> C["cnn/<br/>캔들차트 이미지 + late-fusion"]
    B --> X & L & C
    X --> P["P(익절) 예측<br/>(baseline / youtube)"]
    L --> P
    C --> P
    P --> E["ensemble/<br/>3모델 확률 선형결합<br/>+ walk-forward OOS 매매전략 검증"]
    E --> R["결과: 연도별 OOS 수익률·승률"]
```

1. **라벨 생성** (`labels/`) — 모든 종목에 터틀 룰로 익절/손절 정답을 붙인다. 세 모델이 공유하는 단일 타깃.
2. **모델 3종 학습** (`xgboost/`, `lstm/`, `cnn/`) — 각자 `P(익절)`을 예측. 검증은 셋 다 **walk-forward**(과거로 학습 → 미래로 검증, 연도별 fold)로 통일해 `(date, ticker)` 키가 겹치게 만든다.
3. **앙상블** (`ensemble/`) — 세 모델 확률을 `(date, ticker)`로 합쳐 `s = w_xgb·p_xgb + w_lstm·p_lstm + w_cnn·p_cnn` 으로 결합하고, **매일 점수 상위 k종목 중 임계값 이상**을 매수하는 전략의 실현 수익률을 OOS로 측정한다.

---

## 4. 디렉토리 구조

```
.
├── labels/                     # ① 공통 타깃 — 터틀 트레이딩 라벨링
│   ├── label_turtle.py         #    ATR 손절 + TP1/TP2(Chandelier) 시뮬레이션 → B_outcome/B_return
│   └── attach_labels.py        #    라벨을 각 모델 데이터에 (date,ticker)로 join
│
├── xgboost/                    # ② 모델 A — XGBoost (테이블)
│   ├── run_pipeline.py         #    피처 파이프라인 실행 진입점
│   ├── feature_pipeline_v2.py  #    종목별/시장/단면(cross-sectional) 피처 생성
│   ├── feature_v3_transform.py #    cross-sectional z-score 등 변환
│   ├── youtuber_signals.py     #    유튜버 5개 기법군 시그널 생성
│   ├── train_walkforward_v4.py #    walk-forward 이진분류 학습 + 매매 시뮬
│   ├── permutation_selection.py#    Permutation Importance 기반 피처 선택
│   └── tune_hyperparameters.py #    Optuna 하이퍼파라미터 탐색
│
├── lstm/                       # ③ 모델 B — LSTM (시계열)
│   └── src/lstm/
│       ├── model.py            #    2-layer LSTM(hidden=128) + MLP head
│       ├── dataset.py          #    lookback 윈도우 시퀀스 생성
│       ├── train.py            #    walk-forward 학습 진입점
│       ├── walk_forward.py     #    fold 구성(expanding train + 1y val + 1y test, purge 60d)
│       ├── ARCHITECTURE.md     #    모델 구조 한 장 요약
│       └── DESIGN.md           #    설계 결정·실험 계획 상세 문서
│
├── cnn/                        # ④ 모델 C — CNN (이미지)
│   ├── config.py               #    전역 설정(실험 스위치: 패턴/유튜버 on·off)
│   ├── main.py                 #    진입점 (단일 분할 / walk-forward)
│   ├── make_charts.py          #    OHLCV → 캔들차트 이미지 렌더링
│   ├── train_2d.py / evaluate.py
│   └── src/
│       ├── models/cnn2d_module.py  # ResNet18 전이학습 + 부가피처 late-fusion
│       └── utils/
│           ├── patterns/       #    차트 패턴 검출(역헤숄·더블바텀·라운딩바텀·삼각수렴)
│           └── youtuber/       #    유튜버 기법 연속값 피처
│
├── ensemble/                   # ⑤ 앙상블
│   └── src/ensemble/
│       ├── ensemble_3model.py            # 3모델 예측 → (date,ticker) 병합 parquet
│       ├── topk_threshold_walkforward.py # 채택: top-k+임계값 정책 walk-forward OOS 검증
│       └── README.md                     # 앙상블 상세 핸드오프 문서 (결과·결론 포함)
│
└── data/
    └── raw/used_tickers.csv    # 종목 유니버스 (230종목, KOSPI/KOSDAQ + 섹터)
```

> 대용량 산출물(모델 가중치 `*.pt`, 예측 `*.parquet`, 차트 이미지, 로그)은 `.gitignore`로 제외되며 코드 실행 시 재생성된다.

---

## 5. 데이터

| 항목 | 내용 |
|---|---|
| 유니버스 | 한국 주식 약 **230 종목** (KOSPI/KOSDAQ, `data/raw/used_tickers.csv`에 종목코드·종목명·시장·섹터) |
| 기간 | OHLCV 원본 1999~2026, **walk-forward 평가구간 2018~2025**(+2026 부분연도) |
| 원시 입력 | 종목별 일봉 parquet: `data/raw/stocks/<종목코드>.parquet` — 컬럼 `dt, open, high, low, close, volume` (수정주가 가정) |
| 라벨 | `data/processed/labels/<종목코드>.parquet` — `B_outcome`(±1/0), `B_return`(실현수익률), `B_holding_days` |

> 주가 데이터 파일(CSV/parquet/JSONL)은 용량·저작권 문제로 저장소에 포함되지 않는다. `data/raw/used_tickers.csv`(입력 구성 파일)만 추적된다.

---

## 6. 설치

Python 3.10+ 권장. (Apple Silicon은 PyTorch MPS 가속 지원)

```bash
pip install numpy pandas scipy scikit-learn xgboost optuna \
            torch torchvision pillow matplotlib pyarrow
```

| 라이브러리 | 용도 |
|---|---|
| pandas / numpy / scipy | 데이터 처리·수치 연산 |
| xgboost | 모델 A |
| optuna | XGBoost 하이퍼파라미터 탐색 |
| torch / torchvision | 모델 B(LSTM)·모델 C(CNN, ResNet18) |
| pillow / matplotlib | 캔들차트 이미지 렌더링 |
| scikit-learn | AUC/AP 등 평가지표 |
| pyarrow | parquet 입출력 |

---

## 7. 실행 방법

각 컴포넌트는 독립 실행 가능하다. 전체 흐름은 **라벨 → 모델 3종 → 앙상블** 순서.

### ① 라벨 생성
```bash
# 종목별 OHLCV → 터틀 라벨(익절/손절) 생성
python labels/label_turtle.py --src data/raw/stocks/000490.parquet \
                              --out data/processed/labels/000490.parquet

# 생성된 라벨을 각 모델 데이터에 join
python labels/attach_labels.py --labels_dir data/processed/labels \
                               --ticker_list lstm/actually_used_230_tickers.txt \
                               --targets output/general output/youtube
```

### ② 모델 A — XGBoost
```bash
# 피처 생성
python xgboost/run_pipeline.py --data_dir data/raw/stocks --output_dir output_v4_features
# (선택) 유튜버 시그널 추가
python xgboost/youtuber_signals.py --input output_v4_features/df_full.parquet \
                                   --output output_v4_yt/df_full.parquet --analyze
# walk-forward 학습 + 매매 시뮬
python xgboost/train_walkforward_v4.py --data_dir output_v4_features \
       --ohlcv_dir data/processed/ohlcv --output_dir results/wf_v4_baseline
```

### ③ 모델 B — LSTM
```bash
# 빠른 확인(fold 1개)
python lstm/src/lstm/train.py --smoke
# 전체 walk-forward 학습 (lookback 30일)
python lstm/src/lstm/train.py --lookback 30
```

### ④ 모델 C — CNN
```bash
# 캔들차트 이미지 생성
python cnn/make_charts.py
# walk-forward 학습+평가 (연도별 fold)
python cnn/main.py wf 2018 2019 2020 2021 2022 2023 2024 2025
```
> baseline ↔ youtube 변종 전환은 `cnn/config.py`의 `USE_YOUTUBE_FEATURES` 스위치 하나로 제어된다.

### ⑤ 앙상블
```bash
# 3모델 예측을 (date,ticker)로 병합
python ensemble/src/ensemble/ensemble_3model.py
# 채택된 walk-forward OOS 매매전략 검증
python ensemble/src/ensemble/topk_threshold_walkforward.py --weight-step 0.02
```

---

## 8. 검증 방법 — Walk-Forward (시간 누설 차단)

세 모델·앙상블 모두 동일한 검증 구조를 쓴다.

```
fold:  [ ──── train (과거 전체) ──── ][ purge 60d ][ val 1y ][ test 1y ]
       매년 한 칸씩 미래로 이동 (expanding window)
```

- **과거로만 학습 → 바로 다음 해로 검증.** 미래 데이터가 학습에 새지 않게 한다.
- train과 검증 사이 **purge 60일** — 익절 라벨 결정에 걸리는 보유일(p90 ≈ 35일)을 넉넉히 덮어 라벨 누설을 막는다.
- 앙상블 정책 `(가중치, k, 임계값 a)`도 **과거 fold만으로 선택**해서 test fold에 적용 → in-sample 과적합 제거(OOS).

---

## 9. 결과 (walk-forward OOS · 2020 제외)

> **2020은 해석에서 제외한다.** 코로나 급반등의 극단적 강세장으로, 우리 전략뿐 아니라 그해엔 무작위 진입까지 +2.45%를 낸 outlier 연도라 표본을 왜곡한다. 아래는 나머지 6개 연도(2019, 2021~2025) 기준이다.

매일 앙상블 점수 상위 k종목 중 임계값 이상을 매수했을 때의 거래당 실현 수익률.

| 변종 | OOS 거래 수 | 승률 | 무작위로 살 때 승률(≈기저 익절률) | 평균 수익/거래 | 수익 양수 연도 |
|---|---:|---:|---:|---:|---:|
| **baseline** | 2,928 | **42.5%** | ~27% | +0.20% | 4 / 6 |
| youtube | 1,089 | 44.6% | ~27% | −0.34% | 불안정* |

<sub>* youtube는 2021·2025 fold가 각 1거래뿐이라 평균이 들쭉날쭉하다.</sub>

**baseline 연도별 (OOS):**

| 연도 | 거래 수 | 승률 | 수익/거래 | 기저 익절률 | 무작위 수익 |
|---|---:|---:|---:|---:|---:|
| 2019 | 231 | 45.9% | +2.01% | 28.7% | −2.36% |
| 2021 | 48 | 27.1% | −1.73% | 32.5% | −1.60% |
| 2022 | 824 | 54.2% | +2.54% | 28.0% | −2.84% |
| 2023 | 261 | 50.6% | +0.79% | 30.7% | −2.13% |
| 2024 | 1,297 | 29.6% | −2.36% | 23.0% | −3.78% |
| 2025 | 267 | 60.7% | +3.65% | 32.7% | −0.79% |

**해석** (자세한 내용은 [ensemble/src/ensemble/README.md](ensemble/src/ensemble/README.md)):

1. **절대 수익은 사실상 본전.** 거래당 평균 baseline +0.20%, youtube −0.34%. 큰 돈을 버는 전략은 아니다.
2. **견고하게 입증된 것은 "무작위보다 더 자주 맞힌다"는 점.** baseline 승률 42.5%는 무작위로 살 때의 승률(≈27%)을 6개 연도 중 5개에서 앞선다. 무작위 진입은 매년 −1.6~−3.8% 손실인데, 우리 전략은 그보다 매년 +2~4%p 위였다.
3. **승률 우위가 절대 수익으로 잘 안 바뀌는 이유는 손익비.** 이긴 거래 평균 ~+11% / 진 거래 평균 ~−7.4% → 손익분기 승률이 ~40%라, 42~45% 승률로는 본전 근처에 머문다.
4. **추세에 의존적.** 상승 구간(2022·2025)에선 수익, 약세장 2024에선 −2.36% 손실. (2021은 거래 48건으로 표본이 작아 불안정.)
5. **baseline ≥ youtube (견고성 기준).** 유튜버 시그널의 분명한 예측력 증분은 확인되지 않았다.

> 결론: 이 앙상블의 가치는 "큰 수익"이 아니라 **무작위·기저 대비 견고한 승률 우위**에 있다. 손익비(손절·익절 규칙)를 개선하면 그 승률 우위를 실제 수익으로 전환할 여지가 있다.

---

## 10. 기술 스택

`Python` · `pandas`/`numpy`/`scipy` · `XGBoost` · `Optuna` · `PyTorch`/`torchvision`(ResNet18) · `scikit-learn` · `Pillow`/`matplotlib` · `parquet`

---

## 11. 참고 문헌

- Faith, C. (2003). *The Original Turtle Trading Rules.* — 진입·손절(−2 ATR)·ATR 산출 규칙
- Le Beau, C. & Lucas, D. (1992). *Technical Traders Guide to Computer Analysis of the Futures Markets.* — Chandelier Exit(익절, −3 ATR)

---

## 12. 문서

- [`ensemble/src/ensemble/README.md`](ensemble/src/ensemble/README.md) — 앙상블 데이터·결과·결론 상세 핸드오프 문서
- [`lstm/src/lstm/ARCHITECTURE.md`](lstm/src/lstm/ARCHITECTURE.md) — LSTM 구조 한 장 요약
- [`lstm/src/lstm/DESIGN.md`](lstm/src/lstm/DESIGN.md) — LSTM 설계 결정·실험 계획
