"""
src/chart_data_loader.py
────────────────────────
PyTorch Dataset/DataLoader: PNG + 팀 라벨 메타.

[변경 이력]
v1: 섹터 모드  v2: 종목 모드  v3: 269종목 필터 + tradeable
v4: 분할을 비율(70/15/15) → 날짜 기준(팀 LSTM walk-forward 경계)으로 교체 ← 현재
    config.FIRST_TEST_YEAR 한 변수로 train/val/test 경계가 전부 결정됨.

워크플로:
  1. data/raw/used_tickers.csv 로드 (사용할 종목 리스트)
  2. data/raw/stocks/<종목>.parquet 처리 + 팀 라벨(data/processed/labels/) join
  3. 시간순(날짜) 분할
  4. Dataset/DataLoader 생성
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms

from config import (
    RAW_DIR, CHART_DIR, META_DIR,
    SEQ_LEN, IMG_SIZE,
    DATE_START, DATE_END,
    FIRST_TEST_YEAR, PURGE_DAYS, VAL_YEARS,
    FEATURE_COLUMNS, EXPERIMENT_TAG,
)
from src.utils.chart_labeler import build_chart_dataset


# ═══════════════════════════════════════════════════════════════
# 0. 사용할 종목 리스트 로드
# ═══════════════════════════════════════════════════════════════
def load_used_tickers(tickers_csv: Path = None) -> list[str]:
    """data/raw/used_tickers.csv 에서 종목코드 리스트 로드 (6자리 zero-padded)."""
    if tickers_csv is None:
        tickers_csv = RAW_DIR / "used_tickers.csv"

    if not tickers_csv.exists():
        raise FileNotFoundError(
            f"⚠️ 종목 리스트 파일 없음: {tickers_csv}\n"
            "팀원의 used_tickers.csv 를 그 경로에 넣어주세요."
        )

    df = pd.read_csv(tickers_csv)
    if "stk_cd" not in df.columns:
        raise ValueError(f"CSV에 'stk_cd' 컬럼 없음. 컬럼: {list(df.columns)}")

    codes = df["stk_cd"].astype(str).str.zfill(6).tolist()
    return codes


# ═══════════════════════════════════════════════════════════════
# 1. parquet 로딩 (컬럼 자동 표준화 + tradeable 필터 NaN 안전)
# ═══════════════════════════════════════════════════════════════
def load_parquet(pq_path: Path, use_tradeable_filter: bool = True) -> pd.DataFrame | None:
    """종목 parquet 로드 + 정규화 → [date, open, high, low, close, volume]."""
    try:
        df = pd.read_parquet(pq_path)
    except Exception as e:
        print(f"  [읽기 실패] {pq_path.name}: {e}")
        return None

    df.columns = [str(c).lower() for c in df.columns]
    korean_map = {
        "일자": "date", "날짜": "date",
        "시가": "open", "고가": "high", "저가": "low",
        "종가": "close", "거래량": "volume",
    }
    df = df.rename(columns=korean_map)

    if "date" not in df.columns:
        if "dt" in df.columns:
            df = df.rename(columns={"dt": "date"})
        else:
            df = df.reset_index()
            df.columns = [str(c).lower() for c in df.columns]
            if "index" in df.columns:
                df = df.rename(columns={"index": "date"})

    df["date"] = pd.to_datetime(df["date"])

    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"  [컬럼 누락] {pq_path.name}: {missing}")
        return None

    if use_tradeable_filter and "tradeable" in df.columns:
        mask = df["tradeable"].fillna(False).astype(bool)
        df = df[mask].copy()

    df = df.dropna(subset=required).copy()
    df = df[np.isfinite(df[required]).all(axis=1)].copy()

    df = df[(df["date"] >= DATE_START) & (df["date"] <= DATE_END)].copy()
    df = df.sort_values("date").reset_index(drop=True)
    df = df[["date", "open", "high", "low", "close", "volume"]]

    # 윈도우 1개라도 만들 수 있는 최소 길이
    if len(df) < SEQ_LEN + 10:
        return None

    return df


# ═══════════════════════════════════════════════════════════════
# 2. 전체 메타 빌드 (라벨은 chart_labeler 가 팀 파일에서 join)
# ═══════════════════════════════════════════════════════════════
def build_full_meta(stocks_dir: Path = None,
                    tickers_csv: Path = None,
                    stride: int = 1,
                    force_rebuild: bool = False) -> pd.DataFrame:
    """used_tickers.csv 필터링 → 종목 parquet 처리 → 메타 통합."""
    if stocks_dir is None:
        stocks_dir = RAW_DIR / "stocks"

    meta_cache = META_DIR / "labels_all.csv"
    if meta_cache.exists() and not force_rebuild:
        print(f"[캐시 사용] {meta_cache}")
        meta = pd.read_csv(meta_cache, encoding="utf-8")   # 한글 yt_ 컬럼 안전
        meta["dt"] = pd.to_datetime(meta["dt"])
        meta["stk_cd"] = meta["stk_cd"].astype(str).str.zfill(6)
        return meta

    used_codes = load_used_tickers(tickers_csv)
    print(f"[종목 리스트] {len(used_codes)}개 사용 예정")

    all_parquets = sorted(stocks_dir.glob("*.parquet"))
    print(f"[전체 parquet] {len(all_parquets)}개 발견 in {stocks_dir}")

    parquet_map = {}
    for pq in all_parquets:
        stem = pq.stem
        code = stem.zfill(6) if stem.isdigit() else stem
        parquet_map[code] = pq

    target_parquets = []
    not_found = []
    for code in used_codes:
        if code in parquet_map:
            target_parquets.append((code, parquet_map[code]))
        else:
            not_found.append(code)

    print(f"[매칭] {len(target_parquets)} / {len(used_codes)} 종목 parquet 발견")
    if not_found:
        print(f"  ⚠️ 없음: {len(not_found)}개  (예: {not_found[:5]})")

    if not target_parquets:
        raise RuntimeError("처리할 종목 0개. CSV와 parquet 폴더 확인.")

    from tqdm import tqdm
    all_records = []
    skipped = []

    for stk_cd, pq in tqdm(target_parquets, desc="종목별 PNG+라벨"):
        df = load_parquet(pq)
        if df is None:
            skipped.append(stk_cd)
            continue
        try:
            stock_meta = build_chart_dataset(df, stk_cd, stride=stride)
            if len(stock_meta) == 0:
                skipped.append(stk_cd)  # 팀 라벨 없거나 매칭 0
                continue
            all_records.append(stock_meta)
        except Exception as e:
            print(f"  [실패] {stk_cd}: {e}")
            skipped.append(stk_cd)

    if not all_records:
        raise RuntimeError("처리된 종목 0개 (팀 라벨 파일 경로 확인: data/processed/labels/)")

    meta = pd.concat(all_records, ignore_index=True)
    meta["dt"] = pd.to_datetime(meta["dt"])
    meta["stk_cd"] = meta["stk_cd"].astype(str).str.zfill(6)
    meta = meta.sort_values(["dt", "stk_cd"]).reset_index(drop=True)
    meta.to_csv(meta_cache, index=False, encoding="utf-8")   # 한글 yt_ 컬럼 안전

    print(f"\n[완료]")
    print(f"  처리: {len(target_parquets) - len(skipped)} / {len(target_parquets)}종목")
    print(f"  스킵: {len(skipped)}개")
    print(f"  전체 샘플: {len(meta):,}")
    print(f"  익절(1): {(meta['label_bin']==1).sum():,} ({(meta['label_bin']==1).mean()*100:.1f}%)")
    print(f"  손절/미도달(0): {(meta['label_bin']==0).sum():,}")
    return meta


# ═══════════════════════════════════════════════════════════════
# 3. 날짜 기준 분할 (팀 LSTM walk-forward 경계와 동일)
# ═══════════════════════════════════════════════════════════════
def split_by_date(meta: pd.DataFrame,
                  first_test_year: int = FIRST_TEST_YEAR,
                  purge_days: int = PURGE_DAYS,
                  val_years: int = VAL_YEARS,
                  test_years: int = 1,
                  test_to_end: bool = False):
    """
    train / val / test 를 날짜 경계로 분할. (친구 LSTM walk_forward 와 동일 규칙)

      val_start  = (first_test_year - val_years)-01-01
      val_end    = (first_test_year - 1)-12-31
      train_end  = val_start - purge_days - 1d         (expanding train)
      test_start = first_test_year-01-01
      test_end   = (first_test_year + test_years - 1)-12-31   ← 기본: 그 해 1년만
                   (test_to_end=True 면 DATE_END 까지 — 단일 평가용 옵션)

    ★ 친구 LSTM 의 make_walk_forward_folds 와 경계가 정확히 일치:
        expanding train + 1y val + 1y test + purge 60d.
      → walk-forward 로 같은 연도들을 돌리면 (date,ticker) 가 LSTM 과 겹쳐 앙상블 merge 가능.
    """
    meta = meta.sort_values("dt").reset_index(drop=True)

    val_start = pd.Timestamp(year=first_test_year - val_years, month=1, day=1)
    val_end = pd.Timestamp(year=first_test_year - 1, month=12, day=31)
    train_end = val_start - pd.Timedelta(days=purge_days) - pd.Timedelta(days=1)
    test_start = pd.Timestamp(year=first_test_year, month=1, day=1)
    if test_to_end:
        test_end = pd.Timestamp(DATE_END)               # 단일 평가: 그 해~끝
    else:
        test_end = pd.Timestamp(year=first_test_year + test_years - 1,
                                month=12, day=31)        # 친구와 동일: 그 해 1년만

    train = meta[meta["dt"] <= train_end].reset_index(drop=True)
    val = meta[(meta["dt"] >= val_start) & (meta["dt"] <= val_end)].reset_index(drop=True)
    test = meta[(meta["dt"] >= test_start) & (meta["dt"] <= test_end)].reset_index(drop=True)

    print(f"\n[날짜 분할] FIRST_TEST_YEAR={first_test_year}, purge={purge_days}d, "
          f"test={'그해~끝' if test_to_end else '그해 1년'}")
    print(f"  train: ~ {train_end.date()}")
    print(f"  val  : {val_start.date()} ~ {val_end.date()}")
    print(f"  test : {test_start.date()} ~ {test_end.date()}")
    return train, val, test


# ═══════════════════════════════════════════════════════════════
# 4. Dataset
# ═══════════════════════════════════════════════════════════════
class ChartDataset(Dataset):
    """차트 PNG (+ 부가 피처 벡터) → 텐서. 부가 피처는 z-score 정규화."""

    def __init__(self, meta_df: pd.DataFrame, chart_dir: Path = CHART_DIR,
                 transform=None, feature_columns=FEATURE_COLUMNS,
                 feat_mean=None, feat_std=None):
        self.meta = meta_df.reset_index(drop=True)
        self.chart_dir = Path(chart_dir)
        self.feature_columns = list(feature_columns)

        # 부가 피처 컬럼이 메타에 있는지 검증 (없으면 캐시가 옛 버전 → 재빌드 안내)
        missing = [c for c in self.feature_columns if c not in self.meta.columns]
        if missing:
            raise KeyError(
                f"메타에 부가 피처 컬럼 없음: {missing}\n"
                f"→ labels_all.csv 가 옛 버전입니다. 삭제 후 force_rebuild 로 다시 빌드하세요 "
                f"(rm data/processed/meta/labels_all.csv)."
            )

        # 정규화 통계 (train 에서 구해 외부 주입). 없으면 정규화 안 함(=항등).
        n = len(self.feature_columns)
        self.feat_mean = (np.asarray(feat_mean, dtype=np.float32)
                          if feat_mean is not None else np.zeros(n, dtype=np.float32))
        self.feat_std = (np.asarray(feat_std, dtype=np.float32)
                         if feat_std is not None else np.ones(n, dtype=np.float32))

        self.transform = transform or transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, idx):
        row = self.meta.iloc[idx]
        img_path = self.chart_dir / row["filename"]
        img = Image.open(img_path).convert("RGB")
        x = self.transform(img)

        # 부가 피처 벡터 (없으면 길이 0 텐서 → 모델이 무시)
        if self.feature_columns:
            raw = row[self.feature_columns].to_numpy(dtype=np.float32)
            norm = (raw - self.feat_mean) / self.feat_std   # z-score (train 통계)
            feat = torch.tensor(norm, dtype=torch.float32)
        else:
            feat = torch.zeros(0, dtype=torch.float32)

        y = torch.tensor(int(row["label_bin"]), dtype=torch.long)
        return x, feat, y


def compute_feature_stats(train_meta: pd.DataFrame, feature_columns):
    """train 데이터로만 부가 피처 평균/표준편차 계산 (test 누설 방지)."""
    if not feature_columns:
        return np.zeros(0, dtype=np.float32), np.ones(0, dtype=np.float32)
    X = train_meta[feature_columns].to_numpy(dtype=np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-8] = 1.0   # 분산 0 컬럼은 1로 (0 나눗셈 방지)
    return mean.astype(np.float32), std.astype(np.float32)


def loader_kwargs(num_workers: int = 4):
    """디바이스에 맞는 DataLoader 설정.
    - CUDA(윈도우/리눅스 RTX): pin_memory 켜면 GPU 전송 빨라짐.
    - MPS(맥): pin_memory 미지원(경고만 뜸) → 끔.
    """
    import torch
    use_cuda = torch.cuda.is_available()
    return {
        "num_workers": num_workers,
        "pin_memory": bool(use_cuda),       # CUDA 일 때만 True (MPS 경고 제거)
        "persistent_workers": num_workers > 0,
    }


def make_loaders(stride: int = 1, batch_size: int = 64, num_workers: int = 4,
                 force_rebuild: bool = False, first_test_year: int = None,
                 test_to_end: bool = False, train_stride: int = 1):
    """학습용 DataLoader 3개 + 메타 3개. 부가 피처는 train 통계로 z-score 정규화.

    first_test_year: None 이면 config.FIRST_TEST_YEAR 사용.
    test_to_end: True 면 test=그해~끝(단일 평가), False 면 그해 1년(walk-forward).
    train_stride: train 만 N봉 간격으로 솎아냄 (윈도우 중복↓ → 과적합 완화 + 속도↑).
                  val/test 는 항상 stride=1 (매일 → 친구 LSTM 과 앙상블 정합 유지).
                  PNG/메타는 그대로 두고 '행만' 솎으므로 재빌드 불필요.
    """
    meta = build_full_meta(stride=stride, force_rebuild=force_rebuild)
    if first_test_year is None:
        first_test_year = FIRST_TEST_YEAR
    train, val, test = split_by_date(meta, first_test_year=first_test_year,
                                     test_to_end=test_to_end)

    # ── train 만 stride 적용 (종목별 날짜순으로 N개마다 1개) ──
    #    val/test 는 매일(stride=1) 그대로 → 앙상블 (date,ticker) 정합 유지.
    if train_stride > 1 and len(train):
        before = len(train)
        train = train.sort_values(["stk_cd", "dt"]).reset_index(drop=True)
        # 종목별 순번(cumcount)이 train_stride 배수인 행만 선택.
        # groupby.apply 대신 cumcount 사용 → stk_cd 컬럼이 인덱스로 먹히지 않음(안전).
        order = train.groupby("stk_cd").cumcount()
        train = train[order % train_stride == 0].reset_index(drop=True)
        print(f"[train stride={train_stride}] {before:,} → {len(train):,} "
              f"(val/test 는 stride=1 유지)")

    print(f"\n[분할 결과]")
    for name, part in [("Train", train), ("Val", val), ("Test", test)]:
        if len(part):
            print(f"  {name}: {len(part):,}  ({part['dt'].min().date()} ~ {part['dt'].max().date()})")
        else:
            print(f"  {name}: 0  (⚠️ 비어있음 — FIRST_TEST_YEAR 또는 데이터 기간 확인)")

    # ── 정규화 통계: train 에서만 계산 → val/test 에 동일 적용 (누설 방지) ──
    feat_mean, feat_std = compute_feature_stats(train, FEATURE_COLUMNS)
    if FEATURE_COLUMNS:
        # 투명성·재현용으로 저장 (실험태그 + test연도별 분리 → walk-forward 안 섞임)
        import json
        stats_path = META_DIR / f"feature_stats_{EXPERIMENT_TAG}_ty{first_test_year}.json"
        with open(stats_path, "w", encoding="utf-8") as f:   # 한글 컬럼 → utf-8 명시
            json.dump({"columns": FEATURE_COLUMNS,
                       "mean": feat_mean.tolist(), "std": feat_std.tolist()},
                      f, ensure_ascii=False, indent=2)
        print(f"[정규화] train 통계로 z-score, {len(FEATURE_COLUMNS)}개 피처 → 저장 {stats_path}")

    ds_train = ChartDataset(train, feat_mean=feat_mean, feat_std=feat_std)
    ds_val = ChartDataset(val, feat_mean=feat_mean, feat_std=feat_std)
    ds_test = ChartDataset(test, feat_mean=feat_mean, feat_std=feat_std)

    lk = loader_kwargs(num_workers)
    loader_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True, **lk)
    loader_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, **lk)
    loader_test = DataLoader(ds_test, batch_size=batch_size, shuffle=False, **lk)

    return (loader_train, loader_val, loader_test), (train, val, test)