"""
train_walkforward_v2.py
========================

기존 universe_baseline 스타일의 학습/평가 코드를 v3 피처에 맞게 포팅.

핵심:
- 3-class 라벨 (down/flat/up) ← label_3class 사용
- 연 단위 walk-forward (2018~2026, 9 fold)
- Train 마지막 1년 = Valid (early stopping)
- 슬롯 시뮬레이션 (k=5, 빈 슬롯만 매수)
- Sharpe + 누적 수익률 + MDD 평가
- 단리/복리 자본 곡선

사용법:
    python train_walkforward_v2.py --data_dir ..\output_v3 --ohlcv_dir ..\data\processed\ohlcv --output_dir ..\results\wf_v2
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, f1_score

LABEL_DOWN = 0
LABEL_FLAT = 1
LABEL_UP = 2


# ============================================================
# 1. 슬롯 시뮬레이션 (기존 코드 포팅)
# ============================================================

def simulate_topk_with_slots(
    predictions: pd.DataFrame,
    raw_data: dict,
    k: int = 5,
    horizon: int = 30,
    tp_pct: float = 0.15,
    sl_pct: float = 0.035,
    selection_mode: str = "top",
    initial_capital: float = 10_000_000,
    rng_seed: int = 42,
):
    """
    슬롯 제약 시뮬레이션. k개 슬롯이 비어야만 매수.

    Args:
        predictions: date, ticker, p_up
        raw_data: {ticker: ohlcv DataFrame}
        k: 동시 보유 슬롯 수
        horizon: 최대 보유 일수
        tp_pct: 익절 수준 (+15%)
        sl_pct: 손절 수준 (-3.5%, 양수로 입력)
        selection_mode: 'top' (확률 높은 순) / 'bottom' / 'random'

    Returns:
        trades, equity_simple, equity_compound
    """
    rng = np.random.default_rng(rng_seed)

    # 일자별 후보 정렬
    daily_candidates = {}
    for date, day_df in predictions.groupby("date"):
        if selection_mode == "top":
            sorted_df = day_df.sort_values("p_up", ascending=False)
        elif selection_mode == "bottom":
            sorted_df = day_df.sort_values("p_up", ascending=True)
        elif selection_mode == "random":
            sorted_df = day_df.sample(frac=1.0, random_state=int(rng.integers(1e9)))
        else:
            raise ValueError(f"Unknown selection_mode: {selection_mode}")
        daily_candidates[pd.Timestamp(date)] = sorted_df

    # 슬롯 시뮬레이션
    trades = []
    sorted_dates = sorted(daily_candidates.keys())
    slot_release_date = [None] * k

    for date in sorted_dates:
        # 슬롯 회수
        for s in range(k):
            if slot_release_date[s] is not None and slot_release_date[s] < date:
                slot_release_date[s] = None

        free_slots = sum(1 for s in slot_release_date if s is None)
        if free_slots == 0:
            continue

        candidates = daily_candidates[date]
        if len(candidates) == 0:
            continue

        entered = 0
        for _, row in candidates.iterrows():
            if entered >= free_slots:
                break

            ticker = row["ticker"]
            raw = raw_data.get(ticker)
            if raw is None:
                continue

            mask = raw["date"] == date
            if not mask.any():
                continue
            i = raw.index[mask][0]

            # 다음날 시가 매수 (look-ahead 방지)
            if i + 1 >= len(raw):
                continue
            entry_price = raw.iloc[i + 1]["open"]
            if entry_price <= 0 or pd.isna(entry_price):
                continue

            tp_level = entry_price * (1 + tp_pct)
            sl_level = entry_price * (1 - sl_pct)

            future = raw.iloc[i + 1: i + 1 + horizon]
            if len(future) == 0:
                continue

            future_high = future["high"].to_numpy()
            future_low = future["low"].to_numpy()
            future_close = future["close"].to_numpy()
            future_dates = future["date"].to_numpy()

            tp_hit = np.where(future_high >= tp_level)[0]
            sl_hit = np.where(future_low <= sl_level)[0]
            tp_day = tp_hit[0] if len(tp_hit) else np.inf
            sl_day = sl_hit[0] if len(sl_hit) else np.inf

            if tp_day == np.inf and sl_day == np.inf:
                exit_idx = len(future) - 1
                ret = future_close[-1] / entry_price - 1.0
                exit_type = "time_exit"
            elif tp_day < sl_day:
                exit_idx = int(tp_day)
                ret = tp_pct
                exit_type = "take_profit"
            elif sl_day < tp_day:
                exit_idx = int(sl_day)
                ret = -sl_pct
                exit_type = "stop_loss"
            else:
                # 같은 날 둘 다 도달 → 보수적으로 손절
                exit_idx = int(sl_day)
                ret = -sl_pct
                exit_type = "stop_loss_ambiguous"

            exit_date = pd.Timestamp(future_dates[exit_idx])

            # 슬롯 할당
            for s in range(k):
                if slot_release_date[s] is None:
                    slot_release_date[s] = exit_date
                    break

            trades.append({
                "entry_date": date,
                "exit_date": exit_date,
                "ticker": ticker,
                "p_up": float(row["p_up"]),
                "selection_mode": selection_mode,
                "exit_type": exit_type,
                "return": float(ret),
                "days_held": int(exit_idx) + 1,
            })
            entered += 1

    trades_df = pd.DataFrame(trades)
    if len(trades_df) == 0:
        return trades_df, pd.Series(dtype=float), pd.Series(dtype=float)

    # 일별 P&L
    daily_pnl = {}
    for exit_date, group in trades_df.groupby("exit_date"):
        daily_pnl[exit_date] = (group["return"] / k).sum()

    daily_pnl = pd.Series(daily_pnl).sort_index()
    cumulative_pnl = daily_pnl.cumsum()

    # 단리: 초기 자본 기준
    equity_simple = initial_capital * (1 + cumulative_pnl)
    # 복리: 재투자
    equity_compound = initial_capital * (1 + daily_pnl).cumprod()

    return trades_df, equity_simple, equity_compound


def trade_stats(trades, equity_simple, initial_capital):
    """거래 통계 + Sharpe/MDD"""
    if len(trades) == 0 or len(equity_simple) == 0:
        return {
            "n_trades": 0, "win_rate": np.nan,
            "cum_return": np.nan, "sharpe": np.nan, "mdd": np.nan,
            "avg_return": np.nan, "avg_days_held": np.nan,
        }

    n_trades = len(trades)
    win_rate = (trades["return"] > 0).mean()
    avg_return = trades["return"].mean()
    avg_days = trades["days_held"].mean()

    cum_return = equity_simple.iloc[-1] / initial_capital - 1
    daily_ret = equity_simple.pct_change().dropna()
    sharpe = (daily_ret.mean() / daily_ret.std() * np.sqrt(252)
              if daily_ret.std() > 0 else 0)
    rolling_max = equity_simple.cummax()
    mdd = ((equity_simple - rolling_max) / rolling_max).min()

    return {
        "n_trades": int(n_trades),
        "win_rate": float(win_rate),
        "cum_return": float(cum_return),
        "sharpe": float(sharpe),
        "mdd": float(mdd),
        "avg_return": float(avg_return),
        "avg_days_held": float(avg_days),
    }


# ============================================================
# 2. 학습 - 한 fold
# ============================================================

def run_one_fold(
    df_X: pd.DataFrame,
    y_3class: pd.Series,
    meta: pd.DataFrame,
    raw_data: dict,
    test_year: int,
    fold_idx: int,
    cfg: dict,
):
    """
    한 fold 학습.
    - Train: 2008 ~ test_year-2
    - Valid: test_year-1 (early stopping)
    - Test: test_year
    """
    train_start = pd.Timestamp(cfg["train_start"])
    valid_start = pd.Timestamp(f"{test_year - 1}-01-01")
    valid_end = pd.Timestamp(f"{test_year - 1}-12-31")
    test_start = pd.Timestamp(f"{test_year}-01-01")
    test_end = pd.Timestamp(f"{test_year}-12-31")

    dates = meta["date"]
    train_mask = (dates >= train_start) & (dates < valid_start)
    valid_mask = (dates >= valid_start) & (dates <= valid_end)
    test_mask = (dates >= test_start) & (dates <= test_end)

    if train_mask.sum() < 1000 or test_mask.sum() < 100:
        return None

    X_tr = df_X.loc[train_mask].values
    y_tr = y_3class.loc[train_mask].values.astype(int)
    X_va = df_X.loc[valid_mask].values
    y_va = y_3class.loc[valid_mask].values.astype(int)
    X_te = df_X.loc[test_mask].values
    y_te = y_3class.loc[test_mask].values.astype(int)

    n_classes = int(max(y_tr.max(), y_te.max())) + 1

    print(f"  [fold {fold_idx+1}/{cfg['n_folds']}] test={test_year}  "
          f"train({len(y_tr):,}) valid({len(y_va):,}) test({len(y_te):,})")

    params = dict(cfg["xgb_params"])
    params["num_class"] = n_classes

    model = xgb.XGBClassifier(**params)

    if len(y_va) > 0:
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    else:
        params_no_es = dict(params)
        params_no_es.pop("early_stopping_rounds", None)
        model = xgb.XGBClassifier(**params_no_es)
        model.fit(X_tr, y_tr, verbose=False)

    y_pred = model.predict(X_te)
    y_proba = model.predict_proba(X_te)
    acc = accuracy_score(y_te, y_pred)
    f1 = f1_score(y_te, y_pred, average="macro", zero_division=0)

    # 슬롯 시뮬용 prediction (up 확률 = 클래스 2)
    test_meta = meta.loc[test_mask].reset_index(drop=True)
    p_up_col = LABEL_UP if y_proba.shape[1] > LABEL_UP else y_proba.shape[1] - 1
    pred_df = pd.DataFrame({
        "date": test_meta["date"].values,
        "ticker": test_meta["ticker"].values,
        "p_up": y_proba[:, p_up_col],
    })

    # 3가지 mode 시뮬
    sim_results = {}
    for sel_mode in ["top", "bottom", "random"]:
        trades, eq_s, eq_c = simulate_topk_with_slots(
            pred_df, raw_data,
            k=cfg["topk_k"],
            horizon=cfg["topk_horizon"],
            tp_pct=cfg["topk_tp_pct"],
            sl_pct=cfg["topk_sl_pct"],
            selection_mode=sel_mode,
            initial_capital=cfg["initial_capital"],
        )
        stats_s = trade_stats(trades, eq_s, cfg["initial_capital"])
        stats_c = trade_stats(trades, eq_c, cfg["initial_capital"])
        sim_results[sel_mode] = {
            "trades": trades, "equity_simple": eq_s, "equity_compound": eq_c,
            "stats_simple": stats_s, "stats_compound": stats_c,
        }

    return {
        "test_year": test_year,
        "n_train": int(train_mask.sum()),
        "n_test": int(test_mask.sum()),
        "accuracy": float(acc),
        "macro_f1": float(f1),
        "sim_results": sim_results,
        "feature_importance": pd.Series(
            model.feature_importances_, index=df_X.columns
        ),
        "model": model,
    }


# ============================================================
# 3. 데이터 로딩
# ============================================================

def load_raw_ohlcv(ohlcv_dir: Path, tickers: list) -> dict:
    """슬롯 시뮬용 원본 OHLCV 로드"""
    raw_data = {}
    for t in tickers:
        path = ohlcv_dir / f"{t}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        df.columns = [c.lower() for c in df.columns]
        df = df.rename(columns={"dt": "date"})
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
        raw_data[t] = df
    return raw_data


# ============================================================
# 4. 메인
# ============================================================

def main():
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--data_dir", type=str, required=True,
                   help="v3 X.parquet, df_full.parquet 폴더 (output_v3)")
    p.add_argument("--ohlcv_dir", type=str, required=True,
                   help="원본 OHLCV parquet 폴더 (슬롯 시뮬용)")
    p.add_argument("--output_dir", type=str, default="./wf_v2_results")
    p.add_argument("--train_start", type=str, default="2008-01-01")
    p.add_argument("--test_years", type=str,
                   default="2018,2019,2020,2021,2022,2023,2024,2025,2026")
    p.add_argument("--topk_k", type=int, default=5)
    p.add_argument("--topk_horizon", type=int, default=30)
    p.add_argument("--tp_pct", type=float, default=0.15)
    p.add_argument("--sl_pct", type=float, default=0.035)
    p.add_argument("--initial_capital", type=float, default=10_000_000)
    args = p.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    test_years = [int(y) for y in args.test_years.split(",")]

    cfg = {
        "train_start": args.train_start,
        "test_years": test_years,
        "n_folds": len(test_years),
        "topk_k": args.topk_k,
        "topk_horizon": args.topk_horizon,
        "topk_tp_pct": args.tp_pct,
        "topk_sl_pct": args.sl_pct,
        "initial_capital": args.initial_capital,
        "xgb_params": {
            "n_estimators": 500,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "objective": "multi:softprob",
            "tree_method": "hist",
            "random_state": 42,
            "n_jobs": -1,
            "eval_metric": "mlogloss",
            "early_stopping_rounds": 30,
        },
    }

    t_start = time.time()

    # --- 데이터 로드 ---
    print("=" * 70)
    print("데이터 로드")
    print("=" * 70)
    data_dir = Path(args.data_dir)
    df_full = pd.read_parquet(data_dir / "df_full.parquet")
    df_full["date"] = pd.to_datetime(df_full["date"])

    # label_3class 필수
    if "label_3class" not in df_full.columns:
        raise ValueError("df_full.parquet에 'label_3class' 컬럼이 필요합니다.")

    print(f"  df_full: {df_full.shape}")
    print(f"  날짜: {df_full['date'].min().date()} ~ {df_full['date'].max().date()}")
    print(f"  종목: {df_full['ticker'].nunique()}개")

    # 라벨 분포
    print("\n라벨 분포:")
    dist = df_full["label_3class"].value_counts(dropna=False).sort_index()
    label_names = {0.0: "down(-3.5%)", 1.0: "flat(만기)", 2.0: "up(+15%)"}
    for k, v in dist.items():
        name = label_names.get(k, "NaN")
        print(f"  {name:20s}: {v:>10,} ({v/len(df_full)*100:>5.2f}%)")

    # 미래 정보 없는 행 제외
    df_full = df_full.dropna(subset=["label_3class"]).copy()
    df_full["label_3class"] = df_full["label_3class"].astype(int)

    # 피처 컬럼 추출 (제외 컬럼 정의)
    exclude = {
        "date", "ticker", "label_3class", "label_binary",
        "days_to_event", "realized_ret",
        "open", "high", "low", "close", "volume", "trade_value",
        "turnover_rt", "chg_sig", "chg", "tradeable",
        "shares_est", "mktcap_est",
        "trade_value_ma20", "turnover_rt_ma20",
        "stk_nm", "market", "sector",
        "year", "month", "_year",
    }
    feature_cols = [
        c for c in df_full.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(df_full[c])
    ]
    print(f"\n피처 수: {len(feature_cols)}")

    df_X = df_full[feature_cols].replace([np.inf, -np.inf], np.nan)
    y_3class = df_full["label_3class"]
    meta = df_full[["date", "ticker"]].reset_index(drop=True)
    df_X = df_X.reset_index(drop=True)
    y_3class = y_3class.reset_index(drop=True)

    # 원본 OHLCV 로드 (슬롯 시뮬용)
    print(f"\n원본 OHLCV 로드 중...")
    tickers = df_full["ticker"].unique().tolist()
    raw_data = load_raw_ohlcv(Path(args.ohlcv_dir), tickers)
    print(f"  {len(raw_data)}/{len(tickers)}개 종목 로드 완료")

    # --- 9 fold 실행 ---
    print("\n" + "=" * 70)
    print("Walk-forward 학습 + 슬롯 시뮬")
    print("=" * 70)

    fold_records = []
    feature_importance_sum = pd.Series(0.0, index=feature_cols)
    n_fi = 0
    combined_equity_simple = []
    combined_equity_compound = []
    running_cap_s = cfg["initial_capital"]
    running_cap_c = cfg["initial_capital"]

    for fold_idx, test_year in enumerate(test_years):
        t_fold = time.time()
        result = run_one_fold(
            df_X, y_3class, meta, raw_data, test_year, fold_idx, cfg
        )
        if result is None:
            print(f"  [fold {fold_idx+1}] test={test_year}: SKIPPED")
            continue

        top_s = result["sim_results"]["top"]["stats_simple"]
        top_c = result["sim_results"]["top"]["stats_compound"]
        rand_s = result["sim_results"]["random"]["stats_simple"]

        fold_records.append({
            "test_year": test_year,
            "n_train": result["n_train"],
            "n_test": result["n_test"],
            "accuracy": result["accuracy"],
            "macro_f1": result["macro_f1"],
            "top_n_trades": top_s["n_trades"],
            "top_win_rate": top_s["win_rate"],
            "top_cum_ret_simple": top_s["cum_return"],
            "top_sharpe_simple": top_s["sharpe"],
            "top_mdd_simple": top_s["mdd"],
            "top_cum_ret_compound": top_c["cum_return"],
            "top_sharpe_compound": top_c["sharpe"],
            "top_mdd_compound": top_c["mdd"],
            "random_sharpe_simple": rand_s["sharpe"],
            "random_cum_ret_simple": rand_s["cum_return"],
            "fit_time": time.time() - t_fold,
        })

        print(f"    n_trades={top_s['n_trades']:>4}  "
              f"win={top_s['win_rate']:.3f}  "
              f"cum_ret(s)={top_s['cum_return']*100:+.2f}%  "
              f"sharpe(s)={top_s['sharpe']:+.3f}  "
              f"mdd(s)={top_s['mdd']*100:+.2f}%  "
              f"vs rand={rand_s['cum_return']*100:+.2f}%  "
              f"({result['fit_time'] if 'fit_time' in result else time.time()-t_fold:.0f}s)")

        feature_importance_sum += result["feature_importance"]
        n_fi += 1

        # 자본 곡선 누적 (단리, 복리)
        eq_s = result["sim_results"]["top"]["equity_simple"]
        eq_c = result["sim_results"]["top"]["equity_compound"]
        if len(eq_s) > 0:
            relative = eq_s / cfg["initial_capital"]
            scaled = running_cap_s * relative
            combined_equity_simple.append(scaled)
            running_cap_s = scaled.iloc[-1]
        if len(eq_c) > 0:
            relative = eq_c / cfg["initial_capital"]
            scaled = running_cap_c * relative
            combined_equity_compound.append(scaled)
            running_cap_c = scaled.iloc[-1]

    # --- 결과 요약 ---
    print("\n" + "=" * 70)
    print("FOLD 요약")
    print("=" * 70)

    fold_df = pd.DataFrame(fold_records)
    fold_df.to_csv(output_dir / "fold_results.csv", index=False)

    print(f"\n{'Year':<6} {'sharpe(s)':>10} {'cum_ret(s)':>11} "
          f"{'cum_ret(c)':>11} {'win':>7} {'n_tr':>6} {'rand_cum':>10}")
    print("─" * 70)
    for _, row in fold_df.iterrows():
        print(f"{int(row['test_year']):<6} "
              f"{row['top_sharpe_simple']:>+10.3f} "
              f"{row['top_cum_ret_simple']*100:>+10.2f}% "
              f"{row['top_cum_ret_compound']*100:>+10.2f}% "
              f"{row['top_win_rate']:>7.3f} "
              f"{row['top_n_trades']:>6} "
              f"{row['random_cum_ret_simple']*100:>+9.2f}%")

    print(f"\n[단리]")
    print(f"  mean Sharpe   : {fold_df['top_sharpe_simple'].mean():+.3f}  "
          f"median: {fold_df['top_sharpe_simple'].median():+.3f}")
    print(f"  mean cum_ret  : {fold_df['top_cum_ret_simple'].mean()*100:+.2f}%/yr")
    pos = (fold_df["top_cum_ret_simple"] > 0).sum()
    print(f"  positive years: {pos}/{len(fold_df)} ({pos/len(fold_df)*100:.0f}%)")

    print(f"\n[복리]")
    print(f"  mean Sharpe   : {fold_df['top_sharpe_compound'].mean():+.3f}")
    print(f"  mean cum_ret  : {fold_df['top_cum_ret_compound'].mean()*100:+.2f}%/yr")

    # 전체 기간 자본 곡선
    if combined_equity_simple:
        combined_s = pd.concat(combined_equity_simple).sort_index()
        combined_s = combined_s[~combined_s.index.duplicated(keep="last")]
        combined_s.to_csv(output_dir / "equity_simple.csv")

        cum_s = combined_s.iloc[-1] / cfg["initial_capital"] - 1
        ret_s = combined_s.pct_change().dropna()
        sh_s = ret_s.mean() / ret_s.std() * np.sqrt(252) if ret_s.std() > 0 else 0
        mdd_s = ((combined_s - combined_s.cummax()) / combined_s.cummax()).min()
        print(f"\n[전체 기간 단리]")
        print(f"  최종 자본: {combined_s.iloc[-1]:,.0f}원 (시작 {cfg['initial_capital']:,.0f}원)")
        print(f"  누적 수익: {cum_s*100:+.2f}%")
        print(f"  Sharpe: {sh_s:+.3f}  MDD: {mdd_s*100:+.2f}%")

    if combined_equity_compound:
        combined_c = pd.concat(combined_equity_compound).sort_index()
        combined_c = combined_c[~combined_c.index.duplicated(keep="last")]
        combined_c.to_csv(output_dir / "equity_compound.csv")

        cum_c = combined_c.iloc[-1] / cfg["initial_capital"] - 1
        ret_c = combined_c.pct_change().dropna()
        sh_c = ret_c.mean() / ret_c.std() * np.sqrt(252) if ret_c.std() > 0 else 0
        mdd_c = ((combined_c - combined_c.cummax()) / combined_c.cummax()).min()
        print(f"\n[전체 기간 복리]")
        print(f"  최종 자본: {combined_c.iloc[-1]:,.0f}원")
        print(f"  누적 수익: {cum_c*100:+.2f}%")
        print(f"  Sharpe: {sh_c:+.3f}  MDD: {mdd_c*100:+.2f}%")

    # Feature importance
    if n_fi > 0:
        fi = (feature_importance_sum / n_fi).sort_values(ascending=False)
        fi.to_csv(output_dir / "feature_importance.csv", header=["importance"])
        print(f"\nTop 20 features:")
        print(fi.head(20).round(4).to_string())

    # 요약 JSON
    summary = {
        "n_folds": len(fold_records),
        "mean_sharpe_simple": float(fold_df["top_sharpe_simple"].mean()),
        "mean_cum_ret_simple": float(fold_df["top_cum_ret_simple"].mean()),
        "mean_sharpe_compound": float(fold_df["top_sharpe_compound"].mean()),
        "mean_cum_ret_compound": float(fold_df["top_cum_ret_compound"].mean()),
        "positive_years": int(pos),
        "total_fold_time": float(fold_df["fit_time"].sum()),
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n총 실행 시간: {time.time()-t_start:.1f}s")
    print(f"결과 저장: {output_dir}")


if __name__ == "__main__":
    main()
