"""
tune_hyperparameters.py
========================

Optuna로 XGBoost 하이퍼파라미터 튜닝.

전략:
- 글로벌 best params (모든 fold에서 동일하게 사용)
- 튜닝용 fold (앞 5개) vs 검증용 fold (뒤 4개) 분리
  → 튜닝용에서 best params 찾고, 검증용에서 generalization 확인
- 평가 기준: Mean Sharpe (단리)
- 50 trials (조정 가능)

사용법:
    python tune_hyperparameters.py --data_dir ..\output_v3 --ohlcv_dir ..\data\processed\ohlcv ^
        --output_dir ..\results\tune --n_trials 50

빠른 테스트:
    python tune_hyperparameters.py ... --n_trials 10
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import optuna
from optuna.samplers import TPESampler

# train_walkforward_v2의 함수 재사용
import sys
sys.path.insert(0, str(Path(__file__).parent))
from train_walkforward_v2 import (
    simulate_topk_with_slots, trade_stats, load_raw_ohlcv,
    LABEL_UP,
)

# Optuna 로그 줄이기
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ============================================================
# 1. fold 학습 + 평가 (Optuna 콜용으로 가볍게)
# ============================================================

def evaluate_params(
    params: dict,
    df_X: pd.DataFrame,
    y_3class: pd.Series,
    meta: pd.DataFrame,
    raw_data: dict,
    fold_years: list,
    cfg: dict,
) -> dict:
    """
    주어진 params로 fold_years에 대해 학습 + 슬롯 시뮬.
    Returns dict with mean_sharpe, mean_cum_ret, fold_records.
    """
    fold_records = []

    for fold_idx, test_year in enumerate(fold_years):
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
            continue

        X_tr = df_X.loc[train_mask].values
        y_tr = y_3class.loc[train_mask].values.astype(int)
        X_va = df_X.loc[valid_mask].values
        y_va = y_3class.loc[valid_mask].values.astype(int)
        X_te = df_X.loc[test_mask].values

        n_classes = int(max(y_tr.max(), y_va.max() if len(y_va) > 0 else 0)) + 1

        model_params = dict(params)
        model_params["num_class"] = n_classes
        model_params["objective"] = "multi:softprob"
        model_params["tree_method"] = "hist"
        model_params["eval_metric"] = "mlogloss"
        model_params["random_state"] = 42
        model_params["n_jobs"] = -1

        model = xgb.XGBClassifier(**model_params)
        if len(y_va) > 0:
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        else:
            params_no_es = dict(model_params)
            params_no_es.pop("early_stopping_rounds", None)
            model = xgb.XGBClassifier(**params_no_es)
            model.fit(X_tr, y_tr, verbose=False)

        y_proba = model.predict_proba(X_te)

        test_meta = meta.loc[test_mask].reset_index(drop=True)
        p_up_col = LABEL_UP if y_proba.shape[1] > LABEL_UP else y_proba.shape[1] - 1
        pred_df = pd.DataFrame({
            "date": test_meta["date"].values,
            "ticker": test_meta["ticker"].values,
            "p_up": y_proba[:, p_up_col],
        })

        # 슬롯 시뮬 (top만)
        trades, eq_s, eq_c = simulate_topk_with_slots(
            pred_df, raw_data,
            k=cfg["topk_k"],
            horizon=cfg["topk_horizon"],
            tp_pct=cfg["topk_tp_pct"],
            sl_pct=cfg["topk_sl_pct"],
            selection_mode="top",
            initial_capital=cfg["initial_capital"],
        )
        stats_s = trade_stats(trades, eq_s, cfg["initial_capital"])

        fold_records.append({
            "test_year": test_year,
            "sharpe": stats_s["sharpe"],
            "cum_return": stats_s["cum_return"],
            "win_rate": stats_s["win_rate"],
            "n_trades": stats_s["n_trades"],
            "mdd": stats_s["mdd"],
        })

    if not fold_records:
        return {"mean_sharpe": -10, "mean_cum_ret": -1, "fold_records": []}

    df_records = pd.DataFrame(fold_records)
    return {
        "mean_sharpe": float(df_records["sharpe"].mean()),
        "mean_cum_ret": float(df_records["cum_return"].mean()),
        "median_sharpe": float(df_records["sharpe"].median()),
        "mean_mdd": float(df_records["mdd"].mean()),
        "positive_years": int((df_records["cum_return"] > 0).sum()),
        "fold_records": fold_records,
    }


# ============================================================
# 2. Optuna objective
# ============================================================

def make_objective(df_X, y_3class, meta, raw_data, tune_years, cfg):
    """Optuna objective 함수 빌더."""

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 300, 1500, step=100),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.001, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.001, 10.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "early_stopping_rounds": 30,
        }

        result = evaluate_params(
            params, df_X, y_3class, meta, raw_data, tune_years, cfg
        )

        # Sharpe 최대화
        score = result["mean_sharpe"]

        # 부가 정보 저장
        trial.set_user_attr("mean_cum_ret", result["mean_cum_ret"])
        trial.set_user_attr("median_sharpe", result["median_sharpe"])
        trial.set_user_attr("mean_mdd", result["mean_mdd"])
        trial.set_user_attr("positive_years", result["positive_years"])

        return score

    return objective


# ============================================================
# 3. 메인
# ============================================================

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--ohlcv_dir", type=str, required=True)
    p.add_argument("--output_dir", type=str, default="./tune_results")
    p.add_argument("--n_trials", type=int, default=50)
    p.add_argument("--tune_years", type=str, default="2018,2019,2020,2021,2022",
                   help="튜닝용 fold (best params 검색)")
    p.add_argument("--validate_years", type=str, default="2023,2024,2025,2026",
                   help="검증용 fold (best params 일반화 확인)")
    p.add_argument("--train_start", type=str, default="2008-01-01")
    p.add_argument("--topk_k", type=int, default=5)
    p.add_argument("--topk_horizon", type=int, default=30)
    p.add_argument("--tp_pct", type=float, default=0.15)
    p.add_argument("--sl_pct", type=float, default=0.035)
    p.add_argument("--initial_capital", type=float, default=10_000_000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tune_years = [int(y) for y in args.tune_years.split(",")]
    validate_years = [int(y) for y in args.validate_years.split(",")]

    cfg = {
        "train_start": args.train_start,
        "topk_k": args.topk_k,
        "topk_horizon": args.topk_horizon,
        "topk_tp_pct": args.tp_pct,
        "topk_sl_pct": args.sl_pct,
        "initial_capital": args.initial_capital,
    }

    t_start = time.time()

    # --- 데이터 로드 ---
    print("=" * 70)
    print("데이터 로드")
    print("=" * 70)
    data_dir = Path(args.data_dir)
    df_full = pd.read_parquet(data_dir / "df_full.parquet")
    df_full["date"] = pd.to_datetime(df_full["date"])

    if "label_3class" not in df_full.columns:
        raise ValueError("df_full.parquet에 'label_3class' 컬럼 필요")

    df_full = df_full.dropna(subset=["label_3class"]).copy()
    df_full["label_3class"] = df_full["label_3class"].astype(int)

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

    df_X = df_full[feature_cols].replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    y_3class = df_full["label_3class"].reset_index(drop=True)
    meta = df_full[["date", "ticker"]].reset_index(drop=True)

    print(f"  shape: {df_full.shape}")
    print(f"  피처 수: {len(feature_cols)}")
    print(f"  튜닝 fold: {tune_years}")
    print(f"  검증 fold: {validate_years}")
    print(f"  Trials: {args.n_trials}")

    # 원본 OHLCV
    print("\n원본 OHLCV 로드...")
    tickers = df_full["ticker"].unique().tolist()
    raw_data = load_raw_ohlcv(Path(args.ohlcv_dir), tickers)
    print(f"  {len(raw_data)}/{len(tickers)}개 종목")

    # --- Baseline params 평가 (비교용) ---
    print("\n" + "=" * 70)
    print("Baseline 파라미터 평가 (튜닝 전 기준값)")
    print("=" * 70)

    baseline_params = {
        "max_depth": 6,
        "learning_rate": 0.05,
        "n_estimators": 500,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "gamma": 0.0,
        "early_stopping_rounds": 30,
    }

    t0 = time.time()
    baseline_tune = evaluate_params(baseline_params, df_X, y_3class, meta,
                                     raw_data, tune_years, cfg)
    print(f"  튜닝 fold ({tune_years})에서:")
    print(f"    Mean Sharpe: {baseline_tune['mean_sharpe']:+.3f}")
    print(f"    Mean cum_ret: {baseline_tune['mean_cum_ret']*100:+.2f}%")
    print(f"    Positive years: {baseline_tune['positive_years']}/{len(tune_years)}")
    print(f"    ⏱ {time.time()-t0:.1f}s")

    # --- Optuna 튜닝 ---
    print("\n" + "=" * 70)
    print(f"Optuna 튜닝 ({args.n_trials} trials)")
    print("=" * 70)
    print(f"⚠ 예상 시간: trial당 약 {time.time()-t0:.0f}s × {args.n_trials} = "
          f"{(time.time()-t0)*args.n_trials/60:.1f}분")
    print()

    sampler = TPESampler(seed=args.seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    objective = make_objective(df_X, y_3class, meta, raw_data, tune_years, cfg)

    # 진행 콜백
    def progress_callback(study, trial):
        if trial.state == optuna.trial.TrialState.COMPLETE:
            best_sh = study.best_value
            cur_sh = trial.value
            cum_ret = trial.user_attrs.get("mean_cum_ret", 0) * 100
            mdd = trial.user_attrs.get("mean_mdd", 0) * 100
            pos = trial.user_attrs.get("positive_years", 0)
            t_elapsed = time.time() - t_start
            print(f"  [trial {trial.number+1:>3}/{args.n_trials}] "
                  f"Sharpe={cur_sh:+.3f} cum={cum_ret:+.2f}% "
                  f"mdd={mdd:+.2f}% pos={pos}/{len(tune_years)} "
                  f"| best={best_sh:+.3f} | {t_elapsed:.0f}s")

    study.optimize(
        objective,
        n_trials=args.n_trials,
        callbacks=[progress_callback],
        show_progress_bar=False,
    )

    # --- 결과 ---
    print("\n" + "=" * 70)
    print("튜닝 완료 — Best params")
    print("=" * 70)

    best_params = study.best_params
    best_score = study.best_value
    print(f"\n  Best Mean Sharpe (튜닝 fold): {best_score:+.3f}")
    print(f"  Baseline Mean Sharpe       : {baseline_tune['mean_sharpe']:+.3f}")
    print(f"  개선: {(best_score - baseline_tune['mean_sharpe']):+.3f}")
    print(f"\n  Best params:")
    for k, v in best_params.items():
        if isinstance(v, float):
            print(f"    {k}: {v:.5f}")
        else:
            print(f"    {k}: {v}")

    # --- 검증 fold에서 generalization 확인 ---
    print("\n" + "=" * 70)
    print(f"검증 fold ({validate_years})에서 일반화 평가")
    print("=" * 70)

    best_params_full = dict(best_params)
    best_params_full["early_stopping_rounds"] = 30

    val_baseline = evaluate_params(baseline_params, df_X, y_3class, meta,
                                    raw_data, validate_years, cfg)
    val_best = evaluate_params(best_params_full, df_X, y_3class, meta,
                                raw_data, validate_years, cfg)

    print(f"\n  검증 fold ({validate_years}):")
    print(f"    Baseline: Sharpe={val_baseline['mean_sharpe']:+.3f}  "
          f"cum={val_baseline['mean_cum_ret']*100:+.2f}%  "
          f"pos={val_baseline['positive_years']}/{len(validate_years)}")
    print(f"    Best    : Sharpe={val_best['mean_sharpe']:+.3f}  "
          f"cum={val_best['mean_cum_ret']*100:+.2f}%  "
          f"pos={val_best['positive_years']}/{len(validate_years)}")

    # --- 결과 저장 ---
    print("\n결과 저장 중...")

    # study trial 로그
    trials_df = study.trials_dataframe()
    trials_df.to_csv(output_dir / "optuna_trials.csv", index=False)

    # best params
    with open(output_dir / "best_params.json", "w", encoding="utf-8") as f:
        json.dump({
            "best_params": best_params,
            "best_score_tune_fold": float(best_score),
            "baseline_score_tune_fold": float(baseline_tune["mean_sharpe"]),
            "val_baseline": {k: v for k, v in val_baseline.items() if k != "fold_records"},
            "val_best": {k: v for k, v in val_best.items() if k != "fold_records"},
            "tune_years": tune_years,
            "validate_years": validate_years,
            "n_trials": args.n_trials,
        }, f, ensure_ascii=False, indent=2)

    # fold별 상세
    pd.DataFrame(val_baseline["fold_records"]).to_csv(
        output_dir / "val_baseline_folds.csv", index=False)
    pd.DataFrame(val_best["fold_records"]).to_csv(
        output_dir / "val_best_folds.csv", index=False)

    print(f"\n저장 위치: {output_dir}")
    print(f"  - optuna_trials.csv (모든 trial 결과)")
    print(f"  - best_params.json (적용할 최적 파라미터)")
    print(f"  - val_baseline_folds.csv / val_best_folds.csv (검증 fold 상세)")

    # --- 최종 권장 명령 ---
    print("\n" + "=" * 70)
    print("다음 단계: 찾은 best params로 전체 9 fold 재학습")
    print("=" * 70)
    print("\n  best_params.json의 값을 train_walkforward_v2.py의 xgb_params에 반영하거나,")
    print("  --best_params_file 옵션 추가해서 자동 적용 가능 (다음 작업).")

    print(f"\n총 실행 시간: {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
