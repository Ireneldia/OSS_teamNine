"""
main.py
───────
파이프라인 진입점.

사용법:
    python main.py 2d                  # 단일 분할 학습→평가 (config.FIRST_TEST_YEAR 사용)
    python main.py wf 2020 2021 2022   # walk-forward: 각 연도를 test 시작점으로 반복
    python main.py wf                  # walk-forward: 기본 연도 세트 사용

walk-forward:
  지정한 각 연도(first_test_year)에 대해 학습+평가를 반복하고,
  연도별 AUROC/AUPRC/Acc 를 모아 표로 요약 → walk_forward_summary_{태그}.csv 저장.
  각 연도 모델/예측/통계 파일은 _ty{연도} 태그로 분리 저장됨.

※ 윈도우에서 멀티프로세싱(num_workers>0) 사용 시 이 가드(if __name__) 필수.
"""

import sys
import pandas as pd

from config import EXPERIMENT_TAG, META_DIR


# walk-forward 기본 연도 세트 (test 시작 연도) — 팀(LSTM/XGBoost)과 동일하게 2018~2026.
# ※ 2026 은 데이터가 4월까지뿐이라 test 가 1~4월만 (친구도 동일하게 부분 연도 fold).
DEFAULT_WF_YEARS = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]


def run_single(first_test_year=None):
    from train_2d import run_train_2d
    from evaluate import run_eval
    # 단일 모드: test = 그 해 ~ 끝 (예전 동작 유지)
    model, test_loader, device, test_meta, _ = run_train_2d(
        first_test_year=first_test_year, test_to_end=True)
    return run_eval(model, test_loader, device, test_meta_df=test_meta,
                    first_test_year=first_test_year)


def run_walk_forward(years):
    import gc
    import torch
    from train_2d import run_train_2d
    from evaluate import run_eval

    rows = []
    for yr in years:
        print("\n" + "=" * 70)
        print(f"  [Walk-Forward] FIRST_TEST_YEAR = {yr}  (test = {yr}년 1년, 친구 LSTM 과 동일)")
        print("=" * 70)
        model = test_loader = test_meta = None
        try:
            # walk-forward: test = 그 해 1년만 → 친구 LSTM fold 와 정확히 일치
            model, test_loader, device, test_meta, _ = run_train_2d(
                first_test_year=yr, test_to_end=False)
            if test_meta is None or len(test_meta) == 0:
                print(f"  ⚠️ {yr}: test 비어있음 — 건너뜀 (데이터 범위 확인)")
                continue
            m = run_eval(model, test_loader, device, test_meta_df=test_meta,
                         first_test_year=yr)
            m = dict(m); m["first_test_year"] = yr
            rows.append(m)
        except Exception as e:
            print(f"  ⚠️ {yr}: fold 실패 — 건너뜀 ({e})")
            continue
        finally:
            # ★ fold 끝날 때마다 메모리 강제 회수 (누적 방지 → 멈춤 방지)
            del model, test_loader, test_meta
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"  [메모리 정리 완료] {yr} fold")

    if not rows:
        print("\n완료된 fold 가 없습니다. 연도/데이터 범위를 확인하세요.")
        return None

    # 집계 표
    df = pd.DataFrame(rows)[["first_test_year", "accuracy", "auroc", "auprc",
                             "precision", "recall", "f1"]]
    print("\n" + "=" * 70)
    print(f"  Walk-Forward 요약 — {EXPERIMENT_TAG}")
    print("=" * 70)
    print(df.to_string(index=False))
    print("\n  [평균 ± 표준편차]")
    for col in ["accuracy", "auroc", "auprc"]:
        print(f"    {col:10}: {df[col].mean():.4f} ± {df[col].std():.4f}")

    out = META_DIR / f"walk_forward_summary_{EXPERIMENT_TAG}.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n  요약 저장: {out}")
    return df


def main():
    args = sys.argv[1:]
    mode = args[0] if args else "2d"

    if mode == "2d":
        run_single()
    elif mode == "wf":
        years = [int(a) for a in args[1:]] if len(args) > 1 else DEFAULT_WF_YEARS
        print(f"Walk-Forward 연도: {years}")
        run_walk_forward(years)
    else:
        print(f"알 수 없는 모드: {mode}")
        print("사용: python main.py 2d  |  python main.py wf [연도...]")
        sys.exit(1)


if __name__ == "__main__":
    main()