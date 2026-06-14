"""
topk_analysis.py
────────────────
"prob 상위 X% 종목만 골라내면 익절율이 평균보다 높은가?"를 9 fold csv 로 확인.

AUROC 0.53 이 "확률 순서가 약간 의미 있음"이라는 통계적 의미지만,
실제로 상위만 골랐을 때 익절율이 얼마나 오르는지는 별개라 직접 계산해야 함.

사용법:
    python topk_analysis.py             # pattern (베이스라인) 9개
    python topk_analysis.py pattern_yt12 # 유튜버 9개
"""

import sys
from pathlib import Path
import pandas as pd

TAG = sys.argv[1] if len(sys.argv) > 1 else "pattern"
META_DIR = Path("data/processed/meta")
# 상위 X% 컷오프들 (1%부터 50%까지)
TOP_PCTS = [1, 5, 10, 20, 50]


def topk_for_year(df: pd.DataFrame, year: int):
    """한 해 csv에서 상위 X% 익절율 계산."""
    base_rate = df["label_binary"].mean()  # 그 해 전체 익절율
    df_sorted = df.sort_values("prob_익절", ascending=False).reset_index(drop=True)
    n = len(df_sorted)

    row = {"year": year, "전체_익절율": base_rate, "N": n}
    for pct in TOP_PCTS:
        k = max(1, int(n * pct / 100))
        top_k_rate = df_sorted.iloc[:k]["label_binary"].mean()
        # 평균 대비 몇 배인지
        lift = top_k_rate / base_rate if base_rate > 0 else float("nan")
        row[f"top{pct}%_익절율"] = top_k_rate
        row[f"top{pct}%_lift"] = lift
    return row


def main():
    files = sorted(META_DIR.glob(f"predictions_test_{TAG}_ty*.csv"))
    if not files:
        print(f"❌ {META_DIR}/predictions_test_{TAG}_ty*.csv 없음")
        sys.exit(1)

    print(f"\n[Top-K 분석] 태그={TAG}, 파일 {len(files)}개")
    print(f"질문: prob 상위 X% 종목의 익절율이 전체 평균보다 높은가?\n")

    rows = []
    for f in files:
        year = int(f.stem.split("_ty")[-1])
        df = pd.read_csv(f)
        rows.append(topk_for_year(df, year))

    res = pd.DataFrame(rows).sort_values("year").reset_index(drop=True)

    # ── 출력 1: 연도별 익절율 ─────────────────────────────
    print("=" * 75)
    print("연도별 — 상위 X% 익절율")
    print("=" * 75)
    cols = ["year", "전체_익절율"] + [f"top{p}%_익절율" for p in TOP_PCTS]
    disp = res[cols].copy()
    for c in disp.columns:
        if c not in ("year",):
            disp[c] = (disp[c] * 100).round(1).astype(str) + "%"
    print(disp.to_string(index=False))

    # ── 출력 2: lift (전체 대비 몇 배) ───────────────────
    print("\n" + "=" * 75)
    print("연도별 — Lift (상위 X%의 익절율 ÷ 전체 익절율)")
    print("  1.0 = 무작위와 동일  /  1.5 = 평균보다 1.5배 잘 맞춤")
    print("=" * 75)
    cols = ["year"] + [f"top{p}%_lift" for p in TOP_PCTS]
    disp = res[cols].copy()
    for c in disp.columns:
        if c != "year":
            disp[c] = disp[c].round(2)
    print(disp.to_string(index=False))

    # ── 출력 3: 9 fold 평균 lift ──────────────────────────
    print("\n" + "=" * 75)
    print(f"9 fold 평균 Lift — {TAG}")
    print("=" * 75)
    for pct in TOP_PCTS:
        mean_lift = res[f"top{pct}%_lift"].mean()
        std_lift = res[f"top{pct}%_lift"].std()
        mean_rate = res[f"top{pct}%_익절율"].mean()
        base_mean = res["전체_익절율"].mean()
        verdict = "✓ 의미 있음" if mean_lift > 1.10 else ("⚠️ 미미함" if mean_lift > 1.0 else "❌ 무작위 이하")
        print(f"  top {pct:>2}%: 익절율 {mean_rate*100:5.1f}% (전체 {base_mean*100:.1f}%) | "
              f"lift {mean_lift:.2f}±{std_lift:.2f}  {verdict}")

    # 저장
    out = META_DIR / f"topk_analysis_{TAG}.csv"
    res.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()