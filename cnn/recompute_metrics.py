"""
recompute_metrics.py
────────────────────
이미 저장된 walk-forward 예측 CSV 9개에서 평가 지표를 재계산.

학습 중에만 찍히는 항목(Phase1/2 Train·Val Loss·Acc, Early Stopping)은
CSV에 없어서 재현 불가 — 그건 다음 실행 때 `python main.py wf > log.txt 2>&1`로
터미널 출력을 파일로 저장해야 함.

CSV에서 재계산 가능한 것 (evaluate.py 가 찍던 것):
  - Accuracy / Precision / Recall / F1 / AUROC / AUPRC
  - Confusion Matrix
  - 9 fold 평균 ± 표준편차 요약

사용법:
    python recompute_metrics.py                    # pattern (베이스라인) 9개
    python recompute_metrics.py pattern_yt12       # 유튜버 9개
    python recompute_metrics.py pattern > eval_pattern.txt    # 파일 저장
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
)

# ── 설정 ────────────────────────────────────────────────────
TAG = sys.argv[1] if len(sys.argv) > 1 else "pattern"
META_DIR = Path("data/processed/meta")
THRESHOLD = 0.5
# ────────────────────────────────────────────────────────────


def evaluate_fold(csv_path: Path, year: int):
    """한 fold csv → 지표 dict + 콘솔 출력."""
    df = pd.read_csv(csv_path)
    y_true = df["label_binary"].to_numpy()
    y_prob = df["prob_익절"].to_numpy()
    y_pred = (y_prob >= THRESHOLD).astype(int)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        auroc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auroc = float("nan")
    try:
        auprc = average_precision_score(y_true, y_prob)
    except ValueError:
        auprc = float("nan")
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"  [{year}] {csv_path.name}")
    print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"  rows: {len(df):,}  익절율: {y_true.mean()*100:.1f}%  예측 prob 평균: {y_prob.mean():.3f}")
    print(f"  Accuracy:  {acc*100:.2f}%")
    print(f"  Precision: {prec*100:.2f}%")
    print(f"  Recall:    {rec*100:.2f}%")
    print(f"  F1:        {f1*100:.2f}%")
    print(f"  AUROC:     {auroc:.4f}")
    print(f"  AUPRC:     {auprc:.4f}")
    print(f"  [Confusion Matrix]")
    print(f"                예측 0    예측 1")
    print(f"  실제 0   {cm[0,0]:>8}   {cm[0,1]:>8}")
    print(f"  실제 1   {cm[1,0]:>8}   {cm[1,1]:>8}")

    return {
        "year": year, "rows": len(df),
        "익절율": y_true.mean(),
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
        "auroc": auroc, "auprc": auprc,
    }


def main():
    pattern = f"predictions_test_{TAG}_ty*.csv"
    files = sorted(META_DIR.glob(pattern))
    if not files:
        print(f"❌ {META_DIR}/{pattern} — 파일을 찾을 수 없습니다.")
        print(f"   현재 폴더에서 실행 중인지, TAG('{TAG}')가 맞는지 확인하세요.")
        sys.exit(1)

    print(f"\n[재계산] 태그={TAG}, 파일 {len(files)}개 발견")
    for f in files:
        print(f"  - {f.name}")

    rows = []
    for f in files:
        # 파일명에서 연도 추출: predictions_test_pattern_ty2018.csv → 2018
        year = int(f.stem.split("_ty")[-1])
        rows.append(evaluate_fold(f, year))

    # ── 9 fold 요약 ───────────────────────────────────────
    summary = pd.DataFrame(rows).sort_values("year").reset_index(drop=True)
    print(f"\n\n╔══════════════════════════════════════════════════════════╗")
    print(f"║   Walk-Forward 요약 — {TAG} ({len(summary)} fold)")
    print(f"╚══════════════════════════════════════════════════════════╝")
    cols = ["year", "rows", "익절율", "accuracy", "auroc", "auprc",
            "precision", "recall", "f1"]
    print(summary[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\n  [평균 ± 표준편차]")
    for col in ["accuracy", "auroc", "auprc", "precision", "recall", "f1"]:
        mean = summary[col].mean()
        std = summary[col].std()
        print(f"    {col:10}: {mean:.4f} ± {std:.4f}")

    # 요약 csv도 저장
    out = META_DIR / f"walk_forward_summary_{TAG}_recomputed.csv"
    summary.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n  요약 저장: {out}")


if __name__ == "__main__":
    main()