"""
evaluate.py
───────────
학습된 2D-CNN 모델 평가 + 팀 앙상블용 출력 생성.

[변경] 출력 스키마를 팀 LSTM의 test_predictions 와 1:1로 통일:
       date, ticker, prob_익절, label_binary
       → 앙상블 담당이 세 모델 결과를 (date, ticker) 기준으로 그대로 merge 가능.

[부가컬럼(realized_ret, hit_offset) 처리]
  앙상블(선형회귀)에는 prob + label 만 필요하므로 출력 CSV에서는 제외함.
  (내부 Triple Barrier 분석에는 여전히 meta_df 안에서 사용 → 산출물만 슬림하게 유지)

[출력 경로] config.META_DIR / "predictions_test.csv"
            = data/processed/meta/predictions_test.csv

[main.py 호환]
    from evaluate import run_eval
    run_eval(model, test_loader, device, test_meta_df=test_meta)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report,
)

from config import META_DIR, CNN2D_MODEL_PATH, OUTPUT_COLUMNS, NUM_CLASSES, FEATURE_COLUMNS, EXPERIMENT_TAG


# ═══════════════════════════════════════════════════════════════
# 1. 추론
# ═══════════════════════════════════════════════════════════════
@torch.no_grad()
def predict(model, loader, device):
    """모델 → 양성(익절) 확률 (softmax 적용)."""
    model.eval()
    all_probs = []
    all_labels = []
    for x, feat, y in loader:
        x = x.to(device)
        feat = feat.to(device)
        logits = model(x, feat)
        if logits.shape[-1] == 2:
            probs = F.softmax(logits, dim=-1)[:, 1]
        else:
            probs = torch.sigmoid(logits.squeeze(-1))
        all_probs.append(probs.cpu().numpy())
        all_labels.append(y.numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)


# ═══════════════════════════════════════════════════════════════
# 2. 팀 앙상블 출력 작성 (LSTM 스키마와 동일)
# ═══════════════════════════════════════════════════════════════
def save_ensemble_output(meta_df: pd.DataFrame, pred_probs: np.ndarray,
                         out_path: Path):
    """
    meta_df + pred_probs → 팀 앙상블 형식 CSV.

    ───────────────────────────────────────────────────────────────
    [앙상블 담당에게 — 읽어주세요]
      이 파일은 LSTM 의 test_predictions 와 동일한 4개 컬럼만 가집니다:
          date          : 신호일 (datetime)
          ticker        : 6자리 종목코드 (str, zero-padded)
          prob_익절      : CNN 이 낸 익절 확률 (0~1)
          label_binary  : 실제 익절 여부 (1=익절, 0=손절/미도달) — LSTM 라벨과 동일 정의
      merge 키: [date, ticker].  여러 모델 파일을 합칠 때 prob_익절 컬럼이 충돌하면
      suffix(예: prob_익절_cnn)로 구분해 주세요.
      ※ realized_ret / hit_offset 같은 부가컬럼은 앙상블에 불필요하여 일부러 뺐습니다.
    ───────────────────────────────────────────────────────────────
    """
    out = pd.DataFrame({
        "date": pd.to_datetime(meta_df["dt"]),
        "ticker": meta_df["stk_cd"].astype(str).str.zfill(6),
        "prob_익절": pred_probs.astype(float),
        "label_binary": meta_df["label_bin"].astype(int),
    })
    out = out[OUTPUT_COLUMNS]  # config 의 컬럼 순서로 고정
    # utf-8-sig: 윈도우 엑셀에서 한글(prob_익절) 안 깨지게 BOM 포함
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n[팀 앙상블 출력 저장] {out_path}")
    print(f"  rows: {len(out):,}")
    print(f"  컬럼: {list(out.columns)}")
    for c in out.columns:
        print(f"    {c}: {out[c].dtype}")
    return out


# ═══════════════════════════════════════════════════════════════
# 3. 분류 평가
# ═══════════════════════════════════════════════════════════════
def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray,
                           threshold: float = 0.5):
    """이진 분류 평가."""
    y_pred = (y_prob >= threshold).astype(int)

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

    print(f"\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"  분류 평가 (threshold={threshold})")
    print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"  Accuracy:  {acc*100:.2f}%")
    print(f"  Precision: {prec*100:.2f}%")
    print(f"  Recall:    {rec*100:.2f}%")
    print(f"  F1:        {f1*100:.2f}%")
    print(f"  AUROC:     {auroc:.4f}")
    print(f"  AUPRC:     {auprc:.4f}")

    print(f"\n  [Confusion Matrix]")
    cm = confusion_matrix(y_true, y_pred)
    print(f"                예측 0    예측 1")
    print(f"  실제 0   {cm[0,0]:>8}   {cm[0,1]:>8}")
    print(f"  실제 1   {cm[1,0]:>8}   {cm[1,1]:>8}")

    print(f"\n  [Classification Report]")
    print(classification_report(y_true, y_pred,
                                target_names=["손절/미도달 (0)", "익절 (1)"],
                                digits=3, zero_division=0))

    return {
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
        "auroc": auroc, "auprc": auprc,
    }


# ═══════════════════════════════════════════════════════════════
# 4. 부가 분석 (내부용 — meta_df 의 realized_ret/hit_offset 사용)
# ═══════════════════════════════════════════════════════════════
def extra_analysis(meta_test: pd.DataFrame, pred_probs: np.ndarray,
                   top_k_per_day: int = 5):
    """
    매일 상위 K개 종목 매수 전략 시뮬레이션 (내부 참고용).

    ※ 주의: realized_ret/hit_offset 은 이제 팀 라벨(B_return/B_holding_days,
       Chandelier 트레일링)에서 옵니다. 보유기간이 가변이라 '만기' 구분 로직은
       팀 정의 기준 근사치입니다. 앙상블 결과와는 무관한 참고 지표입니다.
    """
    if "realized_ret" not in meta_test.columns:
        return pd.DataFrame()

    df = meta_test.copy()
    df["pred_prob"] = pred_probs
    df["dt"] = pd.to_datetime(df["dt"])

    print(f"\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"  부가 분석 (내부 참고용)")
    print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    tp_mask = df["label_bin"] == 1
    print(f"\n  [라벨 분포]  익절(1): {tp_mask.sum():,} ({tp_mask.mean()*100:.1f}%) | "
          f"손절/미도달(0): {(~tp_mask).sum():,}")
    print(f"\n  [Realized return]")
    print(f"    평균: {df['realized_ret'].mean():.4f}  중앙: {df['realized_ret'].median():.4f}")

    daily_results = []
    for dt, group in df.groupby("dt"):
        if len(group) < top_k_per_day:
            continue
        top_k = group.nlargest(top_k_per_day, "pred_prob")
        daily_results.append({
            "dt": dt,
            "avg_pred_prob": top_k["pred_prob"].mean(),
            "tp_hit_rate": (top_k["label_bin"] == 1).mean(),
            "avg_realized_ret": top_k["realized_ret"].mean(),
        })
    if daily_results:
        sim = pd.DataFrame(daily_results)
        print(f"\n  [매일 Top-{top_k_per_day} 매수 시뮬]")
        print(f"    거래일 수: {len(sim)}  평균 익절율: {sim['tp_hit_rate'].mean()*100:.1f}%")
        return sim
    return pd.DataFrame()


# ═══════════════════════════════════════════════════════════════
# 5. 차트 패턴별 사후 분석
# ═══════════════════════════════════════════════════════════════
def pattern_analysis(meta_test: pd.DataFrame, pred_probs: np.ndarray):
    """차트 패턴별 정확도 / AUROC (사후 분석)."""
    if "pattern" not in meta_test.columns:
        return
    df = meta_test.copy()
    df["pred_prob"] = pred_probs
    df["pred"] = (pred_probs >= 0.5).astype(int)

    print(f"\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"  차트 패턴별 사후 분석")
    print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"  {'패턴':<32} {'N':>7} {'Acc(%)':>8} {'익절율(%)':>9} {'AUROC':>7}")
    for pattern, g in df.groupby("pattern"):
        n = len(g)
        if n < 10:
            continue
        acc = (g["pred"] == g["label_bin"]).mean()
        tp_rate = g["label_bin"].mean()
        try:
            auroc = roc_auc_score(g["label_bin"], g["pred_prob"]) \
                    if g["label_bin"].nunique() > 1 else float("nan")
        except ValueError:
            auroc = float("nan")
        print(f"  {pattern:<32} {n:>7,} {acc*100:>7.1f}  {tp_rate*100:>8.1f}  {auroc:>7.3f}")


# ═══════════════════════════════════════════════════════════════
# 6. 메인 평가 함수 (main.py에서 호출)
# ═══════════════════════════════════════════════════════════════
def run_eval(model, test_loader, device, test_meta_df: pd.DataFrame = None,
             first_test_year: int = None):
    """main.py에서 호출하는 통합 평가 함수.

    first_test_year: walk-forward 시 예측 CSV 파일명에 연도 태그를 붙이기 위함.
    반환: metrics dict (walk-forward 집계용)
    """
    print(f"[디바이스] {device}")

    # 1. 추론
    print(f"\n[추론] test set")
    pred_probs, y_true = predict(model, test_loader, device)
    print(f"  완료: {len(pred_probs):,}개")

    # 2. 팀 앙상블 출력 CSV (실험별 + walk-forward 연도별로 파일명 분리)
    if test_meta_df is not None:
        if first_test_year is None:
            out_csv = META_DIR / f"predictions_test_{EXPERIMENT_TAG}.csv"
        else:
            out_csv = META_DIR / f"predictions_test_{EXPERIMENT_TAG}_ty{first_test_year}.csv"
        save_ensemble_output(test_meta_df, pred_probs, out_csv)

    # 3. 분류 평가
    metrics = classification_metrics(y_true, pred_probs, threshold=0.5)

    # 4. 부가 분석 (내부 참고용)
    if test_meta_df is not None:
        extra_analysis(test_meta_df, pred_probs, top_k_per_day=5)
        pattern_analysis(test_meta_df, pred_probs)

    return metrics


# ═══════════════════════════════════════════════════════════════
# 7. 독립 실행용 (이미 학습된 모델로 평가만)
# ═══════════════════════════════════════════════════════════════
def main():
    """독립 실행: 저장된 모델 불러와 평가."""
    from src.chart_data_loader import make_loaders
    from src.models.cnn2d_module import StockCNN2D

    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available()
                          else "cpu")

    (_, _, test_loader), (_, _, test_meta) = make_loaders(
        batch_size=64, num_workers=2
    )

    if not CNN2D_MODEL_PATH.exists():
        raise FileNotFoundError(f"모델 파일 없음: {CNN2D_MODEL_PATH}\n먼저 학습 실행.")
    model = StockCNN2D(num_classes=NUM_CLASSES, n_extra_features=len(FEATURE_COLUMNS),
                       freeze_backbone=False)
    model.load_state_dict(torch.load(CNN2D_MODEL_PATH, map_location=device))
    model = model.to(device)
    print(f"[모델 로드] {CNN2D_MODEL_PATH}")

    run_eval(model, test_loader, device, test_meta_df=test_meta)


if __name__ == "__main__":
    main()