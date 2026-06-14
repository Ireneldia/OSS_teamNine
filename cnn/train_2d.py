"""
train_2d.py
───────────
2-D CNN(ResNet) 학습 스크립트 — late-fusion 버전.

입력: 캔들 이미지 (+ config.FEATURE_COLUMNS 부가 피처).
  - USE_PATTERN_FEATURES=False → 이미지만(베이스라인)
  - USE_PATTERN_FEATURES=True  → 이미지 + 패턴 플래그
라벨: label_bin (0=손절/미도달, 1=익절) — 팀 LSTM 라벨과 동일 정의.

반환: model, test_loader, device, test_meta
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from config import (
    EPOCHS_FROZEN, EPOCHS_FINETUNE, LR_HEAD, LR_FINETUNE,
    CNN2D_MODEL_PATH, NUM_CLASSES, BATCH_SIZE,
    FEATURE_COLUMNS, EXPERIMENT_TAG, PROCESSED_DIR,
)
from src.chart_data_loader import make_loaders
from src.models.cnn2d_module import StockCNN2D


def get_device():
    """CUDA(데스크탑 RTX) → MPS(맥) → CPU 순으로 자동 선택."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.01):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.stop = False

    def check(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            print(f"Early Stopping 카운터: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                print("Early Stopping 발동 — 학습 중단")
                self.stop = True


def _compute_class_weights(loader, num_classes, device):
    """클래스 가중치 계산 (Triple Barrier 불균형 대응)."""
    all_labels = []
    for batch in loader:
        y = batch[-1]                      # (X, feat, y) 에서 라벨만
        all_labels.extend(y.cpu().numpy())
    all_labels = np.array(all_labels)
    counts = np.array([(all_labels == c).sum() for c in range(num_classes)])
    print(f"클래스 분포: {counts}")
    print(f"  0 (손절/미도달): {counts[0]:,}")
    print(f"  1 (익절):        {counts[1]:,}  ({counts[1]/counts.sum()*100:.1f}%)")
    counts = np.maximum(counts, 1)
    w = 1.0 / counts
    w = w / w.sum()
    print(f"클래스 가중치: {w}")
    return torch.tensor(w, dtype=torch.float32).to(device)


def _epoch_pass(model, loader, criterion, optimizer, device, train_mode: bool):
    """한 epoch 학습 또는 검증."""
    if train_mode:
        model.train()
    else:
        model.eval()

    total_loss, correct, total = 0.0, 0, 0
    ctx = torch.enable_grad() if train_mode else torch.no_grad()
    with ctx:
        for X, feat, y in loader:
            X, feat, y = X.to(device), feat.to(device), y.to(device)
            if train_mode:
                optimizer.zero_grad()
            out = model(X, feat)
            loss = criterion(out, y)
            if train_mode:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * X.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += X.size(0)
    return total_loss / total, correct / total * 100


def run_train_2d(first_test_year: int = None, num_workers: int = 0,
                 test_to_end: bool = False, train_stride: int = 5):
    """2D-CNN 학습 한 번 실행.

    first_test_year: None 이면 config.FIRST_TEST_YEAR. walk-forward 시 연도를 넘김.
    test_to_end: True=test 그해~끝(단일), False=그해 1년(친구 LSTM 과 동일, walk-forward).
    train_stride: train 만 N봉 간격 솎기(기본 5). val/test 는 매일(1) 유지 → 앙상블 정합.
    반환: model, test_loader, device, test_meta, model_path
    """
    # 1. 데이터 로더 + 메타
    (train_loader, val_loader, test_loader), (train_meta, val_meta, test_meta) \
        = make_loaders(stride=1, batch_size=BATCH_SIZE, num_workers=num_workers,
                       first_test_year=first_test_year, test_to_end=test_to_end,
                       train_stride=train_stride)

    num_classes = NUM_CLASSES
    n_extra = len(FEATURE_COLUMNS)
    print(f"\nnum_classes = {num_classes} (이진)")
    print(f"부가 피처 {n_extra}개: {FEATURE_COLUMNS if FEATURE_COLUMNS else '(없음 = 베이스라인)'}")

    # 2. 디바이스 (CUDA → MPS → CPU)
    device = get_device()
    print(f"학습 장치: {device}")

    # 3. 모델 (late-fusion: 부가 피처 차원 전달)
    model = StockCNN2D(num_classes=num_classes, n_extra_features=n_extra,
                       freeze_backbone=True).to(device)

    # 4. 클래스 가중치
    class_weights = _compute_class_weights(train_loader, num_classes, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # 5. Phase 1: 헤드(+피처 MLP)만 학습, 백본 frozen
    print("\n=== Phase 1: 헤드(+피처 MLP)만 학습 (백본 frozen) ===")
    optimizer = optim.Adam(model.head_parameters(), lr=LR_HEAD)
    early = EarlyStopping(patience=3, min_delta=0.01)

    for ep in range(EPOCHS_FROZEN):
        tr_loss, tr_acc = _epoch_pass(model, train_loader, criterion, optimizer, device, True)
        va_loss, va_acc = _epoch_pass(model, val_loader, criterion, optimizer, device, False)
        print(f"[P1 {ep+1}/{EPOCHS_FROZEN}] "
              f"Train Loss {tr_loss:.4f} Acc {tr_acc:.2f}% | "
              f"Val Loss {va_loss:.4f} Acc {va_acc:.2f}%")
        early.check(va_loss)
        if early.stop:
            break

    # 6. Phase 2: 전체 fine-tune
    print("\n=== Phase 2: 전체 fine-tune ===")
    model.unfreeze_backbone()
    optimizer = optim.Adam(model.parameters(), lr=LR_FINETUNE)
    early = EarlyStopping(patience=3, min_delta=0.01)

    for ep in range(EPOCHS_FINETUNE):
        tr_loss, tr_acc = _epoch_pass(model, train_loader, criterion, optimizer, device, True)
        va_loss, va_acc = _epoch_pass(model, val_loader, criterion, optimizer, device, False)
        print(f"[P2 {ep+1}/{EPOCHS_FINETUNE}] "
              f"Train Loss {tr_loss:.4f} Acc {tr_acc:.2f}% | "
              f"Val Loss {va_loss:.4f} Acc {va_acc:.2f}%")
        early.check(va_loss)
        if early.stop:
            break

    # 7. 저장 (walk-forward 면 연도 태그로 분리 저장)
    if first_test_year is None:
        model_path = CNN2D_MODEL_PATH
    else:
        model_path = PROCESSED_DIR / f"cnn2d_{EXPERIMENT_TAG}_ty{first_test_year}.pt"
    torch.save(model.state_dict(), model_path)
    print(f"\n모델 저장: {model_path}")

    return model, test_loader, device, test_meta, model_path


if __name__ == "__main__":
    run_train_2d()