"""
src/models/cnn2d_module.py
──────────────────────────
2-D CNN (ResNet 전이학습) 분류기. 캔들차트 이미지 (+ 부가 피처) → 분류.

[변경] late-fusion 추가:
  - 이미지: ResNet 백본 → in_feat 차원 특징
  - 부가 피처(패턴 플래그 등 n_extra 차원): 작은 MLP → feat_hidden 차원
  - 두 특징을 concat → 헤드 → raw logits
  - n_extra_features=0 이면 이미지만 사용(= 베이스라인). forward 시 feat 무시.

중요: forward 는 raw logits 반환 (Softmax X). CrossEntropyLoss 가 내부에서
      LogSoftmax+NLL 처리하므로 여기서 Softmax 씌우면 학습 망가짐.
"""

import torch
import torch.nn as nn
from torchvision import models

from config import RESNET_VARIANT


def _get_backbone(variant: str):
    if variant == "resnet18":
        return models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    if variant == "resnet34":
        return models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
    raise ValueError(f"Unsupported variant: {variant}")


class StockCNN2D(nn.Module):
    """
    캔들차트 이미지(3x224x224) [+ 부가 피처 벡터(n_extra,)] → 분류.

    Args:
        num_classes: 출력 클래스 수 (이진 = 2)
        n_extra_features: 부가 피처 차원. 0 이면 이미지 전용(베이스라인).
        feat_hidden: 부가 피처 MLP 은닉 차원
    """
    def __init__(self, num_classes: int, n_extra_features: int = 0,
                 variant: str = RESNET_VARIANT, freeze_backbone: bool = True,
                 dropout: float = 0.3, feat_hidden: int = 32):
        super().__init__()
        self.n_extra = int(n_extra_features)

        # 백본: fc 를 Identity 로 바꿔 "이미지 특징 추출기"로 사용
        self.backbone = _get_backbone(variant)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        in_feat = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        # 부가 피처 브랜치 (있을 때만)
        if self.n_extra > 0:
            self.feat_mlp = nn.Sequential(
                nn.Linear(self.n_extra, feat_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            head_in = in_feat + feat_hidden
        else:
            self.feat_mlp = None
            head_in = in_feat

        # 결합 후 분류 헤드
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in, num_classes),
        )

    def forward(self, x, feat=None):
        img = self.backbone(x)                  # (B, in_feat)
        if self.feat_mlp is not None:
            if feat is None:
                raise ValueError("n_extra_features>0 인데 forward 에 feat 가 없음")
            f = self.feat_mlp(feat)             # (B, feat_hidden)
            img = torch.cat([img, f], dim=1)
        return self.head(img)                   # raw logits

    def head_parameters(self):
        """Phase 1 학습 대상: 백본 제외(헤드 + 부가 피처 MLP)."""
        params = list(self.head.parameters())
        if self.feat_mlp is not None:
            params += list(self.feat_mlp.parameters())
        return params

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad = True