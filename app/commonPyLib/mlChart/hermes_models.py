"""
Hermes-designed model architectures for financial chart prediction.

HermesAttentionModel: CBAM attention + auxiliary regression head.
  - Learns WHICH chart regions matter (spatial attention)
  - Learns WHICH indicators matter (channel attention)
  - Dual output: direction classification + magnitude regression
  - Comparable size to base Model (~1.4M params)

HermesFocalModel: Attention + focal loss-friendly architecture.
  - Same attention backbone as HermesAttentionModel
  - Single classification head tuned for imbalanced classes
  - DropPath (stochastic depth) for regularization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════
# Attention modules
# ═══════════════════════════════════════════════════════════════

class ChannelAttention(nn.Module):
    """Squeeze-and-excitation style channel attention.
    Learns which feature channels (indicators) matter most.
    """
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        scale = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * scale


class SpatialAttention(nn.Module):
    """Spatial attention: learns which regions of the chart to focus on."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        pooled = torch.cat([avg, mx], dim=1)
        attn = torch.sigmoid(self.conv(pooled))
        return x * attn


class CBAM(nn.Module):
    """Convolutional Block Attention Module: channel + spatial attention."""
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.channel_attn = ChannelAttention(channels, reduction)
        self.spatial_attn = SpatialAttention()

    def forward(self, x):
        x = self.channel_attn(x)
        x = self.spatial_attn(x)
        return x


# ═══════════════════════════════════════════════════════════════
# DropPath (stochastic depth)
# ═══════════════════════════════════════════════════════════════

class DropPath(nn.Module):
    """Stochastic depth: randomly drop entire residual branches during training."""
    def __init__(self, drop_prob: float = 0.1):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = keep_prob + torch.rand(shape, device=x.device)
        mask = mask.floor_()
        return x / keep_prob * mask


# ═══════════════════════════════════════════════════════════════
# Conv block with attention
# ═══════════════════════════════════════════════════════════════

class AttnConvBlock(nn.Module):
    """Conv → BN → ReLU → CBAM → MaxPool block."""
    def __init__(self, in_ch: int, out_ch: int, kernel=(5, 3), pool=(2, 1)):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, padding=(kernel[0] // 2, kernel[1] // 2), bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.cbam = CBAM(out_ch)
        self.pool = nn.MaxPool2d(pool)

    def forward(self, x):
        x = self.conv(x)
        x = self.cbam(x)
        x = self.pool(x)
        return x


# ═══════════════════════════════════════════════════════════════
# Main model
# ═══════════════════════════════════════════════════════════════

class HermesAttentionModel(nn.Module):
    """
    CBAM-augmented CNN with dual classification + regression heads.

    Architecture:
      Input (1, 64, 60)
        → AttnConvBlock(1→32)  → (32, 32, 30)
        → AttnConvBlock(32→64) → (64, 16, 15)
        → AttnConvBlock(64→128) → (128, 8, 7)
        → AdaptiveAvgPool2d(4, 4)
        → Flatten → (128 * 4 * 4 = 2048)
        → FC(2048→256) → ReLU → Dropout
        → ├─ Classification head: FC(256→2)
        → └─ Regression head: FC(256→1)  [auxiliary, training only]

    The regression head predicts return magnitude — it forces the feature
    extractor to learn richer representations even though only direction
    is used for trading decisions.
    """
    def __init__(self, dropout: float = 0.35, drop_path: float = 0.05):
        super().__init__()

        # Stem
        self.stem = nn.Sequential(
            nn.BatchNorm2d(1),
        )

        # Attention-augmented conv blocks
        self.block1 = AttnConvBlock(1, 32, kernel=(5, 3), pool=(2, 1))
        self.drop_path1 = DropPath(drop_path)

        self.block2 = AttnConvBlock(32, 64, kernel=(5, 3), pool=(2, 1))
        self.drop_path2 = DropPath(drop_path)

        self.block3 = AttnConvBlock(64, 128, kernel=(3, 3), pool=(2, 2))
        self.drop_path3 = DropPath(drop_path)

        self.global_pool = nn.AdaptiveAvgPool2d((4, 4))

        # Feature bottleneck
        self.features = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # Dual heads
        self.classifier = nn.Linear(256, 2)
        self.regressor = nn.Linear(256, 1)  # auxiliary: predicts magnitude

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x, return_aux: bool = False):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.global_pool(x)
        x = self.features(x)
        logits = self.classifier(x)
        if return_aux and self.training:
            magnitude = self.regressor(x)
            return logits, magnitude
        return logits


class HermesFocalModel(nn.Module):
    """
    Attention-based model tuned for imbalanced classification.
    Uses focal-loss-friendly architecture with stronger regularization.

    Same attention backbone as HermesAttentionModel but:
      - Single classification head (no auxiliary regressor)
      - Higher dropout + DropPath for regularization
      - Label-smoothing-friendly output
    """
    def __init__(self, dropout: float = 0.4, drop_path: float = 0.1):
        super().__init__()

        self.stem = nn.BatchNorm2d(1)

        self.block1 = AttnConvBlock(1, 32, kernel=(5, 3), pool=(2, 1))
        self.block2 = AttnConvBlock(32, 64, kernel=(5, 3), pool=(2, 1))
        self.block3 = AttnConvBlock(64, 128, kernel=(3, 3), pool=(2, 2))

        self.global_pool = nn.AdaptiveAvgPool2d((4, 4))

        self.features = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
        )

        self.classifier = nn.Linear(64, 2)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.global_pool(x)
        x = self.features(x)
        return self.classifier(x)
