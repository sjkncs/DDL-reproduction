"""
语言模型损失函数 | Language Model Loss Function

实现标准的语言模型交叉熵损失，支持困惑度计算。
Implements standard language model cross-entropy loss with perplexity computation.

参考文献 | Reference:
    - Zhang et al., "Deep Delta Learning", arXiv 2601.00417, 2026
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LMLoss(nn.Module):
    """
    语言模型交叉熵损失 | Language Model Cross-Entropy Loss

    计算自回归语言模型的标准交叉熵损失，并支持困惑度（Perplexity）计算。
    支持 ignore_index 以忽略 padding token 的损失。

    Computes standard cross-entropy loss for autoregressive LM with perplexity support.
    Supports ignore_index to exclude padding tokens from loss.

    Args:
        ignore_index: 忽略的 token 索引（通常为 padding）| Token index to ignore (usually padding)
        label_smoothing: 标签平滑值 | Label smoothing value
    """

    def __init__(
        self,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing
        self.loss_fn = nn.CrossEntropyLoss(
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        )

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        计算交叉熵损失 | Compute cross-entropy loss

        Args:
            logits: (B, seq_len, vocab_size) 模型输出 logits | Model output logits
            targets: (B, seq_len) 目标 token ID | Target token IDs

        Returns:
            标量损失值 | Scalar loss value
        """
        # 将 logits 和 targets 展平为 (B*seq_len, vocab_size) 和 (B*seq_len,)
        # Flatten logits and targets to (B*seq_len, vocab_size) and (B*seq_len,)
        B, S, V = logits.shape
        logits_flat = logits.reshape(B * S, V)
        targets_flat = targets.reshape(B * S)

        loss = self.loss_fn(logits_flat, targets_flat)
        return loss

    def compute_perplexity(self, loss: float) -> float:
        """
        从损失值计算困惑度 | Compute perplexity from loss value

        Perplexity = exp(cross_entropy_loss)

        Args:
            loss: 交叉熵损失值 | Cross-entropy loss value

        Returns:
            困惑度值 | Perplexity value
        """
        return math.exp(min(loss, 20.0))  # 防止溢出 | Prevent overflow

    def compute_token_accuracy(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> float:
        """
        计算 token 级别的准确率 | Compute token-level accuracy

        Args:
            logits: (B, seq_len, vocab_size) 模型输出 | Model output
            targets: (B, seq_len) 目标 | Targets

        Returns:
            准确率 (0-100) | Accuracy (0-100)
        """
        with torch.no_grad():
            preds = logits.argmax(dim=-1)  # (B, seq_len)
            # 忽略 padding | Ignore padding
            mask = targets != self.ignore_index
            correct = (preds == targets) & mask
            accuracy = 100.0 * correct.sum().item() / max(mask.sum().item(), 1)
            return accuracy
