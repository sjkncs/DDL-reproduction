"""
DDL 损失函数模块 | DDL Loss Module

包含语言模型交叉熵损失。
Contains language model cross-entropy loss.
"""

from .lm_loss import LMLoss

__all__ = [
    "LMLoss",
]
