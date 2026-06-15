"""
DDL 数据模块 | DDL Data Module

包含合成语言模型数据集和 WikiText-2 数据加载器。
Contains synthetic language model dataset and WikiText-2 data loader.
"""

from .dataset import SyntheticLMDataset, build_lm_dataloader

__all__ = [
    "SyntheticLMDataset",
    "build_lm_dataloader",
]
