"""
数据集加载模块 | Dataset Loading Module

提供两种数据加载方式：
1. SyntheticLMDataset: 合成语言模型数据（无需外部数据集，即可运行）
2. WikiText-2 数据加载（可选，需要下载）

Provides two data loading methods:
1. SyntheticLMDataset: Synthetic LM data (runs without external datasets)
2. WikiText-2 data loading (optional, requires download)

参考文献 | Reference:
    - Zhang et al., "Deep Delta Learning", arXiv 2601.00417, 2026
"""

import os
import random
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class SyntheticLMDataset(Dataset):
    """
    合成语言模型数据集 | Synthetic Language Model Dataset

    生成具有局部结构和全局结构的合成 token 序列，用于验证模型训练流程。
    合成数据包含以下模式：
    - 重复模式：连续的相同 token 块
    - 递增模式：token ID 递增的序列
    - 随机模式：随机采样的 token 序列

    Generates synthetic token sequences with local and global structure for validating
    model training pipelines. Synthetic data includes the following patterns:
    - Repetition: consecutive blocks of identical tokens
    - Increment: sequences with incrementing token IDs
    - Random: randomly sampled token sequences

    Args:
        num_samples: 样本数量 | Number of samples
        seq_len: 每个样本的序列长度 | Sequence length per sample
        vocab_size: 词汇表大小 | Vocabulary size
        seed: 随机种子 | Random seed
    """

    def __init__(
        self,
        num_samples: int = 50000,
        seq_len: int = 128,
        vocab_size: int = 10000,
        seed: int = 42,
    ):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.rng = np.random.RandomState(seed)

        # 预生成所有数据以提高训练速度 | Pre-generate all data for faster training
        self.data = self._generate_data()

    def _generate_data(self) -> np.ndarray:
        """
        生成合成数据 | Generate synthetic data

        混合三种模式以创建具有多样性的数据集。
        Mix three patterns to create a diverse dataset.

        Returns:
            (num_samples, seq_len + 1) token ID 数组
            最后一列用于 next-token prediction 的目标
            Token ID array, last column for next-token prediction targets
        """
        data = np.zeros((self.num_samples, self.seq_len + 1), dtype=np.int64)

        for i in range(self.num_samples):
            pattern = self.rng.choice(["repeat", "increment", "random"], p=[0.3, 0.3, 0.4])

            if pattern == "repeat":
                # 重复模式：选择若干 token 并重复
                # Repeat pattern: select tokens and repeat them
                block_size = self.rng.randint(2, 8)
                base_tokens = self.rng.randint(1, self.vocab_size, size=block_size)
                seq = np.tile(base_tokens, (self.seq_len + 1) // block_size + 1)[:self.seq_len + 1]
                data[i] = seq

            elif pattern == "increment":
                # 递增模式：从随机起点开始递增
                # Increment pattern: start from random point and increment
                start = self.rng.randint(1, max(2, self.vocab_size - self.seq_len - 2))
                seq = np.arange(start, start + self.seq_len + 1) % self.vocab_size
                # 确保不为 0（保留 0 作为 padding）| Ensure non-zero (reserve 0 for padding)
                seq = np.maximum(seq, 1)
                data[i] = seq

            else:
                # 随机模式 | Random pattern
                data[i] = self.rng.randint(1, self.vocab_size, size=self.seq_len + 1)

        return data

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取一个样本 | Get a single sample

        Returns:
            (input_ids, target_ids):
                input_ids: (seq_len,) 输入 token 序列 | Input token sequence
                target_ids: (seq_len,) 下一个 token 目标 | Next-token targets
        """
        seq = self.data[index]
        input_ids = torch.tensor(seq[:-1], dtype=torch.long)
        target_ids = torch.tensor(seq[1:], dtype=torch.long)
        return input_ids, target_ids


def build_lm_dataloader(
    config: dict,
    is_train: bool = True,
) -> DataLoader:
    """
    构建语言模型数据加载器 | Build language model data loader

    根据配置文件构建训练或评估的数据加载器。
    默认使用合成数据，也可选择 WikiText-2。

    Builds training or evaluation data loader based on config.
    Uses synthetic data by default, or optionally WikiText-2.

    Args:
        config: 数据配置字典 | Data configuration dictionary
        is_train: 是否为训练模式 | Whether in training mode

    Returns:
        DataLoader instance
    """
    data_cfg = config["data"]
    train_cfg = config["train"]
    model_cfg = config["model"]

    mode = data_cfg.get("mode", "synthetic")
    seq_len = data_cfg.get("seq_len", 128)
    vocab_size = model_cfg.get("vocab_size", 10000)
    batch_size = train_cfg.get("batch_size", 32)
    num_workers = data_cfg.get("num_workers", 0)

    if mode == "synthetic":
        # 使用合成数据 | Use synthetic data
        num_samples = data_cfg.get("num_samples", 50000)
        if is_train:
            dataset = SyntheticLMDataset(
                num_samples=num_samples,
                seq_len=seq_len,
                vocab_size=vocab_size,
                seed=train_cfg.get("seed", 42),
            )
        else:
            # 评估集使用不同种子 | Evaluation set uses different seed
            dataset = SyntheticLMDataset(
                num_samples=max(num_samples // 5, 1000),
                seq_len=seq_len,
                vocab_size=vocab_size,
                seed=train_cfg.get("seed", 42) + 1000,
            )

    elif mode == "wikitext2":
        # WikiText-2 数据加载（需要预先下载）| WikiText-2 data loading (requires pre-download)
        dataset = _load_wikitext2(data_cfg, seq_len, vocab_size, is_train)

    else:
        raise ValueError(f"Unsupported data mode: {mode}. Use 'synthetic' or 'wikitext2'.")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=is_train,
    )

    return loader


def _load_wikitext2(
    data_cfg: dict,
    seq_len: int,
    vocab_size: int,
    is_train: bool,
) -> Dataset:
    """
    加载 WikiText-2 数据集 | Load WikiText-2 dataset

    尝试加载 WikiText-2 数据集。如果不可用，回退到合成数据。
    Attempts to load WikiText-2. Falls back to synthetic data if unavailable.

    Args:
        data_cfg: 数据配置 | Data config
        seq_len: 序列长度 | Sequence length
        vocab_size: 词汇表大小 | Vocabulary size
        is_train: 是否为训练模式 | Whether in training mode

    Returns:
        Dataset instance
    """
    data_path = data_cfg.get("train_path", "./data/wikitext2")

    # 检查数据文件是否存在 | Check if data files exist
    split = "train" if is_train else "valid"
    filepath = os.path.join(data_path, f"wiki.{split}.tokens")

    if not os.path.exists(filepath):
        print(f"[Warning] WikiText-2 not found at {filepath}. "
              f"Falling back to synthetic data. | 回退到合成数据。")
        num_samples = data_cfg.get("num_samples", 50000)
        return SyntheticLMDataset(
            num_samples=num_samples if is_train else num_samples // 5,
            seq_len=seq_len,
            vocab_size=vocab_size,
            seed=42 if is_train else 1042,
        )

    # 读取并 tokenize（简单字符级 tokenization）
    # Read and tokenize (simple character-level tokenization)
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    # 简单的字符映射到 token ID | Simple character to token ID mapping
    tokens = []
    for char in text:
        token_id = ord(char) % (vocab_size - 1) + 1  # 避免 0
        tokens.append(token_id)

    tokens = np.array(tokens, dtype=np.int64)

    # 将 token 序列分割为固定长度的样本 | Split token sequence into fixed-length samples
    num_samples = len(tokens) // (seq_len + 1)
    tokens = tokens[:num_samples * (seq_len + 1)]
    data = tokens.reshape(num_samples, seq_len + 1)

    # 创建简单的 Dataset | Create simple Dataset
    class WikiTextDataset(Dataset):
        def __init__(self, data):
            self.data = data

        def __len__(self):
            return len(self.data)

        def __getitem__(self, index):
            seq = self.data[index]
            input_ids = torch.tensor(seq[:-1], dtype=torch.long)
            target_ids = torch.tensor(seq[1:], dtype=torch.long)
            return input_ids, target_ids

    return WikiTextDataset(data)
