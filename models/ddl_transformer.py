"""
DDL Transformer 模型 | DDL Transformer Model

实现两种 Transformer 模型用于 A/B 对比实验：
1. DDLModel: 使用 DDL 残差连接的 Transformer 语言模型（实验组）
2. StandardTransformer: 使用标准残差连接的 Transformer 语言模型（对照组）

Implements two Transformer models for A/B comparison experiments:
1. DDLModel: Transformer LM with DDL residual connections (experimental)
2. StandardTransformer: Transformer LM with standard residual connections (baseline)

参考文献 | Reference:
    - Zhang et al., "Deep Delta Learning", arXiv 2601.00417, 2026
    - Vaswani et al., "Attention Is All You Need", NeurIPS 2017
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ddl_layer import DDLLayer


# ============================================================
# 标准 Transformer 块（基线）| Standard Transformer Block (Baseline)
# ============================================================

class StandardTransformerBlock(nn.Module):
    """
    标准 Transformer 块 | Standard Transformer Block

    使用标准残差连接 x + f(x) 的 Transformer 块，作为 DDL 的对比基线。
    Transformer block with standard residual connection x + f(x), serving as DDL baseline.

    Args:
        embed_dim: 嵌入维度 | Embedding dimension
        num_heads: 注意力头数 | Number of attention heads
        mlp_ratio: MLP 隐藏维度与嵌入维度的比值 | MLP hidden/embed dim ratio
        dropout: Dropout 率 | Dropout rate
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim

        # 多头自注意力 | Multi-head self-attention
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # 前馈网络 | Feed-forward network
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden = int(embed_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        标准 Transformer 块前向传播 | Standard transformer block forward pass

        标准残差: output = x + Attn(LN(x)) + FFN(LN(x))
        Standard residual: output = x + Attn(LN(x)) + FFN(LN(x))

        Args:
            x: (B, seq_len, embed_dim) 输入张量 | Input tensor
            attn_mask: 注意力掩码 | Attention mask

        Returns:
            (B, seq_len, embed_dim) 输出张量 | Output tensor
        """
        # 自注意力 + 残差 | Self-attention + residual
        residual = x
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, attn_mask=attn_mask)
        x = residual + attn_out

        # 前馈网络 + 残差 | Feed-forward + residual
        residual = x
        x_norm = self.norm2(x)
        ffn_out = self.ffn(x_norm)
        x = residual + ffn_out

        return x


# ============================================================
# DDL Transformer 块 | DDL Transformer Block
# ============================================================

class DDLTransformerBlock(nn.Module):
    """
    DDL Transformer 块 | DDL Transformer Block

    使用 DDL 残差连接的 Transformer 块。
    将标准残差替换为 DDL 残差：x + g(x)*(target(x)-x) + f(x)

    Transformer block with DDL residual connection.
    Replaces standard residual with DDL residual: x + g(x)*(target(x)-x) + f(x)

    Args:
        embed_dim: 嵌入维度 | Embedding dimension
        num_heads: 注意力头数 | Number of attention heads
        mlp_ratio: MLP 隐藏维度与嵌入维度的比值 | MLP hidden/embed dim ratio
        gate_hidden_dim: 门控网络隐藏层维度 | Gate network hidden dimension
        gate_activation: 门控激活函数 | Gate activation function
        target_type: target 函数类型 | Target function type
        dropout: Dropout 率 | Dropout rate
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        gate_hidden_dim: int = 128,
        gate_activation: str = "sigmoid",
        target_type: str = "mlp",
        dropout: float = 0.1,
    ):
        super().__init__()
        # DDL 层封装了整个 Transformer 子层 + 门控残差
        # DDL layer encapsulates the entire Transformer sub-layer + gated residual
        self.ddl_layer = DDLLayer(
            embed_dim=embed_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            gate_hidden_dim=gate_hidden_dim,
            gate_activation=gate_activation,
            target_type=target_type,
            dropout=dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        DDL Transformer 块前向传播 | DDL transformer block forward pass

        Args:
            x: (B, seq_len, embed_dim) 输入张量 | Input tensor
            attn_mask: 注意力掩码 | Attention mask

        Returns:
            (B, seq_len, embed_dim) 输出张量 | Output tensor
        """
        return self.ddl_layer(x, attn_mask=attn_mask)

    def get_gate_values(self, x: torch.Tensor) -> torch.Tensor:
        """获取门控值 | Get gate values"""
        return self.ddl_layer.get_gate_values(x)


# ============================================================
# 因果注意力掩码生成 | Causal Attention Mask Generation
# ============================================================

def _generate_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """
    生成因果（下三角）注意力掩码 | Generate causal (lower-triangular) attention mask

    Args:
        seq_len: 序列长度 | Sequence length
        device: 目标设备 | Target device

    Returns:
        (seq_len, seq_len) 布尔掩码，上三角为 True（被屏蔽）
        Boolean mask, upper triangle is True (masked)
    """
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
    # 转换为 float mask：被屏蔽位置为 -inf
    # Convert to float mask: masked positions are -inf
    float_mask = torch.zeros(seq_len, seq_len, device=device)
    float_mask.masked_fill_(mask, float("-inf"))
    return float_mask


# ============================================================
# DDL 语言模型 | DDL Language Model
# ============================================================

class DDLModel(nn.Module):
    """
    DDL Transformer 语言模型 | DDL Transformer Language Model

    使用 DDL 残差连接的自回归语言模型。
    结构：Token Embedding + Positional Encoding + DDL Transformer Blocks + LM Head

    Autoregressive language model using DDL residual connections.
    Architecture: Token Embedding + Positional Encoding + DDL Transformer Blocks + LM Head

    Args:
        vocab_size: 词汇表大小 | Vocabulary size
        embed_dim: 嵌入维度 | Embedding dimension
        depth: Transformer 块数量 | Number of transformer blocks
        num_heads: 注意力头数 | Number of attention heads
        mlp_ratio: MLP 隐藏维度与嵌入维度的比值 | MLP hidden/embed dim ratio
        max_seq_len: 最大序列长度 | Maximum sequence length
        gate_hidden_dim: DDL 门控隐藏维度 | DDL gate hidden dimension
        gate_activation: DDL 门控激活函数 | DDL gate activation
        target_type: DDL target 函数类型 | DDL target function type
        dropout: Dropout 率 | Dropout rate
    """

    def __init__(
        self,
        vocab_size: int = 10000,
        embed_dim: int = 512,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        max_seq_len: int = 512,
        gate_hidden_dim: int = 128,
        gate_activation: str = "sigmoid",
        target_type: str = "mlp",
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.max_seq_len = max_seq_len

        # Token 嵌入 | Token embedding
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        # 位置编码（可学习）| Positional encoding (learnable)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, embed_dim))
        self.embed_dropout = nn.Dropout(dropout)

        # DDL Transformer 块 | DDL Transformer blocks
        self.blocks = nn.ModuleList([
            DDLTransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                gate_hidden_dim=gate_hidden_dim,
                gate_activation=gate_activation,
                target_type=target_type,
                dropout=dropout,
            )
            for _ in range(depth)
        ])

        # 最终 LayerNorm | Final LayerNorm
        self.norm = nn.LayerNorm(embed_dim)

        # 语言模型头 | Language model head
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

        # 权重绑定：LM head 与 token embedding 共享权重
        # Weight tying: LM head shares weights with token embedding
        self.lm_head.weight = self.token_embed.weight

        self._init_weights()

    def _init_weights(self):
        """初始化权重 | Initialize weights"""
        nn.init.normal_(self.token_embed.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        前向传播 | Forward pass

        Args:
            input_ids: (B, seq_len) token ID 序列 | Token ID sequences

        Returns:
            (B, seq_len, vocab_size) 每个位置的下一个 token logits
            Next-token logits at each position
        """
        B, S = input_ids.shape
        device = input_ids.device

        # Token + 位置嵌入 | Token + positional embedding
        x = self.token_embed(input_ids)  # (B, S, D)
        x = x + self.pos_embed[:, :S, :]
        x = self.embed_dropout(x)

        # 因果注意力掩码 | Causal attention mask
        causal_mask = _generate_causal_mask(S, device)

        # 通过 DDL Transformer 块 | Pass through DDL Transformer blocks
        for block in self.blocks:
            x = block(x, attn_mask=causal_mask)

        # 最终归一化 | Final normalization
        x = self.norm(x)

        # LM 头 | LM head
        logits = self.lm_head(x)  # (B, S, vocab_size)
        return logits

    def get_gate_statistics(self, input_ids: torch.Tensor) -> List[Dict[str, float]]:
        """
        获取所有层的门控统计信息 | Get gate statistics for all layers

        用于分析每层的门控值分布，了解 DDL 的行为模式。
        Used to analyze gate value distribution per layer, understanding DDL behavior.

        Args:
            input_ids: (B, seq_len) token ID 序列 | Token ID sequences

        Returns:
            List of dicts with gate statistics per layer
        """
        B, S = input_ids.shape
        device = input_ids.device

        # 嵌入 | Embedding
        x = self.token_embed(input_ids)
        x = x + self.pos_embed[:, :S, :]

        causal_mask = _generate_causal_mask(S, device)

        stats = []
        for block in self.blocks:
            gate_values = block.get_gate_values(x)
            stats.append({
                "mean": gate_values.mean().item(),
                "std": gate_values.std().item(),
                "min": gate_values.min().item(),
                "max": gate_values.max().item(),
                "median": gate_values.median().item(),
            })
            x = block(x, attn_mask=causal_mask)

        return stats

    def estimate_flops(self, seq_len: int) -> float:
        """
        估算前向传播的 FLOPs | Estimate forward pass FLOPs

        Args:
            seq_len: 序列长度 | Sequence length

        Returns:
            估算的总 FLOPs | Estimated total FLOPs
        """
        # 嵌入 FLOPs | Embedding FLOPs
        embed_flops = seq_len * self.embed_dim
        # Transformer 块 FLOPs | Transformer block FLOPs
        block_flops = sum(
            block.ddl_layer.estimate_flops(seq_len) for block in self.blocks
        )
        # LM 头 FLOPs | LM head FLOPs
        lm_head_flops = seq_len * self.embed_dim * self.vocab_size
        return embed_flops + block_flops + lm_head_flops


# ============================================================
# 标准 Transformer 语言模型（基线）| Standard Transformer LM (Baseline)
# ============================================================

class StandardTransformer(nn.Module):
    """
    标准 Transformer 语言模型（基线）| Standard Transformer Language Model (Baseline)

    使用标准残差连接的自回归语言模型，作为 DDL 的 A/B 对比基线。
    结构与 DDLModel 完全对称，仅将 DDL 残差替换为标准残差。

    Autoregressive LM with standard residual connections, serving as A/B baseline for DDL.
    Architecture is symmetric with DDLModel, only replacing DDL residual with standard residual.

    Args:
        vocab_size: 词汇表大小 | Vocabulary size
        embed_dim: 嵌入维度 | Embedding dimension
        depth: Transformer 块数量 | Number of transformer blocks
        num_heads: 注意力头数 | Number of attention heads
        mlp_ratio: MLP 隐藏维度与嵌入维度的比值 | MLP hidden/embed dim ratio
        max_seq_len: 最大序列长度 | Maximum sequence length
        dropout: Dropout 率 | Dropout rate
    """

    def __init__(
        self,
        vocab_size: int = 10000,
        embed_dim: int = 512,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        max_seq_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.max_seq_len = max_seq_len

        # Token 嵌入 | Token embedding
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        # 位置编码 | Positional encoding
        self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, embed_dim))
        self.embed_dropout = nn.Dropout(dropout)

        # 标准 Transformer 块 | Standard Transformer blocks
        self.blocks = nn.ModuleList([
            StandardTransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
            )
            for _ in range(depth)
        ])

        # 最终 LayerNorm | Final LayerNorm
        self.norm = nn.LayerNorm(embed_dim)

        # 语言模型头 | Language model head
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

        # 权重绑定 | Weight tying
        self.lm_head.weight = self.token_embed.weight

        self._init_weights()

    def _init_weights(self):
        """初始化权重 | Initialize weights"""
        nn.init.normal_(self.token_embed.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        前向传播 | Forward pass

        Args:
            input_ids: (B, seq_len) token ID 序列 | Token ID sequences

        Returns:
            (B, seq_len, vocab_size) 每个位置的下一个 token logits
            Next-token logits at each position
        """
        B, S = input_ids.shape
        device = input_ids.device

        # Token + 位置嵌入 | Token + positional embedding
        x = self.token_embed(input_ids)
        x = x + self.pos_embed[:, :S, :]
        x = self.embed_dropout(x)

        # 因果注意力掩码 | Causal attention mask
        causal_mask = _generate_causal_mask(S, device)

        # 通过标准 Transformer 块 | Pass through standard Transformer blocks
        for block in self.blocks:
            x = block(x, attn_mask=causal_mask)

        x = self.norm(x)
        logits = self.lm_head(x)
        return logits

    def estimate_flops(self, seq_len: int) -> float:
        """
        估算前向传播的 FLOPs | Estimate forward pass FLOPs

        Args:
            seq_len: 序列长度 | Sequence length

        Returns:
            估算的总 FLOPs | Estimated total FLOPs
        """
        d = self.embed_dim
        n = seq_len
        embed_flops = n * d
        # 每个标准块: Attn (4nd^2 + 2n^2d) + FFN (4n*d*4d)
        # Each standard block: Attn + FFN
        block_flops = self.depth * (4 * n * d * d + 2 * n * n * d + 8 * n * d * d)
        lm_head_flops = n * d * self.vocab_size
        return embed_flops + block_flops + lm_head_flops
