"""
DDL 层：核心创新组件 | DDL Layer: Core Innovation Components

实现 Deep Delta Learning 的两个核心组件：
1. GatedDeltaGate: 可学习的门控函数 g(x)，控制"重写"程度
2. DDLLayer: 完整的 DDL 残差层 x + g(x)*(target(x)-x) + f(x)

Implements the two core components of Deep Delta Learning:
1. GatedDeltaGate: Learnable gate function g(x), controlling rewrite degree
2. DDLLayer: Complete DDL residual layer x + g(x)*(target(x)-x) + f(x)

参考文献 | Reference:
    - Zhang et al., "Deep Delta Learning", arXiv 2601.00417, 2026
    - Srivastava et al., "Highway Networks", ICML 2015
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedDeltaGate(nn.Module):
    """
    门控 Delta 门控函数 | Gated Delta Gate Function

    计算门控值 g(x) ∈ [0, 1]，控制每一层对输入内容的"重写"程度。
    当 g(x) → 0 时，不发生重写（退化为标准残差）。
    当 g(x) → 1 时，完全重写为目标值 target(x)。

    Computes gate value g(x) in [0, 1], controlling the degree of "rewriting" at each layer.
    When g(x) → 0, no rewriting occurs (reduces to standard residual).
    When g(x) → 1, full rewriting to target value target(x).

    Args:
        embed_dim: 嵌入维度 | Embedding dimension
        hidden_dim: 门控网络的隐藏层维度 | Gate network hidden dimension
        activation: 门控激活函数类型 | Gate activation function type ('sigmoid' or 'tanh')
        dropout: Dropout 率 | Dropout rate
    """

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int = 128,
        activation: str = "sigmoid",
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim

        # 门控网络：两层 MLP 将 x 映射到 [0, 1] 的门控值
        # Gate network: two-layer MLP mapping x to gate values in [0, 1]
        self.gate_net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )

        # 选择激活函数 | Select activation function
        if activation == "sigmoid":
            self.gate_activation = torch.sigmoid
        elif activation == "tanh":
            # tanh 映射到 [0, 1]：(tanh(x) + 1) / 2
            # tanh mapped to [0, 1]: (tanh(x) + 1) / 2
            self.gate_activation = lambda x: (torch.tanh(x) + 1.0) / 2.0
        else:
            raise ValueError(f"Unsupported gate activation: {activation}. Use 'sigmoid' or 'tanh'.")

        # 门控偏置初始化为负值，使初始门控值较小（接近 0）
        # Initialize gate bias to negative values so initial gates are small (near 0)
        self._init_weights()

    def _init_weights(self):
        """
        初始化权重 | Initialize weights

        门控网络初始输出应接近 0，使训练初期 DDL 退化为标准残差，
        确保训练稳定性。随着训练进行，门控值会逐渐增大。

        Gate network initial output should be near 0, so DDL reduces to standard residual
        at the start of training, ensuring stability. Gate values grow during training.
        """
        for m in self.gate_net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                if m.bias is not None:
                    # 最后一层偏置初始化为 -2，使 sigmoid(-2) ≈ 0.12
                    # Last layer bias initialized to -2, so sigmoid(-2) ≈ 0.12
                    nn.init.constant_(m.bias, -2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        计算门控值 | Compute gate values

        Args:
            x: (B, seq_len, embed_dim) 输入张量 | Input tensor

        Returns:
            (B, seq_len, embed_dim) 门控值，范围 [0, 1] | Gate values in [0, 1]
        """
        gate_logits = self.gate_net(x)
        return self.gate_activation(gate_logits)


class DDLLayer(nn.Module):
    """
    Deep Delta Learning 层 | Deep Delta Learning Layer

    实现 DDL 残差连接：
    output = x + g(x) * (target(x) - x) + f(x)

    其中：
    - g(x): 门控函数（GatedDeltaGate），控制重写程度
    - target(x): 目标映射，定义理想的输入状态
    - f(x): 标准前馈变换（注意力 + FFN）

    Implements DDL residual connection:
    output = x + g(x) * (target(x) - x) + f(x)

    Where:
    - g(x): Gate function (GatedDeltaGate), controlling rewrite degree
    - target(x): Target mapping, defining ideal input state
    - f(x): Standard feedforward transform (attention + FFN)

    Args:
        embed_dim: 嵌入维度 | Embedding dimension
        num_heads: 注意力头数 | Number of attention heads
        mlp_ratio: MLP 隐藏维度与嵌入维度的比值 | MLP hidden/embed dim ratio
        gate_hidden_dim: 门控网络隐藏层维度 | Gate network hidden dimension
        gate_activation: 门控激活函数 | Gate activation function
        target_type: target 函数类型 | Target function type ('linear' or 'mlp')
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
        self.embed_dim = embed_dim

        # --- 门控函数 g(x) | Gate function g(x) ---
        self.gate = GatedDeltaGate(
            embed_dim=embed_dim,
            hidden_dim=gate_hidden_dim,
            activation=gate_activation,
            dropout=dropout,
        )

        # --- 目标映射 target(x) | Target mapping target(x) ---
        if target_type == "linear":
            # 简单的线性映射 | Simple linear mapping
            self.target_fn = nn.Linear(embed_dim, embed_dim)
        elif target_type == "mlp":
            # 两层 MLP 映射 | Two-layer MLP mapping
            target_hidden = int(embed_dim * 2)
            self.target_fn = nn.Sequential(
                nn.Linear(embed_dim, target_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(target_hidden, embed_dim),
            )
        else:
            raise ValueError(f"Unsupported target type: {target_type}. Use 'linear' or 'mlp'.")

        # --- 标准 Transformer 子层 f(x) | Standard Transformer sub-layers f(x) ---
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

        # 初始化 target_fn 权重 | Initialize target_fn weights
        self._init_target_weights()

    def _init_target_weights(self):
        """
        初始化 target 函数权重 | Initialize target function weights

        target(x) 初始应接近恒等映射，使得 (target(x) - x) 接近 0，
        避免训练初期的不稳定。

        target(x) should initially be close to identity mapping, so (target(x) - x) ≈ 0,
        avoiding instability at the start of training.
        """
        if isinstance(self.target_fn, nn.Linear):
            nn.init.eye_(self.target_fn.weight)
            if self.target_fn.bias is not None:
                nn.init.zeros_(self.target_fn.bias)
        else:
            # MLP: 初始化最后一层为接近零的权重
            # MLP: initialize last layer with near-zero weights
            for m in self.target_fn.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=0.01)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        DDL 层前向传播 | DDL layer forward pass

        计算：output = x + g(x) * (target(x) - x) + f(x)

        Args:
            x: (B, seq_len, embed_dim) 输入张量 | Input tensor
            attn_mask: (seq_len, seq_len) 注意力掩码 | Attention mask

        Returns:
            (B, seq_len, embed_dim) 输出张量 | Output tensor
        """
        # === 计算门控值 g(x) | Compute gate values g(x) ===
        gate_values = self.gate(x)  # (B, seq_len, embed_dim)

        # === 计算目标映射 target(x) | Compute target mapping target(x) ===
        target = self.target_fn(x)  # (B, seq_len, embed_dim)

        # === 计算 delta: target(x) - x | Compute delta: target(x) - x ===
        delta = target - x  # (B, seq_len, embed_dim)

        # === 计算门控 delta 项: g(x) * (target(x) - x) ===
        gated_delta = gate_values * delta  # (B, seq_len, embed_dim)

        # === 标准 Transformer 变换 f(x) | Standard Transformer transform f(x) ===
        # 自注意力子层 | Self-attention sub-layer
        residual = x
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, attn_mask=attn_mask)
        x = residual + attn_out

        # 前馈网络子层 | Feed-forward sub-layer
        residual = x
        x_norm = self.norm2(x)
        ffn_out = self.ffn(x_norm)
        x = residual + ffn_out

        # === DDL 残差：在标准变换后添加门控 delta ===
        # DDL residual: add gated delta after standard transform
        output = x + gated_delta

        return output

    def get_gate_values(self, x: torch.Tensor) -> torch.Tensor:
        """
        获取门控值（用于分析）| Get gate values (for analysis)

        Args:
            x: (B, seq_len, embed_dim) 输入张量 | Input tensor

        Returns:
            (B, seq_len, embed_dim) 门控值 | Gate values
        """
        with torch.no_grad():
            return self.gate(x)

    def estimate_flops(self, seq_len: int) -> float:
        """
        估算每样本的 FLOPs | Estimate FLOPs per sample

        Args:
            seq_len: 序列长度 | Sequence length

        Returns:
            估算的 FLOPs 数 | Estimated FLOPs count
        """
        d = self.embed_dim
        n = seq_len
        # 门控网络: 2 * d * h + 2 * h * d (两个线性层)
        # Gate network: 2 linear layers
        gate_flops = 4 * d * self.gate.hidden_dim * n
        # target 函数: 约 4 * d * 2d * n (MLP)
        # Target function: ~4 * d * 2d * n (MLP)
        target_flops = 4 * d * 2 * d * n
        # 注意力: 4 * n * d^2 + 2 * n^2 * d
        attn_flops = 4 * n * d * d + 2 * n * n * d
        # FFN: 2 * n * d * 4d + 2 * n * 4d * d
        ffn_flops = 4 * n * d * 4 * d
        # delta 计算: 3 * n * d (sub + mul + add)
        delta_flops = 3 * n * d
        return gate_flops + target_flops + attn_flops + ffn_flops + delta_flops
