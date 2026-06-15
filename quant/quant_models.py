"""
DDL 量化金融模型 | DDL Quantitative Finance Models

将 DDL 门控 delta 残差应用于量化金融场景：
1. DDLTimeSeriesForecaster: 使用 DDL 层的时间序列预测模型
2. MoEFactorRouter: 使用 DDL 残差的混合专家因子路由模型

Applies DDL gated delta residual to quantitative finance:
1. DDLTimeSeriesForecaster: Time series forecasting model using DDL layers
2. MoEFactorRouter: Mixture-of-Experts factor routing model using DDL residual

注意 | Note:
    本代码仅供研究目的，不构成投资建议。
    This code is for research purposes only and does not constitute investment advice.
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# 添加项目根目录到路径 | Add project root to path
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.ddl_layer import GatedDeltaGate, DDLLayer


# ============================================================
# 市场数据模拟 | Market Data Simulation
# ============================================================

def generate_market_data(
    n_samples: int = 5000,
    seq_len: int = 60,
    n_features: int = 20,
    n_regimes: int = 4,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    生成模拟市场数据 | Generate simulated market data

    生成包含多个 regime 的模拟金融时间序列数据。
    Generates simulated financial time series with multiple regimes.

    Args:
        n_samples: 样本数量 | Number of samples
        seq_len: 时间序列长度 | Time series length
        n_features: 特征数量 | Number of features
        n_regimes: 市场状态数量 | Number of market regimes
        seed: 随机种子 | Random seed

    Returns:
        (features, returns, regime_labels):
            features: (n_samples, seq_len, n_features) 市场特征 | Market features
            returns: (n_samples,) 样本期收益率 | Period returns
            regime_labels: (n_samples,) 市场状态标签 | Market regime labels
    """
    rng = np.random.RandomState(seed)

    # Regime 参数 | Regime parameters
    regime_params = [
        {"drift": 0.001, "vol": 0.01, "name": "bull"},
        {"drift": -0.001, "vol": 0.02, "name": "bear"},
        {"drift": 0.000, "vol": 0.008, "name": "ranging"},
        {"drift": 0.002, "vol": 0.03, "name": "volatile"},
    ]

    features = np.zeros((n_samples, seq_len, n_features))
    returns = np.zeros(n_samples)
    regime_labels = np.zeros(n_samples, dtype=int)

    for i in range(n_samples):
        regime_idx = rng.randint(0, min(n_regimes, len(regime_params)))
        regime_labels[i] = regime_idx
        params = regime_params[regime_idx]

        # 生成主价格序列 | Generate main price sequence
        log_returns = params["drift"] + params["vol"] * rng.randn(seq_len)
        prices = 100.0 * np.exp(np.cumsum(log_returns))
        returns[i] = (prices[-1] / prices[0]) - 1.0

        # 填充特征矩阵 | Fill feature matrix
        features[i, :, 0] = log_returns  # 收益率 | Returns
        features[i, :, 1] = np.abs(log_returns)  # 波动率 | Volatility
        features[i, :, 2] = np.cumsum(log_returns)  # 累积收益 | Cumulative returns

        # 技术指标特征 | Technical indicator features
        for f_idx in range(3, min(n_features, 8)):
            window = rng.randint(5, 20)
            ma = np.convolve(log_returns, np.ones(window) / window, mode="same")
            features[i, :, f_idx] = ma

        # 基本面特征（模拟）| Fundamental features (simulated)
        for f_idx in range(8, n_features):
            features[i, :, f_idx] = rng.randn(seq_len) * 0.5 + regime_idx * 0.1

    return features, returns, regime_labels


# ============================================================
# DDL 时间序列预测器 | DDL Time Series Forecaster
# ============================================================

class DDLTimeSeriesBlock(nn.Module):
    """
    DDL 时间序列块 | DDL Time Series Block

    将 DDL 残差应用于时间序列处理的 Transformer 块。
    Applies DDL residual to Transformer blocks for time series processing.

    门控 g(x) 在 regime 切换时会增大，允许模型快速适应新的市场状态。
    Gate g(x) increases during regime switches, allowing rapid adaptation to new market states.

    Args:
        embed_dim: 嵌入维度 | Embedding dimension
        num_heads: 注意力头数 | Number of attention heads
        mlp_ratio: MLP 比例 | MLP ratio
        gate_hidden_dim: 门控隐藏维度 | Gate hidden dimension
        dropout: Dropout 率 | Dropout rate
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        gate_hidden_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ddl_layer = DDLLayer(
            embed_dim=embed_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            gate_hidden_dim=gate_hidden_dim,
            gate_activation="sigmoid",
            target_type="mlp",
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播（无因果掩码，因为是双向时序分析）| Forward (no causal mask for bidirectional)"""
        return self.ddl_layer(x, attn_mask=None)

    def get_gate_values(self, x: torch.Tensor) -> torch.Tensor:
        """获取门控值 | Get gate values"""
        return self.ddl_layer.get_gate_values(x)


class DDLTimeSeriesForecaster(nn.Module):
    """
    DDL 时间序列预测模型 | DDL Time Series Forecasting Model

    使用多层 DDL Transformer 块处理金融时间序列，
    预测未来收益率和市场 regime。

    Uses multi-layer DDL Transformer blocks to process financial time series,
    predicting future returns and market regime.

    Args:
        n_features: 输入特征数 | Number of input features
        embed_dim: 嵌入维度 | Embedding dimension
        depth: DDL 块数量 | Number of DDL blocks
        num_heads: 注意力头数 | Number of attention heads
        gate_hidden_dim: 门控隐藏维度 | Gate hidden dimension
        n_regimes: 市场状态数 | Number of market regimes
        dropout: Dropout 率 | Dropout rate
    """

    def __init__(
        self,
        n_features: int = 20,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        gate_hidden_dim: int = 64,
        n_regimes: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_features = n_features
        self.embed_dim = embed_dim

        # 特征嵌入 | Feature embedding
        self.input_proj = nn.Linear(n_features, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, 120, embed_dim))  # 最大序列长度 | Max seq len

        # DDL 块 | DDL blocks
        self.ddl_blocks = nn.ModuleList([
            DDLTimeSeriesBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                gate_hidden_dim=gate_hidden_dim,
                dropout=dropout,
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)

        # 收益预测头 | Return prediction head
        self.return_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 1),
        )

        # Regime 分类头 | Regime classification head
        self.regime_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, n_regimes),
        )

        self._init_weights()

    def _init_weights(self):
        """初始化权重 | Initialize weights"""
        nn.init.normal_(self.pos_embed, std=0.02)

    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        前向传播 | Forward pass

        Args:
            features: (B, seq_len, n_features) 市场特征 | Market features

        Returns:
            Dictionary with:
                'return_pred': (B, 1) 预测收益率 | Predicted returns
                'regime_logits': (B, n_regimes) regime 分类 logits | Regime classification logits
        """
        B, S, F = features.shape

        # 特征嵌入 | Feature embedding
        x = self.input_proj(features)  # (B, S, D)
        x = x + self.pos_embed[:, :S, :]

        # DDL 块 | DDL blocks
        for block in self.ddl_blocks:
            x = block(x)

        x = self.norm(x)

        # 使用最后一个时间步的特征做预测 | Use last timestep features for prediction
        last_feat = x[:, -1, :]  # (B, D)

        return_pred = self.return_head(last_feat)  # (B, 1)
        regime_logits = self.regime_head(last_feat)  # (B, n_regimes)

        return {
            "return_pred": return_pred,
            "regime_logits": regime_logits,
        }

    def get_gate_statistics(self, features: torch.Tensor) -> List[Dict[str, float]]:
        """获取门控统计 | Get gate statistics"""
        B, S, F = features.shape
        x = self.input_proj(features)
        x = x + self.pos_embed[:, :S, :]

        stats = []
        for block in self.ddl_blocks:
            gate_values = block.get_gate_values(x)
            stats.append({
                "mean": gate_values.mean().item(),
                "std": gate_values.std().item(),
                "min": gate_values.min().item(),
                "max": gate_values.max().item(),
            })
            x = block(x)
        return stats


# ============================================================
# MoE 因子路由器 | MoE Factor Router
# ============================================================

class MoEFactorRouter(nn.Module):
    """
    使用 DDL 残差的混合专家因子路由模型 | MoE Factor Router with DDL Residual

    将 DDL 的门控 delta 机制用于 MoE 的因子路由：
    - 门控 g(x) 决定激活哪些专家（因子）
    - 每个专家是一个独立的因子计算模块
    - DDL 残差确保路由过程中的特征稳定性

    Uses DDL gated delta for MoE factor routing:
    - Gate g(x) determines which experts (factors) to activate
    - Each expert is an independent factor computation module
    - DDL residual ensures feature stability during routing

    Args:
        embed_dim: 嵌入维度 | Embedding dimension
        n_experts: 专家（因子）数量 | Number of experts (factors)
        expert_hidden: 每个专家的隐藏层维度 | Hidden dimension per expert
        gate_hidden_dim: 门控隐藏维度 | Gate hidden dimension
        top_k: 激活的专家数 | Number of experts to activate
        dropout: Dropout 率 | Dropout rate
    """

    def __init__(
        self,
        embed_dim: int = 128,
        n_experts: int = 8,
        expert_hidden: int = 256,
        gate_hidden_dim: int = 64,
        top_k: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.embed_dim = embed_dim

        # DDL 门控（用于路由决策）| DDL gate (for routing decisions)
        self.route_gate = GatedDeltaGate(
            embed_dim=embed_dim,
            hidden_dim=gate_hidden_dim,
            activation="sigmoid",
            dropout=dropout,
        )

        # 路由 logits 网络 | Routing logits network
        self.route_net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, n_experts),
        )

        # 专家网络（因子计算模块）| Expert networks (factor computation modules)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, expert_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(expert_hidden, embed_dim),
            )
            for _ in range(n_experts)
        ])

        # DDL target 映射（用于特征修正）| DDL target mapping (for feature correction)
        self.target_fn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, embed_dim),
        )

        # 输出归一化 | Output normalization
        self.output_norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        MoE 因子路由前向传播 | MoE factor routing forward pass

        Args:
            x: (B, embed_dim) 输入特征 | Input features

        Returns:
            Dictionary with:
                'output': (B, embed_dim) MoE 输出 | MoE output
                'gate_values': (B, embed_dim) 门控值 | Gate values
                'routing_weights': (B, n_experts) 路由权重 | Routing weights
        """
        B = x.shape[0]

        # 计算门控值 | Compute gate values
        gate_values = self.route_gate(x)  # (B, D)

        # 计算路由 logits | Compute routing logits
        route_logits = self.route_net(x)  # (B, n_experts)

        # Top-k 路由 | Top-k routing
        topk_weights, topk_indices = route_logits.topk(self.top_k, dim=-1)
        topk_weights = F.softmax(topk_weights, dim=-1)  # (B, top_k)

        # 计算 DDL delta | Compute DDL delta
        target = self.target_fn(x)  # (B, D)
        delta = target - x  # (B, D)
        gated_delta = gate_values * delta  # (B, D)

        # 专家计算 | Expert computation
        expert_outputs = torch.zeros(B, self.embed_dim, device=x.device)
        for k in range(self.top_k):
            indices = topk_indices[:, k]  # (B,)
            weights = topk_weights[:, k].unsqueeze(-1)  # (B, 1)

            # 对每个样本选择对应的专家 | Select corresponding expert for each sample
            for b in range(B):
                expert_out = self.experts[indices[b]](x[b:b+1])
                expert_outputs[b:b+1] += weights[b:b+1] * expert_out

        # DDL 残差组合 | DDL residual combination
        # output = x + g(x) * (target(x) - x) + expert(x)
        output = x + gated_delta + expert_outputs
        output = self.output_norm(output)

        return {
            "output": output,
            "gate_values": gate_values,
            "routing_weights": F.softmax(route_logits, dim=-1),
        }
