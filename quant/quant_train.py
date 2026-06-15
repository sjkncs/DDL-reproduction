"""
DDL 量化金融训练脚本 | DDL Quantitative Finance Training Script

使用模拟市场数据训练 DDL 时间序列预测器和 MoE 因子路由模型。
Trains DDL time series forecaster and MoE factor router using simulated market data.

注意 | Note:
    本代码仅供研究目的，不构成投资建议。
    This code is for research purposes only and does not constitute investment advice.

用法 | Usage:
    python quant/quant_train.py
"""

import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

# 添加项目根目录到路径 | Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from quant.quant_models import (
    DDLTimeSeriesForecaster,
    MoEFactorRouter,
    generate_market_data,
)
from utils.utils import setup_logger, MetricTracker, Timer, save_checkpoint


def train_forecaster(
    model: DDLTimeSeriesForecaster,
    train_loader: DataLoader,
    val_features: torch.Tensor,
    val_returns: torch.Tensor,
    val_regimes: torch.Tensor,
    device: torch.device,
    epochs: int = 30,
    lr: float = 3e-4,
    logger=None,
):
    """
    训练 DDL 时间序列预测器 | Train DDL time series forecaster

    联合训练收益预测（MSE）和 regime 分类（交叉熵）。
    Jointly trains return prediction (MSE) and regime classification (CE).

    Args:
        model: DDL 预测模型 | DDL forecaster model
        train_loader: 训练数据加载器 | Training data loader
        val_features: 验证特征 | Validation features
        val_returns: 验证收益 | Validation returns
        val_regimes: 验证 regime 标签 | Validation regime labels
        device: 训练设备 | Training device
        epochs: 训练轮数 | Number of epochs
        lr: 学习率 | Learning rate
        logger: 日志记录器 | Logger
    """
    if logger is None:
        logger = print

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    return_criterion = nn.MSELoss()
    regime_criterion = nn.CrossEntropyLoss()

    val_features = val_features.to(device)
    val_returns = val_returns.to(device)
    val_regimes = val_regimes.to(device)

    best_val_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        tracker = MetricTracker()
        timer = Timer()
        timer.start()

        for features, returns, regimes in train_loader:
            features = features.to(device)
            returns = returns.to(device)
            regimes = regimes.to(device)

            # 前向传播 | Forward pass
            output = model(features)
            return_pred = output["return_pred"].squeeze(-1)
            regime_logits = output["regime_logits"]

            # 联合损失 | Joint loss
            return_loss = return_criterion(return_pred, returns)
            regime_loss = regime_criterion(regime_logits, regimes)
            loss = return_loss + 0.5 * regime_loss

            # 反向传播 | Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            tracker.update("loss", loss.item(), n=features.size(0))
            tracker.update("return_loss", return_loss.item(), n=features.size(0))
            tracker.update("regime_loss", regime_loss.item(), n=features.size(0))

        scheduler.step()

        # 验证 | Validation
        model.eval()
        with torch.no_grad():
            val_output = model(val_features)
            val_return_loss = return_criterion(val_output["return_pred"].squeeze(-1), val_returns)
            val_regime_loss = regime_criterion(val_output["regime_logits"], val_regimes)
            val_loss = val_return_loss + 0.5 * val_regime_loss

            # Regime 准确率 | Regime accuracy
            regime_preds = val_output["regime_logits"].argmax(dim=-1)
            regime_acc = 100.0 * (regime_preds == val_regimes).float().mean().item()

        elapsed = timer.stop()
        if isinstance(logger, type(print)):
            logger(
                f"Epoch [{epoch + 1}/{epochs}] "
                f"Train Loss: {tracker.get_average('loss'):.4f} "
                f"Val Loss: {val_loss.item():.4f} "
                f"Regime Acc: {regime_acc:.1f}% "
                f"Time: {elapsed:.1f}s"
            )
        else:
            logger.info(
                f"Epoch [{epoch + 1}/{epochs}] "
                f"Train Loss: {tracker.get_average('loss'):.4f} "
                f"Val Loss: {val_loss.item():.4f} "
                f"Regime Acc: {regime_acc:.1f}% "
                f"Time: {elapsed:.1f}s"
            )

        if val_loss.item() < best_val_loss:
            best_val_loss = val_loss.item()

    return model, best_val_loss


def train_moe_router(
    model: MoEFactorRouter,
    train_data: torch.Tensor,
    device: torch.device,
    epochs: int = 20,
    lr: float = 3e-4,
    logger=None,
):
    """
    训练 MoE 因子路由器（自监督）| Train MoE factor router (self-supervised)

    使用重构损失训练 MoE 路由器：模型需要将输入特征通过 MoE 路由后重构。
    Uses reconstruction loss: model must reconstruct input features after MoE routing.

    Args:
        model: MoE 路由器模型 | MoE router model
        train_data: (N, D) 训练特征 | Training features
        device: 训练设备 | Training device
        epochs: 训练轮数 | Number of epochs
        lr: 学习率 | Learning rate
        logger: 日志记录器 | Logger
    """
    if logger is None:
        logger = print

    # 重构头 | Reconstruction head
    recon_head = nn.Linear(model.embed_dim, model.embed_dim).to(device)
    all_params = list(model.parameters()) + list(recon_head.parameters())
    optimizer = torch.optim.AdamW(all_params, lr=lr, weight_decay=0.01)

    train_data = train_data.to(device)

    for epoch in range(epochs):
        model.train()
        recon_head.train()

        # Mini-batch 训练 | Mini-batch training
        perm = torch.randperm(len(train_data))
        total_loss = 0.0
        n_batches = 0
        batch_size = 64

        for start in range(0, len(train_data), batch_size):
            end = min(start + batch_size, len(train_data))
            batch_idx = perm[start:end]
            x = train_data[batch_idx]

            # MoE 路由 | MoE routing
            moe_output = model(x)
            routed = moe_output["output"]

            # 重构损失 | Reconstruction loss
            reconstructed = recon_head(routed)
            recon_loss = F.mse_loss(reconstructed, x)

            # 路由平衡损失（鼓励均匀使用专家）
            # Routing balance loss (encourage uniform expert usage)
            routing_weights = moe_output["routing_weights"]
            expert_usage = routing_weights.mean(dim=0)  # (n_experts,)
            target_usage = torch.ones_like(expert_usage) / model.n_experts
            balance_loss = F.mse_loss(expert_usage, target_usage)

            loss = recon_loss + 0.1 * balance_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            if isinstance(logger, type(print)):
                logger(f"  MoE Epoch [{epoch + 1}/{epochs}] Loss: {avg_loss:.4f}")
            else:
                logger.info(f"  MoE Epoch [{epoch + 1}/{epochs}] Loss: {avg_loss:.4f}")


def main():
    """主训练函数 | Main training function"""
    print("=" * 60)
    print("DDL Quantitative Finance Training | DDL 量化金融训练")
    print("注意：仅供研究目的 | Note: For research purposes only")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = "./output/quant"
    os.makedirs(output_dir, exist_ok=True)
    logger = setup_logger(output_dir, name="quant_train")

    # 生成模拟市场数据 | Generate simulated market data
    logger.info("Generating market data... | 生成市场数据...")
    features, returns, regime_labels = generate_market_data(
        n_samples=5000,
        seq_len=60,
        n_features=20,
        n_regimes=4,
    )

    # 80/20 分割 | 80/20 split
    split = int(0.8 * len(features))
    perm = np.random.permutation(len(features))
    train_idx, val_idx = perm[:split], perm[split:]

    # 转换为 tensor | Convert to tensors
    train_features = torch.FloatTensor(features[train_idx])
    train_returns = torch.FloatTensor(returns[train_idx])
    train_regimes = torch.LongTensor(regime_labels[train_idx])

    val_features = torch.FloatTensor(features[val_idx])
    val_returns = torch.FloatTensor(returns[val_idx])
    val_regimes = torch.LongTensor(regime_labels[val_idx])

    # 构建 DataLoader | Build DataLoader
    train_dataset = TensorDataset(train_features, train_returns, train_regimes)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    # ========================================
    # 阶段 1: 训练 DDL 时间序列预测器
    # Phase 1: Train DDL time series forecaster
    # ========================================
    logger.info("\nPhase 1: Training DDL Forecaster | 阶段 1: 训练 DDL 预测器")
    logger.info("-" * 50)

    forecaster = DDLTimeSeriesForecaster(
        n_features=20,
        embed_dim=128,
        depth=4,
        num_heads=4,
        gate_hidden_dim=64,
        n_regimes=4,
    ).to(device)

    from utils.utils import count_parameters, format_param_count
    n_params = count_parameters(forecaster)
    logger.info(f"Forecaster parameters: {format_param_count(n_params)}")

    forecaster, best_val_loss = train_forecaster(
        forecaster, train_loader,
        val_features, val_returns, val_regimes,
        device, epochs=30, lr=3e-4, logger=logger,
    )

    # 门控统计 | Gate statistics
    forecaster.eval()
    with torch.no_grad():
        gate_stats = forecaster.get_gate_statistics(val_features[:32].to(device))
    logger.info("Gate statistics after training | 训练后门控统计:")
    for i, stats in enumerate(gate_stats):
        logger.info(f"  Block {i}: mean={stats['mean']:.4f} std={stats['std']:.4f}")

    # 保存模型 | Save model
    save_checkpoint(
        {"model": forecaster.state_dict(), "best_val_loss": best_val_loss},
        output_dir,
        "forecaster_checkpoint.pth",
    )

    # ========================================
    # 阶段 2: 训练 MoE 因子路由器
    # Phase 2: Train MoE factor router
    # ========================================
    logger.info("\nPhase 2: Training MoE Factor Router | 阶段 2: 训练 MoE 因子路由")
    logger.info("-" * 50)

    moe_router = MoEFactorRouter(
        embed_dim=128,
        n_experts=8,
        expert_hidden=256,
        gate_hidden_dim=64,
        top_k=2,
    ).to(device)

    n_params_moe = count_parameters(moe_router)
    logger.info(f"MoE Router parameters: {format_param_count(n_params_moe)}")

    # 使用最后一个时间步的特征 | Use last timestep features
    last_step_features = train_features[:, -1, :]
    train_moe_router(moe_router, last_step_features, device, epochs=20, lr=3e-4, logger=logger)

    save_checkpoint(
        {"model": moe_router.state_dict()},
        output_dir,
        "moe_router_checkpoint.pth",
    )

    logger.info("\nTraining complete! | 训练完成！")


if __name__ == "__main__":
    main()
