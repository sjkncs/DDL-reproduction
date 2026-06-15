"""
DDL 量化金融评估脚本 | DDL Quantitative Finance Evaluation Script

对训练好的 DDL 金融模型进行回测评估：
- Sharpe Ratio 计算 | Sharpe Ratio computation
- 最大回撤分析 | Maximum drawdown analysis
- Regime 分类准确率 | Regime classification accuracy
- 门控行为分析 | Gate behavior analysis

注意 | Note:
    本代码仅供研究目的，不构成投资建议。
    This code is for research purposes only and does not constitute investment advice.

用法 | Usage:
    python quant/quant_evaluate.py
"""

import os
import sys
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

# 添加项目根目录到路径 | Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from quant.quant_models import (
    DDLTimeSeriesForecaster,
    MoEFactorRouter,
    generate_market_data,
)
from utils.utils import (
    setup_logger,
    load_checkpoint,
    count_parameters,
    format_param_count,
    MetricTracker,
)


def compute_sharpe_ratio(
    returns: np.ndarray,
    risk_free_rate: float = 0.0,
    annualize_factor: float = 252.0,
) -> float:
    """
    计算年化 Sharpe Ratio | Compute annualized Sharpe Ratio

    Sharpe = (mean_return - risk_free_rate) / std_return * sqrt(annualize_factor)

    Args:
        returns: 每日收益率序列 | Daily return series
        risk_free_rate: 无风险利率（年化）| Risk-free rate (annualized)
        annualize_factor: 年化因子（交易日数）| Annualization factor (trading days)

    Returns:
        Annualized Sharpe Ratio
    """
    daily_rf = risk_free_rate / annualize_factor
    excess_returns = returns - daily_rf
    if np.std(excess_returns) < 1e-10:
        return 0.0
    sharpe = np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(annualize_factor)
    return float(sharpe)


def compute_max_drawdown(returns: np.ndarray) -> float:
    """
    计算最大回撤 | Compute maximum drawdown

    最大回撤 = max(peak - trough) / peak，衡量策略的最大亏损幅度。
    Max drawdown = max(peak - trough) / peak, measuring max loss magnitude.

    Args:
        returns: 每日收益率序列 | Daily return series

    Returns:
        Maximum drawdown (negative value, e.g., -0.15 for 15% drawdown)
    """
    cumulative = np.cumprod(1 + returns)
    running_max = np.maximum.accumulate(cumulative)
    drawdowns = (cumulative - running_max) / running_max
    return float(np.min(drawdowns))


def compute_sortino_ratio(
    returns: np.ndarray,
    risk_free_rate: float = 0.0,
    annualize_factor: float = 252.0,
) -> float:
    """
    计算 Sortino Ratio | Compute Sortino Ratio

    仅使用下行波动率，对 Sharpe Ratio 的改进。
    Uses only downside volatility, an improvement over Sharpe Ratio.

    Args:
        returns: 每日收益率序列 | Daily return series
        risk_free_rate: 无风险利率 | Risk-free rate
        annualize_factor: 年化因子 | Annualization factor

    Returns:
        Sortino Ratio
    """
    daily_rf = risk_free_rate / annualize_factor
    excess = returns - daily_rf
    downside = excess[excess < 0]
    if len(downside) == 0 or np.std(downside) < 1e-10:
        return float("inf") if np.mean(excess) > 0 else 0.0
    sortino = np.mean(excess) / np.std(downside) * np.sqrt(annualize_factor)
    return float(sortino)


def compute_calmar_ratio(
    returns: np.ndarray,
    annualize_factor: float = 252.0,
) -> float:
    """
    计算 Calmar Ratio | Compute Calmar Ratio

    Calmar = 年化收益 / 最大回撤
    Calmar = annualized return / max drawdown

    Args:
        returns: 每日收益率序列 | Daily return series
        annualize_factor: 年化因子 | Annualization factor

    Returns:
        Calmar Ratio
    """
    annualized_return = np.mean(returns) * annualize_factor
    max_dd = abs(compute_max_drawdown(returns))
    if max_dd < 1e-10:
        return float("inf") if annualized_return > 0 else 0.0
    return float(annualized_return / max_dd)


def backtest_forecaster(
    model: DDLTimeSeriesForecaster,
    features: np.ndarray,
    returns: np.ndarray,
    regime_labels: np.ndarray,
    device: torch.device,
    logger,
) -> Dict[str, float]:
    """
    回测 DDL 预测器 | Backtest DDL forecaster

    使用模型预测生成交易信号，计算回测指标。
    Generates trading signals from model predictions and computes backtest metrics.

    Args:
        model: DDL 预测模型 | DDL forecaster model
        features: (N, seq_len, n_features) 市场特征 | Market features
        returns: (N,) 实际收益率 | Actual returns
        regime_labels: (N,) regime 标签 | Regime labels
        device: 计算设备 | Compute device
        logger: 日志记录器 | Logger

    Returns:
        Dictionary of backtest metrics
    """
    model.eval()

    # 分批预测 | Batch prediction
    all_preds = []
    all_regime_preds = []
    batch_size = 64

    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            end = min(start + batch_size, len(features))
            batch_feat = torch.FloatTensor(features[start:end]).to(device)

            output = model(batch_feat)
            preds = output["return_pred"].squeeze(-1).cpu().numpy()
            regime_preds = output["regime_logits"].argmax(dim=-1).cpu().numpy()

            all_preds.extend(preds)
            all_regime_preds.extend(regime_preds)

    all_preds = np.array(all_preds)
    all_regime_preds = np.array(all_regime_preds)

    # 生成交易信号：预测收益为正时做多，为负时做空
    # Trading signal: long when predicted return > 0, short when < 0
    signals = np.sign(all_preds)

    # 策略收益 = 信号 * 实际收益 | Strategy return = signal * actual return
    strategy_returns = signals * returns

    # 计算指标 | Compute metrics
    metrics = {
        "sharpe_ratio": compute_sharpe_ratio(strategy_returns),
        "sortino_ratio": compute_sortino_ratio(strategy_returns),
        "max_drawdown": compute_max_drawdown(strategy_returns),
        "calmar_ratio": compute_calmar_ratio(strategy_returns),
        "annual_return": float(np.mean(strategy_returns) * 252),
        "regime_accuracy": float(100.0 * np.mean(all_regime_preds == regime_labels)),
        "signal_correlation": float(np.corrcoef(all_preds, returns)[0, 1]) if len(all_preds) > 1 else 0.0,
        "total_trades": int(np.sum(signals != 0)),
        "win_rate": float(np.mean(strategy_returns[strategy_returns != 0] > 0)) if np.sum(signals != 0) > 0 else 0.0,
    }

    # 基准策略（买入持有）| Benchmark (buy and hold)
    benchmark_sharpe = compute_sharpe_ratio(returns)
    metrics["benchmark_sharpe"] = benchmark_sharpe

    return metrics


def print_backtest_report(metrics: Dict[str, float], logger):
    """
    打印回测报告 | Print backtest report

    Args:
        metrics: 回测指标 | Backtest metrics
        logger: 日志记录器 | Logger
    """
    logger.info("")
    logger.info("=" * 60)
    logger.info("  Backtest Report | 回测报告")
    logger.info("=" * 60)
    logger.info(f"  {'Metric':<30} {'Value':>15}")
    logger.info(f"  {'-' * 45}")
    logger.info(f"  {'Sharpe Ratio':<30} {metrics['sharpe_ratio']:>14.3f}")
    logger.info(f"  {'Sortino Ratio':<30} {metrics['sortino_ratio']:>14.3f}")
    logger.info(f"  {'Calmar Ratio':<30} {metrics['calmar_ratio']:>14.3f}")
    logger.info(f"  {'Max Drawdown':<30} {metrics['max_drawdown']:>14.3f}")
    logger.info(f"  {'Annual Return':<30} {metrics['annual_return']:>13.2%}")
    logger.info(f"  {'Regime Accuracy':<30} {metrics['regime_accuracy']:>13.1f}%")
    logger.info(f"  {'Signal Correlation (IC)':<30} {metrics['signal_correlation']:>14.4f}")
    logger.info(f"  {'Win Rate':<30} {metrics['win_rate']:>13.1%}")
    logger.info(f"  {'Total Trades':<30} {metrics['total_trades']:>15d}")
    logger.info(f"  {'Benchmark Sharpe (B&H)':<30} {metrics['benchmark_sharpe']:>14.3f}")
    logger.info("=" * 60)


def main():
    """主评估函数 | Main evaluation function"""
    print("=" * 60)
    print("DDL Quant Finance Evaluation | DDL 量化金融评估")
    print("注意：仅供研究目的 | Note: For research purposes only")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = "./output/quant_eval"
    os.makedirs(output_dir, exist_ok=True)
    logger = setup_logger(output_dir, name="quant_eval")

    # 生成测试数据 | Generate test data
    logger.info("Generating test data... | 生成测试数据...")
    features, returns, regime_labels = generate_market_data(
        n_samples=1000,
        seq_len=60,
        n_features=20,
        n_regimes=4,
        seed=123,
    )

    # 构建模型 | Build model
    model = DDLTimeSeriesForecaster(
        n_features=20,
        embed_dim=128,
        depth=4,
        num_heads=4,
        gate_hidden_dim=64,
        n_regimes=4,
    ).to(device)

    n_params = count_parameters(model)
    logger.info(f"Model parameters: {format_param_count(n_params)}")

    # 加载检查点（如果存在）| Load checkpoint if available
    ckpt_path = "./output/quant/forecaster_checkpoint.pth"
    if os.path.exists(ckpt_path):
        logger.info(f"Loading checkpoint: {ckpt_path}")
        load_checkpoint(ckpt_path, model, device=str(device))
    else:
        logger.warning("No checkpoint found, using random weights | 未找到检查点，使用随机权重")

    # 回测 | Backtest
    logger.info("\nRunning backtest... | 运行回测...")
    metrics = backtest_forecaster(model, features, returns, regime_labels, device, logger)

    # 打印报告 | Print report
    print_backtest_report(metrics, logger)

    # 门控行为分析 | Gate behavior analysis
    logger.info("\nGate Behavior Analysis | 门控行为分析")
    logger.info("-" * 40)

    model.eval()
    with torch.no_grad():
        sample = torch.FloatTensor(features[:32]).to(device)
        gate_stats = model.get_gate_statistics(sample)

    for i, stats in enumerate(gate_stats):
        logger.info(
            f"  Block {i}: mean={stats['mean']:.4f} "
            f"std={stats['std']:.4f} "
            f"[{stats['min']:.4f}, {stats['max']:.4f}]"
        )

    logger.info("\nEvaluation complete! | 评估完成！")


if __name__ == "__main__":
    main()
