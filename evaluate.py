"""
DDL 评估脚本 | DDL Evaluation Script

支持以下评估方式：
1. 困惑度评估 | Perplexity evaluation
2. DDL vs 标准 Transformer 对比表 | DDL-vs-standard comparison table
3. 门控分布可视化 | Gate distribution visualization

用法 | Usage:
    python evaluate.py --checkpoint-ddl ./output/ddl_checkpoint.pth \
                       --checkpoint-std ./output/std_checkpoint.pth \
                       --config configs/default.yaml
"""

import argparse
import math
import os
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import yaml

from models.ddl_transformer import DDLModel, StandardTransformer
from data.dataset import build_lm_dataloader
from loss.lm_loss import LMLoss
from utils.utils import (
    setup_logger,
    load_checkpoint,
    count_parameters,
    format_param_count,
    compute_flops,
    analyze_gate_distribution,
)


def parse_args() -> argparse.Namespace:
    """解析命令行参数 | Parse command-line arguments"""
    parser = argparse.ArgumentParser(description="DDL Evaluation | DDL 评估")

    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="配置文件路径 | Path to config file",
    )
    parser.add_argument(
        "--checkpoint-ddl",
        type=str,
        default=None,
        help="DDL 模型检查点路径 | DDL model checkpoint path",
    )
    parser.add_argument(
        "--checkpoint-std",
        type=str,
        default=None,
        help="标准 Transformer 检查点路径 | Standard Transformer checkpoint path",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./eval_output",
        help="评估输出目录 | Evaluation output directory",
    )
    parser.add_argument(
        "--gate-bins",
        type=int,
        default=50,
        help="门控分布直方图 bin 数 | Gate distribution histogram bins",
    )

    return parser.parse_args()


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    data_loader,
    loss_fn: LMLoss,
    device: torch.device,
) -> Dict[str, float]:
    """
    评估单个模型 | Evaluate a single model

    Args:
        model: 语言模型 | Language model
        data_loader: 评估数据加载器 | Evaluation data loader
        loss_fn: 损失函数 | Loss function
        device: 计算设备 | Compute device

    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    total_correct = 0

    for input_ids, target_ids in data_loader:
        input_ids = input_ids.to(device, non_blocking=True)
        target_ids = target_ids.to(device, non_blocking=True)

        logits = model(input_ids)
        loss = loss_fn(logits, target_ids)
        acc = loss_fn.compute_token_accuracy(logits, target_ids)

        batch_tokens = input_ids.numel()
        total_loss += loss.item() * batch_tokens
        total_tokens += batch_tokens
        total_correct += acc * batch_tokens / 100.0

    avg_loss = total_loss / max(total_tokens, 1)
    perplexity = loss_fn.compute_perplexity(avg_loss)
    avg_accuracy = 100.0 * total_correct / max(total_tokens, 1)

    return {
        "loss": avg_loss,
        "perplexity": perplexity,
        "accuracy": avg_accuracy,
    }


def build_both_models(config: dict, device: torch.device):
    """
    构建 DDL 和标准模型 | Build DDL and standard models

    Args:
        config: 配置字典 | Config dictionary
        device: 目标设备 | Target device

    Returns:
        (ddl_model, std_model) tuple
    """
    model_cfg = config["model"]
    common_kwargs = dict(
        vocab_size=model_cfg["vocab_size"],
        embed_dim=model_cfg["embed_dim"],
        depth=model_cfg["depth"],
        num_heads=model_cfg["num_heads"],
        mlp_ratio=model_cfg["mlp_ratio"],
        max_seq_len=model_cfg["max_seq_len"],
        dropout=model_cfg.get("dropout", 0.1),
    )

    # DDL 模型 | DDL model
    ddl_model = DDLModel(
        **common_kwargs,
        gate_hidden_dim=model_cfg.get("gate_hidden_dim", 128),
        gate_activation=model_cfg.get("gate_activation", "sigmoid"),
        target_type=model_cfg.get("target_type", "mlp"),
    ).to(device)

    # 标准 Transformer | Standard Transformer
    std_model = StandardTransformer(**common_kwargs).to(device)

    return ddl_model, std_model


def print_comparison_table(
    ddl_results: Dict[str, float],
    std_results: Dict[str, float],
    ddl_params: int,
    std_params: int,
    ddl_flops: float,
    std_flops: float,
    logger,
):
    """
    打印 DDL vs 标准对比表 | Print DDL vs Standard comparison table

    Args:
        ddl_results: DDL 模型评估结果 | DDL model evaluation results
        std_results: 标准模型评估结果 | Standard model evaluation results
        ddl_params: DDL 模型参数量 | DDL model parameter count
        std_params: 标准模型参数量 | Standard model parameter count
        ddl_flops: DDL 模型 FLOPs | DDL model FLOPs
        std_flops: 标准模型 FLOPs | Standard model FLOPs
        logger: 日志记录器 | Logger
    """
    logger.info("")
    logger.info("=" * 70)
    logger.info("  DDL vs Standard Transformer Comparison | DDL 与标准 Transformer 对比")
    logger.info("=" * 70)
    logger.info(f"  {'Metric':<25} {'DDL':>15} {'Standard':>15} {'Delta':>12}")
    logger.info(f"  {'-' * 67}")

    # 困惑度 | Perplexity
    ppl_delta = std_results["perplexity"] - ddl_results["perplexity"]
    logger.info(
        f"  {'Perplexity (↓)':<25} "
        f"{ddl_results['perplexity']:>14.2f} "
        f"{std_results['perplexity']:>14.2f} "
        f"{ppl_delta:>+11.2f}"
    )

    # 交叉熵损失 | Cross-entropy loss
    loss_delta = std_results["loss"] - ddl_results["loss"]
    logger.info(
        f"  {'CE Loss (↓)':<25} "
        f"{ddl_results['loss']:>14.4f} "
        f"{std_results['loss']:>14.4f} "
        f"{loss_delta:>+11.4f}"
    )

    # Token 准确率 | Token accuracy
    acc_delta = ddl_results["accuracy"] - std_results["accuracy"]
    logger.info(
        f"  {'Token Accuracy (↑)':<25} "
        f"{ddl_results['accuracy']:>13.1f}% "
        f"{std_results['accuracy']:>13.1f}% "
        f"{acc_delta:>+10.1f}%"
    )

    # 参数量 | Parameter count
    logger.info(
        f"  {'Parameters':<25} "
        f"{format_param_count(ddl_params):>15} "
        f"{format_param_count(std_params):>15} "
        f"{ddl_params - std_params:>+12d}"
    )

    # FLOPs
    logger.info(
        f"  {'FLOPs (est.)':<25} "
        f"{format_param_count(int(ddl_flops)):>15} "
        f"{format_param_count(int(std_flops)):>15}"
    )

    logger.info("=" * 70)


def visualize_gate_distribution(
    model: DDLModel,
    data_loader,
    device: torch.device,
    output_dir: str,
    num_bins: int = 50,
    logger=None,
):
    """
    门控分布可视化 | Gate Distribution Visualization

    生成每层门控值分布的直方图和热图。
    Generates histograms and heatmaps of per-layer gate value distributions.

    Args:
        model: DDL 模型 | DDL model
        data_loader: 数据加载器 | Data loader
        device: 设备 | Device
        output_dir: 输出目录 | Output directory
        num_bins: 直方图 bin 数 | Histogram bin count
        logger: 日志记录器 | Logger
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        if logger:
            logger.warning("matplotlib not available, skipping gate visualization | 无法可视化门控分布")
        return

    model.eval()

    # 获取一个 batch | Get one batch
    input_ids, _ = next(iter(data_loader))
    input_ids = input_ids.to(device)

    # 收集门控统计 | Collect gate statistics
    gate_stats = model.get_gate_statistics(input_ids)

    if not gate_stats:
        if logger:
            logger.warning("No gate statistics available | 无法获取门控统计")
        return

    # 绘制门控分布直方图 | Plot gate distribution histogram
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle("DDL Gate Value Distribution per Layer\n门控值分布", fontsize=14)

    n_layers = len(gate_stats)
    n_plots = min(n_layers, 6)  # 最多显示 6 层 | Show at most 6 layers

    for i in range(n_plots):
        ax = axes[i // 3][i % 3]
        stats = gate_stats[i]

        # 绘制均值和标准差的条形图 | Plot mean and std as bar chart
        mean_val = stats["mean"]
        std_val = stats["std"]
        ax.bar(["mean", "std"], [mean_val, std_val], color=["#2ecc71", "#3498db"])
        ax.set_ylim(0, 1)
        ax.set_title(f"Layer {i}")
        ax.set_ylabel("Gate Value")
        ax.text(0, mean_val + 0.02, f"{mean_val:.3f}", ha="center", fontsize=9)
        ax.text(1, std_val + 0.02, f"{std_val:.3f}", ha="center", fontsize=9)

    # 隐藏多余子图 | Hide extra subplots
    for i in range(n_plots, 6):
        axes[i // 3][i % 3].set_visible(False)

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(os.path.join(output_dir, "gate_distribution.png"), dpi=150)
    plt.close(fig)

    # 绘制层间门控均值折线图 | Plot layer-wise gate mean line chart
    fig, ax = plt.subplots(figsize=(10, 6))
    layer_means = [s["mean"] for s in gate_stats]
    layer_stds = [s["std"] for s in gate_stats]
    layers = list(range(len(gate_stats)))

    ax.plot(layers, layer_means, "o-", color="#2ecc71", linewidth=2, label="Mean Gate Value")
    ax.fill_between(
        layers,
        [m - s for m, s in zip(layer_means, layer_stds)],
        [m + s for m, s in zip(layer_means, layer_stds)],
        alpha=0.2,
        color="#2ecc71",
    )
    ax.set_xlabel("Layer Index | 层索引")
    ax.set_ylabel("Gate Value | 门控值")
    ax.set_title("DDL Gate Values Across Layers\n各层门控值变化")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.savefig(os.path.join(output_dir, "gate_layers.png"), dpi=150)
    plt.close(fig)

    if logger:
        logger.info(f"Gate visualizations saved to {output_dir} | 门控可视化已保存到 {output_dir}")


def main():
    """主评估函数 | Main evaluation function"""
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    logger = setup_logger(args.output_dir, name="eval")

    logger.info("=" * 60)
    logger.info("DDL Evaluation | DDL 评估")
    logger.info("=" * 60)

    # 加载配置 | Load config
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 构建两个模型 | Build both models
    logger.info("Building models... | 构建模型...")
    ddl_model, std_model = build_both_models(config, device)

    # 加载检查点 | Load checkpoints
    if args.checkpoint_ddl and os.path.isfile(args.checkpoint_ddl):
        logger.info(f"Loading DDL checkpoint: {args.checkpoint_ddl}")
        load_checkpoint(args.checkpoint_ddl, ddl_model, device=str(device))
    else:
        logger.warning("No DDL checkpoint provided, using random weights | 无 DDL 检查点，使用随机权重")

    if args.checkpoint_std and os.path.isfile(args.checkpoint_std):
        logger.info(f"Loading Standard checkpoint: {args.checkpoint_std}")
        load_checkpoint(args.checkpoint_std, std_model, device=str(device))
    else:
        logger.warning("No Standard checkpoint provided, using random weights | 无标准模型检查点，使用随机权重")

    # 统计参数和 FLOPs | Count parameters and FLOPs
    ddl_params = count_parameters(ddl_model)
    std_params = count_parameters(std_model)
    seq_len = config["data"].get("seq_len", 128)
    ddl_flops = compute_flops(ddl_model, seq_len)
    std_flops = compute_flops(std_model, seq_len)

    logger.info(f"DDL parameters: {format_param_count(ddl_params)}")
    logger.info(f"Standard parameters: {format_param_count(std_params)}")

    # 构建评估数据 | Build evaluation data
    eval_loader = build_lm_dataloader(config, is_train=False)
    loss_fn = LMLoss().to(device)

    # 评估两个模型 | Evaluate both models
    logger.info("Evaluating DDL model... | 评估 DDL 模型...")
    ddl_results = evaluate_model(ddl_model, eval_loader, loss_fn, device)

    logger.info("Evaluating Standard model... | 评估标准模型...")
    std_results = evaluate_model(std_model, eval_loader, loss_fn, device)

    # 打印对比表 | Print comparison table
    print_comparison_table(
        ddl_results, std_results,
        ddl_params, std_params,
        ddl_flops, std_flops,
        logger,
    )

    # 门控分布可视化 | Gate distribution visualization
    logger.info("Generating gate distribution visualization... | 生成门控分布可视化...")
    visualize_gate_distribution(
        ddl_model, eval_loader, device,
        args.output_dir, args.gate_bins, logger,
    )

    logger.info("\nEvaluation complete! | 评估完成！")


if __name__ == "__main__":
    main()
