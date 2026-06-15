"""
DDL 训练脚本 | DDL Training Script

完整的 Deep Delta Learning 训练流程，包含：
- 命令行参数解析 | Argument parsing
- DDL / 标准 Transformer 模型构建 | DDL / standard Transformer model construction
- 数据加载 | Data loading
- 训练循环（含门控监控）| Training loop with gate monitoring
- 学习率调度（余弦退火 + 预热）| LR scheduling (cosine annealing + warmup)
- 梯度裁剪 | Gradient clipping
- 检查点保存与恢复 | Checkpoint saving and resuming

用法 | Usage:
    python train.py --config configs/default.yaml
    python train.py --config configs/default.yaml --model-type standard
"""

import argparse
import math
import os
import sys
import time
from typing import Any, Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import yaml

from models.ddl_transformer import DDLModel, StandardTransformer
from data.dataset import build_lm_dataloader
from loss.lm_loss import LMLoss
from utils.utils import (
    setup_logger,
    MetricTracker,
    Timer,
    save_checkpoint,
    load_checkpoint,
    count_parameters,
    format_param_count,
    compute_flops,
)


def parse_args() -> argparse.Namespace:
    """解析命令行参数 | Parse command-line arguments"""
    parser = argparse.ArgumentParser(description="DDL Training | DDL 训练")

    # 配置文件 | Config file
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="训练配置文件路径 | Path to training config file",
    )

    # 模型类型覆盖 | Model type override
    parser.add_argument(
        "--model-type",
        type=str,
        default=None,
        choices=["ddl_transformer", "standard_transformer"],
        help="模型类型（覆盖配置文件）| Model type (overrides config)",
    )

    # 输出目录 | Output directory
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="输出目录（覆盖配置文件）| Output directory (overrides config)",
    )

    # 训练参数覆盖 | Training parameter overrides
    parser.add_argument("--batch-size", type=int, default=None, help="批次大小 | Batch size")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数 | Training epochs")
    parser.add_argument("--lr", type=float, default=None, help="学习率 | Learning rate")

    # 恢复训练 | Resume training
    parser.add_argument(
        "--resume",
        type=str,
        default="",
        help="恢复训练的检查点路径 | Checkpoint path to resume training",
    )

    return parser.parse_args()


def load_config(args: argparse.Namespace) -> Dict[str, Any]:
    """
    加载并合并配置文件 | Load and merge config file

    命令行参数优先级高于配置文件。
    Command-line arguments override config file values.
    """
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if args.model_type is not None:
        config["model"]["type"] = args.model_type
    if args.output_dir is not None:
        config["logging"]["output_dir"] = args.output_dir
    if args.batch_size is not None:
        config["train"]["batch_size"] = args.batch_size
    if args.epochs is not None:
        config["train"]["epochs"] = args.epochs
    if args.lr is not None:
        config["train"]["lr"] = args.lr

    return config


class CosineWarmupScheduler:
    """
    带预热的余弦退火学习率调度器 | Cosine Annealing LR Scheduler with Warmup

    先线性预热到基础学习率，然后余弦退火到最低学习率。
    First linear warmup to base LR, then cosine annealing to minimum LR.

    Args:
        optimizer: PyTorch 优化器 | PyTorch optimizer
        base_lr: 基础学习率 | Base learning rate
        min_lr: 最低学习率 | Minimum learning rate
        warmup_epochs: 预热轮数 | Warmup epochs
        total_epochs: 总训练轮数 | Total training epochs
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        base_lr: float,
        min_lr: float,
        warmup_epochs: int,
        total_epochs: int,
    ):
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs

    def step(self, epoch: int):
        """更新学习率 | Update learning rate"""
        if epoch < self.warmup_epochs:
            # 线性预热 | Linear warmup
            lr = self.base_lr * epoch / max(self.warmup_epochs, 1)
        else:
            # 余弦退火 | Cosine annealing
            progress = (epoch - self.warmup_epochs) / max(
                self.total_epochs - self.warmup_epochs, 1
            )
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (
                1.0 + math.cos(math.pi * progress)
            )

        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        return lr


def build_model(config: Dict[str, Any], device: torch.device) -> nn.Module:
    """
    构建语言模型 | Build language model

    根据配置构建 DDL 模型或标准 Transformer 基线。
    Builds DDL model or standard Transformer baseline based on config.

    Args:
        config: 完整配置字典 | Full config dictionary
        device: 目标设备 | Target device

    Returns:
        Language model on device
    """
    model_cfg = config["model"]
    model_type = model_cfg.get("type", "ddl_transformer")

    common_kwargs = dict(
        vocab_size=model_cfg["vocab_size"],
        embed_dim=model_cfg["embed_dim"],
        depth=model_cfg["depth"],
        num_heads=model_cfg["num_heads"],
        mlp_ratio=model_cfg["mlp_ratio"],
        max_seq_len=model_cfg["max_seq_len"],
        dropout=model_cfg.get("dropout", 0.1),
    )

    if model_type == "ddl_transformer":
        model = DDLModel(
            **common_kwargs,
            gate_hidden_dim=model_cfg.get("gate_hidden_dim", 128),
            gate_activation=model_cfg.get("gate_activation", "sigmoid"),
            target_type=model_cfg.get("target_type", "mlp"),
        )
    elif model_type == "standard_transformer":
        model = StandardTransformer(**common_kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model = model.to(device)
    return model


@torch.no_grad()
def evaluate_perplexity(
    model: nn.Module,
    data_loader: DataLoader,
    loss_fn: LMLoss,
    device: torch.device,
) -> Dict[str, float]:
    """
    评估模型困惑度 | Evaluate model perplexity

    Args:
        model: 语言模型 | Language model
        data_loader: 评估数据加载器 | Evaluation data loader
        loss_fn: 损失函数 | Loss function
        device: 计算设备 | Compute device

    Returns:
        Dictionary with 'loss', 'perplexity', 'accuracy'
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


def train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    loss_fn: LMLoss,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    config: Dict[str, Any],
    logger,
    device: torch.device,
    global_step: int = 0,
) -> int:
    """
    训练一个 epoch | Train for one epoch

    Args:
        model: 语言模型 | Language model
        data_loader: 训练数据加载器 | Training data loader
        loss_fn: 损失函数 | Loss function
        optimizer: 优化器 | Optimizer
        epoch: 当前轮次 | Current epoch
        config: 训练配置 | Training config
        logger: 日志记录器 | Logger
        device: 训练设备 | Training device
        global_step: 全局步数 | Global step counter

    Returns:
        Updated global step counter
    """
    train_cfg = config["train"]
    print_freq = config["logging"]["print_freq"]

    model.train()
    tracker = MetricTracker()
    timer = Timer()
    timer.start()

    for batch_idx, (input_ids, target_ids) in enumerate(data_loader):
        input_ids = input_ids.to(device, non_blocking=True)
        target_ids = target_ids.to(device, non_blocking=True)

        # 前向传播 | Forward pass
        logits = model(input_ids)
        loss = loss_fn(logits, target_ids)

        # 反向传播 | Backward pass
        optimizer.zero_grad()
        loss.backward()

        # 梯度裁剪 | Gradient clipping
        if train_cfg["clip_grad"] > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["clip_grad"])

        optimizer.step()

        # 更新指标 | Update metrics
        batch_size = input_ids.size(0)
        tracker.update("loss", loss.item(), n=batch_size)
        acc = loss_fn.compute_token_accuracy(logits, target_ids)
        tracker.update("accuracy", acc, n=batch_size)
        global_step += 1

        # 日志输出 | Log output
        if batch_idx % print_freq == 0:
            elapsed = timer.stop()
            lr = optimizer.param_groups[0]["lr"]
            logger.info(
                f"Epoch [{epoch}] Step [{batch_idx}/{len(data_loader)}] "
                f"Loss: {loss.item():.4f} Acc: {acc:.1f}% "
                f"LR: {lr:.6f} Time: {elapsed:.1f}s"
            )
            timer.start()

    return global_step


def monitor_gates(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    logger,
    epoch: int,
):
    """
    监控 DDL 门控值分布 | Monitor DDL gate value distribution

    在每个 epoch 结束时采样门控值，记录每层的门控均值。
    Samples gate values at end of each epoch, logs per-layer gate means.

    Args:
        model: DDL 模型 | DDL model
        data_loader: 数据加载器 | Data loader
        device: 设备 | Device
        logger: 日志记录器 | Logger
        epoch: 当前轮次 | Current epoch
    """
    if not hasattr(model, "get_gate_statistics"):
        return

    model.eval()
    # 取一个 batch 作为样本 | Take one batch as sample
    input_ids, _ = next(iter(data_loader))
    input_ids = input_ids.to(device)

    stats = model.get_gate_statistics(input_ids)

    logger.info(f"--- Gate Statistics (Epoch {epoch}) | 门控统计 (轮次 {epoch}) ---")
    for i, layer_stats in enumerate(stats):
        logger.info(
            f"  Layer {i}: mean={layer_stats['mean']:.4f} "
            f"std={layer_stats['std']:.4f} "
            f"[{layer_stats['min']:.4f}, {layer_stats['max']:.4f}]"
        )


def main():
    """主训练函数 | Main training function"""
    args = parse_args()

    # 加载配置 | Load config
    config = load_config(args)

    # 设置随机种子 | Set random seed
    seed = config["train"].get("seed", 42)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # 设置设备 | Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 设置日志 | Setup logging
    output_dir = config["logging"]["output_dir"]
    logger = setup_logger(output_dir)

    model_type = config["model"]["type"]
    logger.info("=" * 60)
    logger.info(f"DDL Training | DDL 训练 - Model: {model_type}")
    logger.info("=" * 60)
    logger.info(f"Config: {args.config}")
    logger.info(f"Device: {device}")
    logger.info(f"Model type: {model_type}")
    logger.info(f"Embed dim: {config['model']['embed_dim']}")
    logger.info(f"Depth: {config['model']['depth']}")
    logger.info(f"Heads: {config['model']['num_heads']}")
    logger.info(f"Batch size: {config['train']['batch_size']}")
    logger.info(f"Epochs: {config['train']['epochs']}")
    logger.info(f"Learning rate: {config['train']['lr']}")

    # 构建模型 | Build model
    model = build_model(config, device)

    total_params = count_parameters(model)
    trainable_params = count_parameters(model, trainable_only=True)
    logger.info(f"Total parameters: {format_param_count(total_params)}")
    logger.info(f"Trainable parameters: {format_param_count(trainable_params)}")

    # 估算 FLOPs | Estimate FLOPs
    seq_len = config["data"].get("seq_len", 128)
    flops = compute_flops(model, seq_len)
    logger.info(f"Estimated FLOPs per sample: {format_param_count(int(flops))}")

    # 构建数据加载器 | Build data loaders
    logger.info("Building data loaders... | 构建数据加载器...")
    train_loader = build_lm_dataloader(config, is_train=True)
    eval_config = dict(config)
    eval_loader = build_lm_dataloader(eval_config, is_train=False)
    logger.info(f"Train batches: {len(train_loader)}, Eval batches: {len(eval_loader)}")

    # 构建损失函数 | Build loss function
    loss_fn = LMLoss().to(device)

    # 构建优化器 | Build optimizer
    train_cfg = config["train"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"],
        betas=(0.9, 0.999),
    )

    # 构建学习率调度器 | Build LR scheduler
    scheduler = CosineWarmupScheduler(
        optimizer=optimizer,
        base_lr=train_cfg["lr"],
        min_lr=train_cfg["min_lr"],
        warmup_epochs=train_cfg["warmup_epochs"],
        total_epochs=train_cfg["epochs"],
    )

    # 恢复训练 | Resume training
    start_epoch = 0
    global_step = 0
    best_ppl = float("inf")
    if args.resume and os.path.isfile(args.resume):
        logger.info(f"Resuming from checkpoint: {args.resume}")
        checkpoint = load_checkpoint(args.resume, model, optimizer, device=str(device))
        start_epoch = checkpoint.get("epoch", 0)
        global_step = checkpoint.get("global_step", 0)
        best_ppl = checkpoint.get("best_ppl", float("inf"))
        logger.info(f"Resumed at epoch {start_epoch}, step {global_step}")

    # === 训练循环 === Training loop ===
    logger.info("Starting training... | 开始训练...")
    save_freq = config["logging"]["save_freq"]

    for epoch in range(start_epoch, config["train"]["epochs"]):
        # 更新学习率 | Update learning rate
        current_lr = scheduler.step(epoch)

        # 训练一个 epoch | Train one epoch
        global_step = train_one_epoch(
            model=model,
            data_loader=train_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            epoch=epoch,
            config=config,
            logger=logger,
            device=device,
            global_step=global_step,
        )

        # 评估 | Evaluate
        eval_results = evaluate_perplexity(model, eval_loader, loss_fn, device)
        logger.info(
            f"Epoch [{epoch + 1}/{config['train']['epochs']}] "
            f"Eval Loss: {eval_results['loss']:.4f} "
            f"PPL: {eval_results['perplexity']:.2f} "
            f"Acc: {eval_results['accuracy']:.1f}% "
            f"LR: {current_lr:.6f}"
        )

        # DDL 门控监控 | DDL gate monitoring
        if model_type == "ddl_transformer" and (epoch + 1) % 5 == 0:
            monitor_gates(model, eval_loader, device, logger, epoch + 1)

        # 保存检查点 | Save checkpoint
        is_best = eval_results["perplexity"] < best_ppl
        if is_best:
            best_ppl = eval_results["perplexity"]

        if (epoch + 1) % save_freq == 0 or is_best:
            state = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_ppl": best_ppl,
                "config": config,
            }
            save_checkpoint(
                state,
                output_dir,
                filename=f"checkpoint_epoch{epoch + 1:04d}.pth",
                is_best=is_best,
            )

    # 保存最终模型 | Save final model
    state = {
        "epoch": config["train"]["epochs"],
        "global_step": global_step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_ppl": best_ppl,
        "config": config,
    }
    save_checkpoint(state, output_dir, filename="checkpoint_final.pth")

    logger.info(f"Training complete! Best PPL: {best_ppl:.2f} | 训练完成！最佳困惑度: {best_ppl:.2f}")


if __name__ == "__main__":
    main()
