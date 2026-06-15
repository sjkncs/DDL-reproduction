"""
工具函数模块 | Utilities Module

提供训练过程中常用的工具函数，包括：
- 日志记录 | Logging
- 训练指标统计 | Training metrics tracking
- 检查点管理 | Checkpoint management
- 参数量统计 | Parameter counting
- FLOPs 估算 | FLOPs estimation
- 门控分布分析 | Gate distribution analysis

Provides commonly used utility functions for training, including:
- Logging
- Training metrics tracking
- Checkpoint management
- Parameter counting
- FLOPs estimation
- Gate distribution analysis
"""

import logging
import math
import os
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn


# ============================================================
# 日志记录 | Logging
# ============================================================

def setup_logger(output_dir: str, name: str = "ddl") -> logging.Logger:
    """
    设置日志记录器 | Setup logger

    同时输出到控制台和文件，包含时间戳和日志级别。
    Outputs to both console and file, with timestamps and log levels.

    Args:
        output_dir: 日志文件保存目录 | Log file save directory
        name: 日志记录器名称 | Logger name

    Returns:
        Configured logger instance
    """
    os.makedirs(output_dir, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # 避免重复添加 handler | Avoid adding duplicate handlers
    if logger.handlers:
        return logger

    # 控制台 handler | Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter(
        "[%(asctime)s] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    # 文件 handler | File handler
    file_handler = logging.FileHandler(
        os.path.join(output_dir, "train.log"),
        mode="a",
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_format = logging.Formatter(
        "[%(asctime)s] %(levelname)s - %(filename)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_format)
    logger.addHandler(file_handler)

    return logger


# ============================================================
# 训练指标统计 | Training Metrics Tracking
# ============================================================

class MetricTracker:
    """
    训练指标跟踪器 | Training Metrics Tracker

    跟踪滑动平均指标，支持按类别统计。
    Tracks running average metrics with support for per-category statistics.

    Usage:
        tracker = MetricTracker()
        tracker.update("loss", loss_value, n=batch_size)
        avg_loss = tracker.get_average("loss")
        tracker.reset()
    """

    def __init__(self):
        self.metrics = defaultdict(lambda: {"sum": 0.0, "count": 0})

    def update(self, name: str, value: float, n: int = 1):
        """
        更新指标 | Update metric

        Args:
            name: 指标名称 | Metric name
            value: 当前值 | Current value
            n: 样本数量 | Sample count
        """
        self.metrics[name]["sum"] += value * n
        self.metrics[name]["count"] += n

    def get_average(self, name: str) -> float:
        """获取指标平均值 | Get metric average"""
        entry = self.metrics[name]
        if entry["count"] == 0:
            return 0.0
        return entry["sum"] / entry["count"]

    def get_all_averages(self) -> Dict[str, float]:
        """获取所有指标的平均值 | Get averages for all metrics"""
        return {name: self.get_average(name) for name in self.metrics}

    def reset(self):
        """重置所有指标 | Reset all metrics"""
        self.metrics.clear()


# ============================================================
# 计时器 | Timer
# ============================================================

class Timer:
    """
    简单的计时器 | Simple Timer

    Usage:
        timer = Timer()
        timer.start()
        elapsed = timer.stop()
    """

    def __init__(self):
        self._start_time = None

    def start(self):
        """开始计时 | Start timer"""
        self._start_time = time.time()

    def stop(self) -> float:
        """停止计时并返回耗时 | Stop timer and return elapsed time in seconds"""
        if self._start_time is None:
            return 0.0
        elapsed = time.time() - self._start_time
        self._start_time = None
        return elapsed


# ============================================================
# 检查点管理 | Checkpoint Management
# ============================================================

def save_checkpoint(
    state: Dict[str, Any],
    output_dir: str,
    filename: str = "checkpoint.pth",
    is_best: bool = False,
):
    """
    保存训练检查点 | Save training checkpoint

    Args:
        state: 检查点状态字典 | Checkpoint state dict
        output_dir: 保存目录 | Save directory
        filename: 检查点文件名 | Checkpoint filename
        is_best: 是否为最佳模型 | Whether this is the best model
    """
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    torch.save(state, filepath)

    if is_best:
        best_path = os.path.join(output_dir, "best_checkpoint.pth")
        torch.save(state, best_path)


def load_checkpoint(
    filepath: str,
    model: Optional[nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    加载训练检查点 | Load training checkpoint

    Args:
        filepath: 检查点文件路径 | Checkpoint file path
        model: 模型实例（可选）| Model instance (optional)
        optimizer: 优化器实例（可选）| Optimizer instance (optional)
        device: 加载到的设备 | Device to load to

    Returns:
        Checkpoint state dictionary
    """
    checkpoint = torch.load(filepath, map_location=device)

    if model is not None and "model" in checkpoint:
        model.load_state_dict(checkpoint["model"])

    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])

    return checkpoint


# ============================================================
# 参数量统计 | Parameter Counting
# ============================================================

def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """
    统计模型参数量 | Count model parameters

    Args:
        model: PyTorch 模型 | PyTorch model
        trainable_only: 是否仅统计可训练参数 | Whether to count only trainable parameters

    Returns:
        Number of parameters
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def format_param_count(num_params: int) -> str:
    """
    格式化参数量显示 | Format parameter count for display

    Args:
        num_params: 参数数量 | Number of parameters

    Returns:
        Formatted string (e.g., "86.4M", "1.1B")
    """
    if num_params >= 1e9:
        return f"{num_params / 1e9:.1f}B"
    elif num_params >= 1e6:
        return f"{num_params / 1e6:.1f}M"
    elif num_params >= 1e3:
        return f"{num_params / 1e3:.1f}K"
    return str(num_params)


# ============================================================
# FLOPs 估算 | FLOPs Estimation
# ============================================================

def compute_flops(model: nn.Module, seq_len: int) -> float:
    """
    估算模型前向传播的 FLOPs | Estimate model forward pass FLOPs

    使用模型自带的 estimate_flops 方法（如果有），否则使用粗略估算。
    Uses model's estimate_flops method if available, otherwise uses rough estimation.

    Args:
        model: 模型实例 | Model instance
        seq_len: 序列长度 | Sequence length

    Returns:
        估算的 FLOPs 数 | Estimated FLOPs count
    """
    if hasattr(model, "estimate_flops"):
        return model.estimate_flops(seq_len)

    # 粗略估算：基于参数量和序列长度 | Rough estimation based on params and seq_len
    total_params = count_parameters(model)
    # 粗略假设每个参数对应 2 次运算（乘 + 加）
    # Rough assumption: 2 operations per parameter (multiply + add)
    return total_params * 2 * seq_len


# ============================================================
# 门控分布分析 | Gate Distribution Analysis
# ============================================================

def analyze_gate_distribution(
    model: nn.Module,
    input_ids: torch.Tensor,
    num_bins: int = 50,
) -> Dict[str, Any]:
    """
    分析 DDL 门控值的分布 | Analyze DDL gate value distribution

    收集所有 DDL 层的门控值，计算统计信息和直方图。
    用于理解不同层的学习行为。

    Collects gate values from all DDL layers, computes statistics and histograms.
    Used to understand learning behavior across different layers.

    Args:
        model: DDL 模型实例 | DDL model instance
        input_ids: (B, seq_len) 输入 token ID | Input token IDs
        num_bins: 直方图 bin 数 | Histogram bin count

    Returns:
        Dictionary containing:
            'per_layer_stats': list of per-layer gate statistics
            'overall_histogram': overall gate value histogram
            'layer_means': list of per-layer mean gate values
    """
    results = {
        "per_layer_stats": [],
        "overall_histogram": None,
        "layer_means": [],
    }

    if hasattr(model, "get_gate_statistics"):
        # DDL 模型自带门控统计方法 | DDL model has built-in gate statistics method
        per_layer = model.get_gate_statistics(input_ids)
        results["per_layer_stats"] = per_layer
        results["layer_means"] = [s["mean"] for s in per_layer]
    else:
        # 手动收集门控值 | Manually collect gate values
        all_gate_values = []

        for name, module in model.named_modules():
            if hasattr(module, "get_gate_values"):
                gate_values = module.get_gate_values(
                    input_ids.float().unsqueeze(-1).expand(-1, -1, 512)
                )
                all_gate_values.append(gate_values.flatten())
                stats = {
                    "layer_name": name,
                    "mean": gate_values.mean().item(),
                    "std": gate_values.std().item(),
                    "min": gate_values.min().item(),
                    "max": gate_values.max().item(),
                }
                results["per_layer_stats"].append(stats)
                results["layer_means"].append(stats["mean"])

        if all_gate_values:
            all_gates = torch.cat(all_gate_values)
            hist = torch.histogram(all_gates, bins=num_bins, range=(0.0, 1.0))
            results["overall_histogram"] = {
                "counts": hist.hist.tolist(),
                "bin_edges": hist.bin_edges.tolist(),
            }

    return results
