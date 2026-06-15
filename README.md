# Deep Delta Learning (DDL) 复现

**论文复现仓库 | Paper Reproduction Repository**

---

## 目录 | Table of Contents

- [项目简介 | Overview](#项目简介--overview)
- [论文引用 | Citation](#论文引用--citation)
- [架构概览 | Architecture](#架构概览--architecture)
- [安装 | Installation](#安装--installation)
- [训练 | Training](#训练--training)
- [评估 | Evaluation](#评估--evaluation)
- [目录结构 | Repo Structure](#目录结构--repo-structure)
- [量化金融适配 | Quant Finance Adaptation](#量化金融适配--quant-finance-adaptation)

---

## 项目简介 | Overview

**中文：**
本仓库是 Deep Delta Learning（Zhang et al., 2026）的完整 PyTorch 复现。DDL 提出了一种新的残差连接范式，将标准 ResNet 残差 `x + f(x)` 替换为 DDL 残差：`x + g(x)*(target(x)-x) + f(x)`，其中 `g(x)` 是可学习的门控函数，允许每一层选择性地"重写"过时内容。本复现包含完整的模型定义、合成数据生成、损失函数、训练循环和评估流程，以及 DDL vs 标准 Transformer 的 A/B 对比实验。

**English:**
This repository is a complete PyTorch reproduction of Deep Delta Learning (Zhang et al., 2026). DDL proposes a new residual connection paradigm, replacing the standard ResNet residual `x + f(x)` with DDL residual: `x + g(x)*(target(x)-x) + f(x)`, where `g(x)` is a learnable gate function allowing each layer to selectively "rewrite" stale content. This reproduction includes complete model definitions, synthetic data generation, loss functions, training loops, and evaluation pipelines, along with DDL vs standard Transformer A/B comparison experiments.

---

## 论文引用 | Citation

```bibtex
@misc{zhang2026ddl,
      title={Deep Delta Learning},
      author={Yifan Zhang and Yifeng Liu and Mengdi Wang and Quanquan Gu},
      year={2026},
      eprint={2601.00417},
      archivePrefix={arXiv},
      primaryClass={cs.LG}
}
```

---

## 架构概览 | Architecture

```
+--------------------------------------------------------------------+
|                  DDL Residual Connection                            |
+--------------------------------------------------------------------+
|                                                                    |
|   Input x                                                          |
|     |                                                              |
|     +------------------+------------------+                        |
|     |                  |                  |                        |
|     v                  v                  v                        |
|  +--------+    +-------------+    +---------+                     |
|  | Gate   |    | Target Fn   |    |  f(x)   |                     |
|  | g(x)   |    | target(x)   |    | Attn +  |                     |
|  | (MLP + |    | (MLP/Linear)|    | FFN     |                     |
|  |sigmoid)|    |             |    |         |                     |
|  +---+----+    +------+-----+    +----+----+                     |
|      |                |                |                           |
|      |       +--------+                |                           |
|      |       | target(x) - x           |                           |
|      |       v                         |                           |
|      +-----> *  (element-wise)         |                           |
|              |                         |                           |
|              v                         v                           |
|         g(x)*(t(x)-x)              x + f(x)                       |
|              |                         |                           |
|              +-----------+-------------+                           |
|                          |                                         |
|                          v                                         |
|               output = x + g(x)*(target(x)-x) + f(x)             |
|                                                                    |
|   Standard Residual (baseline):  output = x + f(x)               |
+--------------------------------------------------------------------+
```

**关键组件 | Key Components:**

1. **门控函数 g(x) | Gate Function g(x)**: 可学习的 sigmoid 门控，控制"重写"程度，初始值接近 0 以保证训练稳定性。
2. **目标映射 target(x) | Target Mapping target(x)**: 定义"理想"输入状态的映射函数，支持线性或 MLP。
3. **Delta 项 (target(x)-x) | Delta Term**: 目标与当前状态的差异，指示需要"更新"的方向。
4. **标准变换 f(x) | Standard Transform f(x)**: 标准 Transformer 的注意力 + FFN 子层。

---

## 安装 | Installation

```bash
# 克隆仓库 | Clone the repository
git clone <repo-url>
cd DDL-reproduction

# 创建虚拟环境 | Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 安装依赖 | Install dependencies
pip install -r requirements.txt
```

---

## 训练 | Training

```bash
# 使用默认配置训练 DDL 模型 | Train DDL model with default config
python train.py --config configs/default.yaml

# 训练标准 Transformer 基线 | Train standard Transformer baseline
python train.py --config configs/default.yaml --model-type standard_transformer

# 自定义参数 | Custom parameters
python train.py --config configs/default.yaml \
    --model-type ddl_transformer \
    --batch-size 64 \
    --epochs 50 \
    --lr 0.0005 \
    --output-dir ./output/ddl_run1
```

---

## 评估 | Evaluation

```bash
# DDL vs 标准 Transformer 对比评估 | DDL vs Standard comparison
python evaluate.py \
    --checkpoint-ddl ./output/ddl/checkpoint_final.pth \
    --checkpoint-std ./output/standard/checkpoint_final.pth \
    --config configs/default.yaml \
    --output-dir ./eval_output

# 仅评估 DDL 模型（含门控分布可视化）
# Evaluate DDL model only (with gate distribution visualization)
python evaluate.py \
    --checkpoint-ddl ./output/ddl/checkpoint_final.pth \
    --config configs/default.yaml
```

---

## 目录结构 | Repo Structure

```
DDL-reproduction/
├── README.md                     # 双语项目说明 | Bilingual overview
├── .gitignore                    # Git 忽略规则 | Git ignore rules
├── requirements.txt              # Python 依赖 | Dependencies
├── paper_analysis/
│   └── review.md                 # 论文深度分析 | Paper analysis
├── configs/
│   └── default.yaml              # 训练超参数 | Training hyperparams
├── models/
│   ├── __init__.py
│   ├── ddl_layer.py              # GatedDeltaGate + DDLLayer（核心创新）
│   └── ddl_transformer.py        # DDLModel + StandardTransformer（A/B 对比）
├── data/
│   ├── __init__.py
│   └── dataset.py                # 合成 LM 数据 + 可选 WikiText-2
├── loss/
│   ├── __init__.py
│   └── lm_loss.py                # 交叉熵 LM 损失 + 困惑度
├── utils/
│   ├── __init__.py
│   └── utils.py                  # 日志、检查点、指标、门控分析
├── train.py                      # 训练脚本（含门控监控）
├── evaluate.py                   # 评估脚本（对比表 + 门控可视化）
└── quant/
    ├── README.md                 # 量化金融适配说明
    ├── quant_models.py           # DDL 时序预测 + MoE 因子路由
    ├── quant_train.py            # 模拟市场数据训练
    └── quant_evaluate.py         # Sharpe、回撤、regime 准确率回测
```

---

## 量化金融适配 | Quant Finance Adaptation

详见 [`quant/README.md`](quant/README.md)。

**中文：**
将 DDL 的门控 delta 残差思想迁移到量化金融领域：利用门控机制实现市场 regime 切换时的自适应特征更新，以及 MoE 因子路由中的选择性因子激活。

**English:**
Adapts DDL's gated delta residual idea to quantitative finance: using the gate mechanism for adaptive feature updates during market regime switching, and selective factor activation in MoE factor routing.

See [`quant/README.md`](quant/README.md) for details.
