# DDL 量化金融适配 | DDL Quantitative Finance Adaptation

---

## 概述 | Overview

**中文：**
将 Deep Delta Learning 的门控 delta 残差思想迁移到量化金融领域。核心应用方向：
1. **Regime 切换预测**：利用门控机制在市场状态变化时自适应地更新特征表示
2. **MoE 因子路由**：使用 DDL 残差实现混合专家模型中的选择性因子激活
3. **时间序列预测**：将 DDL 层嵌入时序预测模型，提升多 regime 环境下的预测精度

**English:**
Adapting Deep Delta Learning's gated delta residual idea to quantitative finance. Core application directions:
1. **Regime Switching Prediction**: Using gate mechanism for adaptive feature updates during market regime changes
2. **MoE Factor Routing**: Using DDL residual for selective factor activation in Mixture-of-Experts models
3. **Time Series Forecasting**: Embedding DDL layers in temporal prediction models for improved multi-regime forecasting

---

## 核心思想 | Core Idea

### 中文

在金融时间序列中，不同市场 regime（牛市、熊市、震荡）需要不同的特征表示。DDL 的门控 delta 机制天然适合这一场景：

- **g(x)** 作为 regime 检测器：当市场状态发生变化时，门控值增大，触发特征更新
- **target(x)** 作为目标 regime 映射：学习不同市场状态下的理想特征表示
- **f(x)** 作为常规因子计算：标准的因子计算流程

```
金融特征更新 = 原始特征 + 门控 * (目标regime特征 - 原始特征) + 常规因子
```

### English

In financial time series, different market regimes (bull, bear, ranging) require different feature representations. DDL's gated delta mechanism naturally fits this scenario:

- **g(x)** as regime detector: Gate values increase when market state changes, triggering feature updates
- **target(x)** as target regime mapping: Learns ideal feature representations under different market states
- **f(x)** as routine factor computation: Standard factor computation pipeline

---

## 架构图 | Architecture

```
+-------------------------------------------------------------+
|              DDL for Quantitative Finance                    |
+-------------------------------------------------------------+
|                                                             |
|   Market Data (OHLCV + Fundamentals)                        |
|         |                                                   |
|         v                                                   |
|   +---------------------+                                   |
|   | Feature Encoder     |  Encode raw market features       |
|   +---------------------+                                   |
|         |                                                   |
|         v                                                   |
|   +---------------------+                                   |
|   | DDL TimeSeries      |  Gated delta for regime-aware     |
|   | Forecaster          |  feature updates                  |
|   +---------------------+                                   |
|         |                                                   |
|         +-----+-----------+                                 |
|               |           |                                 |
|               v           v                                 |
|   +-----------+   +-------+--------+                       |
|   | MoE Factor|   | Regime         |                       |
|   | Router    |   | Classifier     |                       |
|   +-----------+   +----------------+                       |
|         |                                                   |
|         v                                                   |
|   Trading Signals: [Long, Short, Hold]                      |
+-------------------------------------------------------------+
```

---

## 文件说明 | File Description

| 文件 | 说明 |
|------|------|
| `quant_models.py` | DDL 时序预测器和 MoE 因子路由模型 |
| `quant_train.py` | 使用模拟市场数据的训练脚本 |
| `quant_evaluate.py` | Sharpe、回撤、regime 准确率的回测评估 |

---

## 用法 | Usage

```bash
# 训练 DDL 金融模型 | Train DDL finance model
python quant/quant_train.py

# 回测评估 | Backtest evaluation
python quant/quant_evaluate.py --checkpoint ./output/quant_checkpoint.pth
```

---

## 注意事项 | Caveats

1. **非投资建议**：本代码仅供研究和学习目的，不构成投资建议
2. **模拟数据**：默认使用模拟数据进行演示，实际使用需要替换为真实金融数据
3. **过拟合风险**：金融数据的非平稳性使得历史回测结果不保证未来表现

**Not investment advice**: This code is for research and learning purposes only.
