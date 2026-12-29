# PREREG — 0DTE无套利单期限切面 + continuous/jump path mixture（MC2）

状态：**方法冻结，尚未运行MC2结果**。本文件先于结果脚本提交，用于限制继续看过2021–2026样本后的研究者自由度。既有Theta样本已经被MC0/MC1和winner anatomy反复观察，因此MC2即使通过也只能算探索性候选，不能恢复成独立样本外证据。

## 1. 文献约束与取舍

- [Gatheral & Jacquier, Arbitrage-free SVI volatility surfaces](https://arxiv.org/abs/1204.0646)要求跨strike插值不能制造butterfly arbitrage。这里只有同日单一0DTE到期，不能可靠识别calendar维度；因此不用五参数SVI硬拟合，而把call价格直接投影到单期限无套利凸锥。
- [Bandi, Fusari, Gazzani & Renò, Ultra-short-term volatility surfaces](https://arxiv.org/abs/2603.29430)指出超短期限需要显式容纳jump与灵活的随机波动，而经典平滑期限结构会遗漏短端振荡。MC2据此分开连续方差和jump状态。
- [Sakuma, Differential Machine Learning for 0DTE Options with Stochastic Volatility and Jumps](https://arxiv.org/abs/2603.07600)同样把jump identifiability列为0DTE定价核心。当前只有数百个QQQ事件，不足以训练论文中的神经PIDE；MC2使用固定低维模型和历史path residual mixture，避免把模型容量误当alpha。
- continuous/jump分解仍遵循现有proposal引用的BNS思路；分布评价先用proper scoring和coverage，再看交易收益。

以上文献内容均为转述。

## 2. 冻结研究问题

只评估已存在的 **OTM30 NOSTOP** 合约和真实entry ask，不再改变delta、entry、stop、exit、vertical宽度或预算。MC2回答：

1. decision时的QQQ 0DTE横截面能否投影为可用的无静态套利单期限价格切面？
2. 显式continuous-variance/jump path mixture是否比MC1改善physical terminal/path分布校准？
3. 若校准先通过，physical expected payoff相对真实debit能否排序OTM30结果？

## 3. Q切面：固定单期限call-price cone

每个事件使用`entry_quote_time - 1 minute`之前最后一条NBBO，quote age不得超过2分钟，且：

- `bid > 0`、`ask >= bid`、relative spread ≤25%；
- 至少8个唯一strike、至少12个call/put观测；
- put midpoint用零日利率近似的put-call parity转成synthetic call：`C = P + S - K`；同strike多观测按`1/(spread+0.02)^2`加权。

在排序后的strike上做加权最小二乘投影，约束：

- `max(S-K,0) <= C(K) <= S`；
- 相邻斜率在`[-1,0]`；
- 斜率随strike不下降，即call价格凸。

使用SciPy `SLSQP + LinearConstraint`，起点为intrinsic call curve。接受条件为优化成功、约束违反≤`1e-6`、且相对NBBO半价差归一化RMSE≤1.5。由投影斜率计算目标strike的risk-neutral crossing probability；它只作Q hurdle/校准诊断，不直接当physical概率。

## 4. P分布：固定continuous/jump path mixture

### 4.1 样本与因果特征

训练池是目标事件之前的所有phase-0 v5事件，路径从entry underlying price到15:50。固定特征：

`side, remaining_fraction, log(HAR_RVON), rvm_ratio, b30_n, s3_entry, k_side, gap_n, dur_rate`

每个target只用过去数据做1%/99% winsorize、中位数填补和标准化。不得新增winner-anatomy特征或删除表现差的特征。

### 4.2 状态与模型

- `remaining_RV = Σ minute_log_return²`；
- `z = side × log(S_15:50/S_entry) / sqrt(remaining_RV)`；
- jump标签固定为entry后最大绝对5分钟return大于`3 × HAR_RVON × sqrt(5/390)`；
- 每条路径将signed累计return除以`sqrt(remaining_RV)`，再减去线性terminal部分`z×u`，得到61点标准化bridge。

模型固定为：

1. `log(remaining_RV)`：Ridge，`alpha=10`；
2. jump probability：LogisticRegression，`C=0.1`、`class_weight=balanced`；
3. jump/non-jump各自的`z`：Ridge，`alpha=10`；
4. 每个状态从训练残差联合抽取`(logRV residual, z residual, path bridge)`，保留fat tail、RV/方向相关与MFE/MAE形状；状态权重来自第2步。

不用高斯终值，不调alpha/C/jump阈值。至少120个过去事件，且jump/non-jump各至少20个；不足则该target不评分。

## 5. 冻结验证顺序

### Gate A：切面

报告可拟合率、归一化RMSE、约束违反和Q crossing概率范围。若可拟合率<80%或任何已接受切面仍有>1e-6约束违反，surface gate失败。

### Gate B：physical分布

与MC1 expanding Ridge empirical terminal baseline在同一target集合比较：

- terminal signed-return CRPS，MC2均值不得高于MC1；
- 80%区间coverage必须在[0.73,0.87]，90% coverage在[0.84,0.96]；
- OTM strike crossing Brier不得高于MC1；
- 至少250个可评分Theta事件。

Gate B任一项失败，不建立交易规则，也不重新调模型。仍报告按年份误差、PIT和jump/non-jump分解以定位失败机制。

### Gate C：cheapness ranking（仅在A/B通过后具有决策意义）

主分数：

`edge_P = E_P[intrinsic at 15:50] / (actual replay debit / contracts / 100) - 1`

次级诊断：`P_cross - Q_cross`。不选择阈值。固定报告all、dev(≤2022)、test(≥2023)、逐年：

- 与真实OTM30 net return的Spearman；
- top-bottom quintile return；
- 10日block bootstrap 95% CI；
- top5%利润集中度。

只有主分数在dev/test均为正排序、all的top-bottom CI下界>0，才允许进入后续完整v5组合替换。由于历史样本已被观察，即使满足也仍需新的forward shadow确认。

## 6. 多重检验与停止规则

MC2记为一个新增经济配置。Q crossing gap是同一模型的诊断，不另选赢家。结果出来后禁止在本样本调整surface阈值、jump阈值、特征、模型惩罚、delta或exit；任何改动必须登记为MC3并等待新数据或使用明确嵌套验证。
