# REPORT — ThetaData Value历史QQQ 0DTE：完整v5执行替换与条件定价

## 数据验收
ThetaData Value已实际认证并通过：
- 2026-12-24当日QQQ 0DTE、附近strike、1分钟NBBO；
- 2021-12-17已到期QQQ 0DTE历史quote；
- 全部phase-0 v5 0DTE到期日窗口：**368日期、404个v5 trades、约5.3m quote rows、48MB Parquet**。

QQQ历史到期日不能误当为每日：2021-05前仅周五，2021-05/06后增加周三/周一，2022-11-16后才有周二/周四、进入每日到期。查询manifest已按该规则过滤。

Theta 1分钟timestamp与2026-10-30 optrec 10秒quote交叉核对：10:00 Theta QQQ 697C 3.22/3.24，optrec 10:00:01为3.24/3.26；量级/时间相符，但不要求逐位一致。策略使用decision时的quote选strike、下一分钟quote ask入场，避免用下一bar underlying价格选择strike。

## 成本与执行
- 全部结果按Moomoo non-US期权费率：$0.65/contract commission（min $1.99/order）+ $0.65 contract + $0.30 platform + ORF/OCC/CAT + 卖出SEC。
- entry选择要求quoted relative spread≤25%；exit不做同样过滤，使用截止exit时最后有效NBBO bid。若先按exit相对价差过滤，会把难卖的OTM合约静默丢掉，产生严重survivorship bias；此前小样本正结果已撤回。
- 当前使用的size是v5 tail-risk预算：`$500k × 1% × k_side × cρf`，而不是外部文章的固定$500。

## 固定结构（无cheap filter）的真实NBBO结果
- ITM70 EXACT：每个v5 entry/exit严格同步。
- OTM30 NOSTOP：仅当天首个v5 entry，不跟随stop，15:50卖出。
- Vertical60/25 EXACT：买约0.60 delta、卖约0.25 delta，严格v5 exit。

| 结构 | trades | mean P&L | median P&L | win | dev21–22 | test23–26 |
|---|---:|---:|---:|---:|---:|---:|
| ITM70 EXACT | 354 | +$604 | −$323 | 48% | −$405 | +$943 |
| OTM30 NOSTOP | 326 | −$43 | −$3,629 | 31% | −$1,392 | +$410 |
| Vertical60/25 EXACT | 352 | −$192 | −$224 | 48% | −$1,015 | +$91 |

直接trade均值不是策略结论。将期权P&L替换phase-0 v5 Sleeve，并保留同一core、同一PIT `cρf`、同一日期（2022-11-16后）时：

| 结构替换 | 完整组合SR | 原TQQQ v5 SR | ΔSR | 95%CI |
|---|---:|---:|---:|---:|
| ITM70 EXACT | 1.415 | 2.696 | −1.281 | [−1.796,−0.803] |
| OTM30 NOSTOP | 0.490 | 2.696 | −2.206 | [−3.013,−1.453] |
| Vertical60/25 EXACT | 0.744 | 2.696 | −1.952 | [−2.643,−1.353] |

**结论：当前三种无条件期权执行替换均失败。** ITM的test单笔均值为正，但远不足以替代TQQQ Sleeve；OTM no-stop与vertical在完整组合层显著更差。

## 条件定价/Monte Carlo迭代
### MC0：sigma14剩余绝对位移 vs ATM straddle ask
`physical_abs = 0.798 × sigma14 × sqrt(remaining_minutes/390)`，减ATM straddle ask/spot。

结果：gap与OTM实际return Spearman −0.09；test top-gap组平均return 0.338，bottom组0.751；gap>0组反而更差。简单“预测vol−IV”不工作。

### MC1：walk-forward state-conditional empirical path MC
- 训练用2019起所有phase-0 v5 event path；
- 特征只用entry前：sigma14、s3、b30、r30、dur_rate、entry minute；
- expanding Ridge预测标准化方向terminal return，再对历史残差bootstrap，估计OTM terminal intrinsic的P期望；
- 未用当前收益选择阈值。

结果：409个可评估OTM事件，edge Spearman −0.07；test top-edge return 0.093，bottom 0.156；edge>0组平均return −0.076，edge≤0组 +0.167。**MC1也不具备筛选能力。**

## Reverse engineering更新

`sigma14`只负责风险刻度，不是条件位移预测；此前sigma14-only MC模型设定不足。完整特征解剖见`REPORT_0DTE_WINNER_ANATOMY.md`：大方向位移日在已交易样本中反而有更高FFA level/sigma14/RVM state；大option赢家更明显的是PPP k、RVM ratio、b30_n、s3与gap。`low sigma14 + b30 expansion`全样本接近盈亏平衡，但dev严重为负、test正，不能成为规则。fast-state family预测top20 option赢家AUC约0.57，但年度不稳且对连续P&L Spearman≈0。

## 判定与下一步
Theta Value已经足够把“期权是否可行”从猜测变成真实NBBO检验。当前证据不是“等大位移日就会覆盖亏损”，而是：
1. v5方向edge很难在0DTE单腿/vertical上保留；
2. exit liquidity、theta和Moomoo non-US contract费用会吞掉大部分凸性；
3. 两个预先简单的P-vs-Q模型都无法识别便宜OTM。

因此：**不把0DTE接入v5，不开shadow期权实盘。** 后续如果继续，只能是新的、独立预注册的模型：无静态套利surface + path-dependent stochastic-vol/jump MC，先通过分布校准和cheapness ranking，再重新测试；不能继续调delta/stop/vertical来追历史结果。
