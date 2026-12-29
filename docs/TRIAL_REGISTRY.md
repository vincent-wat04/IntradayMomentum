# 试验登记簿(Trial Registry)— 全项目多重检验记账

目的:handbook 第 2 讲 / Bailey & López de Prado (2014) 的 Deflated Sharpe 要求知道"一共试了多少次"。此前各研究在自己的文档里各记 "+N",没有项目级总账。本表是唯一权威计数,新研究必须在此追加一行(`studies/audit/overfit_audit.py` 读取"合计"行)。
口径:一行 = 一轮研究;"配置" = 产生了一条可比较的组合/Sleeve 收益序列或一个经济检验格子;描述性统计表(单变量 IC、相关矩阵)不计入,但在"描述性检验"列另记。数字取自各文档的计数段落(2026-10-31 汇总)。

| # | 研究轮 | 文档 | 层 | 配置 | 描述性检验 | 预注册 | 结论 |
|---|---|---|---|---|---|---|---|
| 1 | 早期分层研究(L0 宏观/信用/多信号、L3 回转、技术指标、做T、新闻、低波避开等) | `ARCHITECTURE_layers.md` 汇总 | L0–L4 | ≈150(文档自述"~150",未逐项核对) | — | 部分 | 仅 Sleeve 显著 |
| 2 | SOTA 组装、FFA、事件日、统一仓位、LETF(v2/v3 的来源) | `PROPOSAL_sota_stack.md` 等 | L1/L2 | ≈60(**估计**:依据各文档零散的"42→60""50 个配置"等计数,未逐项核对) | — | 部分 | v3 组件均为事后选择 |
| 3 | B0 价格持续期 / 微观 / 分段 RV / VOLO | `PROPOSAL_duration_vol_entry.md` §11 | L2 入场 | 70 | 81 + 增量 IC | 否(事后) | DUR 线索 |
| 4 | σ14 喂给仓位模型 | `REPORT_unified_sizing.md` §7 | L2 仓位 | 3 | — | 是 | 无 |
| 5 | 链接函数 / 复杂模型 / RAVEN / 特征族 | `REPORT_unified_sizing.md` §8 | L2 仓位 | 11 | — | 是 | 无 |
| 6 | F1+G5、F1+dur_rate 等事后 | `REPORT_unified_sizing.md` §8.1–8.2 | L2 仓位 | 3 | 重要性 | 否 | 线索 |
| 7 | v3 变体 tearsheet(线性、线性+dur_rate) | `tearsheet_v3_variants.py` | L2 仓位 | 2 | — | 否 | 描述 |
| 8 | 日内波动第一轮(目标函数 O2/O4、IVT 入场) | `PROPOSAL_intraday_vol_entry.md` | L2 | 7 | 18 | 是 6 + 事后 1 | 线索 |
| 9 | 日内波动第二轮(rv_surp、带宽、HFZ、XA、v3 复测) | `PROPOSAL_intraday_vol_entry_r2.md` | L2 | 16 | 28 | 是 13 + 事后 3 | 无 |
| 10 | 第三轮(入场带、O2 迭代、替换、阶梯) | `PROPOSAL_intraday_vol_entry_r3.md` §5 | L2 | 15 | — | 是 | 无 |
| 11 | 第三轮事后(叠加、机制、惩罚、FFA 检查、FFA 学习) | 同上 §6–10 | L2 | 18 | — | 否 | v4 = K1 |
| 12 | 拥挤度(月频) | `PROPOSAL_crowding_vol_timing.md` | L0/L2 | 9 | B1–B5 | 是 7 + 事后 2 | 无 |
| 13 | 日更拥挤度 | `PROPOSAL_crowding_daily.md` | L0/L2 | 8 | — | 是 6 + 事后 2 | H5 通过 |
| 14 | 去噪 / 核心仓 / 配比 / 买力约束 | `PROPOSAL_noise_core_dd.md` | L1/组合 | 10 | 长样本 | 是 8 + 事后 2 | S2c 通过 |
| 15 | v5 + 敏感性 | `tearsheet_v5.py` | 组合 | 4 | — | ρ 预先固定 | v5 |
| 16 | 研究链复盘检查(R2 禁运 3、R3a 简化跳过 4、R3b dur_rate 2、R3d k≡1 1) | `REVIEW_2026-10.md`、`studies/audit/review_checks.py` | L2 | 10 | R1/R4/R5 诊断(PSI 8、归因 2、单调性 8) | 是(判据写在脚本头) | 无新增策略;仅诊断 |
| 17 | Noise Band 验证(PR #2,另一个 agent):q60-L60、q60-L60×s3、paper mean14 三个候选 vs current;外部 SPY 与 canonical QQQ 各一遍 | `PROPOSAL_noise_band_validation.md`、`REVIEW_2026-10.md` §8 | L2 入场 | 6(QQQ 3 + SPY 3)| 覆盖率 16、延续 48、增量回归 48 | 是(PR 文件头) | 无升级 |
| 18 | PR #2 记账问题量化(A 成本、B PIT 买力缩放、A+B) | `studies/audit/pr2_accounting_check.py` | 组合 | 3 | — | 是(脚本头) | v5 −0.03,区间含 0 |
| 19 | total-vol估计器替换v5 Sleeve sizing/tail：YZ14、RVON14、HAR-RVON | `PROPOSAL_v5_vol_estimator.md`、`v5_vol_estimator_study.py` | L2风险/组合 | 9(3估计器×SIZE/TAIL/BOTH) | phase0次级、tail exit/MOC机制 | 是 | BOTH均不通过；HAR sizing/BOTH伤害凸性；HAR仅tail部署全日ΔSR+0.135 [−0.023,+0.309]，列forward采用候选 |
| 20 | ThetaData Value历史0DTE：v5执行替换+两轮cheapness MC | `REPORT_THETADATA_VALUE_0DTE.md`、`thetadata_v5_*.py` | L2执行载体/组合 | 3结构+2 MC | 368日期/404 trades/约5.3m NBBO rows | 结构冻结；MC为根因迭代 | 修正exit-survivorship后ITM/OTM/vertical完整v5均显著变差；MC0/MC1不能识别cheap OTM→不接入、不shadow |
| 21 | 0DTE无套利单期限切面 + continuous/jump path mixture（MC2） | `PREREG_0DTE_SURFACE_PATH_MIXTURE.md`、`REPORT_0DTE_SURFACE_PATH_MIXTURE.md` | L2条件定价 | 1 MC | surface可行性、CRPS/coverage/crossing校准 | 是（结果脚本前提交） | Gate A通过（325/326）；Gate B的CRPS/Brier均略差于MC1，Gate C按规则未评估；不调参、不接入 |
| 22 | 公开ORB 0DTE教程复现：60/30分钟信用价差、1%翼宽敏感性、触及短腿提前退出 | `REPORT_PUBLIC_ORB_0DTE.md` | L2执行载体 | 4 | 5分钟ATM教程的信号时点 | 60分钟0.30%翼为原文主规格；触及退出是看到结果后的一次机制迭代 | QQQ NBBO上全部为负或IBKR下约等于零；5分钟版本97.6%信号早于09:55无法成交；不接入 |
| 23 | 公开0DTE结构承载v5噪声带突破：带外信用价差、ATM +100/−50 | `REPORT_V5_BREAKOUT_PUBLIC_OPTION_OVERLAY.md` | L2执行载体/组合 | 2 | 退出原因、逐年盈亏 | 是（结果前固定信号与结构） | 信用价差每年为负；ATM test美元期望为正但dev为负，完整v5 Sharpe 2.696→1.516，Δ−1.180且CI不含0；不接入 |
| | **合计** | | | **≈ 426** | | | |

注意:合计是下界(早期轮次的"≥150"本身就是下界,参数网格内部的每个点没有单独计数)。
