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
| 19 | 谱成交量模型:历史 Fourier profile + 当前日振幅/相位外推 | `PROPOSAL_spectral_volume_noise.md`、`spectral_volume_{study,iter2}.py` | L2 volume adjustment | 0 | 2 种预测器×QQQ/TQQQ×dev/test；band-out continuation | 是 + 方法迭代 | tick 确有约3–5分钟周期但仅解释~0.7%;两种谱预测均显著差于season20，延续dev/test翻号→不进策略 |
| 20 | 外部文章0DTE breakout对照(ITM/ATM/OTM) | `PROPOSAL_0dte_breakout_overlay.md`、`option_0dte_breakout_{study,iter2}.py` | 外部机制对照 | 15(主3 + 事后2信号×3结构×2退出) | spread 3档、straddle hurdle、集中度 | 主3预注册；其余事后 | **落点错误，已被#23取代**；只能说明不能照搬外部文章 |
| 21 | TQQQ child-order 动态执行(10/20秒→根因迭代1/2/5秒) | `PROPOSAL_dynamic_execution.md`、`hf_dynamic_execution{,_iter2}.py`、`v5_execution_impact.py` | 执行/组合 | 6 schedule | 3规模×5时点×买卖；14盘口日 | 3预注册 + 3事后机制迭代 | **2k/1秒通过**:10k IS改善−$0.00866/股且P95下降；映射v5 vs一次性 ΔSR +0.153 [0.118,0.194]，待shadow |
| 22 | corrected/PIT v5 单一简化challenger(mean14+CLEAN) | `PROPOSAL_strategy_optimization_next.md`、`v5_simplified_challenger.py` | L2/组合 | 1 | — | 是(单候选,无2×2网格) | SR 2.204→2.093,Δ−0.111,虽MDD改善但不替换 |
| 23 | **完整v5 signal→QQQ 0DTE执行替换**(EXACT/NOSTOP×ITM/ATM/OTM) | `PROPOSAL_0dte_v5_execution.md`、`option_v5_signal_study.py` | L2执行载体 | 6 | 1%风险归一化、相对同signal TQQQ、集中度 | 是(纠正落点后冻结) | 正向pilot:n=15,ITM70均+$565/中位+$497，优于同风险现货+$835/笔但CI跨0；只做≥200笔shadow |
| 24 | corrected/PIT v5 30检查相位 + expanding phase选择/plateau/uniform | `PROPOSAL_spectral_phase_timing.md`、`v5_phase_rank_study.py` | L2时点/组合 | 33(30 offset+3政策) | 5频率phase-lock/coherence、真aggressor flow 26日 | 是(频率/政策冻结) | live phase0为30中第1(OOS SR2.366),但vs uniform CI跨0；walk-forward选相位仅2.057；谱phase不预测后续价格→不优化历史winner |
| 25 | 谱方向订单连续性机制pilot（真实BUY−SELL flow） | `PROPOSAL_spectral_directional_continuity.md`、`spectral_flow_continuity_pilot.py` | L2 entry/holding机制 | 0（不做经济配置） | 447相位entry/17日；1/5/30m、day-cluster、LOO | 是（分数/周期/目标冻结） | 30m关系正但daily high-low不显著，tick日不足；冻结定义后等≥150日再做唯一经济检验 |
| 26 | broker成本情景：Moomoo非美 vs IBKR fixed | `v5_broker_cost_grid.py`、`REPORT_BROKER_COST_SCENARIOS.md` | 执行/组合 | 0（非策略配置） | 6资本量×2 broker情景 | 费率公式冻结；待statement校准 | 非美Moomoo最低费/平台/结算费使小账户拖累严重；IBKR fixed成本较低；不拆单 |
| 27 | ThetaData Value完整历史0DTE：v5 signal执行替换+两轮cheapness MC | `REPORT_THETADATA_VALUE_0DTE.md`、`thetadata_v5_{structure_replay,structure_portfolio,empirical_mc,ridge_mc}.py` | L2执行载体/组合 | 3结构 + 2 MC（预先固定结构；MC为机制迭代） | 368日期/404 v5 trades/5.3m NBBO rows | 结构冻结；MC0→MC1根因迭代 | 取消exit-survivorship后ITM/OTM/vertical全部使v5显著变差；MC0/MC1均不能识别cheap OTM→不接入、不shadow |
| 28 | total-vol估计器替换v5 Sleeve sizing/tail：YZ14、RVON14、HAR-RVON | `PROPOSAL_v5_vol_estimator.md`、`v5_vol_estimator_study.py` | L2风险/组合 | 9(3估计器×SIZE/TAIL/BOTH) | phase0次级、tail exit/MOC机制 | 是(估计器/14日/三channel冻结) | BOTH均不通过；HAR sizing/BOTH伤害凸性；**HAR仅tail** 部署全日ΔSR+0.135 [−0.023,+0.309],MDD改善，列forward线索不升级 |
| | **合计** | | | **≈ 480** | | | |

注意:合计是下界(早期轮次的"≥150"本身就是下界,参数网格内部的每个点没有单独计数)。
