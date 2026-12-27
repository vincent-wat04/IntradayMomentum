# REPORT — 谱成交量、0DTE 与全策略优化（2026-12）

本报告对应：
- `PROPOSAL_spectral_volume_noise.md`
- `PROPOSAL_0dte_breakout_overlay.md`
- `PROPOSAL_dynamic_execution.md`
- `PROPOSAL_strategy_optimization_next.md`

所有策略结论以 corrected/PIT v5 为口径；pilot 不能替代长期 OOS。

## 1. 谱成交量：周期存在，但不能改善当前 noise-range volume adjustment

### 文献与复现
[Wu, Zhang & Dai](https://doi.org/10.1287/mnsc.2024.06215)用 Fourier 分解识别算法母单造成的稳定高频成交量周期；论文摘要报告其可改善成交量/VWAP预测并与价格信息性相关。公开说明见 [QuantConnect](https://www.quantconnect.com/research/21066/intraday-volume-periodicity/p0)。本文只复现透明、因果的简化版，不声称逐式复刻论文。

真实 tick（14 个完整 RTH 日，5 秒聚合）确认周期不是纯噪声：
- QQQ：dominant period 中位约 206 秒，峰值解释候选频段方差约 0.7%；85.7% 日期高于 block-shuffle 95% null。
- TQQQ：中位约 216 秒，解释约 0.7%；78.6% 日期高于 null。
- 局部常见周期集中于 60、180、200、225、257、300 秒，符合定时 child-order 的解释，但日间主峰不稳定且经济量级很小。

### 两轮方法迭代
1. **历史 Fourier 正则化 profile**：保留 U 型低频和 3 个高频峰，替代现有 20 日逐分钟季节均值。结果显著更差：QQQ 下一 30 分钟 log-MSE 变化 −0.040（“baseline−spectral”，95% CI [−0.044,−0.035]）；TQQQ −0.020 [−0.023,−0.017]。dev/test 同为负。
2. **当前日振幅/相位拟合后外推**：从当日至决策点拟合过去 60 日选择的 Fourier 频率，再预测下一 30 分钟。仍更差：QQQ −0.085 [−0.099,−0.073]；TQQQ −0.063 [−0.079,−0.045]。根因：固定 20 日 seasonal mean 已是低方差的非参数预测；可重复谱峰只解释约 0.7%，当前日相位/振幅噪声远大于其信号。

周期性与 breakout 延续也不稳：QQQ band-out 后 30 分钟收益的 periodic-share Spearman，dev −0.015、test +0.003；MOC dev +0.016、test −0.004，符号翻转。因而不进入 S2 交易规则。

**判定**：1 分钟确实不够识别论文的主要周期；tick 能识别周期，但该周期太弱且不稳定，不能改善当前 `s3` volume adjustment。保留现行 volume adjustment，不把谱分数加进 PPP。谱分析更适合执行节奏/VWAP，而不是 breakout band。

## 2. 0DTE：原始替换失败；严格过滤后有正向 pilot，但样本远不足

数据恢复：服务器 `/opt/optrec` 有 5.1GB；已恢复 32 个 `quotes_d0.csv.gz`（约 861MB），覆盖 2026-10-19 至 2026-12-24。每日日内有效 bid/ask 比例约 82%。

### 预注册主检验（首次 paper-band breakout，ask 买、bid 卖，$500 风险）
25 个信号日：
- ITM70：均值 −$39/笔；
- ATM50：−$47/笔；
- OTM30：−$61/笔。
40%/60% effective-spread 敏感性仍为负，说明失败主因不是 quoted spread，而是方向/位移不足。ATM straddle ask hurdle 只有 42% 日期被实际剩余位移超过；无条件买当日凸性仍太贵。

### 根因迭代（事后，不能覆盖主判定）
修正 minute bar 标签、排除周一、FOMC 延至 14:30，并重建当前 v4 `s3` 信号；再测试预先描述的“30 分钟无位移则退出”。仅 15 个可成交 signal：
- paper-band ATM 收盘：+$56/笔；30m rule：+$76/笔；
- paper-band OTM 收盘：+$56/笔，但 top 20% winner 占正利润 88%，删最大赢家后均值转负；
- v4-s3 ATM：+$27/笔；ITM：+$45/笔；OTM：−$17/笔。
所有 bootstrap 95% CI 均跨 0（如 paper ATM 30m：约 [−$66,+$237]）。

**判定**：不能上线，也不能写“有 edge”。但真实报价 pilot 提供一条值得前向 shadow 的候选：**paper mean14 breakout + ATM 0DTE + 30 分钟无位移时间退出**。它比 OTM 稳、对价差不敏感，且不依赖一个超级赢家；至少累计 200 笔后按注册标准再判断。OTM 的 convexity 确实存在（偏度更高），但收益极度集中，目前不适合作为 v5 overlay。

## 3. 全策略审计：找到一个达到历史门槛的执行改进

### 动态 child-order replay
14 个完整 TQQQ 十档盘口日，5 个时点、买卖两侧、140 个 event/规模。一次性 10k 股订单：
- 平均 implementation shortfall $0.01663/股；完整成交率 95%。
- 2k/child、每 10 秒可降到 $0.00709，但 P95 因等待漂移恶化，拒绝。

按根因继续迭代到更快 schedule：
- **2k/child、每 1 秒**：10k 平均 $0.00797/股，P95 $0.04783（一次性 $0.05529），完整成交率 100%；
- 配对改善 −$0.00866/股，95% CI [−$0.01106,−$0.00664]；平均和尾部同时改善。
- 5k 同样改善；20k 平均改善但 P95 仍恶化，20k 以上不应用该结论。

### 映射回 corrected/PIT v5 整体策略
按实际 v5 日度 `e_vt × k_side × cρf / (3·TQQQ价格)` 和 phase-average 成交次数，把实测 IS 曲线映射到每笔成本：

| 成本口径 | OOS Sharpe | 年化收益 | MDD | 相对回测日均拖累 |
|---|---:|---:|---:|---:|
| 回测固定 $0.005/股 | 2.204 | 47.46% | −17.99% | 0 |
| 实测一次性吃单 | 2.013 | 43.16% | −18.17% | 1.71bp/日 |
| **2k/1秒 slicing** | **2.166** | **46.60%** | **−18.04%** | 0.34bp/日 |

动态执行相对一次性执行：**ΔSharpe +0.153，block-bootstrap 95% CI [+0.118,+0.194]，年化收益恢复约 344bp**。这是本轮唯一达到策略层 |ΔSharpe|≥0.15 的历史结果。

限制：盘口 replay 没有真实 broker latency、reject、queue/replenishment hidden liquidity；marketable limit 不依赖排队，但 1 秒调度仍需实盘 API 验证。因此结论是 **shadow/paper 候选**，不是直接上线。

### 简化 v5 challenger
唯一冻结候选：paper mean14 band + CLEAN linear PPP（删除 s3 与 dur_rate），其余 corrected/PIT v5 不变。
- current corrected v5 OOS SR 2.204，MDD −17.99%；
- simple SR 2.093，MDD −14.88%；ΔSR −0.111 [−0.410,+0.209]。

简化版降低风险但也损失收益，不满足替换判据。保留当前 v5；可在前向影子盘作低风险 challenger，但不从历史升级。

## 4. 下一步
1. **最高优先**：把 2k/1秒 marketable-limit slicing 做成 shadow executor，记录 decision mid、每 child quote、fill、完成时间与 implementation shortfall；先跑 20 个交易日。设硬 deadline 30 秒、单笔 >12k 暂回退/人工。
2. 继续 optrec；达到 ≥200 breakout trades 后确认 ATM 0DTE pilot。当前不调整 v5 权重。
3. mdrec 达到 ≥150 session 后，用真 aggressor/OFI/depth 冻结复测 duration filter和 post-entry continuation exit。
4. 统一所有后续研究到 corrected/PIT v5，停止新增日频 PPP 因子和波动 sizing。
