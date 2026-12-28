# REPORT — 谱成交量、0DTE 与全策略优化（2026-12）

> **0DTE纠正说明**：本报告最初的§2把外部文章式首次breakout当成研究对象，落点错误。项目有效结论已由 `REPORT_0dte_v5_execution.md` 取代：保持完整v5 noise-band/s3/FFA/FOMC/stop信号，仅替换执行载体。其15笔真实报价pilot中，ITM70平均+$565、中位+$497，但CI跨0；仅作为前向shadow候选。本文件其余谱成交量、动态执行和简化v5结论不变。

## 1. 谱成交量：周期存在，但不能改善当前 noise-range volume adjustment

参考 [Wu, Zhang & Dai](https://doi.org/10.1287/mnsc.2024.06215) 与 [公开实现说明](https://www.quantconnect.com/research/21066/intraday-volume-periodicity/p0)。tick 数据确认QQQ/TQQQ存在约3–5分钟周期，约80%完整日超过block-shuffle null，但峰值只解释约0.7%候选频段方差。

两轮因果模型都失败：历史 Fourier profile 对下一30分钟log-MSE的改善为 QQQ −0.040、TQQQ −0.020；当前日相位/振幅外推为 −0.085/−0.063（负数=更差，dev/test同负）。周期性与breakout延续dev/test翻号。因此不修改当前 `s3`；谱结构更适合执行/VWAP而不是noise band。

## 2. 0DTE（已由独立纠正报告取代）

外部文章式单独breakout的主检验ITM/ATM/OTM均为负；这只说明不能照搬文章，不回答我们的v5。完整纠正见 `REPORT_0dte_v5_execution.md`。

## 3. 全策略审计：大资金执行容量结果（不适用于当前小账户）

14个完整TQQQ十档盘口日。10k一次性订单平均IS $0.01663/股、P95 $0.05529、完整成交95%；**2k/child、每1秒**降到平均$0.00797、P95 $0.04783、完整成交100%，配对改善−$0.00866/股 [−$0.01106,−$0.00664]。

映射实际corrected/PIT v5：固定$0.005回测SR 2.204；实测one-shot 2.013；2k/1秒 2.166。动态执行相对one-shot **ΔSharpe +0.153 [0.118,0.194]，年化收益恢复约344bp**。这是针对约5k–20k股母单的容量研究。**用户确认当前资金量小，实际订单不需要拆分，因此不做20日shadow、不改当前执行。** 另：该Sharpe映射仍使用研究中的通用$0.0045/股佣金，需按Moomoo账户地区/真实trade confirmation重新校准后才可作净收益结论。

唯一冻结简化challenger（paper mean14+CLEAN）SR 2.093 vs current 2.204，Δ−0.111，虽MDD改善但不替换。

## 4. 下一步
1. **不做当前账户的child-order拆分**；仅在资金扩大到单笔接近2k TQQQ股后，按实际账户费用重新启用容量研究。
2. 完整v5信号+ITM70 0DTE shadow，累计≥200笔；当前不改v5。
3. mdrec≥150 session后，用真aggressor/OFI/depth冻结复测duration filter和post-entry exit。
