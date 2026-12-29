# PROPOSAL — 谱分解后的方向性订单连续性，能否改善 v5 entry timing

状态：**已被论文参数重做取代（不再是上线候选）**。原脚本 `studies/spectral_flow_continuity_pilot.py` 仍保留作审计。该脚本的5秒短窗FFT不是 Wu、Zhang、Dai 的跨日3秒谱分解；新的冻结研究见 `PROPOSAL_PAPER_SPECTRAL_CONTINUITY_REDO.md`。

## 与此前谱研究的区别
此前检验的是 unsigned volume spectral peak 与volume forecast/价格延续，失败不代表“有方向的母单连续性”不存在。真正要问的是：在一个已由v5 noise-band/s3产生的方向entry之前，真实BUY−SELL aggressor flow是否显示一个仍会延续的周期相位？

## 事件与数据
- 用2026-10-19以后optrec underlying重建的v5 30 phase entry作为事件；仅保留有完整QQQ tick记录的日期。
- 事件前10分钟把真实tick聚合为5秒signed flow `q=BUY_volume−SELL_volume`，只使用entry前数据。
- 对 P∈{60,180,300}秒拟合 Fourier signed-flow component。不是从收益选择P。

## 预先定义的连续性分数
对每个entry side `s`：
1. `imb_5m = s·sum(q last 5m)/sum(|q| last 5m)`；
2. `spec_conc = candidate-period power / total residual signed-flow power`；
3. `flow_fcst_60 = s·mean(predicted q next 60s)/sd(q)`，其中预测来自entry前10分钟的固定P Fourier projection；
4. `continuity = imb_5m × flow_fcst_60 × spec_conc`。

高连续性 = 最近订单流与breakout同向、谱成分集中、其phase预测下一分钟仍同向。高unsigned volume但imbalance≈0的机械VWAP/TWAP流不会被视为方向确认。

## 目标与判据
- 目标：entry后1/5/30分钟signed trade-price return；以及合成v5 trade normalized P&L。
- 先做连续变量day-cluster回归和按日五分位比较，不设阈值、不跳过交易。
- 通过机制门槛：dev/test（当未来新数据足够）系数同号，且至少30分钟方向收益的day-cluster CI不含0；当前26日仅报告效应方向和精确日数。
- 只有通过后才冻结一个阈值，做同count random-skip placebo和完整corrected/PIT v5 30-phase重跑。

## 风险
26天不是26×上千events的独立样本；所有推断按day cluster。tick trade price含bid-ask bounce；未来5分钟主要作机制，30分钟和可执行quote才作经济判断。
