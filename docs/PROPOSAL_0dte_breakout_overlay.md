# PROPOSAL — 用真实 0DTE 报价执行 QQQ breakout，能否改善 v5 的凸性/资本效率

状态：**预注册**。脚本 `studies/option_0dte_breakout_study.py`。数据：`optrec` 0DTE QQQ/SPY 10 秒 bid/ask/IV/Greeks 快照，当前恢复 32 个含完整 `quotes_d0.csv.gz` 的日期（2026-10-19 至 2026-12-24）。

## 外部主张与我们要验证的机制
[CrackingMarkets 文章](https://www.crackingmarkets.com/almost-the-same-loss-many-times-the-profit-why-i-trade-breakouts-with-options/)和[课程页](https://edu.crackingmarkets.com/0dte-breakout/)主张：同一固定风险预算下，0DTE 买方把失败日损失限制在权利金，避免被现货止损后行情再启动；OTM 较便宜，趋势日通过 convexity 获得多倍利润，但胜率更低、收益集中于少数强趋势日。其公开回测声称 2023–2026、$500/笔，ITM +$33,660，OTM +$54,961，股票固定止损 +$37,299；这不是独立验证，本研究只把它当作待检验假设。网页内容已转述以遵守许可限制。

这与本项目有关，因为 Sleeve 也是低胜率、靠少数高位移日的 breakout，且现有 tail/band stop 可能在先回撤后趋势的日子提前退出。0DTE 可能是**执行工具/凸性 overlay**，不是新的方向信号。

## 数据与限制
- optrec 每 10 秒记录 QQQ/SPY 0DTE+1DTE bid/ask、数量、IV、delta/gamma/vega/theta；无逐笔成交。主结果按 ask 买、bid 卖，不能按 mid 假设成交。
- 32 日只能验证报价质量、执行可行性、payoff 形状和机制，不能证明长期 edge。检测 +10% 单笔均值通常需要数百笔。
- Greeks 供应商值有 0/异常；选合约以有效 delta 为主，无效时按 moneyness 备选，并报告覆盖率。

## 冻结信号和执行
- 标的：QQQ。用本项目 14 日同分钟 noise profile；从 09:30 open 起，10:00、10:30…15:00 检查。首次越上/下 band 当日只开一笔，避免小样本中优化重入。
- 初始 profile 用 2026-10-02 前最后 14 个完整分钟日；之后只用已过去的 optrec 日更新（PIT）。不使用结果选择阈值。本轮先用 paper mean14 band，不加 s3，因为 optrec 的 underlying volume 字段存在快照重置；若恢复同期分钟 bar，再单列 v4-s3 信号。
- 信号后第一个完整快照买 call/put；15:30（半日 12:50）前最后一个完整快照卖出。主成本：entry ask、exit bid、每张每边 $0.65。
- 每笔风险预算 $500，不复利，张数 `floor(500/(100*ask+双边手续费))`；不足 1 张则该结构不可执行。
- 三个固定结构：ITM `|delta|≈0.70`、ATM `≈0.50`、OTM `≈0.30`。相对 quoted spread >25%、bid≤0、ask≤bid 的合约不可选。
- 成交敏感性：主结果 100% quoted half-spread（ask→bid）；60% 和 40% effective-spread 只作执行敏感性，不改变判定。

## 机制/判据
1. 数据质量：每日日内覆盖、有效报价率、相对价差、目标 delta 偏差。
2. payoff：$500 固定风险 P&L、均值、胜率、中位数、偏度、最差笔、top 5% 对总利润贡献；ITM/ATM/OTM 对比。
3. “免止损”机制：用 QQQ path 统计入场后最大不利偏离、收盘方向收益；识别先触发 0.5σ tail 后最终方向正确的日子，比较 option 与现货止损。
4. implied hurdle：ATM call+put ask / spot 与实际剩余绝对位移，判断无条件买凸性是否覆盖权利金。
5. 小样本只可写 pilot。进入长期 v5 候选要求：至少 200 笔；ask→bid+手续费后平均 P&L>0、CI 下界>0；三结构校正后显著；且以 5% 资金风险 overlay 加入 corrected v5 后 ΔSharpe≥0.15、dev/test 同号。

## 迭代规则
若三种 delta 全负，不停止：先拆解为权利金过高、spread、方向错、或 trend displacement 不够；再依次测试（不改变主判定）：
A. 10:30 前无位移则平仓的时间止损；B. 只用现有 v5 已决定交易的日子；C. 1DTE 作为 theta/spread 对照；D. 真实 ATM implied move 对 displacement 的 encompassing test。任何从 pilot 结果选择的规则都标记事后，只能进入前向确认。
