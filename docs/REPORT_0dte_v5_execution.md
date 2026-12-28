# REPORT — 完整 v5 信号映射到 QQQ 0DTE（纠正独立breakout测试）

## 结果更新（2026-12，ThetaData Value历史NBBO）

本报告中的32日optrec pilot已被更长历史、真实Moomoo non-US费用和**无exit-survivorship过滤**的 `REPORT_THETADATA_VALUE_0DTE.md` 超越。此前ITM70 pilot正向只代表小样本机制，不能作为候选。Theta replay（368 v5 0DTE日期）显示ITM/OTM/vertical三种无条件替换在完整v5组合均显著变差；两轮P-vs-Q cheapness MC也无排序能力。当前期权结论：不接入v5，不开shadow。

## 纠正
此前 `option_0dte_breakout_study.py` 测了外部文章式的首次 paper-band breakout，不能回答“我们的 v5 edge 能否用期权执行”。该结果保留为外部机制对照，但不再作为项目结论。

本报告只使用我们的信号：14日同分钟 noise area × 入场 `s3`、周一排除、FFA-P、FOMC≥14:30、phase-0、band+tail stop、sigma14 vol target、15:40。PPP 与 v5 `cρf` 不改变方向和时点，只改变预算。

## 重建限制
期权数据与历史分钟数据不重叠。用 optrec 的 QQQ 10秒 bid/ask/累计量重建2026-10-19至12-24分钟OHLCV，并以10月2日前最后20个完整日初始化 rolling profile。之后只用已录制的过去日期更新；中间缺失交易日导致 profile 不是逐位 live replay。FFA-P 用更新至12月24日的完整 Yahoo daily high/low 重算，32个录制日预测排名均高于20% skip阈值（样本处于较高预期振幅regime），所以本样本没有FFA跳过日。

重建得到：32个期权录制日，16个真实v5交易日、16笔phase-0交易；15日有可用期权entry/exit报价。

## 风险口径
文章的$500预算不适用于$500k v5账户，并会令ITM在约一半日期买不起。v5 tail-risk基准为 `e_vt×0.5σ≈1% capital`，因此基础权利金预算设为$5,000/笔；PPP和`cρf`只会把现货与期权预算同比例缩放。

## 真实ask→bid结果
`EXACT`：期权严格跟随v5 entry和band/tail/15:40 exit。

| 结构 | n | 平均P&L | 中位P&L | 胜率 | 总P&L | 投入权利金平均回报 |
|---|---:|---:|---:|---:|---:|---:|
| ATM50 | 15 | +$829 | −$196 | 46.7% | +$12,431 | +16.9% |
| **ITM70** | **15** | **+$565** | **+$497** | **53.3%** | **+$8,475** | **+11.3%** |
| OTM30 | 15 | +$485 | −$2,582 | 33.3% | +$7,277 | +10.2% |

按同一1%风险把原v5现货/TQQQ trade归一化后，样本均值为 −$270/笔。期权相对现货平均差：ATM +$1,099、ITM +$835、OTM +$755；但15笔bootstrap区间全部跨0。期权自身均值CI也跨0：ITM约[−$1,289,+$2,529]。

`NOSTOP`（首个v5方向持有至15:30）没有明显优于精确v5退出：ATM仅+$50/笔、ITM+$57、OTM+$206，配对区间均跨0。因此当前正向pilot来自**我们的noise-band方向/过滤**，不是外部文章的“期权不止损”主张。

## 结构判断
- **ITM70最适合我们的v5**：唯一中位数为正、胜率>50%、偏度较低、top3赢家占正利润约64%。它更像资本效率更高的TQQQ替代执行。
- ATM有更高均值，但中位数负、top3占正利润71%，更依赖少数趋势日。
- OTM具有文章所说的convexity，但中位损失−$2,582、胜率33%、top3占正利润82%，目前不适合v5。

## 判定
这是**正向但严重欠功效的pilot**，不能上线或写成已确认edge。正确的前向候选为：

> 保持完整v5信号与exit不变，用约0.70 delta的QQQ 0DTE ITM替代同风险TQQQ执行；ask买、bid卖，权利金风险按现有1% tail budget×PPP×cρf。

需要至少200笔真实/影子报价映射；主判据为期权相对同信号TQQQ的配对P&L均值CI下界>0，并在完整corrected/PIT v5中ΔSharpe≥0.15。当前不改实盘。
