# REPORT — 谱量价关系、固定检查时点与当前phase排名

## 当前相位
服务器live runner明确使用 phase-0：10:00、10:30…15:00。

在当前完整流水线（s3、FFA-P、FOMC、linear PPP、corrected 15:40 cost、PIT v5）中，30个offset结果：

- **phase-0 OOS Sharpe 2.366，30个中第1，97百分位**；dev第4（1.792），test第1（2.700）。
- 30-phase标准v5 Sharpe 2.213；uniform30日收益均值Sharpe 2.209。
- phase-0相对uniform30 ΔSharpe +0.157，但block-bootstrap CI [−0.293,+0.549]，不显著。
- 次优offset 15（2.292）、12（2.275）、24（2.272）、18（2.270）。相邻offset 1/29只有2.087/2.109，phase-0不是宽平台。
- phase的dev/test Spearman只有0.263，排名不稳定。
- 每年用过去数据选best offset：OOS Sharpe 2.057；选3相位plateau 2.055，都明显差于固定phase-0。历史相位优化不可学习。

结论：没有历史空间把phase-0换成另一个固定offset。phase-0目前最好，但优势CI很宽、形状尖锐，仍含显著phase luck。不能用全样本winner证明应继续固定；正确验证是phase-0 vs预先随机phase的前向实验。

## 成交量周期相位
长历史去除20日同分钟季节项后：

- 5分钟周期phase-locking最清晰：all/dev/test 0.127/0.149/0.116，volume peak约在每5分钟后的0.3–0.7分钟；phase-0恰好落在round-5活动峰附近。
- 60分钟周期也稳定：locking约0.108，peak约每小时第43–45分钟。
- 10/15/30分钟locking弱且dev/test phase不稳；30分钟locking仅0.011。

v5 offset Sharpe曲线的5分钟harmonic在offset 0达到峰值，但只解释7.2%横截面差异；30分钟harmonic解释25.3%，峰在offset20而不是0。故round-clock volume可能解释phase-0的一小部分，但不能解释其大幅领先。

## 量价关系
长历史1分钟 `sign(return)×volume` 代理与同时段return在候选频率上coherence约0.41–0.49，但这是用价格符号构造flow造成的机械相关，不能视为预测。

真正的下一30分钟检验：过去60日估计的volume phase是否调节signed-volume对未来收益的影响。5/10/15/30/60分钟所有joint p均不显著，且基础flow系数dev为负、test近零/正，符号不稳。60分钟最接近的dev p=0.063在test变成0.914。

26个完整tick日的真实aggressor BUY−SELL flow：

| 周期 | flow/return coherence | 未来60秒flow系数日中位(bp尺度) | 系数为正的日比例 |
|---|---:|---:|---:|
| 60秒 | 0.054 | −0.0125 | 46% |
| 180秒 | 0.058 | −0.0058 | 46% |
| 300秒 | 0.008 | −0.0115 | 42% |

- tick真实aggressor flow在60/180/300秒频率上的coherence仅0.054/0.058/0.008，未来60秒flow系数日中位接近0且正号日仅42%–46%。
- TQQQ盘口按30分钟offset分组，spread约1.989–1.996bp、L1深度约9.0k–10.0k股；phase-0下一分钟的spread 1.990bp、深度9.05k，不是流动性最优offset。phase-0的收益领先也不能由简单执行流动性解释。

即：周期成交量真实存在，但在QQQ上主要表现为机械执行活动，不产生稳定的未来价格变化。现阶段不能用谱phase动态调整noise band或check time。

## 决策
- 保持phase-0，不按历史rank改成其他offset。
- 不把谱phase加入entry filter/PPP。
- 若要验证phase-0是否真有round-clock结构优势，做前向双臂：phase-0 vs每日开盘前预先随机一个全天固定offset；至少252日。不能逐check抖动，因为那改变30分钟持仓状态机。
- 谱结果继续用于执行/VWAP研究，而非方向alpha。
