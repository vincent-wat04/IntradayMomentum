# REPORT — 谱方向订单连续性：v5 entry机制pilot

## 状态更正（2026-12-29）

本报告中的 5 秒 `60/180/300` 秒短窗 FFT 不是 Wu、Zhang、Dai 的跨日 3 秒 volume-spectrum 分解。它发现的30分钟关系不再作为论文支持的潜在机会。按论文参数的因果重做见 `REPORT_PAPER_SPECTRAL_CONTINUITY_REDO.md`：paper energy 和纯周期 signed-flow phase 连下一60秒真实 flow 的机制检验都没有通过，且只有10个独立完整日。因此本分数冻结为历史探索记录，不进入150日后的经济检验，除非另行预注册一个新的 signed-flow 模型。

## 问题
unsigned volume spectral peak无法区分机械TWAP/VWAP与方向性母单。本pilot只在已有v5 entry后问：真实BUY−SELL订单流是否显示下一段仍会同向释放，从而使breakout后30分钟更可能延续？

## 样本
- 17个有完整QQQ tick、optrec重建v5 bar和至少一个entry的日期；
- 30 phases产生447个相关entry event；**独立单位最多是17日，不是447笔**；
- entry前10分钟按5秒聚合真实BUY−SELL aggressor volume；只用entry前数据。

## 分数
`continuity = aligned_5m_imbalance × spectral_concentration × predicted_next_60s_aligned_flow`。

- imbalance要求最近5分钟真实净流与breakout方向一致；
- concentration要求60/180/300秒候选频率在signed-flow残差中占比高；
- forecast要求该频率的当前phase预测下一60秒仍同向。

这刻意排除“volume大但买卖平衡”的机械执行流。

## 结果
控制30分钟时段固定效应、按日cluster：

| 目标 | continuity beta（bp/score单位） | cluster t | p |
|---|---:|---:|---:|
| 1分钟signed return | +18.7 | 0.31 | 0.76 |
| 5分钟 | +147.1 | 0.93 | 0.35 |
| **30分钟** | **+858.2** | **3.23** | **0.001** |

score的IQR约0.0044，因此对应约3.8bp的30分钟差异。17日中，15日可做daily high-minus-low比较，平均+3.34bp、中位+5.43bp、10/15日正，但sign p=0.30、t p=0.25。leave-one-day-out系数均为正（约+662至+985bp/score单位）。

## 正确解读
这是**有意思的机制线索，不是可交易证据**：
- 没有1/5分钟即刻效应，却在30分钟出现关系，符合“持续母单/慢价格压力”的叙述；
- 但cluster数量只有17、同日30 phases大量重叠，cluster p=0.001不应被当作最终显著性；
- daily高低组检验没有通过，说明当前证据还不足以选择阈值或跳过交易。

## 下一步
累计到至少150个完整tick session前，固定该连续性定义、候选周期和30分钟目标，不改公式。之后做：
1. 按日期walk-forward训练频率/normalization；
2. 固定top/bottom 20%阈值，只测试一次；
3. same-count随机skip placebo；
4. 完整corrected/PIT v5 30-phase回测；
5. 比较它作为entry filter、以及作为“高连续性时放宽tail stop”的holding-state信息。后者风险更大，必须保留右尾并独立检验。
