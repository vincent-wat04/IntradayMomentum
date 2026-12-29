# REPORT — 按论文参数重做 volume spectrum 与 v5 signed-flow continuation

## 结论

这次才回答原问题。之前的 5 秒 `60/180/300` 秒短窗 FFT 和其 `continuity` 乘积，**不是** Wu、Zhang、Dai 的谱分解；不能再称为论文支持的潜在机会。

按论文参数重建后，QQQ 的历史 cross-day volume spectrum 仍显示可测的周期能量，但该能量和用其频率得到的 signed-flow 相位，均没有预测下一 60 秒真实同向 flow，也没有单变量预测 breakout 后 30 分钟方向价格。当前只有 **10 个**独立完整 tick 日，不能把联合回归里的小 p 值当证据。没有形成 entry filter、PPP 特征或交易规则。

## 为什么旧版的问题是实质性的

旧版：

- 对入场前 **10 分钟**的 5 秒 BUY−SELL flow 做 FFT；
- 在我们自己选的 60、180、300 秒里挑功率最大的一个；
- 用 `[1,t,sin,cos]` 拟合，然后把**截距和线性趋势也带进**未来 60 秒均值；
- 把它与不平衡和频率功率直接相乘，再用 30 分钟价格收益评判。

这混合了近期净流水平、趋势、频率选择和相位，且没有先验证“相位预测下一分钟真实 flow”。旧版的 30 分钟系数只能是一个小样本机制线索，不能归因给论文的 volume spectrum。

## 论文参数重建

原论文是 [Wu、Zhang、Dai](https://doi.org/10.1287/mnsc.2024.06215)。官方 SSRN 和 INFORMS PDF 在本运行环境被 Cloudflare 拦截。参数通过[公开的逐式转写](https://github.com/findwoods/findwoods.github.io/blob/3531ef4a9506c94caa9e21473019667cd1591729/%E6%97%B6%E9%97%B4%E5%BA%8F%E5%88%97/Spectral%20Volume%20Models%20Universal%20High-Frequency%20Periodicities%20in%20Intraday%20Trading%20Activities%20Part3.ZH%E8%A7%A3%E9%87%8A.html)重建，待取得原 PDF 后逐式复核。以下不是我们搜索出来的参数：

| 项 | 论文美国设定 / 本次实现 |
|---|---|
| activity | 交易笔数，不是 signed volume |
| 网格 | 3 秒，09:30–16:00，共 `T=7,800` bins |
| 跨日 | 先把同一 clock-time 的 `D` 个交易日平均成典型日 profile |
| 趋势 | 居中移动平均 `q=100`，即 201 bins / 603 秒 |
| 频率 | `λ_j=jπ/500, j=1,…,500`，不从数据另挑频率 |
| autocovariance | 去趋势 profile 的 `h=0,…,500`；这里 `H=n=500`，不是新调的 bandwidth |
| 强度 | 论文的余弦反变换 `â²_j=(2/n)[2Σ_{h=1}^nγ̂(h)cos(jπh/n)+γ̂(0)]` |
| 能量 | `fVR_j=â²_j/[2γ̂(0)]`；该分母等同论文的 `2σ²/D+Σa²` |

`λ_j` 在论文中是完整固定网格，**没有**“先从 QQQ entry 里找最优频率”这一步。我们只在其后按论文的展示方式取强度最大的三个正 `â²_j`，用于定义一个可估计的 signed-flow phase 扩展。`top-3` 是该扩展的明确限制，不是优化过的交易参数。

## 论文没有提供的部分：方向相位

论文估计的是 unsigned activity 的 `a²_j`。平方强度没有方向，也不识别当前某笔 order 的 phase。为了回答 v5 breakout 的问题，必须做一个最小、明确标记的扩展：

1. 每个 entry 日只用此前完整 session 的 paper spectrum 得到 top-3 `λ_j`。
2. 对**当天开盘至实际 entry 前**的 3 秒 BUY−SELL flow，在这三条固定 `λ_j` 上联合拟合 `intercept + cos + sin`。不设短窗、不再从 signed flow 选频率、不加线性趋势。
3. 仅用周期项得到 `phase_3s` 与 `phase_60s`。`phase_60s` 是未来 20 个 3 秒 bin 的平均预测，标准化为 entry 前 signed-flow 标准差。
4. 真实机制标签是同样 20 个 bin 的 `actual_flow_60s`。价格主结果是 1、5、30 分钟 signed return。

这解释“为什么看 60 秒”：它是检验“相位是否真的预测下一段订单流”的**机制目标**，不是 30 分钟 alpha 的替代。两者必须分开。对周期恰好整除 60 秒的分量，其 60 秒均值会自然抵消；这不是失败后可以修改 horizon 的理由，而是这个统计量的限制。

## 样本与数据质量

原始 mdrec 目录有 37 个日期名，但只有 **21 个**完整 QQQ session 通过数据门槛：09:35 前已有RTH tick、15:55 后仍有RTH tick、regular-session 活跃秒占比至少95%，且排除半日市、截断日、损坏日或**任一不可读的 QQQ ticker chunk**。每个 entry 只可使用之前完整 session；需要至少5个。

447 个原 pilot events 中：

- 271 个可用，来自 **10 个独立交易日**；
- 105 个因不足5个历史完整 session 不能估计；
- 71 个来自无效 entry session。

因此这不是论文 2019–2021 长样本的复现，也不是经济检验。它只是对当前录制数据做严格因果的参数重建。

价格标签也严格从实际 entry timestamp 前最后一个已完成 3 秒 bin 开始，到各个 horizon 前最后一个 bin 结束；不把 entry bin 内的成交价格混进基准价。

## 描述结果

271 个 event 的 prior complete session 数中位数为11，范围5–20。能量指标：

| 指标 | 均值 | 中位数 | 范围 |
|---|---:|---:|---:|
| peak fVR | 1.67% | 1.68% | 1.22%–2.12% |
| top-3 fVR | 4.66% | 4.40% | 3.56%–5.92% |
| dominant period | 381 秒 | 300 秒 | 60–750 秒 |

小样本下的 dominant period 从60秒到750秒、其中位数为300秒，不是论文美国全市场最常见的1分钟。这恰好说明 5–20 天的先验不应被拿来宣称“复现了美国样本的频率分布”。

## 冻结检验结果

所有标准误按交易日 cluster。下面的 `p` 只有 **10 个** cluster，不作显著性宣称。

### 先检验 60 秒机制

| 预测变量 | 对 `actual_flow_60s` 的单变量 cluster t | p |
|---|---:|---:|
| peak fVR | 0.89 | 0.37 |
| top-3 fVR | 1.36 | 0.18 |
| entry 前 5分钟不平衡 | −0.82 | 0.41 |
| phase_3s | −0.33 | 0.74 |
| phase_60s | −0.65 | 0.52 |

也就是说，这个参数重建下，所谓“相位对下一60秒同向预测”本身没有验证成功。旧版没有做的第一道机制门槛在这里就没有通过。

### 再看价格结果

对 `r30m` 的单变量 t：peak fVR −0.26、top-3 fVR −0.18、`imb5` −1.04、`phase_3s` −0.55、`phase_60s` −0.73，全部远离稳定证据。1分钟、5分钟的单变量表也没有支持连续性。

联合模型中 `phase_60s` 对1分钟、`phase_3s` 对5分钟出现小 p（约0.033、0.037），但对主目标30分钟没有对应结果。它们都只有10个日 cluster；energy变量在同一天的30个 phase 完全相同，且联合模型存在明显共线性。按预注册不能从这些偶发短 horizon 系数中挑出规则。

### 每日等权 high-minus-low

对同日内有变化的 `imb5`、`phase_3s`、`phase_60s`，固定按日中位数分组后再跨日等权。paper fVR 本身是日变量，无法做同日 high-low，因此只留在跨日 cluster 回归。9个可分组日中：

- `phase_3s` 的高低组对下一60秒真实flow平均差为 +0.0086 个 pre-entry 标准差，但只有 6/9 日为正；
- `phase_60s` 的对应差为 −0.0259，只有 4/9 日为正；
- 两个 phase 分数对30分钟价格的日均差分别 −3.9bp、+0.3bp，正号日均只有3/9。

这与单变量 cluster 回归一致：没有可复制的 continuation 机制。

## 与先前“potential opportunity”的关系

旧版为什么会出现 30 分钟线索：它把近期 signed flow 的水平和线性趋势带进了所谓的“60秒相位预测”。这与论文 `a²_j` 的 volume energy 不是同一对象。新方法中，paper energy 和纯周期 phase 都没有通过先验的 flow 机制检验。

因此 signed-flow continuation 不再是被保留的潜在 deployment opportunity。它可以保留为数据积累后的研究问题，但需要从头预注册新的、独立的 signed-flow 模型；不能拿旧结果证明继续调它。

## 文件

- `studies/paper_spectral_continuity_redo.py`：冻结重做。
- `outputs/tables/paper_spectral_continuity_redo_sessions.csv`：session质量审计。
- `outputs/tables/paper_spectral_continuity_redo_events.csv`：逐 entry 的因果指标。
- `outputs/tables/paper_spectral_continuity_redo_summary.csv`：冻结回归表。
- `outputs/tables/paper_spectral_continuity_redo_daily_high_low.csv` 与 `_summary.csv`：相位/不平衡的每日等权 high-minus-low 诊断。
- `REPORT_spectral_paper_rescore.md`：已明确标为 withdrawn，不再作为论文复现证据。
