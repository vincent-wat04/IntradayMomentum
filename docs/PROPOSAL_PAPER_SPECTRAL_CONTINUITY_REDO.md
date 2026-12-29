# PROPOSAL — 按 Wu、Zhang、Dai 的美国样本谱分解，重做 v5 signed-flow continuation

状态：**执行前冻结**。本文件取代先前把短窗 FFT 误称为“论文式”的尝试。它不选择交易规则，也不修改 v5。

## 0. 更正目标

原问题有两个层次，不能混在一个乘积里：

1. **论文层**：QQQ 的交易活动是否有稳定的、跨日的、短周期能量？
2. **v5机制层**：在一个已有的 v5 breakout entry，当前 signed flow 的相位是否预示下一 60 秒仍同向；若是，该机制是否与随后 30 分钟价格延续有关？

下一 60 秒是机制中间变量，不是 alpha 的最终目标。价格的主目标保留为 entry 后 30 分钟 signed return；同时报告 1 分钟和 5 分钟。旧版把 60 秒预测直接乘进 `continuity`，但没有先验证它预测下一 60 秒真实 signed flow。这一版先做该验证。

## 1. 文献方法与来源状态

论文：Wu, Zhang & Dai, *Spectral Volume Models: Universal High-Frequency Periodicities in Intraday Trading Activities*, [SSRN 4230610](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4230610)，[Management Science DOI](https://doi.org/10.1287/mnsc.2024.06215)。官方 SSRN 和 INFORMS PDF 在本环境被 Cloudflare 拦截，不能从原始 PDF 逐页复核。

可复核的公开逐式转写显示美国设定为：3 秒采样、`T=7,800`，`q=100`（201 个 bin，603 秒居中移动平均），`n=500`，

`λ_j = jπ/n, j=1,…,n`，

并在 `h=0,…,n` 上估计去趋势跨日平均序列的自协方差，再以离散余弦反变换得到 `â²_j`。该转写是第三方材料，不替代论文 PDF；本研究将它标为“论文参数重建”。取得原始 PDF 后必须逐式复核，再把该标签移除。

## 2. 论文层：严格因果的 volume spectrum

对每一个 v5 entry 日 `d`：

- 只使用 `d` 前已经完整录制的 QQQ regular-session tick 日；不使用 `d` 当天的任何 volume 来估计 spectrum。
- 以 09:30:00 为起点聚合为 3 秒 bin，共 7,800 个 bin。原始量是**交易笔数**，不是 signed volume，和论文美国主量一致。
- 仅接受完整录制日：09:35 前开始、15:55 后结束、至少 95% 的秒有交易；已知半日市、截断 session 或任一不可读的 QQQ ticker chunk 排除。
- `D_d` 是所有可用的过去完整 session。最少 `D_d=5` 才报告；不把 17 日误写成论文的 2019–2021 长样本。
- 形成跨日同 clock-time 平均 `V̄_{t,d}`；用论文 `q=100` 居中移动平均去趋势。有效区间是 `t=101,…,7700`。
- 对去趋势序列计算 `γ̂_d(h)`，`h=0,…,500`，分母为有效配对数量。
- 以论文公式计算

`â²_{j,d} = (2/n)[2Σ_{h=1}^n γ̂_d(h)cos(jπh/n) + γ̂_d(0)]`。

不扫 `n`、`q`、采样间隔或频率。周期为 `P_j=2n×3/j=3000/j` 秒。

能量指标固定为：

- `fVR_{j,d}=â²_{j,d}/[2γ̂_d(0)]`；这是论文 fVR 的可识别形式，因为分母等于 `2σ²/D + Σa²`。
- `peak_fVR_d=max_j fVR_{j,d}`；
- `top3_fVR_d=Σ` 三个最大正 `fVR`；
- `dominant_period_d=P_argmax`。

`â²<0` 不被解释为能量；取 top-3 时只从正值中排序。这个截断只影响“能量”汇总，不改论文的基础估计表。

## 3. signed-flow 相位：明确标为对论文的最小扩展

论文只对**unsigned activity**估计 `a²_j`，所以它提供能量和频率，不提供单笔入场的 signed-flow 相位。下面是唯一扩展，且不重新选择频率：

- 从论文层的前三个正 `â²_j` 取得 `λ_j`。
- 对当日从开盘到 entry 前的 3 秒 signed aggressor flow `q_t=BUY_t−SELL_t`，在固定的三条 `λ_j` 上作联合 OLS：

`q_t = c + Σ_{j∈top3}[b_j cos(λ_j t)+d_j sin(λ_j t)] + e_t`。

不设滚动窗口，不从 signed flow 再选频率，也不加线性趋势。`c` 只吸收这段样本的平均流。
- 周期项预测定义为 `q̂^cyc_{t+h}=Σ[b_j cos(λ_j(t+h))+d_j sin(λ_j(t+h))]`。
- `imb5 = side × Σ q_{t-100:t-1}/Σ|q_{t-100:t-1}|`，即同一份 lossless 3秒 signed flow 的严格 entry 前5分钟，不再读取旧5秒pilot CSV。
- `phase_3s = side × q̂^cyc_{t+1}/sd(q_{1:t})`。
- `phase_60s = side × mean(q̂^cyc_{t+1:t+20})/sd(q_{1:t})`。

`phase_60s` 必须单独报告。某个周期若刚好整除 60 秒，它的完整周期平均理论上会抵消；这是正确的可证伪结果，不允许改 horizon 来躲避它。

真实机制标签：

`actual_flow_60s = side × mean(q_{t+1:t+20})/sd(q_{1:t})`。

先检验 `phase_3s` 和 `phase_60s` 对它的解释，再检验各个冻结变量对 `r1m`、`r5m`、`r30m`。

## 4. 冻结检验表

独立单位是交易日，所有回归按日 cluster。只报告、不设交易阈值：

1. paper `peak_fVR`、`top3_fVR`、`dominant_period` 描述统计；
2. `phase_3s`、`phase_60s` 对 `actual_flow_60s`；
3. `peak_fVR`、`top3_fVR`、`phase_3s`、`phase_60s`、entry 前 `imb5` 分别对 `r1m`、`r5m`、`r30m`；
4. 一个联合模型只含上述五个变量，不能从结果中删变量或加入交互项；
5. report 每日等权 high-minus-low 图表，但不从中选阈值。

样本只有约 15 个完整 tick session，结果只能诊断方法。无论 p 值如何，不进入 v5、PPP 或 entry filter。至少 150 个完整 session 后才能按同一规格作唯一经济检验。

## 5. 先前结果的状态

`REPORT_spectral_paper_rescore.md` 使用 1 秒、6 个外部周期和 Bartlett estimator，不是本文件定义的论文参数重建。它必须标为 **withdrawn / 不作为论文复现证据**。旧 5 秒 continuation 的 30 分钟线索也不再被称为论文支持。
