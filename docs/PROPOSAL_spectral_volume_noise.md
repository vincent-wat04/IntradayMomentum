# PROPOSAL — 谱成交量模型能否改善 breakout noise range 的 volume adjustment

状态：**预注册（执行前冻结）**。脚本 `studies/spectral_volume_study.py`，库 `quantkit/stats/spectral_volume.py`。

## 文献机制
Wu, Zhang & Dai, *Spectral Volume Models: Universal High-Frequency Periodicities in Intraday Trading Activities*（Management Science，DOI 10.1287/mnsc.2024.06215；SSRN 4230610）用 Fourier 分解从低信噪比成交量中恢复稳定的高频周期；dominant frequency 的解释方差代表机械化算法执行强度。论文发现该结构能改善成交量预测与 VWAP 执行，并与价格信息性/收益相关。

当前 v5 的入场带 volume adjustment 为
` s3 = clip(sqrt((cRV/S_RV)/(cV/S_V)), 1, 2) `：同样的异常波动若成交量不足，就放宽 breakout 带。这里 `S_V` 只是过去 20 日逐分钟累计成交量均值。谱模型可能从两条机制改进它：
1. **预测机制**：Fourier 正则化剔除 `S_V` 的分钟噪声、保留 U 型低频趋势和稳定高频周期，得到更准的因果期望成交量；
2. **信息机制**：周期性机械成交量不应与真正的信息型 volume surprise 等权。breakout 若只伴随预定 child-order 周期，延续性可能不同。

资料来源：论文摘要/元数据来自 [SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4230610)、[Management Science](https://doi.org/10.1287/mnsc.2024.06215)；公开实现说明参考 [QuantConnect Spectral Tick-Flow Signal](https://www.quantconnect.com/research/21066/intraday-volume-periodicity/p0)。内容均为转述。

## 数据
- 长历史：QQQ/TQQQ 1 分钟 OHLCV，2019–2026（恢复后 MD5: QQQ `b1d6e929…`）。
- 高频验证：QQQ/TQQQ mdrec tick + 10 档 book，共 25 个日期；只用于确认秒级周期和形成机制，不能独立证明长期策略收益。
- 最终经济检验必须进入 corrected/PIT v5；不用单腿或 v3 代替。

## 冻结步骤
### S0 谱复现与预测
对每个交易日，用严格滞后的 20 日数据：
- 基线：逐分钟成交量均值 `S_V20`；
- Spectral：先保留 Fourier 低频 `k=0..3`（U 型趋势），再从周期 3–90 分钟内选训练窗平均功率最高的 3 个频率；逆变换后非负化并保持预测日总量不变。
- 比较 10:00/10:30/.../15:30 的累计成交量预测 log-MSE、MAE，以及下一 30 分钟增量成交量预测。OOS 从 2021 开始。
- 高频数据按 1 秒和 5 秒聚合、去除平滑日内趋势，报告 dominant period 与 explained variance；用 block-shuffle null 判断峰值是否超出随机噪声。

S0 通过：Spectral 在 dev(2021–22)和 test(2023–26)的累计或下一段成交量误差都低于 `S_V20`，且 paired block-bootstrap CI 不含 0。

### S1 因果周期性与 breakout 延续
在每个检查时点，用当日至该时点的 volume residual，按过去 60 日学到的 dominant frequencies，计算 `periodic_share`（目标频率解释的去趋势成交量方差）和 `spectral_volume_surprise`。目标为随后 30 分钟方向收益与 MOC 方向收益；控制 breakout 强度、s3、时点和波动。dev 学方向，test 只验证，不在 test 改符号。

### S2 noise range 经济规则（仅固定三条）
1. `SP`：用 spectral 期望成交量替换 `S_V`，其余完全不变；
2. `MECH`：volume surprise 乘 `(1-periodic_share)`，机械周期量打折；
3. `CONF`：只在 periodic_share 对延续的 dev 系数为正时把其作为成交量确认；若 dev 系数为负，则同幅度反向。映射斜率只在 dev 拟合一次，test 冻结。

三条均重跑 30 phases、v4 线性 PPP，并进入 corrected/PIT v5（`pit_cap=True` + corrected 15:40 cost）。主判据：整体 v5 OOS ΔSharpe ≥0.15、dev/test 同号、block-bootstrap CI 下界>0、三配置 family-wise 校正后 p<0.05。否则不升级。

## 防止错误结论
- 1 分钟找不到秒级周期，只能说明分辨率不足；必须再检查 tick 数据。
- tick 只有约 25 日，最多证明机制/可测性，不能单独写“有收益”。
- 如果 S0 预测失败，继续做 S1 信息机制；成交量预测失败不等于周期性对 breakout 无信息。
- 所有 test 结果只跑一次；后续机制诊断标记事后，不用来选新参数。
