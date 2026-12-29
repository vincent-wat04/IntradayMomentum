# FEATURE DEFINITIONS — spectral_breakout v2（冻结的 OHLCV 版本）

本文件描述 `quantkit/stats/spectral_breakout.py` 和已提交 `spectral_breakout_event_features.csv` 的**实际数学含义**。这些字段来自 OHLCV proxy，不是 true order flow。为保留 v2 输出的可复现性，旧列名不改；未来代码不得把它们简称为“flow persistence”“sign entropy”或“coherence”而省略限定词。

## 输入与因果边界

- 每个 event 只使用 decision 前一分钟及更早的120根分钟 bar。
- activity profile 只使用过去20个完整交易日。
- 所有频率 band 固定为 5–10、10–30、30–60 分钟；线性去趋势、Hann taper、rFFT 用于 power。
- window length为120分钟，频率 resolution 是 `1/120 cycles/min`。这会造成有限频率分辨率和 leakage；结果只适用于该固定定义。

## Activity estimators

| 名称 | 数学对象 | 不能称为什么 |
|---|---|---|
| `mean_profile_*` | 过去20日同 minute volume 平均 profile 的 tapered spectrum | average daily power |
| `daily_power_*` | 过去20日逐日 detrend/taper power 后的平均 | mean-profile Fourier spectrum |
| `*_band_energy` | 指定 period band power / 全部 non-DC power | 方向性成交量 |
| `spectral_entropy` | non-DC power 权重的 Shannon entropy / `log(number_of_bins)` | buy/sell sign entropy |
| `spectral_concentration` | 最大单一 non-DC power / 全部 non-DC power | 真实执行算法概率 |

## OHLCV signed-volume proxies

- `SV_OC = volume × sign(close-open)`
- `SV_CC = volume × sign(close-previous_minute_close)`；window 首 bar 显式使用 window 外上一分钟 close。
- `SV_CLV = volume × (2close-high-low)/(high-low)`；zero-range bar 的 CLV=0，并记录 `clv_zero_range_count`。

这些是价格路径构造的 proxy，不能替代交易所 aggressor BUY−SELL volume。

## Legacy `signed_band_features` 字段审计

对每个 proxy 和每个 band，先把120分钟 proxy 做线性去趋势，再在固定 FFT grid 的该 band 上做 cos/sin least-squares projection。令重建 band component 为 `B_k(t)`。

| 已有 legacy 列 | 实际定义 | 正确描述 | 不应描述为 |
|---|---|---|---|
| `bandN_net_flow` | `B_N` 在最后一个 feature bar 的值 | **band-component endpoint** | 窗口累计净 signed volume |
| `bandN_gross_flow` | `Σ_t |B_N(t)|` | **band-component L1 magnitude** | 原始 gross flow |
| `bandN_energy` | tapered spectrum 在该 band 的 power share | **band spectral energy share** | order-flow energy 的真实估计 |
| `bandN_signed_flow_ratio` | endpoint / 平均 component magnitude | **endpoint-to-component-magnitude ratio** | buy/sell imbalance |
| `bandN_directional_persistence` | `direction × mean_t sign(B_N(t))` | **directional component occupancy alignment** | 时间上的真实 order-flow persistence |
| `bandN_sign_autocorr` | `sign(B_N(t))` 的一阶 autocorrelation | **component-sign autocorrelation** | trade-sign autocorrelation |
| `bandN_sign_entropy` | `sign(B_N(t))` 的正负占比 entropy | **component-sign occupancy entropy** | temporal BUY/SELL sign entropy |
| `*_directional_agreement` | 各 band endpoint sign 是否与 breakout direction 一致，按 band energy 加权 | **current band-component sign agreement** | 窗口累计 signed-flow agreement |
| `*_directional_agreement_weighted` | 同上，再按 `energy × |endpoint|` 加权 | **endpoint-magnitude weighted component agreement** | true aggressor agreement |

因此 v2 的 DA、persistence、entropy 都是从**振荡重建分量**派生的数学量。它们不等价于窗口内交易方向序列的统计量。

## 为什么 current sign entropy 接近 1

v2 feature-ready events 的 `*_band*_sign_entropy` 均值约 0.995–0.999，许多字段超过0.99的比例高于80%。这是预期的定义结果：

1. 去趋势的 sin/cos band component 在120分钟窗口中近似零均值，正负振荡自然各约一半。
2. Shannon entropy 在 `p_plus≈p_minus≈0.5` 时接近 `log(2)`；标准化后接近1。
3. filter 的振荡性和固定窗口覆盖多个周期，使该比率更容易趋向对称。

因此“低 entropy”没有在本规格中出现，不应被理解为“没有强方向交易”。也不能为了得到更低 entropy 而事后更换 entropy 定义、period、window 或 threshold。

若未来获准进行真实 aggressor-flow 研究，必须另行定义并预注册：

- tick BUY/SELL sign 的 temporal entropy；
- 多频带 direction disagreement；
- true signed flow 与 breakout direction 的 agreement。

它们不能与当前 legacy component entropy 共用列名或证据。

## Volume-price interaction 限定

`bandN_volume_return_coherence` 是单个120分钟窗口内、tapered volume 与 return 的 cross-periodogram ratio：

\[
\frac{|\sum_{f\in band}X_f\overline{Y_f}|^2}
{(\sum_{f\in band}|X_f|^2)(\sum_{f\in band}|Y_f|^2)}.
\]

它没有 multi-window averaging、Welch segment、confidence interval 或 sampling distribution。它是**exploratory spectral alignment statistic**，不是统计上稳健的 coherence estimator，也不能单独解释成 forward price prediction。

`bandN_cross_phase_lag` 同样只是这个单窗口 aggregate cross-spectrum 的 angle；它描述 contemporaneous alignment，不是因果领先关系。

## VWAP 与价格 proxy

- VWAP 是 strict trailing 5/15/30-minute typical-price VWAP。
- `volume_weighted_momentum`、`price_impact_proxy`、`absorption_proxy` 都是 OHLCV bar proxy。
- 它们与价格的 contemporaneous 关系必须和 forward label 分开报告。

## 状态

v2 的 long-history OHLCV track 已关闭。上述字段与负向结果保留作复现、定义审计和未来真实 flow 研究的反例，不进入 live、PPP、entry filter 或新参数搜索。
