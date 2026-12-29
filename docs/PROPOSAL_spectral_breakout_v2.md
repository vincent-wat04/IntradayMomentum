# PROPOSAL — v2 多尺度 activity / signed-volume / price 谱与实际 v5 Noise-Band breakout

状态：**预注册，尚未运行 v2 结果**。本文件在 `REVIEW_spectral_PR16.md` 审计完成后冻结。它不改变 live、phase-0、s3、sizing、exit 或成本；任何经济试验只在研究分支运行。

## 0. 事件与样本边界

- 唯一事件集：`spectral_event_dataset.py` 从 actual phase-0 v5 state machine 的 entry fills 构造。检查时点仅为 `10:00,10:30,…,15:00`；FOMC 仅现有 late-only 分支；FFA skip、周一 skip、`reentry="hold"`、band+tail 都保留。
- feature timestamp 是 decision timestamp 的**前一分钟收盘**。不读取 decision bar、entry bar 或后续 bar。
- fill/label起点是 actual next-minute fill price；1/5/30分钟 label endpoint 是 entry 后对应分钟的 open，严格位于 feature timestamp 之后。
- 所有 M0–M8 使用同一个 feature-ready event population：只有 decision 前至少120个完整1分钟 bar，且前20交易日 minute-volume profile 可用的 canonical events。120分钟是30–60分钟 band 至少有两个完整周期的可识别要求，不是调优的窗口。早于该门槛的实际 v5 entry 保留在 event table，但不进入任何 v2 model comparison。
- dev = 2019–2022，test = 2023–2026。两段均已被历史研究使用，不叫独立未触及样本。

## 1. 固定频率、预处理与 feature family

分钟 FFT 使用固定120分钟 trailing window，末端为 decision 前一分钟：

- 线性去趋势；Hann taper；rFFT；非 DC power 按 Parseval 归一化。
- 频率分辨率为 `1/120 cycles/min`。固定 period bands：5–10、10–30、30–60 分钟。
- 不在 test return 上选择频率、window、band 或 threshold。
- `mean_profile_spectrum` 与 `average_daily_power_spectrum` 是不同 estimator，均保留：前者对过去20日 mean minute-volume profile FFT；后者对过去20日逐日去趋势/taper power 的平均。不得混称。

### Signed-volume proxies

对每个分钟 bar：

- `SV_OC = volume × sign(close-open)`；
- `SV_CC = volume × sign(close-previous_close)`；
- `SV_CLV = volume × (2close-high-low)/(high-low)`；zero-range 或不可用 bar 的 CLV 为0并记录 missing flag。

它们都是 OHLCV proxy，绝不称 true aggressor flow。true BUY−SELL flow / order-book 只在累计150个完整 tick session后单独研究。

### 每个 band 的固定变量

`net flow`、`gross flow`、band energy、directional persistence、signed-flow ratio、sign autocorrelation、volume-return coherence、cross-spectral phase lag。bandpass net flow 是 trailing-window bandpass reconstruction 在**最后一个 feature bar**的值；不是整窗和，避免周期完整时机械抵消。

跨三个 band：

\[
DA=\frac{\sum_k w_k 1\{direction\cdot sign(NetFlow_k)>0\}}{\sum_k w_k},\quad
DA_w=\frac{\sum_k w_k|NetFlow_k|1\{direction\cdot sign(NetFlow_k)>0\}}{\sum_k w_k|NetFlow_k|}.
\]

固定 `w_k=band energy_k`。sign entropy 是各 bandpass reconstruction 在120分钟窗口中的正负号熵，按 `log(2)` 标准化；只能与 DA 同时评估。

VWAP 为 strictly trailing 5/15/30分钟 typical-price VWAP，输出 distance、slope 和 directional alignment。

## 2. 标签

主标签：direction-adjusted 30-minute forward return。

次标签：1分钟、5分钟、MFE30、MAE30、actual v5 paired-event P&L。30分钟 return 是机制标签，不替代现有 exit。

## 3. 预注册假设与反证

| 假设 | 机制 | 主目标 | 反证条件 |
|---|---|---|---|
| H1 Activity spectrum | 稳定多尺度 activity 不只是总 RVOL | r30、P&L | M2 对 M1 dev/test无一致增益；机制系数不通过多重检验 |
| H2 Signed volume | 方向性成交代理超出总量 | r30、P&L | M3 对 M2无一致增益 |
| H3 Absolute directional energy | 大绝对 bandpass flow 可能代表持续执行 | r30 | net flow 之外系数不稳定/不单调 |
| H4 Directional agreement | 多尺度同向执行支持 breakout | r30 | DA/DAw 无单调性或 dev/test异号 |
| H5 Sign entropy | 低熵只在与高DA结合时代表单向流 | r30 | 熵或其与DA的冻结联合项无增益 |
| H6 Directional persistence | 同号流减少反向路径风险 | MFE30/MAE30 | 对MFE/MAE无一致方向 |
| H7 Impact/absorption | 高量低价响应与有效冲击区分真/假突破 | r30/P&L | 影响与absorption proxy 无增量 |
| H8 Cross-spectrum | volume-return 同频 coherence/lag 反映信息传递 | r30 | coherence/lag 无增量 |
| H9 VWAP alignment | 多尺度流与VWAP同向时更可能延续 | r30 | VWAP 家族无增量 |
| H10 Combined economics | 经机制门的特征能改善完整 corrected/PIT v5 | full portfolio | 不满足全部经济门 |

每个 H1–H9 family 的线性系数用 HAC 和 day-cluster 两种标准误；报告 early-2022 OOF 与2023–2026 OOF 符号、quintile monotonicity、MonoScore、calibration、block-bootstrap CI。M1–M8 的 primary r30 model-score p 使用 Holm family-wise adjustment；另报 day-block max-|t| permutation 诊断，但不将其误称为 Romano–Wolf hypothesis correction。

## 4. 固定 ablation models

- M0：现有 state/noise-band variables（s3、band distance、sigma、clock、FOMC/FFA state）。
- M1：M0 + RVOL。
- M2：M1 + activity spectrum。
- M3：M2 + 三种 signed-volume proxy family。
- M4：M3 + DA / DAw。
- M5：M4 + entropy。
- M6：M5 + directional persistence。
- M7：M6 + trailing VWAP。
- M8：M7 + price impact / coherence / phase lag。
- M9：wavelet，只有 M8 在机制与统计门都通过时才实现；本轮不运行。

主规格是 ridge-penalized linear probability / linear return models，penalty只在 dev 内 purged walk-forward 选取；logistic positive-r30 是并行 calibration 规格。不得加入 GBDT、LSTM、Transformer 或大规模特征搜索。

## 5. H1/H2 的一次性 noise-band 经济尝试

用户要求检验 spectral-decomposed volume 能否替换现有 sota volume-adjusted entry band。固定四个候选，均只改 entry `s3`，不改 stop band、phase、FFA、FOMC、sizing、PPP、exit、成本：

1. **SP-MPF（H1）**：用过去20日 mean-profile Fourier low-pass-5min 的 expected cumulative volume `S_V^MPF` 替换现有 `S_V`：

\[
s3^{MPF}=clip\left(\sqrt{(cRV/S_{RV})/(cV/S_V^{MPF})},1,2\right).
\]

low-pass 保留周期≥5分钟的 fixed Fourier components，避免现有 profile 的 sub-5-minute noise；不按收益选峰。

2. **SV-OC（H2）**、3. **SV-CC（H2）**、4. **SV-CLV（H2）**：

\[
s3^{SV}=clip(s3\times\exp[-0.5\,SFR],1,2),\quad
SFR=direction\times\frac{\sum_{120m}SV}{\sum_{120m}|SV|}.
\]

`0.5` 是预先固定的 log-band half-scale，不从结果拟合。三 proxy 都报告，作为一个 H2 family 做 Holm 一侧正增益的 block-bootstrap 校正；不得从三者中挑最优后另报单一结果。

这四个候选的 baseline 是当前 phase-0 corrected/PIT v5；SP-MPF 对应 H1，SV 三个对应 H2。所有候选必须先通过相同 actual-event mechanism table，才解释经济表；即使 strategy points positive，也不能绕过该顺序。

**偏离记录：** 用户明确要求先尝试 H1/H2 的 noise-band 替换。因此本轮在机制/ablation 未通过后仍运行了上述四个固定 candidate，且全部标为 `exploratory_user_requested_direct_band_test`。该直接经济表只能否定候选，不能成为采用证据。

## 6. 统计与经济门

- 日期 split、expanding/purged walk-forward；额外跑21 trading-day embargo robustness。
- day-cluster、HAC、10-day block bootstrap；同一 block indices 比较。
- M1–M8 model score 使用 Holm family-wise correction；H2 三 proxy economic candidates 使用 Holm 一侧正增益 block-bootstrap p；trial registry 记入新增四个经济配置和模型 family。
- 经济门：full v5 incremental Sharpe ≥0.15、dev/test同向、95% CI、PSR/DSR、portfolio attribution、execution-cost review。任一失败则不升级。
- 不优化30分钟 check offset；保持 phase-0。

## 7. 高频边界

当前十个独立完整 tick event 日只能验证数据完整性/definition，不能做 H1–H10 的独立经济结论。true aggressor-flow、book imbalance、true directional entropy 与 cross-frequency flow agreement 等到150完整 tick session后，使用本文件不变的 event schedule 另行预注册。
