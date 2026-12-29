# PROPOSAL — true order-flow / order-book 研究，实际 phase-0 v5 breakout

状态：**仅 proposal，禁止运行经济检验，禁止改 live。** 本文件是关闭 OHLCV spectral track 后的独立研究方向，不是 v2 的参数延伸。

## 问题

在 actual phase-0 v5 Noise-Band breakout entry 前，真实 aggressor BUY−SELL flow、order-book imbalance、被动流动性补充和跨尺度方向一致性，是否提供超出既有 state/noise-band variables 的**机制信息**？

核心前提：OHLCV proxy 不能代替真实 trade direction 或 passive liquidity。必须使用 recorder 的交易方向、成交量、盘口更新与 quote/mid price。

## 事件与时间边界

- 事件只能来自 canonical `spectral_breakout_events.csv` 的 phase-0 actual entry；不能创建每分钟 band-out，不能改变 phase offset。
- feature cutoff 是 decision timestamp 前最后一个完整 tick/bar；entry 是现有 next-minute actual fill。
- FOMC late-only、FFA skip、周一 skip、`reentry="hold"`、band+tail、sizing 和 exit 保持不变。
- 先收集至少 **150 个完整 tick session**。150是 operational collection target，不是自动足够 power 的保证。
- 任何经济主张前，先以独立交易日为单位做 sample-size / power assessment：报告 event per day、intraday correlation、effective independent days、给定 effect size 下的 cluster-aware power 与最小可检出效应。

## 数据质量 gate

每个 tick session 必须：

- regular session 在开盘后5分钟内开始、15:55后仍持续；
- 无不可读 ticker/book chunk；
- trade sequence 可去重；
- BUY/SELL/neutral/contingent volume 分别报告；
- quote/book timestamp 与 trade timestamp 对齐；
- 不完整日不插补为完整日。

保存 session audit、missing reason、ticker/book coverage、active second share。至少150个完整日以前只允许数据质量和描述性表，不允许回测 filter 或 portfolio economics。

## 预注册 feature families

### F1 True signed trade flow

在固定 30秒、1分钟、5分钟、15分钟、30分钟尺度，计算：

\[
Q_h=BUY\ volume_h-SELL\ volume_h,
\quad R_h=Q_h/(BUY\ volume_h+SELL\ volume_h).
\]

报告净流、gross flow、signed ratio、direction-aligned flow、time-series sign autocorrelation。neutral/contingent 不能偷偷映射到 BUY 或 SELL。

### F2 Temporal sign entropy

在每个固定尺度，对真实 aggressor trade sign sequence 计算：

\[
H_h=-p_{buy}\log p_{buy}-p_{sell}\log p_{sell},\quad H_h/\log 2.
\]

这与 v2 的 band-component occupancy entropy 是不同定义。低 entropy 必须同时与 breakout-direction alignment 报告，不能单独解释为支持。

### F3 Order-book imbalance 与 passive replenishment

- L1、L5、L10 queue imbalance；
- breakout direction 一侧/反侧的挂单减少、补单、cancel/add ratio；
- quote slope、spread、depth、microprice；
- 被动 liquidity replenishment：被吃掉后在固定时间窗内的同侧恢复量。

所有 book signal 都要区分 quote change 与 trade flow，避免把 passive 变化写成主动成交影响。

### F4 Price impact / absorption

固定 horizon 30秒、1分钟、5分钟：

- signed flow 对 mid-price return；
- impact per unit signed volume；
- high signed volume / low mid response 的 absorption proxy；
- trade flow 与 book depletion 的联合状态。

以 mid-price / executable quote 为主，不用 trade last price 单独断言 forward alpha。

### F5 Cross-frequency agreement

只在 F1–F4 的数据质量与单变量机制通过后，计算跨尺度真实 signed-flow agreement：

\[
DA^{true}=\frac{\sum_h w_h 1\{direction\cdot sign(Q_h)>0\}}{\sum_h w_h}.
\]

`w_h` 预先固定为该尺度 gross flow，不能按结果改为 power、return 或流动性权重。另报告尺度间 disagreement，不从 v2 的 band-pass endpoint agreement 继承定义。

## 标签与检验顺序

### 机制标签

1. 下一30秒、1分钟、5分钟的真实 signed flow；
2. 下一30秒、1分钟、5分钟 mid-price return；
3. MFE30 / MAE30；
4. direction-adjusted 30-minute return。

### 经济标签

只有机制 gate 通过后，才计算 actual paired v5 event P&L；再通过全部统计门后才进行一项完整 corrected/PIT v5 economic test。

### 统计门

- 日期为独立 resampling / clustering unit；
- expanding purged walk-forward，额外21交易日 embargo；
- day-cluster 和 HAC；
- fixed 10-day block bootstrap；
- 预先定义 family 的 Holm 或 step-down max-|t| correction；
- dev/test direction、quintile monotonicity、calibration；
- 不使用当前已重复观察的2023–2026来挑 threshold。

任何 feature 若没有先预测其相应的**真实机制标签**，不能直接进入 price 或经济规则。

## Adoption gate

真 order-flow candidate 进入完整 v5 的必要条件：

- 至少150完整 tick session，且 power assessment 显示独立日数量足以区分目标 effect；
- mechanism 和 price target dev/test 同向；
- family-wise correction后通过；
- full corrected/PIT v5 ΔSharpe ≥0.15、block CI、PSR/DSR、归因、执行成本审查全部通过；
- 任何通过仍需新的 forward shadow，而非直接部署。

## 明确禁止

- 在当前 OHLCV 结果上搜索新的 period/window/threshold；
- 重新包装 v2 component entropy / coherence 为 true flow feature；
- 以150天为“统计充分”口号；
- 在机制 gate 前跑大量 economic filters；
- 修改 live 策略、phase offset 或 current v5 parameters。
