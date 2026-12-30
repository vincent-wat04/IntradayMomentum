# PROPOSAL — NQ–QQQ–TQQQ multi-market state factors for linear PPP

状态：**Phase 0 proposal。未授权生产改动；因没有 NQ/MNQ 数据，尚未实现 factor 或运行经济测试。**

## 1. Objective

目标不是建立 NQ directional strategy，也不是改变 Noise-Band。目标是判断 common Nasdaq-100 market 中的 state 是否改善既有线性 PPP 对 TQQQ Sleeve 两条腿的 conditional economic utility。

- PPP decision clock：10:00，输出 `k_long,k_short`。
- Noise-Band decision clock：phase-0 每30分钟，维持现有 entry/exit state machine。
- 新因子只能作为 PPP 的日级 state，在同一 training scaling、regularization、walk-forward、`rho=1.5`、PIT cap、成本下比较。

## 2. Preconditions

开始任何因子计算的全部条件：

1. NQ historical 1-minute data 是 **contract-specific** 的实际文件，并由 `data/cross_market_contract_manifest.json` 映射 provider、path、symbol convention、带 offset 的 coverage、timezone、OHLCV、session 与 CME/vendor expected-minute grid；`NQ.csv` 不是替代品；
2. active-contract schedule 至少有两个相邻合约，所有区间连续、无 overlap/gap；每次 transition 都有一条 roll 和一条 continuity evidence，且原始 contract close、加性 adjustment 与 `adjusted_gap_bps` 可复算、低于预先阈值；
3. QQQ 与 TQQQ 各自拥有逐 session 的 timestamp/offset audit，且 audit hash/row count 与 factor 实际 price file 绑定；NQ、QQQ、TQQQ 有覆盖全部 common session、并从三份实际 timestamp input 重算的 combined synchronization audit；C2 和 C4 必须令 `nq_qqq_tqqq_sync_gate_passed=true`；
4. C4 另外要求 NQ 每个 active contract 与 QQQ、TQQQ 各自都有实际可读、exchange-timestamped 的 trade、quote、depth 文件与 mapped schema。Boolean manifest claim 或 collector receive timestamp 都不够；
5. `tearsheet_v5.py` 在当时 canonical manifest 下 fresh-run 复现 deployment baseline 到 ±0.03 Sharpe，且 canonical-input manifest 必须全量 match；
6. data availability report、raw manifest 与所有 audit 输出已提交或有可审计引用。

条件1–5当前不满足，故本 proposal 不运行。当前只完成 Phase 0 contract/audit code；它不构造、聚合或测试任何 candidate factor。

## 3. Data contract

### Cross-market required fields

| Market / use | Required fields |
|---|---|
| NQ minute history | contract symbol、exchange timestamp、OHLCV、session flag、expiry / roll metadata、由 CME/vendor calendar 展开的完整 expected-minute grid；每个 active interval 的 raw bars 必须与 grid 相等。 |
| QQQ/TQQQ minute history | 现有 long history 的来源已知：Moomoo OpenD `K_1M`、`AuType.NONE`；`time_key` 是美东 bar-end label，10:00 bar 覆盖 09:59–10:00。未来 factor 必须直接绑定该实际 price file、finite close、session flag 与 per-session audit；不得混用 receive time 或独立 timestamp sidecar。 |
| NQ / QQQ / TQQQ trade-flow research | exchange timestamp、sequence、trade price、size、aggressor-side provenance、timezone |
| NQ / QQQ / TQQQ quote/book research | bid/ask、midpoint、bid/ask size、quote sequence、depth levels、event type、timezone |
| Synchronization audit | 每个市场的 timestamp origin、clock offset distribution、out-of-order rate、session overlap、missing intervals |

现有 QQQ/TQQQ long history 是 Moomoo OpenD 以 `K_1M`、不复权 `AuType.NONE` 抓取的分钟 OHLCV；其 `time_key` 已知为美东 bar-end label。有限 mdrec tick/book 另有本机 `recv_ns`，且尚未与 NQ futures 建立共同 clock audit；不能把 receive timestamp 当成跨市场 exchange alignment。因此 C2/C4 仍需三市场满足相应数据契约，不能只买 NQ 数据就开始。MNQ 可以作为 supplementary comparison；不得与 NQ order flow 混合或互相替代。

### Roll / clock policy

- factor 使用 contract-specific return 或明确标记的 back-adjusted continuous return；active schedule 以连续 `[start,end)` 区间表达，不能跨未声明 gap；
- 每次 roll 都要求非空 roll/continuity rows、原始 old/new contract close、加性 adjustment 和可复算的 `adjusted_gap_bps`。没有 raw evidence 或阈值外 jump 时，整条 futures minute gate 失败；
- price discovery / order flow 不跨 roll 直接拼接；roll day作为状态哑变量并在主分析中排除或单独报告；
- 所有 NQ–QQQ residual 都以同一时间点的 active contract 和 QQQ 可交易价格计算；
- QQQ/TQQQ per-market audit 不等于 cross-market audit。C2/C4 必须通过按 common session 覆盖的 NQ–QQQ–TQQQ combined offset/out-of-order/missing-interval audit；
- true flow/book 必须有 contract-mapped exchange timestamp、sequence 与真实 trade/quote/depth schema。不得用 OHLCV proxy 或 collector receive timestamp 替代。

## 4. Candidate factors — genuinely new definitions only

所有 feature 先是 mechanism statistic，不能直接进入 PPP。

### C1 Common-price / error-correction state

在同步后的 NQ futures price `F_t` 与 QQQ price `Q_t` 上，估计训练期 cointegration / fair-value relation：

\[
e_t=\log Q_t-a-b\log F_t.
\]

候选 state：标准化 residual、residual change、error-correction speed、residual half-life。日级输入只用10:00前数据和过去训练样本。

### C2 Conditional price discovery

用共同 efficient-price / innovation decomposition，按 time-of-day、volatility、spread、roll regime 分层，报告 NQ 对 QQQ innovation contribution。不是单纯 minute cross-correlation，也不把小 R² 写成 alpha。

### C3 Volatility transmission

NQ–QQQ realized covariance、down/up signed semivariance covariance、residual volatility、frequency band transmission。必须与 PR #12 中 QQQ–TQQQ own-vol/residual family 做正交性检查；若只是旧 `resid_rv` 的重命名，停止。

### C4 True flow / book state

仅在 tick data 足够时：NQ true aggressor flow、QQQ true flow、book imbalance、depth depletion、passive replenishment、cross-market flow agreement。不能用 OHLCV proxy 代替。

## 5. Long-history aggregation policy

高频 state 不能直接以单一10:00瞬时值进入日级 PPP，除非机制与数据质量证明如此。对每个**先通过 data/method audit**的 factor，预注册以下日级 aggregation family：

\[
A_w(x)_t=\frac{1}{w}\sum_{i=1}^{w}x_{t-i},\quad w\in\{5,10,20,30,60\}\text{ trading days}.
\]

同时允许一个固定的 exponentially weighted aggregation，其 half-life 与同一 `w` 匹配。不得从 test Sharpe 选择窗口或均值/EWMA版本。

对天然有方向的 NQ trade/book factor，必须同时保存：

- buy state `B_w`；
- sell state `S_w`；
- raw imbalance `(B_w-S_w)/(B_w+S_w)`，分母为0时缺失；
- gross activity `B_w+S_w`；
- long-leg alignment 和 short-leg alignment。

只有在理论上适用时才使用 buy/sell 分解。例如 cointegration residual、realized covariance 不可伪造为 buy/sell ratio。

### Aggregation selection protocol

- 不把五个窗口全部直接加到 PPP。
- 每个 factor family 先在 training-only rolling inner validation 中比较固定 aggregation candidates。
- 被选 aggregation 在 outer OOS year frozen；选择记录必须输出。
- 5/10/20/30/60d mean 与 EWMA 选择属于同一 family，计入 multiple-testing / complexity budget。
- 若 aggregation choice 不稳定、与现有 CLEAN 高度共线，或在 dev/test 无同号机制增量，整个 family 不进入 PPP economic test。

## 6. Modelling and economic policy

在 C1–C4 通过 mechanism gate 后，唯一允许的初始 PPP specification：

\[
k_{L,t}=clip(1+\theta_L'z_t,0,2),\quad
k_{S,t}=clip(1+\theta_S'z_t,0,2).
\]

保持 `CLEAN + dur_rate`，一次只加入一个冻结 cross-market family。目标函数、gamma convention、training scaling、lambda selection、walk-forward 与当前 linear PPP 完全一致。

不得引入 standalone NQ trade、非线性模型、LLM、GBDT、LSTM、Transformer，或同时加入多个 family。

## 7. Validation gates

### Mechanism gate

- timestamp / roll / session audit；
- future-data poison；
- NQ–QQQ synchronization perturbation；
- train-only aggregation selection；
- day-cluster + HAC；
- dev/test coefficient sign；
- quintile monotonicity / calibration；
- 21 trading-day embargo robustness；
- family-wise correction。

### PPP gate

- corrected/PIT v5 baseline reproduction ±0.03；
- full portfolio ΔSharpe ≥0.15；
- dev/test同号；
- fixed-block bootstrap CI；
- PSR/DSR、attribution、execution-cost review；
- no adverse buying-power / risk-matching change。

任何 gate 失败都不进入 production，不再扫描窗口/lag/threshold。

## 8. Tick/order-book phase

在取得至少150个完整同步 NQ–QQQ–TQQQ tick session后，先做以独立交易日为单位的 power assessment，报告 event/day ratio、within-day correlation、effective day count 和最小可检出效应。150不是 universal power guarantee。

通过数据和 power gate后，才单独预注册 true flow/book experiment；不得将其与 long-history minute PPP test 混合。
