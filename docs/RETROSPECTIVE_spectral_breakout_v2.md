# RETROSPECTIVE — PR #16 v2 spectral breakout research closure

## Decision

关闭当前 long-history OHLCV spectral breakout track。关闭不等于“所有谱方法、订单流方法或执行算法检测都无用”；它只适用于本 PR 已冻结的定义、120分钟分钟采样、actual phase-0 event population、2019–2026 历史数据和当前的经济实现。

不改 live、生产 v5、phase-0 schedule、s3、sizing、PPP、stop、exit 或成本。

## 冻结的负向结果

| 假设/实验 | 结论 | 保留位置 |
|---|---|---|
| H1 activity spectrum | 未显示相对 RVOL 的稳定增量。M2 2022 OOF 正、2023–26 OOF负；SP-MPF 替换 ΔSR +0.002，远低于0.15 guardrail。 | `REPORT_spectral_breakout_v2.md`、`spectral_breakout_ablation.csv`、`spectral_breakout_economic.csv` |
| H2 OHLCV signed-volume proxies | SV_OC、SV_CC、SV_CLV 没有稳定预测价值；direct band replacement 的 test ΔSR 均负，H2 Holm p=1。 | 同上 |
| H3 absolute directional energy | 未通过 r30 mechanism/model gate。 | `spectral_breakout_ablation.csv` |
| H4 directional agreement | current band-component agreement 未显示增量。 | 同上 |
| H5 entropy | component entropy × DA 固定交互无增量。 | 同上 |
| H6 persistence | r30、MFE30、MAE30 的 OOF direction 不稳定。 | 同上 |
| H7 impact/absorption | 未通过 r30 predictive/model gate；未进入 direct economic test。 | 同上 |
| H8 volume-price cross-spectrum | 单窗口 alignment statistic 未通过；不能被解释为稳健 coherence。 | 同上、`FEATURE_DEFINITIONS_spectral_breakout.md` |
| H9 VWAP | trailing VWAP family 未通过。 | `spectral_breakout_ablation.csv` |
| H10 adoption | 未通过 mechanism、统计、economic guard；不进入 v5。 | `REPORT_spectral_breakout_v2.md` |
| M9 wavelet | 正确地未执行；M0–M8 未通过前置门。 | `PROPOSAL_spectral_breakout_v2.md` |

历史负向表、feature summary、event panel 与 economic table 都保留。不得删除、覆盖或从报告中隐藏失败实验。

## Feature-definition audit

详见 `FEATURE_DEFINITIONS_spectral_breakout.md`。核心更正：

- `bandN_net_flow` 是最后一个 feature bar 的 band-pass reconstruction endpoint，不是 window-integrated signed volume。
- `directional_persistence` 是 reconstruction sign 的方向 occupancy，不是交易 sign persistence。
- `sign_autocorr` 是 filter component sign 的 autocorrelation，可能反映 filter 的平滑性。
- `sign_entropy` 是 oscillatory component sign occupancy entropy，不是 BUY/SELL temporal entropy。
- `volume_return_coherence` 是 single-window cross-periodogram ratio，不是经平均和不确定性检验的 coherence estimator。
- current DA 是 current band-component endpoint agreement，不是 cumulative flow agreement，更不是真实 aggressor agreement。

因此当前 legacy 列不改名，以保留已提交 output 的可复现性；但未来报告必须使用上面的准确术语。

## Coverage / selection audit

输出：`outputs/tables/spectral_breakout_coverage.csv`。

| 阶段 | 事件数 | 交易日 | 含义 |
|---|---:|---:|---|
| canonical phase-0 actual entries | 733 | 670 | 全部实际 state-machine entry |
| feature-ready | 166 | 155 | 120分钟窗 + 20个完整历史 profile 日 |
| r30 OOF | 86 | 83 | expanding training + 21日 embargo 后可预测样本 |

按 decision time 的选择偏差很大：10:00、10:30、11:00、11:30 的 565 笔 entry 全部不满足120分钟窗；12:00以后才有 feature-ready event。其余排除原因是562笔缺120分钟窗、2笔缺20个历史 profile 日、3笔两者都缺。

这造成**实质性的 intraday selection bias**：v2 model 的负向结论只适用于已有 actual v5 entry 中的中午以后子集，不能外推成“全天所有 Noise-Band breakout 都没有谱信息”。但它同样不能被用作缩短 window 或搜索新 period 的理由。

按年份，feature-ready 比率大约为14%–28%；OOF prediction 从2022开始，2019–2021没有合法 OOF。按方向，long/short coverage 为21.8%/23.5%，没有严重方向失衡。FOMC event 因本来只在14:30/15:00 late branch，feature-ready 比率高（11/12），应在未来独立样本中单独复核。

## Metric / attribution audit

输出：`outputs/tables/spectral_breakout_metric_audit.csv`。

已验证：

1. OOF prediction 的每个 test-year 只使用其前、并隔离21个交易日的训练数据。
2. M0–M8 对 r30 使用相同86个 OOF event。
3. 10-day block bootstrap 在先按交易日形成 top-quintile minus all-event mechanism return 后重采样，交易日而不是 event 是 resampling unit。
4. MFE/MAE 方向已审计：long 的 MFE/MAE 使用 high/low，short 使用 low/high。
5. 旧 `actual_pnl_attribution` 是总额形式的 legacy diagnostic，不是 portfolio attribution。新输出 `actual_pnl_per_event_delta` 使用 top-quintile per-event P&L 减全样本 per-event P&L；同样只是 mechanism diagnostic，不是完整 v5 P&L attribution。

因此 `incremental_sharpe`、top-quintile P&L 和 OOF metrics 都不能被称为 complete v5 portfolio Sharpe。完整 portfolio 检验只发生在用户要求的四个 direct band replacement，并且全部失败。

## 停止规则

以下定义在当前 long-history OHLCV research 中关闭：

- mean-profile spectral replacement；
- average daily power 作为 volume predictor；
- OHLCV signed-volume frequency bands；
- current band-component directional agreement；
- current component sign entropy；
- current component persistence；
- current single-window volume-price alignment statistic；
- 新 period、window、threshold、multiplier、wavelet 或 feature family 搜索。

保留代码和结果，不继续迭代。任何未来改变必须建立在真实 aggressor-flow / order-book 数据上，并独立预注册。

## 证据边界

当前负向结果不推出“所有 spectral/order-flow 方法都无效”。它们没有测试：真实 BUY−SELL aggressor direction、passive liquidity、order-book imbalance、queue replenishment、跨日 execution identity，且 tick 数据独立日仍过少。

后续方向见 `PROPOSAL_true_orderflow_breakout.md`。