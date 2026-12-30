# REVIEW — NQ–QQQ–TQQQ cross-market PPP research audit

状态：Phase 0 completed；**因缺少 NQ/MNQ 历史数据与 baseline tolerance gate 未完全通过，尚未实现或测试新 factor。**

## Mandatory-material audit

已审阅当前主线：`README.md`、`HARNESS.md`、`TRIAL_REGISTRY.md`、`ARCHITECTURE_layers.md`、`V5_SIZING_EXPLAINED.md`、`PROPOSAL_unified_sizing.md`、`REPORT_unified_sizing.md`、`REVIEW_2026-10.md`，及 `unified_sizing_*`、`sizing_sigma_feed.py`、`sizing_models_study.py`、`sizing_g5_followup.py`、`r3_study.py`。

用户指定的 `PROPOSAL_sota_ppp_factors.md`、`sota_ppp_allfactors_study.py`、`sota_v5_factors_study.py` 以及 `realized_vol.py`、`microstructure_daily.py`、`ofi.py`、`hawkes_multivar.py` 不在 `origin/main`，但可从 PR #12 的历史 worktree/PR description 审计。`PROPOSAL_tqqq_leadlag_exec.md` 不在 main；PR #8 body 和关联历史分支说明已审计。`PROPOSAL_spectral_breakout_v2.md` / report 属 PR #16，不在 main；已按 PR #16 审计结果纳入 registry。

这不是把缺少的文件悄悄忽略：它们的不可用性记录在 data/code availability table 中，后续运行必须从对应已审计提交显式引入，不可复制粘贴或重命名旧因子。

## PPP baseline

本环境已经执行 fresh `tearsheet_v5.py`。早期 worktree 中的 period artifact 曾显示三条 Sharpe 均在 ±0.03 内，但它是 stale artifact，不能当作 fresh evidence。本次从 `studies/` 子进程重新生成的结果中，全样本和 dev 通过 tolerance，test 未通过；而 canonical manifest 仍只匹配 **6/14** 个文件。因此当前 **reproduction gate 和完整 canonical-input gate 都未通过**。在任何 factor experiment 前必须先修复 canonical input，并在同一 manifest 上重新 fresh-run。

当前 PPP 是两腿参数化仓位政策，不是方向预测器：

\[
k_{L,t}=clip(1+\theta_L'z_t,0,2),\quad
k_{S,t}=clip(1+\theta_S'z_t,0,2).
\]

它在10:00取得特征，调节既有 vol-target Sleeve 的 long/short legs。Noise Band entry 仍按每30分钟 phase-0 检查。两条时钟不能混淆。

当前生产 feature vector 是 `CLEAN + dur_rate`：`gap_n,r30_n,b30_n,lvix_z,dlvix,rvm_panic,rvm_ratio,dur_rate`。详情和 PIT timestamp 在 `CROSS_MARKET_FACTOR_CATALOG.md`。

本环境最新 fresh run 的配置①结果为：

| 口径 | Sharpe | 相对 deployment reference | ±0.03 gate |
|---|---:|---:|---:|
| 全 2019–2026 | 2.238 | −0.022 | pass |
| dev 2019–2022 | 1.704 | −0.002 | pass |
| test 2023–2026 | 2.833 | −0.044 | **fail** |

`cross_market_v5_baseline_reproduction.csv` 明确记录 `fresh_run=true`、`manifest_passed=false`、`overall_gate_passed=false`。test deviation 与 8 个 canonical-input hash mismatch 同时存在，不能把它归因于任一单一文件；但两者都足以阻止新 factor 实验。**不得将旧的 stale reproduction artifact 或本次部分通过的输出解释为新 factor 实验已经获准。**

### 已知的根因与可恢复性调查（2026-12-30）

这不是第一次遇到“同一策略、不同数据版本、不同回测结果”。项目原有 `RESEARCH_GUIDE.md` 已记录：旧 sandbox 的 Cboe VIX 在10个历史日期不同于 Cboe 后来的官方历史文件，最大差2.61；文档明确警告，调用 `fetch_cboe` 刷新后，依赖 VIX 的特征会变化，旧数字不会逐位复现。原因可能是 Cboe 历史修订，也可能是早期抓取保存了盘中而非最终值。

本次只读比对确认：当前四份 Cboe 文件（VIX、VIX9D、VXN、VVIX）在共同日期上与当前官方文件完全一致，表示它们已被刷新为后来的官方版本。Yahoo 的 NDX、GSPC 与 SqueezeMetrics 在共同日期的数值也相同，但有后续新增日期；QQQ 日线在共同日期有至多 `0.000183` 的浮点级差异。因而“8个 MD5 不匹配”不能被理解为8份价格序列都实质改变：一部分来自新增行或 Parquet 重写，已确认的实质历史版本风险是 Cboe VIX family。没有原始 snapshot 时，不能将本次 `−0.044` test Sharpe 偏差精确分摊到单一文件。

服务器调查也没有找回旧 snapshot：`/opt/IntradayMomentum/data` 只有同一 manifest、没有这14个 raw 文件；`/opt/longvol/archive/*.tar.gz` 不含 v5 raw 输入。服务器的 `/opt/mdrec/data` 有约1.2GB 的 QQQ/TQQQ ticker/book 归档，但没有 NQ/MNQ。OpenD 当前未运行且11111端口未监听，故尚不能查询其实际 NQ futures entitlement 或合约列表。

修复路径不是悄悄替换 reference：应把每次 provider refresh 的 raw 文件写为不可变 snapshot，生成新的 manifest，记录 provider、fetch timestamp、代码版本与内容 hash；研究只引用一个冻结 snapshot。原来的 `MANIFEST_sandbox_2026-10.md5` 保留为已发表数字的锚点。恢复该锚点必须先找回原始文件或明确批准一次 re-baseline。

## 已测试 factor 的边界

PR #12 在 v3 和 corrected v5 linear PPP 上测试了 32 个冻结配置。无因子通过 adoption criteria：

- `beta_gap`：v3约 +0.140、RW约0.439；corrected v5为 −0.011。
- realized-vol、liquidity/fragility、QQQ–TQQQ lead-lag、buy/sell proxy、system concentration 都没有 robust incremental value；多个 family 伤害 v5。
- spectral activity、OHLCV signed-volume、VWAP、price-volume coherence 在 PR #16 关闭，不得改名重跑。

因此，新 NQ 项目只能测试真正不同的市场对象：NQ contract/roll/fair-value、NQ–QQQ common-price innovation、NQ→QQQ conditional transmission、真实 NQ order-book / aggressor flow。完整历史 registry 见 `CROSS_MARKET_FACTOR_CATALOG.md`。

## Data availability audit

`outputs/tables/cross_market_data_availability.csv` 显示：

| Asset | historical minute OHLCV | 已知分钟时间语义 | contract metadata / tick-book |
|---|---|---|---|
| QQQ | 有，2019起 | Moomoo OpenD `K_1M`，`time_key` 为美东 bar-end | ETF sync manifest 未建；仅有限 mdrec QQQ tick/book 日 |
| TQQQ | 有，2019起 | Moomoo OpenD `K_1M`，`time_key` 为美东 bar-end | ETF sync manifest 未建；仅有限 mdrec TQQQ tick/book 日 |
| NQ | **无** | **无** | **无** |
| MNQ | **无** | **无** | **无** |

没有 NQ 连续合约、contract-specific OHLCV、roll schedule、exchange timestamp 或 historical book。因而当前不能合法计算：NQ–QQQ cointegration residual、price discovery、lead-lag、realized covariance transmission、NQ order-flow imbalance 或 contract-aware daily aggregates。

Phase-0 audit 现在将 gate 分开记录，而不是用 Boolean attestation 代替数据：

- futures minute/roll gate 要求至少两段连续 active-contract schedule、每次 transition 的非空 roll/continuity 行、原始 old/new close 核对和可复算的加性 adjustment gap。每个 active interval 的 raw `(timestamp,session)` 还必须逐条等于 CME/vendor expected-minute grid，不能只凭首尾 bounds 通过；
- true trade/book gate 要求每个 active NQ contract，以及 QQQ、TQQQ，各自实际有 exchange-timestamped trade、quote、depth 文件、sequence 和 mapped schema。三个市场必须共同覆盖 immutable flow/book window，且 trade/quote/depth 的三市场共同 session 不少于150；collector receive timestamp 明确拒绝；
- ETF gate 逐 session 覆盖 factor 实际使用的 QQQ/TQQQ price file 的每一 session。timestamp path 必须与该 price path 相同，audit 行以 source hash/row count 绑定实际 input 并重算 out-of-order、missing interval；exchange timestamp 的 offset 必须为零，vendor source 另需 exchange-reference file。任何 offset/out-of-order/missing-interval/overlap breach 都失败；
- `nq_qqq_tqqq_sync_gate_passed` 还要求 NQ、QQQ、TQQQ 的共同 session 全部在 three-market audit 中出现。每行以 NQ composite hash 与两份 ETF price-file hash 绑定，并从原始输入重算 offset、row count、out-of-order、missing interval 和 common minute bucket count。它是 C2/C4 的独立 gate，不是查看 audit 最后一行。
- availability table 分别导出 C1、C3、C2、C4 **data** gates，且 C1/C3 也要求 combined synchronization。它们不含 canonical baseline、mechanism validation 或 C4 150-session power gate，故不授权研究。旧 `cross_market_data_gate_passed` 明确只代表 C4 data readiness。MNQ 只有在 NQ 的 C4 data gate 已通过且自身文件也通过时才可能显示 cross-market ready，不能绕过或替代 NQ。

这些 checks 有 temp-fixture regression tests，覆盖 schedule gap/overlap、empty roll、10 倍 continuity jump、collector receive timestamp 和 missing ETF/common audit session。现有环境因缺 manifest 而 fail closed；没有把这视为数据质量通过。

## 决定

1. 不用 QQQ/TQQQ 数据假装成 NQ factor。
2. 不下载或构造未经用户授权的外部 futures 数据；数据采购/接入须另行授权。
3. 不在没有 NQ data 的情况下重新运行 PR #12 的 32 因子。
4. 不改 PPP 或 v5。
5. 下一步是 `PROPOSAL_nq_qqq_tqqq_cross_market_ppp.md` 所列的数据契约、aggregation 和验证协议；只有 data gate 与 baseline gate 同时通过后才开始新 factor 实现。
