# REPORT — v2 多尺度谱 / signed-volume 与实际 phase-0 v5 Noise-Band breakout

## 范围与结论

本报告执行 `PROPOSAL_spectral_breakout_v2.md`。所有事件来自 actual phase-0 v5 state machine，而不是逐分钟 band-out 或30个 offset 的混合样本。live 配置没有改动。

**没有一个 v2 model family 通过机制、统计或经济门。** 用户要求直接尝试的 H1/H2 noise-band 替换也没有改善 phase-0 corrected/PIT v5。结果是否定候选，不构成生产改动。

## Canonical event population

- actual phase-0 entries：733 笔，670 个交易日。
- 每一笔都通过 actual s3-adjusted entry band、FFA skip、FOMC late-only 分支、周一 skip、`reentry="hold"` 和 band+tail state machine。
- decision timestamp 是 check bar close；entry timestamp 是下一分钟 actual fill；upper/lower band、s3、RVOL、真实 paired exit 与 signal P&L 全部保存。
- multi-scale feature-ready population：166 笔、155日。固定120分钟 feature window 为了识别最长30–60分钟 band 的至少两个周期，且特征只到 decision 前一分钟。
- expanding/purged OOF prediction 因需历史训练与21日 embargo，覆盖86笔、83日；M0–M8完全共用这个 OOF event set。

未来数据 poison、entry timestamp、direction-band consistency、duplicate event、common-event-population 和 missing-observation tests 均通过。corrupt tick-chunk fail-closed test属于同一 PR 的 paper-spectrum tick workflow，不是本轮 OHLCV feature input；真 tick feature仍未进入 v2 economic model。

## M0–M8 ablation

主目标是 direction-adjusted 30-minute return。Ridge 与 logistic 均只用过去年份训练；penalty只在训练期内的 expanding split 选择。下表给出 OOF summary：

| model | HAC t | day-cluster t | 2022 OOF coef | 2023–2026 OOF coef | MonoScore | Holm model-score p | incremental SR |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 current state | −1.06 | −0.93 | +0.14 | −1.50 | 0.25 | — | −2.30 |
| M1 + RVOL | −0.97 | −0.81 | +0.47 | −1.75 | 0.25 | 1.000 | −2.46 |
| M2 + activity spectrum | −0.03 | −0.03 | +0.62 | −1.04 | 0.25 | 1.000 | −2.31 |
| M3 + signed volume | −1.36 | −1.28 | −0.33 | −1.05 | 0.25 | 1.000 | −2.75 |
| M4 + directional agreement | −1.39 | −1.28 | −0.32 | −1.09 | 0.25 | 1.000 | −2.90 |
| M5 + entropy + DA interaction | −1.14 | −1.00 | −0.30 | −0.47 | 0.00 | 1.000 | −2.45 |
| M6 + persistence | −0.73 | −0.67 | +0.55 | −0.40 | 0.00 | 1.000 | −2.67 |
| M7 + VWAP | −1.29 | −1.22 | −0.20 | −0.57 | 0.25 | 1.000 | −2.76 |
| M8 + impact/coherence | −1.51 | −1.35 | −0.31 | −0.79 | 0.25 | 0.422 | −2.69 |

没有模型满足 2022 OOF / 2023–2026 OOF 同号、HAC/day-cluster、MonoScore、Holm family-wise p 或正的 incremental return/Sharpe。M8 的未调整 daily model-score p 是0.053，但 Holm p 为0.422，且两个 OOF period 系数均为负；不是线索。

H5 只以 entropy 与对应 proxy 的 weighted directional agreement 的固定交互项进入 M5。H6 另以 M6 对 MFE30 / MAE30 建模：MFE 的 2022/2023–26 OOF coefficient 为 −0.039/+0.065，MAE 为 +0.438/−0.029，均不稳定。因此 H5/H6 也没有通过，不能被“r30 没信号”一笔带过。

`incremental SR`是 OOF top-quintile event 的逐日30分钟 mechanism return 相对同日全部 feature-ready event，不是部署后的 v5 portfolio Sharpe。其区间全部含负，不能被误写为经济策略收益。

## H1/H2 direct noise-band replacement

用户要求在研究环境中直接检验 spectral-decomposed volume / signed volume 能否替换现有 sota volume-adjusted entry band。四个 candidate 都保留 phase-0、FFA、FOMC、PPP、sizing、stop、exit 与成本，只改变 entry multiplier。它们是用户要求下提前执行的 exploratory direct test，不绕过采用门。

| candidate | baseline SR | candidate SR | ΔSR | 95% block CI | positive-bootstrap p | H2 Holm p | 2022 ΔSR | 2023–26 ΔSR |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| H1 SP-MPF | 2.366 | 2.368 | +0.002 | [−0.000, +0.008] | 0.344 | — | +0.006 | −0.000 |
| H2 SV-OC | 2.366 | 2.348 | −0.018 | [−0.097, +0.043] | 0.620 | 1.000 | +0.004 | −0.030 |
| H2 SV-CC | 2.366 | 2.350 | −0.016 | [−0.095, +0.047] | 0.594 | 1.000 | +0.004 | −0.026 |
| H2 SV-CLV | 2.366 | 2.337 | −0.029 | [−0.107, +0.031] | 0.735 | 1.000 | +0.004 | −0.047 |

H1 的 Fourier low-pass mean-profile 只把现有 `S_V` 换为过去20完整日的、保留周期≥5分钟的 expected cumulative volume；`ΔSR=+0.002`，远低于0.15噪声护栏，2023–26非正。

四个候选均生成并保存 actual state-machine entry audit。正常分支的FOMC日 entry 与 late 分支的非FOMC entry 都被显式拒绝；候选实际进入组合的 entry count 为734、745、743、742，未混入 normal-FOMC shadow fills。

H2 三种 OHLCV signed-volume proxy 的 directional multiplier 都损害 test Sharpe。它们属于同一 family；即使未经进一步 family correction，也没有一个接近经济门，因此不继续做 PSR/DSR、portfolio attribution 或 execution-cost adoption review。

该表先显式复现 `v5_phase_rank.csv` 的 phase-0 OOS Sharpe 2.365805，再进行候选比较；directional source-transformed simulator 在 incumbent s3 下也逐日复现该 baseline。审计仍发现部分 VIX/index/GEX/Yahoo hash 与更广的旧冻结 manifest 不同，因此这些点估计只用于**本 PR phase-rank reference 内的成对候选否定**，不替换既有 production tearsheet 数字。

## 机制解释与停止规则

- H1：activity spectrum 对 RVOL 没有稳定增量。M2 的 2022 OOF 系数正、2023–2026 OOF负，H1 direct replacement 也近零。
- H2：signed volume proxy 对 total volume 没有稳定增量，三种 proxy 的 direct test 都在test为负。
- H3–H9：absolute energy、DA、entropy、persistence、VWAP、impact 和 cross-spectrum 均没有通过基础 model gate；不追加 wavelet M9。
- H10：没有机制 model 可以进入完整 strategy adoption comparison。

下一步不是扫描更多 period/window/threshold。long-history OHLCV 线在此停止。真 aggressor flow 和 order-book 研究保留到至少150个完整 tick session，届时用相同 phase-0 canonical event schedule、独立预注册和未参与模型选择的新增样本。

## 输出

- `spectral_breakout_events.csv`：canonical actual-v5 events。
- `spectral_breakout_event_features.csv`：所有 event 的 causal feature/label panel。
- `spectral_breakout_feature_summary.csv`：feature quality summary。
- `spectral_breakout_ablation.csv`：M0–M8 OOF mechanism/model table。
- `spectral_breakout_economic.csv`：H1/H2 direct candidate table。
- `spectral_breakout_economic_events.csv`：每个 candidate 实际进入 phase-0 normal/FOMC state machine 的 entry audit。
