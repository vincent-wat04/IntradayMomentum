# REPORT — v5波动估计器替换，以及波动/位移/趋势效率职责审计

## 1. 当前sigma14并非遗漏隔夜，但估计粗糙
`r_t=close_t/adjusted_prev_close_t−1`包含隔夜gap与日内close move；14日sample std严格shift1。缺陷是只用一个close-to-close观测/日，不使用OHLC range、分钟路径和jump/continuous分解。

## 2. 更完整估计器
- **YZ14**：Yang–Zhang overnight variance + open-close variance + Rogers–Satchell OHLC range；处理opening jumps并drift-independent。
- **RVON14**：overnight log-return² + 5分钟intraday RV，14日均值。
- **HAR-RVON**：对上述total realized variance做log日/周/月expanding walk-forward预测，含Jensen修正；训练不足回退RVON14。

全部严格t−1可得，保持14日窗口或固定HAR结构，不扫窗口。

## 3. 完整corrected/PIT v5结果
每个候选重新生成30 phases、tail路径、FOMC、FFA、15:40成本，重训CLEAN+dur_rate linear PPP，再进入PIT v5。`SIZE`只换e_vt，`TAIL`只换tail scale，`BOTH`同时换。

主表使用**部署全交易日口径**：QQQ core在周一及其他有效交易日照常保留，Sleeve按自身规则周一为0。之前误报的2.510来自PPP eligible-day掩码（周二至周五且特征完整），不是tearsheet整体test Sharpe。

| estimator | channel | OOS SR | ΔSR | 95%CI | dev21–22 | test23–26 | MDD |
|---|---|---:|---:|---|---:|---:|---:|
| C2C14 | BASE | 2.335 | — | — | 1.456 | **2.833** | −16.9% |
| YZ14 | SIZE | 2.358 | +0.023 | [−0.139,+0.213] | 1.526 | 2.872 | −17.9% |
| YZ14 | TAIL | 2.364 | +0.029 | [−0.087,+0.140] | 1.599 | 2.810 | −15.3% |
| YZ14 | BOTH | 2.358 | +0.023 | [−0.122,+0.188] | 1.531 | 2.850 | −14.7% |
| RVON14 | BOTH | 2.272 | −0.063 | [−0.227,+0.086] | 1.389 | 2.812 | −14.8% |
| HAR-RVON | SIZE | 2.186 | −0.149 | [−0.334,+0.048] | 1.365 | 2.708 | −16.9% |
| **HAR-RVON** | **TAIL** | **2.470** | **+0.135** | **[−0.023,+0.309]** | **1.645** | **2.943** | **−14.0%** |
| HAR-RVON | BOTH | 2.215 | −0.120 | [−0.360,+0.125] | 1.444 | 2.667 | −14.2% |

PPP eligible-day诊断口径下，基线test为2.510、HAR-tail为2.619；该口径只用于腿/PPP机制，不能叫整体策略test。live phase-0 eligible-day次级检查：HAR-RVON TAIL SR 2.366→2.566，Δ+0.201 [−0.036,+0.456]；HAR BOTH反而−0.043。

### 判定
- **用户要求的BOTH替换不通过。** 更快/更完整sigma用于sizing会在波动扩张/趋势日降仓，削掉breakout凸性；HAR SIZE和BOTH明显变差。
- YZ14 BOTH对Sharpe仅+0.03，但MDD改善约2.1个百分点；没有统计证据替换。
- **唯一强线索是HAR-RVON只用于tail scale**：部署全日口径dev/test同正、MDD明显改善、ΔSR +0.135；但CI仍含0、属于事后看诊断channel，不上线。固定为forward shadow候选。

因此当前更一致的职责分工是：

`C2C14慢波动 → e_vt仓位，保留趋势冲击时的凸性`

`HAR total-vol → 可能更合理的tail风险距离`

这不是“一个最优sigma统一替换所有地方”，而是不同决策使用不同预测目标。

## 4. 波动、位移、趋势效率
- **波动/QV**：`Σr_i²`，路径总活动量，无方向。锯齿行情可高波动、零净位移。
- **方向位移**：`side×log(P_exit/P_entry)`；直接决定方向期权/突破腿收益。
- **绝对位移**：`|log(P_exit/P_entry)|`；是跨式/振幅问题，但仍不同于QV。
- **趋势效率**：`|Σr|/Σ|r|`或`(Σr)²/Σr²`；区分平滑趋势和来回震荡。

Sleeve历史五分位已显示：对事后RV收益不单调；对方向位移则从最低档约−30bp到最高档约+74bp。故策略alpha目标是位移/效率，波动只提供风险尺度、noise阈值和必要的“是否可能动起来”状态。

## 5. 策略一致性审计
| 层 | 当前对象 | 是否一致 |
|---|---|---|
| noise band | 同分钟历史绝对位移profile | 是：定义正常噪声位移边界 |
| s3 | 当前RV surprise/volume surprise | 部分：用于防无量假突破，不是方向预测；历史独立增益弱 |
| FFA-P skip | 次日Parkinson range forecast | 是必要条件筛选，但只说明预期振幅，不说明方向/效率 |
| PPP | 直接优化腿/组合收益，含b30/r30/RVM/dur | 是：经济目标，不把vol当alpha |
| e_vt | C2C14 slow risk scale | 历史上合理：慢反应保留冲击凸性 |
| tail stop | C2C14 loss distance | 可改进线索：HAR total-vol可能更一致 |
| core RV21 | 核心仓风险regime | 是，目标是风险而非breakout alpha |
| directional 0DTE | terminal/path displacement distribution | 之前不一致；已停止用sigma14-only MC |

## 6. 趋势效率特征是否还能扩展
已有数据已经测试过大量同类特征：单/多尺度效率、净位移/路径长度、VWAP穿越、带外占比、jump占比、sign persistence、duration rate。总体结果是：单变量IC通常≤0.05；位移R²约0.05–0.09，趋势效率R²为负；继续堆相似日频/分钟特征容易重复信息。

仍可冻结一个更集中的“multi-scale path-shape”族，而不是再散射扫描：
- side-adjusted `TE_5/15/30 = side×Σr/sqrt(Σr²)`；
- `ER_5/15/30=|Σr|/Σ|r|`及斜率`ER_5−ER_30`；
- longest same-sign run、sign entropy；
- pre-entry MFE/MAE ratio；
- displacement surprise相对noise profile；
- volume-weighted directional efficiency。

但它必须先在现有trade-filter F1+DUR上做**一个特征族的增量IC**；只有day-cluster CI下界>0才进入唯一经济规则。不能再逐个挑赢家。现有true-flow continuity是更正交的方向，但只有17日，需继续积累。
