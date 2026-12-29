# REVIEW — PR #16 谱研究审计与重构边界

审计日期：2026-12-29。范围是 `research/spectral-entry-timing-2026-12`，不合并 PR、不修改 live repo、不改 v5 生产配置。

## 结论先行

PR #16 的历史结果保留，但不能直接组成一条 strategy-upgrade 结论：

1. 当前 S0 的“谱预测成交量”是**平均 profile FFT**，不是原 proposal 写的“平均每日功率”。QQQ 上它已经输给现有 20 日 seasonal-volume 基线。
2. 当前 S1 的 period-share breakout 表不是实际 phase-0 v5 state-machine event：缺少 s3-adjusted entry band、FFA/FOMC state、实际 fill、day-cluster 推断和 v5 资格。
3. 当前 signed-flow continuity pilot 已 supersede；其 30 分钟关系来自一个非论文的短窗 composite，且未先验证下一60秒真实 flow。
4. paper-parameter reconstruction 是当前最严格的 tick 诊断，但只有 10 个独立完整日；它没有支持 flow continuation，也不是经济采用证据。
5. 因此新工作必须先建 canonical **phase-0 actual-v5 event** dataset；所有 long-history feature、ablation 和经济比较都使用它。不能把 30 个 offset event 当作独立交易，也不能用简化 band-out 事件替代。

## 数据与基线复现

- 环境：`/projects/sandbox/.venv/bin/python`，`ETFT_DATA=/projects/sandbox/data`，`HF_DATA=/projects/sandbox/data_hf`。
- `spectral_volume_study.forecast_test()` 的 QQQ S0 输出与已提交 `outputs/tables/spectral_volume_forecast_summary.csv` 一致：

| 指标 | dev 改善 | test 改善 | 结论 |
|---|---:|---:|---|
| 累计量 log-MSE | −0.002018 | −0.005810 | test 更差 |
| 下一30分钟量 log-MSE | −0.030099 | −0.045578 | dev/test 都更差 |

改善定义为 seasonal20 MSE 减 spectral MSE，负值表示谱模型更差。

- paper-parameter reconstruction 的专项测试和现有研究回归可在当前环境运行；完整旧 signed-flow pilot 不能重跑，因为它 import 的 `option_v5_signal_study.py` 不在本分支，且 phase-fill cache 不在当前 worktree。
- canonical QQQ minute 数据可用；但部分 VIX、指数 daily、GEX 和 Yahoo 文件的 manifest hash 与历史审计版本不一致。因此不能将当前重新生成的完整 v5 数字宣称为与冻结产物逐位一致，必须先做 baseline reproduction gate。

## A. 现有谱对象的区分

| 名称 | 数据对象 | 时间/跨日处理 | 代码 | 正确用途 |
|---|---|---|---|---|
| Mean-profile Fourier spectrum | 原始分钟 volume | 过去20日同 minute 平均 profile 后 FFT | `spectral_volume.py:spectral_expected` | 平滑季节 profile / volume forecast |
| Average daily power spectrum | 每日去趋势 log-volume residual | 过去60日逐日 FFT power 后平均 | `spectral_volume.py:pooled_training_frequencies` | 稳定周期频率识别 |
| Paper-style cross-day volume spectrum | 3秒 trade count | 过去完整日平均、`q=100,n=500,h≤500`、余弦反变换 | `paper_spectral_continuity_redo.py` | 论文参数重建的 fVR / activity energy |
| Signed-flow spectrum | BUY−SELL aggressor volume | 当前旧版为 entry 前10分钟、5秒格 | `spectral_flow_continuity_pilot.py` | 历史探索；已 supersede |
| Price spectrum | 1分钟 log return | 固定周期复系数 | `spectral_price_phase_study.py` | 描述 phase locking，非前瞻 price alpha |
| Volume-price cross-spectrum | `sign(return)×volume` proxy 与 return | 同时段 complex coherence | `spectral_price_phase_study.py` | contemporaneous proxy diagnostic；有构造性机械相关 |
| True flow-price coherence | aggressor BUY−SELL 与 tick price | 5秒、60/180/300秒 | `spectral_tick_flow_price.py` | HF 机制诊断，样本不足 |

这些对象不能互换。尤其是：平均 profile 的 FFT 在跨日相位漂移时会相互抵消；平均 daily power 则不会。后者并不自动等于更好的 volume forecast 或 breakout alpha。

## B. Proposal / implementation discrepancy table

| 主题 | proposal 定义 | 已有实现 | 状态与处理 |
|---|---|---|---|
| S0 frequency selection | 训练窗**平均每日谱功率**最高的频率 | `_selected_freq()` 对 average seasonal profile 的 FFT power 排序 | 不一致。保留旧 estimator 以复现历史；新模块显式分成 `mean_profile` 与 `average_daily_power`。 |
| S0 estimator naming | 一个“spectral expected volume” | `spectral_expected` 混合 low-k trend 与 profile peak selection | 旧 API 不改；新 API 使用明确名称。 |
| S0 outcome | 累计/下一段 volume 预测 | 已实现、可复现 | 结果为负，不升级现有 `S_V`。 |
| S1 events | s3、breakout strength、时点、波动控制的 actual v5 entry | simplified `sigma_profile` band-out，未加入完整 state | 无效作 v5 entry 结论；由 canonical phase-0 events 替代。 |
| S1 inference | day-cluster / dev-test | 普通 OLS `lstsq`，无 day-cluster | 历史表仅诊断。 |
| S2 SP/MECH/CONF | 30 phase corrected/PIT v5 经济检验 | 未实现 | H1/H2 先只做预注册的一次 phase-0 economic test；不从 S0 负结果挑模型。 |
| HF sampling | 1秒和5秒 | 多为5秒；paper redo 为3秒 | 新 HF 研究与 long-history OHLCV 分开；不足150日不做经济结论。 |
| Signed-flow continuation | true flow 的频率/相位与未来 price | 5秒、60/180/300、含趋势预测的 composite | superseded / 不进入新模型。 |
| Paper method | 论文原式 | 旧 Bartlett 版本误称 paper-style | 已 withdrawn；保留审计。当前仅称“paper-parameter reconstruction”，待原 PDF 核验。 |
| Phase optimization | 不可从历史 winner 选 live phase | phase ranking 的经济/描述分开 | 保持 phase-0；新项目不搜索 offset。 |

## C. v5 event/state audit

### 已有事实

- `audit.reimpl_noise.simulate()` 在 check bar close 决策、下一分钟 open fill；含 `reentry="hold"`、band+tail、skip weekday 等状态逻辑。
- `r3_study.SIM_E()` 仅把**入场 band**乘以 `s3`，不改变 stop band。正常日和 FOMC late-only 日分别生成 fills。
- phase-0 schedule 是 `10:00,10:30,…,15:00`，来自 `sleeve_anatomy.chk(0)`。
- `v5_phase_rank_study.py` 的 portfolio assembly 是 corrected/PIT v5，但它研究 30 offsets，不产生 live-only event panel。

### 不可接受的旧构造

- `spectral_flow_continuity_pilot.py` 生成 30 个 offset 的 entry，并以 QQQ tick last price 建立机制收益。
- `spectral_volume_study.mechanism_test()` 用简化 `sigma_profile` band-out，而不是 actual v5 fill/state。
- 两者都不能作为 H1–H10 的 canonical event universe。

### 新 canonical event 的要求

新 dataset 必须由 phase-0 的 `R3.run_PH_entry(...)[0]` / FOMC late-only counterpart 的 simulator fills 生成，并保留：decision clock、下一分钟 actual fill price、direction、s3 entry multiplier、upper/lower entry band、skip/FOMC eligibility、paired exit、actual shares/commission、同日 position state。v5 组合层的 actual eligibility / `k_long,k_short,c,f` 则作为日级经济字段，且使用 `build_v5(...,pit_cap=True)`。

## D. 历史实验状态

| 实验 | 状态 | 可说什么 |
|---|---|---|
| S0 mean-profile Fourier volume prediction | **失败** | 现有实现下不改善 QQQ/TQQQ volume forecast。 |
| S1 simplified periodic-share continuation | **inconclusive** | 不是 actual v5 state/event，不是策略证据。 |
| dynamic Fourier iter2 | **post-hoc / 失败** | 外推仍更差；不得用作候选。 |
| minute proxy volume-price coherence | **描述性** | proxy 与收益存在构造性同时相关，不能称方向预测。 |
| 30-offset v5 rank | **历史描述有效** | phase-0 点估计第一；CI跨0，历史 phase selection 不可学习。 |
| old 5秒 signed-flow continuity | **superseded** | 不能再称 paper opportunity。 |
| 1秒 Bartlett paper-rescore | **withdrawn** | 非论文参数，不作证据。 |
| 3秒 paper-parameter reconstruction | **负向机制诊断 / E0** | 10独立日，未支持真实下一60秒 flow 或 r30；不经济采用。 |

## E. 冻结边界

1. 不删除失败实验、旧 table 或 withdrawn report。
2. 不修改 production v5、live repo、phase-0 schedule、noise band、s3 baseline、sizing、exit 或成本。
3. H1/H2 的 economic test 只能在 canonical event/state dataset 和 baseline reproduction gate 通过后进行。
4. 当前历史 2023–2026 已反复使用；任何通过只能是 E1/E2，不是干净 test。
5. 真 aggressor/order-book 线独立保留到至少150完整 tick session。
