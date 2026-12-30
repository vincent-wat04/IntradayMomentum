# CROSS-MARKET FACTOR CATALOG — PPP 历史 registry 与 NQ–QQQ–TQQQ 空白

目的：防止以新名字重做已否决的 QQQ–TQQQ 因子。所有历史状态以现有 docs、PR #8、PR #12 和 v5 对齐实验为准。

## 当前部署的线性 PPP

decision clock 是 **10:00**；这是日级 `k_long/k_short` sizing decision，不是 Noise-Band 每30分钟 entry clock。

| 特征 | 现有定义 / PIT timestamp |
|---|---|
| `gap_n` | `log(open/adjusted previous close) / sigma14`；开盘已知。 |
| `r30_n` | 09:31–10:00 signed return，按 `sigma14×sqrt(30/390)` 归一化；10:00 bar close 已知。 |
| `b30_n` | 首30分钟 Parkinson range 相对 `sigma14²×30/390` 的 log；10:00已知。 |
| `lvix_z` | 前一日 VIX level 的252日因果 z-score。 |
| `dlvix` | 前一日 log VIX change。 |
| `rvm_panic` | 用10:00 QQQ price 计算的即时 Reactive Volatility Model panic term。 |
| `rvm_ratio` | 前一日可用 RVM reaction ratio 的 log。 |
| `dur_rate` | 09:31–10:00 的价格持续期事件率；linear PPP 的第八个生产特征。 |

生产 link 为 `clip(1 + theta'z, 0, 2)`，long/short 单独参数。它乘在 `e_vt=min(4,0.02/sigma14)` 之上；不替换 sigma14、Noise Band、entry/exit 或 core weight。

## 已测试但未部署的 PPP 因子

PR #12 的 32 个冻结配置最初在 v3 清单上测试，后在 corrected v5 + linear PPP 对齐。v5 结果没有因子满足增量 Sharpe、dev/test、CI 和 family correction 的采用门。

| Family | 因子 | 历史实现 / 处理 | 状态 |
|---|---|---|---|
| Realized volatility | `lsd14,lrv_q,rsv_dn_q,rsv_dn_t,jv_q,jv_t` | QQQ/TQQQ 1分钟 realized / downside semivariance / jump proxy；PR #12 用10日 EWMA + lag1 聚合。 | v5 family 伤害；不重做。 |
| Liquidity / fragility | `amihud_q,amihud_t,kyle_q,roll_q,rq_q,illiq_c_q` | 分钟 OHLCV proxy，不是真实 book；10日 EWMA + lag1。 | v5无增量，family偏负。 |
| Coupling / residual | `beta_gap,coupling_r2,resid_rv,resid_dn` | QQQ–TQQQ 3×关系、rolling beta / residual variance / downside residual。 | `beta_gap` v3 +0.140但 RW≈0.439；corrected v5 −0.011。未采用。 |
| Lead-lag | `leadlag` | QQQ→TQQQ 分钟级 lead asymmetry，经10日 EWMA + lag1。 | v3/v5约零；不重做。 |
| Buy/sell proxy | `buy_frac_q,buy_frac_t,ofi_gap,refl_asym_q,refl_asym_t` | 分侧分钟 proxy，不是真实 aggressor flow；10日 EWMA + lag1。 | v5 family偏负。 |
| Cross-asset concentration | `sys_lam1,sys_pr,sys_meancorr` | ETF return covariance concentration。 | 无增量。 |

`beta_gap` 只能作为“曾经出现但不稳健的线索”，不能表述为 established alpha。

## 其他已经测试的非 PPP family

| Family | 已有发现 | 新研究处理 |
|---|---|---|
| VIX9D/VIX term structure、VXN/VIX、VVIX | PPP扩展未带来稳健增量；VVIX在既有测试中负。 | 不以同一经济定义重跑。 |
| GEX | 多种 GEX 使用方式未变现。 | 除非 NQ formulation 改变信息对象，否则不重做。 |
| `b_rel_vol,b_eff,b_jump,b_outband` | 开盘30分钟 OHLCV microstructure proxy 已测试。 | 不换名重复。 |
| `dur_imb,dur_m,dur_rate` | `dur_rate` 是唯一纳入 production PPP 的 duration 特征；其余不增量。 | 不重新构造 QQQ/TQQQ 同类版本。 |
| Weekday effects、FFA rank、P3/P4 | 已做且部分特征存在样本污染；非生产 PPP vector。 | 不重做。 |
| Intraday technical indicators | 256 个配置无采用结果。 | 不重做。 |
| Spectral activity、OHLCV signed-volume、VWAP alignment、price-volume coherence | PR #16 已关闭 long-history OHLCV track。 | 不重开，不搜索 window/period。 |
| QQQ→TQQQ event Hawkes / execution | PR #8 发现 QQQ event lead，但不可交易且 family correction 后无 informational alpha。 | 不重做 QQQ/TQQQ；NQ 是不同市场结构，须有新数据和新经济定义。 |

## 真正新的 NQ–QQQ–TQQQ 定义

只有以下对象在取得 NQ 数据后才算新，而不是 PR #12 的别名：

1. **NQ–QQQ common efficient-price / error-correction state**：NQ fair-value adjusted price 与 QQQ 的相对偏离、co-integration residual、回归速度。
2. **NQ price-discovery share / conditional lead-lag**：按 session、volatility、liquidity 条件的 NQ innovation 对 QQQ 的贡献，而非已有 QQQ→TQQQ leadlag。
3. **NQ–QQQ volatility transmission**：realized covariance、signed semivariance transmission、frequency connectedness；需要 futures session / roll 正确处理。
4. **NQ order-book / aggressor flow 到 QQQ state 的传导**：仅使用真实 exchange timestamp；不能把 MNQ 和 NQ flow 直接合并。

TQQQ 相对 QQQ×3 的 tracking / residual 仍属于 PR #12 已拒绝的 coupling/residual family，不在本 NQ-gated proposal 重开；若日后有不同的 NQ-dependent 定义，必须先单独给出公式与同 PR #12 的非重叠机械检验。

这些候选先进入 data audit 和 mechanism layer；不能直接塞入 PPP 或被当作 standalone directional strategy。