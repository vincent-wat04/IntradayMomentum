# PROPOSAL — 在 SOTA 策略的线性 PPP 上统一评估全部已构造因子(任务1+2 重做)

状态:**预注册(执行前冻结)**。脚本 `studies/sota_ppp_allfactors_study.py`;因子库 `quantkit/stats/{realized_vol,microstructure_daily}.py`。

## 背景与纠正
此前把 HF/交叉动态因子**错误地**拿去替 σ14 定 `e_vt`(Sleeve)或 core 的 RV21 vol-management(已关 PR #10、#11)。正确落点是**部署的 PPP 参数化组合策略**(Brandt–Santa-Clara–Valkanov):`k_leg = 2·σ(θ_legᵀ[1,z])`,**θᵀz 对特征线性**(sigmoid 只做 (0,2) 有界化;review 已证二次 35 维 PPP 更差 → 线性是对的形式),逐腿拟合、walk-forward 重训、OOS 2021–。PPP 抓的是特征的**联合、分腿**效应——这正是单因子/总腿检验看不到的地方。本篇把**所有已构造因子**放进这一个模型统一评估。

## 落点(冻结)
- 口径:实盘 v3① 组合(QQQ RV21[0.5,1.5]×SMA200 腿 + v3 Sleeve:FOMC≥14:30、FFA-P 跳过、排除周一、15:40 平、30 相位均值),复用 `sizing_sigma_feed.build_inputs`。**缺 `raw/econ_cal/ec.csv`,CPI overlay 置 0**(两臂共用、对增量 ΔSharpe 无影响;绝对 Sharpe 略偏离部署)。
- 基线 B = 7 特征 CLEAN PPP(`gap_n,r30_n,b30_n,lvix_z,dlvix,rvm_panic,rvm_ratio`)。
- 每个候选因子/因子族:`P.wf(CLEAN + 候选)` 逐腿重训,算组合层 ΔSharpe vs B。
- 因子都做 **EWMA(半衰期 10d)+ shift(1)** 变慢、因果;暖机 bfill 以保持与 B 同一样本。

## 候选因子(全部已构造 / 本篇补齐;长历史 2019–,QQQ+TQQQ+同系 ETF)
| 族 | 因子 | 来源 |
|---|---|---|
| V 已实现波动 | lσ14、log RV、下行半方差占比 rsv_dn(QQQ/TQQQ)、跳跃占比 JV/RV | `realized_vol` |
| **L 订单簿脆弱性/流动性** | **Amihud、Kyle λ、Roll 有效价差、已实现四次方 rq、illiq_c**(分钟代理;真·盘口仅 18 天,见下) | `microstructure_daily.illiquidity_fragility` |
| D 耦合/脱钩 | beta_gap(\|β−3\|)、coupling_r2、残差脱钩 resid_rv、残差下行占比 resid_dn | `pair_daily_factors`/`pair_resid_semivar` |
| X 领先滞后 | QQQ→TQQQ 分钟领先不对称 leadlag(真亚秒仅 18 天) | `pair_daily_factors` |
| F 流(buy/sell 分侧·去 scale) | buy_frac、ofi_gap、下行/上行自激不对称 refl_asym(QQQ/TQQQ) | `buysell_factors` |
| S 跨资产系统 | 相关集中度 sys_lam1 / sys_pr / sys_meancorr | `system_concentration` |

## 假设 & 判据
- H:某因子/族在 CLEAN PPP 之上带来**组合 ΔSharpe > 0 且 dev/test 同号**,并在**族内多重检验(Romano–Wolf 单步,共用块自助下标 L=10×2000)**后仍显著,且 **|ΔSharpe| ≥ 0.15 噪声门槛**。
- 全量约 25–30 个配置(单因子 + 6 个族组 + 组合),**一次性冻结、不因结果增删**;RW 控制 family-wise error。
- 诚实负面照报;登记 `docs/TRIAL_REGISTRY.md`。

## 数据诚实
- 真·逐笔/盘口(Hawkes η 内生性、扫单领先、盘口深度脆弱性)**仅 18 天**,无法进长 PPP;L 族用标准分钟代理(Amihud/Kyle/Roll)覆盖长历史,X 族用分钟领先代理。真·18 天版本作为单独 pilot + 向前累积(不在本 PPP 评估内下结论)。

## 先验
延续两条已确认的教训:(1) 预测精度≠Sharpe(sys 对波动预测最好却在仓位里最差);(2) 大多数因子与已有 vol 管理重叠。**预计多数 |ΔSharpe|<0.15;beta_gap(耦合破裂→两腿降风险)是先验最可能的正向线索(此前 +0.14、dev/test 同正、5 定义稳健、与 CLEAN 正交),本篇在固定判据下做确认。**

---

## 结果(2026-12;`outputs/tables/sota_ppp_allfactors.csv`)
基线 B = 7 特征 CLEAN PPP,组合 OOS Sharpe **1.660**(CPI overlay=0)。32 个冻结配置(25 单因子 + 6 族组 + 全部),组合 ΔSharpe vs B,块自助 L=10×2000,Romano–Wolf 单步族内 p:

| 方案 | ΔSR | 95%CI | dev | test | RW p |
|---|---|---|---|---|---|
| +beta_gap | **+0.140** | [−0.037,+0.309] | +0.145 | +0.137 | **0.439** |
| +buy_frac_q | +0.079 | [−0.078,+0.244] | +0.171 | +0.039 | 0.793 |
| +coupling_r2 | +0.077 | [−0.135,+0.269] | +0.130 | +0.053 | 0.804 |
| [族]D 耦合脱钩 | +0.070 | [−0.077,+0.207] | +0.012 | +0.092 | 0.844 |
| +ofi_gap | +0.042 | … | +0.193 | −0.025 | 0.952 |
| **[族]L 订单簿脆弱性** | **−0.123** | [−0.296,+0.046] | +0.066 | −0.206 | 1.000 |
| +rsv_dn_q / +resid_rv / +rsv_dn_t | −0.147/−0.110/−0.109 | … | … | … | 1.000 |
| [族]F buy/sell流 | −0.162 | … | −0.411 | −0.050 | 1.000 |
| [全部] 25 因子 | −0.168 | … | … | −0.275 | 1.000 |
| **[族]V 已实现波动** | **−0.223** | [−0.433,−0.041] | +0.001 | −0.326 | 1.000 |

(领先滞后 X −0.013、跨资产系统 S 全约 −0.02~−0.05、Amihud/Kyle/Roll 各约 −0.01~−0.04。)

**过全部判据(ΔSR≥0.15 且 CI 下界>0 且 RW p<0.05):无。**

## 判定(全因子 · 多重检验校正后)
1. **在部署的线性 PPP 之上,所有已构造因子都不能带来显著或可部署的改进。** 最佳单项 `beta_gap`(+0.14、dev/test 同为正)在 32 次检验的 **Romano–Wolf 族内 p=0.44**、CI 含 0 —— 即便不校正也刚好不显著(CI 下界 −0.037)。dev/test 同号是它唯一可取处,但证据不足以确认。
2. **订单簿脆弱性族(Amihud/Kyle/Roll/rq)整体伤害**(−0.12);**已实现波动族伤害最大**(−0.22);**buy/sell 流族 −0.16**;**领先滞后 ≈0**。分腿系数方向多半合理(如 Amihud/Kyle/Roll 两腿负=越不流动越缩仓),但联合进模型即过拟合、净为负。
3. **根因(与前两次负面一致)**:CLEAN PPP 的 7 特征(lvix_z、dlvix、rvm_panic/ratio、b30_n…)已经把"波动/应力 regime"这一维抓住;几乎所有 HF/脆弱性/流因子都是同一维的代理(beta_gap 与 lvix_z 相关 +0.34,Amihud/Kyle 与波动同向),加进去是**冗余 → 小 λ 过拟合 → 净伤害**。只有 beta_gap 带一点正交信息(耦合破裂),所以是唯一稳健正向,但太小。

## 结论
**部署的 CLEAN PPP 已近最优;本项目构造的全部微结构/HF/脆弱性/领先滞后/流因子,聚合到日频后无一能在其上显著加分(多重检验校正后)。** 这是对整条研究线的严格、诚实收尾。真·亚秒量(Hawkes η 内生性、扫单领先、盘口深度脆弱性)仅 18 天、无法进长 PPP;若要继续,唯一有希望的方向是**与宏观波动 regime 正交**的信号(beta_gap 是唯一候选)+ **向前累积真逐笔数据**后在更长样本上重估,而非再堆与波动同维的因子。
