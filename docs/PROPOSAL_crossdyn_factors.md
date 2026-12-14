# PROPOSAL — QQQ↔TQQQ 高频交叉动态的「聚合·慢衰减」日频因子(任务2)

状态:**预注册**。库 `quantkit/stats/microstructure_daily.py`;脚本 `studies/crossdyn_factor_study.py`、`crossdyn_overlay_study.py`、`crossdyn_proxy_validation.py`。

## 论点(为什么做、做什么)
我们在第 4–5 轮量过 QQQ↔TQQQ 的高频交叉动态:OFI 交叉冲击(样本外 ΔR²≈1.3%)、交叉自激不对称(η_QQQ→TQQQ−η_TQQQ→QQQ=+0.080,CI[+0.009,+0.179])、扫单领先 +0.12s、剔除 NDX 后残差 OF(TQQQ−3·QQQ)仍 +0.151。**这些在逐笔层面太小、过不了成本**(round-trip 负),作为*执行*信号已判死。

但同一套微结构带有**慢变的 regime 信息**:这个杠杆系统耦合得有多紧、订单流有多"反身/内生"、LETF 专属(残差)压力积累到什么程度。把它**聚合到日频、再用长半衰期平滑**,就得到持续的状态变量,可能改进**日频波动/仓位模型**(容量大、杠杆∝频率的那一层),**而非执行**。这正是任务2 的要求:*聚合后的、衰减周期长的*因子。

## 数据现实(诚实)
- 长历史(2019–2026,1 分钟 bar):QQQ、**TQQQ(本轮已从 OpenD 拉取)**、以及 SPY/IWM/DIA/TLT/HYG/XL* 板块。
- 真·逐笔/盘口(mdrec):**仅 18 天**(QQQ/TQQQ)。所以真实的亚秒 OFI/领先/交叉自激**无法构成长日频历史**。
- 对策(两轨):
  - **主轨(可部署)**:用分钟 bar 的**代理量**构造长历史日因子;
  - **验证轨(18 天)**:在重叠的 18 天上,检验分钟代理是否追踪真逐笔度量(代理有效性);真·亚秒交叉自激保留为 18 天 pilot,并**向前每日累积**使其历史增长。

## 因子(构造法冻结)
对每个因子:**当日原始统计 → EWMA(半衰期 H∈{5,10,20} 交易日)→ 滞后 1 日(因果)** = 慢因子。原始量都来自 RTH 分钟 bar。

1. **残差脱钩强度(LETF 专属压力)**。分钟残差 e_t = r^TQQQ_t − 3·r^QQQ_t;当日 D_d = Σ_t e_t²(盘中已实现跟踪误差方差)= 残差 OF(TQQQ−3·QQQ)在分钟尺度、长历史上的类比。高 D = LETF 专属流/再平衡压力/背离大 → 脆弱。另记带符号版 sign(Σe_t)·√D(方向性残差漂移,供反转检验)。
2. **耦合紧度 & 领先滞后(regime)**。当日同期 β_d(分钟 r^TQQQ~r^QQQ)与 R²_d;分钟级领先不对称 A_d = Σ_{k≥1}ρ(r^QQQ_t,r^TQQQ_{t+k}) − Σ_{k≥1}ρ(r^TQQQ_t,r^QQQ_{t+k})。低 R²/β 漂移 = 脱钩 regime。**注意**:分钟 bar 看不到 +0.12s 的扫单领先,A_d 是粗代理(明示局限)。
3. **反身/内生性代理(脆弱度)**。逐标的(QQQ、TQQQ):日内波动自激——|r_min| 的 AR(1),或对日内阈值事件(|r_min|>k·MAD)拟合轻量单变量 Hawkes 的分支比 η_d。η→1 = 反身/临界 = 脆弱(Bouchaud 内生性流动性危机,arXiv:1912.00359)。是逐笔 Hawkes η 的分钟代理。
4. **跨资产流碎片化(可选,广度因子)**。{QQQ,SPY,IWM,DIA,XL*} 分钟收益的同期相关阵的特征值集中度(单一市场模态 vs 碎片化)。把"交叉冲击"扩展到全系统;长历史可得。次要。

## 假设(预注册;OOS 2021–,walk-forward,embargo 5)
- **H1 脆弱度→波动**:平滑后的反身性 η 与残差脱钩 D **正向预测**次日 & 未来 5 日 RV,且**增量于** HAR-RV + VIX + RVM(ΔR²、QLIKE;按日聚类/HAC t)。
- **H2 耦合→Sleeve edge**:平滑脱钩/低 R² 预测 Sleeve 次日**单位敞口收益**更差(震荡/反复 regime)——用 Stage3 的 Sleeve 单位收益序列检验。
- **H3 残差漂移→反转**:带符号残差漂移预测次日 QQQ/TQQQ 收益(预计弱;诚实检验)。
- **H4 叠加(策略级)**:若 H1/H2 成立,做脆弱度感知的降风险(高脆弱度时压低 core RV21 权重或 Sleeve e_vt),或 Sleeve 震荡日跳过,较部署 ΔSharpe 改善或回撤下降——同 Stage3 的精确重标/harness,过 |ΔSharpe|≥0.15 噪声门槛或明确的回撤下降判据。

## 代理有效性(18 天)
把日频分钟代理 {残差脱钩 D、反身 η、领先 A} 对真逐笔度量(残差 OFI、mdrec 的 Hawkes η、扫单领先)做秩相关。代理可信 ⇔ 追踪真值(即便 n=18,强秩相关也有信息量)。

## 判据 & 多重检验
因子 × 半衰期登记进 `docs/TRIAL_REGISTRY.md`;要求跨半衰期一致 + 过 family-wise 校正;策略叠加过噪声门槛。诚实负面照报。
**先验排序**(避免大海捞针):H1(脆弱度→波动)最有理论支撑,优先;H4 仅在 H1/H2 成立时做。

## 产出
`quantkit/stats/microstructure_daily.py`、`studies/crossdyn_factor_study.py`(持续性 + 增量波动 + H1–H3)、`studies/crossdyn_overlay_study.py`(H1 显著性 + H2 + H4)、`studies/crossdyn_proxy_validation.py`(18 天)。草稿 PR #11。

---

## 结果(2026-12)

### 构造成立:慢衰减达标
EWMA(半衰期 10d)把噪声日量变成慢因子:所有候选 lag1 自相关 0.96–0.997、lag10 仍 0.65–0.92(`crossdyn_factor_study` 持续性表)。跨资产集中度(sys_lam1/meancorr/pr)连原始日量都已持续(ac1≈0.71)。**"聚合后、衰减周期长"的要求达到。**

### 预测层(H1/H3):配对微因子无用;跨资产集中度"有方向但不显著"
`outputs/tables/crossdyn_h1_{y1,y5}.csv`。控制集 = HAR-RV + log-VXN + RV21pct(OOS 2021–,walk-forward,embargo 5),本身已 R²(logRV)≈0.546(次日)/0.528(5 日)。
- **跨资产相关集中度**是唯一正向、跨 3 因子×3 半衰期×双 horizon **一致**为正的增量项:次日 ΔR²≈+0.6%、5 日 ΔR²≈+2.5%,QLIKE 同向改善。**但显著性不足**(block-bootstrap ΔMSE 95% CI 均含 0;DM:次日 t=1.32 p=0.19,5 日 t=1.75 p=0.08)。判为**"方向一致、量级很小、本样本证不实"**。经济含义合理:realized 相关 regime 带 VXN 之外的前瞻波动信息,但增量太小。
- **QQQ↔TQQQ 配对微因子**(残差脱钩 resid_rv、耦合 β_gap、领先 leadlag、反身 refl、OFI 缺口)对次日/5 日 RV **无增量或为负**,尤其长半衰期更差。
- **H3 残差/流漂移→次日反转**:空,|IC|≤0.04(ofi_gap 微弱反向 −0.042,过小)。

### 策略层(H2/H4):无改进,并再证任务1教训
- **H2 因子→Sleeve 单位敞口 edge**:全弱(|IC|≤0.055)。最一致的是 **TQQQ 反身性 refl_abs_letf → Sleeve edge 更差**(IC −0.031~−0.055,q5−q1≈−8~−11bp;方向经济上对:TQQQ 日内越自激/越反复,突破延续越差),但量级太小不足独立行动。
- **H4 core vol-management 叠加**(`crossdyn_overlay_study`,QQQ core,OOS 2021–):
  | 波动信号 | Sharpe | 年化 | MDD |
  |---|---|---|---|
  | 部署 RV21 百分位 | **+0.851** | +17.4% | −29.7% |
  | 预测 HAR | +0.675 | +13.8% | −30.7% |
  | 预测 HAR+sys | +0.668 | +13.7% | −31.2% |
  - 加 sys 因子:ΔSharpe=**−0.007**(CI[−0.014,−0.001],统计显著但量级为零、门槛下)=无改进。
  - **关键**:把部署的 RV21 百分位换成"更准的" HAR 预测,core 反而变差(0.851→0.675,ΔSharpe −0.18,显著)。**这正是任务1的教训在 core leg 上重现:更准的波动预测≠更好的波动管理**;部署的迟钝 RV21 百分位已近最优。

## 最终判定(任务2)
- **慢因子构造方法成立**(满足聚合+长衰减),且产出可复用的库 + 已补齐的 TQQQ 长历史。
- **但没有可部署的策略改进**:配对交叉动态微因子对波动无增量、对 Sleeve edge 仅极弱关系;唯一方向一致的跨资产集中度因子增量太小且不显著;策略级叠加 ΔSharpe≈0。
- **可累积的唯一线索**:TQQQ 日内反身性(脆弱度)↑ → Sleeve 突破 edge ↓(方向对、量级弱),随 HF 数据累积再查。
- **贯穿两任务的结论(对实盘最有用)**:在这套 vol-管理/vol-目标叠加里,**预测精度不映射到 Sharpe**——core(RV21)与 Sleeve(σ14)的迟钝已实现波动控制器都已近最优,不要用 HF/更准的预测替换它们。诚实负面,阻止了又一次看似合理却无益的实盘改动。

---

## 续(回应用户 2026-12):把因子放进 PPP 仓位模型 + buy/sell 分侧去 scale

用户指出两点:(1) 不该把因子**全拿去替 σ14 定 e_vt**;正确落点是部署的 **PPP 参数化组合策略**(`k_leg=2σ(θᵀz)`,逐腿、walk-forward 重训,去掉它 OOS ΔSR −0.34),它抓的是特征的**联合、分腿**效应;(2) 对 flow 类因子应**分别算 buy/sell 并归一化去掉活动量 scale**。两点都对,已照做。

### 新增 buy/sell 分侧、scale-free 因子(`microstructure_daily.buysell_factors` / `pair_resid_semivar`)
之前只算了净 OFI(÷总量已去 scale),没暴露分侧。新增(全部占比/自相关,天然 scale-free):`buy_frac`(买方成交占比)、`rsv_dn_frac`(下行已实现半方差占比,up/down=buy/sell 的波动版,Patton-Sheppard)、`refl_up/refl_dn/refl_asym`(上/下行分侧自激)、残差的 `resid_dn_frac`/`resid_buyfrac`。

### PPP 落点结果(`studies/crossdyn_ppp_study.py`、`crossdyn_ppp_betagap.py`;`outputs/tables/crossdyn_ppp.csv`)
实盘 v3① 口径(30 相位缓存重建腿,**CPI overlay=0**:缺 ec.csv,两臂共用、对增量 ΔSR 无影响),把候选因子(EWMA hl=10 慢因子、因果)加进 X,`P.wf(CLEAN+因子)` 逐腿重训,组合层 ΔSharpe vs 7 特征 CLEAN 基线(OOS 2021–26,block-boot CI)。
- **相比 e_vt,PPP 里多个因子由负转正**——证实用户说的"e_vt 是错的落点"。但 19 路单/联合扫描中**没有一个同时过显著 + |ΔSR|≥0.15 门槛**。
- 负面:`rsv_dn_q −0.147`、`resid_rv −0.110`、`rsv_dn_t −0.109`、`sys −0.045`(跨资产集中度预测波动最好、做仓位反而最差——又一次"预测≠Sharpe");联合集全负(小 λ 过拟合)。
- **唯一稳健正向线索 = `beta_gap`(|β−3|,QQQ↔TQQQ 耦合破裂)**:ΔSR **+0.14**,**dev +0.145 / test +0.137 同为正**;5 种定义(EWMA 5/10/20、shift1、MA5)**全为正**(+0.08~+0.14),**两腿系数一致为负**(−0.3~−1.1)=耦合破裂→**同时缩多空两腿、整体降风险**;与 CLEAN 特征基本正交(最大仅与 lvix_z +0.34)。
  - **但统计上临界**:仅 hl=20 变体 CI 下界 >0(+0.004,且该版 dev 弱);hl=10(dev/test 最均衡)CI 含 0;分位机制非单调(第 3、5 分位单位 SR 低)。族内多重检验下**未达确认**。

### 判定(PPP 续)
- **机制对、落点对、但仍无确认级可部署改进**。`beta_gap`(TQQQ 相对 3×QQQ 脱钩 = LETF 应力/流动性 → 降 Sleeve 风险)是**方向稳健、正交、经济自洽的真线索**,值得单独预注册做**确认性**检验(固定 hl、固定判据、只此一个假设),而非埋在 19 路扫描里。
- buy/sell 分侧因子构造已补齐;分腿系数合理(如 `buy_frac_q` 空腿 −0.67:买盘越强→缩空腿),但净增益不显著。
