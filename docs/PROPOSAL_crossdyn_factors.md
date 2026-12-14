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
`quantkit/stats/microstructure_daily.py`、`studies/crossdyn_factor_study.py`(持续性 + 增量波动 + H1–H3)、`studies/crossdyn_overlay_study.py`(H4)、`studies/crossdyn_proxy_validation.py`(18 天)。草稿 PR。
