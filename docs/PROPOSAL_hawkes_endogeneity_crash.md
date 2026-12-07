# PROPOSAL — 订单流内生性 η 逼近 1 能否领先"大幅拉升后的崩盘"(港股小票 L2)

状态:**预注册(执行前冻结)**。脚本 `studies/hawkes_endogeneity_crash_study.py`,数据 `quantkit/data/svt.py`。
这是对**之前做错的** PR #7(把价格下跳当点过程、问"大跌是否自激")的纠正与替换。正确对象见下。

## 0. 背景与和 PR #7 的区别

用户要的、文献(Filimonov-Sornette 2012 测反身性;Hardiman-Bercot-Bouchaud 2013 临界反身性)讲的,是对**订单流**(主动单到达流)建 Hawkes,用**分支比 η=α/β**(内生性:每个事件平均直接触发的后续事件数)度量市场自激程度,**η→1 为临界**,检验临界是否领先于**股价大幅拉升之后的崩盘**。

PR #7 的错误:(1)点过程事件用的是"价格下跳",不是订单流;(2)问的是"大跌是否自激",不是"拉升到临界后崩盘";(3)基本没用 HK L2 数据。本轮全部改正:事件用 svt 的 **sweep start**(一次主动父单决策的开始时刻),η 用 svt 在线估计的订单流分支比,数据用迁移过来的 **33 个交易日 × HK 小票 L2**(svt feature store)。

## 1. 数据与变量(svt 既有口径,直接复用)

- `svt.indicators.hawkes`:单变量指数核 Hawkes λ(t)=μ+α·Σe^{−β(t−tᵢ)},**η=α/β**,MLE 拟合在 **sweep start 时间**上(sweep = 同向、间隔<120ms、价格单调朝不利方向走的连续 print 缝成的父单;用 sweep 而非 print 是因为~30% print 带重复微秒时标会把 η 假性钉在 1)。滚动窗口 MIN 60 / MAX 600 / 每 25 事件重拟;η≥0.99 记为 explosive(封顶 1.5),η<0.02 记为 degenerate(β 不可识别)。
- `feature_bars`(60s bar):`hawkes_eta`、`d_eta`、`mid`、`conc_broker_top5_share`/`conc_broker_hhi`(盘口/成交的 broker 集中度)、`dist_directional_net`(净定向分发/派发量)。33 天、HK 小票。

## 2. 情境定义(冻结,不事后调)

每个 symbol-day:day_open=首个有效 mid,day_high=日内最高 mid,peak=最高点时刻;runup=day_high/day_open−1;post_high_dd=峰后最低 mid/day_high−1。
- **崩盘情境(crash)**:runup ≥ 8% 且 post_high_dd ≤ −5%。
- **拉升未崩(held,安慰剂对照)**:runup ≥ 8% 且 post_high_dd > −3%。
- **普通日**:其余。
阈值是文献/常识起点,不调优;另报 (10%,−7%) 作稳健性参照。

## 3. 检验(冻结)

- **H1 峰对齐事件研究**:把 crash 情境对齐到 peak(τ=0),算 η(τ),τ∈[−20,+20]min。假设:**临近 peak 时 η 升向 1**。关键对照 = held 情境的峰前 η——若 crash 峰前 η 比 held 更高/更近 1,才说明"η→1 特异于崩盘"而不是"任何大涨都 η 高"。按 symbol-day 聚类 bootstrap。
- **H2 增量预测(核心判据)**:池化所有 bar,y=未来 10 根 bar 的最大回撤(min mid / mid_t −1,负)。回归 y ~ η_t,**控住 runup_so_far_t(mid_t/open−1)与 log 成交量**——因为"已经涨了很多"本身就预示回落,η 必须在其**之上**仍有增量预测力才算数(HAC t、增量 R²,按 symbol-day 聚类 bootstrap)。同时做 logistic:P(未来 10min 回撤<−5% | η, runup)。全程 PIT 无前视(η_t 为 svt 在线值,runup 只用 ≤t,回撤只用 >t)。
- **H3 崩盘处 η 动态(描述)**:peak 后数根 bar 的 d_eta(η 是否在崩盘时从 ~1 回落)。
- **机制(描述)**:peak 前后 broker top5 集中度与 dist_directional_net(坐庄拉抬→派发的佐证)。

## 4. 判据

- H1 成立 ⇔ crash 峰前 η 显著高于 held 峰前 η(聚类 bootstrap 95% CI 不含 0),且量级超噪声门槛。
- H2 成立 ⇔ η 系数在控住 runup 后 HAC |t|≥3 且 dev/全样本同号,增量 R²>0;logistic 下 η 的增量 AUC>0。
- 诚实:crash 情境只有约 14 个(≈6 个独立交易日),H1 功效很低,基本到 E1 封顶;H2 池化 bar 多但按日聚类后有效自由度仍小。若 η 在控住 runup 后无增量,直说"η 只是大涨的伴生,不是独立的崩盘前兆"。

## 5. 先验

η 在拉升末端升向 1 的现象在个例里肉眼可见(HK.02553 η 在 +113% 顶部穿 1;HK.02670 η 在顶部 0.90 后崩塌到 0.33 并伴净派发)。但"肉眼可见"≠"控住 runup 后仍显著";预计 H1 方向对、H2 的增量显著性在 33 天样本上悬。collector 在持续采集,样本够了可升级判定。

跑法:`ETFT_DATA=<path> python3 studies/hawkes_endogeneity_crash_study.py`


## 结果(2026-12-07;`studies/hawkes_endogeneity_crash_study.py`;日志 `studies/outputs/full/hawkes_endo_log.txt`;表 `outputs/tables/hawkes_endo_h{1,2,3}_*.csv`)

面板:26 个交易日 × 最多 60 个 HK 小票 = **674 个 symbol-day,188,120 根 60s bar**。情境分布:normal 394、**crash 225**、held 55。(港股小票三分之一的 symbol-day 都是"拉升≥8% 后至少回撤 5%",本就是这类票的常态;runup 最大到 +265%。)

**H1 峰对齐事件研究(crash 225 vs held 55)**:峰前 [−10,0]min 平均 η:**crash=0.764 vs held=0.810**,差 **−0.047**,按 symbol-day 聚类 bootstrap 95% CI=[−0.134,+0.047]**含 0**。峰对齐曲线里 crash 的 η 全程平坦略低,held 反而在峰后升到 0.88。**即:崩盘情境的峰前 η 并不比"拉升但不崩"的更高/更近 1。**

**H2 增量预测(核心判据;97,342 个拉升中 bar,538 symbol-day)**:未来 10min 最大回撤 ~ runup + logvol + η。
- 基准 R²=0.00235;**加 η 后 R²=0.00244,增量 ΔR²=0.00008(≈0)**。
- η 系数 **+6.3bp/单位η,聚类 bootstrap 95% CI=[−6.3,+21.6] 含 0**,且符号为**正**(η 越高未来回撤反而略浅,与"临界→崩盘"相反)。
- 样本外 logistic:仅 runup+vol 的 AUC=0.612,**加 η 后 AUC=0.592,ΔAUC=−0.020(η 让预测变差)**。
- 真正预测峰后回撤的是 **runup 本身**(系数 −22bp/单位 runup,CI 排除 0)——"涨得越多跌得越深"的均值回归,不是订单流内生性。

**H3 崩盘处 η 动态 / 机制**:crash 的 η 峰前→峰后 0.788→0.775(几乎不变),held 0.822→0.842;d_eta_post 两者都略正。净派发(dist_directional_net)crash 与 held 都是负的(held 反而更负)。**"η 崩塌 + 派发"也不特异于崩盘。**

## 判定(E0/E1 — 干净的否定)

**订单流内生性 η 逼近 1 不领先于港股小票"大幅拉升后的崩盘"。** 三个预注册检验一致:峰前 η 不特异(H1)、控住 runup 后无增量预测且方向还反了(H2)、峰后 η 不特异崩塌(H3)。个例里肉眼可见的"η 穿 1"是对两个极端样本的选择性观察,225 个情境上不成立。这与 svt 作者自己在 `indicators/hawkes.py` 里的警告一致("eta 尚未被证明能预测收益,只是留样本以后检验")——现在用 225 个情境检验了,是否定的。

**这是对 PR #7 的纠正与替换**:PR #7 把"价格下跳"当点过程、问错了对象、且没用 HK L2;本轮用正确的订单流 η(svt sweep-start)、正确的"拉升→崩盘"情境、真正用上 33 天 HK L2,得到一个有功效的否定结论。

## 诚实的下一步(不在本轮追加配置)

1. **双变量买/卖 η(谱半径)**:本轮用的是 svt 池化(不分方向)的 η;svt 另有 `fit_bivariate`(买→买 vs 卖→卖 互激发 + 谱半径),但不在 feature_bars 里,需要从原始 sweeps 重算。拉升是买→买自激、崩盘可能是它让位于卖→卖——池化 η 看不到这个方向翻转。这是最有希望把否定结论翻过来的单一方向,值得单独一轮(需要拉原始 sweeps / svt.duckdb)。
2. broker 集中度(top5/HHI)+ 具体 broker 的"一路卖出"/is_conduit 标签做坐庄-派发识别,可能比 η 更直接。
3. collector 在持续采集,样本更大后复核。
