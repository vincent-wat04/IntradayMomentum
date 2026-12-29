# PROPOSAL — v5条件分布、相对定价与0DTE结构选择

状态：**设计冻结前的文献/方法草案**。在取得历史OPRA前不运行收益筛选。网页与论文内容均为转述。

## 1. 纠正目标
v5负责产生方向、entry/exit与风险预算；期权模型只回答：
1. 当前可成交期权相对 v5 条件下的真实路径分布是否便宜？
2. 若便宜，单期权还是有限风险combo能更有效地承载这份edge？
3. 预算如何保持与原TQQQ tail-risk和PPP一致？

不能再用“方向对就买固定delta”作为完整策略，也不能用供应商IV直接当公平价格。

## 2. 物理概率分布 P 的建模
对历史每个phase-0 v5 entry，保存完整QQQ路径至15:50以及状态：
- side、entry time、noise-band距离、s3、FFA-P rank；
- sigma14、HAR/剩余RV预测、首30分钟RV/位移、VIX/VXN/VIX9D；
- CLEAN+dur_rate特征、PPP `k_side`；
- FOMC/CPI/NFP、gap、jump/BV、星期。

### 路径Monte Carlo
1. 用严格walk-forward模型预测剩余连续方差和jump概率；HAR-RV参考 [Corsi](https://academic.oup.com/jfec/article-abstract/7/2/174/856522)，jump/连续分解参考 [Barndorff-Nielsen–Shephard](https://academic.oup.com/jfec/article-abstract/2/1/1/960705)。
2. 从训练期相同entry-time、方向、vol regime的历史标准化路径残差做block resampling，保留厚尾、skew、路径回撤和分钟季节性；不用纯高斯终值。
3. continuous/jump mixture单独抽样；jump日和事件日概率由训练期估计。Bates型随机波动+jump只作压力情景，不用小样本强行拟合全部参数；参见 [Bates相关研究](https://www.nber.org/papers/w29554)。
4. PPP `k_side`不是隐含波动，而是已有特征对条件策略效用的汇总：用于预算缩放和条件分层；不能直接塞进Black-Scholes当sigma。
5. 用PIT/CRPS、terminal quantile coverage、MFE/MAE coverage验证分布；先通过分布校准，再看期权P&L。

## 3. 相对便宜的定义
对每个候选结构，用真实entry natural price（买腿ask、卖腿bid）和手续费：

`edge = E_P[path-dependent payoff] / executable_debit - 1`

同时报告模型/参数bootstrap后的edge下界。只有edge下界>0且超过成本+模型误差buffer才交易。ATM straddle只用于提取市场implied hurdle；不能因为forecast vol>历史vol就买。

- EXACT早退结构：需模拟entry后期权mark，必须拟合当日surface与IV dynamics；在没有历史surface前只用真实quote replay，不靠Black-Scholes假造exit。
- OTM NOSTOP：最适合直接Monte Carlo。持有至15:50、按接近expiry的intrinsic/NBBO退出；预测对象是terminal/path payoff，避免早退mark模型。
- 每个snapshot自行从bid/ask反推IV并拟合无静态套利的strike smile（SVI/shape-constrained spline）；供应商IV/Greeks只作核对。

## 4. 固定结构族
只保留三个主结构，避免结构动物园：
1. **ITM70 EXACT**：当前正向pilot的低偏度基准，严格跟随v5 exit。
2. **OTM30 NOSTOP + cheap filter**：仅OTM取消stop；只有Monte Carlo edge下界通过才买。它承担稀有大位移convexity，不无条件每天买。
3. **Debit vertical 60/25**：方向腿买约0.60 delta、卖同方向约0.25 delta；最大亏损为debit，降低theta/premium但封顶收益。用natural debit与两腿真实NBBO。

不把straddle/strangle作为主策略（方向信息浪费且无条件买方有负VRP）；不做裸risk reversal或ratio spread（卖出相反/尾部风险与v5风险约束冲突）。Vilkov公开代码的[成本更正](https://github.com/vilkovgr/0dte-strategies/blob/main/KNOWN-ISSUES.md)显示修正bid-ask单位后，原本报告的所有正净Sharpe消失，conditional put-ratio从+0.93变−0.75；多腿成本必须按每腿natural price处理。

## 5. 与v5一致的sizing
基础权利金风险：

`B_t = CAPITAL × 1% × k_side,t × c_t × rho × f_t`

同时加delta-notional上限，避免便宜OTM买入过多gamma：

`N × 100 × |delta| × S <= 原TQQQ Sleeve对应的QQQ等效名义`

最终张数取premium budget与delta cap的较小值。vertical按最大debit计风险。组合层比较必须把未使用预算留现金，而不是强行加满。

## 6. 数据阶段
### 现有32日optrec能做
- 自算IV/smile的可行性、quote freshness、spread/size、natural combo debit；
- v5 signal到期权的同步和contract selection；
- Monte Carlo输出的方向/排序sanity check；
- 不能证明收益edge。

### 历史数据要求
优先级：
1. [Databento OPRA](https://databento.com/options)：全美期权consolidated last sale/NBBO，可按symbol/时间按量购买；先请求 **QQQ、仅0DTE、v5事件附近、2021–2026、CBBO-1m/1s** 的cost estimate。
2. [Cboe DataShop Option Quote Intervals](https://datashop.cboe.com/option-quote-intervals)：2012至今，1分钟/custom N-minute NBBO+size，ETF默认含underlying，optional IV/Greeks。完整SPY/QQQ文件很大，需询问能否只购QQQ/0DTE/目标时段。
3. [ThetaData](https://thetadata.net/options-data)：可按expiration/contract查询历史quote/trade/Greeks，适合先做低成本原型；购买前确认个人plan的intraday history深度和NBBO定义。
4. OptionMetrics日频不适合分钟entry/exit；Massive/Polygon若只有aggregate而无历史NBBO，不作为主数据。

## 7. 验证
- 至少300个paired v5 trades；时间序列walk-forward，month-block bootstrap。
- 首先比较预测分布对终值/路径的校准；然后比较三结构真实natural-price P&L。
- 结构族三项做Romano–Wolf/Holm校正；主判据：相对同信号TQQQ配对P&L CI下界>0、完整corrected/PIT v5 ΔSharpe≥0.15、dev/test同号、利润不由top5%完全主导。
- 历史通过后仍需≥60笔forward shadow；初始只使用目标风险预算的10%。
