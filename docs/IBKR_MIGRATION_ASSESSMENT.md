# IBKR迁移评估：v5实时数据、费用与验证计划

## 结论
**IBKR可以等价运行v5，但不应先迁移、再验证。** 先做双数据源shadow；若信号一致、费用优势成立，再迁移执行。

## 实时数据是否够用
v5的最小数据需求是：QQQ 1分钟OHLCV，开盘前的前收/日线，实时bid/ask用于下单；不是完整十档book。

IBKR API可满足：
- [`reqRealTimeBars`](https://interactivebrokers.github.io/tws-api/realtime_bars.html) 提供5秒OHLC、trade volume、WAP和trade count；聚合12根就是现有1分钟bar。注意官方说明US stock volume有 **100倍 multiplier**，适配器必须除以100。
- [`reqHistoricalData`](https://interactivebrokers.github.io/tws-api/historical_bars.html) 提供1分钟历史/`keepUpToDate`更新。IBKR明确说明历史feed会过滤部分远离NBBO的trade，故不能指望其volume与moomoo逐位相同；应维护本地实时5秒累计cache，而不是每日重拉历史来重建profile。
- `reqMktData`提供L1 bid/ask；[IBKR官方说明](https://www.interactivebrokers.com/support/faq/content/get-real-time-data-us-1491290694)表明API一般需要Level-1实时订阅。
- 期权研究/交易需要OPRA。IBKR说明OPRA非专业用户为$1.50/月、月佣金超过$20可豁免，见[官方FAQ](https://www.interactivebrokers.com/support/faq/content/market-data-package-need-see-35797042)。
- 美国股票流式L1需要相应subscription；[US Equity and Options Add-On Streaming Bundle](https://www.interactivebrokers.com/docs/market-data/popular-market-data-subscriptions)包含OPRA但需要基础US securities bundle。订阅名称、地域资格和实际价格以开户界面为准。

### 不能默认“逐位等价”的原因
- Moomoo历史1分钟K线与IBKR历史bar的trade过滤、汇总和时区可能不同；
- IBKR historical API也有pacing/line限制；
- 不可把IBKR历史volume与现有s3 seasonality混用。

### 迁移验收（连续20个交易日，零真实下单）
两源并行记录：
1. 5秒IBKR TRADES聚成minute，保存原始/除100后的volume；
2. 同时保存Moomoo分钟bar；
3. 每个check比较 `open,close,cumulative volume,sigma profile,s3,FFA skip,signal side,target shares`；
4. 主验收是**信号和订单方向/规模一致**，不是bar逐位相等；
5. 任意day出现信号不一致或缺bar，fail closed，记录原因；
6. 20日后再paper-trade IBKR order path、记录真实quote/commission，再考虑迁移。

## 成本对比：非美国居民Moomoo vs IBKR fixed
本项目当前账户按非美国居民Moomoo费率计算。官方表（2026-10-01）：
- [Moomoo non-US](https://www.moomoo.com/us/support/topic4_65?lang=en-us)：ETF `$0.0049/share` commission（min $0.99）+ `$0.005/share` platform（min $1）+ `$0.003/share` settlement + CAT + 卖出SEC。
- [IBKR US fixed](https://www.interactivebrokers.com/support/faq/content/much-charge-us-stocks-28238472)：`$0.005/share`、min $1，加外部卖出transaction fees。固定价包含IB commission/exchange/多数regulatory，卖出transaction fee外收；实际statement为准。

以phase-0 corrected/PIT v5 fills重记账；维持既有$0.005/share market half-spread，只将历史通用 `$0.0045/share` broker commission替换。不是实际账户statement，故为情景分析。

| 资本基数 | Moomoo non-US OOS SR | IBKR fixed OOS SR | Moomoo年化broker费 | IBKR年化broker费 |
|---:|---:|---:|---:|---:|
| $5k | 1.802 | 2.026 | 908bp | 416bp |
| $10k | 1.958 | 2.104 | 569bp | 246bp |
| $25k | 2.012 | 2.131 | 451bp | 187bp |
| $50k | 2.019 | 2.135 | 436bp | 180bp |
| $100k | 2.021 | 2.136 | 433bp | 178bp |
| $500k | 2.021 | 2.136 | 432bp | 178bp |

当前通用成本基线OOS SR约2.151；非美Moomoo场景比它低约0.13SR（大账户），IBKR fixed仅低约0.015SR。小账户Moomoo的order minimum使问题更大。

这解释了为什么：
- 当前小资金不该拆单；每增加一张订单都会触发最低收费；
- **IBKR在ETF执行成本上明显更优**，即使其bar不与Moomoo逐位一致；
- IBKR options起始$0.65/contract加exchange/regulatory/clearing fees，通常仍低于非美Moomoo的 `$0.65 commission + $0.65 contract + $0.30 platform` 加监管费。但combo每条腿均需计费，需用真实statement再校准。

## 决策
建议：先开IBKR paper + 必要实时数据订阅，做20日双源shadow，不迁移资金。若数据/信号一致、paper fills和statement证明成本模型成立，再迁移。ThetaData负责**历史期权研究**；IBKR负责未来实时数据与实际执行，两者不是替代关系。
