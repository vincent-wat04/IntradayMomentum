# ThetaData Value：v5 0DTE 历史回测接入计划

## 可行性结论
**可行，适合第一阶段。** [ThetaData官方订阅说明](https://http-docs.thetadata.us/Articles/Getting-Started/Subscriptions.html)写明 Options Value 提供：
- 2020-01-01起的历史 options 1-minute 数据；
- historical Quote、Trade、Trade Quote接口；
- real-time options访问；
- 1个server thread。

这覆盖本项目2021起的v5 OOS。v5 signal/entry/exit主要在分钟bar时点，因而1分钟NBBO足以做第一版**真实可成交报价**回测、surface/vertical natural-price研究和结构筛选。

Value不适合：秒级期权stop mark、超短时执行、订单队列或精确盘口优化。若Value历史结果通过，再升级Theta Standard（tick level、2016起、2 threads）或Databento/Cboe OPRA。

## 安装后先做的5分钟验收
Theta Terminal必须运行。不要先拉全历史。

1. 请求一个近期QQQ 0DTE合约、一日、`interval=1m`，确认时间、bid、ask、size字段。
2. 请求一个2021年已到期QQQ 0DTE合约，确认Value真的能返回历史而不是EOD。
3. 对同一天请求 `expiration=当天`、`strike_range=5`、`right=both`，确认bulk quote能拿整条附近chain。
4. 对一个v5 event时刻核对：quote timestamp不得晚于decision/fill timestamp；买按ask，卖按bid。
5. 导出响应和Terminal显示的tier，不保存账号/密码到仓库。

官方Quote接口参数见 [Option History Quote](https://thetadata.net/docs/operations/option_history_quote.html)：可指定expiration、strike、right、start/end time、interval（Value只能使用1m及更粗）、`max_dte`和`strike_range`。

## 最小历史请求，不下载全OPRA
先由本项目分钟数据生成2021–2026所有phase-0 corrected v5 trade manifest：

`date, entry_time, exit_time, side, underlying_price, v5 k_side,c,rho,f, sigma14`

对每个有trade的日期，按当天expiration、09:55–15:55 ET、QQQ、0DTE、spot±10 strikes（或`strike_range=10`）请求1分钟quote。

- 预计是数百个日期而不是全部交易日；
- 一天一到期日顺序请求，符合Value的1线程限制；
- 原始响应压缩缓存于 `$ETFT_DATA/raw/thetadata/QQQ0DTE/<date>/`；
- 解析后的标准表写Parquet：`timestamp, expiry, strike, right, bid, ask, bid_size, ask_size, underlying_bid/ask`；
- 缓存manifest/MD5，任何重跑不再打API。

## v5结构研究顺序
1. **直接历史quote replay**：ITM70 EXACT、OTM30 NOSTOP（只在cheap filter通过后）、60/25 debit vertical；每腿natural price。
2. **条件分布/P vs market price**：walk-forward HAR/jump/经验路径resampling；不是直接拿forecast vol和供应商IV比较。
3. **结果判据**：至少300 paired v5 trades；month-block bootstrap；三结构校正；相对同signal TQQQ CI下界>0；完整corrected/PIT v5 ΔSharpe≥0.15；再60笔forward shadow。

完整模型见 `docs/PROPOSAL_0dte_conditional_pricing.md`。
