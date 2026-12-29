# ThetaData Value：v5 0DTE 历史回测接入计划

## 可行性结论
**可行，且已完成第一阶段。** [ThetaData官方订阅说明](https://http-docs.thetadata.us/Articles/Getting-Started/Subscriptions.html)写明 Options Value 提供2020-01-01起的options 1-minute历史、historical Quote/Trade/Trade Quote和1个server thread。它覆盖本项目2021起的v5 OOS，适合分钟级v5 entry/exit回放。

Value不适合秒级期权stop mark、超短执行、队列或微观盘口。若未来有新期权候选通过分钟历史检验，再升级Theta Standard或Databento/Cboe OPRA。

## 已完成验收与下载
- Python 3.12 Theta client经API key认证；key未写入repo/脚本/输出。
- 2026-12-24和2021-12-17各成功返回QQQ 0DTE 1分钟NBBO。
- 根据v5 phase-0 manifest下载368个有QQQ 0DTE的交易日、404个v5 trades、约5.3m quotes，缓存48MB Parquet于`$ETFT_DATA/raw/thetadata/QQQ0DTE/`。
- QQQ并非历史全程每日到期：2021-05前周五，之后逐步增加周一/周三，2022-11-16后才每日。manifest按真实到期日过滤。
- Theta minute timestamps与2026-10-30 optrec 10秒quote抽样交叉检查，价格量级/时间一致；不要求逐笔一致。

## 历史回测结果
完整结果见 `REPORT_THETADATA_VALUE_0DTE.md`、`REPORT_0DTE_SURFACE_PATH_MIXTURE.md`、`REPORT_PUBLIC_ORB_0DTE.md` 和 `REPORT_V5_BREAKOUT_PUBLIC_OPTION_OVERLAY.md`。把公开的信用价差和 ATM +100/−50 接到 v5 噪声带突破后，信用价差仍然每年为负；ATM 的 test 美元期望为正，但 dev 为负，完整组合 Sharpe 从 2.696 降到 1.516。

## 若未来重启期权线
无套利单期限切面可保留为定价基础设施。physical模型只能等新增forward事件，或先登记完整嵌套校准的MC3；当前样本禁止调整class weight、jump阈值、特征、delta、stop或vertical追结果。
