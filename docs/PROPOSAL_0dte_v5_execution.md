# PROPOSAL — 保留完整 v5 信号，仅把 TQQQ 执行换成 QQQ 0DTE

状态：**预注册（纠正前一轮落点）**。脚本 `studies/option_v5_signal_study.py`。

前一轮 `PROPOSAL_0dte_breakout_overlay.md` 混入了 CrackingMarkets 自己的“首次 paper-band breakout”，不能回答“我们的策略能否使用期权”。该轮结果只保留为外部机制复现，不作为本项目策略结论。

## 唯一研究问题
保持当前 v5 Sleeve 的 edge 来源完全不变：
- 原始 14 日同分钟 noise area；
- 入场时乘 `s3 = clip(sqrt((cRV/S_RV)/(cV/S_V)),1,2)`；
- 周一排除、FFA-P 最低20%跳过、FOMC日只在14:30后；
- phase-0（对应单一实盘执行相位）、band+tail stop、tail_k=0.5、15:40退出；
- sigma14 vol target。PPP 和 v5 `cρf` 只改变资金规模，不改变方向/入退场。

只改变执行载体：v5 每笔 TQQQ entry/exit 同时映射到 QQQ 0DTE call/put 可成交报价。

## 数据限制与重建
期权报价从2026-10-19开始，而完整历史1分钟文件暂止于2026-10-02；同期 OpenD 当前不可用。使用 optrec 10秒 QQQ underlying bid/ask/累计量重建分钟 OHLCV，并以10月2日前最后20个完整日初始化 rolling profile。之后只用已过去的 optrec 日更新。由于录制日中间有缺失交易日，`s3/noise profile` 是接近实盘而非逐位复现；报告 signal 对 profile 扰动的敏感性，不能称为完全 live replay。

FFA-P 使用已更新至2026-12-24的 Yahoo daily high/low，严格按现行 `ffa_paper + 504日roll_rank` 重算，因此 skip 是真实因果口径。

## 固定执行比较
1. **EXACT**：每个 v5 entry 买对应 call/put；每个 v5 stop/reversal/15:40 exit 同步卖出，检验纯执行替换。
2. **NOSTOP**：只用当天首个 v5 entry 的方向，期权不跟随价格止损，持有至15:30；检验有限损失/convexity 是否能修复“先止损后趋势”。
3. 合约：ITM |delta|≈0.70、ATM≈0.50、OTM≈0.30；ask买、bid卖；相对价差≤25%。此前 `$0.65/张/边` 只是占位，Moomoo账户地区/真实fee confirmation未确认，故不作为净edge结论；见 `docs/MOOMOO_COST_CALIBRATION.md`。权利金基础风险预算采用 v5 的 tail-risk 刻度：`0.5σ × e_vt ≈ 1%`，在 $500k CAPITAL_BASE 下为 **$5,000/笔**；PPP 与 `cρf` 只作同比例缩放。收益同时除以实际投入权利金，并与同一 v5 trade 的1%风险归一化现货/TQQQ收益比较。

主判据仍是 pilot：当前约32日期，不足证明edge。只有至少200笔、ask→bid后均值CI下界>0、三结构校正显著，才可进入v5长期候选。NOSTOP若优于EXACT，只能说明期权改变exit payoff，不能归因于新方向alpha。
