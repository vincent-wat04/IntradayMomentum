# REPORT — 当前v5在Moomoo非美账户与IBKR fixed下的成本情景

`studies/v5_broker_cost_grid.py` 用phase-0 current v5 fills重算broker费用；市场半价差仍沿用历史研究的$0.005/股。此报告不是账单核对，参数见 `MOOMOO_COST_CALIBRATION.md`。

## 方法
- 当前v5 return已含 `$0.0045/share` 通用broker commission。
- 对每笔phase-0 TQQQ entry/exit，用实际 `k_side × cρf` 及 $5k–$500k资本比例缩放shares；将旧$0.0045/sh替换为：
  - Moomoo non-US：commission/platform/settlement/CAT/卖出SEC/最低收费；
  - IBKR US fixed：$0.005/sh、最低$1、卖出transaction fee。
- FFA skip、PPP、PIT cap、v5风险匹配不变。

## 结果

| 资本 | Moomoo non-US SR | IBKR fixed SR | Moomoo年费bp | IBKR年费bp |
|---:|---:|---:|---:|---:|
| 5k | 1.802 | 2.026 | 908 | 416 |
| 10k | 1.958 | 2.104 | 569 | 246 |
| 25k | 2.012 | 2.131 | 451 | 187 |
| 50k | 2.019 | 2.135 | 436 | 180 |
| 100k | 2.021 | 2.136 | 433 | 178 |
| 500k | 2.021 | 2.136 | 432 | 178 |

当前研究通用成本下SR约2.151。故：
- 非美Moomoo实际schedule会比通用假设多扣约0.13 SR（大账户），小资金因minimum更严重；
- IBKR fixed在TQQQ ETF成本上接近旧通用假设，显著优于Moomoo non-US；
- 结果未含IBKR/Moomoo实际rebate、tiered方案、账户税务或真实fill spread，迁移前须按20日shadow和statement再验证。

小账户结论：不拆单。拆单只会增加per-order minimum。IBKR潜在优势不是高频性能，而是更低的ETF/期权费用结构和更透明的API数据接口。
