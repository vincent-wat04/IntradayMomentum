# Moomoo 成本校准：v5与0DTE研究的前置条件

当前研究中 `(half_spread=$0.005/share, commission=$0.0045/share)` 是历史通用假设，**不是**账户实际Moomoo费用。模拟盘不模拟bid/ask，也不能可靠给出 `order_fee_query`；见 live repo 的 `src/measure_cost.py`。任何净Sharpe、0DTE结构比较和规模上限在账户费率确认前只能视作毛/近似结果。

## 已知官方费率（需按账户地区选择）

### Moomoo Financial Inc. 美国居民
[官方费率表](https://www.moomoo.com/us/support/topic4_66)（页面更新 2026-10-01）：
- US ETF/stock：commission $0，platform $0（促销期间）；NMS CAT $0.000003/股；卖出另收 SEC transaction fee（按成交额，最小$0.01）。
- ETF option：commission/contract/platform $0；ORF $0.0122/张、OCC $0.025/张、CAT $0.0003/张；卖出另有SEC fee。
- 若被上游归为 non-retail，ETF为$0.0049/股（最小$0.99/order），option为$0.65/张（最小$1.99/order）。

### Moomoo Financial Inc. 非美国居民
[官方费率表](https://www.moomoo.com/us/support/topic4_65?lang=en-us)（页面更新 2026-10-01）：
- US ETF/stock：$0.0049/股 commission（最小$0.99/order）+ $0.005/股 fixed platform（最小$1/order）+ $0.003/股 settlement + CAT/卖出SEC等。
- US ETF option：$0.65/张 commission（最小$1.99/order）+ $0.65/张 contract fee + $0.30/张 platform + ORF/OCC/CAT/卖出SEC等。

费率会变；trade confirmation是唯一最终口径。账户地区、费率方案、是否被归为non-retail尚未在研究环境确认，因此不可假定任何一张表就是本账户实际成本。

## 对现有研究的影响
- 若账户是美国居民普通retail，现有 `$0.0045/股` 可能高估ETF经纪佣金，但仍未替代真实bid/ask和卖出SEC费。
- 若账户是非美国居民，现有模型把 `$0.0045/股` 当总佣金，会漏掉platform/settlement/最低收费；在市场半价差另算$0.005时，单边总成本会被低估约$0.0084/股（未含CAT/SEC）。
- 0DTE研究此前用$0.65/张/边，仅可能接近某些commission项；对非美国账户会明显低估总contract/platform/regulatory费用。

## 校准步骤（不自动下真实订单）
1. 用户确认账户地区与Moomoo app显示的US ETF/option费率计划。
2. 导入至少20笔真实成交的trade confirmation / `order_fee_query` 导出（可脱敏），读取每笔：qty、price、side、commission、platform、settlement、ORF、OCC、CAT、SEC。
3. 以side、notional和contracts拟合准确费率函数，保留订单最低收费。
4. 对现有TQQQ Sleeve和0DTE structure重新记账。对于小账户，固定最低收费必须按实际每单扣，不能平均化为每股。
5. 再决定任何净Sharpe或期权overlay是否成立。
