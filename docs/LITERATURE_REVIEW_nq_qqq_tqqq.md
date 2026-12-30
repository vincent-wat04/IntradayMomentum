# LITERATURE REVIEW — NQ–QQQ–TQQQ market-state PPP research

本文只提炼研究设计约束，不把文献结论直接当作本策略 alpha。内容均为转述。

## Parametric Portfolio Policy

[Brandt, Santa-Clara & Valkanov (2009)](https://academic.oup.com/rfs/article/22/9/3411/1572695) 的 PPP 思路是直接把 characteristics 映射为 portfolio weights，并以投资者效用而非中间预测准确率估计参数。这支持本项目的既有 long/short 双腿政策：新 state 只有在保持当前训练缩放、regularization、walk-forward 和组合效用目标下，对 `k_long,k_short` 有经济增量时才有意义。

它不支持把 NQ 的短时预测直接变成新日内 directional trade。NQ feature 的正确落点是 10:00 的日级 PPP state，且要保持两条 TQQQ Sleeve 腿分开。

## Common efficient price、price discovery 与 error correction

[Hasbrouck (1995)](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.1995.tb04054.x) 将多市场同一经济标的的价格视为共同有效价格的 noisy observations，并以 information share 描述各市场对共同价格创新的贡献。[Hasbrouck (2001)](https://papers.ssrn.com/sol3/papers.cfm?abstractid=252304) 将这个问题用于美国指数市场的日内价格形成。

对 NQ 与 QQQ，这给出三类可检验、但尚未实现的 state：

- fair-value / cointegration residual；
- error-correction speed；
- NQ innovation contribution conditional on time of day、volatility、spread、roll regime。

这些不是“哪一个资产上涨”的预测，而是共同价格形成与短时偏离是否说明未来 Sleeve 风险不同。

## Lead-lag 与异步交易

[Huth & Abergel (2014)](https://www.sciencedirect.com/science/article/pii/S0927539814000048) 强调高频 lead-lag 受异步成交、sampling 和相关结构影响。对本项目的约束是：不能把 collector receive timestamp 当 exchange timestamp，不能以简单 minute cross-correlation 宣称 NQ lead QQQ，也不能将不同流动性或杠杆产品的 event count 直接比较。

PR #8 已显示 QQQ→TQQQ event lead 不等于可交易 alpha。NQ→QQQ 必须采用新的 contract-aware、timestamp-synchronized conditional design，且先处理共同因子与交易成本。

## Frequency connectedness 与波动传导

[Baruník & Křehlík (2018)](https://doi.org/10.1093/jjfinec/nby001) 将 connectedness 分解到不同频率，提醒“短周期传导”与“低频共同风险”不能混为一个因子。NQ–QQQ volatility state 应先从 realized covariance、band-limited covariance、frequency connectedness 的机制表开始，而不是选择最赚钱频率。

## Realized volatility、signed semivariance

[Corsi (2009)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1365738) 的 HAR-RV 提供跨 horizon 已实现波动动态的低维基准。[Patton & Sheppard (2015)](https://public.econ.duke.edu/~ap172/Patton_Sheppard_REStat_2015.pdf) 区分 good/bad volatility，支持把上/下行 semivariance 分开描述。现有 PR #12 已测试 QQQ/TQQQ 的 realized-volatility / downside-variation family 并失败；NQ formulation 只有在测量的是**跨市场 transmission**而非换一个自身波动代理时才是新问题。

## Order flow、深度和流动性补充

[Cont, Kukanov & Stoikov (2014)](https://arxiv.org/abs/1011.6402) 说明短时价格变化与 order-flow imbalance 的关系比单纯 trade volume 更稳定，且影响受深度调节。这是未来 NQ 订单簿研究必须收集 bid/ask size、depth、cancel/add 与 replenishment 的原因。

OHLCV signed-volume proxy、单窗口 spectral coherence 都不能替代真实 aggressor flow / order-book events。

## 机器学习的角色

[Gu, Kelly & Xiu (2020)](https://www.nber.org/papers/w25398) 的核心启示不是“使用复杂模型”，而是 predictors、validation 与 economic objective 的严格分离。结合本仓库既有结果，第一阶段只允许低维线性/parametric PPP；不引入 LightGBM、LSTM、Transformer 或大规模候选搜索。

## 2026 NQ–QQQ working paper

用户提供的 *The One-Minute Edge: Do Nasdaq Futures Lead QQQ?*（[SSRN 7217599](https://papers.ssrn.com/sol3/Delivery.cfm?abstractid=7217599)）只作为 hypothesis-generating reference。其报告的小增量 R² 和近期 lag 敏感性意味着：即使存在 NQ lead，也可能对 PPP economic utility 没有可识别价值。不得把它当 established alpha 或跳过 data / execution audit。

## 研究含义

NQ–QQQ–TQQQ 项目的优先顺序应为：

1. futures contract、roll、session、timestamp data audit；
2. common-price / tracking / volatility-transmission mechanism；
3. 与已有 CLEAN PPP 的正交性和长期聚合；
4. 只有通过机制和统计门后，才以一个冻结的 cross-market feature 加入 linear PPP；
5. 最后才做 corrected/PIT v5 economic utility 比较。

这套顺序避免把可能存在的微弱 NQ price discovery，误写为已经可交易的 TQQQ alpha。