# PROPOSAL — v5 TQQQ 大单的确定性 child-order 执行

状态：**预注册**。脚本 `studies/hf_dynamic_execution.py`。

## 适用范围修正（2026-12）

用户确认当前资金量小，单笔 TQQQ 量远低于十档深度与2k child阈值。因而本研究的2k/1秒结果仅是**未来容量/大资金 playbook**，不作为当前实盘或shadow候选；小资金应保持一次性、可成交limit执行，以避免无意义的1秒延迟和额外订单复杂度。历史 `v5_execution_impact.py` 的Sharpe映射也使用了通用 `$0.0045/股` 佣金假设，未按账户地区的Moomoo固定最低收费/平台费校准，不能作为当前净收益结论。

## 原动机
v5 的典型 TQQQ 订单约 7–10k 股，而既有 `hf_exec_cost.py` 只做单个静态盘口的一次性 walk；它显示 2k 股以下现有 $0.005/股半价差假设较可靠，较大单会吃多档。尚未检验的是真实盘口随时间补单后，把母单拆成 ≤2k 股 child orders 能否降低 implementation shortfall。

## 数据/规则
- TQQQ 十档盘口 mdrec；完整 RTH 日。时点 10:00、10:30、12:00、14:00、15:40；买卖两侧；Q∈{5k,10k,20k}。
- 基线：决策后首个盘口一次性吃十档。
- S1：2k/child，每 10 秒；S2：1k/child，每 10 秒；S3：2k/child，每 20 秒。最长 120 秒；未完成量在 deadline 对十档 sweep。全部为 marketable limit 的可成交上界，不假设排队优先。
- implementation shortfall 相对决策时 mid，包含价差、深度和执行期间价格漂移。未填满的订单单独报告，不能从主统计中静默删除。

## 判据
在 10k（最接近当前 v5 中位）上，至少一种冻结 schedule 的买卖合并 IS 中位数和均值都低于一次性执行；按日 paired block/bootstrap 95% CI 上界<0；P95 不恶化超过 $0.002/股；完整成交率≥99%。通过后才进入 shadow execution，历史盘口结果不直接改 live。
