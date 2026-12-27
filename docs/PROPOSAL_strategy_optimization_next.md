# PROPOSAL — v5 全策略下一轮优化（只做尚未耗尽的方向）

状态：预注册。基线统一为 **corrected/PIT v5**：`pit_cap=True`，15:40 主动退出补半价差；所有候选必须报告完整组合 Sharpe/MDD/成本。

## 全策略审计结论
已耗尽：更多日频 PPP 因子、更准 RV/HAR sizing、GEX 日标量、价格技术指标、止盈网格、复杂 PPP/NN/RAVEN、历史 Sharpe 优化 ρ。继续堆这些只增加过拟合。

尚未耗尽，按优先级：
1. **真实执行**：v5 典型 TQQQ 单约 7–10k 股，静态成本假设只在约 2k 内可靠；测试 child-order 补单与漂移权衡（`PROPOSAL_dynamic_execution.md`）。
2. **简化 v5 challenger**：当前 `s3` volume-adjusted entry band 和 `dur_rate` 都无独立证据。只测试一个冻结组合：paper mean14 band + CLEAN linear PPP，其他 v5 组件不变；不跑 2×2 网格。
3. **真实 0DTE convex execution**：真实 ask→bid 报价，不再用 VIX1D 代理（`PROPOSAL_0dte_breakout_overlay.md`）。
4. **事件级 true flow**：待累计 ≥150 新 session 后，把 aggressor/OFI/depth 放进冻结的 duration entry filter；现有 14–25 日只能做机制。
5. **无日历共同跳跃**：QQQ–TLT 同向/反向 gate，保持 FOMC 独立；低优先。

## 简化 challenger 冻结规则
- B：现行 v4 Sleeve（s3 入场带 + CLEAN+dur_rate linear PPP）→ corrected/PIT v5。
- C：paper mean14 入场带（无 s3）+ CLEAN linear PPP（无 dur_rate）→ 同一 corrected/PIT v5。
- 保留 FOMC≥14:30、FFA-P skip、CPI overlay、band/tail stop、15:40、ρ=1.5、core band/cap/risk match。
- 判据：C 相对 B 的 OOS 2021–26 ΔSharpe≥0，95% CI 含 0 且下界≥−0.05，视为“复杂组件无必要”的证据；正式替换仍需 forward 252 日。若 ΔSharpe≥0.15、CI 下界>0、dev/test 同号，则历史候选通过。
