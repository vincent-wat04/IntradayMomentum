# PROPOSAL — 高频已实现波动因子改进 sizing 的波动预测(任务1)

状态:**预注册**。脚本 `studies/hf_vol_forecast_study.py`,库 `quantkit/stats/realized_vol.py`。

## 动机
部署 v5 的 Sleeve 仓位 `e_vt = min(4, 0.02/σ14)`,σ14 = 14 日日频 close-to-close 标准差——每天 1 个观测、含跳价、对称。已实现波动文献(Andersen-Bollerslev-Diebold;Corsi HAR;Barndorff-Nielsen bipower/semivariance;Patton-Sheppard)表明盘中已实现波动对次日波动的预测远好于此。QQQ 分钟 bar 有多年数据,可严格样本外验证。

## 方法(冻结)
- `quantkit/stats/realized_vol.py`:从 1 分钟 bar(5 分钟子采样)算每日 RV、BV(抗跳连续部分)、JV(跳价)、RSV±(上/下行半方差)。
- 目标:预测次日 RV_{t+1}。预测器:部署基线 σ14(c2c,标定到 RV 尺度)、MA14-RV、RW;HAR-RV、HAR-RV-J(+跳价)、HAR-SV(+半方差)。
- 样本外 walk-forward(每年重拟,embargo 5 日,2021– 为 OOS);指标 QLIKE + log-RV 的 R²。
- Stage 2:把预测代入 `e_vt=0.02/σ̂` 做波动目标,比较实现波动是否更贴近 2%、分年更稳。

## 判据
HF 因子成立 ⇔ 样本外 QLIKE 显著低于部署 σ14 且 log-RV R² 更高;Stage 2 实现波动更贴近目标且分年离散更小。后续(未完成)要按 harness 验证代入 e_vt 后 Sleeve 的 ΔSharpe(带 CI、PSR/DSR、embargo)——预测变好是必要非充分。

## 结果(2026-12;`outputs/tables/hf_vol_forecast.csv`)
样本外(2021–,n=1443):部署 σ14 QLIKE=0.491 / log-RV R²=0.139;MA14-RV 0.258 / 0.338;HAR-RV 0.211 / 0.537;**HAR-RV-J 0.208 / 0.540(最佳,QLIKE 较部署 σ14 改进 58%)**;HAR-SV 0.210 / 0.537。
主因:(1) 盘中 RV 替代日频 c2c(QLIKE 腰斩),(2) HAR 日/周/月结构。跳价/半方差边际增益小。

## 判定
**部署 σ14 是明显次优的波动预测;改用 HAR-RV(可选 +跳价)样本外 QLIKE 降 58%、log-RV R² 0.14→0.54。** 这是改进 Sleeve `e_vt` 波动目标的清晰、可严格验证的因子。下一步做 Stage-2 的策略级 ΔSharpe 验证(必要非充分),再决定是否替换/增广 σ14。
