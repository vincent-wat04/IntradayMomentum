# PROPOSAL — 用更完整日波动估计替换 v5 Sleeve 的 sigma14 sizing 与 tail scale

状态：**预注册，执行前冻结**。脚本 `studies/v5_vol_estimator_study.py`；库 `quantkit/stats/daily_vol_estimators.py`。

## 纠正
当前 `sigma14_t = std(close-to-close returns_{t-14:t-1})` **包含隔夜跳空**，因为收益从复权前收至当日收盘；但它不利用OHLC range、分钟路径，也不分解overnight/intraday/jump。此前FFA/HAR等研究主要只替换`e_vt`或线性重标，tail stop保留sigma14，且部分研究不是最终corrected/PIT v5。本研究首次在当前v5中同时重跑信号路径、stop、30 phases、linear PPP和组合层。

## 固定估计器
保持14日窗口以隔离“估计器”而不是“窗口调参”。

1. `C2C14`：部署基线，14日close-to-close sample std，shift1。
2. `YZ14`：[Yang–Zhang](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=229190)，结合overnight variance、open-close variance、Rogers–Satchell OHLC range；drift-independent并处理opening jumps。
3. `RVON14`：`overnight log-return² + 5分钟intraday RV` 的14日均值后开根；显式使用分钟路径和隔夜。
4. `HAR-RVON`：对上述total realized variance的log日/周/月分量做expanding annual walk-forward OLS，训练残差做Jensen修正；不足训练历史时回退RVON14。

全部严格只用t−1及更早数据。noise-band同分钟profile、s3、FFA-P、FOMC、core、CPI保持不变。

## 固定经济配置
每个候选估计器做三种替换以识别机制：
- `SIZE`：只替换 `e_vt=min(4,0.02/sigma)`；tail仍C2C14。
- `TAIL`：只替换 `tail_stop=0.5×sigma`；sizing仍C2C14。
- `BOTH`：两者同时替换（主检验）。

每个配置新跑30 phase current s3 entry、FOMC late path、FFA skip、corrected 15:40 half-spread；按候选腿重新训练 `CLEAN+dur_rate` linear PPP；进入 `pit_cap=True` corrected v5。特征中的原sigma14归一仍保留，避免把PPP特征体系也同时改掉。

## 报告与判据
- 主指标：**部署全交易日**整体corrected/PIT v5 OOS 2021–26 Sharpe、dev/test、CAGR、MDD、CVaR；QQQ core周一照常保留，Sleeve按规则周一为0。另报PPP eligible-day（周二至周五且特征完整）仅作机制诊断，不得标成整体策略Sharpe。相对C2C14配对10日block-bootstrap CI。
- 机制：平均`e_vt`、tail-stop次数、持有至15:40比例、top5%利润集中度。
- 主族为3个`BOTH`候选，Holm/Romano–Wolf校正；SIZE/TAIL仅诊断。
- 通过：ΔSharpe≥0.15、CI下界>0、dev/test同正、MDD/CVaR不劣；否则保留C2C14。

## 与位移的边界
波动估计器只负责风险预算和tail风险，不作为方向/位移预测。任何更准确的sigma若在趋势日更快降仓，可能降低策略凸性；因此预测QLIKE优于C2C14不是升级条件，完整v5经济结果才是。
