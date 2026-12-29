# PROPOSAL — 谱量价关系与 v5 检查时点相位

状态：预注册。脚本 `studies/spectral_price_phase_study.py`、`studies/v5_phase_rank_study.py`。

## 问题
当前 live runner 固定在 phase-0：10:00、10:30…15:00。早期简单Sleeve审计发现phase-0在30个偏移中处于test第90百分位，但该结果不是当前s3+linear PPP+corrected/PIT v5。需要回答：
1. 成交量周期是否与价格冲击/延续相关，而不只是预测成交量？
2. 30分钟固定检查是否锁在某个成交量周期相位？
3. 当前phase-0在真实v5的30相位中排名、dev/test稳定性及可优化空间。

## 冻结频率和量价检验
- 频率只取 `{5,10,15,30,60}` 分钟，避免从全谱挑收益峰。
- 成交量先减过去20日同分钟log-volume季节项；计算每日复系数、amplitude、phase-locking。
- 方向量使用两套：长历史1分钟 `sign(return)×volume` 代理；HF样本用真实BUY/SELL aggressor flow。价格使用mid/log return。
- 对每个频率报告 signed-flow/return coherence 与phase lag；再测过去60日估计的volume phase对band-out后30分钟方向收益的圆周回归 `r30 ~ cos(phi)+sin(phi)+controls`，dev/test分开。
- tick只有约14–25完整日，只作机制，不作长期收益结论。

## 30相位v5
- 同一s3、FFA-P、FOMC、band+tail、15:40、linear PPP系数；只改变检查网格offset 0…29。
- 每个offset单独构造corrected 15:40 cost与PIT v5；报告OOS 2021–26、dev 2021–22、test 2023–26 Sharpe/MDD/均值。
- phase-0是当前live；30相位均值是稳健基准。报告phase-0分位、最好/最差、邻近相位和排名稳定性。
- 相位优化不能按全样本winner直接上线。只有固定频率的harmonic结构在dev/test同号，且nested walk-forward选择超过phase-0和uniform-random offset，才进入shadow。否则优先每日预先随机phase或维持phase-0，不做历史winner选择。
