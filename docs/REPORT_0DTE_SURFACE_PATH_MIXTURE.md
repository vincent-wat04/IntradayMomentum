# REPORT — 0DTE无套利切面 + continuous/jump path mixture（MC2）

## 冻结状态与执行范围

本报告执行预注册文件`docs/PREREG_0DTE_SURFACE_PATH_MIXTURE.md`（SHA-256 `fda9a145b58a6dc3f652445c3483ef690ca257a1c9f4abd94a31e1f199d4da93`）。预注册commit为`16e54d8`；本次没有修改该文件，也没有在看到结果后调整surface阈值、jump阈值、特征、alpha、C、delta、entry或exit。

固定目标是现有Theta replay中的**326个OTM30 NOSTOP合约**，每个合约与当天首个phase-0 v5事件逐一核对。physical训练池包含目标日之前且路径可构造的全部phase-0事件。路径技术排除计数：`{'session_ends_before_1550': 7}`。

## 技术歧义的事前确定性解释

- MC2路径从manifest的`entry_price`开始，并纳入`entry_quote_time`分钟close至15:50的每个分钟return；`remaining_fraction`是该分钟return数除以390。
- 5分钟jump使用entry后重叠rolling 5-minute log return的最大绝对值。
- 61点bridge按经过时间线性插值；empirical mixture不随机抽有限次数，而是逐一枚举每个状态的全部历史联合残差，状态内等权、状态间使用Logistic概率。
- surface投影使用全部合格call和parity转换后的put观测。投影WLS按`1/(spread+0.02)^2`加权；验收RMSE则对原始观测的`误差/max(NBBO半价差,$0.01)`取不加权RMSE。
- 目标strike恰为knot时，Q crossing使用左右投影斜率的平均；边界使用单边斜率。
- Gate B的target集合由physical的120/20/20要求决定，不要求surface先验收；MC1在完全相同的target集合上比较，并保留既有MC1对半日市使用实际session close的训练池定义。
- 10日block bootstrap沿按日期排序的事件行使用固定长度10、2,000次、seed 0，与仓库现有`fixed_block_indices`惯例一致。quintile先以稳定rank打破并列。正排序定义为Spearman大于零。

## Gate结果

- **Gate A：通过**
- **Gate B：失败**
- **Gate C：未评估（A/B未全部通过）**

| gate | criterion | value | comparison | requirement | passed |
|---|---|---|---|---|---|
| A | surface_fit_rate | 0.9969 | NA | >=0.80 | PASS |
| A | max_accepted_constraint_violation | 0.0000 | NA | <=1e-6 | PASS |
| B | mc2_mean_crps | 0.0048 | 0.0048 | <=MC1 | FAIL |
| B | mc2_coverage80 | 0.8540 | NA | [0.73,0.87] | PASS |
| B | mc2_coverage90 | 0.9006 | NA | [0.84,0.96] | PASS |
| B | mc2_crossing_brier | 0.2267 | 0.2242 | <=MC1 | FAIL |
| B | scoreable_theta_events | 322.0000 | NA | >=250 | PASS |
| C | prior_gates | NA | NA | A and B pass | FAIL |

## Gate A：单期限切面

| segment | n | accepted_n | fit_rate | accepted_normalized_rmse_mean | accepted_normalized_rmse_max | accepted_max_constraint_violation | q_cross_min | q_cross_max |
|---|---|---|---|---|---|---|---|---|
| all | 326 | 325 | 0.9969 | 0.3644 | 1.3850 | 0.0000 | 0.1739 | 0.8399 |
| 2021 | 28 | 28 | 1.0000 | 0.3346 | 1.2667 | 0.0000 | 0.1739 | 0.4413 |
| 2022 | 54 | 54 | 1.0000 | 0.2712 | 0.8147 | 0.0000 | 0.2418 | 0.3738 |
| 2023 | 69 | 69 | 1.0000 | 0.2936 | 0.8300 | 0.0000 | 0.2366 | 0.6020 |
| 2024 | 60 | 60 | 1.0000 | 0.3715 | 1.1065 | 0.0000 | 0.2109 | 0.4420 |
| 2025 | 62 | 61 | 0.9839 | 0.4002 | 1.0413 | 0.0000 | 0.2164 | 0.8399 |
| 2026 | 53 | 53 | 1.0000 | 0.5177 | 1.3850 | 0.0000 | 0.2358 | 0.8100 |

失败/验收原因：

| reason | n |
|---|---|
| accepted | 325 |
| normalized_rmse_above_1_5 | 1 |

## Gate B：physical分布

可评分原因计数：

| reason | n |
|---|---|
| scored | 322 |
| target_path_unavailable_to_1550 | 4 |

全样本与实际continuous/jump状态分解：

| segment_type | segment | model | n | mean_crps | coverage80 | coverage90 | crossing_brier | pit_mean | jump_actual_rate | jump_predicted_mean | mfe_coverage80 | mae_coverage80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | all | mc2 | 322 | 0.0048 | 0.8540 | 0.9006 | 0.2267 | 0.5225 | 0.2081 | 0.4690 | 0.8820 | 0.9161 |
| all | all | mc1 | 322 | 0.0048 | 0.8447 | 0.9193 | 0.2242 | 0.5223 | 0.2081 | 0.4690 | NA | NA |
| observed_state | continuous | mc2 | 255 | 0.0042 | 0.8784 | 0.9255 | 0.2297 | 0.5226 | 0.0000 | 0.4495 | 0.9098 | 0.9412 |
| observed_state | continuous | mc1 | 255 | 0.0042 | 0.8941 | 0.9451 | 0.2247 | 0.5199 | 0.0000 | 0.4495 | NA | NA |
| observed_state | jump | mc2 | 67 | 0.0071 | 0.7612 | 0.8060 | 0.2156 | 0.5221 | 1.0000 | 0.5431 | 0.7761 | 0.8209 |
| observed_state | jump | mc1 | 67 | 0.0072 | 0.6567 | 0.8209 | 0.2224 | 0.5316 | 1.0000 | 0.5431 | NA | NA |

逐年误差、PIT直方图和完整path coverage保存在紧凑审计表中。PIT只用于定位偏差，不用于修改模型。

## Gate C：cheapness排序

Gate A/B没有全部通过，因此按冻结顺序不建立或评估cheapness交易规则。事件审计表仍保存固定模型的`edge_p`和crossing概率，供复核模型计算，不作收益筛选。

## 失败机制与停止判定

- Gate B失败项：`mc2_mean_crps`, `mc2_crossing_brier`。
- continuous目标的MC2−MC1 CRPS/Brier差为`+0.00005634`/`+0.004994`。
- jump目标的MC2−MC1 CRPS/Brier差为`-0.00009303`/`-0.006833`。
- 平均jump预测概率为`46.90%`，实际标签率为`20.81%`；平均预测remaining RV为实际均值的`1.352x`。
- 上述是与失败同时出现的校准偏差，不是组件级因果分解；realized-state切分不能单独识别jump权重、RV尺度、z残差或bridge各自贡献。
- MC2 CRPS改善年份为`['2021', '2024', '2026']`，恶化年份为`['2022', '2023', '2025']`，时间稳定性不足。
- MC2 PIT落在最低/最高十分位的比例为6.5%/8.1%；这是固定模型的方向/尾部诊断，不据此调参。

停止规则生效：本样本不修改模型或阈值。任何后续改动必须登记为MC3，并使用新数据或明确嵌套验证。

## 审计文件

- `outputs/tables/thetadata_v5_surface_path_mixture_events.csv`：逐事件surface、MC2、MC1和path诊断。
- `outputs/tables/thetadata_v5_surface_path_mixture_surface_knots.csv`：逐strike观测聚合与投影call价格。
- `outputs/tables/thetadata_v5_surface_path_mixture_gates.csv`：冻结gate逐项判定。
- `outputs/tables/thetadata_v5_surface_path_mixture_diagnostics.csv`：all、逐年、实际jump/continuous分解。
- `outputs/tables/thetadata_v5_surface_path_mixture_pit.csv`：all及逐年PIT十分位直方图。
- `outputs/tables/thetadata_v5_surface_path_mixture_surface_by_year.csv`：surface逐年验收。
- `outputs/tables/thetadata_v5_surface_path_mixture_ranking.csv`：仅A/B通过时生成的固定排序报告；否则为空表。
- `outputs/tables/thetadata_v5_surface_path_mixture_metadata.csv`：输入方法与实现哈希、固定常数。
