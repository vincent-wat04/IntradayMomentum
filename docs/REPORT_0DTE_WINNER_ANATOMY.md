# REPORT — 0DTE大盈利/大方向位移日的反向解剖

状态：**探索性机制分析，不用于选择新规则**。此前2021–2026已被多次观察；任何新规则需未来样本确认。

## FFA-P到底预测什么
FFA-P预测下一日QQQ Parkinson高低价振幅方差：

`R_t = (log H_t - log L_t)^2/(4 log 2) × 100`

对`log R`做1000日一阶差分惩罚平滑。端点等价于较快的log-EWMA；历史中位lambda约3.2，对应一侧增益约0.43。因此它是**range-vol clustering/state模型**，不是专门的“低谷识别器”，也不预测entry后的方向位移、MFE/MAE或option payoff。

它在低振幅日MAE好，部分来自log/Jensen偏差使预测接近条件中位数；高振幅日平均只预测实际的约54%。FFA-C修正Jensen；FFA-SD在冲击时提高增益；但改善有限。详见`PROPOSAL_ffa_vol.md`。

此前已经测过更快模型：
- FFA-C、FFA-SD、FFA-MAX；
- EWMA0.94、HAR；
- CARR、component CARR、Spline-CARR；
- RealGARCH；
- RVM panic/ratio（10:00可即时更新）；
- 当天快速状态`b30_n`、`s3`、`r30_n`、`dur_rate`。

统计上CARR/component CARR的QLIKE最好；RVM对VXN日变化R²约0.51，显著快于EWMA/GARCH；HAR/VIX/opening RV对剩余RV预测强。但用它们直接替sigma14做Sleeve仓位会在大位移日降仓、削掉凸性。对option它们仍可作为**分布状态变量**，但不能单独代表方向终值。

## 样本与目标
使用修正exit survivorship、Moomoo non-US费用后的Theta OTM30 NOSTOP历史；322个可完整合并的v5事件。目标：
- 大方向位移：v5方向调整后的15:50 return top20%；
- 大option P&L：OTM净P&L top20%；
- 所有特征均为entry前可得。

## 大方向位移日有什么不同
标准化均值差（事件组−其他组）：

| 特征 | std差 | 单变量AUC |
|---|---:|---:|
| FFA raw level | +0.44 | 0.63 |
| sigma14 | +0.41 | 0.61 |
| RVM ratio | +0.36 | 0.61 |
| RVM panic | +0.30 | 0.60 |
| FFA rank | +0.28 | 0.58 |
| PPP k_side | +0.22 | 0.57 |
| b30_n | +0.18 | 0.56 |
| s3 | +0.14 | 0.52 |

**重要：在已通过v5 FFA过滤、实际发生breakout的条件样本里，大位移日的sigma14和FFA level反而更高，不是更低。** 这不否认“低波后扩张”在全市场存在；它说明进入v5交易条件后，样本已被FFA skip/noise band选择，剩余大位移主要落在较高持续波动/RVM状态。

## 大option盈利日有什么不同

| 特征 | std差 | 单变量AUC |
|---|---:|---:|
| PPP k_side | +0.38 | 0.60 |
| RVM ratio | +0.23 | 0.58 |
| b30_n | +0.21 | 0.57 |
| s3 | +0.21 | 0.55 |
| gap_n | +0.21 | 0.56 |
| RVM panic | +0.14 | 0.55 |
| dur_rate | +0.13 | 0.55 |
| sigma14 | +0.03 | 0.50 |
| FFA rank/raw | ≈0 | ≈0.50 |

大option赢家更像**当天快速扩张 + 现有PPP已给较高k**，不是单纯低sigma14或高FFA forecast。

## 用户假设：低sigma14 + 当天快速扩张
用因果504日sigma14 rank和自然阈值：

| 条件 | n | OTM均return | 平均P&L | dev | test |
|---|---:|---:|---:|---:|---:|
| 全部 | 326 | −4.7% | −$43 | −23.6% | +1.7% |
| low sigma rank≤50% & b30_n>0 | 127 | −0.3% | +$439 | −48.4% | +10.9% |
| low sigma & s3>1 | 72 | −10.4% | −$418 | −47.8% | −2.9% |
| low sigma & FFA rank>50% | 39 | −5.3% | −$43 | −5.3% | −5.2% |

`low sigma + b30 expansion`改善全样本均值，但dev极差/test正、年度符号不稳；不能成为规则。FFA high也没有帮助。

## Walk-forward可预测性
使用年度expanding logistic、固定ridge强度，特征分slow/fast/all：

### 预测大方向位移
- slow AUC 0.486；fast 0.455；all 0.508。

### 预测top20 option P&L
- slow AUC 0.451；all 0.507；**fast 0.572**。
- fast逐年AUC：2023 0.57、2024 0.48、2025 0.49、2026 0.61；连续P&L Spearman≈0。

fast family略有分类线索，但不稳定、不能排序实际收益，尚不足以做cheap filter。

## 更完整波动估计器对期权是否有帮助

将YZ14、RVON14、HAR-RVON及相对C2C14比值加入同一reverse-engineering：
- 对**大方向位移**，HAR-RVON的描述差最大（+0.56sd，单变量AUC 0.66），RVON14/YZ14约+0.43sd/AUC 0.62；它们比sigma14更能描述大位移的高波动状态。
- 对**top option P&L**，HAR-RVON只有+0.13sd/AUC 0.54；RVON/YZ约0.05sd/AUC 0.51，远弱于PPP k、RVM、b30/s3。
- 加入这些模型后，slow family预测top option赢家的walk-forward AUC仅0.492，all family0.523；fast family仍最高0.572但年度不稳、连续P&L Spearman≈0。

因此更好的total-vol estimator对识别大位移**有描述价值**，但没有转化成稳定的option cheapness/赢家预测。这与v5经济结果一致：HAR用于tail风险可能有帮助，用于sizing或期权方向筛选则没有证据。

## 结论
1. sigma14-only MC确实设错；sigma14是风险刻度，不是剩余位移预测。
2. FFA-P是daily range state，不是方向/option模型；低波MAE优势不等于能发现OTM便宜日。
3. RVM、b30_n、s3、gap和PPP k对大option赢家的描述差异比慢波动水平更大；但walk-forward没有稳定经济预测。
4. 两轮cheapness MC失败并非证明所有高级vol模型无效，而是说明“更准的variance scale”仍不等于“更准的directional payoff distribution”。下一步若继续，必须建continuous variance + jump + directional-state + path mixture，并先通过PIT/CRPS/strike-crossing校准；不能直接从本报告挑`b30`阈值。
