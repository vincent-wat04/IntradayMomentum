# DECISION — HAR-RVON仅替换Sleeve tail scale

用户决定采用HAR-RVON作为tail-stop波动刻度。范围严格限定为：

```text
e_vt = min(4, 0.02 / C2C14)          # 不改
entry noise profile / s3 / FFA / PPP # 不改
tail distance = 0.5 × HAR_RVON       # 唯一变更
```

研究证据：corrected/PIT v5全交易日SR 2.335→2.470，ΔSR +0.135 [−0.023,+0.309]；dev/test同正，MDD −16.9%→−14.0%。live phase-0 eligible-day点估计ΔSR +0.201，CI仍含0。

这是一项用户基于风险管理经验选择的部署决策，不应写成统计确认。上线仍需独立live-repo PR、因果回放、默认旧值/feature flag、shadow日志和回滚路径；本research PR不直接修改服务器。

## 冻结系数与来源

`outputs/tables/har_rvon_coefficients.csv` 是live实现的唯一年度系数来源，由
`studies/v5_vol_estimator_study.py` 调用
`quantkit.stats.daily_vol_estimators.har_rvon_coefficients()` 直接导出，不手工抄录。
每个年度只使用该年之前的数据，尾部留5个交易日embargo；`jensen`是训练残差方差的一半，
`n`和`last_train`记录拟合样本与最后训练日。CSV保留Python浮点完整精度。

当前只冻结2021–2026。2027必须等完整2026 canonical分钟历史可用后重拟、复核并另行提交；
不得把截至2026年中的临时系数写进live。
