# DECISION — HAR-RVON仅替换Sleeve tail scale

用户决定采用HAR-RVON作为tail-stop波动刻度。范围严格限定为：

```text
e_vt = min(4, 0.02 / C2C14)          # 不改
entry noise profile / s3 / FFA / PPP # 不改
tail distance = 0.5 × HAR_RVON       # 唯一变更
```

研究证据：corrected/PIT v5全交易日SR 2.335→2.470，ΔSR +0.135 [−0.023,+0.309]；dev/test同正，MDD −16.9%→−14.0%。live phase-0 eligible-day点估计ΔSR +0.201，CI仍含0。

这是一项用户基于风险管理经验选择的部署决策，不应写成统计确认。上线仍需独立live-repo PR、因果回放、默认旧值/feature flag、shadow日志和回滚路径；本research PR不直接修改服务器。
