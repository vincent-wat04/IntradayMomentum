"""诊断:为什么更准的 HAR-RV 预测反而没改善 Sleeve 的 Sharpe?(hf_vol_sleeve_impact 的配套)
起初假设:高波动日单位敞口收益更高,HAR 反应快会削掉它们。实测**不成立**(见下),真实机制是:
  (1) Sleeve 的『单位敞口』Sharpe 在各波动分位近乎持平(≈1.7,第4分位甚至为负),
      非单调、与波动水平基本无关 => vol-target 叠加本就没多少『按波动择杠杆』的 alpha 可捞;
  (2) HAR 相对 σ14 的杠杆再分配与单位收益几乎零相关(corr≈−0.03)=> 既不系统性帮忙也不害,
      只是把平均敞口整体调低 => 收益等比降、Sharpe 基本不变(略负)。
结论:在这个叠加里『预测更准(QLIKE↓58%)』≠『更好的杠杆控制器』。迟钝的 σ14 已经够用。
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
TAB = Path("outputs/tables")
df = pd.read_csv(TAB / "hf_vol_sleeve_impact.csv", index_col=0, parse_dates=True)
oos = df[df.index.year >= 2021].copy()

# 单位敞口收益(把杠杆剥离):u_d = s_sig / e_sig
oos["u"] = oos["s_sig"] / oos["e_sig"]
oos = oos.replace([np.inf, -np.inf], np.nan).dropna(subset=["u", "e_sig", "e_har_raw"])

# σ14 隐含的日波动(e=0.02/σ => σ=0.02/e,仅在未触顶 e<4 时成立)
oos["sig14"] = 0.02 / oos["e_sig"].clip(upper=3.999)
# 按 σ14 波动分位:高波动日 vs 低波动日的单位敞口收益
q = pd.qcut(oos["sig14"], 5, labels=["最低","低","中","高","最高"])
g = oos.groupby(q)["u"].agg(["mean", "std", "count"])
g["ann_SR"] = g["mean"] / g["std"] * np.sqrt(252)
print("按 σ14 波动分位的『单位敞口』日收益(bp)与年化Sharpe:")
print((g.assign(mean_bp=g["mean"]*1e4)[["mean_bp","ann_SR","count"]]).round(2).to_string())

# HAR vs σ14 的敞口差:在"赚钱的高波动日"HAR 是否更激进地降杠杆?
oos["de_lev"] = oos["e_har_raw"] - oos["e_sig"]     # <0 = HAR 降杠杆
hi = oos["sig14"] > oos["sig14"].median()
print(f"\n高σ14日 HAR 相对 σ14 的平均敞口差 = {oos.loc[hi,'de_lev'].mean():+.3f}(负=HAR 降杠杆更多)")
print(f"低σ14日 HAR 相对 σ14 的平均敞口差 = {oos.loc[~hi,'de_lev'].mean():+.3f}")
print(f"高σ14日 单位敞口收益均值 = {oos.loc[hi,'u'].mean()*1e4:+.2f} bp;低σ14日 = {oos.loc[~hi,'u'].mean()*1e4:+.2f} bp")

# 相关:HAR 的降杠杆是否落在高单位收益日?corr(de_lev, u)
c = oos[["de_lev", "u"]].corr().iloc[0, 1]
print(f"\ncorr(HAR 降杠杆量, 单位敞口收益) = {c:+.3f}  (负 => HAR 恰在赚钱日降杠杆,解释 Sharpe 下滑)")

# 最直接:把每个敞口加权到对应单位收益,看 Σe·u 的差
print(f"\nΣ(e·u) σ14 = {(oos['e_sig']*oos['u']).sum()*1e4:+.0f} bp;"
      f"HAR(raw) = {(oos['e_har_raw']*oos['u']).sum()*1e4:+.0f} bp  (累计 OOS 捕获的收益)")
