"""把 HF / 交叉动态 / buy-sell 因子放进**部署的 PPP 仓位模型**(不是 e_vt)——回应用户:
(1) 不该只拿去替 σ14 定 e_vt;正确落点是 Brandt-Santa-Clara-Valkanov 参数化组合策略 PPP
    (k_leg=2σ(θᵀz),逐腿、walk-forward 重训),它是真正学出来、已被证明有价值的仓位层
    (去掉它 OOS ΔSR −0.34)。而且 PPP 抓的是特征的**联合、分腿**效应,单变量检验未必看得到。
(2) 对 flow 类因子做 **buy/sell 分侧 + 去 scale**(占比/自相关,天然 scale-free),见
    microstructure_daily.buysell_factors / pair_resid_semivar。

做法:复用 sizing_sigma_feed.build_inputs(实盘 v3 ① 口径,30 相位缓存重建腿),把候选因子加进特征矩阵 X,
用 unified_sizing_posthoc.wf(P.CLEAN + [因子])逐腿重训,比较组合层 ΔSharpe vs 7 特征 CLEAN 基线(含 block-boot CI、分腿系数)。
注:缺 raw/econ_cal/ec.csv,CPI overlay 置 0(两臂共用、对增量 ΔSharpe 无影响;绝对数略偏离部署)。
python3 studies/crossdyn_ppp_study.py
"""
from __future__ import annotations
import os, sys, warnings
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))

import sota_stack_study as SS
SS.cpi_overlay = lambda b, **k: pd.Series(0.0, index=b.days)   # 缺 ec.csv:CPI overlay 置 0

import sizing_sigma_feed as SF
import unified_sizing_posthoc as P
import trend_rv_sleeve_study as T
import disp_pred_study as DP
from etft.intraday.bars import load_bars
from quantkit.data import load
from quantkit.stats import microstructure_daily as MD
from quantkit.stats import realized_vol as RVOL

TAB = HERE.parent / "outputs" / "tables"
CACHE = HERE.parent / "data_hf"
HL = 10


def sr(x):
    x = pd.Series(x).dropna(); return float(x.mean() / x.std() * np.sqrt(252)) if x.std() > 0 else np.nan


def candidate_factors(b):
    fp = CACHE / "crossdyn_ppp_factors.parquet"
    if fp.exists():
        return pd.read_parquet(fp)
    days = b.days
    print("  realized-vol buy/sell(RSV±)...", flush=True)
    estq = RVOL.daily_estimators(load.load_min1("QQQ"), step=5)
    estt = RVOL.daily_estimators(load.load_min1("TQQQ"), step=5)
    raw = pd.DataFrame(index=days)
    def rsv_dn(e): return (e["RSV_dn"] / (e["RSV_up"] + e["RSV_dn"]).replace(0, np.nan))
    raw["rsv_dn_q"] = rsv_dn(estq).reindex(days)
    raw["rsv_dn_t"] = rsv_dn(estt).reindex(days)
    raw["lrv_q"] = np.log(estq["RV"].clip(lower=1e-12)).reindex(days)
    print("  buy/sell flow(QQQ/TQQQ)...", flush=True)
    bq = MD.buysell_factors("QQQ"); bt = MD.buysell_factors("TQQQ")
    for c in ["buy_frac", "refl_asym", "refl_dn"]:
        raw[f"{c}_q"] = bq[c].reindex(days); raw[f"{c}_t"] = bt[c].reindex(days)
    print("  residual buy/sell semivar...", flush=True)
    rs = MD.pair_resid_semivar("QQQ", "TQQQ", 3.0)
    raw["resid_dn"] = rs["resid_dn_frac"].reindex(days); raw["resid_bf"] = rs["resid_buyfrac"].reindex(days)
    print("  pair + system...", flush=True)
    pair = MD.pair_daily_factors("QQQ", "TQQQ", 3.0)
    for c in ["resid_rv", "coupling_r2", "leadlag", "ofi_gap", "beta_gap"]:
        raw[c] = pair[c].reindex(days)
    raw["sys"] = MD.system_concentration()["sys_lam1"].reindex(days)
    raw.to_parquet(fp)
    print(f"  候选原始因子 {raw.shape} -> {fp}")
    return raw


# 因子分组(名称 -> 原始列);全部 EWMA(hl=10)+shift(1) 变慢因子、因果
GROUPS = {
    "A_buysell(分侧·去scale)": ["rsv_dn_q", "rsv_dn_t", "buy_frac_q", "buy_frac_t",
                                "refl_asym_q", "refl_asym_t", "refl_dn_t", "resid_dn", "resid_bf"],
    "B_crossdyn(强度/regime)": ["resid_rv", "coupling_r2", "leadlag", "ofi_gap", "beta_gap", "sys"],
    "C_vol_level": ["lrv_q"],
}
JOINT = {
    "CLEAN+全A(buy/sell集)": ["rsv_dn_q", "rsv_dn_t", "buy_frac_q", "buy_frac_t", "refl_asym_t", "resid_dn"],
    "CLEAN+sys+rsv_dn_t": ["sys", "rsv_dn_t"],
    "CLEAN+resid_rv+refl_dn_t": ["resid_rv", "refl_dn_t"],
}


def main():
    import time; t0 = time.time()
    pd.set_option("display.width", 240, "display.float_format", lambda v: f"{v:8.3f}")
    b = load_bars("QQQ"); days = b.days; yrs = days.year
    print("[输入] build_inputs(CPI overlay=0)...", flush=True)
    I = SF.build_inputs(b)
    L2, S2, GL, GS, keep, X, leg1 = (I[k] for k in ("L2", "S2", "GL", "GS", "keep", "X", "leg1"))
    print(f"[输入] 完成 {time.time()-t0:.0f}s", flush=True)

    # sample mask(用 CLEAN 特征决定,保证各方案同一样本)
    dn = DP.targets(DP.Arr(b), 30).dn
    full = pd.Series(b.last_idx.to_numpy() >= 389, index=days); td = pd.Series(days.dayofweek != 0, index=days)
    sel = (td & full & X[P.CLEAN].notna().all(1) & dn.notna() & (days >= "2019-01-01")).to_numpy()
    om = pd.Series(sel & (yrs >= 2021), index=days); o = om.to_numpy()
    Lb = pd.Series((L2 * 1e4).to_numpy(), index=days); Sb = pd.Series((S2 * 1e4).to_numpy(), index=days)
    Eb = pd.Series((leg1 * 1e4).to_numpy(), index=days)   # ov=0

    def v3_from(k):
        kl = k.kl.where(om, 1.0).fillna(1.0); ks = k.ks.where(om, 1.0).fillna(1.0)
        return kl * L2 + ks * S2 - (kl * GL + ks * GS) * keep

    # 候选因子 -> EWMA 慢因子,填满暖机(bfill),保证不改变 sel
    raw = candidate_factors(b)
    X = X.copy()
    allcols = sorted({c for g in GROUPS.values() for c in g} | {c for g in JOINT.values() for c in g})
    for c in allcols:
        X[c] = MD.ewma_lag(raw[c], HL).reindex(days).ffill().bfill()
    assert X.loc[sel, P.CLEAN + allcols].isna().sum().sum() == 0, "特征在样本日有缺失"

    # B 基线(7 特征 CLEAN)
    kB, coB, lamB = P.wf(X, Lb, Sb, Eb, sel, days, P.CLEAN)
    portB = leg1 + v3_from(kB)
    srB = sr(portB[o])
    print(f"\n[B 基线 CLEAN] 组合 OOS Sharpe={srB:.3f}(注:CPI overlay=0,绝对值略偏离部署 v3①);λ*={lamB}")

    rows = []
    def run(name, cols):
        k, co, lam = P.wf(X, Lb, Sb, Eb, sel, days, P.CLEAN + cols)
        port = leg1 + v3_from(k)
        d, dist = T.boot_dsr(port[o], portB[o], nb=2000, L=10, seed=0)
        lo, hi = np.percentile(dist, [2.5, 97.5])
        cl = " ".join(f"{c}:多{co[co.腿=='long'][c].mean():+.2f}/空{co[co.腿=='short'][c].mean():+.2f}" for c in cols)
        rows.append(dict(方案=name, dSR=sr(port[o]) - srB, lo=lo, hi=hi,
                         dev=sr(port[o & (yrs <= 2022)]) - sr(portB[o & (yrs <= 2022)]),
                         test=sr(port[o & (yrs >= 2023)]) - sr(portB[o & (yrs >= 2023)]),
                         SleeveΔSR=sr((k.kl.where(om,1.).fillna(1.)*L2 + k.ks.where(om,1.).fillna(1.)*S2)[o]) - sr((L2+S2)[o]),
                         系数=cl))
        print(f"  {name:<24} ΔSR={rows[-1]['dSR']:+.3f} CI[{lo:+.3f},{hi:+.3f}] dev={rows[-1]['dev']:+.3f} test={rows[-1]['test']:+.3f}", flush=True)

    print("\n=== 单因子(CLEAN + 1)组合层 ΔSharpe vs B(OOS 2021–26)===")
    for g, cols in GROUPS.items():
        print(f"-- {g} --")
        for c in cols:
            run(f"+{c}", [c])
    print("\n=== 联合集 ===")
    for name, cols in JOINT.items():
        run(name, cols)

    R = pd.DataFrame(rows).sort_values("dSR", ascending=False)
    print("\n=== 排序(ΔSR 降序)===")
    print(R[["方案", "dSR", "lo", "hi", "dev", "test", "SleeveΔSR"]].to_string(index=False))
    sig = R[(R.lo > 0) & (R.dSR >= 0.15)]
    print(f"\n显著且过噪声门槛(ΔSR≥0.15 且 CI 下界>0)的方案:{list(sig.方案) if len(sig) else '无'}")
    print("\n分腿系数(仅列入选因子):")
    for _, r in R.iterrows():
        if abs(r.dSR) >= 0.05:
            print(f"  {r.方案}: {r.系数}")
    R.to_csv(TAB / "crossdyn_ppp.csv", index=False)
    print(f"\n总耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
