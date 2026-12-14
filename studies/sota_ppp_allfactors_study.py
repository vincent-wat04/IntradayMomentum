"""任务1+2 重做:在 SOTA 策略的**线性 PPP** 上统一测**全部已构造因子** —— docs/PROPOSAL_sota_ppp_factors.md。
已实现波动(V)/ 订单簿脆弱性·流动性(L)/ 耦合脱钩(D)/ 领先滞后(X)/ buy-sell 流(F)/ 跨资产系统(S)。
部署口径 v3①(CPI overlay=0,缺 ec.csv);逐腿 walk-forward;组合 ΔSharpe vs 7 特征 CLEAN;
Romano–Wolf 单步族内多重检验(共用块自助 L=10×2000)。配置一次性冻结、不因结果增删。
python3 studies/sota_ppp_allfactors_study.py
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
SS.cpi_overlay = lambda b, **k: pd.Series(0.0, index=b.days)
import sizing_sigma_feed as SF, unified_sizing_posthoc as P, disp_pred_study as DP
from etft.intraday.bars import load_bars
from quantkit.data import load
from quantkit.stats import microstructure_daily as MD
from quantkit.stats import realized_vol as RVOL

TAB = HERE.parent / "outputs" / "tables"; CACHE = HERE.parent / "data_hf"; HL = 10


def build_raw(b, sd14):
    fp = CACHE / "sota_ppp_raw_factors.parquet"
    if fp.exists():
        return pd.read_parquet(fp)
    days = b.days; raw = pd.DataFrame(index=days)
    print("  V 已实现波动...", flush=True)
    eq = RVOL.daily_estimators(load.load_min1("QQQ"), step=5)
    et = RVOL.daily_estimators(load.load_min1("TQQQ"), step=5)
    raw["lsd14"] = np.log(sd14.reindex(days))
    raw["lrv_q"] = np.log(eq["RV"].clip(lower=1e-12)).reindex(days)
    raw["rsv_dn_q"] = (eq["RSV_dn"] / (eq["RSV_up"] + eq["RSV_dn"]).replace(0, np.nan)).reindex(days)
    raw["rsv_dn_t"] = (et["RSV_dn"] / (et["RSV_up"] + et["RSV_dn"]).replace(0, np.nan)).reindex(days)
    raw["jv_q"] = (eq["JV"] / eq["RV"].replace(0, np.nan)).reindex(days)
    raw["jv_t"] = (et["JV"] / et["RV"].replace(0, np.nan)).reindex(days)
    print("  L 订单簿脆弱性/流动性(QQQ/TQQQ)...", flush=True)
    fq = MD.illiquidity_fragility("QQQ"); ft = MD.illiquidity_fragility("TQQQ")
    for c in ["amihud", "kyle", "roll", "rq", "illiq_c"]:
        raw[f"{c}_q"] = fq[c].reindex(days)
    raw["amihud_t"] = ft["amihud"].reindex(days)
    print("  D/X 耦合·领先...", flush=True)
    pair = MD.pair_daily_factors("QQQ", "TQQQ", 3.0)
    for c in ["beta_gap", "coupling_r2", "resid_rv", "leadlag"]:
        raw[c] = pair[c].reindex(days)
    raw["resid_dn"] = MD.pair_resid_semivar("QQQ", "TQQQ", 3.0)["resid_dn_frac"].reindex(days)
    print("  F buy/sell 流...", flush=True)
    bq = MD.buysell_factors("QQQ"); bt = MD.buysell_factors("TQQQ")
    raw["buy_frac_q"] = bq["buy_frac"].reindex(days); raw["buy_frac_t"] = bt["buy_frac"].reindex(days)
    raw["refl_asym_q"] = bq["refl_asym"].reindex(days); raw["refl_asym_t"] = bt["refl_asym"].reindex(days)
    raw["ofi_gap"] = pair["ofi_gap"].reindex(days)
    print("  S 跨资产系统...", flush=True)
    sysf = MD.system_concentration()
    for c in ["sys_lam1", "sys_pr", "sys_meancorr"]:
        raw[c] = sysf[c].reindex(days)
    raw.to_parquet(fp); print(f"  原始因子 {raw.shape} -> {fp}")
    return raw


FAMS = {
    "V 已实现波动": ["lsd14", "lrv_q", "rsv_dn_q", "rsv_dn_t", "jv_q", "jv_t"],
    "L 订单簿脆弱性": ["amihud_q", "kyle_q", "roll_q", "rq_q", "illiq_c_q", "amihud_t"],
    "D 耦合脱钩": ["beta_gap", "coupling_r2", "resid_rv", "resid_dn"],
    "X 领先滞后": ["leadlag"],
    "F buy/sell流": ["buy_frac_q", "buy_frac_t", "ofi_gap", "refl_asym_q", "refl_asym_t"],
    "S 跨资产系统": ["sys_lam1", "sys_pr", "sys_meancorr"],
}


def block_idx(n, L, nb, seed):
    rg = np.random.default_rng(seed); out = np.empty((nb, n), dtype=int); nb_ = int(np.ceil(n / L))
    for i in range(nb):
        st = rg.integers(0, n - L + 1, nb_); out[i] = (st[:, None] + np.arange(L)[None, :]).ravel()[:n]
    return out


def main():
    import time; t0 = time.time()
    pd.set_option("display.width", 260, "display.max_rows", 300, "display.float_format", lambda v: f"{v:8.3f}")
    b = load_bars("QQQ"); days = b.days; yrs = days.year
    I = SF.build_inputs(b); print(f"[输入] {time.time()-t0:.0f}s", flush=True)
    L2, S2, GL, GS, keep, X, leg1, sd14 = (I[k] for k in ("L2", "S2", "GL", "GS", "keep", "X", "leg1", "sd14"))
    dn = DP.targets(DP.Arr(b), 30).dn
    full = pd.Series(b.last_idx.to_numpy() >= 389, index=days); td = pd.Series(days.dayofweek != 0, index=days)
    sel = (td & full & X[P.CLEAN].notna().all(1) & dn.notna() & (days >= "2019-01-01")).to_numpy()
    om = pd.Series(sel & (yrs >= 2021), index=days); o = om.to_numpy()
    Ls = pd.Series((L2 * 1e4).to_numpy(), index=days); Ss = pd.Series((S2 * 1e4).to_numpy(), index=days)
    Es = pd.Series((leg1 * 1e4).to_numpy(), index=days)

    def v3(k):
        kl = k.kl.where(om, 1.0).fillna(1.0); ks = k.ks.where(om, 1.0).fillna(1.0)
        return kl * L2 + ks * S2 - (kl * GL + ks * GS) * keep

    raw = build_raw(b, sd14)
    X = X.copy()
    allcols = [c for v in FAMS.values() for c in v]
    for c in allcols:
        X[c] = MD.ewma_lag(raw[c], HL).reindex(days).ffill().bfill()
    assert X.loc[sel, P.CLEAN + allcols].isna().sum().sum() == 0

    # 冻结配置:单因子 + 族组 + 全部
    jobs = {}
    for c in allcols:
        jobs[f"+{c}"] = [c]
    for fam, cols in FAMS.items():
        jobs[f"[族]{fam}"] = cols
    jobs["[全部]"] = allcols

    kB, coB, lamB = P.wf(X, Ls, Ss, Es, sel, days, P.CLEAN)
    portB = leg1 + v3(kB); oi = np.where(o)[0]; ref = portB.to_numpy()[oi]
    BI = block_idx(len(oi), 10, 2000, 0)
    srv = lambda x: x.mean() / x.std() * np.sqrt(252)
    sr_rows = lambda x: np.array([srv(x[r]) for r in BI])
    refb = sr_rows(ref); srB = srv(ref)
    dmask = yrs[oi] <= 2022; tmask = yrs[oi] >= 2023
    srB_dev, srB_test = srv(ref[dmask]), srv(ref[tmask])
    print(f"[B 基线 CLEAN(7特征)] 整体策略组合 Sharpe:全OOS={srB:.3f} dev(21-22)={srB_dev:.3f} test(23-26)={srB_test:.3f}"
          f"\n  (注:CPI overlay=0,缺 ec.csv;部署含 overlay 约再 +0.3~0.4,对各方案是共同的加性项)\n配置数={len(jobs)}", flush=True)

    rows, deltas, boots, coefmap = [], {}, {}, {}
    for i, (nm, cols) in enumerate(jobs.items()):
        k, co, lam = P.wf(X, Ls, Ss, Es, sel, days, P.CLEAN + cols)
        x = (leg1 + v3(k)).to_numpy()[oi]; dsr = srv(x) - srB; db = sr_rows(x) - refb
        deltas[nm], boots[nm] = dsr, db
        SR, SRd, SRt = srv(x), srv(x[dmask]), srv(x[tmask])
        coefmap[nm] = {c: (co[co.腿 == "long"][c].mean(), co[co.腿 == "short"][c].mean()) for c in cols}
        rows.append(dict(方案=nm, 组合SR=SR, SR_dev=SRd, SR_test=SRt, ΔSR=dsr,
                         lo=np.percentile(db, 2.5), hi=np.percentile(db, 97.5),
                         同号=bool(dsr > 0 and SRd - srB_dev > 0 and SRt - srB_test > 0)))
        if (i + 1) % 8 == 0:
            print(f"  ...{i+1}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)

    cen = np.column_stack([boots[n] - deltas[n] for n in jobs]); mx = cen.max(axis=1)
    R = pd.DataFrame(rows); R["p_RW"] = [float(np.mean(mx >= deltas[n])) for n in jobs]
    R = R.sort_values("组合SR", ascending=False)
    print(f"\n=== 整体策略(QQQ core + v3 Sleeve)组合 Sharpe,加入各因子后(OOS 2021–26;CPI overlay=0;B={srB:.3f})===")
    print("（组合SR=整体策略绝对 Sharpe;ΔSR=相对 B;块自助 L=10×2000;p_RW=Romano-Wolf 族内）")
    print(R.to_string(index=False))
    win = R[(R.lo > 0) & (R.ΔSR >= 0.15) & (R.p_RW < 0.05)]
    print(f"\n过全部判据(ΔSR≥0.15 且 CI 下界>0 且 RW p<0.05)的:{list(win.方案) if len(win) else '无'}")
    print("显著(CI 下界>0)但未过门槛/RW 的:", list(R[(R.lo > 0) & ~R.方案.isin(win.方案)].方案))
    print("\n分腿系数(|ΔSR|≥0.08 的方案):")
    for _, r in R.iterrows():
        if abs(r.ΔSR) >= 0.08:
            cs = " ".join(f"{c}:多{v[0]:+.2f}/空{v[1]:+.2f}" for c, v in coefmap[r.方案].items())
            print(f"  {r.方案}: {cs}")
    R.to_csv(TAB / "sota_ppp_allfactors.csv", index=False)
    print(f"\n总耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
