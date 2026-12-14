"""在**真正的 SOTA = v5**(tearsheet_v5)上测全部已构造因子 —— 不是 v3①。
v5 = c_t·f_t·w_t·r_QQQ − 成本 + c_t·ρ·f_t·Sleeve_v4;Sleeve_v4 = 入场带 + **线性 PPP**(CLEAN+dur_rate,link='lin')。
因子加进 v4/v5 Sleeve 的线性 PPP 特征里,重建 Sleeve_v4 → 重算 kmax/f/c → 跑整条 v5,报**整体策略绝对 Sharpe**。
配置①(RV21[0.5,1.5]×SMA200);CPI overlay 启用(ec.csv 已就位,复现部署 v5:① v5 全 2.260)。Romano–Wolf 族内多重检验。
python3 studies/sota_v5_factors_study.py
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
import sota_stack_study as S   # ec.csv 已就位,CPI overlay 启用(与部署 v5 对齐)
import sizing_sigma_feed as SF, unified_sizing_posthoc as P, sizing_models_study as M
import r3_study as R3, r2_rules_study as RR, tearsheet_v5 as T5, tearsheet as TS
import round3_common as C, tearsheet_v4 as T4, disp_pred_study as DP
from etft.intraday.bars import load_bars
from quantkit.stats import microstructure_daily as MD

TAB = HERE.parent / "outputs" / "tables"; CACHE = HERE.parent / "data_hf"; HL = 10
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
    I = SF.build_inputs(b); X = I["X"].copy(); bh = I["bh"]; bhv = bh.to_numpy(); ev = I["e_vt"].fillna(0.0).to_numpy()
    dn = DP.targets(DP.Arr(b), 30).dn; full = pd.Series(b.last_idx.to_numpy() >= 389, index=days); td = pd.Series(days.dayofweek != 0, index=days)
    sel = (td & full & X.notna().all(1) & dn.notna() & (days >= "2019-01-01")).to_numpy(); om = pd.Series(sel & (yrs >= 2021), index=days)
    X["dur_rate"] = M.family_features(b, I["X"])["dur_rate"]
    raw = pd.read_parquet(CACHE / "sota_ppp_raw_factors.parquet")
    allcols = [c for v in FAMS.values() for c in v]
    for c in allcols:
        X[c] = MD.ewma_lag(raw[c], HL).reindex(days).ffill().bfill()

    px = C.load_close("yahoo/QQQ.parquet"); r = px.pct_change().fillna(0.0)
    W = S.bh_weights(px, r, {"FFA-SD": T4.ffa_sd()}, pd.Series(1.0, index=px.index))
    al = lambda w: w.reindex(bh.index).ffill().fillna(1.0).reindex(days).fillna(1.0).to_numpy()
    w = al(W[("RV21[0.5,1.5]", "SMA200|e=0.5")])
    print("[入场带 v4 腿]...", flush=True)
    lp = CACHE / "v5_entry_legs.pkl"
    if lp.exists():
        Lv4 = pd.read_pickle(lp)
    else:
        _, S3m, _ = RR.band_multipliers(b)
        PHbE = R3.run_PH_entry(b, S3m); PHfE = R3.run_PH_entry(b, S3m, fomc_only=True)
        Lv4 = R3.legs_k(PHbE, PHfE, b, I["keep"]); pd.to_pickle(Lv4, lp)
    I2 = dict(I); I2["leg1"] = pd.Series(w * bhv - 2e-4 * np.abs(np.diff(np.r_[w[0], w])), index=days)
    print(f"[setup] {time.time()-t0:.0f}s", flush=True)

    def v5port(feats):
        k = R3.sizing(X, feats, Lv4, I2, sel, days, "mv", "lin")
        s = R3.assemble(k, Lv4, I2, om)["sleeve"].to_numpy()
        kmax = np.maximum(k.kl.where(om, 1.0).fillna(1.0), k.ks.where(om, 1.0).fillna(1.0)).to_numpy()
        p4 = I2["leg1"].to_numpy() + s
        port = T5.build_v5(w, s, ev, kmax, bhv, p4)["port"]
        return pd.Series(port, index=days)

    base = P.CLEAN + ["dur_rate"]
    portB = v5port(base)
    S_full = lambda x, per=None: TS.metrics(x if per is None else x.loc[per[0]:per[1]])["Sharpe（绝对）"]
    srv = lambda a: a.mean() / a.std() * np.sqrt(252)
    oidx = np.where(om.to_numpy())[0]; BI = block_idx(len(oidx), 10, 2000, 0)
    refo = portB.to_numpy()[oidx]; refb = np.array([srv(refo[r]) for r in BI])
    print(f"\n[B SOTA v5①(CLEAN+dur_rate,linear PPP)] 整体 Sharpe:全19-26={S_full(portB):.3f} "
          f"dev19-22={S_full(portB,('2019','2022')):.3f} test23-26={S_full(portB,('2023','2026')):.3f} "
          f"(复现部署 tearsheet_v5 ①v5 全2.260/dev1.706/test2.877)", flush=True)

    jobs = {f"+{c}": [c] for c in allcols}
    jobs.update({f"[族]{fam}": cols for fam, cols in FAMS.items()})
    jobs["[全部]"] = allcols
    rows, deltas, boots = [], {}, {}
    for i, (nm, cols) in enumerate(jobs.items()):
        x = v5port(base + cols); xo = x.to_numpy()[oidx]
        dsr = srv(xo) - srv(refo); db = np.array([srv(xo[r]) for r in BI]) - refb
        deltas[nm], boots[nm] = dsr, db
        rows.append(dict(方案=nm, 全SR=S_full(x), dev=S_full(x, ("2019", "2022")), test=S_full(x, ("2023", "2026")),
                         ΔSR_oos=dsr, lo=np.percentile(db, 2.5), hi=np.percentile(db, 97.5)))
        if (i + 1) % 6 == 0:
            print(f"  ...{i+1}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    cen = np.column_stack([boots[n] - deltas[n] for n in jobs]); mx = cen.max(axis=1)
    R = pd.DataFrame(rows); R["p_RW"] = [float(np.mean(mx >= deltas[n])) for n in jobs]
    R = R.sort_values("全SR", ascending=False)
    print(f"\n=== 整体 SOTA v5 Sharpe,加入各因子后（配置①;全SR=2019-26 绝对 Sharpe;ΔSR_oos 与 RW 在 OOS2021-26;B 全={S_full(portB):.3f}）===")
    print(R.to_string(index=False))
    win = R[(R.lo > 0) & (R.ΔSR_oos >= 0.15) & (R.p_RW < 0.05)]
    print(f"\n过全部判据(ΔSR_oos≥0.15 且 CI 下界>0 且 RW p<0.05):{list(win.方案) if len(win) else '无'}")
    R.to_csv(TAB / "sota_v5_factors.csv", index=False)
    print(f"总耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
