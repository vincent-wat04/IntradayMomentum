"""聚焦:beta_gap(|β−3|,QQQ↔TQQQ 耦合破裂)在 PPP 里是真线索还是 19 路扫描的选择效应?
—— 稳健性(半衰期 5/10/20、原始 shift1)+ 与 CLEAN 特征的正交性 + 分腿机制。不是又一次撒网。
python3 studies/crossdyn_ppp_betagap.py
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
import sizing_sigma_feed as SF, unified_sizing_posthoc as P, trend_rv_sleeve_study as T, disp_pred_study as DP
from etft.intraday.bars import load_bars
from quantkit.stats import microstructure_daily as MD


def sr(x):
    x = pd.Series(x).dropna(); return float(x.mean() / x.std() * np.sqrt(252)) if x.std() > 0 else np.nan


def main():
    b = load_bars("QQQ"); days = b.days; yrs = days.year
    I = SF.build_inputs(b)
    L2, S2, GL, GS, keep, X, leg1 = (I[k] for k in ("L2", "S2", "GL", "GS", "keep", "X", "leg1"))
    dn = DP.targets(DP.Arr(b), 30).dn
    full = pd.Series(b.last_idx.to_numpy() >= 389, index=days); td = pd.Series(days.dayofweek != 0, index=days)
    sel = (td & full & X[P.CLEAN].notna().all(1) & dn.notna() & (days >= "2019-01-01")).to_numpy()
    om = pd.Series(sel & (yrs >= 2021), index=days); o = om.to_numpy()
    Lb = pd.Series((L2 * 1e4).to_numpy(), index=days); Sb = pd.Series((S2 * 1e4).to_numpy(), index=days)
    Eb = pd.Series((leg1 * 1e4).to_numpy(), index=days)

    def v3(k):
        kl = k.kl.where(om, 1.0).fillna(1.0); ks = k.ks.where(om, 1.0).fillna(1.0)
        return kl * L2 + ks * S2 - (kl * GL + ks * GS) * keep

    raw = pd.read_parquet(HERE.parent / "data_hf" / "crossdyn_ppp_factors.parquet")
    bg = raw["beta_gap"]
    variants = {
        "bg_ewma5": MD.ewma_lag(bg, 5), "bg_ewma10": MD.ewma_lag(bg, 10), "bg_ewma20": MD.ewma_lag(bg, 20),
        "bg_shift1": bg.shift(1), "bg_ma5_lag": bg.rolling(5).mean().shift(1),
    }
    X = X.copy()
    kB, _, _ = P.wf(X, Lb, Sb, Eb, sel, days, P.CLEAN); portB = leg1 + v3(kB); srB = sr(portB[o])
    print(f"[B 基线 CLEAN] OOS Sharpe={srB:.3f}\n")
    print("=== beta_gap 稳健性(CLEAN+bg 变体)===")
    for nm, s in variants.items():
        X["bg"] = s.reindex(days).ffill().bfill()
        k, co, _ = P.wf(X, Lb, Sb, Eb, sel, days, P.CLEAN + ["bg"])
        port = leg1 + v3(k)
        d, dist = T.boot_dsr(port[o], portB[o], nb=2000, L=10, seed=0); lo, hi = np.percentile(dist, [2.5, 97.5])
        print(f"  {nm:<12} ΔSR={sr(port[o])-srB:+.3f} CI[{lo:+.3f},{hi:+.3f}] "
              f"dev={sr(port[o&(yrs<=2022)])-sr(portB[o&(yrs<=2022)]):+.3f} test={sr(port[o&(yrs>=2023)])-sr(portB[o&(yrs>=2023)]):+.3f} "
              f"多{co[co.腿=='long'].bg.mean():+.2f}/空{co[co.腿=='short'].bg.mean():+.2f}")

    print("\n=== 正交性:ewma10(beta_gap) 与 CLEAN 特征的相关(sel 内)===")
    bgx = MD.ewma_lag(bg, 10).reindex(days).ffill().bfill()
    for c in P.CLEAN:
        print(f"  corr(bg, {c}) = {np.corrcoef(bgx[sel], X[c].fillna(0)[sel])[0,1]:+.3f}")

    print("\n=== 机制:beta_gap 分位 vs Sleeve 单位敞口日收益(OOS)===")
    u = ((L2 + S2) / I["e_vt"]).replace([np.inf, -np.inf], np.nan)
    df = pd.DataFrame({"bg": bgx, "u": u}).dropna(); df = df[df.index.year >= 2021]
    q = pd.qcut(df["bg"], 5, labels=["最低", "低", "中", "高", "最高"])
    g = df.groupby(q)["u"].agg(["mean", "std", "count"]); g["bp"] = g["mean"] * 1e4; g["SR"] = g["mean"] / g["std"] * np.sqrt(252)
    print(g[["bp", "SR", "count"]].round(2).to_string())


if __name__ == "__main__":
    main()
