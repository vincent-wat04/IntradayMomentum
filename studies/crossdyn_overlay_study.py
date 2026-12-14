"""任务2 续:显著性 + 策略级验证 —— docs/PROPOSAL_crossdyn_factors.md。
(H1-sig) 跨资产集中度的增量 OOS 误差下降是否显著:配对平方误差差的 block-bootstrap + DM。
(H2) 因子 → Sleeve 单位敞口 edge:ewma 因子预测 Sleeve 次日单位收益(IC、五分位价差)。
(H4) 策略级:把 sys 因子加进 core 的波动信号,core vol-management 的 ΔSharpe/回撤(任务1教训:预测准≠Sharpe好)。
python3 studies/crossdyn_overlay_study.py
"""
from __future__ import annotations
import os, sys, warnings
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import numpy.linalg as la

sys.path.insert(0, str(Path(__file__).resolve().parent))
from etft.data.store import raw_yahoo
from quantkit.backtest.daily import causal_percentile, rv_weight, leg_return
from quantkit.stats import microstructure_daily as MD
import crossdyn_factor_study as CF

TAB = CF.TAB
OOS_Y = 2021


def sharpe(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else np.nan


def mdd(x):
    eq = (1 + pd.Series(x).fillna(0)).cumprod(); return float((eq / eq.cummax() - 1).min())


def wf_pred(y, Xcols, df, start=OOS_Y, embargo=5):
    d = pd.concat([y.rename("y"), df[Xcols]], axis=1).dropna()
    pred = pd.Series(index=d.index, dtype=float)
    for yr in range(start, int(d.index.year.max()) + 1):
        tr = d[d.index.year < yr]
        if len(tr) < 250:
            continue
        tr = tr.iloc[:-embargo]
        X = np.column_stack([np.ones(len(tr))] + [tr[c].to_numpy() for c in Xcols])
        beta, *_ = la.lstsq(X, tr["y"].to_numpy(), rcond=None)
        te = d[d.index.year == yr]
        Xte = np.column_stack([np.ones(len(te))] + [te[c].to_numpy() for c in Xcols])
        pred.loc[te.index] = Xte @ beta
    return pred


def h1_significance(f, est):
    print("== H1 显著性:跨资产集中度(sys_lam1,EWMA hl=10)增量于 HAR+VXN+RV21 的 OOS 误差下降 ==")
    df = est.copy()
    df["sys"] = MD.ewma_lag(f["sys_lam1"], 10).reindex(df.index)
    ctrl = ["lRV_d", "lRV_w", "lRV_m", "lvxn", "rv21pct"]
    for target in ["y1", "y5"]:
        y = df[target]
        p0 = wf_pred(y, ctrl, df); p1 = wf_pred(y, ctrl + ["sys"], df)
        d = pd.concat([y.rename("y"), p0.rename("p0"), p1.rename("p1")], axis=1).dropna()
        d = d[d.index.year >= OOS_Y]
        e0 = (d["y"] - d["p0"]) ** 2; e1 = (d["y"] - d["p1"]) ** 2
        dl = (e0 - e1).to_numpy()                       # >0 = 加因子后误差更小
        # block bootstrap 均值
        rng = np.random.default_rng(0); n = len(dl); bl = 20; nb = max(1, n // bl)
        bs = np.array([dl[np.concatenate([np.arange(s, s + bl) for s in rng.integers(0, n - bl, nb)])].mean()
                       for _ in range(5000)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        # Diebold-Mariano(HAC lag=10)
        dm, p = _dm(dl, lag=10)
        sig = "显著" if lo > 0 else "不显著"
        print(f"  {target}: 平均平方误差下降={dl.mean():+.5f}  boot95%CI=[{lo:+.5f},{hi:+.5f}] {sig};"
              f" DM t={dm:+.2f}(p={p:.3f}) n={n}")


def _dm(dl, lag=10):
    from scipy.stats import norm
    dbar = dl.mean(); n = len(dl)
    g0 = np.var(dl)
    s = g0
    for k in range(1, lag + 1):
        gk = np.cov(dl[k:], dl[:-k])[0, 1]
        s += 2 * (1 - k / (lag + 1)) * gk
    se = np.sqrt(s / n)
    t = dbar / se if se > 0 else 0.0
    return t, float(2 * (1 - norm.cdf(abs(t))))


def h2_sleeve_edge(f):
    print("\n== H2 因子 → Sleeve 单位敞口 edge(u=s_sig/e_sig,OOS)==")
    fp = TAB / "hf_vol_sleeve_impact.csv"
    if not fp.exists():
        print("  缺 hf_vol_sleeve_impact.csv(需先跑 Stage3);跳过"); return
    sl = pd.read_csv(fp, index_col=0, parse_dates=True)
    u = (sl["s_sig"] / sl["e_sig"]).replace([np.inf, -np.inf], np.nan).rename("u")
    rows = []
    for fac in ["resid_rv", "resid_rv_norm", "coupling_r2", "beta_gap", "leadlag",
                "refl_abs_letf", "ofi_gap", "sys_lam1"]:
        if fac not in f.columns:
            continue
        for H in [5, 10, 20]:
            x = MD.ewma_lag(f[fac], H).reindex(u.index)
            d = pd.concat([x.rename("x"), u], axis=1).dropna()
            d = d[d.index.year >= OOS_Y]
            if len(d) < 200:
                continue
            ic = d["x"].corr(d["u"], method="spearman")
            qs = pd.qcut(d["x"], 5, labels=False, duplicates="drop")
            spread = d["u"][qs == qs.max()].mean() - d["u"][qs == 0].mean()
            rows.append(dict(factor=fac, H=H, IC_spearman=ic, q5_q1_bp=spread * 1e4, n=len(d)))
    R = pd.DataFrame(rows).sort_values("IC_spearman", key=lambda s: s.abs(), ascending=False)
    print(R.round(3).to_string(index=False))


def h4_core_overlay(f, est):
    print("\n== H4 策略级:sys 因子加进 core 波动信号后的 core vol-management ΔSharpe/回撤 ==")
    px = raw_yahoo("QQQ")["close"]; px.index = pd.to_datetime(px.index).normalize()
    r = px.pct_change()
    df = est.copy(); df["sys"] = MD.ewma_lag(f["sys_lam1"], 10).reindex(df.index)
    # 两个次日 RV 预测:base=HAR;aug=HAR+sys。forecast-for-day-t = pred(行 t-1) => shift(1)
    yb = df["y1"]
    pb = wf_pred(yb, ["lRV_d", "lRV_w", "lRV_m"], df).shift(1)
    pa = wf_pred(yb, ["lRV_d", "lRV_w", "lRV_m", "sys"], df).shift(1)

    def w_from_forecast(pred):
        pct = causal_percentile(pred, 504)
        return (0.5 + 1.0 * (1.0 - pct)).reindex(px.index).fillna(1.0)

    w_dep = rv_weight(px)                      # 部署:RV21 百分位
    w_b = w_from_forecast(pb)
    w_a = w_from_forecast(pa)
    res = {}
    for name, w in [("部署RV21", w_dep), ("预测HAR", w_b), ("预测HAR+sys", w_a)]:
        ret = leg_return(w.reindex(px.index).fillna(1.0), r).dropna()
        ret = ret[ret.index.year >= OOS_Y]
        res[name] = ret
        print(f"  {name:<12} Sharpe={sharpe(ret):+.3f}  年化={ret.mean()*252*100:+5.1f}%  "
              f"日波动={ret.std()*100:.3f}%  MDD={mdd(ret)*100:+.1f}%")
    # ΔSharpe(aug − base)与(aug − 部署)block bootstrap
    for a, b in [("预测HAR+sys", "预测HAR"), ("预测HAR+sys", "部署RV21")]:
        x, y = res[a].align(res[b], join="inner")
        diff = sharpe(x) - sharpe(y)
        rng = np.random.default_rng(0); n = len(x); bl = 10; nb = max(1, n // bl)
        bs = np.array([sharpe(x.values[ix]) - sharpe(y.values[ix])
                       for ix in (np.concatenate([np.arange(s, s + bl) for s in rng.integers(0, n - bl, nb)])
                                  for _ in range(3000))])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        gate = "" if abs(diff) >= 0.15 else "  [噪声门槛下]"
        print(f"  ΔSharpe({a} − {b}) = {diff:+.3f}  95%CI=[{lo:+.3f},{hi:+.3f}]"
              f"  {'显著' if lo>0 or hi<0 else '含0'}{gate}")


def main():
    f = CF.build_factors()
    est = CF.vol_panel()
    h1_significance(f, est)
    h2_sleeve_edge(f)
    h4_core_overlay(f, est)


if __name__ == "__main__":
    main()
