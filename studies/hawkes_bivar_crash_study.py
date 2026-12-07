"""双变量买/卖订单流 Hawkes:谱半径 + 买卖自激不对称,能否领先"拉升后崩盘"
—— docs/PROPOSAL_hawkes_endogeneity_crash.md §round2(预注册)。
单变量池化 η 给了干净否定;本轮拆方向:ρ=谱半径(含买卖互激发的系统临界),
A=η_bb−η_ss(买自激 vs 卖自激)。假设:拉升=买自激主导(A>0),崩盘=卖自激接管(A 翻负)/ρ→1。
用 svt 原始 sweeps(带 aggressor+volume),svt 口径的 fit_bivariate。
python3 hawkes_bivar_crash_study.py
"""
from __future__ import annotations

import os
import sys
import warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quantkit.data import svt as SVT
from quantkit.stats import hawkes_bivar as HB
from hawkes_endogeneity_crash_study import build_panel

TAB = Path("../outputs/tables") if Path("../outputs/tables").exists() else Path("outputs/tables")
CACHE = Path("outputs/full/hawkes_bivar_cache"); CACHE.mkdir(parents=True, exist_ok=True)

REFIT = 200       # 每 200 个 sweep 重拟一次
WIN = 300         # 滚动窗口(sweeps)
MIN_SWEEPS = 120  # 跳过太稀的 symbol-day
FWD_BARS = 10


def rolling_bivariate():
    """逐 symbol-day 滚动双变量拟合,带进度打印 + 增量 checkpoint(可断点续跑)。"""
    cache = CACHE / "rolling_fits.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    sw = pd.read_parquet(SVT.svt_root() / "sweeps.parquet")
    sw = sw.dropna(subset=["ts_start_us", "aggressor"])
    sw["is_sell"] = (sw["aggressor"].astype(str).str.upper() == "SELL")
    sw["date"] = sw["session_date"].astype(str)
    groups = list(sw.groupby(["symbol", "date"], sort=False))
    rows = []
    done = 0
    for (sym, date), g in groups:
        g = g.sort_values("ts_start_us")
        t = g["ts_start_us"].to_numpy(); sell = g["is_sell"].to_numpy()
        n = len(g)
        done += 1
        if n < MIN_SWEEPS:
            continue
        for end in range(HB.MIN_EVENTS, n + 1, REFIT):
            lo = max(0, end - WIN)
            r = HB.fit_bivariate(t[lo:end], sell[lo:end])   # 单位权重(匹配池化 η 口径;size 权重会把激发尺度冲垮)
            if not r.get("ok"):
                continue
            rows.append(dict(symbol=sym, date=date, ts_us=int(t[end - 1]),
                             rho=r["spectral_radius"], eta_bb=r["eta_bb"], eta_ss=r["eta_ss"],
                             eta_bs=r["eta_bs"], eta_sb=r["eta_sb"], n_buy=r["n_buy"], n_sell=r["n_sell"]))
        if done % 50 == 0:
            print(f"  ...{done}/{len(groups)} symbol-day,累计 {len(rows)} 次拟合", flush=True)
            pd.DataFrame(rows).to_parquet(cache)  # checkpoint
    F = pd.DataFrame(rows)
    F.to_parquet(cache)
    return F


def merge_to_panel(P, F):
    """把双变量 ρ/η 按 (symbol,date) 内最近 ts 合并到价格面板 P 的每根 bar。"""
    F = F.copy(); F["A"] = F["eta_bb"] - F["eta_ss"]
    out = []
    for (sym, date), g in P.groupby(["symbol", "date"], sort=False):
        f = F[(F.symbol == sym) & (F.date == date)].sort_values("ts_us")
        g = g.sort_values("bar_ts_us")
        if f.empty:
            continue
        idx = np.searchsorted(f["ts_us"].to_numpy(), g["bar_ts_us"].to_numpy(), side="right") - 1
        ok = idx >= 0
        gg = g[ok].copy(); fi = f.iloc[idx[ok]]
        for col in ["rho", "eta_bb", "eta_ss", "eta_bs", "eta_sb", "A"]:
            gg[col] = fi[col].to_numpy()
        out.append(gg)
    return pd.concat(out, ignore_index=True)


def main():
    P, M = build_panel()
    print(f"面板 {len(M)} symbol-day;crash {int((M.cls=='crash').sum())} / held {int((M.cls=='held').sum())}")
    print("滚动双变量拟合中(每 100 sweep,窗口 400)...")
    F = rolling_bivariate()
    n0 = len(F)
    ecols = ["rho", "eta_bb", "eta_ss", "eta_bs", "eta_sb"]
    F = F[np.isfinite(F[ecols]).all(axis=1)]
    F = F[(F.rho >= 0) & (F.rho <= 2) & (F[["eta_bb", "eta_ss", "eta_bs", "eta_sb"]].abs() <= 3).all(axis=1)]
    print(f"  双变量拟合 {n0} 次,过滤退化/发散后 {len(F)} 次({100*(n0-len(F))/n0:.1f}% 丢弃),覆盖 {F.groupby(['symbol','date']).ngroups} 个 symbol-day")
    print(f"  谱半径分布:中位 {F.rho.median():.3f}  p90 {F.rho.quantile(.9):.3f}  ρ≥1 占比 {(F.rho>=1).mean():.3f}")
    PM = merge_to_panel(P, F)

    # H1b 峰对齐:ρ 与 A 在 crash vs held
    print("\n" + "=" * 100 + "\nH1b 峰对齐:谱半径 ρ 与 买卖不对称 A=η_bb−η_ss(crash vs held)\n" + "=" * 100)
    rows = []
    for cls in ("crash", "held"):
        sub = PM[PM.cls == cls]
        for tau in range(-20, 21, 4):
            v = sub[sub.bars_to_peak == tau]
            rows.append(dict(cls=cls, tau=tau, rho=v.rho.mean(), A=v.A.mean(), n=len(v)))
    T = pd.DataFrame(rows)
    piv = T.pivot(index="tau", columns="cls", values=["rho", "A"])
    print(piv.round(3).to_string())

    def pre(cls, col, w=(-10, 0)):
        s = PM[(PM.cls == cls) & (PM.bars_to_peak.between(*w))]
        return s.groupby(["symbol", "date"])[col].mean().dropna()
    rng = np.random.default_rng(0)
    for col in ("rho", "A"):
        cr, hd = pre("crash", col), pre("held", col)
        diff = cr.mean() - hd.mean()
        boot = [rng.choice(cr, len(cr)).mean() - rng.choice(hd, len(hd)).mean() for _ in range(5000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"  峰前[-10,0] {col}: crash={cr.mean():+.3f} held={hd.mean():+.3f} 差={diff:+.3f} "
              f"CI=[{lo:+.3f},{hi:+.3f}] {'显著' if (lo>0 or hi<0) else '含0'}")

    # H2b 买卖自激翻转:A 峰前 vs 峰后(crash 是否 A 由正翻负)
    print("\n" + "=" * 100 + "\nH2b 买卖自激翻转:A=η_bb−η_ss 峰前[-5,0] vs 峰后[1,5]\n" + "=" * 100)
    for cls in ("crash", "held"):
        sub = PM[PM.cls == cls]
        a_pre = sub[sub.bars_to_peak.between(-5, 0)].groupby(["symbol", "date"]).A.mean().dropna()
        a_post = sub[sub.bars_to_peak.between(1, 5)].groupby(["symbol", "date"]).A.mean().dropna()
        j = pd.concat([a_pre.rename("pre"), a_post.rename("post")], axis=1).dropna()
        d = (j.post - j.pre)
        boot = [rng.choice(d, len(d)).mean() for _ in range(5000)] if len(d) else [np.nan]
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        print(f"  {cls}: A_pre={j.pre.mean():+.3f} A_post={j.post.mean():+.3f} ΔA={d.mean():+.3f} "
              f"CI=[{lo:+.3f},{hi:+.3f}] (n={len(d)}) {'显著翻转' if (hi<0) else ''}")

    # H3b 增量预测:控住 runup 后 ρ、A 是否预测未来回撤
    print("\n" + "=" * 100 + "\nH3b 增量预测:控住 runup 后 ρ / A 预测未来 10min 最大回撤\n" + "=" * 100)
    from hawkes_endogeneity_crash_study import _cluster_boot_coef
    d = PM.dropna(subset=["fwd_dd", "rho", "A", "runup_so_far"]).copy()
    d = d[d.runup_so_far > 0]
    d["daykey"] = d.symbol + "|" + d.date
    d["logvol"] = np.log1p(d.session_volume.fillna(0))
    d["fwd_dd_bp"] = d.fwd_dd * 1e4
    base = _cluster_boot_coef(d, "fwd_dd_bp", ["runup_so_far", "logvol"])
    full = _cluster_boot_coef(d, "fwd_dd_bp", ["runup_so_far", "logvol", "rho", "A"])
    print(f"  样本 {len(d)} bar / {d.daykey.nunique()} symbol-day;基准 R²={base['_r2']:.5f} 全 R²={full['_r2']:.5f} ΔR²={full['_r2']-base['_r2']:.5f}")
    for c in ("rho", "A"):
        r = full[c]; sig = r['lo'] > 0 or r['hi'] < 0
        print(f"    {c}: coef={r['coef']:+.2f}bp CI=[{r['lo']:+.2f},{r['hi']:+.2f}] {'显著' if sig else '含0'}")

    T.to_csv(TAB / "hawkes_bivar_h1_peak_aligned.csv", index=False)
    print("\n小结:若 ρ 峰前更近 1 且 A 在 crash 从正翻负、且控 runup 后有增量 => 双变量翻案;否则与池化一致,否定。")


if __name__ == "__main__":
    main()
