"""订单流内生性 η→1 能否领先"大幅拉升后的崩盘"(港股小票 L2)
—— docs/PROPOSAL_hawkes_endogeneity_crash.md(预注册)。替换做错的 PR #7。
用 svt 在线估计的订单流 Hawkes 分支比 η(sweep-start 事件流),33 天 HK 小票 feature_bars。
  H1 峰对齐事件研究:crash 峰前 η 是否比 held(拉升未崩)更高/更近 1
  H2 增量预测:控住 runup 后,η 是否仍能预测未来 10min 最大回撤(核心判据)
  H3/机制:峰后 η 动态 + broker 集中度/净派发
python3 hawkes_endogeneity_crash_study.py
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

TAB = Path("../outputs/tables") if Path("../outputs/tables").exists() else Path("outputs/tables")

RUNUP_MIN = 0.08       # 拉升门槛
CRASH_DD = -0.05       # 崩盘:峰后回撤 <= 此
HELD_DD = -0.03        # 拉升未崩:峰后回撤 > 此
FWD_BARS = 10          # 未来回撤窗口(bar=60s => 10min)
ETA_CRIT = 0.95        # "逼近 1" 的临界带


def build_panel():
    df = SVT.load_feature_bars()
    df = df.dropna(subset=["mid"]).copy()
    df = df[df["mid"] > 0]
    out = []
    meta = []
    for (sym, date), g in df.groupby(["symbol", "date"], sort=False):
        g = g.sort_values("bar_ts_us").reset_index(drop=True)
        if len(g) < 30:
            continue
        mid = g["mid"].to_numpy()
        day_open = mid[0]
        ipk = int(np.argmax(mid)); day_high = mid[ipk]
        post = mid[ipk:]
        post_high_dd = post.min() / day_high - 1.0
        runup = day_high / day_open - 1.0
        g["runup_so_far"] = mid / day_open - 1.0
        # 未来 FWD_BARS 的最大回撤(含当根之后)
        fdd = np.full(len(g), np.nan)
        for i in range(len(g)):
            j = min(len(g), i + 1 + FWD_BARS)
            if j > i + 1:
                fdd[i] = post_min = mid[i + 1:j].min() / mid[i] - 1.0
        g["fwd_dd"] = fdd
        if runup >= RUNUP_MIN and post_high_dd <= CRASH_DD:
            cls = "crash"
        elif runup >= RUNUP_MIN and post_high_dd > HELD_DD:
            cls = "held"
        else:
            cls = "normal"
        g["cls"] = cls; g["peak_i"] = ipk
        g["bars_to_peak"] = np.arange(len(g)) - ipk
        out.append(g)
        meta.append(dict(symbol=sym, date=date, bars=len(g), runup=runup,
                          post_high_dd=post_high_dd, cls=cls,
                          eta_max=np.nanmax(g["hawkes_eta"]), peak_min=day_high))
    P = pd.concat(out, ignore_index=True)
    M = pd.DataFrame(meta)
    return P, M


def h1_peak_aligned(P, M):
    print("\n" + "=" * 100 + "\nH1 峰对齐事件研究:crash vs held 的峰前 η(τ=min relative to peak)\n" + "=" * 100)
    rows = []
    for cls in ("crash", "held"):
        sub = P[P.cls == cls]
        for tau in range(-20, 21, 2):
            v = sub[sub.bars_to_peak == tau]["hawkes_eta"].dropna()
            rows.append(dict(cls=cls, tau_min=tau, eta_mean=v.mean(), n=len(v)))
    T = pd.DataFrame(rows).pivot(index="tau_min", columns="cls", values="eta_mean")
    print(T.round(3).to_string())
    # 峰前 [-10,0] 窗口的 η:crash vs held,按 symbol-day 聚类 bootstrap 差值
    def preavg(cls):
        s = P[(P.cls == cls) & (P.bars_to_peak.between(-10, 0))]
        return s.groupby(["symbol", "date"])["hawkes_eta"].mean().dropna()
    cr = preavg("crash"); hd = preavg("held")
    rng = np.random.default_rng(0)
    diff = cr.mean() - hd.mean()
    boot = [rng.choice(cr, len(cr)).mean() - rng.choice(hd, len(hd)).mean() for _ in range(5000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"  峰前[-10,0]min 平均 η:crash={cr.mean():.3f}(n={len(cr)}) held={hd.mean():.3f}(n={len(hd)})  "
          f"差={diff:+.3f} 95%CI=[{lo:+.3f},{hi:+.3f}] {'显著' if (lo>0 or hi<0) else '含0'}")
    T.to_csv(TAB / "hawkes_endo_h1_peak_aligned.csv")
    return dict(diff=diff, ci=(lo, hi), crash_pre=cr.mean(), held_pre=hd.mean())


def _cluster_boot_coef(d, yname, xcols, key="daykey", B=2000):
    """按 symbol-day 聚类 bootstrap 的 OLS 系数 CI(向量化:预存每日行下标,抽日拼下标)。"""
    import numpy.linalg as la
    X = np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in xcols])
    y = d[yname].to_numpy(float)
    base, *_ = la.lstsq(X, y, rcond=None)
    codes = d[key].to_numpy()
    keys = pd.unique(codes)
    pos = {k: np.where(codes == k)[0] for k in keys}
    rng = np.random.default_rng(0)
    draws = np.empty((B, X.shape[1]))
    for b in range(B):
        samp = rng.choice(keys, len(keys), replace=True)
        rows = np.concatenate([pos[k] for k in samp])
        beta, *_ = la.lstsq(X[rows], y[rows], rcond=None)
        draws[b] = beta
    res = {}
    for i, c in enumerate(["const"] + xcols):
        lo, hi = np.percentile(draws[:, i], [2.5, 97.5])
        res[c] = dict(coef=float(base[i]), lo=float(lo), hi=float(hi))
    # 增量 R²(点估计)
    yhat = X @ base
    res["_r2"] = 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)
    return res


def h2_incremental_prediction(P):
    print("\n" + "=" * 100 + "\nH2 增量预测(核心):控住 runup 后 η 是否仍预测未来 10min 最大回撤\n" + "=" * 100)
    d = P.dropna(subset=["fwd_dd", "hawkes_eta", "runup_so_far"]).copy()
    # 只在"拉升中"的 bar 上检验(runup_so_far>0),崩盘前兆问题本就只在涨了之后才有意义
    d = d[d.runup_so_far > 0.0]
    d["daykey"] = d.symbol + "|" + d.date
    d["eta"] = d.hawkes_eta
    d["logvol"] = np.log1p(d.session_volume.fillna(0))
    d["fwd_dd_bp"] = d.fwd_dd * 1e4
    print(f"  样本:{len(d)} 个拉升中 bar,{d.daykey.nunique()} 个 symbol-day")
    base = _cluster_boot_coef(d, "fwd_dd_bp", ["runup_so_far", "logvol"])
    full = _cluster_boot_coef(d, "fwd_dd_bp", ["runup_so_far", "logvol", "eta"])
    print(f"  基准(y ~ runup + logvol)R²={base['_r2']:.5f}:")
    for c in ["runup_so_far", "logvol"]:
        r = base[c]; print(f"    {c:14s} coef={r['coef']:+.2f}bp CI=[{r['lo']:+.2f},{r['hi']:+.2f}]")
    print(f"  加入 η(y ~ runup + logvol + η)R²={full['_r2']:.5f}  增量ΔR²={full['_r2']-base['_r2']:.5f}:")
    for c in ["runup_so_far", "logvol", "eta"]:
        r = full[c]; print(f"    {c:14s} coef={r['coef']:+.2f}bp CI=[{r['lo']:+.2f},{r['hi']:+.2f}]")
    eta_r = full["eta"]
    sig = eta_r["lo"] > 0 or eta_r["hi"] < 0
    print(f"  => η 的增量:系数 {eta_r['coef']:+.1f}bp/单位η,聚类 bootstrap 95%CI=[{eta_r['lo']:+.1f},{eta_r['hi']:+.1f}] "
          f"{'控住 runup 后仍显著' if sig else '控住 runup 后不显著(η 只是大涨的伴生)'}")
    print(f"  (η 系数为负 = η 越高未来回撤越深,符合'临界→崩盘'方向)")

    # logistic:P(未来10min回撤<-5% | runup, [+eta])  —— 增量 AUC
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    d["label"] = (d.fwd_dd <= CRASH_DD).astype(int)
    days = d.daykey.unique()
    rng = np.random.default_rng(1)
    dev_days = set(rng.choice(days, int(len(days) * 0.6), replace=False))
    tr = d[d.daykey.isin(dev_days)]; te = d[~d.daykey.isin(dev_days)]
    if tr.label.nunique() > 1 and te.label.nunique() > 1:
        Xtr_b = tr[["runup_so_far", "logvol"]]; Xte_b = te[["runup_so_far", "logvol"]]
        Xtr_f = tr[["runup_so_far", "logvol", "eta"]]; Xte_f = te[["runup_so_far", "logvol", "eta"]]
        auc_b = roc_auc_score(te.label, LogisticRegression(max_iter=1000).fit(Xtr_b, tr.label).predict_proba(Xte_b)[:, 1])
        auc_f = roc_auc_score(te.label, LogisticRegression(max_iter=1000).fit(Xtr_f, tr.label).predict_proba(Xte_f)[:, 1])
        print(f"  logistic 样本外 AUC:仅 runup+vol={auc_b:.3f};加 η={auc_f:.3f};增量 ΔAUC={auc_f-auc_b:+.3f}")
    pd.DataFrame([dict(var=c, **full[c]) for c in full if c != "_r2"]).to_csv(TAB / "hawkes_endo_h2_incremental.csv", index=False)
    return dict(eta_coef=eta_r["coef"], eta_ci=(eta_r["lo"], eta_r["hi"]), sig=sig)


def h3_mechanism(P):
    print("\n" + "=" * 100 + "\nH3/机制:峰后 η 动态 + broker 集中度/净派发(crash vs held)\n" + "=" * 100)
    rows = []
    for cls in ("crash", "held"):
        sub = P[P.cls == cls]
        pre = sub[sub.bars_to_peak.between(-5, 0)]
        post = sub[sub.bars_to_peak.between(1, 5)]
        rows.append(dict(cls=cls,
                         eta_pre=pre.hawkes_eta.mean(), eta_post=post.hawkes_eta.mean(),
                         d_eta_post=post.d_eta.mean(),
                         top5_pre=pre.conc_broker_top5_share.mean(), top5_post=post.conc_broker_top5_share.mean(),
                         distnet_pre=pre.dist_directional_net.mean(), distnet_post=post.dist_directional_net.mean()))
    T = pd.DataFrame(rows)
    print(T.round(3).to_string(index=False))
    print("  解读:crash 若 eta_post<eta_pre(η 崩塌)且 distnet_post 明显为负(净派发),即'顶部临界→派发→崩盘'")
    T.to_csv(TAB / "hawkes_endo_h3_mechanism.csv", index=False)
    return T


def main():
    P, M = build_panel()
    names = SVT.symbol_names()
    nd = M.date.nunique(); ns = M.symbol.nunique()
    print(f"面板:{nd} 个交易日 × {ns} 个标的 = {len(M)} 个 symbol-day,{len(P)} 根 bar")
    vc = M.cls.value_counts().to_dict()
    print(f"情境分布:{vc}")
    cr = M[M.cls == "crash"].sort_values("post_high_dd")
    print("\n崩盘情境(runup≥8% 且峰后回撤≤−5%):")
    show = cr.assign(name=cr.symbol.map(lambda s: names.get(s, "")))[
        ["date", "symbol", "name", "runup", "post_high_dd", "eta_max"]]
    print(show.round(3).to_string(index=False))

    h1 = h1_peak_aligned(P, M)
    h2 = h2_incremental_prediction(P)
    h3 = h3_mechanism(P)

    print("\n" + "=" * 100 + "\n总结\n" + "=" * 100)
    print(f"H1 峰前 η:crash={h1['crash_pre']:.3f} vs held={h1['held_pre']:.3f},差 {h1['diff']:+.3f} "
          f"CI={tuple(round(x,3) for x in h1['ci'])}")
    print(f"H2 控住 runup 后 η 增量系数 {h2['eta_coef']:+.1f}bp CI={tuple(round(x,1) for x in h2['eta_ci'])} "
          f"=> {'η 有独立前兆信息' if h2['sig'] else 'η 控住 runup 后无增量'}")


if __name__ == "__main__":
    main()
