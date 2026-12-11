"""QQQ/TQQQ 持续性订单流(主动 sweep)多元 Hawkes —— docs/PROPOSAL_tqqq_leadlag_exec.md §round5b(预注册)。
弃用稀有跳价,改用主动成交 sweep 流(每天数千);4 维 {QQQ买,QQQ卖,TQQQ买,TQQQ卖}。
  R1 非参事件互相关图:QQQ买→TQQQ买、QQQ卖→TQQQ卖 的传导强度与时间尺度(执行延迟)
  R2 双变量 Hawkes(逐日):QQQ买→TQQQ买 分支比 n 与响应时间 1/β
服务实盘:QQQ 流领先 TQQQ 多少、多快 => TQQQ 子单择时。
python3 flow_hawkes_study.py
"""
from __future__ import annotations
import os, sys, warnings
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ.setdefault(_v,"1")
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from quantkit.data import mdrec_sweeps as SW
from quantkit.data import mdrec
from quantkit.stats import hawkes_multivar as HM

TAB = Path("../outputs/tables") if Path("../outputs/tables").exists() else Path("outputs/tables")
CACHE = Path("outputs/full/flow_cache"); CACHE.mkdir(parents=True, exist_ok=True)


def build():
    cache = CACHE / "sweeps.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return {k: z[k].item() for k in z.files}
    S = {}
    for code, tag in [("US.QQQ", "Q"), ("US.TQQQ", "T")]:
        for side in ("BUY", "SELL"):
            S[f"{tag}{side[0]}"] = SW.sweep_times(code, side)   # QB,QS,TB,TS
    np.savez(cache, **{k: np.array(v, dtype=object) for k, v in S.items()})
    return S


def rate(streams):
    n = sum(len(v) for v in streams.values()); d = len(streams)
    return n, (n / d if d else 0)


def main():
    S = build()
    print("每天主动 sweep 数(gap=%.1fs):" % SW.GAP_S)
    for k in ("QB", "QS", "TB", "TS"):
        n, pd_ = rate(S[k]); print(f"  {k}: {n} sweeps / {len(S[k])}天 = {pd_:.0f}/天")

    # ---- R1 非参互相关图:source QQQ 同向流 -> target TQQQ 同向流 ----
    print("\n" + "="*92 + "\nR1 事件互相关图(QQQ 同向 sweep -> TQQQ 同向 sweep;tau>0 = TQQQ 在 QQQ 之后)\n" + "="*92)
    edges = np.arange(-5, 5.0001, 0.25)
    centers = 0.5*(edges[:-1]+edges[1:])
    rows = []
    for side, qk, tk in [("买", "QB", "TB"), ("卖", "QS", "TS")]:
        tq, Tq = SW.pooled(S[qk]); tt, _ = SW.pooled(S[tk])
        g = HM.event_cross_correlogram(tq, tt, Tq, edges)
        asy = HM.correlogram_asymmetry(g, edges)
        peak = centers[np.nanargmax(g)]
        print(f"  [{side}] QQQ事件={len(tq)} TQQQ事件={len(tt)};互相关峰 lag={peak:+.2f}s;"
              f"净lead(反对称,>0=QQQ领先)={asy['net_lead']:+.4f};同步峰(common)={asy['sym_peak_mass']:+.4f}")
        for c, gg, a in zip(centers, g, asy['anti']):
            if -1.0 <= c <= 1.0 and abs(c) > 0.12:
                rows.append(dict(side=side, tau=round(c,2), g=round(gg,4), anti=round(a,4)))
    R = pd.DataFrame(rows)
    print("  近端(|tau|<=1s)互相关明细:")
    print(R.pivot_table(index='tau', columns='side', values=['g','anti']).round(4).to_string())
    R.to_csv(TAB / "flow_hawkes_r1_correlogram.csv", index=False)

    # ---- R2 逐日双变量 Hawkes(买流,轻量:每日最多 2500 事件、maxiter 受限)----
    print("\n" + "="*92 + "\nR2 逐日双变量 Hawkes(买流,轻量):n[TQQQ<-QQQ] 交叉激发 + 响应时间 1/β\n" + "="*92)
    days = sorted(set(S["QB"]) & set(S["TB"]))
    res = []
    for d in days:
        tq = S["QB"][d]; tt = S["TB"][d]
        if len(tq) < 60 or len(tt) < 60: continue
        tq = tq[:2500]; tt = tt[:2500]
        T = max(tq.max(), tt.max()) + 1.0
        try:
            fit = HM.fit_bivar_hawkes_full(tq, tt, T, beta_bounds=(0.1, 100.0), maxiter=1200)
        except TypeError:
            fit = HM.fit_bivar_hawkes_full(tq, tt, T, beta_bounds=(0.1, 100.0))
        except Exception:
            continue
        rt = fit.response_time()
        res.append(dict(day=d, n_TB_QB=fit.n[1,0], n_QB_TB=fit.n[0,1], rt_TB_QB=rt[1,0]))
    D = pd.DataFrame(res)
    if len(D):
        asym = (D.n_TB_QB - D.n_QB_TB); rng = np.random.default_rng(0)
        boot = [rng.choice(asym.values, len(asym)).mean() for _ in range(5000)]; lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"  {len(D)}天 中位:QQQ买->TQQQ买 n[TB<-QB]={D.n_TB_QB.median():.3f}(1/β中位{D.rt_TB_QB.median():.2f}s);"
              f"反向 n[QB<-TB]={D.n_QB_TB.median():.3f}")
        print(f"  交叉不对称 n[TB<-QB]-n[QB<-TB] 均值={asym.mean():+.3f} CI=[{lo:+.3f},{hi:+.3f}] {'QQQ买更能激发TQQQ买' if lo>0 else '含0'}")
        D.to_csv(TAB / "flow_hawkes_r2_bivariate_daily.csv", index=False)

    # ---- R3 执行回测:QQQ 主动 sweep 后 TQQQ 未来 mid 移动(择时信息量)----
    print("\n" + "="*92 + "\nR3 执行信息量:QQQ 买/卖 sweep 后 TQQQ 未来 τ 秒 mid 移动(bp),vs 无条件基线\n" + "="*92)
    tkT = mdrec.ticks("US.TQQQ"); tkT["ts"] = pd.to_datetime(tkT["ts"])
    def prevtick(tt, pp, q):
        i = np.searchsorted(tt, q, side="right") - 1; out = np.full(len(q), np.nan); ok = i >= 0; out[ok] = pp[i[ok]]; return out
    rows = []
    for side, qk in [("买", "QB"), ("卖", "QS")]:
        per_tau = {}
        for d in sorted(S[qk]):
            g = tkT[tkT.day == d]
            if len(g) < 500: continue
            day_open = pd.Timestamp(f"{d} 09:30:00")
            tsec = (g["ts"] - day_open).dt.total_seconds().to_numpy(); px = g["price"].to_numpy()
            ev = S[qk][d]; ev = ev[(ev > 1) & (ev < 23000)]
            if len(ev) == 0: continue
            rng = np.random.default_rng(0); base_t = rng.uniform(1, 23000, 3000)
            for tau in (0.25, 0.5, 1.0, 2.0):
                p0 = prevtick(tsec, px, ev); p1 = prevtick(tsec, px, ev + tau)
                r = np.log(p1 / p0); r = r[np.isfinite(r)]
                b0 = prevtick(tsec, px, base_t); b1 = prevtick(tsec, px, base_t + tau)
                rb = np.log(b1 / b0); rb = rb[np.isfinite(rb)]
                per_tau.setdefault(tau, []).append((r.mean() - rb.mean()) * 1e4)   # 逐日超额 bp
        for tau, vals in per_tau.items():
            v = np.array(vals); rng = np.random.default_rng(1)
            bt = [rng.choice(v, len(v)).mean() for _ in range(5000)]; lo, hi = np.percentile(bt, [2.5, 97.5])
            rows.append(dict(side=side, tau=tau, excess_bp=v.mean(), lo=lo, hi=hi, sig=bool(lo>0 or hi<0)))
    R3 = pd.DataFrame(rows)
    print(R3.round(3).to_string(index=False))
    print("  (买 sweep 后 TQQQ 应上行=正;卖 sweep 后应下行=负。差值=用 QQQ 流给 TQQQ 子单择时的方向信息量)")
    R3.to_csv(TAB / "flow_hawkes_r3_execution.csv", index=False)


if __name__ == "__main__":
    main()
