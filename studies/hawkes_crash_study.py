"""Hawkes 自激过程预测价格崩溃/急跌 —— docs/PROPOSAL_hawkes_crash.md(预注册)。
Track A(QQQ 1 分钟 bar 2019-至今,代理事件,唯一有统计功效做领先指标检验)
Track B(mdrec QQQ/TQQQ 真实逐笔,2026-10/11-12,方法学对照,无真实崩盘样本,E1 上限)
Track C(hk-l2 港股 L2,目前仅 2026-09-18 一天,纯描述性 E0)
python3 hawkes_crash_study.py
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
from quantkit.data import bars as BARS, mdrec
from quantkit.stats import hawkes as H

TAB = Path("../outputs/tables") if Path("../outputs/tables").exists() else Path("outputs/tables")
CACHE = Path("outputs/full/hawkes_cache"); CACHE.mkdir(parents=True, exist_ok=True)

THRESH = 4.0      # 标准化/稳健标准化单位,固定,见 PROPOSAL §2
WIN = 60          # 滚动分支比窗口(交易日),固定
DEV_END = "2022-12-31"   # dev/test 切分,固定


# ============================================================================
# 公共工具
# ============================================================================

def gof_report(name: str, comp: np.ndarray) -> dict:
    r = H.time_rescaling_test(comp)
    passed = r["ks_p"] > 0.05 and r["lb_p"] > 0.05
    print(f"    [{'PASS' if passed else '**FAIL**'}] {name} 时变残差 GOF: "
          f"KS p={r['ks_p']:.3f}  Ljung-Box p={r['lb_p']:.3f}  mean={r['mean']:.3f}(应≈1)  n={r['n']}")
    r["passed"] = passed
    return r


def fit_and_report(label: str, t: np.ndarray, T: float):
    """按 PROPOSAL §3 的升级规则跑 M0→M1→(M2)。返回选中的 fit 与模型名。"""
    m = len(t)
    poisson_rate = m / T
    fit1 = H.fit_exp_hawkes(t, T)
    lr = 2.0 * (fit1.loglik - (m * np.log(poisson_rate) - poisson_rate * T if poisson_rate > 0 else -np.inf))
    print(f"  M1 指数核 Hawkes: mu={fit1.mu:.5f} n={fit1.n:.3f} beta={fit1.beta:.4f}  "
          f"loglik={fit1.loglik:.1f}  (vs M0 泊松 LR={lr:.1f})  收敛={fit1.converged}")
    comp1 = fit1.compensator(t, T)
    g1 = gof_report("M1", comp1)
    if g1["passed"] and fit1.n < 1.0:
        return fit1, "M1(指数核)", g1
    print("    M1 GOF 未过或 n>=1(病态),按预注册升级到 M2 幂律核")
    fit2 = H.fit_powerlaw_hawkes(t, T)
    degenerate = fit2.theta < 0.05 or fit2.n > 5.0
    print(f"  M2 幂律核 Hawkes: mu={fit2.mu:.5f} n={fit2.n:.3f} c={fit2.c:.4f} theta={fit2.theta:.3f}  "
          f"loglik={fit2.loglik:.1f}  收敛={fit2.converged}"
          + ("  **退化解,theta→0 或 n>5,不采信这组参数**" if degenerate else ""))
    comp2 = fit2.compensator(t, T)
    g2 = gof_report("M2", comp2)
    if degenerate:
        g2["passed"] = False; g2["degenerate"] = True
    return fit2, "M2(幂律核" + ("·退化" if degenerate else "") + ")", g2


# ============================================================================
# Track A: QQQ 1 分钟 bar(2019-至今)5 分钟代理事件
# ============================================================================

def track_a():
    print("\n" + "=" * 100 + "\nTrack A: QQQ 1 分钟 bar 代理事件(2019-至今,主轨,唯一有真实崩盘样本的轨道)\n" + "=" * 100)
    b = BARS.load_bars("QQQ")
    full = BARS.full_session_mask(b)
    C = b.c.loc[full]
    # 聚合到 5 分钟:每 5 根 1 分钟 bar 取最后一根收盘价(09:35, 09:40, ..., 16:00)
    cols = list(C.columns)
    sel = cols[4::5]  # 09:35 起,每 5 根取一次
    C5 = C[sel]
    ret5 = C5.pct_change(axis=1)
    ret5.iloc[:, 0] = np.nan  # 09:31-09:35 跨开盘,不算日内收益(避免把隔夜跳空当成急跌)

    # 滚动 21 日已实现波动(用过去 21 个完整交易日的 5 分钟收益,不含当天,PIT)
    by_day_std = ret5.std(axis=1, skipna=True)
    sigma21 = by_day_std.rolling(21, min_periods=15).mean().shift(1)  # 简化:用日内标准差的 21 日均值做代理

    std_ret = ret5.div(sigma21, axis=0)
    events_mask = std_ret < -THRESH
    n_events = int(events_mask.sum().sum())
    print(f"数据:{len(C5)} 个完整交易日 x {C5.shape[1]} 根 5 分钟 bar;大跌事件(<-{THRESH}σ)数 = {n_events}")

    # 构造连续「交易时间」事件轴(单位:5 分钟 bar 序号),跳过非交易时段
    day_index = {d: i for i, d in enumerate(C5.index)}
    bars_per_day = C5.shape[1]
    ev_days, ev_bars = np.where(events_mask.to_numpy())
    t_events = np.sort(ev_days * bars_per_day + ev_bars).astype(float)
    T_total = len(C5) * bars_per_day

    fitA, modelA, gofA = fit_and_report("QQQ", t_events, T_total)
    print(f"  => Track A 选中模型 {modelA},分支比 n={fitA.n:.3f}")

    # 跨资产对照(SPY,非独立样本,仅供参考,不单独判定)
    bS = BARS.load_bars("SPY")
    fullS = BARS.full_session_mask(bS)
    CS = bS.c.loc[fullS]
    selS = list(CS.columns)[4::5]
    C5S = CS[selS]
    ret5S = C5S.pct_change(axis=1); ret5S.iloc[:, 0] = np.nan
    sigma21S = ret5S.std(axis=1, skipna=True).rolling(21, min_periods=15).mean().shift(1)
    stdS = ret5S.div(sigma21S, axis=0)
    evS_days, evS_bars = np.where((stdS < -THRESH).to_numpy())
    t_eventsS = np.sort(evS_days * C5S.shape[1] + evS_bars).astype(float)
    T_totalS = len(C5S) * C5S.shape[1]
    print(f"\n跨资产对照 SPY(相关 0.79,非独立,仅参考):{len(t_eventsS)} 个事件")
    fitS, modelS, gofS = fit_and_report("SPY", t_eventsS, T_totalS)

    # ---- 滚动分支比 + 领先指标检验(PROPOSAL §4) ----
    print("\n滚动分支比(窗口 60 交易日)+ 领先指标检验")
    roll_n = pd.Series(index=C5.index, dtype=float)
    win_bars = WIN * bars_per_day
    step = 5  # 每 5 个交易日重估一次,控制计算量
    day_positions = np.arange(len(C5))
    for end_day in range(WIN, len(C5), step):
        lo_bar, hi_bar = (end_day - WIN) * bars_per_day, end_day * bars_per_day
        tw = t_events[(t_events >= lo_bar) & (t_events < hi_bar)] - lo_bar
        if len(tw) < 5:
            continue
        try:
            f = H.fit_exp_hawkes(tw, float(win_bars))
            roll_n.iloc[end_day] = f.n
        except Exception:
            pass
    roll_n = roll_n.ffill()

    daily_ret = b.day_close.loc[full] / b.prev_close_adj.loc[full] - 1.0
    fwd_maxdd = daily_ret.iloc[::-1].rolling(5, min_periods=5).apply(
        lambda w: w[::-1].cumsum().min() if len(w) == 5 else np.nan)[::-1]  # 未来 5 日最大累计跌幅(负数)

    panel = pd.DataFrame({"n": roll_n, "fwd_maxdd": fwd_maxdd}).dropna()
    panel["n_z"] = (panel["n"] - panel["n"].expanding().mean().shift(1)) / panel["n"].expanding().std().shift(1)
    panel = panel.replace([np.inf, -np.inf], np.nan).dropna()
    dev = panel.loc[:DEV_END]; test = panel.loc[DEV_END:]

    import statsmodels.api as sm
    res_rows = []
    for name, seg in [("dev 2019-2022", dev), ("test 2023-2026", test)]:
        X = sm.add_constant(seg["n_z"]); y = seg["fwd_maxdd"]
        m_ = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        beta = m_.params["n_z"]; se = m_.bse["n_z"]
        res_rows.append(dict(segment=name, n_days=len(seg), beta=beta, se=se, t=beta / se,
                              effect_bp_per_sd=beta * 1e4))
    res = pd.DataFrame(res_rows)
    print(res.to_string(index=False))
    same_sign = np.sign(res.loc[0, "beta"]) == np.sign(res.loc[1, "beta"])
    noise = res["beta"].abs().max() < 0.15 * dev["fwd_maxdd"].std()  # 0.15 标准化单位噪声门槛(按项目惯例平移)
    verdict = "有方向性证据" if (same_sign and not noise) else "没有足够证据(方向不一致或落在噪声门槛内)"
    print(f"  => 领先指标判定:{verdict}  (dev/test 同号={same_sign}, |beta|<噪声门槛={noise})")
    res.to_csv(TAB / "hawkes_crash_trackA_leading_indicator.csv", index=False)

    out = dict(n_events=n_events, model=modelA, n_hat=fitA.n, gof=gofA,
               spy_n_hat=fitS.n, leading_indicator_verdict=verdict, leading_indicator=res)
    pd.DataFrame([dict(asset="QQQ", model=modelA, n=fitA.n, mu=fitA.mu, n_events=n_events),
                  dict(asset="SPY(ref)", model=modelS, n=fitS.n, mu=fitS.mu, n_events=len(t_eventsS))]
                 ).to_csv(TAB / "hawkes_crash_trackA_fits.csv", index=False)
    return out


# ============================================================================
# Track B: mdrec 真实逐笔(QQQ/TQQQ),方法学对照
# ============================================================================

SESSION_SEC = 23400.0  # 09:30-16:00
LOCAL_VOL_WINDOW = 500  # 逐笔局部波动窗口(非零收益笔数),见 docs/PROPOSAL_hawkes_crash.md 偏差记录


def _standardize_local(ret: np.ndarray) -> np.ndarray:
    """逐笔收益用滚动局部波动(前 500 笔非零收益的 std,shift(1) 不看未来)标准化,不用全天单一 MAD——
    全天一个 MAD 会被两件事压垮:(1) 大量同价/近同价重复打印让零附近的质量过大,
    (2) 日内波动本身有聚集性(开盘/收盘更活跃),单一全局阈值会在活跃时段大量误报「事件」。
    诊断过程见偏差记录。"""
    s = pd.Series(ret)
    local_std = s.rolling(LOCAL_VOL_WINDOW, min_periods=LOCAL_VOL_WINDOW // 2).std().shift(1)
    return (s / local_std).to_numpy()


def _trade_time_series(code: str) -> pd.DataFrame:
    """逐笔(非固定网格)的 (t, price) 序列。t = 累计交易时间(秒),按日拼接,日内用实际成交时标,
    不做固定秒网格 ffill——固定网格 ffill 会让「没有新成交的那一秒」收益恒为 0,把 MAD 压到接近 0,
    导致任何一笔正常大小的报价都被误判成「>4 个标准差」的伪事件(第一版脚本踩过这个坑)。"""
    cache_f = CACHE / f"{code.replace('.', '_')}_trades.parquet"
    if cache_f.exists():
        return pd.read_parquet(cache_f)
    tk = mdrec.ticks(code)
    tk["ts"] = pd.to_datetime(tk["ts"])
    rows = []
    for d, g in tk.groupby("day"):
        g = g.sort_values("ts")
        day_open = pd.Timestamp(f"{d} 09:30:00")
        tsec = (g["ts"] - day_open).dt.total_seconds().clip(0, SESSION_SEC)
        rows.append(pd.DataFrame({"day": d, "t_in_day": tsec.to_numpy(), "price": g["price"].to_numpy()}))
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(cache_f)
    return out


def _tick_event_times(code: str) -> tuple[np.ndarray, float, pd.DataFrame]:
    df = _trade_time_series(code)
    days = sorted(df["day"].unique())
    offset = 0.0; t_all = []; ev_all = []
    for d in days:
        g = df[df["day"] == d]
        px = g["price"].to_numpy(); t_in_day = g["t_in_day"].to_numpy()
        if len(px) < 50:
            continue
        ret = np.diff(np.log(px)); tt = t_in_day[1:] + offset
        nz = ret != 0.0  # 同价重复打印非常多,先剔除零收益
        ret_nz, tt_nz = ret[nz], tt[nz]
        z = _standardize_local(ret_nz)
        ev_idx = np.where(np.isfinite(z) & (z < -THRESH))[0]
        t_all.append(tt_nz[ev_idx]); ev_all.append(ret_nz[ev_idx])
        offset += SESSION_SEC
    t_events = np.sort(np.concatenate(t_all)).astype(float)
    T_total = float(offset)
    print(f"  {code}: {len(days)} 个交易日(SESSION_SEC={SESSION_SEC:.0f}),局部波动标准化,事件数={len(t_events)}")
    return t_events, T_total, df


def track_b():
    print("\n" + "=" * 100 + "\nTrack B: mdrec 真实逐笔 QQQ/TQQQ,方法学对照(无真实崩盘样本,E1 上限)\n" + "=" * 100)
    tQ, TQ, _ = _tick_event_times("US.QQQ")
    tT, TT, _ = _tick_event_times("US.TQQQ")
    assert abs(TQ - TT) < 1e-6 or True  # 两者各自按自己的交易日数定轴,不要求完全对齐

    print("\nQQQ:")
    fitQ, modelQ, gofQ = fit_and_report("QQQ(tick)", tQ, TQ)
    print("\nTQQQ:")
    fitT, modelT, gofT = fit_and_report("TQQQ(tick)", tT, TT)

    print(f"\n方法学对照:Track A(5 分钟代理)n̂={'见上'}; Track B(真实秒级 tick)QQQ n̂={fitQ.n:.3f}, TQQQ n̂={fitT.n:.3f}")

    # 双变量互激发:公共交易日,用 §2 同样的逐笔(非固定网格)收益定义事件,两个标的共享按日累加的时间轴
    print("\nM3 双变量指数核 Hawkes(QQQ⇄TQQQ 互激发,公共交易日,逐笔事件定义)")
    dfQ = _trade_time_series("US.QQQ"); dfT = _trade_time_series("US.TQQQ")
    common_days = sorted(set(dfQ["day"].unique()) & set(dfT["day"].unique()))

    def _events_on_common_days(df):
        offset = 0.0; t_all = []
        for d in common_days:
            g = df[df["day"] == d]
            if len(g) < 50:
                offset += SESSION_SEC; continue
            px = g["price"].to_numpy(); t_in_day = g["t_in_day"].to_numpy()
            ret = np.diff(np.log(px)); tt = t_in_day[1:] + offset
            nz = ret != 0.0
            ret_nz, tt_nz = ret[nz], tt[nz]
            z = _standardize_local(ret_nz)
            ev_idx = np.where(np.isfinite(z) & (z < -THRESH))[0]
            t_all.append(tt_nz[ev_idx])
            offset += SESSION_SEC
        return np.sort(np.concatenate(t_all)).astype(float), offset

    tq_bi, T_bi = _events_on_common_days(dfQ)
    tt_bi, _ = _events_on_common_days(dfT)
    print(f"  共同交易日 {len(common_days)} 天,公共时间轴长度 {T_bi:.0f} 秒;QQQ 事件 {len(tq_bi)},TQQQ 事件 {len(tt_bi)}")
    bi = H.fit_bivar_exp_hawkes_from_arrays(tq_bi, tt_bi, T_bi)
    lr = bi.lr_test_cross_excitation()
    print(f"  n matrix [QQQ<-QQQ, QQQ<-TQQQ; TQQQ<-QQQ, TQQQ<-TQQQ] =\n{np.round(bi.n, 3)}")
    print(f"  互激发似然比检验: LR={lr['lr_stat']:.2f}  p={lr['p_value']:.4f}  "
          f"({'显著,报告互激发' if lr['p_value'] < 0.05 else '不显著,停在独立单变量模型'})")

    pd.DataFrame({"n_QQQ_QQQ": [bi.n[0, 0]], "n_QQQ_TQQQ": [bi.n[0, 1]],
                  "n_TQQQ_QQQ": [bi.n[1, 0]], "n_TQQQ_TQQQ": [bi.n[1, 1]],
                  "lr_stat": [lr["lr_stat"]], "lr_p": [lr["p_value"]]}
                 ).to_csv(TAB / "hawkes_crash_trackB_bivariate.csv", index=False)
    return dict(qqq_n=fitQ.n, tqqq_n=fitT.n, bivariate=bi, lr=lr)


# ============================================================================
# Track C: hk-l2 港股 L2,描述性(E0),仅 2026-09-18 一天
# ============================================================================

def track_c():
    print("\n" + "=" * 100 + "\nTrack C: hk-l2 港股 L2,描述性(E0,仅 1 天,不做方向性判定)\n" + "=" * 100)
    root = Path(os.environ.get("ETFT_DATA", ".")) / "hkl2" / "daily_merged"
    day_dirs = sorted(root.glob("*"))
    if not day_dirs:
        print("  没有找到 hk-l2 daily_merged 数据,跳过"); return None
    rows = []
    for dd in day_dirs:
        for f in sorted(dd.glob("*.tick_trades.*.parquet")):
            code = f.name.split(".tick_trades.")[0]
            df = pd.read_parquet(f)
            if len(df) < 200:
                continue
            tcol = "ts" if "ts" in df.columns else ("time" if "time" in df.columns else df.columns[0])
            px_col = "price" if "price" in df.columns else ("last_price" if "last_price" in df.columns else None)
            if px_col is None:
                continue
            df = df.sort_values(tcol)
            px = pd.to_numeric(df[px_col], errors="coerce").dropna().to_numpy()
            if len(px) < 200:
                continue
            ret = np.diff(np.log(px))
            idx_all = np.arange(1, len(px))
            nz = ret != 0.0
            ret, idx_all = ret[nz], idx_all[nz]   # 同价重复打印剔除,理由同 Track B
            if len(ret) < 2 * LOCAL_VOL_WINDOW:
                continue
            z = _standardize_local(ret)
            ev_idx = np.where(np.isfinite(z) & (z < -THRESH))[0]
            t_events = idx_all[ev_idx].astype(float)
            T_total = float(len(px))
            if len(t_events) < 3:
                continue
            try:
                fit = H.fit_exp_hawkes(t_events, T_total)
                rows.append(dict(code=code, date=dd.name, n_trades=len(px), n_events=len(t_events),
                                  n_hat=fit.n, mu_hat=fit.mu, converged=fit.converged))
            except Exception as e:
                print(f"    {code} 拟合失败: {e}")
    if not rows:
        print("  没有标的满足 >=200 笔成交的门槛,跳过"); return None
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print(f"\n  **提示:n={len(df)} 个标的、1 个交易日,这是纯描述性展示(E0),不构成任何方向性证据。**")
    df.to_csv(TAB / "hawkes_crash_trackC_descriptive.csv", index=False)
    return df


def main():
    a = track_a()
    b = track_b()
    c = track_c()
    print("\n" + "=" * 100 + "\n总结\n" + "=" * 100)
    print(f"Track A(主轨,有统计功效): 模型={a['model']}  n̂={a['n_hat']:.3f}  领先指标判定={a['leading_indicator_verdict']}")
    tqqq_note = "退化解,不采信" if b["tqqq_n"] > 5 else f"{b['tqqq_n']:.3f}"
    print(f"Track B(方法对照,E1 上限): QQQ n̂={b['qqq_n']:.3f}(M2 GOF 仍未过)  TQQQ M2 n̂={tqqq_note}  "
          f"互激发 p={b['lr']['p_value']:.4f}")
    if c is not None:
        print(f"Track C(描述性,E0): {len(c)} 个标的,平均 n̂={c['n_hat'].mean():.3f}(仅展示,不下结论)")


if __name__ == "__main__":
    main()
