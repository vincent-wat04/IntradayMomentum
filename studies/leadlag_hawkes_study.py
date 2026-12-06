"""QQQ/TQQQ lead-lag,第二轮:事件级交叉激发(多元 Hawkes)—— docs/PROPOSAL_tqqq_leadlag_exec.md §round2(预注册)。
第一轮(leadlag_qqq_tqqq_study.py)在收益级用 Hayashi-Yoshida 没找到 lead-lag,原因是两者同受 NDX 这一个
共同因子驱动,收益级互相关被共同成分主导,峰值必然在 0——这是"层次错了",不是真的没有关系。
这一轮把问题搬到事件(跳价)级:一个资产跳价后,另一个是否在短延迟后系统性跳价。
  R1 非参数事件互相关图(common-signal 对称分量 vs lead-lag 反对称分量,直接拆开混淆)
  R2 参数化全 2×2 核多元 Hawkes(强度 n 不对称 + 响应时间 1/beta 不对称)
  R3 执行层/信息性 alpha:一个资产跳价后,另一个在未来 τ 秒的可预测移动(bp)
python3 leadlag_hawkes_study.py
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
from quantkit.data import mdrec
from quantkit.stats import hawkes_multivar as HM

TAB = Path("../outputs/tables") if Path("../outputs/tables").exists() else Path("outputs/tables")
CACHE = Path("outputs/full/leadlag_cache"); CACHE.mkdir(parents=True, exist_ok=True)

THRESH = 4.0              # 标准化跳价阈值(与崩溃研究一致)
LOCAL_VOL_WINDOW = 500    # 逐笔局部波动窗口(非零收益笔数)
SESSION_SEC = 23400.0
DAY_GAP = 1_000_000.0     # 日间偏移,保证跨日事件对不会落进 ±max_lag 的窗口
MAX_LAG = 5.0             # 互相关图 / 响应窗口最大滞后(秒)


# ──────────────────────────────────────────────────────────────────────────
# 事件构造:逐笔局部波动标准化,signed 跳价
# ──────────────────────────────────────────────────────────────────────────

def _trade_seconds(code: str) -> pd.DataFrame:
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
        rows.append(pd.DataFrame({"day": d, "t": tsec.to_numpy(), "price": g["price"].to_numpy()}))
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(cache_f)
    return out


K_PER_DAY = 200          # 每日每资产保留最极端的 K 个跳价(两资产匹配,见 PROPOSAL §round2 为什么要匹配计数)


def _day_zscores(df: pd.DataFrame, d: str):
    g = df[df["day"] == d].sort_values("t")
    if len(g) < 2 * LOCAL_VOL_WINDOW:
        return None
    t = g["t"].to_numpy(); px = g["price"].to_numpy()
    ret = np.diff(np.log(px)); tt = t[1:]
    nz = ret != 0.0
    ret, tt = ret[nz], tt[nz]
    s = pd.Series(ret)
    lv = s.rolling(LOCAL_VOL_WINDOW, min_periods=LOCAL_VOL_WINDOW // 2).std().shift(1)
    z = (s / lv).to_numpy()
    ok = np.isfinite(z)
    return tt[ok], z[ok]


def _signed_events(df: pd.DataFrame, common_days: list[str]) -> dict:
    """匹配计数(每日 top-K 最极端):两个资产的事件数相等,去掉「QQQ 比 TQQQ 跳得更频繁」这个
    由 tick 网格粗细/杠杆不同造成的计数混淆——lead-lag 关心的是方向,不是频率。事件时间按日累加(含日间偏移)。"""
    down, up = [], []
    price_by_day = {}
    for di, d in enumerate(common_days):
        zz = _day_zscores(df, d)
        if zz is None:
            continue
        tt, z = zz
        g = df[df["day"] == d].sort_values("t")
        price_by_day[d] = (g["t"].to_numpy(), g["price"].to_numpy())
        off = di * DAY_GAP
        down_mask = z < -THRESH; up_mask = z > THRESH
        # 在超阈事件里取最极端的 K 个(不足 K 则全取)
        di_down = np.where(down_mask)[0]; di_up = np.where(up_mask)[0]
        if len(di_down) > K_PER_DAY:
            di_down = di_down[np.argsort(z[di_down])[:K_PER_DAY]]
        if len(di_up) > K_PER_DAY:
            di_up = di_up[np.argsort(z[di_up])[::-1][:K_PER_DAY]]
        down.append(np.sort(tt[di_down]) + off)
        up.append(np.sort(tt[di_up]) + off)
    return dict(down=np.sort(np.concatenate(down)), up=np.sort(np.concatenate(up)),
                price_by_day=price_by_day, n_days=len(price_by_day))


# ──────────────────────────────────────────────────────────────────────────
# R1: 非参数事件互相关图 + common-signal / lead-lag 拆解
# ──────────────────────────────────────────────────────────────────────────

def _net_lead_per_day(src_by_day, tgt_by_day, edges):
    """逐日算 net_lead(src 领先 tgt),用于按日 block bootstrap。"""
    vals = []
    for d in src_by_day:
        if d not in tgt_by_day:
            continue
        g = HM.event_cross_correlogram(src_by_day[d], tgt_by_day[d], SESSION_SEC, edges)
        if np.all(np.isnan(g)):
            continue
        vals.append(HM.correlogram_asymmetry(g, edges)["net_lead"])
    return np.array(vals)


def r1_correlogram(evQ, evT, side="down"):
    print("\n" + "=" * 100 + f"\nR1: 事件互相关图({side} 跳价),common-signal(对称)vs lead-lag(反对称)\n" + "=" * 100)
    tQ, tT = evQ[side], evT[side]
    edges = np.arange(-MAX_LAG, MAX_LAG + 1e-9, 0.25)
    g_QT = HM.event_cross_correlogram(tQ, tT, SESSION_SEC * evQ["n_days"], edges)   # QQQ->TQQQ
    asy = HM.correlogram_asymmetry(g_QT, edges)
    centers = asy["centers"]
    print(f"  QQQ 事件数={len(tQ)}  TQQQ 事件数={len(tT)}")
    print("  互相关图(QQQ 为 source;tau>0 表示 TQQQ 在 QQQ 之后;单位:超额事件率 /秒)")
    for c, g, sym, anti in zip(centers, g_QT, asy["sym"], asy["anti"]):
        if abs(c) <= 2.0:
            star = "  <= 同步峰" if abs(c) < 0.13 else ""
            print(f"    tau={c:+.2f}  g={g:+.4f}  对称={sym:+.4f}  反对称={anti:+.4f}{star}")
    print(f"  净 lead(反对称在 tau>0 的积分,>0=QQQ 领先 TQQQ): {asy['net_lead']:+.4f}")
    print(f"  同步峰质量(对称分量,common signal 的量级): {asy['sym_peak_mass']:+.4f}")

    # 逐日 net_lead 的 block bootstrap
    srcQ = {d: evQ["_down_by_day"][d] for d in evQ["_down_by_day"]} if side == "down" else {d: evQ["_up_by_day"][d] for d in evQ["_up_by_day"]}
    tgtT = {d: evT["_down_by_day"][d] for d in evT["_down_by_day"]} if side == "down" else {d: evT["_up_by_day"][d] for d in evT["_up_by_day"]}
    per_day = _net_lead_per_day(srcQ, tgtT, edges)
    rng = np.random.default_rng(0)
    boot = [np.mean(rng.choice(per_day, len(per_day), replace=True)) for _ in range(5000)] if len(per_day) else [np.nan]
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    point = float(np.mean(per_day)) if len(per_day) else np.nan
    sig = (lo > 0) or (hi < 0)
    verdict = ("QQQ 领先 TQQQ" if point > 0 else "TQQQ 领先 QQQ") if sig else "无显著方向(CI 含 0)"
    print(f"  逐日 net_lead 均值={point:+.4f}  95% CI=[{lo:+.4f},{hi:+.4f}]  (n_days={len(per_day)}) => {verdict}")
    pd.DataFrame({"tau": centers, "g_QQQ_to_TQQQ": g_QT, "sym": asy["sym"], "anti": asy["anti"]}
                 ).to_csv(TAB / f"leadlag_r1_correlogram_{side}.csv", index=False)
    return dict(net_lead=point, ci=(lo, hi), verdict=verdict, sym_peak=asy["sym_peak_mass"], per_day=per_day)


# ──────────────────────────────────────────────────────────────────────────
# R2: 参数化全 2×2 核多元 Hawkes
# ──────────────────────────────────────────────────────────────────────────

def _report_fit(tag, fit):
    rt = fit.response_time()
    print(f"  [{tag}] 收敛={fit.converged}")
    print("   n 矩阵(行=target,列=source;[0]=QQQ [1]=TQQQ):",
          np.array2string(np.round(fit.n, 3)).replace("\n", " "))
    print(f"   交叉:TQQQ<-QQQ={fit.n[1,0]:.3f}(1/beta={rt[1,0]:.3f}s)  "
          f"QQQ<-TQQQ={fit.n[0,1]:.3f}(1/beta={rt[0,1]:.3f}s)")
    return rt


def r2_parametric(evQ, evT, side="down"):
    print("\n" + "=" * 100 + f"\nR2: 全 2×2 核多元 Hawkes({side} 跳价),强度 + 响应时间不对称\n" + "=" * 100)
    tQ, tT = evQ[side], evT[side]
    T = SESSION_SEC * evQ["n_days"] + DAY_GAP * evQ["n_days"]

    # (a) 自由 beta:预期会退化(beta->0,把共同因子当成慢激发),作为 common-signal 混淆的演示
    free = HM.fit_bivar_hawkes_full(tQ, tT, T)
    rt_free = _report_fit("自由 beta", free)
    degenerate = (rt_free[1, 0] > 60) or (rt_free[0, 1] > 60) or (rt_free[1, 0] < 0.01) or (rt_free[0, 1] < 0.01)
    if degenerate:
        print("   => 退化解(响应时间 >60s 或 <0.01s):自由 beta 把共同因子吸收成伪交叉激发,"
              "正是 arXiv:2610.19428 警告的 common-signal 不可识别问题,不采信。")

    # (b) 约束 beta 到执行相关尺度 0.02-20s,逼迫核函数解释快尺度结构
    bounded = HM.fit_bivar_hawkes_full(tQ, tT, T, beta_bounds=(0.05, 50.0))
    rt_b = _report_fit("约束 beta∈[0.05,50]", bounded)
    cross_asym = bounded.n[1, 0] - bounded.n[0, 1]
    print(f"   约束解强度不对称 n[TQQQ<-QQQ]-n[QQQ<-TQQQ]={cross_asym:+.3f}  (>0 => QQQ 激发 TQQQ 更强)")
    print("   注:即便约束后,二阶统计量在存在主导共同因子时也无法把'真激发'与'共同因子'点识别"
          "(需三阶累积量,样本不足,留作后续);本行只作为 R1 的交叉核对,不作为独立证据。")

    pd.DataFrame([dict(fit="free", n_TQQQ_from_QQQ=free.n[1,0], n_QQQ_from_TQQQ=free.n[0,1],
                        rt_TQQQ_from_QQQ=rt_free[1,0], rt_QQQ_from_TQQQ=rt_free[0,1], degenerate=degenerate),
                  dict(fit="bounded", n_TQQQ_from_QQQ=bounded.n[1,0], n_QQQ_from_TQQQ=bounded.n[0,1],
                        rt_TQQQ_from_QQQ=rt_b[1,0], rt_QQQ_from_TQQQ=rt_b[0,1], degenerate=False)]
                 ).to_csv(TAB / f"leadlag_r2_hawkes_full_{side}.csv", index=False)
    return dict(free=free, bounded=bounded, cross_strength_asym=cross_asym, free_degenerate=degenerate)


# ──────────────────────────────────────────────────────────────────────────
# R3: 执行层 / 信息性 alpha —— 事件后另一资产的可预测移动
# ──────────────────────────────────────────────────────────────────────────

def _prevtick_price(t_arr, px_arr, query):
    idx = np.searchsorted(t_arr, query, side="right") - 1
    out = np.full(len(query), np.nan); ok = idx >= 0
    out[ok] = px_arr[idx[ok]]
    return out


def r3_execution(evQ, evT, dfQ, dfT, common_days, taus=(1.0, 2.0, 3.0, 5.0)):
    print("\n" + "=" * 100 + "\nR3: 信息性 alpha —— 一个资产下跳后,另一个在未来 τ 秒的可预测移动(bp,带按日 bootstrap CI)\n" + "=" * 100)
    print("  (正的 excess = 下跳后目标价反而偏高 => 单笔极端下跳多为瞬时流动性事件后反弹;"
          "执行含义:若要卖出目标,见到触发资产下跳应稍等再卖)")
    rows = []
    for (src_name, src_ev, tgt_name, tgt_df) in [
        ("QQQ下跳", evQ["_down_by_day"], "TQQQ", dfT),
        ("TQQQ下跳", evT["_down_by_day"], "QQQ", dfQ),
    ]:
        for tau in taus:
            per_day_excess = []
            n_ev = 0
            for di, d in enumerate(common_days):
                if d not in src_ev or d not in tgt_df:
                    continue
                t_tgt, px_tgt = tgt_df[d]
                ev_t = src_ev[d] - (di * DAY_GAP)
                ev_t = ev_t[(ev_t > 0) & (ev_t < SESSION_SEC - tau)]
                if len(ev_t) == 0:
                    continue
                p0 = _prevtick_price(t_tgt, px_tgt, ev_t); p1 = _prevtick_price(t_tgt, px_tgt, ev_t + tau)
                r = np.log(p1 / p0); r = r[np.isfinite(r)]
                rng = np.random.default_rng(di)
                rt_ = rng.uniform(0, SESSION_SEC - tau, 2000)
                b0 = _prevtick_price(t_tgt, px_tgt, rt_); b1 = _prevtick_price(t_tgt, px_tgt, rt_ + tau)
                rb = np.log(b1 / b0); rb = rb[np.isfinite(rb)]
                if len(r) and len(rb):
                    per_day_excess.append((r.mean() - rb.mean()) * 1e4)
                    n_ev += len(r)
            per_day_excess = np.array(per_day_excess)
            rng = np.random.default_rng(0)
            boot = [np.mean(rng.choice(per_day_excess, len(per_day_excess), replace=True))
                    for _ in range(5000)] if len(per_day_excess) else [np.nan]
            lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            point = float(np.mean(per_day_excess)) if len(per_day_excess) else np.nan
            rows.append(dict(trigger=src_name, target=tgt_name, tau=tau, n_events=n_ev,
                              excess_bp=point, ci_lo=lo, ci_hi=hi, sig=bool(lo > 0 or hi < 0)))
    R = pd.DataFrame(rows)
    print(R.to_string(index=False))
    R.to_csv(TAB / "leadlag_r3_execution_informational.csv", index=False)
    # 不对称:同一 τ 下 QQQ下跳->TQQQ 的 |excess| 是否系统性大于 TQQQ下跳->QQQ
    piv = R.pivot_table(index="tau", columns="trigger", values="excess_bp")
    piv["|QQQ触发|-|TQQQ触发|"] = piv["QQQ下跳"].abs() - piv["TQQQ下跳"].abs()
    print("\n  信息量不对称(每行 τ:|QQQ下跳->TQQQ 超额| - |TQQQ下跳->QQQ 超额|,>0 => QQQ 事件更有预测力):")
    print(piv[["|QQQ触发|-|TQQQ触发|"]].round(4).to_string())
    return R, piv


def main():
    dfQ_raw = _trade_seconds("US.QQQ")
    dfT_raw = _trade_seconds("US.TQQQ")
    common_days = sorted(set(dfQ_raw["day"].unique()) & set(dfT_raw["day"].unique()))
    print(f"共同交易日 {len(common_days)} 天")

    evQ = _signed_events(dfQ_raw, common_days)
    evT = _signed_events(dfT_raw, common_days)
    # 附带按日事件(用于 bootstrap 和 R3),带日间偏移以便 R1 池化
    def _by_day(df, side_key):
        out = {}
        for di, d in enumerate(common_days):
            zz = _day_zscores(df, d)
            if zz is None:
                continue
            tt, z = zz
            if side_key == "down":
                idx = np.where(z < -THRESH)[0]
                if len(idx) > K_PER_DAY:
                    idx = idx[np.argsort(z[idx])[:K_PER_DAY]]
            else:
                idx = np.where(z > THRESH)[0]
                if len(idx) > K_PER_DAY:
                    idx = idx[np.argsort(z[idx])[::-1][:K_PER_DAY]]
            out[d] = np.sort(tt[idx]) + di * DAY_GAP
        return out
    evQ["_down_by_day"] = _by_day(dfQ_raw, "down"); evQ["_up_by_day"] = _by_day(dfQ_raw, "up")
    evT["_down_by_day"] = _by_day(dfT_raw, "down"); evT["_up_by_day"] = _by_day(dfT_raw, "up")

    r1_down = r1_correlogram(evQ, evT, "down")
    r1_up = r1_correlogram(evQ, evT, "up")
    r2_down = r2_parametric(evQ, evT, "down")

    price_by_day_Q = evQ["price_by_day"]; price_by_day_T = evT["price_by_day"]
    r3, r3_asym = r3_execution(evQ, evT, price_by_day_Q, price_by_day_T, common_days)

    print("\n" + "=" * 100 + "\n总结\n" + "=" * 100)
    print(f"R1 下跳互相关图:{r1_down['verdict']}  net_lead={r1_down['net_lead']:+.4f} "
          f"CI={tuple(round(x,4) for x in r1_down['ci'])};同步峰(common signal,量级 {r1_down['sym_peak']:+.4f})"
          f"≈ 方向分量的 {abs(r1_down['sym_peak']/max(abs(r1_down['net_lead']),1e-9)):.0f} 倍")
    print(f"R1 上跳互相关图:{r1_up['verdict']}  net_lead={r1_up['net_lead']:+.4f}")
    print(f"R2 参数化:自由 beta {'退化(不采信)' if r2_down['free_degenerate'] else '未退化'};"
          f"约束 beta 后交叉强度不对称={r2_down['cross_strength_asym']:+.3f}")
    r3sig = r3[r3["sig"]]
    print(f"R3 执行信息量:{len(r3sig)}/{len(r3)} 个(触发,τ)格子的超额移动 95% CI 不含 0;"
          f"信息量不对称(QQQ 事件 vs TQQQ 事件)见上表,正值表示 QQQ 跳价对 TQQQ 更有预测力")


if __name__ == "__main__":
    main()
