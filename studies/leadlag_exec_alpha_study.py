"""把事件级 lead-lag 变成 alpha?informational(执行择时) vs monetizable(独立交易)
—— docs/PROPOSAL_tqqq_leadlag_exec.md §round3(预注册)。
基于 round 2 的现象:QQQ 下跳 → TQQQ 短期反弹 ~0.3bp/5s。
  R3e 执行择时:信号择时 vs 随机择时安慰剂,真实盘口 book-walk,买卖两边,按日 bootstrap CI
  价差动态:跳价后 TQQQ 价差是否变宽(mid 反弹是否抓得到)
  R3m 独立交易:buy@ask_now / sell@bid_later 往返净 PnL,证明被价差吃掉
python3 leadlag_exec_alpha_study.py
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
from leadlag_hawkes_study import _trade_seconds, _day_zscores, K_PER_DAY, THRESH, SESSION_SEC

TAB = Path("../outputs/tables") if Path("../outputs/tables").exists() else Path("outputs/tables")

Q = 5000            # 订单股数(sleeve 量级)
W = 10.0            # 择时窗口(秒)
DELTAS = (2.0, 3.0, 5.0)
LEVELS = range(1, 11)


# ──────────────────────────────────────────────────────────────────────────
# 盘口:逐日快照数组 + 任意时刻 book-walk
# ──────────────────────────────────────────────────────────────────────────

def _book_by_day(code="US.TQQQ"):
    b = mdrec.book_snapshots(code)
    day_open = {}
    out = {}
    for d, g in b.groupby("day"):
        g = g.sort_values("ts")
        t = (g.ts - pd.Timestamp(f"{d} 09:30:00")).dt.total_seconds().to_numpy()
        bp = g[[f"bp{i}" for i in LEVELS]].to_numpy(); bs = g[[f"bs{i}" for i in LEVELS]].to_numpy()
        ap = g[[f"ap{i}" for i in LEVELS]].to_numpy(); as_ = g[[f"as{i}" for i in LEVELS]].to_numpy()
        out[d] = dict(t=t, bp=bp, bs=bs, ap=ap, as_=as_)
    return out


def _walk(prices, sizes, qty):
    """VWAP 成交价,穿过一侧盘口的 qty 股(prices/sizes 已按最优在前)。"""
    cum = np.cumsum(sizes); prev = cum - sizes
    take = np.clip(qty - prev, 0, sizes); filled = take.sum()
    return (take * prices).sum() / max(filled, 1e-9)


def _snap_idx(day_book, tq):
    """返回时刻 tq 之前(含)最近一条快照的下标;越界返回 -1。"""
    i = np.searchsorted(day_book["t"], tq, side="right") - 1
    return i


def _exec_price(day_book, tq, side):
    """side='sell'->走 bid;'buy'->走 ask。返回 (vwap, mid, spread_bp) 或 None。"""
    i = _snap_idx(day_book, tq)
    if i < 0:
        return None
    bp = day_book["bp"][i]; bs = day_book["bs"][i]; ap = day_book["ap"][i]; as_ = day_book["as_"][i]
    if not (np.isfinite(bp[0]) and np.isfinite(ap[0]) and ap[0] > bp[0]):
        return None
    mid = 0.5 * (bp[0] + ap[0]); spr_bp = (ap[0] - bp[0]) / mid * 1e4
    vwap = _walk(bp, bs, Q) if side == "sell" else _walk(ap, as_, Q)
    return vwap, mid, spr_bp


# ──────────────────────────────────────────────────────────────────────────
# 事件:QQQ 下跳(复用 round 2 的匹配计数定义)
# ──────────────────────────────────────────────────────────────────────────

def _qqq_down_by_day(dfQ, common_days):
    out = {}
    for d in common_days:
        zz = _day_zscores(dfQ, d)
        if zz is None:
            continue
        tt, z = zz
        idx = np.where(z < -THRESH)[0]
        if len(idx) > K_PER_DAY:
            idx = idx[np.argsort(z[idx])[:K_PER_DAY]]
        out[d] = np.sort(tt[idx])
    return out


# ──────────────────────────────────────────────────────────────────────────
# R3e 执行择时 + 价差动态
# ──────────────────────────────────────────────────────────────────────────

def r3e_execution_timing(events_by_day, book):
    print("\n" + "=" * 100 + "\nR3e 执行择时:信号择时 vs 随机择时安慰剂(真实盘口 book-walk,Q=%d)\n" % Q + "=" * 100)
    rng = np.random.default_rng(0)
    rows = []
    for side in ("sell", "buy"):
        for delta in DELTAS:
            per_day_net = []
            per_day_cond = []
            spr_now_all, spr_later_all = [], []
            for d in events_by_day:
                if d not in book:
                    continue
                db = book[d]; ev = events_by_day[d]
                ev = ev[(ev > 0) & (ev < SESSION_SEC - W)]
                cond_b, plac_b = [], []
                for tj in ev:
                    now = _exec_price(db, tj, side)
                    later = _exec_price(db, tj + delta, side)
                    rt = tj + rng.uniform(0, W)
                    plac = _exec_price(db, rt, side)
                    if now is None or later is None or plac is None:
                        continue
                    mid0 = now[1]
                    # benefit of acting on signal:
                    #   sell -> 等 δ 卖,benefit = bid_later - bid_now
                    #   buy  -> 现在买别等,benefit = ask_later - ask_now(later 更贵 => 现在买省到)
                    cond = (later[0] - now[0]) / mid0 * 1e4
                    plc = (plac[0] - now[0]) / mid0 * 1e4
                    cond_b.append(cond); plac_b.append(plc)
                    spr_now_all.append(now[2]); spr_later_all.append(later[2])
                if cond_b:
                    per_day_cond.append(np.mean(cond_b))
                    per_day_net.append(np.mean(cond_b) - np.mean(plac_b))
            per_day_net = np.array(per_day_net)
            boot = np.array([np.mean(rng.choice(per_day_net, len(per_day_net), replace=True)) for _ in range(5000)]) if len(per_day_net) else np.array([np.nan])
            lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            # 家族内多重检验校正(6 个格子,Bonferroni => 99.17% 双侧):
            lo_fw = np.nanpercentile(boot, 100 * (0.05 / 6) / 2)
            rows.append(dict(side=side, delta=delta, n_days=len(per_day_net),
                              cond_benefit_bp=float(np.mean(per_day_cond)) if per_day_cond else np.nan,
                              net_vs_placebo_bp=float(np.mean(per_day_net)) if len(per_day_net) else np.nan,
                              ci_lo=lo, ci_hi=hi, sig95=bool(lo > 0), ci_lo_fw=lo_fw, sig_fw=bool(lo_fw > 0)))
    R = pd.DataFrame(rows)
    print(R.to_string(index=False))
    print("  (sig95 = 未校正 95% 下界>0;sig_fw = 6 格 Bonferroni 家族校正后下界>0,harness 要求看后者)")
    print(f"\n  价差动态:跳价时刻 TQQQ 价差中位 {np.median(spr_now_all):.3f}bp,"
          f"+δ 后 {np.median(spr_later_all):.3f}bp "
          f"({'变宽,反弹更难抓' if np.median(spr_later_all) > np.median(spr_now_all) + 0.05 else '基本不变,反弹可抓'})")
    R.to_csv(TAB / "leadlag_r3e_execution_timing.csv", index=False)
    return R


# ──────────────────────────────────────────────────────────────────────────
# R3m 独立交易(monetizable):买@ask_now,卖@bid_later,往返净 PnL
# ──────────────────────────────────────────────────────────────────────────

def r3m_monetizable(events_by_day, book, delta=5.0):
    print("\n" + "=" * 100 + "\nR3m 独立交易:QQQ 下跳时买 TQQQ@ask_now,δ 秒后卖@bid_later,往返净 PnL(bp)\n" + "=" * 100)
    commission_bp_each = 0.0045 / 53.7 * 1e4   # $0.0045/股 换成 bp(用中位价)
    per_day = []
    rng = np.random.default_rng(1)
    for d in events_by_day:
        if d not in book:
            continue
        db = book[d]; ev = events_by_day[d]; ev = ev[(ev > 0) & (ev < SESSION_SEC - delta)]
        pnls = []
        for tj in ev:
            buy = _exec_price(db, tj, "buy")        # 进场:现在买(ask)
            sell = _exec_price(db, tj + delta, "sell")  # 出场:δ 后卖(bid)
            if buy is None or sell is None:
                continue
            mid0 = buy[1]
            gross = (sell[0] - buy[0]) / mid0 * 1e4         # 已含进出两侧价差
            net = gross - 2 * commission_bp_each
            pnls.append(net)
        if pnls:
            per_day.append(np.mean(pnls))
    per_day = np.array(per_day)
    boot = [np.mean(rng.choice(per_day, len(per_day), replace=True)) for _ in range(5000)]
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    print(f"  往返净 PnL/笔:{np.mean(per_day):+.3f}bp  95% CI=[{lo:+.3f},{hi:+.3f}]  "
          f"(佣金 {commission_bp_each:.3f}bp×2;价差已含在 book-walk 里)")
    print(f"  => {'正,可独立交易' if lo > 0 else '负/不显著为正,独立交易不成立(被价差吃掉,符合先验)'}")
    pd.DataFrame([dict(delta=delta, net_pnl_bp=float(np.mean(per_day)), ci_lo=lo, ci_hi=hi)]
                 ).to_csv(TAB / "leadlag_r3m_monetizable.csv", index=False)
    return float(np.mean(per_day)), (lo, hi)


def main():
    dfQ = _trade_seconds("US.QQQ")
    book = _book_by_day("US.TQQQ")
    common_days = sorted(set(dfQ["day"].unique()) & set(book.keys()))
    print(f"共同交易日 {len(common_days)} 天(QQQ 事件 × TQQQ 盘口)")
    ev = _qqq_down_by_day(dfQ, common_days)

    R = r3e_execution_timing(ev, book)
    pnl, pnl_ci = r3m_monetizable(ev, book)

    print("\n" + "=" * 100 + "\n总结\n" + "=" * 100)
    best = R.loc[R["net_vs_placebo_bp"].idxmax()]
    n95 = int(R["sig95"].sum()); nfw = int(R["sig_fw"].sum())
    print(f"informational(执行择时):最优格子 {best['side']} δ={best['delta']}s 净 benefit "
          f"{best['net_vs_placebo_bp']:+.3f}bp,未校正 95% CI=[{best['ci_lo']:+.3f},{best['ci_hi']:+.3f}],"
          f"家族校正下界={best['ci_lo_fw']:+.3f}")
    print(f"  6 格中:未校正显著 {n95} 个,家族校正后显著 {nfw} 个 => "
          f"{'家族校正后仍有信号' if nfw > 0 else '家族校正后无显著格子(1/6 过未校正门槛,符合多重检验的假阳性预期)'}")
    print(f"monetizable(独立交易):往返净 {pnl:+.3f}bp CI=[{pnl_ci[0]:+.3f},{pnl_ci[1]:+.3f}] "
          f"{'成立' if pnl_ci[0] > 0 else '不成立(被价差吃掉)'}")


if __name__ == "__main__":
    main()
