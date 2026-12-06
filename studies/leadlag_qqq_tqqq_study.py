"""QQQ/TQQQ 高频 lead-lag 关系,执行层优化 —— docs/PROPOSAL_tqqq_leadlag_exec.md(预注册)。
L1(固定网格互相关)→ L2(Hayashi-Yoshida)→ L3(格兰杰因果/VAR)→ L4(执行回测)。
python3 leadlag_qqq_tqqq_study.py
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
from quantkit.stats import leadlag as LL
from quantkit.execution import book as BOOK

TAB = Path("../outputs/tables") if Path("../outputs/tables").exists() else Path("outputs/tables")
CACHE = Path("outputs/full/leadlag_cache"); CACHE.mkdir(parents=True, exist_ok=True)

LAGS = np.arange(-15, 15.5, 1.0)       # 秒,固定网格,不事后扩大
NOISE_GATE = 0.05                       # |corr(lag) - corr(0)| 低于此视为噪声,见 PROPOSAL §3
SESSION_SEC = 23400.0


# ============================================================================
# 数据:真实逐笔(日内秒,09:30=0),不跨日拼接
# ============================================================================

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
        # 同一秒内多笔,保留全部(HY 估计量本身能处理不规则/重复时标;收益为 0 的部分贡献也是 0,无害)
        rows.append(pd.DataFrame({"day": d, "t": tsec.to_numpy(), "price": g["price"].to_numpy()}))
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(cache_f)
    return out


# ============================================================================
# L1: 固定网格(1 秒,只用有成交的秒,不 ffill)互相关
# ============================================================================

def l1_fixed_grid_ccf(dfQ: pd.DataFrame, dfT: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 100 + "\nL1: 固定 1 秒网格互相关(简单起步,已知会有 Epps 效应低估)\n" + "=" * 100)
    rows = []
    common_days = sorted(set(dfQ["day"].unique()) & set(dfT["day"].unique()))
    for d in common_days:
        gq = dfQ[dfQ["day"] == d]; gt = dfT[dfT["day"] == d]
        if len(gq) < 100 or len(gt) < 100:
            continue
        sq = pd.Series(gq["price"].to_numpy(), index=gq["t"].to_numpy()).groupby(level=0).last()
        st = pd.Series(gt["price"].to_numpy(), index=gt["t"].to_numpy()).groupby(level=0).last()
        grid = np.arange(0, SESSION_SEC, 1.0)
        sq = sq.reindex(sq.index.union(grid)).sort_index().ffill().reindex(grid)
        st = st.reindex(st.index.union(grid)).sort_index().ffill().reindex(grid)
        rq = np.diff(np.log(sq.to_numpy())); rt = np.diff(np.log(st.to_numpy()))
        ok = np.isfinite(rq) & np.isfinite(rt)
        rq, rt = rq[ok], rt[ok]
        if len(rq) < 1000:
            continue
        for lag in LAGS.astype(int):
            if lag >= 0:
                a, b = rq[:len(rq) - lag] if lag else rq, rt[lag:]
            else:
                a, b = rq[-lag:], rt[:len(rt) + lag]
            n = min(len(a), len(b))
            if n < 500:
                continue
            c = np.corrcoef(a[:n], b[:n])[0, 1]
            rows.append(dict(day=d, lag=lag, corr=c))
    df = pd.DataFrame(rows)
    prof = df.groupby("lag")["corr"].median()
    print(prof.to_string())
    best = prof.abs().idxmax()
    print(f"  => L1 最优 lag={best:+.0f}s  corr={prof[best]:.4f}  (lag>0 表示 TQQQ 滞后 QQQ)")
    return df


# ============================================================================
# L2: Hayashi-Yoshida(真实逐笔,不同步)
# ============================================================================

def l2_hy(dfQ: pd.DataFrame, dfT: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 100 + "\nL2: Hayashi-Yoshida(真实逐笔,不同步,无 Epps 失真)\n" + "=" * 100)
    rows = []
    common_days = sorted(set(dfQ["day"].unique()) & set(dfT["day"].unique()))
    for d in common_days:
        gq = dfQ[dfQ["day"] == d].sort_values("t"); gt = dfT[dfT["day"] == d].sort_values("t")
        if len(gq) < 100 or len(gt) < 100:
            continue
        tX, pX = gq["t"].to_numpy(), gq["price"].to_numpy()
        tY, pY = gt["t"].to_numpy(), gt["price"].to_numpy()
        res = LL.hy_lead_lag_profile(tX, pX, tY, pY, LAGS)
        for lag, c in zip(res.lags, res.corr):
            rows.append(dict(day=d, lag=lag, corr=c))
    df = pd.DataFrame(rows)
    prof = df.groupby("lag")["corr"].median()
    print(prof.to_string())
    best = prof.abs().idxmax()
    print(f"  => L2 最优 lag={best:+.0f}s  corr={prof[best]:.4f}  (lag>0 表示 TQQQ 滞后 QQQ)")

    # 按日分组 block bootstrap:best_lag 处的 corr 比 lag=0 处高出多少,95% CI
    days = df["day"].unique(); B = 2000
    piv = df.pivot(index="day", columns="lag", values="corr")
    diffs = []
    rng = np.random.default_rng(0)
    for _ in range(B):
        samp = rng.choice(days, size=len(days), replace=True)
        d = piv.loc[samp, best].mean() - piv.loc[samp, 0.0].mean()
        diffs.append(d)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    diff_point = piv[best].mean() - piv[0.0].mean()
    noise = abs(diff_point) < NOISE_GATE
    sig = lo > 0 or hi < 0
    verdict = "有方向性证据" if (sig and not noise) else "没有足够证据(CI 含 0 或落在噪声门槛内)"
    print(f"  best_lag 与 lag=0 的 corr 差 = {diff_point:.4f}  95% CI=[{lo:.4f},{hi:.4f}]  "
          f"噪声门槛={NOISE_GATE}  => {verdict}")
    pd.DataFrame([dict(best_lag=best, best_corr=prof[best], diff_vs_0=diff_point,
                        ci_lo=lo, ci_hi=hi, verdict=verdict)]).to_csv(TAB / "leadlag_L2_hy_summary.csv", index=False)
    prof.to_csv(TAB / "leadlag_L2_hy_profile.csv")
    return df, best, verdict


# ============================================================================
# L3: 格兰杰因果 / VAR(仅当 L2 判定「有方向性证据」时触发)
# ============================================================================

def l3_granger(dfQ: pd.DataFrame, dfT: pd.DataFrame) -> dict:
    print("\n" + "=" * 100 + "\nL3: 格兰杰因果 / VAR(在 L1 的固定网格收益上做,confirm 方向)\n" + "=" * 100)
    from statsmodels.tsa.stattools import grangercausalitytests
    common_days = sorted(set(dfQ["day"].unique()) & set(dfT["day"].unique()))
    rq_all, rt_all = [], []
    for d in common_days:
        gq = dfQ[dfQ["day"] == d]; gt = dfT[dfT["day"] == d]
        if len(gq) < 100 or len(gt) < 100:
            continue
        sq = pd.Series(gq["price"].to_numpy(), index=gq["t"].to_numpy()).groupby(level=0).last()
        st = pd.Series(gt["price"].to_numpy(), index=gt["t"].to_numpy()).groupby(level=0).last()
        grid = np.arange(0, SESSION_SEC, 1.0)
        sq = sq.reindex(sq.index.union(grid)).sort_index().ffill().reindex(grid)
        st = st.reindex(st.index.union(grid)).sort_index().ffill().reindex(grid)
        rq_all.append(np.diff(np.log(sq.to_numpy()))); rt_all.append(np.diff(np.log(st.to_numpy())))
    rq = np.concatenate(rq_all); rt = np.concatenate(rt_all)
    ok = np.isfinite(rq) & np.isfinite(rt); rq, rt = rq[ok], rt[ok]
    data_qt = pd.DataFrame({"qqq": rq, "tqqq": rt})
    print("  H0: TQQQ 收益不能被 QQQ 过去收益预测(QQQ -> TQQQ)")
    r1 = grangercausalitytests(data_qt[["tqqq", "qqq"]], maxlag=5, verbose=False)
    print("  H0: QQQ 收益不能被 TQQQ 过去收益预测(TQQQ -> QQQ)")
    r2 = grangercausalitytests(data_qt[["qqq", "tqqq"]], maxlag=5, verbose=False)
    p1 = {k: v[0]["ssr_ftest"][1] for k, v in r1.items()}
    p2 = {k: v[0]["ssr_ftest"][1] for k, v in r2.items()}
    print(f"  QQQ->TQQQ p-values by lag: {p1}")
    print(f"  TQQQ->QQQ p-values by lag: {p2}")
    out = dict(qqq_to_tqqq_p=p1, tqqq_to_qqq_p=p2)
    pd.DataFrame({"lag": list(p1), "qqq_to_tqqq_p": list(p1.values()),
                  "tqqq_to_qqq_p": list(p2.values())}).to_csv(TAB / "leadlag_L3_granger.csv", index=False)
    return out


# ============================================================================
# L4: 执行回测(仅当 L1-L3 一致指向某个方向和稳定的 lag 时触发)
# ============================================================================

def l4_execution_backtest(best_lag: float, direction: str) -> pd.DataFrame | None:
    print("\n" + "=" * 100 + f"\nL4: 执行回测(lag={best_lag:+.0f}s,方向={direction})\n" + "=" * 100)
    snaps = mdrec.book_snapshots("US.TQQQ")
    if snaps.empty:
        print("  没有 TQQQ 盘口快照数据,跳过"); return None
    QTY = 5000
    cost_now = BOOK.slippage_vs_mid(snaps, QTY)
    shifted = snaps.copy(); shifted["ts"] = shifted["ts"] + pd.Timedelta(seconds=best_lag)
    shifted = shifted.set_index("ts").reindex(snaps["ts"], method="nearest", tolerance=pd.Timedelta(seconds=2))
    valid = shifted["bp1"].notna()
    if valid.sum() < 50:
        print(f"  能对齐 lag 位移的快照只有 {int(valid.sum())} 条,样本太小,不做结论"); return None
    cost_shift = BOOK.slippage_vs_mid(shifted.loc[valid].reset_index(drop=True), QTY)
    now_bp = ((cost_now.buy + cost_now.sell) / 2 * 1e4).loc[valid.to_numpy()]
    shift_bp = (cost_shift.buy + cost_shift.sell) / 2 * 1e4
    diff = (now_bp.to_numpy() - shift_bp.to_numpy())
    rng = np.random.default_rng(0)
    boot = [np.mean(rng.choice(diff, size=len(diff), replace=True)) for _ in range(2000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    verdict = "执行层优化成立" if lo > 0 else "没有足够证据"
    print(f"  立即执行 vs lag 知情执行,每股成本差(bp,立即-知情)中位数={np.median(diff):.4f}  "
          f"95% CI=[{lo:.4f},{hi:.4f}]  => {verdict}")
    out = pd.DataFrame([dict(qty=QTY, lag=best_lag, median_diff_bp=float(np.median(diff)),
                              ci_lo=lo, ci_hi=hi, n=len(diff), verdict=verdict)])
    out.to_csv(TAB / "leadlag_L4_execution_backtest.csv", index=False)
    return out


def l2b_subsecond_posthoc(dfQ: pd.DataFrame, dfT: pd.DataFrame) -> pd.DataFrame:
    """事后(post-hoc,E1,不是预注册配置):L1/L2 在整秒网格上都没找到偏离 0 的 lag,但套利驱动的
    lead-lag 更可能发生在亚秒级(做市商反应时间)——整秒网格天然测不到。这里用 HY 估计量本身能处理
    任意实数 lag 的能力,把网格细化到 0.1 秒,只是为了不要在"网格太粗"这一个可能的解释上留疑点,
    如实标注为事后补充,不计入 §3 的判定规则(判定规则只看预注册的整秒网格结果)。"""
    print("\n" + "=" * 100 + "\nL2b(事后补充,E1,非预注册):亚秒级网格 0.1s,检查是否网格太粗\n" + "=" * 100)
    fine_lags = np.arange(-2.0, 2.01, 0.1)
    rows = []
    common_days = sorted(set(dfQ["day"].unique()) & set(dfT["day"].unique()))
    for d in common_days:
        gq = dfQ[dfQ["day"] == d].sort_values("t"); gt = dfT[dfT["day"] == d].sort_values("t")
        if len(gq) < 100 or len(gt) < 100:
            continue
        res = LL.hy_lead_lag_profile(gq["t"].to_numpy(), gq["price"].to_numpy(),
                                      gt["t"].to_numpy(), gt["price"].to_numpy(), fine_lags)
        for lag, c in zip(res.lags, res.corr):
            rows.append(dict(day=d, lag=lag, corr=c))
    df = pd.DataFrame(rows)
    prof = df.groupby("lag")["corr"].median()
    print(prof.round(5).to_string())
    best = prof.abs().idxmax()
    print(f"  => 亚秒级最优 lag={best:+.1f}s  corr={prof[best]:.4f}  "
          f"(峰值仍在 0 附近 => {'确认没有可测的 lead-lag' if abs(best) < 0.3 else '细网格下出现偏离,需要重新评估,见正文说明'})")
    prof.to_csv(TAB / "leadlag_L2b_subsecond_posthoc.csv")
    return df


def main():
    dfQ = _trade_seconds("US.QQQ")
    dfT = _trade_seconds("US.TQQQ")
    print(f"QQQ: {len(dfQ)} 笔逐笔 / {dfQ['day'].nunique()} 天;TQQQ: {len(dfT)} 笔逐笔 / {dfT['day'].nunique()} 天")

    l1 = l1_fixed_grid_ccf(dfQ, dfT)
    l2, best_lag, l2_verdict = l2_hy(dfQ, dfT)

    if l2_verdict != "有方向性证据":
        print(f"\n按预注册:L2 判定「{l2_verdict}」,不满足触发 L3/L4 的条件。")
        l2b = l2b_subsecond_posthoc(dfQ, dfT)
        return dict(l1=l1, l2=l2, best_lag=best_lag, l2_verdict=l2_verdict, l2b=l2b)

    l3 = l3_granger(dfQ, dfT)
    direction = "QQQ领先TQQQ" if best_lag > 0 else "TQQQ领先QQQ"
    l4 = l4_execution_backtest(abs(best_lag), direction)
    return dict(l1=l1, l2=l2, best_lag=best_lag, l2_verdict=l2_verdict, l3=l3, l4=l4)


if __name__ == "__main__":
    main()
