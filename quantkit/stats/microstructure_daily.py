"""把 QQQ↔TQQQ(及同系 ETF)的高频交叉动态**聚合到日频**的因子库 —— 任务2。

动机(docs/PROPOSAL_crossdyn_factors.md):逐笔层的 OFI 交叉冲击 / 交叉自激 / 领先滞后太小、过不了成本,
作为执行信号已判死;但同一微结构带**慢变 regime 信息**(耦合紧度、流的反身性、LETF 残差压力)。
这里从**分钟 bar**(长历史:QQQ/TQQQ/SPY/IWM/DIA/XL* 2019–)构造这些量的**代理**,日频聚合,
再在研究脚本里用长半衰期 EWMA 平滑(慢衰减)。真·亚秒量只有 18 天,用于代理有效性验证(另见脚本)。

所有量严格按天内计算(不跨夜),对齐到 (date, bar_end_time)。因果:EWMA 后统一 shift(1)。

主入口:
    pair_daily_factors("QQQ", "TQQQ", lev=3.0)  -> 每日 DataFrame(残差脱钩/耦合/领先/反身/OFI 代理)
    system_concentration([...])                  -> 每日跨资产相关阵的集中度(广度/碎片化)
    ewma_lag(series, halflife)                   -> EWMA(halflife) 后 shift(1)(慢因子、因果)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quantkit.data import load

RTH_LO, RTH_HI = "09:31", "16:00"


# --------------------------------------------------------------------------- 基础:分钟收益/成交量面板
def _rth_minute(sym: str) -> pd.DataFrame:
    """RTH 1 分钟 bar,返回列 [date, tk(bar结束时点), close, volume]。"""
    df = load.load_min1(sym)[["close", "volume"]].copy()
    tk = df.index.strftime("%H:%M")
    df = df[(tk >= RTH_LO) & (tk <= RTH_HI)]
    df["date"] = df.index.normalize()
    df["t"] = df.index.strftime("%H:%M")
    return df


def minute_panel(sym: str) -> pd.DataFrame:
    """返回宽表:index=date, columns=bar时点,值=天内 log 收益(每天首 bar=NaN,不跨夜)。附带 volume 宽表见 minute_volume。"""
    df = _rth_minute(sym)
    close = df.pivot(index="date", columns="t", values="close").sort_index()
    lr = np.log(close).diff(axis=1)      # 天内逐 bar log 收益;首列=NaN
    return lr


def minute_volume(sym: str) -> pd.DataFrame:
    df = _rth_minute(sym)
    return df.pivot(index="date", columns="t", values="volume").sort_index()


def _signed_vol_ofi(sym: str) -> pd.Series:
    """tick-rule 带符号成交量的当日净 OFI 代理:Σ sign(Δclose)·vol / Σ vol ∈ [-1,1]。"""
    lr = minute_panel(sym); v = minute_volume(sym).reindex_like(lr)
    s = np.sign(lr)
    num = (s * v).sum(axis=1, skipna=True)
    den = v.where(lr.notna()).sum(axis=1, skipna=True)
    return (num / den.replace(0, np.nan)).rename("ofi")


# --------------------------------------------------------------------------- 反身性代理(单标的脆弱度)
def reflexivity(sym: str) -> pd.DataFrame:
    """日内波动自激代理:|r| 的 AR(1) 自相关(lag1),及 r² 的 lag1 自相关。越高 = 越反身/脆弱。"""
    lr = minute_panel(sym)
    out = {}
    for name, transform in [("refl_abs", np.abs), ("refl_sq", np.square)]:
        x = transform(lr)
        # 逐日 lag1 自相关:corr(x_t, x_{t-1}) 天内
        x0 = x.to_numpy()
        res = np.full(len(x), np.nan)
        for i in range(len(x)):
            row = x0[i]
            row = row[np.isfinite(row)]
            if len(row) > 30 and row.std() > 0:
                a, b = row[1:], row[:-1]
                sa, sb = a.std(), b.std()
                if sa > 0 and sb > 0:
                    res[i] = np.corrcoef(a, b)[0, 1]
        out[name] = pd.Series(res, index=x.index)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- 配对:残差脱钩 / 耦合 / 领先
def pair_daily_factors(base: str = "QQQ", letf: str = "TQQQ", lev: float = 3.0,
                       leadlag_max: int = 5) -> pd.DataFrame:
    """QQQ↔TQQQ 的日频交叉动态因子。返回 index=date 的 DataFrame。"""
    rb = minute_panel(base)
    rl = minute_panel(letf)
    days = rb.index.intersection(rl.index)
    cols = rb.columns.intersection(rl.columns)
    rb = rb.loc[days, cols]; rl = rl.loc[days, cols]
    B = rb.to_numpy(); L = rl.to_numpy()

    resid = L - lev * B                                  # 分钟残差 e_t = r_letf - lev·r_base
    n = len(days)
    resid_rv = np.full(n, np.nan); resid_signed = np.full(n, np.nan)
    beta = np.full(n, np.nan); r2 = np.full(n, np.nan); leadlag = np.full(n, np.nan)
    base_rv = np.full(n, np.nan)

    for i in range(n):
        e = resid[i]; b = B[i]; l = L[i]
        m = np.isfinite(e)
        if m.sum() > 30:
            ee = e[m]
            resid_rv[i] = np.sum(ee ** 2)
            resid_signed[i] = np.sign(ee.sum()) * np.sqrt(resid_rv[i])
        mm = np.isfinite(b) & np.isfinite(l)
        if mm.sum() > 30:
            bb, ll = b[mm], l[mm]
            base_rv[i] = np.sum(bb ** 2)
            vb = bb.var()
            if vb > 0:
                cov = np.cov(ll, bb)
                beta[i] = cov[0, 1] / cov[1, 1]
                # R² of l ~ beta·b (contemporaneous coupling tightness)
                pred = beta[i] * bb
                ss = np.sum((ll - ll.mean()) ** 2)
                r2[i] = 1 - np.sum((ll - pred) ** 2) / ss if ss > 0 else np.nan
                # lead-lag asymmetry: base 领先 letf 的互相关 − 反向(分钟尺度,粗代理)
                fwd = bwd = 0.0
                for k in range(1, leadlag_max + 1):
                    if len(bb) > k:
                        fwd += _corr(bb[:-k], ll[k:])     # base_t vs letf_{t+k}
                        bwd += _corr(ll[:-k], bb[k:])     # letf_t vs base_{t+k}
                leadlag[i] = fwd - bwd

    df = pd.DataFrame(index=days)
    df["resid_rv"] = resid_rv                            # 残差脱钩强度(LETF 专属压力)
    df["resid_rv_norm"] = resid_rv / np.where(base_rv > 0, base_rv, np.nan)  # 相对 base 盘中方差
    df["resid_signed"] = resid_signed                    # 带符号残差漂移(反转检验)
    df["beta"] = beta                                    # 同期 β(≈lev;漂移=脱钩)
    df["beta_gap"] = np.abs(beta - lev)
    df["coupling_r2"] = r2                               # 耦合紧度
    df["leadlag"] = leadlag                              # 分钟级领先不对称(粗)
    df["ofi_base"] = _signed_vol_ofi(base).reindex(days)
    df["ofi_letf"] = _signed_vol_ofi(letf).reindex(days)
    df["ofi_gap"] = df["ofi_letf"] - df["ofi_base"]      # LETF 流相对 base 的偏离
    refl_b = reflexivity(base).reindex(days).add_suffix("_base")
    refl_l = reflexivity(letf).reindex(days).add_suffix("_letf")
    return pd.concat([df, refl_b, refl_l], axis=1)


def _corr(a, b):
    if len(a) < 5:
        return 0.0
    sa, sb = a.std(), b.std()
    if sa == 0 or sb == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


# --------------------------------------------------------------------------- 跨资产系统:相关集中度
def system_concentration(syms=("QQQ", "SPY", "IWM", "DIA", "XLK", "XLF", "XLE", "XLY", "XLV", "XLI")) -> pd.DataFrame:
    """每日 {syms} 分钟收益同期相关阵的集中度:最大特征值占比 λ1/Σλ、participation ratio。
    单一主模态(λ1 占比高)= 市场齐涨齐跌/系统性 regime;碎片化 = 低。长历史可得。"""
    panels = {}
    for s in syms:
        try:
            panels[s] = minute_panel(s)
        except Exception:
            continue
    syms = list(panels)
    days = None
    for p in panels.values():
        days = p.index if days is None else days.intersection(p.index)
    cols = None
    for p in panels.values():
        cols = p.columns if cols is None else cols.intersection(p.columns)
    arrs = {s: panels[s].loc[days, cols].to_numpy() for s in syms}
    n = len(days); k = len(syms)
    lam1 = np.full(n, np.nan); pr = np.full(n, np.nan); meancorr = np.full(n, np.nan)
    for i in range(n):
        M = np.column_stack([arrs[s][i] for s in syms])
        m = np.all(np.isfinite(M), axis=1)
        if m.sum() > 30:
            X = M[m]
            if (X.std(axis=0) > 0).all():
                C = np.corrcoef(X.T)
                w = np.linalg.eigvalsh(C)
                w = w[w > 0]
                lam1[i] = w[-1] / w.sum()
                pr[i] = (w.sum() ** 2) / np.sum(w ** 2) / k      # participation ratio ∈ (0,1]
                iu = np.triu_indices(k, 1)
                meancorr[i] = C[iu].mean()
    return pd.DataFrame({"sys_lam1": lam1, "sys_pr": pr, "sys_meancorr": meancorr}, index=days)


# --------------------------------------------------------------------------- 慢因子:EWMA + 因果滞后
def ewma_lag(s: pd.Series, halflife: float) -> pd.Series:
    """长半衰期 EWMA 平滑后 shift(1)(开盘前可知)。这是把噪声日频量变成『慢衰减』慢因子的关键步。"""
    return s.ewm(halflife=halflife, min_periods=max(3, int(halflife))).mean().shift(1)


def autocorr(s: pd.Series, lag: int = 1) -> float:
    s = s.dropna()
    return float(s.autocorr(lag)) if len(s) > lag + 5 else np.nan
