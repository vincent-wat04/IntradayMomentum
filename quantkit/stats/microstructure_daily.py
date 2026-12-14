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


# --------------------------------------------------------------------------- buy/sell 分解 + 去 scale
def buysell_factors(sym: str) -> pd.DataFrame:
    """把当日分钟流**分别**算 buy / sell 两侧,再归一化**去掉活动量 scale**,只留不对称信息。
    - buy_frac   = Σvol[r>0] / Σvol[r≠0]           买方成交占比 ∈[0,1](净 OFI 的分侧版,去 scale)
    - rsv_dn_frac= Σr²[r<0] / Σr²[r≠0]            下行已实现半方差占比 ∈[0,1](up/down=buy/sell 的波动版;
                   Patton-Sheppard:下行方差更有持续性/信息)——比净量更干净的不对称度量
    - refl_up/refl_dn = 上行/下行 bar 的 lag1 自激(把 r 的正/负部分单独取 AR(1),天内)——分侧反身性
    - refl_asym = refl_dn − refl_up                下行比上行更自激多少(脆弱的方向性)
    自相关、占比天然 scale-free;不受当日总成交/总波动水平影响。"""
    lr = minute_panel(sym); v = minute_volume(sym).reindex_like(lr)
    r = lr.to_numpy(); vol = v.to_numpy()
    n = len(lr)
    buy_frac = np.full(n, np.nan); rsv_dn = np.full(n, np.nan)
    refl_up = np.full(n, np.nan); refl_dn = np.full(n, np.nan)
    for i in range(n):
        ri = r[i]; vi = vol[i]; m = np.isfinite(ri)
        ri = ri[m]; vi = vi[m] if vi.shape == m.shape else vi[:len(m)][m]
        if len(ri) < 30:
            continue
        up, dn = ri > 0, ri < 0
        vtot = vi[up].sum() + vi[dn].sum()
        if vtot > 0:
            buy_frac[i] = vi[up].sum() / vtot
        e_up, e_dn = np.sum(ri[up] ** 2), np.sum(ri[dn] ** 2)
        if e_up + e_dn > 0:
            rsv_dn[i] = e_dn / (e_up + e_dn)
        pu = np.where(up, ri, 0.0); pd_ = np.where(dn, ri, 0.0)   # 正/负部分
        refl_up[i] = _ac1(pu); refl_dn[i] = _ac1(pd_)
    df = pd.DataFrame(index=lr.index)
    df["buy_frac"] = buy_frac
    df["rsv_dn_frac"] = rsv_dn
    df["refl_up"] = refl_up; df["refl_dn"] = refl_dn
    df["refl_asym"] = refl_dn - refl_up
    return df


def _ac1(x):
    x = np.asarray(x, float)
    a, b = x[1:], x[:-1]
    if a.std() == 0 or b.std() == 0 or len(a) < 10:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def pair_resid_semivar(base: str = "QQQ", letf: str = "TQQQ", lev: float = 3.0) -> pd.DataFrame:
    """LETF 残差 e=r_letf−lev·r_base 的 up/down 分解(buy/sell 版的残差脱钩,去 scale):
    - resid_dn_frac = Σe²[e<0]/Σe²              残差向下(TQQQ 相对 3×QQQ 偏弱)的占比 ∈[0,1]
    - resid_buyfrac = Σ|e|[e>0]/Σ|e|            残差向上(TQQQ 相对偏强)的占比
    占比去掉了残差总强度(resid_rv)的 scale,只留方向性。"""
    rb = minute_panel(base); rl = minute_panel(letf)
    days = rb.index.intersection(rl.index); cols = rb.columns.intersection(rl.columns)
    E = (rl.loc[days, cols].to_numpy() - lev * rb.loc[days, cols].to_numpy())
    n = len(days); dn = np.full(n, np.nan); bf = np.full(n, np.nan)
    for i in range(n):
        e = E[i]; e = e[np.isfinite(e)]
        if len(e) < 30:
            continue
        s2 = np.sum(e ** 2)
        if s2 > 0:
            dn[i] = np.sum(e[e < 0] ** 2) / s2
        a = np.abs(e).sum()
        if a > 0:
            bf[i] = np.abs(e[e > 0]).sum() / a
    return pd.DataFrame({"resid_dn_frac": dn, "resid_buyfrac": bf}, index=days)


# --------------------------------------------------------------------------- 订单簿脆弱性/流动性(长历史代理)
def illiquidity_fragility(sym: str) -> pd.DataFrame:
    """真·盘口脆弱性只有 18 天逐笔;这里用分钟 bar 的**标准流动性代理**覆盖长历史(2019–):
    - amihud  = mean_t |r_t| / $vol_t        Amihud(2002)illiquidity:单位成交额推动的价格 → 越高越脆
    - kyle    = cov(|r|, $vol)/var($vol)      Kyle λ 的 OLS 估计:价格冲击系数
    - roll    = 2·√(−cov(Δp_t,Δp_{t−1}))      Roll(1984)有效价差(负自协方差 → 买卖反弹)
    - rq      = (n/3)·Σ r_t⁴                   已实现四次方(vol-of-vol / 跳跃应力,stress-dial 思路)
    - illiq_c = 同 amihud 但用绝对收益 / √$vol  (对极端成交额不敏感的变体)
    重尾量取 log。都是逐日、天内、因果(用当日算完 → 研究脚本里 ewma_lag 后 shift1)。"""
    df = _rth_minute(sym)
    close = df.pivot(index="date", columns="t", values="close").sort_index()
    vol = df.pivot(index="date", columns="t", values="volume").sort_index()
    lr = np.log(close).diff(axis=1)
    dvol = (close * vol)
    R = lr.to_numpy(); DV = dvol.to_numpy()
    n = len(close)
    amihud = np.full(n, np.nan); kyle = np.full(n, np.nan); roll = np.full(n, np.nan)
    rq = np.full(n, np.nan); illiq_c = np.full(n, np.nan)
    for i in range(n):
        ri = R[i]; dvi = DV[i]; m = np.isfinite(ri) & np.isfinite(dvi) & (dvi > 0)
        if m.sum() < 30:
            continue
        rr = ri[m]; dd = dvi[m]; a = np.abs(rr)
        amihud[i] = np.mean(a / dd) * 1e9
        illiq_c[i] = np.mean(a / np.sqrt(dd)) * 1e4
        if dd.std() > 0:
            kyle[i] = np.cov(a, dd)[0, 1] / dd.var() * 1e9
        if len(rr) > 5:
            c1 = np.cov(rr[1:], rr[:-1])[0, 1]
            roll[i] = 2 * np.sqrt(-c1) if c1 < 0 else 0.0
        rq[i] = len(rr) / 3.0 * np.sum(rr ** 4)
    out = pd.DataFrame(index=close.index)
    out["amihud"] = np.log(np.clip(amihud, 1e-12, None))
    out["kyle"] = np.log(np.clip(kyle, 1e-12, None))
    out["roll"] = roll
    out["rq"] = np.log(np.clip(rq, 1e-16, None))
    out["illiq_c"] = np.log(np.clip(illiq_c, 1e-12, None))
    return out
