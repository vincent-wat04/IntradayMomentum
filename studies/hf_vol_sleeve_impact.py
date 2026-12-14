"""任务1 收尾(Stage3):把 σ14 换成 HAR-RV 喂 e_vt,对真实 Sleeve 的策略级 ΔSharpe。
—— docs/PROPOSAL_hf_vol_factors.md。预测变好是必要非充分,这里做策略级验证。

引擎记账:simulate 里 expo e 只通过 `sh = side·e·C/fill` 进入,pnl 与 cost 都 ∝ e,
故**当日净收益严格线性于 e**(reimpl_noise 文档)。且 e 只依赖日频 sd(与相位/检查点无关),
30 相位平均收益 ret_d = e_d · mean_phase(base_d)。所以"只换波动目标"的反事实可精确重标:
    s_HAR = s_σ14 × (e_HAR / e_σ14),   e = min(4, 0.02/σ̂)。
无需重跑引擎、无记账近似。基线用 quantkit.backtest.intraday 的实盘 Sleeve 口径(30 相位均值)。

因果对齐(关键):HAR 在行 t 预测 lRV_{t+1}(用 ≤t 的信息),所以它是"开盘前为 t+1 定的波动",
必须 .shift(1) 到 t+1 才能给 t+1 日定仓;否则用到当日自身 RV = 前视。σ14 由 daily_sigma 内部
已 shift(1),天然因果。

尺度:σ14 是 c2c 日波动,e_vt 的 0.02 按 c2c 标定。HAR 来自盘中 RV(open→close),用训练期
(2019–2020)方差比 ratio = Σc2c_var/ΣRV 把 RV 预测换算到 c2c 方差尺度 => σ̂_HAR 是 c2c 日波动,
与 σ14 同尺度、同含义("换估计量"的诚实落地版)。
再给一个敞口匹配版(训练期平均敞口对齐 σ14),把"择时"与"平均杠杆漂移"分开。

python3 studies/hf_vol_sleeve_impact.py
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
from etft.intraday.bars import load_bars
from audit.reimpl_noise import daily_sigma
from quantkit.backtest import intraday as SLEEVE
from quantkit.data import load
from quantkit.stats import realized_vol as RVOL

TAB = Path("../outputs/tables") if Path("../outputs/tables").exists() else Path("outputs/tables")
MAX_LEV, TGT, OOS_Y = 4.0, 0.02, 2021


def sharpe(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else np.nan


def psr(x, sr0=0.0):
    from scipy.stats import skew, kurtosis, norm
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
    sr = x.mean() / x.std() if x.std() > 0 else 0.0
    g3 = skew(x); g4 = kurtosis(x, fisher=False)
    se = np.sqrt((1 - g3 * sr + (g4 - 1) / 4 * sr ** 2) / (n - 1))
    return float(norm.cdf((sr - sr0 / np.sqrt(252)) / se))


def mdd(x):
    eq = (1 + pd.Series(x).fillna(0)).cumprod()
    return float((eq / eq.cummax() - 1).min())


def har_sigma_daily(days):
    """HAR-RV 的次日 c2c 日波动预测,因果对齐到被定仓的那一天(walk-forward,每年重拟,embargo 5)。"""
    m = load.load_min1("QQQ")
    est = RVOL.daily_estimators(m, step=5)
    est["lRV"] = np.log(est["RV"].clip(lower=1e-12))
    est["lRV_d"] = est["lRV"]
    est["lRV_w"] = est["lRV"].rolling(5).mean()
    est["lRV_m"] = est["lRV"].rolling(22).mean()
    est["y"] = est["lRV"].shift(-1)                      # 行 t = 预测 lRV_{t+1}
    xs = ["lRV_d", "lRV_w", "lRV_m"]
    d = est.dropna(subset=xs + ["y"]).copy()
    pred = pd.Series(index=est.index, dtype=float)
    for yr in range(OOS_Y, int(est.index.year.max()) + 1):
        tr = d[d.index.year < yr]
        if len(tr) < 250:
            continue
        tr = tr.iloc[:-5]                                 # embargo 5 日
        X = np.column_stack([np.ones(len(tr))] + [tr[c].to_numpy() for c in xs])
        beta, *_ = la.lstsq(X, tr["y"].to_numpy(), rcond=None)
        te = est[est.index.year == yr]
        Xte = np.column_stack([np.ones(len(te))] + [te[c].to_numpy() for c in xs])
        pred.loc[te.index] = Xte @ beta
    # RV(盘中)→ c2c 日方差:训练期方差比(矩匹配)
    tr_mask = est.index.year < OOS_Y
    c2c_var = est["c2c_ret"] ** 2
    ratio = float(c2c_var[tr_mask].sum() / est["RV"][tr_mask].sum())
    sig = np.sqrt(np.exp(pred) * ratio)                   # 行 t = 对 t+1 的 c2c 日波动预测
    sig.index = pd.to_datetime(sig.index)
    sig = sig.sort_index().shift(1)                       # 因果对齐:给 t+1 日定仓
    return sig.reindex(pd.to_datetime(days)), ratio


def match_alpha(sig_har, sd14, mask):
    """求 α,使 min(4,0.02/(α·σ̂_HAR)) 的平均敞口 = min(4,0.02/σ14) 的平均敞口(在 mask 窗口内)。
    HAR 预测只在 OOS 存在,故在评估窗口内归一化平均杠杆——这是纯分解工具(隔离择时),不含时序前视:
    e_HAR 的时间形状由因果预测固定,α 只定其均值。"""
    tgt = np.nanmean(np.minimum(MAX_LEV, TGT / sd14.to_numpy()[mask]))
    def mean_e(a):
        return np.nanmean(np.minimum(MAX_LEV, TGT / (a * sig_har.to_numpy()[mask])))
    lo, hi = 0.05, 20.0
    for _ in range(80):                                   # 二分(mean_e 关于 α 单调降)
        mid = (lo + hi) / 2
        if mean_e(mid) > tgt:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def blockboot_dsharpe(a, h, bl=10, nboot=5000, seed=0):
    """配对 block bootstrap 的 ΔSharpe(h−a)95% CI。"""
    rng = np.random.default_rng(seed)
    av, hv = a.to_numpy(), h.to_numpy(); n = len(av); nb = max(1, n // bl)
    boots = np.empty(nboot)
    for i in range(nboot):
        st = rng.integers(0, n - bl, nb)
        ix = np.concatenate([np.arange(s, s + bl) for s in st])
        boots[i] = sharpe(hv[ix]) - sharpe(av[ix])
    return np.percentile(boots, [2.5, 97.5])


def report(name, a, h):
    idx = a.index.intersection(h.index)
    a, h = a.loc[idx], h.loc[idx]
    diff = sharpe(h) - sharpe(a)
    lo, hi = blockboot_dsharpe(a, h)
    verdict = "显著改善" if lo > 0 else ("显著变差" if hi < 0 else "含0(不显著)")
    gate = "" if abs(diff) >= 0.15 else "  [|ΔSharpe|<0.15 噪声门槛以下]"
    print(f"\n=== {name}  (OOS {OOS_Y}–, n={len(idx)}) ===")
    print(f"  {'σ14(部署)':<18} Sharpe={sharpe(a):+.3f}  年化={a.mean()*252*100:+5.1f}%  "
          f"日波动={a.std()*100:.3f}%  MDD={mdd(a)*100:+.1f}%  PSR(0)={psr(a):.3f}")
    print(f"  {'HAR-RV':<18} Sharpe={sharpe(h):+.3f}  年化={h.mean()*252*100:+5.1f}%  "
          f"日波动={h.std()*100:.3f}%  MDD={mdd(h)*100:+.1f}%  PSR(0)={psr(h):.3f}")
    print(f"  ΔSharpe(HAR−σ14) = {diff:+.3f}  block-boot 95% CI=[{lo:+.3f},{hi:+.3f}]  {verdict}{gate}")
    yr = pd.DataFrame({"σ14": a, "HAR": h})
    g = yr.groupby(yr.index.year).apply(lambda z: pd.Series({"SR_σ14": sharpe(z["σ14"]), "SR_HAR": sharpe(z["HAR"])}))
    print("  分年 Sharpe:\n" + g.round(2).to_string().replace("\n", "\n  "))
    return dict(name=name, dSharpe=diff, ci_lo=lo, ci_hi=hi)


def main():
    print("跑部署 Sleeve(SLEEVE_DEFAULTS,30 相位均值)...", flush=True)
    b = load_bars("QQQ")
    phases = SLEEVE.run_phases(b)
    s_sig = SLEEVE.phase_average(phases)
    s_sig.index = pd.to_datetime(s_sig.index)

    sd14 = daily_sigma(b.day_close, b.prev_close_adj, 14).reindex(b.days)
    sd14.index = pd.to_datetime(b.days)
    e_sig = np.minimum(MAX_LEV, TGT / sd14)

    sig_har, ratio = har_sigma_daily(b.days)
    print(f"c2c/RV 方差比(训练期标定)= {ratio:.3f};σ̂_HAR 已 shift(1) 因果对齐。")

    days_year = pd.to_datetime(b.days).year.to_numpy()
    oos_mask = days_year >= OOS_Y
    e_raw = np.minimum(MAX_LEV, TGT / sig_har)
    alpha = match_alpha(sig_har, sd14, oos_mask)
    e_lm = np.minimum(MAX_LEV, TGT / (alpha * sig_har))
    print(f"OOS 平均敞口 σ14={np.nanmean(e_sig.to_numpy()[oos_mask]):.2f}  "
          f"HAR(raw,c2c尺度)={np.nanmean(e_raw.to_numpy()[oos_mask]):.2f}  "
          f"HAR(敞口匹配 α={alpha:.3f})={np.nanmean(e_lm.to_numpy()[oos_mask]):.2f}")

    s_raw = s_sig * (e_raw / e_sig).reindex(s_sig.index).fillna(1.0)
    s_lm = s_sig * (e_lm / e_sig).reindex(s_sig.index).fillna(1.0)

    oos = s_sig.index.year >= OOS_Y
    a = s_sig[oos].dropna()
    res = []
    res.append(report("落地换估计量(c2c 同尺度)", a, s_raw[oos].reindex(a.index)))
    res.append(report("敞口匹配(仅择时效应)", a, s_lm[oos].reindex(a.index)))

    out = pd.DataFrame({"s_sig": s_sig, "s_har_raw": s_raw, "s_har_lm": s_lm,
                        "e_sig": e_sig.reindex(s_sig.index), "e_har_raw": e_raw.reindex(s_sig.index)})
    out.to_csv(TAB / "hf_vol_sleeve_impact.csv")
    print(f"\n写出 {TAB/'hf_vol_sleeve_impact.csv'}")


if __name__ == "__main__":
    main()
