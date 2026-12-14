"""任务2 主检验:QQQ↔TQQQ 交叉动态的『聚合·慢衰减』日因子 —— docs/PROPOSAL_crossdyn_factors.md。
(1) 持续性:原始日量 vs EWMA 慢因子的自相关(必须高 = 慢衰减,否则不是我们要的因子);
(2) H1 脆弱度→波动:慢因子**增量于** HAR-RV + log-VXN + RV21pct 预测次日/未来5日 RV(OOS walk-forward, ΔR²/QLIKE);
(3) H3 残差漂移→反转:带符号残差漂移预测次日 QQQ 收益(诚实、预计弱)。
python3 studies/crossdyn_factor_study.py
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
from quantkit.data import load
from quantkit import paths
from quantkit.stats import realized_vol as RVOL
from quantkit.stats import microstructure_daily as MD

TAB = Path("../outputs/tables") if Path("../outputs/tables").exists() else Path("outputs/tables")
CACHE = Path("../data_hf") if Path("../data_hf").exists() else Path("data_hf")
CACHE.mkdir(exist_ok=True)
OOS_Y, HLS = 2021, [5, 10, 20]


def build_factors():
    fp = CACHE / "crossdyn_daily_factors.parquet"
    if fp.exists():
        return pd.read_parquet(fp)
    print("构造配对交叉动态因子(QQQ↔TQQQ)...", flush=True)
    pair = MD.pair_daily_factors("QQQ", "TQQQ", lev=3.0)
    print("构造跨资产系统集中度...", flush=True)
    sysf = MD.system_concentration()
    f = pair.join(sysf, how="left")
    f.to_parquet(fp)
    print(f"因子面板 {f.shape}  {f.index.min().date()}..{f.index.max().date()} -> {fp}")
    return f


def vol_panel():
    """QQQ 日 RV(5min),log,HAR 分量,目标 lRV_{t+1} 与 5 日前瞻;控制变量 VXN、RV21 百分位。"""
    m = load.load_min1("QQQ")
    est = RVOL.daily_estimators(m, step=5)
    est["lRV"] = np.log(est["RV"].clip(lower=1e-12))
    est["lRV_d"] = est["lRV"]; est["lRV_w"] = est["lRV"].rolling(5).mean(); est["lRV_m"] = est["lRV"].rolling(22).mean()
    est["y1"] = est["lRV"].shift(-1)
    est["y5"] = np.log(est["RV"].rolling(5).mean().clip(lower=1e-12)).shift(-5)   # 未来5日均 RV(log)
    # VXN(Nasdaq 隐含波动),已知于 t(shift 1)
    try:
        vxn = pd.read_parquet(paths.raw("cboe", "VXN.parquet"))["close"]
        vxn.index = pd.to_datetime(vxn.index).normalize()
        est["lvxn"] = np.log(vxn.reindex(est.index).ffill()).shift(1)
    except Exception:
        est["lvxn"] = np.nan
    # RV21 百分位(部署 core 用的那个):用 c2c 日收益的 21d 滚动 std 的 504d 因果百分位,已 shift 1
    from quantkit.backtest.daily import causal_percentile
    est["rv21pct"] = causal_percentile(est["c2c_ret"].rolling(21).std(), 504).shift(1)
    return est


def wf_resid(y, X, start_year=OOS_Y, embargo=5):
    """walk-forward OLS 残差化预测:返回样本外预测 Series(与 y 对齐)。X 含常数列由内部加。"""
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    pred = pd.Series(index=d.index, dtype=float)
    cols = list(X.columns)
    for yr in range(start_year, int(d.index.year.max()) + 1):
        tr = d[d.index.year < yr]
        if len(tr) < 250:
            continue
        tr = tr.iloc[:-embargo] if embargo else tr
        Xtr = np.column_stack([np.ones(len(tr))] + [tr[c].to_numpy() for c in cols])
        beta, *_ = la.lstsq(Xtr, tr["y"].to_numpy(), rcond=None)
        te = d[d.index.year == yr]
        Xte = np.column_stack([np.ones(len(te))] + [te[c].to_numpy() for c in cols])
        pred.loc[te.index] = Xte @ beta
    return pred


def oos_scores(y, pred):
    d = pd.concat([y.rename("y"), pred.rename("p")], axis=1).dropna()
    d = d[d.index.year >= OOS_Y]
    yt, lp = d["y"].to_numpy(), d["p"].to_numpy()
    r2 = 1 - np.sum((yt - lp) ** 2) / np.sum((yt - yt.mean()) ** 2)
    q = np.mean(np.exp(yt) / np.exp(lp) - (yt - lp) - 1)   # QLIKE(log 输入)
    return r2, q, len(d)


def persistence(f):
    print("\n== (1) 持续性:原始日量 vs EWMA 慢因子的自相关(lag1/lag5/lag10)==")
    cand = ["resid_rv", "resid_rv_norm", "coupling_r2", "beta_gap", "leadlag",
            "ofi_gap", "refl_abs_base", "refl_abs_letf", "sys_lam1", "sys_pr", "sys_meancorr"]
    rows = []
    for c in [x for x in cand if x in f.columns]:
        raw = f[c]
        ac = [MD.autocorr(raw, k) for k in (1, 5, 10)]
        sm = raw.ewm(halflife=10, min_periods=10).mean()
        acs = [MD.autocorr(sm, k) for k in (1, 5, 10)]
        rows.append(dict(factor=c, raw_ac1=ac[0], raw_ac5=ac[1], raw_ac10=ac[2],
                         ewma10_ac1=acs[0], ewma10_ac5=acs[1], ewma10_ac10=acs[2]))
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def h1_incremental_vol(f, est):
    print("\n== (2) H1 脆弱度→波动:慢因子增量于 HAR-RV + log-VXN + RV21pct(OOS 2021–)==")
    # 控制集(全部 PIT):HAR 分量 + VXN + RV21pct
    ctrl = est[["lRV_d", "lRV_w", "lRV_m", "lvxn", "rv21pct"]].copy()
    fac_names = ["resid_rv", "resid_rv_norm", "coupling_r2", "beta_gap", "leadlag",
                 "ofi_gap", "refl_abs_base", "refl_abs_letf", "refl_sq_base",
                 "sys_lam1", "sys_pr", "sys_meancorr"]
    fac_names = [c for c in fac_names if c in f.columns]
    for target in ["y1", "y5"]:
        y = est[target]
        base_pred = wf_resid(y, ctrl)
        br2, bq, n = oos_scores(y, base_pred)
        print(f"\n  目标={target}  控制集(HAR+VXN+RV21pct): OOS logRV R²={br2:.4f} QLIKE={bq:.4f} n={n}")
        res = []
        for fac in fac_names:
            for H in HLS:
                xf = MD.ewma_lag(f[fac], H).reindex(est.index).rename(f"{fac}_h{H}")
                # 因子对控制残差的增量:直接把因子加入回归
                X = pd.concat([ctrl, xf], axis=1)
                p = wf_resid(y, X)
                r2, q, nn = oos_scores(y, p)
                res.append(dict(factor=fac, H=H, dR2=r2 - br2, dQLIKE=q - bq, R2=r2))
        R = pd.DataFrame(res).sort_values("dR2", ascending=False)
        print(R.round(4).to_string(index=False))
        R.to_csv(TAB / f"crossdyn_h1_{target}.csv", index=False)


def h3_resid_reversal(f, est):
    print("\n== (3) H3 带符号残差漂移 → 次日 QQQ 收益(诚实检验)==")
    r_next = est["c2c_ret"].shift(-1)
    rows = []
    for fac in ["resid_signed", "ofi_gap", "ofi_base", "ofi_letf"]:
        if fac not in f.columns:
            continue
        for H in HLS:
            x = MD.ewma_lag(f[fac], H).reindex(est.index)
            d = pd.concat([x.rename("x"), r_next.rename("r")], axis=1).dropna()
            d = d[d.index.year >= OOS_Y]
            if len(d) < 100:
                continue
            # 符号命中率 + 相关
            ic = d["x"].corr(d["r"])
            hit = np.mean(np.sign(d["x"]) == np.sign(d["r"]))
            rows.append(dict(factor=fac, H=H, IC=ic, hit=hit, n=len(d)))
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def main():
    f = build_factors()
    est = vol_panel()
    persistence(f)
    h1_incremental_vol(f, est)
    h3_resid_reversal(f, est)


if __name__ == "__main__":
    main()
