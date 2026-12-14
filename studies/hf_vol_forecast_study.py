"""HF 已实现波动因子能否改进 Sleeve 的 σ14 波动预测(e_vt=min(4,0.02/σ14) 的输入)
—— docs/PROPOSAL_hf_vol_factors.md(预注册)。任务1。
目标:预测次日已实现波动 RV_{t+1}。对比部署基线(14d c2c σ14、14d 均值 RV)vs HAR-RV / +跳价 / +半方差。
样本外 walk-forward(每年重拟,embargo),指标 QLIKE + log-RV 的 R²。
python3 hf_vol_forecast_study.py
"""
from __future__ import annotations
import os, sys, warnings
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ.setdefault(_v,"1")
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from quantkit.data import load
from quantkit.stats import realized_vol as RVOL

TAB = Path("../outputs/tables") if Path("../outputs/tables").exists() else Path("outputs/tables")


def qlike(rv_true, var_pred):
    x = rv_true / var_pred
    return np.mean(x - np.log(x) - 1)


def build():
    m = load.load_min1("QQQ")   # time_key index, close
    est = RVOL.daily_estimators(m, step=5)
    est["s14"] = RVOL.sigma14_c2c(est, 14)
    for c in ["RV", "BV", "JV", "RSV_up", "RSV_dn"]:
        est[f"l{c}"] = np.log(est[c].clip(lower=1e-12))
    # HAR 分量(PIT:用 ≤ t)
    est["lRV_d"] = est["lRV"]
    est["lRV_w"] = est["lRV"].rolling(5).mean()
    est["lRV_m"] = est["lRV"].rolling(22).mean()
    est["lBV_d"] = est["lBV"]; est["lBV_w"] = est["lBV"].rolling(5).mean(); est["lBV_m"] = est["lBV"].rolling(22).mean()
    est["lRSVdn_d"] = est["lRSV_dn"]; est["lRSVdn_w"] = est["lRSV_dn"].rolling(5).mean()
    est["lRSVup_d"] = est["lRSV_up"]
    est["MA14_RV"] = est["RV"].rolling(14).mean()
    est["y"] = est["lRV"].shift(-1)   # 预测次日 log RV
    est["RV_next"] = est["RV"].shift(-1)
    return est.dropna(subset=["lRV", "s14"])


def wf_predict(d, xs, refit="Y", embargo=5, start_year=2021):
    """walk-forward:每年用截至上年末(留 embargo)的数据拟合 OLS,预测该年。返回样本外 logRV 预测 Series。"""
    import numpy.linalg as la
    d = d.dropna(subset=xs + ["y"]).copy()
    years = sorted(d.index.year.unique())
    pred = pd.Series(index=d.index, dtype=float)
    for yr in [y for y in years if y >= start_year]:
        tr = d[d.index.year < yr]
        if len(tr) < 250: continue
        tr = tr.iloc[:-embargo] if embargo else tr
        X = np.column_stack([np.ones(len(tr))] + [tr[c].to_numpy() for c in xs]); Y = tr["y"].to_numpy()
        beta, *_ = la.lstsq(X, Y, rcond=None)
        te = d[d.index.year == yr]
        Xte = np.column_stack([np.ones(len(te))] + [te[c].to_numpy() for c in xs])
        pred.loc[te.index] = Xte @ beta
    return pred


def main():
    est = build()
    print(f"QQQ 日度已实现波动面板 {len(est)} 天 {est.index.min().date()}..{est.index.max().date()}")
    oos = est[est.index.year >= 2021]
    rv_true = oos["RV_next"].to_numpy()

    # 基线1:部署 σ14(c2c 方差)。尺度与 RV 不同,用训练集均值比标定成 RV 预测。
    scale = (est[est.index.year < 2021]["RV_next"] / (est[est.index.year < 2021]["s14"]**2)).median()
    var_s14 = (oos["s14"]**2 * scale).to_numpy()
    # 基线2:14 日均值 RV(同窗口,RV 替 c2c)
    var_ma14 = oos["MA14_RV"].to_numpy()
    # 基线3:RW(昨日 RV)
    var_rw = oos["RV"].to_numpy()

    models = {
        "HAR-RV": ["lRV_d", "lRV_w", "lRV_m"],
        "HAR-RV-J(+跳价)": ["lBV_d", "lBV_w", "lBV_m", "lJV"],
        "HAR-SV(+半方差,上/下)": ["lRSVdn_d", "lRSVdn_w", "lRSVup_d", "lRV_w", "lRV_m"],
    }
    est["lJV"] = np.log(est["JV"].clip(lower=1e-12))
    rows = []
    # 基线
    for name, var_pred in [("部署σ14(c2c)", var_s14), ("MA14-RV", var_ma14), ("RW(昨日RV)", var_rw)]:
        ok = np.isfinite(rv_true) & np.isfinite(var_pred) & (var_pred > 0)
        q = qlike(rv_true[ok], var_pred[ok])
        lp = np.log(var_pred[ok]); r2 = 1 - np.sum((np.log(rv_true[ok]) - lp)**2) / np.sum((np.log(rv_true[ok]) - np.log(rv_true[ok]).mean())**2)
        rows.append(dict(model=name, QLIKE=q, logRV_R2=r2, n=int(ok.sum())))
    # HAR 模型(样本外预测)
    for name, xs in models.items():
        p = wf_predict(est, xs)
        pe = p.reindex(oos.index)
        var_pred = np.exp(pe.to_numpy())
        ok = np.isfinite(rv_true) & np.isfinite(var_pred) & (var_pred > 0)
        q = qlike(rv_true[ok], var_pred[ok])
        lp = np.log(var_pred[ok]); yt = np.log(rv_true[ok])
        r2 = 1 - np.sum((yt - lp)**2) / np.sum((yt - yt.mean())**2)
        rows.append(dict(model=name, QLIKE=q, logRV_R2=r2, n=int(ok.sum())))
    R = pd.DataFrame(rows)
    print("\n次日已实现波动预测,样本外(2021–),QLIKE 越小越好 / log-RV R² 越大越好:")
    print(R.round(4).to_string(index=False))
    base_q = R[R.model=="部署σ14(c2c)"].QLIKE.iloc[0]
    best = R.sort_values("QLIKE").iloc[0]
    print(f"\n  部署 σ14 QLIKE={base_q:.4f};最佳={best.model} QLIKE={best.QLIKE:.4f}(改进 {100*(base_q-best.QLIKE)/base_q:.0f}%)")
    R.to_csv(TAB / "hf_vol_forecast.csv", index=False)

    # ---- Stage 2:波动目标控制质量(更好的预测 => 实现波动更贴近 2% 目标、更稳)----
    print("\nStage2 波动目标控制:pos=min(4,0.02/σ̂),目标化 QQQ 次日 c2c 收益,实现波动应贴近 2% 且稳")
    har = wf_predict(est, ["lRV_d","lRV_w","lRV_m"]).reindex(oos.index)
    sig_har = np.sqrt(np.exp(har.to_numpy()))            # HAR 预测的日波动(来自 RV)
    sig_s14 = (oos["s14"] * np.sqrt(scale)).to_numpy()   # σ14 标定到 RV 尺度的日波动
    r_next = oos["c2c_ret"].shift(-1).to_numpy()
    rows2 = []
    for name, sig in [("部署σ14", sig_s14), ("HAR-RV", sig_har)]:
        pos = np.clip(0.02 / sig, 0, 4)
        pnl = pos * r_next
        ok = np.isfinite(pnl)
        realized = np.nanstd(pnl[ok])                     # 实现日波动
        # 分年实现波动的离散度(vol-of-vol:控制稳定性)
        yv = pd.Series(pnl[ok], index=oos.index[ok]).groupby(lambda d: d.year).std()
        rows2.append(dict(forecast=name, realized_daily_vol=realized, target=0.02,
                          vol_of_vol=yv.std(), yearly=dict(yv.round(4))))
    for r in rows2:
        print(f"  {r['forecast']}: 实现日波动={r['realized_daily_vol']:.4f}(目标0.02) 分年波动离散={r['vol_of_vol']:.4f}  分年={r['yearly']}")
    print("  (实现波动更贴近 0.02 且分年离散更小 => 波动目标控制更好 => Sleeve 风险更稳)")


if __name__ == "__main__":
    main()
