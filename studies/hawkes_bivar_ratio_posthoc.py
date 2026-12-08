"""事后探索(E1,非预注册):双变量 η 矩阵的比例/交叉项能否区分崩盘。
用户问 η_bb/η_bs(买自激 / 卖诱发买 = 买盘有多"自主")。一并把 4 个 η 项全看,
以及 η_sb(买诱发卖 = 顺强派发)这个坐庄最相关的项。复用 round2 缓存的拟合,不重拟。
**诚实计数**:至此已看过 池化η、ρ、A=bb−ss、现在 bb/bs + 4 项 + sb —— 多重检验,
任何单项显著都要按家族校正打折、需样本外确认,是线索不是证据。
python3 hawkes_bivar_ratio_posthoc.py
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
from hawkes_bivar_crash_study import rolling_bivariate, merge_to_panel, build_panel
from hawkes_endogeneity_crash_study import _cluster_boot_coef

TAB = Path("../outputs/tables") if Path("../outputs/tables").exists() else Path("outputs/tables")
EPS = 0.02   # 分母保护:η_bs 低于此视为"几乎没有卖诱发买"


def boot_diff(a, b, B=5000):
    rng = np.random.default_rng(0)
    a = np.asarray(a); b = np.asarray(b)
    d = a.mean() - b.mean()
    bt = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(B)]
    lo, hi = np.percentile(bt, [2.5, 97.5])
    return d, lo, hi


def main():
    P, M = build_panel()
    F = rolling_bivariate()
    ec = ["rho", "eta_bb", "eta_ss", "eta_bs", "eta_sb"]
    F = F[np.isfinite(F[ec]).all(axis=1)]
    F = F[(F.rho >= 0) & (F.rho <= 2) & (F[["eta_bb", "eta_ss", "eta_bs", "eta_sb"]].abs() <= 3).all(axis=1)]
    PM = merge_to_panel(P, F)
    # 比例与份额(有界更稳健)+ 交叉项
    PM["ratio_bbs"] = PM.eta_bb / np.maximum(PM.eta_bs, EPS)         # 用户问的 η_bb/η_bs(分母保护)
    PM["share_bb"] = PM.eta_bb / np.maximum(PM.eta_bb + PM.eta_bs, 1e-9)  # bb/(bb+bs) ∈[0,1] 有界版
    PM["log_bbs"] = np.log((PM.eta_bb + EPS) / (PM.eta_bs + EPS))    # 对称的 log 比例
    # cap 一下 ratio 防极端
    PM["ratio_bbs"] = PM["ratio_bbs"].clip(0, 10)

    print("=" * 100)
    print("峰对齐:4 个 η 项 + 比例(crash vs held),按 τ(min)")
    print("=" * 100)
    rows = []
    for cls in ("crash", "held"):
        sub = PM[PM.cls == cls]
        for tau in range(-16, 17, 4):
            v = sub[sub.bars_to_peak == tau]
            rows.append(dict(cls=cls, tau=tau, eta_bb=v.eta_bb.mean(), eta_bs=v.eta_bs.mean(),
                             eta_sb=v.eta_sb.mean(), eta_ss=v.eta_ss.mean(),
                             bb_bs=v.ratio_bbs.median(), share_bb=v.share_bb.mean()))
    T = pd.DataFrame(rows)
    for cls in ("crash", "held"):
        print(f"\n--- {cls}")
        print(T[T.cls == cls].drop(columns="cls").round(3).to_string(index=False))

    print("\n" + "=" * 100)
    print("峰前[-10,0] 各量 crash vs held(聚类到 symbol-day,bootstrap 差值 95%CI)")
    print("=" * 100)

    def pre(cls, col, w=(-10, 0)):
        s = PM[(PM.cls == cls) & (PM.bars_to_peak.between(*w))]
        return s.groupby(["symbol", "date"])[col].mean().dropna()
    tests = []
    for col in ("ratio_bbs", "share_bb", "log_bbs", "eta_bb", "eta_bs", "eta_sb", "eta_ss"):
        cr, hd = pre("crash", col), pre("held", col)
        d, lo, hi = boot_diff(cr.values, hd.values)
        sig = lo > 0 or hi < 0
        tests.append((f"H1·{col}", sig))
        print(f"  {col:10s} crash={cr.mean():+.3f} held={hd.mean():+.3f} 差={d:+.3f} CI=[{lo:+.3f},{hi:+.3f}] {'**显著**' if sig else '含0'}")

    print("\n" + "=" * 100)
    print("增量预测:控住 runup+logvol 后,比例/交叉项预测未来10min回撤(聚类 bootstrap)")
    print("=" * 100)
    d = PM.dropna(subset=["fwd_dd", "ratio_bbs", "share_bb", "eta_sb", "runup_so_far"]).copy()
    d = d[d.runup_so_far > 0]
    d["daykey"] = d.symbol + "|" + d.date
    d["logvol"] = np.log1p(d.session_volume.fillna(0))
    d["fwd_dd_bp"] = d.fwd_dd * 1e4
    base = _cluster_boot_coef(d, "fwd_dd_bp", ["runup_so_far", "logvol"])
    for feat in ("share_bb", "log_bbs", "eta_sb"):
        if feat == "log_bbs":
            d["log_bbs"] = np.log((d.eta_bb + EPS) / (d.eta_bs + EPS))
        full = _cluster_boot_coef(d, "fwd_dd_bp", ["runup_so_far", "logvol", feat])
        r = full[feat]; sig = r["lo"] > 0 or r["hi"] < 0
        tests.append((f"H3·{feat}", sig))
        print(f"  +{feat:10s} coef={r['coef']:+.2f}bp CI=[{r['lo']:+.2f},{r['hi']:+.2f}] ΔR²={full['_r2']-base['_r2']:+.5f} {'**显著**' if sig else '含0'}")

    nsig = sum(s for _, s in tests); ntot = len(tests)
    print("\n" + "=" * 100)
    print(f"多重检验计数:本脚本 {ntot} 个检验,{nsig} 个过未校正 95%。"
          f"连同之前(池化η/ρ/A 共 ~9 个),家族已 ~{ntot+9} 个 —— Bonferroni 95% 需 ~{0.05/(ntot+9):.4f} 水平,"
          f"贴着 0 的勉强显著基本都过不了。任何正结果=事后线索,须样本外确认。")
    T.to_csv(TAB / "hawkes_bivar_ratio_posthoc_peak.csv", index=False)


if __name__ == "__main__":
    main()
