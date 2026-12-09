"""QQQ OFI -> TQQQ 未来 mid:自身收益正交 + 排除 NDX 共同因子的诊断
—— docs/PROPOSAL_tqqq_leadlag_exec.md §round5(预注册)。回答两个问题:
  (3a) 1s 上 TQQQ 自身收益是否有反转效应?对 QQQ OFI 的滞后预测系数,"正交自身收益前/后"符号是否翻转?
       (文献:5min 上 OFI 未正交时与同期收益正相关、与滞后收益负相关;正交后与滞后收益转正)
  (3b) OFI cross-impact 要不要排除 NDX?QQQ≈NDX,用 TQQQ 残差 rr=r_T−3·r_Q 去掉共同因子再看。
python3 ofi_orthogonalization_study.py
"""
from __future__ import annotations
import os, sys, warnings
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ.setdefault(_v,"1")
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ofi_relvalue_study import _book_by_day, _build_panel

TAB = Path("../outputs/tables") if Path("../outputs/tables").exists() else Path("outputs/tables")

def day_cluster_ols(d, y, xs, B=500):
    import numpy.linalg as la
    d = d.dropna(subset=[y]+xs)
    X = np.column_stack([np.ones(len(d))]+[d[c].to_numpy(float) for c in xs]); Y=d[y].to_numpy(float)
    beta,*_ = la.lstsq(X,Y,rcond=None)
    keys=d["day"].to_numpy(); uk=pd.unique(keys); pos={k:np.where(keys==k)[0] for k in uk}
    rng=np.random.default_rng(0); draws=np.empty((B,X.shape[1]))
    for b in range(B):
        s=rng.choice(uk,len(uk),replace=True); rows=np.concatenate([pos[k] for k in s])
        draws[b],*_=la.lstsq(X[rows],Y[rows],rcond=None)
    out={}
    for i,c in enumerate(["const"]+xs):
        lo,hi=np.percentile(draws[:,i],[2.5,97.5]); out[c]=(beta[i],lo,hi)
    return out

def main():
    cache = Path("/projects/sandbox/data_hf/ofi_panel.parquet")
    if cache.exists():
        print("载入缓存 1s OFI 面板..."); P = pd.read_parquet(cache)
    else:
        print("构建 1s OFI 面板(QQQ/TQQQ,mdrec)...")
        P, _ = _build_panel(_book_by_day("US.QQQ"), _book_by_day("US.TQQQ")); P.to_parquet(cache)
    g=P.groupby("day",group_keys=False)
    P=P.copy()
    P["rT"]=g["logmidT"].transform(lambda s:s.diff())*1e4      # TQQQ 本桶收益(bp)
    P["rQ"]=g["logmidQ"].transform(lambda s:s.diff())*1e4
    P["rT_f1"]=g["logmidT"].transform(lambda s:s.shift(-1)-s)*1e4  # 未来1桶
    P["rQ_f1"]=g["logmidQ"].transform(lambda s:s.shift(-1)-s)*1e4
    P["rT_lag"]=g["logmidT"].transform(lambda s:s.diff().shift(1))*1e4  # 上一桶
    P["rr_T"]=P.rT-3*P.rQ                                       # 去共同因子的 TQQQ 残差收益
    P["rr_T_f1"]=P.rT_f1-3*P.rQ_f1

    print("\n"+"="*96+"\n(3a) TQQQ 1s 自身收益反转 + QQQ OFI 滞后预测:正交前/后\n"+"="*96)
    # 自相关
    ac=P.dropna(subset=["rT","rT_lag"])
    rho1=np.corrcoef(ac.rT, ac.rT_lag)[0,1]
    print(f"  TQQQ 1s 收益一阶自相关 corr(r_t, r_t-1) = {rho1:+.3f}  "
          f"({'有反转(负)' if rho1<0 else '无反转/动量(正)'})")
    # 同期:r_T(t) ~ ofiQ(t) / ofiT(t)
    c0=day_cluster_ols(P,"rT",["ofiQ"]); c1=day_cluster_ols(P,"rT",["ofiT"])
    print(f"  同期 r_T(t)~ofiQ(t): coef={c0['ofiQ'][0]:+.3f}bp (期望+,共同因子);  ~ofiT(t): coef={c1['ofiT'][0]:+.3f}bp")
    # 预测:r_T(t+1) ~ ofiQ(t) —— raw vs 逐步加控制
    specs=[("raw: ~ofiQ",["ofiQ"]),
           ("+自身OFI: ~ofiQ+ofiT",["ofiQ","ofiT"]),
           ("+自身滞后收益(正交反转): ~ofiQ+rT_lag",["ofiQ","rT_lag"]),
           ("+自身同期收益: ~ofiQ+rT",["ofiQ","rT"]),
           ("全控: ~ofiQ+ofiT+rT_lag+rT",["ofiQ","ofiT","rT_lag","rT"])]
    print("  预测 r_T(t+1) 对 QQQ OFI(t) 的系数(bp),逐步加控制:")
    for name,xs in specs:
        r=day_cluster_ols(P,"rT_f1",xs); b,lo,hi=r["ofiQ"]
        print(f"    {name:34s} ofiQ={b:+.3f} CI=[{lo:+.3f},{hi:+.3f}] {'显著' if (lo>0 or hi<0) else '含0'}")

    print("\n"+"="*96+"\n(3b) 排除 NDX 共同因子:QQQ OFI 预测 TQQQ 残差收益(rr=r_T−3·r_Q)\n"+"="*96)
    print("  QQQ≈NDX;TQQQ 对共同因子的机械暴露=3×QQQ。残差 rr 即剔除共同因子后的 TQQQ 特异部分。")
    c_res=day_cluster_ols(P,"rr_T",["ofiQ"])
    print(f"  同期 rr_T(t)~ofiQ(t): coef={c_res['ofiQ'][0]:+.3f}bp CI=[{c_res['ofiQ'][1]:+.3f},{c_res['ofiQ'][2]:+.3f}] "
          f"(若≈0 => QQQ OFI 的同期作用几乎全是共同因子)")
    for name,xs in [("raw: ~ofiQ",["ofiQ"]),("+自身滞后残差? ~ofiQ+rT_lag",["ofiQ","rT_lag"])]:
        r=day_cluster_ols(P,"rr_T_f1",xs); b,lo,hi=r["ofiQ"]
        print(f"  预测残差 rr_T(t+1) {name:28s} ofiQ={b:+.3f} CI=[{lo:+.3f},{hi:+.3f}] {'显著' if (lo>0 or hi<0) else '含0'}")
    # 对照:原始(含共同因子)未来 mid 的可预测性 vs 残差
    r_raw=day_cluster_ols(P,"rT_f1",["ofiQ","ofiT","rT_lag"])["ofiQ"]
    r_resid=day_cluster_ols(P,"rr_T_f1",["ofiQ","rT_lag"])["ofiQ"]
    print(f"\n  对比:QQQ OFI 预测 TQQQ 原始未来收益 coef={r_raw[0]:+.3f} vs 预测残差 coef={r_resid[0]:+.3f}")
    print("  解读:若原始显著而残差≈0 => QQQ OFI 对 TQQQ 的预测力几乎全来自共同(NDX)通道;")
    print("        对'执行择时 TQQQ 子单'这是有用的(机械联动就是你要用的);对'独立 TQQQ 特异 alpha'则无。")

if __name__=="__main__":
    main()
