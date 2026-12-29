"""S0/S1 of docs/PROPOSAL_spectral_volume_noise.md.
Reproduce minute/tick spectral periodicity, compare causal spectral volume forecasts against
current 20-day seasonality, and test whether partial-day periodicity relates to breakout continuation.
No trading rule is selected in this script.
"""
from __future__ import annotations
import csv, glob, gzip, os, sys, zlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE)); sys.path.insert(0,str(HERE.parent))
from etft.intraday.bars import load_bars
from audit.reimpl_noise import sigma_profile
from quantkit.stats import spectral_volume as SV

TAB=HERE.parent/"outputs"/"tables"; HFROOT=Path(os.environ.get("HF_DATA","/projects/sandbox/data_hf")); HF=HFROOT/"mdrec"; DER=HFROOT/"derived"
CHECK=np.arange(29,330,30)


def block_ci_day(x, day, nb=3000, seed=0):
    d=pd.DataFrame({"x":x,"day":day}).dropna().groupby("day").x.mean().to_numpy(); n=len(d); rng=np.random.default_rng(seed); L=10; nblk=int(np.ceil(n/L))
    b=np.empty(nb)
    for i in range(nb):
        st=rng.integers(0,max(n-L+1,1),nblk); ix=(st[:,None]+np.arange(L)).ravel()[:n]; ix=np.clip(ix,0,n-1); b[i]=d[ix].mean()
    return float(np.mean(d)), *np.percentile(b,[2.5,97.5])


def forecast_test(V,days,sym):
    base=SV.rolling_season(V,20,10); spec,periods=SV.spectral_expected(V,20,10,3,3,3,90)
    rows=[]
    for i,d in enumerate(days):
        if d.year<2021: continue
        for k in CHECK:
            if k+30>=V.shape[1] or not (np.isfinite(base[i]).all() and np.isfinite(spec[i]).all()): continue
            av=V[i]; c=av[:k+1].sum()
            for nm,ex in (("season20",base[i]),("spectral",spec[i])):
                ec=ex[:k+1].sum(); scale=c/ec if ec>0 else np.nan
                pred_c=ec; true_c=c
                pred_n=ex[k+1:k+31].sum()*scale; true_n=av[k+1:k+31].sum()
                rows.append(dict(sym=sym,day=d,k=k,model=nm,
                    ae_c=abs(np.log((true_c+1)/(pred_c+1))), se_c=np.log((true_c+1)/(pred_c+1))**2,
                    ae_n=abs(np.log((true_n+1)/(pred_n+1))), se_n=np.log((true_n+1)/(pred_n+1))**2))
    R=pd.DataFrame(rows)
    print(f"\n== {sym} S0 volume forecast OOS 2021– ==")
    print(R.groupby("model")[["ae_c","se_c","ae_n","se_n"]].mean().round(5).to_string())
    wide=R.pivot(index=["day","k"],columns="model",values=["se_c","se_n"])
    out=[]
    for met in ("se_c","se_n"):
        diff=wide[(met,"season20")]-wide[(met,"spectral")]
        for label,mask in (("all",np.ones(len(diff),bool)),("dev",wide.index.get_level_values(0).year<=2022),("test",wide.index.get_level_values(0).year>=2023)):
            z=diff[mask]; m,lo,hi=block_ci_day(z.to_numpy(),z.index.get_level_values(0))
            out.append(dict(sym=sym,metric=met,period=label,improvement=m,lo=lo,hi=hi,n=len(z)))
    O=pd.DataFrame(out); print("paired MSE improvement (positive=spectral better):"); print(O.round(6).to_string(index=False))
    return R,O,base,spec,periods


def mechanism_test(b,V,base):
    c=b.c.to_numpy(); O=b.day_open.to_numpy(); sig=sigma_profile(b.c,b.day_open,14).to_numpy()
    hi=np.maximum(b.day_open,b.prev_close_adj.fillna(b.day_open)).to_numpy(); lo=np.minimum(b.day_open,b.prev_close_adj.fillna(b.day_open)).to_numpy()
    score,dom=SV.partial_periodic_share(V,CHECK.tolist(),60,20,3)
    rows=[]
    for i,d in enumerate(b.days):
        if d.year<2021: continue
        for j,k in enumerate(CHECK):
            px=c[i,k]; ub=hi[i]*(1+sig[i,k]); lb=lo[i]*(1-sig[i,k]); side=1 if px>ub else (-1 if px<lb else 0)
            if side==0 or not np.isfinite(score[i,j]): continue
            z=min(k+30,b.last_idx.iloc[i]); r30=side*np.log(c[i,z]/px); rmoc=side*np.log(b.day_close.iloc[i]/px)
            vr=V[i,:k+1].sum()/base[i,:k+1].sum() if np.isfinite(base[i,:k+1]).all() and base[i,:k+1].sum()>0 else np.nan
            strength=side*np.log(px/b.day_open.iloc[i])
            rows.append(dict(day=d,k=k,side=side,periodic_share=score[i,j],dom_period=dom[i,j],vr=vr,strength=strength,r30=r30,rmoc=rmoc))
    R=pd.DataFrame(rows)
    print(f"\n== S1 causal periodicity vs band-out continuation (n={len(R)}) ==")
    out=[]
    for y in ("r30","rmoc"):
        for label,g in (("all",R),("dev",R[R.day.dt.year<=2022]),("test",R[R.day.dt.year>=2023])):
            rho=g.periodic_share.corr(g[y],method="spearman")
            q=pd.qcut(g.periodic_share,5,labels=False,duplicates="drop"); spread=g.loc[q==q.max(),y].mean()-g.loc[q==0,y].mean()
            # OLS controls: score + strength + log volume ratio + check fixed effects
            D=pd.get_dummies(g.k.astype(str),drop_first=True,dtype=float); X=np.column_stack([np.ones(len(g)),g.periodic_share,g.strength,np.log(g.vr.clip(lower=1e-6)),D]); yy=g[y].to_numpy()
            ok=np.all(np.isfinite(X),axis=1)&np.isfinite(yy); beta=np.linalg.lstsq(X[ok],yy[ok],rcond=None)[0]
            out.append(dict(target=y,period=label,n=len(g),spearman=rho,q5_q1_bp=spread*1e4,beta_bp=beta[1]*1e4))
    O=pd.DataFrame(out); print(O.round(3).to_string(index=False)); return R,O


def _read_ticks(code):
    frames=[]
    for f in sorted(glob.glob(str(HF/"*"/f"{code}_ticker_*.csv.gz"))):
        rows=[]; header=None
        try:
            with gzip.open(f,"rt",newline="") as fh:
                rd=csv.reader(fh); header=next(rd,None)
                if not header: continue
                ix={x:i for i,x in enumerate(header)}
                for r in rd:
                    if len(r)==len(header): rows.append((r[ix["time"]],r[ix["volume"]],r[ix["sequence"]]))
        except (EOFError,zlib.error,OSError): pass
        if rows: frames.append(pd.DataFrame(rows,columns=["time","volume","sequence"]))
    if not frames:return pd.DataFrame()
    x=pd.concat(frames,ignore_index=True).drop_duplicates("sequence"); x["ts"]=pd.to_datetime(x.time,errors="coerce"); x["volume"]=pd.to_numeric(x.volume,errors="coerce"); x=x.dropna(subset=["ts","volume"])
    t=x.ts.dt.time; return x[(t>=pd.Timestamp("09:30").time())&(t<pd.Timestamp("16:00").time())]


def hf_spectral(code):
    x=_read_ticks(code); rows=[]; peak_rows=[]; rng=np.random.default_rng(0)
    for d,g in x.groupby(x.ts.dt.normalize()):
        if g.ts.min().time()>pd.Timestamp("09:35").time() or g.ts.max().time()<pd.Timestamp("15:55").time(): continue
        sec=((g.ts-d).dt.total_seconds()-(9*3600+30*60)).astype(int); vol=g.groupby((sec//5).clip(0,4679)).volume.sum(); a=np.zeros(4680); a[vol.index.astype(int)]=vol.to_numpy()
        s=pd.Series(np.log1p(a)); smooth=s.rolling(61,center=True,min_periods=10).median().bfill().ffill(); resid=(s-smooth).to_numpy()
        z=SV.periodogram_summary(resid,5,10,300); null=[]
        for _ in range(100):
            b=resid.reshape(-1,60).copy()
            for q in b: rng.shuffle(q)
            null.append(SV.periodogram_summary(b.ravel(),5,10,300)["share"])
        rows.append(dict(code=code,day=d,period_s=z["period"],share=z["share"],null95=np.nanpercentile(null,95),significant=z["share"]>np.nanpercentile(null,95),n_ticks=len(g)))
        # local 30-min windows: less sensitive to changing intraday level
        for st in range(0,4680,360):
            zz=SV.periodogram_summary(resid[st:st+360],5,10,300); peak_rows.append(dict(code=code,day=d,block=st//360,**zz))
    R=pd.DataFrame(rows); P=pd.DataFrame(peak_rows)
    print(f"\n== HF 5-second spectral {code} ==")
    if len(R):
        print(R[["period_s","share","null95","significant","n_ticks"]].describe().round(3).to_string()); print("significant days",f"{R.significant.mean():.1%}")
        print("most common local periods(s):",P.period.round().value_counts().head(12).to_dict())
    return R,P


def main():
    TAB.mkdir(parents=True,exist_ok=True);DER.mkdir(parents=True,exist_ok=True);allf=[];allo=[]
    for sym in ("QQQ","TQQQ"):
        b=load_bars(sym); V=np.nan_to_num(b.v.to_numpy(),nan=0.0)
        R,O,base,spec,periods=forecast_test(V,b.days,sym); allf.append(R); allo.append(O)
        if sym=="QQQ": MR,MO=mechanism_test(b,V,base)
    HR=[];HP=[]
    for code in ("US.QQQ","US.TQQQ"):
        r,p=hf_spectral(code); HR.append(r);HP.append(p)
    pd.concat(allf).to_csv(DER/"spectral_volume_forecast_rows.csv",index=False)
    pd.concat(allo).to_csv(TAB/"spectral_volume_forecast_summary.csv",index=False)
    MR.to_csv(DER/"spectral_volume_mechanism_rows.csv",index=False); MO.to_csv(TAB/"spectral_volume_mechanism_summary.csv",index=False)
    pd.concat(HR).to_csv(TAB/"spectral_volume_hf_daily.csv",index=False); pd.concat(HP).to_csv(DER/"spectral_volume_hf_blocks.csv",index=False)

if __name__=="__main__":main()
