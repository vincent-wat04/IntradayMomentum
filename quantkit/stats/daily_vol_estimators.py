"""Causal total-daily volatility estimators for v5 Sleeve sizing/tail research."""
from __future__ import annotations
import numpy as np,pandas as pd

def c2c14(b,n=14):
    r=b.day_close/b.prev_close_adj-1
    return r.rolling(n,min_periods=max(5,n//2)).std().shift(1).rename('C2C14')

def daily_components(b,step=5):
    days=b.days;O=b.day_open.astype(float);C=b.day_close.astype(float);H=b.h.max(axis=1).astype(float);L=b.l.min(axis=1).astype(float);P=b.prev_close_adj.astype(float)
    on=np.log(O/P);oc=np.log(C/O);ho=np.log(H/O);lo=np.log(L/O);hc=np.log(H/C);lc=np.log(L/C);rs=ho*hc+lo*lc
    rv=[]
    for i,d in enumerate(days):
        last=int(b.last_idx.iloc[i]);cl=b.c.iloc[i,:last+1].to_numpy(float);path=np.r_[float(O.iloc[i]),cl[step-1::step]]
        if path[-1]!=cl[-1]:path=np.r_[path,cl[-1]]
        rr=np.diff(np.log(path));rv.append(float(np.sum(rr*rr)))
    return pd.DataFrame({'overnight':on,'open_close':oc,'rs':rs,'rv5':rv,'total_var':on**2+np.asarray(rv)},index=days)

def yz14(b,n=14):
    x=daily_components(b);k=.34/(1.34+(n+1)/(n-1));vo=x.overnight.rolling(n,min_periods=max(5,n//2)).var();vc=x.open_close.rolling(n,min_periods=max(5,n//2)).var();vrs=x.rs.rolling(n,min_periods=max(5,n//2)).mean();return np.sqrt((vo+k*vc+(1-k)*vrs).clip(lower=1e-12)).shift(1).rename('YZ14')

def rvon14(b,n=14):
    x=daily_components(b);return np.sqrt(x.total_var.rolling(n,min_periods=max(5,n//2)).mean().clip(lower=1e-12)).shift(1).rename('RVON14')

def _har_rvon_fit(b,min_train=200,embargo=5):
    x=daily_components(b);lv=np.log(x.total_var.clip(lower=1e-12));D=pd.DataFrame({'d':lv.shift(1),'w':lv.shift(1).rolling(5).mean(),'m':lv.shift(1).rolling(22).mean(),'y':lv},index=b.days);pred=pd.Series(np.nan,index=b.days);rows=[]
    for yr in sorted(set(b.days.year)):
        tr=D[(D.index.year<yr)].dropna();te=D[D.index.year==yr].dropna(subset=['d','w','m'])
        if len(tr)<min_train:continue
        if embargo:tr=tr.iloc[:-embargo]
        X=np.column_stack([np.ones(len(tr)),tr[['d','w','m']].to_numpy()]);beta=np.linalg.lstsq(X,tr.y.to_numpy(),rcond=None)[0];res=tr.y.to_numpy()-X@beta;jensen=.5*np.var(res);Xt=np.column_stack([np.ones(len(te)),te[['d','w','m']].to_numpy()]);pred.loc[te.index]=Xt@beta+jensen
        rows.append(dict(year=int(yr),intercept=float(beta[0]),d=float(beta[1]),w=float(beta[2]),m=float(beta[3]),jensen=float(jensen),n=int(len(tr)),last_train=str(tr.index[-1].date())))
    return pred,pd.DataFrame(rows,columns=['year','intercept','d','w','m','jensen','n','last_train'])

def har_rvon(b,min_train=200,embargo=5):
    pred,_=_har_rvon_fit(b,min_train,embargo);out=np.sqrt(np.exp(pred));fallback=rvon14(b);return out.fillna(fallback).rename('HAR_RVON')

def har_rvon_coefficients(b,min_train=200,embargo=5):
    """Full-precision annual HAR vintages, including sample provenance."""
    return _har_rvon_fit(b,min_train,embargo)[1]

def all_estimators(b):
    return pd.concat([c2c14(b),yz14(b),rvon14(b),har_rvon(b)],axis=1)
