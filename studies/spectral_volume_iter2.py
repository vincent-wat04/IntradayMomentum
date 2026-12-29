"""Method iteration after static Fourier profile worsened forecasts.
Fit current-day amplitudes/phases at frequencies learned from prior 60 days, then extrapolate
next-30-minute residual volume. This addresses the first method's limitation (historical smoothing only).
Post-hoc method diagnostic; economic rules remain frozen by the proposal.
"""
from __future__ import annotations
import os,sys
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent))
from etft.intraday.bars import load_bars
from quantkit.stats import spectral_volume as SV
from spectral_volume_study import CHECK,block_ci_day
TAB=HERE.parent/'outputs'/'tables'

def run(sym):
    b=load_bars(sym);V=np.nan_to_num(b.v.to_numpy(),nan=0.);S=SV.rolling_season(V,20,10);rows=[];nbin=V.shape[1]
    for i,d in enumerate(b.days):
        if d.year<2021 or not np.isfinite(S[i]).all():continue
        freq=SV.pooled_training_frequencies(V,i,60,20,3,3,90)
        if not len(freq):continue
        eps=max(np.median(S[i])*.01,1.);res=np.log((V[i]+eps)/(S[i]+eps))
        for k in CHECK:
            if k+30>=nbin:continue
            t=np.arange(k+1);tf=np.arange(k+1,k+31)
            X=[np.ones(len(t))];Xf=[np.ones(len(tf))]
            for f in freq:X.extend([np.sin(2*np.pi*f*t/nbin),np.cos(2*np.pi*f*t/nbin)]);Xf.extend([np.sin(2*np.pi*f*tf/nbin),np.cos(2*np.pi*f*tf/nbin)])
            X=np.column_stack(X);Xf=np.column_stack(Xf);ridge=np.eye(X.shape[1]);ridge[0,0]=0
            beta=np.linalg.solve(X.T@X+ridge,X.T@res[:k+1]);pred_res=np.clip(Xf@beta,-2,2)
            true=V[i,k+1:k+31].sum();ec=S[i,:k+1].sum();scale=V[i,:k+1].sum()/ec if ec>0 else np.nan
            pb=S[i,k+1:k+31].sum()*scale;ps=np.sum(S[i,k+1:k+31]*np.exp(pred_res))
            rows.append(dict(sym=sym,day=d,k=k,se_base=np.log((true+1)/(pb+1))**2,se_spec=np.log((true+1)/(ps+1))**2,ae_base=abs(np.log((true+1)/(pb+1))),ae_spec=abs(np.log((true+1)/(ps+1)))))
    R=pd.DataFrame(rows);R['improve']=R.se_base-R.se_spec
    print('\n',sym,R[['se_base','se_spec','ae_base','ae_spec']].mean().round(5).to_dict())
    out=[]
    for label,g in [('all',R),('dev',R[R.day.dt.year<=2022]),('test',R[R.day.dt.year>=2023])]:
        m,lo,hi=block_ci_day(g.improve.to_numpy(),g.day);out.append(dict(sym=sym,period=label,improvement=m,lo=lo,hi=hi,n=len(g)))
    O=pd.DataFrame(out);print(O.round(6).to_string(index=False));return R,O

def main():
    rr=[];oo=[]
    for s in ('QQQ','TQQQ'):r,o=run(s);rr.append(r);oo.append(o)
    DER=Path(os.environ.get('HF_DATA','/projects/sandbox/data_hf'))/'derived';DER.mkdir(parents=True,exist_ok=True)
    pd.concat(rr).to_csv(DER/'spectral_volume_iter2_rows.csv',index=False);pd.concat(oo).to_csv(TAB/'spectral_volume_iter2_summary.csv',index=False)
if __name__=='__main__':main()
