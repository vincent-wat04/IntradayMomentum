"""Post-hoc iteration: first slicing pass cut mean IS but worsened P95 through 10–20s drift.
Test short 1/2/5-second replenishment waits with 2k children; mechanism-only follow-up.
"""
from __future__ import annotations
import os,sys
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import hf_dynamic_execution as H
FAST={"one_shot":None,"2k_1s":(2000,1),"2k_2s":(2000,2),"2k_5s":(2000,5)}

def execute(x,t,side,Q,spec):
    first=H.at_or_after(x,t)
    if first is None:return np.nan,0
    mid=(first.bp1+first.ap1)/2
    if spec is None:notional,filled=H.walk(first,side,Q)
    else:
        child,step=spec;notional=filled=0.;nchild=int(np.ceil(Q/child));deadline=t+pd.Timedelta(seconds=min(30,(nchild-1)*step+2))
        for j in range(nchild):
            row=H.at_or_after(x,min(t+pd.Timedelta(seconds=j*step),deadline))
            if row is None:break
            n,f=H.walk(row,side,min(child,Q-filled));notional+=n;filled+=f
            if filled>=Q:break
        if filled<Q:
            row=H.at_or_after(x,deadline)
            if row is not None:
                n,f=H.walk(row,side,Q-filled);notional+=n;filled+=f
    avg=notional/filled if filled else np.nan;return side*(avg-mid),filled/Q

def main():
    rows=[]
    for p in sorted(H.ROOT.iterdir()):
        if not p.is_dir():continue
        x=H.read_day(p.name)
        if len(x)<5000 or x.ts.min().time()>pd.Timestamp('09:35').time() or x.ts.max().time()<pd.Timestamp('15:55').time():continue
        for hm in H.TIMES:
            t=pd.Timestamp(f'{p.name} {hm}:00')
            for Q in H.SIZES:
                for side in (-1,1):
                    for nm,spec in FAST.items():
                        slip,fill=execute(x,t,side,Q,spec);rows.append(dict(day=p.name,T=hm,Q=Q,side=side,schedule=nm,shortfall=slip,fill=fill))
    R=pd.DataFrame(rows);P=R.groupby(['Q','schedule']).agg(mean=('shortfall','mean'),median=('shortfall','median'),p95=('shortfall',lambda x:x.quantile(.95)),p99=('shortfall',lambda x:x.quantile(.99)),full=('fill',lambda x:(x>=.999).mean())).reset_index();print(P.round(5).to_string(index=False))
    W=R.pivot(index=['day','T','Q','side'],columns='schedule',values='shortfall');out=[]
    for Q in H.SIZES:
        z=W.loc[pd.IndexSlice[:,:,Q,:],:]
        for nm in FAST:
            if nm=='one_shot':continue
            d=z[nm]-z.one_shot;m,lo,hi=H.boot_day(d.to_numpy(),d.index.get_level_values('day'));out.append(dict(Q=Q,schedule=nm,delta=m,lo=lo,hi=hi,p95_delta=z[nm].quantile(.95)-z.one_shot.quantile(.95),full=(R[(R.Q==Q)&(R.schedule==nm)].fill>=.999).mean()))
    O=pd.DataFrame(out);print('\npaired:');print(O.round(6).to_string(index=False));H.TAB.mkdir(parents=True,exist_ok=True);DER=Path(os.environ.get('HF_DATA','/projects/sandbox/data_hf'))/'derived';DER.mkdir(parents=True,exist_ok=True);R.to_csv(DER/'hf_dynamic_execution_iter2_rows.csv',index=False);O.to_csv(H.TAB/'hf_dynamic_execution_iter2.csv',index=False)
if __name__=='__main__':main()
