"""Second Monte-Carlo iteration: expanding Ridge conditional physical terminal distribution.
Train paths include 2019 onward v5 events; options are evaluated only where QQQ 0DTE quotes exist.
No threshold is selected; evaluates ranking only.
"""
from __future__ import annotations
import os,sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent))
from etft.intraday.bars import load_bars
TAB=HERE.parent/'outputs'/'tables'

def path_panel(M,b):
    cols=list(b.c.columns);rows=[]
    for r in M.itertuples(index=False):
        d=pd.Timestamp(r.day);hm=pd.Timestamp(r.entry_quote_time).strftime('%H:%M')
        if d not in b.days or hm not in cols:continue
        k=cols.index(hm);end='15:50' if '15:50' in cols and b.last_idx.loc[d]>=cols.index('15:50') else cols[int(b.last_idx.loc[d])];ke=cols.index(end);scale=float(r.sigma14)*np.sqrt(max(ke-k,1)/390)
        if not np.isfinite(scale) or scale<=0:continue
        z=int(r.side)*np.log(float(b.c.loc[d,end])/float(r.entry_price))/scale
        rows.append(dict(day=d,year=d.year,side=int(r.side),entry_min=k,scale=scale,z=z,spot=float(r.entry_price),s3=float(r.s3_entry),b30=float(r.b30_n),r30=float(r.r30_n),dur=float(r.dur_rate),sigma14=float(r.sigma14),entry_key=pd.Timestamp(r.entry_quote_time).tz_localize('America/New_York') if pd.Timestamp(r.entry_quote_time).tzinfo is None else pd.Timestamp(r.entry_quote_time)))
    return pd.DataFrame(rows).sort_values('day').reset_index(drop=True)

def main():
    Mall=pd.read_csv(TAB/'v5_phase0_event_manifest_all.csv',parse_dates=['day','entry_quote_time']);Mopt=pd.read_csv(TAB/'v5_phase0_option_trade_manifest.csv',parse_dates=['day','entry_quote_time']);H=pd.read_csv(TAB/'thetadata_implied_hurdle_otm.csv',parse_dates=['day']);O=pd.read_csv(TAB/'thetadata_v5_structure_trades_lag0m.csv',parse_dates=['day','entry','exit']);O=O[O.strategy=='OTM30_NOSTOP'].drop_duplicates('day')
    b=load_bars('QQQ');E=path_panel(Mall,b);target=path_panel(Mopt,b).merge(O[['day','side','long_strike','entry_px','ret','pnl']],on=['day','side'],how='inner').merge(H[['day','mkt_abs_move']],on='day',how='inner')
    feat=['sigma14','s3','b30','r30','dur','entry_min'];out=[]
    for r in target.itertuples(index=False):
        tr=E[E.day<r.day].copy()
        if len(tr)<60:continue
        # expanding standardized Ridge fixed alpha=10; empirical residuals retain fat tails.
        mu=tr[feat].mean();sd=tr[feat].std().replace(0,1);model=Ridge(alpha=10).fit((tr[feat]-mu)/sd,tr.z);zhat=float(model.predict(((pd.Series(r._asdict())[feat]-mu)/sd).to_frame().T)[0]);res=tr.z-model.predict((tr[feat]-mu)/sd);zd=zhat+res.to_numpy();st=r.spot*np.exp(r.side*zd*r.scale);pay=np.maximum(st-r.long_strike,0) if r.side>0 else np.maximum(r.long_strike-st,0);ev=float(pay.mean());edge=ev/r.entry_px-1
        out.append({**r._asdict(),'z_hat':zhat,'expected_intrinsic':ev,'ridge_edge':edge,'n_train':len(tr)})
    R=pd.DataFrame(out);print('ridge-MC evaluable',len(R),'first',R.day.min() if len(R) else None)
    if len(R):
        for label,g in [('all',R),('dev',R[R.year<=2022]),('test',R[R.year>=2023])]:
            if len(g)<10:continue
            rho=g.ridge_edge.corr(g.ret,method='spearman');q=pd.qcut(g.ridge_edge,5,labels=False,duplicates='drop');hi=g[q==q.max()].ret.mean();lo=g[q==0].ret.mean();print(label,'n',len(g),'spearman',round(rho,3),'top-bottom',round(hi-lo,3),'top',round(hi,3),'low',round(lo,3),'positive',(g.ridge_edge>0).mean())
        print('\npositive:',R.assign(pos=R.ridge_edge>0).groupby('pos').agg(n=('ret','count'),ret=('ret','mean'),pnl=('pnl','mean')).round(3).to_string())
    TAB.mkdir(parents=True,exist_ok=True);R.to_csv(TAB/'thetadata_v5_ridge_mc_otm.csv',index=False)
if __name__=='__main__':main()
