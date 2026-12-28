"""Walk-forward empirical-path Monte Carlo for OTM30 NOSTOP v5 signals.
Uses only prior v5 event paths, sigma14 scaling, and Theta executable ask. This is a first
terminal-payoff lower-bound model, not final surface/path pricing; see PROPOSAL_0dte_conditional_pricing.md.
"""
from __future__ import annotations
import os,sys
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent))
from etft.intraday.bars import load_bars
TAB=HERE.parent/'outputs'/'tables'

def main():
    M=pd.read_csv(TAB/'v5_phase0_option_trade_manifest.csv',parse_dates=['day','entry_quote_time','option_exit_time']);b=load_bars('QQQ');cols=list(b.c.columns);events=[]
    for r in M.itertuples(index=False):
        d=pd.Timestamp(r.day);te=pd.Timestamp(r.entry_quote_time);hm=te.strftime('%H:%M');
        if d not in b.days or hm not in cols:continue
        i=b.days.get_loc(d);k=cols.index(hm);end='15:50' if '15:50' in cols and b.last_idx.iloc[i]>=cols.index('15:50') else cols[int(b.last_idx.iloc[i])];kend=cols.index(end);px0=float(r.entry_price);px1=float(b.c.loc[d,end]);rem=max(kend-k,1);dr=int(r.side)*np.log(px1/px0);scale=float(r.sigma14)*np.sqrt(rem/390)
        if scale>0:events.append(dict(day=d,entry_min=k,side=int(r.side),s3=float(r.s3_entry),b30=float(r.b30_n),dur=float(r.dur_rate),scale=scale,z=dr/scale,terminal_px=px1,entry_px=px0,rem=rem))
    E=pd.DataFrame(events).sort_values('day');O=pd.read_csv(TAB/'thetadata_v5_structure_trades_lag0m.csv',parse_dates=['day']);O=O[O.strategy=='OTM30_NOSTOP'].drop_duplicates('day').copy();D=O.merge(E,on=['day','side'],how='inner',suffixes=('_opt','_under'));rows=[]
    for r in D.itertuples(index=False):
        tr=E[E.day<r.day].copy();tr=tr[abs(tr.entry_min-r.entry_min)<=60]
        if len(tr)<60:tr=E[E.day<r.day].copy()
        if len(tr)<60:continue
        # state-aware nearest historical standardized paths: clock time + s3 + opening amplitude + duration rate.
        F=['s3','b30','dur'];mu=tr[F].median();sd=(tr[F]-mu).abs().median().replace(0,1)*1.4826;dist=((tr[F]-pd.Series([r.s3,r.b30,r.dur],index=F))/sd).pow(2).sum(1)+(abs(tr.entry_min-r.entry_min)/60)**2
        nn=tr.loc[dist.nsmallest(min(100,len(tr))).index];z=nn.z.to_numpy();st=r.entry_px_under*np.exp(r.side*z*r.scale);pay=np.maximum(st-r.long_strike,0) if r.side>0 else np.maximum(r.long_strike-st,0);ev=float(pay.mean());edge=ev/r.entry_px_opt-1
        rows.append(dict(day=r.day,year=r.day.year,entry_min=r.entry_min,side=r.side,n_train=len(nn),expected_intrinsic=ev,entry_ask=r.entry_px_opt,mc_edge=edge,actual_ret=r.ret,actual_pnl=r.pnl,actual_debit=r.debit))
    R=pd.DataFrame(rows);print('MC evaluable OTM events',len(R),'first',R.day.min() if len(R) else None)
    if len(R):
        for label,g in [('all',R),('dev',R[R.year<=2022]),('test',R[R.year>=2023])]:
            if len(g)<10:continue
            rho=g.mc_edge.corr(g.actual_ret,method='spearman');q=pd.qcut(g.mc_edge,5,labels=False,duplicates='drop');hi=g[q==q.max()].actual_ret.mean();lo=g[q==0].actual_ret.mean();print(label,'n',len(g),'edge spearman',rho,'top-bottom actual return',hi-lo,'top mean',hi,'bottom',lo,'fraction edge>0',(g.mc_edge>0).mean())
        R['edge_positive']=R.mc_edge>0
        print('\nedge-positive actual:',R.groupby('edge_positive').agg(n=('actual_ret','count'),mean_ret=('actual_ret','mean'),median_ret=('actual_ret','median'),mean_pnl=('actual_pnl','mean')).round(4).to_string())
    TAB.mkdir(parents=True,exist_ok=True);R.to_csv(TAB/'thetadata_v5_empirical_mc_otm.csv',index=False)
if __name__=='__main__':main()
