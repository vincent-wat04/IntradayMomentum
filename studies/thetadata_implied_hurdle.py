"""Diagnostic: compare v5 sigma14/s3 physical-move proxies with executable ATM straddle ask.
No threshold is selected; this tests whether the simplest P-vs-Q gap ranks OTM30 v5 outcomes.
"""
from __future__ import annotations
import os,sys
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));import thetadata_v5_structure_replay as R
ROOT=Path(os.environ['ETFT_DATA'])/'raw'/'thetadata'/'QQQ0DTE';TAB=HERE.parent/'outputs'/'tables'
def main():
 M=pd.read_csv(TAB/'v5_phase0_option_trade_manifest.csv',parse_dates=['day','entry_quote_time']);O=pd.read_csv(TAB/'thetadata_v5_structure_trades_lag0m.csv',parse_dates=['day','decision','entry','exit']);O=O[O.strategy=='OTM30_NOSTOP'].drop_duplicates('day');D=O.merge(M[['day','side','sigma14','s3_entry','decision_price','entry_quote_time']],on=['day','side'],how='inner');rows=[]
 for r in D.itertuples(index=False):
  p=ROOT/r.day.strftime('%Y-%m-%d')/'quotes_1m.parquet'
  if not p.exists():continue
  q=pd.read_parquet(p);q.timestamp=pd.to_datetime(q.timestamp);t=pd.Timestamp(r.decision);t=t.tz_localize('America/New_York') if t.tzinfo is None else t;z=R.quote_snapshot(q,t);S=float(r.decision_price);a=[]
  for cp in ('CALL','PUT'):
   x=z[z.right==cp].copy();x['dist']=(x.strike-S).abs()
   if len(x):a.append(x.sort_values('dist').iloc[0])
  if len(a)!=2:continue
  mkt=(float(a[0].ask)+float(a[1].ask))/S;rem=max((pd.Timestamp(r.exit)-pd.Timestamp(r.entry)).total_seconds()/60,1);phys=.79788456*float(r.sigma14)*np.sqrt(rem/390);rows.append(dict(day=r.day,year=r.day.year,mkt_abs_move=mkt,phys_abs=phys,phys_s3_abs=phys*float(r.s3_entry),gap=phys-mkt,gap_s3=phys*float(r.s3_entry)-mkt,ret=r.ret,pnl=r.pnl))
 X=pd.DataFrame(rows);print('OTM implied-hurdle rows',len(X))
 for f in ('gap','gap_s3'):
  for label,g in [('all',X),('dev',X[X.year<=2022]),('test',X[X.year>=2023])]:
   if len(g)<10:continue
   rho=g[f].corr(g.ret,method='spearman');q=pd.qcut(g[f],5,labels=False,duplicates='drop');hi=g[q==q.max()].ret.mean();lo=g[q==0].ret.mean();print(f,label,'n',len(g),'spearman',round(rho,3),'top-bottom',round(hi-lo,3),'top',round(hi,3),'low',round(lo,3))
 print('\nGap-positive:');print(X.assign(pos=X.gap>0).groupby('pos').agg(n=('ret','count'),ret=('ret','mean'),pnl=('pnl','mean')).round(3).to_string())
 TAB.mkdir(parents=True,exist_ok=True);X.to_csv(TAB/'thetadata_implied_hurdle_otm.csv',index=False)
if __name__=='__main__':main()
