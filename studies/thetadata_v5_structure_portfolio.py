"""Replace phase-0 v5 Sleeve P&L with executable ThetaData 0DTE structure P&L.
Uses fixed v5 sizing budget from manifest. Evaluation begins after QQQ daily expirations (2022-11-16).
Direct replay only; no cheap filter or threshold selection.
"""
from __future__ import annotations
import os,sys
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(HERE),str(HERE/'audit'),str(HERE.parent)]
import review_checks as RC,pr2_accounting_check as AC,r3_study as R3,sota_unified_stack as SU,liquidity_inverse_study as LI,letf_posthoc as LP,unified_sizing_posthoc as P
import noise_core_dd as NC,round3_common as C
from event_calendar import FOMC_DECISION
from quantkit.backtest.portfolio import build_v5
TAB=HERE.parent/'outputs'/'tables';CAP=500000.
def sr(x):x=np.asarray(x,float);return x.mean()/x.std(ddof=1)*np.sqrt(252)
def boot(a,b,n=5000,L=10):
 rng=np.random.default_rng(0);n0=len(a);nb=int(np.ceil(n0/L));z=[]
 for _ in range(n):
  st=rng.integers(0,max(n0-L+1,1),nb);ix=np.concatenate([np.arange(s,s+L) for s in st])[:n0];ix=np.clip(ix,0,n0-1);z.append(sr(a[ix])-sr(b[ix]))
 return sr(a)-sr(b),*np.percentile(z,[2.5,97.5])
def main():
 E=RC.setup();days,I,om,b=E['days'],E['I'],E['om'],E['b'];scale=(b.day_close/LI.tqqq_traded_px(days)/3).reindex(days);fm=pd.Series(days.isin(pd.DatetimeIndex(FOMC_DECISION)),index=days)
 # corrected phase0 legs
 pb={0:E['PHb'][0]};pf={0:E['PHf'][0]};Lb,Sb=SU.legs_from_PH(pb,days,scale);Lf,Sf=SU.legs_from_PH(pf,days,scale);L2=Lb.where(~fm,Lf)*E['keep'];S2=Sb.where(~fm,Sf)*E['keep'];cols=list(b.c.columns);ob=b.o.to_numpy();GLb,GSb=LP.G_series(pb,days,ob,cols,'15:40');GLf,GSf=LP.G_series(pf,days,ob,cols,'15:40')
 GL=GLb.where(~fm,GLf)*30;GS=GSb.where(~fm,GSf)*30;XLb,XSb=AC.exit_cost(pb,days);XLf,XSf=AC.exit_cost(pf,days);L2=L2-XLb.where(~fm,XLf)*30*E['keep'];S2=S2-XSb.where(~fm,XSf)*30*E['keep']
 # same PPP k as current v5 research (trained on canonical 30-phase sleeve)
 base=RC.v4(E);k=base['k'];kl=k.kl.where(om,1.).fillna(1.);ks=k.ks.where(om,1.).fillna(1.);sleeve=kl*L2+ks*S2+I['ov']-(kl*GL+ks*GS)*E['keep'];ev=I['e_vt'].fillna(0).to_numpy();bh=I['bh'].to_numpy();w=NC.core_weights(C.load_close('yahoo/QQQ.parquet'))[0]['base'].reindex(I['bh'].index).ffill().fillna(1.).reindex(days).fillna(1.).to_numpy();km=np.maximum(kl,ks).to_numpy();p4=I['leg1']+sleeve;v=build_v5(w,sleeve.to_numpy(),ev,km,bh,p4.to_numpy(),rho=1.5,pit_cap=True);under=v['port'];core=under-v['sleeve_mult']*sleeve.to_numpy()
 r=pd.read_csv(TAB/'thetadata_v5_structure_trades_lag0m.csv',parse_dates=['day']);start=pd.Timestamp('2022-11-16');rows=[]
 for st,g in r.groupby('strategy'):
  p=g.groupby('day').pnl.sum().reindex(days);available=p.notna();op=p.fillna(0).to_numpy()/CAP;# missing quote -> no option sleeve trade, not hidden selection
  port=core+op;m=(days>=start)&om.to_numpy();a=port[m];b0=under[m];d,lo,hi=boot(a,b0);rows.append(dict(strategy=st,days=int(m.sum()),quote_trade_days=int((available&m).sum()),missing_v5_trade_days=int(((sleeve!=0)&m&~available).sum()),portfolio_SR=sr(a),underlying_SR=sr(b0),delta_SR=d,lo=lo,hi=hi,ann=a.mean()*252,under_ann=b0.mean()*252))
 R=pd.DataFrame(rows);print(R.round(4).to_string(index=False));TAB.mkdir(parents=True,exist_ok=True);R.to_csv(TAB/'thetadata_v5_structure_portfolio.csv',index=False)
if __name__=='__main__':main()
