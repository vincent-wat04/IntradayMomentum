"""Full corrected/PIT v5 comparison of daily volatility estimators for Sleeve sizing and tail scale.
See docs/PROPOSAL_v5_vol_estimator.md. Candidate-tail paths are simulated once; SIZE/BOTH
exposure changes are exact daily linear rescalings because signal/exit logic is independent of shares.
"""
from __future__ import annotations
import os,sys,pickle
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(HERE),str(HERE/'audit'),str(HERE.parent)]
import review_checks as RC,pr2_accounting_check as AC,r3_study as R3,sleeve_anatomy as SA,liquidity_inverse_study as LI,sota_unified_stack as SU,letf_posthoc as LP
import unified_sizing_posthoc as P,noise_core_dd as NC,round3_common as C
from event_calendar import FOMC_DECISION
from quantkit.stats.daily_vol_estimators import all_estimators,har_rvon_coefficients
from quantkit.backtest.portfolio import build_v5
TAB=HERE.parent/'outputs'/'tables';DER=Path(os.environ.get('HF_DATA','/projects/sandbox/data_hf'))/'derived'
def sr(x):x=np.asarray(x,float);return x.mean()/x.std(ddof=1)*np.sqrt(252)
def mdd(x):eq=np.cumprod(1+np.asarray(x,float));return float((eq/np.maximum.accumulate(eq)-1).min())
def boot(a,b,n=3000,L=10):
 rng=np.random.default_rng(0);n0=len(a);nb=int(np.ceil(n0/L));z=[]
 for _ in range(n):
  st=rng.integers(0,max(n0-L+1,1),nb);ix=np.concatenate([np.arange(s,s+L) for s in st])[:n0];ix=np.clip(ix,0,n0-1);z.append(sr(a[ix])-sr(b[ix]))
 return sr(a)-sr(b),*np.percentile(z,[2.5,97.5])
def run_tail(b,mult,tail,name,fomc=False):
 p=DER/f'volest_{name}_{"fomc" if fomc else "base"}.pkl'
 if p.exists():return pd.read_pickle(p)
 days=b.days;fs=set(d for d in FOMC_DECISION if d in set(days));nonf=[d for d in days if d not in fs];out={}
 for off in range(30):
  checks=[t for t in SA.chk(off) if t>='14:30'] if fomc else SA.chk(off);kw=dict(checks=checks,sizing='voltarget',max_lev=4.,reentry='hold',half_spread=LI.HS0,commission=LI.CM0,entry_mult=mult,tail_sigma_override=tail,**SA.BASE)
  if fomc:kw['skip_days']=nonf
  rr,F=R3.SIM_E(b,**kw);F=F.copy();
  if len(F):F['day']=pd.to_datetime(F.day)
  out[off]=(rr,F)
 DER.mkdir(parents=True,exist_ok=True);pd.to_pickle(out,p);return out
def scale_ph(PH,ratio):
 out={}
 for off,(rr,F) in PH.items():
  z=F.copy()
  if len(z):
   rr_=pd.Series(z.day).map(ratio).to_numpy();z['shares']=z.shares*rr_;z['commission']=z.commission*rr_
  out[off]=(rr*ratio,z)
 return out
def adjust_legs(PHb,PHf,E):
 days,b=E['days'],E['b'];fm=pd.Series(days.isin(pd.DatetimeIndex(FOMC_DECISION)),index=days);L=R3.legs_k(PHb,PHf,b,E['keep']);XLb,XSb=AC.exit_cost(PHb,days);XLf,XSf=AC.exit_cost(PHf,days);L['L2']=L['L2']-XLb.where(~fm,XLf)*E['keep'];L['S2']=L['S2']-XSb.where(~fm,XSf)*E['keep'];return L
def main():
 E=RC.setup();days,I,om,b=E['days'],E['I'],E['om'],E['b'];o=om.to_numpy();dep=(days.year>=2021);dep_dev=(days.year>=2021)&(days.year<=2022);dep_test=(days.year>=2023);_,s3,_=__import__('r2_rules_study').band_multipliers(b);V=all_estimators(b).reindex(days);TAB.mkdir(parents=True,exist_ok=True);har_rvon_coefficients(b).query('year >= 2021').to_csv(TAB/'har_rvon_coefficients.csv',index=False);base_sig=V.C2C14;eb=np.minimum(4,.02/base_sig);ev0=I['e_vt'].reindex(days)
 w=NC.core_weights(C.load_close('yahoo/QQQ.parquet'))[0]['base'].reindex(I['bh'].index).ffill().fillna(1.).reindex(days).fillna(1.).to_numpy();bh=I['bh'].to_numpy();scale=(b.day_close/LI.tqqq_traded_px(days))/3
 def phase0_port(PHb,PHf,ev,k):
  fm=pd.Series(days.isin(pd.DatetimeIndex(FOMC_DECISION)),index=days);pb={0:PHb[0]};pf={0:PHf[0]};Lb,Sb=SU.legs_from_PH(pb,days,scale);Lf,Sf=SU.legs_from_PH(pf,days,scale);L2=Lb.where(~fm,Lf)*E['keep'];S2=Sb.where(~fm,Sf)*E['keep'];cols=list(b.c.columns);ob=b.o.to_numpy();GLb,GSb=LP.G_series(pb,days,ob,cols,'15:40');GLf,GSf=LP.G_series(pf,days,ob,cols,'15:40');GL=GLb.where(~fm,GLf)*30;GS=GSb.where(~fm,GSf)*30;XLb,XSb=AC.exit_cost(pb,days);XLf,XSf=AC.exit_cost(pf,days);L2-=XLb.where(~fm,XLf)*30*E['keep'];S2-=XSb.where(~fm,XSf)*30*E['keep'];kl=k.kl.where(om,1.).fillna(1.);ks=k.ks.where(om,1.).fillna(1.);sl=kl*L2+ks*S2+I['ov']-(kl*GL+ks*GS)*E['keep'];p4=I['leg1']+sl;km=np.maximum(kl,ks).to_numpy();return build_v5(w,sl.to_numpy(),pd.Series(ev,index=days).fillna(0).to_numpy(),km,bh,p4.to_numpy(),rho=1.5,pit_cap=True)['port']
 def evaluate(PHb,PHf,ev):
  L=adjust_legs(PHb,PHf,E);k=R3.sizing(E['X'],P.CLEAN+['dur_rate'],L,I,E['sel'],days,'mv','lin');r=R3.assemble(k,L,I,om);km=np.maximum(k.kl.where(om,1.).fillna(1.),k.ks.where(om,1.).fillna(1.)).to_numpy();v=build_v5(w,r['sleeve'].to_numpy(),pd.Series(ev,index=days).fillna(0).to_numpy(),km,bh,r['port'].to_numpy(),rho=1.5,pit_cap=True);return v['port'],r,L,k
 ref,rr,LL,kk=evaluate(E['PHb'],E['PHf'],ev0);ref0=phase0_port(E['PHb'],E['PHf'],ev0,kk);rows=[]
 rows.append(dict(estimator='C2C14',channel='BASE',SR=sr(ref[o]),dev=sr(ref[o&(days.year<=2022)]),test=sr(ref[o&(days.year>=2023)]),delta=0,lo=np.nan,hi=np.nan,deploy_SR=sr(ref[dep]),deploy_dev=sr(ref[dep_dev]),deploy_test=sr(ref[dep_test]),deploy_delta=0,deploy_lo=np.nan,deploy_hi=np.nan,ann=ref[dep].mean()*252,MDD=mdd(ref[dep]),mean_e=np.nanmean(ev0[o]),phase0_SR=sr(ref0[o]),phase0_delta=0,phase0_lo=np.nan,phase0_hi=np.nan))
 for nm in ['YZ14','RVON14','HAR_RVON']:
  sig=V[nm].fillna(base_sig);ec=np.minimum(4,.02/sig);ratio=(ec/eb).replace([np.inf,-np.inf],np.nan).fillna(1.)
  tailb=run_tail(b,s3,sig,nm,False);tailf=run_tail(b,s3,sig,nm,True)
  configs={'SIZE':(scale_ph(E['PHb'],ratio),scale_ph(E['PHf'],ratio),ec),'TAIL':(tailb,tailf,ev0),'BOTH':(scale_ph(tailb,ratio),scale_ph(tailf,ratio),ec)}
  for ch,(pb,pf,ev) in configs.items():
   x,r,L,k=evaluate(pb,pf,ev);x0=phase0_port(pb,pf,ev,k);d,lo,hi=boot(x[o],ref[o]);dd,dlo,dhi=boot(x[dep],ref[dep]);d0,lo0,hi0=boot(x0[o],ref0[o]);F=pd.concat([z for _,z in pb.values() if len(z)],ignore_index=True);rows.append(dict(estimator=nm,channel=ch,SR=sr(x[o]),dev=sr(x[o&(days.year<=2022)]),test=sr(x[o&(days.year>=2023)]),delta=d,lo=lo,hi=hi,deploy_SR=sr(x[dep]),deploy_dev=sr(x[dep_dev]),deploy_test=sr(x[dep_test]),deploy_delta=dd,deploy_lo=dlo,deploy_hi=dhi,ann=x[dep].mean()*252,MDD=mdd(x[dep]),mean_e=np.nanmean(pd.Series(ev,index=days)[o]),tail_exits=int(F.kind.astype(str).str.contains('TAIL|STOP').sum()),moc=int((F.kind=='MOC').sum()),phase0_SR=sr(x0[o]),phase0_delta=d0,phase0_lo=lo0,phase0_hi=hi0))
   print(nm,ch,rows[-1],flush=True)
 R=pd.DataFrame(rows);print('\n',R.round(4).to_string(index=False));TAB.mkdir(parents=True,exist_ok=True);R.to_csv(TAB/'v5_vol_estimator.csv',index=False);V.to_csv(TAB/'v5_vol_estimator_series.csv')
if __name__=='__main__':main()
