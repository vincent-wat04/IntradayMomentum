"""Rank live phase-0 among all 30 offsets under current corrected/PIT v5.
See docs/PROPOSAL_spectral_phase_timing.md.
"""
from __future__ import annotations
import os,sys
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE/'audit'));sys.path.insert(0,str(HERE.parent))
import review_checks as RC,pr2_accounting_check as AC
import r3_study as R3,sota_unified_stack as SU,liquidity_inverse_study as LI,letf_posthoc as LP,unified_sizing_posthoc as P
import noise_core_dd as NC,round3_common as C
from event_calendar import FOMC_DECISION
from quantkit.backtest.portfolio import build_v5
TAB=HERE.parent/'outputs'/'tables'

def sr(x):x=np.asarray(x,float);return x.mean()/x.std(ddof=1)*np.sqrt(252)
def mdd(x):eq=np.cumprod(1+np.asarray(x,float));return float((eq/np.maximum.accumulate(eq)-1).min())

def phase_legs(E,off,scale):
    days,b,keep=E['days'],E['b'],E['keep'];fm=pd.Series(days.isin(pd.DatetimeIndex(FOMC_DECISION)),index=days)
    pb={off:E['PHb'][off]};pf={off:E['PHf'][off]};Lb,Sb=SU.legs_from_PH(pb,days,scale);Lf,Sf=SU.legs_from_PH(pf,days,scale);L2=Lb.where(~fm,Lf)*keep;S2=Sb.where(~fm,Sf)*keep
    cols=list(b.c.columns);ob=b.o.to_numpy();GLb,GSb=LP.G_series(pb,days,ob,cols,'15:40');GLf,GSf=LP.G_series(pf,days,ob,cols,'15:40');GL=GLb.where(~fm,GLf)*30;GS=GSb.where(~fm,GSf)*30
    XLb,XSb=AC.exit_cost(pb,days);XLf,XSf=AC.exit_cost(pf,days);XL=XLb.where(~fm,XLf)*30;XS=XSb.where(~fm,XSf)*30
    L2=L2-XL*keep;S2=S2-XS*keep
    return dict(L2=L2,S2=S2,GL=GL,GS=GS,keep=keep)

def main():
    E=RC.setup();days,I,om,b=E['days'],E['I'],E['om'],E['b'];o=om.to_numpy();elig=np.asarray(E['sel'],bool);scale=(b.day_close/LI.tqqq_traded_px(days))/3
    # fit one common linear PPP on 30-phase average, with corrected active-exit spread
    fm=pd.Series(days.isin(pd.DatetimeIndex(FOMC_DECISION)),index=days);Lavg=R3.legs_k(E['PHb'],E['PHf'],b,E['keep']);XLb,XSb=AC.exit_cost(E['PHb'],days);XLf,XSf=AC.exit_cost(E['PHf'],days);Lavg['L2']-=XLb.where(~fm,XLf)*E['keep'];Lavg['S2']-=XSb.where(~fm,XSf)*E['keep']
    k=R3.sizing(E['X'],P.CLEAN+['dur_rate'],Lavg,I,E['sel'],days,'mv','lin');kl=k.kl.where(om,1.).fillna(1.);ks=k.ks.where(om,1.).fillna(1.)
    ev=I['e_vt'].fillna(0).to_numpy();bh=I['bh'].to_numpy();w=NC.core_weights(C.load_close('yahoo/QQQ.parquet'))[0]['base'].reindex(I['bh'].index).ffill().fillna(1.).reindex(days).fillna(1.).to_numpy();km=np.maximum(kl,ks).to_numpy()
    def assemble(L):
        sl=kl*L['L2']+ks*L['S2']+I['ov']-(kl*L['GL']+ks*L['GS'])*L['keep'];p4=I['leg1']+sl
        return build_v5(w,sl.to_numpy(),ev,km,bh,p4.to_numpy(),rho=1.5,pit_cap=True)['port']
    rows=[];curves={}
    for off in range(30):
        x=assemble(phase_legs(E,off,scale));curves[off]=x
        rows.append(dict(offset=off,OOS_SR=sr(x[o]),dev_SR=sr(x[o&(days.year<=2022)]),test_SR=sr(x[o&(days.year>=2023)]),OOS_mean=x[o].mean()*252,MDD=mdd(x[o])))
    avg=assemble(Lavg);rows.append(dict(offset=-1,OOS_SR=sr(avg[o]),dev_SR=sr(avg[o&(days.year<=2022)]),test_SR=sr(avg[o&(days.year>=2023)]),OOS_mean=avg[o].mean()*252,MDD=mdd(avg[o])))
    R=pd.DataFrame(rows);ph=R[R.offset>=0];p0=ph[ph.offset==0].iloc[0];print(R.sort_values('OOS_SR',ascending=False).round(4).to_string(index=False))
    print('\nphase-0 rank OOS',int(ph.OOS_SR.rank(ascending=False,method='min')[ph.offset==0].iloc[0]),'/30 percentile',float((ph.OOS_SR<p0.OOS_SR).mean()))
    print('phase-0 rank dev',int(ph.dev_SR.rank(ascending=False,method='min')[ph.offset==0].iloc[0]),'test',int(ph.test_SR.rank(ascending=False,method='min')[ph.offset==0].iloc[0]))
    print('best OOS',ph.loc[ph.OOS_SR.idxmax(),['offset','OOS_SR','dev_SR','test_SR']].to_dict(),'30-phase avg',R[R.offset==-1].iloc[0].to_dict())
    # rank stability and harmonic fit of offset performance
    print('corr dev/test phase SR',ph.dev_SR.corr(ph.test_SR,method='spearman'))
    out=[];off=ph.offset.to_numpy();y=ph.OOS_SR.to_numpy()
    for per in (5,10,15,30):
        X=np.column_stack([np.ones(len(off)),np.cos(2*np.pi*off/per),np.sin(2*np.pi*off/per)]);fit=X@np.linalg.lstsq(X,y,rcond=None)[0];out.append(dict(period=per,R2=1-np.sum((y-fit)**2)/np.sum((y-y.mean())**2),amplitude=np.ptp(fit)/2,peak_offset=int(off[np.argmax(fit)])))
    H=pd.DataFrame(out);print('\nharmonic offset fit:');print(H.round(4).to_string(index=False))
    # Annual expanding-window phase selection: tests whether the historical winner is actually learnable.
    wf=pd.Series(index=days,dtype=float);plate=pd.Series(index=days,dtype=float);chosen=[]
    CDF=pd.DataFrame(curves,index=days)
    for y in range(2021,2027):
        tr=elig&(days.year<y)&(days.year>=2019);te=elig&(days.year==y);score=CDF.loc[tr].apply(sr);best=int(score.idxmax());ps={c:sr(CDF.loc[tr,[((c-1)%30),c,((c+1)%30)]].mean(axis=1)) for c in range(30)};cp=max(ps,key=ps.get);wf.loc[te]=CDF.loc[te,best];plate.loc[te]=CDF.loc[te,[((cp-1)%30),cp,((cp+1)%30)]].mean(axis=1);chosen.append(dict(year=y,best=best,plateau_center=cp))
    policies={'phase0':CDF[0],'annual_best':wf,'annual_plateau3':plate,'uniform30':CDF.mean(axis=1)};PR=[]
    for nm,x in policies.items():PR.append(dict(policy=nm,OOS_SR=sr(x[o]),ann=x[o].mean()*252))
    d,lo,hi=RC.boot_delta(CDF[0].to_numpy(),CDF.mean(axis=1).to_numpy(),o);print('\nwalk-forward policies:');print(pd.DataFrame(PR).round(4).to_string(index=False));print(f'phase0-uniform30 ΔSR {d:+.3f} CI[{lo:+.3f},{hi:+.3f}]');print('chosen',chosen)
    TAB.mkdir(parents=True,exist_ok=True);R.to_csv(TAB/'v5_phase_rank.csv',index=False);H.to_csv(TAB/'v5_phase_harmonics.csv',index=False);pd.DataFrame(PR).to_csv(TAB/'v5_phase_walkforward.csv',index=False);pd.DataFrame(chosen).to_csv(TAB/'v5_phase_choices.csv',index=False);CDF.to_parquet(Path(os.environ.get('HF_DATA','/projects/sandbox/data_hf'))/'derived'/'v5_phase_curves.parquet')
if __name__=='__main__':main()
