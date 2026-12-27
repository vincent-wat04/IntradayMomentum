"""One frozen simplified challenger; docs/PROPOSAL_strategy_optimization_next.md.
Current: s3 entry band + CLEAN+dur_rate linear PPP.
Simple: paper mean14 entry band + CLEAN linear PPP.
Both use corrected 15:40 cost and PIT v5 cap.
"""
from __future__ import annotations
import os,sys
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE/'audit'));sys.path.insert(0,str(HERE.parent))
import review_checks as RC,pr2_accounting_check as AC
import r3_study as R3,liquidity_inverse_study as LI,sota_unified_stack as SU,unified_sizing_posthoc as P
import noise_core_dd as NC,round3_common as C
from event_calendar import FOMC_DECISION
from quantkit.backtest.portfolio import build_v5
TAB=HERE.parent/'outputs'/'tables'

def adjust(legs,PHb,PHf,E):
    days=E['days'];fm=pd.Series(days.isin(pd.DatetimeIndex(FOMC_DECISION)),index=days);XLb,XSb=AC.exit_cost(PHb,days);XLf,XSf=AC.exit_cost(PHf,days);XL,XS=XLb.where(~fm,XLf),XSb.where(~fm,XSf)
    z=dict(legs);z['L2']=legs['L2']-XL*E['keep'];z['S2']=legs['S2']-XS*E['keep'];return z

def fit(E,legs,feats):
    k=R3.sizing(E['X'],feats,legs,E['I'],E['sel'],E['days'],'mv','lin');r=R3.assemble(k,legs,E['I'],E['om']);r['k']=k;return r

def main():
    E=RC.setup();days,I,om,b=E['days'],E['I'],E['om'],E['b'];o=om.to_numpy()
    # current s3 legs + corrected active-exit spread
    Lc=adjust(R3.legs_k(E['PHb'],E['PHf'],b,E['keep']),E['PHb'],E['PHf'],E);cur=fit(E,Lc,P.CLEAN+['dur_rate'])
    # original paper band, same FOMC/FFA; no s3 and no dur_rate
    PHb=LI.run_phases_fills(b);PHf=SU.fomc_late_PH(b);Ls=adjust(R3.legs_k(PHb,PHf,b,E['keep']),PHb,PHf,E);simp=fit(E,Ls,P.CLEAN)
    ev=I['e_vt'].fillna(0).to_numpy();bh=I['bh'].to_numpy();w=NC.core_weights(C.load_close('yahoo/QQQ.parquet'))[0]['base'].reindex(I['bh'].index).ffill().fillna(1.).reindex(days).fillna(1.).to_numpy()
    def port(r):
        km=np.maximum(r['k'].kl.where(om,1.).fillna(1.),r['k'].ks.where(om,1.).fillna(1.)).to_numpy()
        return build_v5(w,r['sleeve'].to_numpy(),ev,km,bh,r['port'].to_numpy(),rho=1.5,pit_cap=True)['port']
    pc,ps=port(cur),port(simp);d,lo,hi=RC.boot_delta(ps,pc,o);rows=[]
    for nm,x in [('B corrected v5 current',pc),('C simple mean14+CLEAN',ps)]:
        eq=np.cumprod(1+x[o]);rows.append(dict(config=nm,OOS_SR=RC.srv(x[o]),dev_SR=RC.srv(x[o&(days.year<=2022)]),test_SR=RC.srv(x[o&(days.year>=2023)]),MDD=(eq/np.maximum.accumulate(eq)-1).min(),ann=x[o].mean()*252))
    R=pd.DataFrame(rows);print(R.round(4).to_string(index=False));print(f'ΔSR simple-current {d:+.4f} CI[{lo:+.4f},{hi:+.4f}]')
    R['delta_vs_current']=[0,d];R['lo']=[np.nan,lo];R['hi']=[np.nan,hi];TAB.mkdir(parents=True,exist_ok=True);R.to_csv(TAB/'v5_simplified_challenger.csv',index=False)
if __name__=='__main__':main()
