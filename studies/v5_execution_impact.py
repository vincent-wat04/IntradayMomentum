"""Translate measured TQQQ book replay costs into corrected/PIT v5 portfolio returns.
Uses current s3 + CLEAN+dur_rate v4; compares backtest's $0.005/share assumption,
observed one-shot book walking, and 2k-child/1-second slicing.
"""
from __future__ import annotations
import os,sys
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE/'audit'));sys.path.insert(0,str(HERE.parent))
import review_checks as RC,pr2_accounting_check as AC
import r3_study as R3,unified_sizing_posthoc as P,noise_core_dd as NC,round3_common as C
from event_calendar import FOMC_DECISION
from etft.intraday.bars import load_bars
from quantkit.backtest.portfolio import build_v5
CAPITAL=500_000.;ASSUMED=.005;TAB=HERE.parent/'outputs'/'tables'

def main():
    E=RC.setup();days,I,om,b=E['days'],E['I'],E['om'],E['b'];o=om.to_numpy();fm=pd.Series(days.isin(pd.DatetimeIndex(FOMC_DECISION)),index=days)
    # corrected 15:40 exit spread
    L=R3.legs_k(E['PHb'],E['PHf'],b,E['keep']);XLb,XSb=AC.exit_cost(E['PHb'],days);XLf,XSf=AC.exit_cost(E['PHf'],days);L['L2']=L['L2']-XLb.where(~fm,XLf)*E['keep'];L['S2']=L['S2']-XSb.where(~fm,XSf)*E['keep']
    k=R3.sizing(E['X'],P.CLEAN+['dur_rate'],L,I,E['sel'],days,'mv','lin');r=R3.assemble(k,L,I,om)
    ev=I['e_vt'].fillna(0).to_numpy();bh=I['bh'].to_numpy();w=NC.core_weights(C.load_close('yahoo/QQQ.parquet'))[0]['base'].reindex(I['bh'].index).ffill().fillna(1.).reindex(days).fillna(1.).to_numpy();km=np.maximum(k.kl.where(om,1.).fillna(1.),k.ks.where(om,1.).fillna(1.)).to_numpy()
    v=build_v5(w,r['sleeve'].to_numpy(),ev,km,bh,r['port'].to_numpy(),rho=1.5,pit_cap=True);base=v['port'];sm=v['sleeve_mult']
    # phase-average entries per day/side, respecting FOMC and FFA skip
    counts={1:pd.Series(0.,index=days),-1:pd.Series(0.,index=days)}
    for off in range(30):
        for use_f,PH in ((False,E['PHb']),(True,E['PHf'])):
            F=PH[off][1]
            if not len(F):continue
            z=F[F.kind.astype(str).str.startswith('ENTRY')].copy();z['day']=pd.to_datetime(z.day);z=z[z.day.isin(days[fm.to_numpy()==use_f])];z['side']=np.where(z.kind=='ENTRY_LONG',1,-1)
            for side in (-1,1):counts[side]=counts[side].add(z[z.side==side].groupby('day').size()/30.,fill_value=0)
    for side in counts:counts[side]*=E['keep']
    # actual TQQQ unadjusted minute close gives traded-price scale
    bt=load_bars('TQQQ');px=bt.day_close.reindex(days).ffill().bfill().to_numpy();kl=k.kl.where(om,1.).fillna(1.).to_numpy();ks=k.ks.where(om,1.).fillna(1.).to_numpy()
    ql=ev*kl*sm*CAPITAL/(3*px);qs=ev*ks*sm*CAPITAL/(3*px)
    summ=pd.read_csv(TAB/'hf_dynamic_execution_summary.csv');fast=pd.read_csv(TAB/'hf_dynamic_execution_iter2_rows.csv').groupby(['Q','schedule']).shortfall.mean().reset_index()
    x=np.array([0,5000,10000,20000.],float)
    one=np.r_[ASSUMED,[summ[(summ.Q==q)&(summ.schedule=='one_shot')]['mean'].iloc[0] for q in (5000,10000,20000)]]
    dyn=np.r_[ASSUMED,[fast[(fast.Q==q)&(fast.schedule=='2k_1s')].shortfall.iloc[0] for q in (5000,10000,20000)]]
    def adj(curve):
        il=np.interp(ql,x,curve);is_=np.interp(qs,x,curve)
        # each entry implies one entry and one exit order
        return 2*(counts[1].to_numpy()*ql*(il-ASSUMED)+counts[-1].to_numpy()*qs*(is_-ASSUMED))/CAPITAL
    a1,ad=adj(one),adj(dyn);cfg={'backtest $0.005':base,'observed one-shot':base-a1,'2k/1s slicing':base-ad};rows=[]
    for nm,z in cfg.items():
        eq=np.cumprod(1+z[o]);rows.append(dict(config=nm,SR=RC.srv(z[o]),ann=z[o].mean()*252,MDD=(eq/np.maximum.accumulate(eq)-1).min(),cost_drag_bp=np.mean(base[o]-z[o])*1e4))
    R=pd.DataFrame(rows);print(R.round(5).to_string(index=False));d,lo,hi=RC.boot_delta(base-ad,base-a1,o);recovery=(a1[o]-ad[o]).mean()*252*1e4
    print(f'dynamic vs one-shot ΔSR {d:+.4f} CI[{lo:+.4f},{hi:+.4f}] annual return recovery {recovery:.1f} bp')
    R['delta_vs_one_shot']=[np.nan,0,d];R['delta_lo']=[np.nan,np.nan,lo];R['delta_hi']=[np.nan,np.nan,hi];R.to_csv(TAB/'v5_execution_impact.csv',index=False)
if __name__=='__main__':main()
