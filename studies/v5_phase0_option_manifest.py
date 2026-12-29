"""Create the chronological QQQ 0DTE query manifest from exact phase-0 v5 Sleeve fills.
No Theta key is needed. The resulting file contains no credentials and drives selective ThetaData downloads.
"""
from __future__ import annotations
import os,sys
from pathlib import Path
import pandas as pd,numpy as np
HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(HERE),str(HERE/'audit'),str(HERE.parent)]
import review_checks as RC
import r2_rules_study as RR,sizing_sigma_feed as SF,sota_stack_study as S
import noise_core_dd as NC,round3_common as C
from quantkit.backtest.portfolio import build_v5
from quantkit.stats.daily_vol_estimators import all_estimators
from event_calendar import FOMC_DECISION
TAB=HERE.parent/'outputs'/'tables'

def paired_fills(F, phase=0):
    rows=[]
    for d,g in F.groupby('day',sort=False):
        cur=None
        for r in g.sort_values('clock').itertuples(index=False):
            kind=str(r.kind)
            if kind.startswith('ENTRY'):
                cur=r
            elif cur is not None:
                side=1 if cur.shares>0 else -1
                rows.append(dict(day=pd.Timestamp(d),phase=phase,side=side,entry_decision=str(cur.clock),entry_fill=str(cur.clock),entry_price=float(cur.price),exit_decision=str(r.clock),exit_kind=kind,exit_fill=str(r.clock),exit_price=float(r.price),qqq_shares=float(abs(cur.shares))))
                cur=None
    return pd.DataFrame(rows)

def main():
    E=RC.setup();days,I=E['days'],E['I'];base=RC.v4(E);om=E['om'];ev=I['e_vt'].fillna(0).to_numpy();bh=I['bh'].to_numpy();w=NC.core_weights(C.load_close('yahoo/QQQ.parquet'))[0]['base'].reindex(I['bh'].index).ffill().fillna(1.).reindex(days).fillna(1.).to_numpy();km=np.maximum(base['k'].kl.where(om,1.).fillna(1.),base['k'].ks.where(om,1.).fillna(1.)).to_numpy();v5=build_v5(w,base['sleeve'].to_numpy(),ev,km,bh,base['port'].to_numpy(),rho=1.5,pit_cap=True);sm=pd.Series(v5['sleeve_mult'],index=days);kl=base['k'].kl.where(om,1.).fillna(1.);ks=base['k'].ks.where(om,1.).fillna(1.)
    fm=set(pd.DatetimeIndex(FOMC_DECISION));F0=E['PHb'][0][1].copy();Ff=E['PHf'][0][1].copy();F0['day']=pd.to_datetime(F0.day);Ff['day']=pd.to_datetime(Ff.day)
    # Base run on ordinary days, FOMC-late run on scheduled decision dates; then remove FFA-P skipped days.
    F=pd.concat([F0[~F0.day.isin(fm)],Ff[Ff.day.isin(fm)]],ignore_index=True);T=paired_fills(F,0);T=T[T.day.isin(days[I['keep'].to_numpy()>0])].copy()
    T['decision_price']=[float(E['b'].c.loc[d,t]) for d,t in zip(T.day,T.entry_decision)]
    T['entry_quote_time']=pd.to_datetime(T.day.astype(str)+' '+T.entry_fill)+pd.Timedelta(minutes=1)
    # QQQ MOC is 16:00; options must be flat before expiry/pin risk. 15:50 is the fixed option closeout proxy.
    raw_exit=pd.to_datetime(T.day.astype(str)+' '+T.exit_fill)+pd.Timedelta(minutes=1)
    T['option_exit_time']=raw_exit.where(T.exit_kind!='MOC',pd.to_datetime(T.day.astype(str)+' 15:50'))
    T['expiration']=T.day.dt.strftime('%Y-%m-%d');T['underlying']='QQQ';T['query_start']='09:55:00';T['query_end']='15:55:00';T['max_dte']=0;T['strike_range']=10
    T['k_side']=np.where(T.side>0,kl.reindex(T.day).to_numpy(),ks.reindex(T.day).to_numpy());T['sleeve_mult']=sm.reindex(T.day).to_numpy();T['budget_base500k']=500000*.01*T['k_side']*T['sleeve_mult'];T['sigma14']=I['sd14'].reindex(T.day).to_numpy();T['sigma14_rank']=S.roll_rank(I['sd14']).reindex(T.day).to_numpy()
    _,s3,_=RR.band_multipliers(E['b']);T['s3_entry']=[float(s3.loc[d,t]) for d,t in zip(T.day,T.entry_decision)]
    for c in E['X'].columns:
        if c not in T:T[c]=E['X'][c].reindex(T.day).to_numpy()
    ffap=SF.ffa_p_series().reindex(T.day);T['ffa_level']=ffap.to_numpy();T['ffa_vs_sigma14']=np.log((ffap.to_numpy()/100)/np.maximum(T.sigma14.to_numpy()**2,1e-12))
    vv=all_estimators(E['b']).reindex(T.day);T['yz14']=vv.YZ14.to_numpy();T['rvon14']=vv.RVON14.to_numpy();T['har_rvon']=vv.HAR_RVON.to_numpy();T['yz_vs_c2c']=np.log(T.yz14/T.sigma14);T['rvon_vs_c2c']=np.log(T.rvon14/T.sigma14);T['har_vs_c2c']=np.log(T.har_rvon/T.sigma14)
    Tall=T.copy()
    # Theta Value supports 1-minute data from 2020. Retain only OOS/eligible dates for staged download.
    T=T[(T.day>='2021-01-01')&(T.day<='2026-10-01')].sort_values(['day','entry_quote_time']).reset_index(drop=True)
    # QQQ did not have daily expiries through the whole sample: Fri only before 2021-05-05;
    # Wed+Fri until Monday series began 2021-06-07; Mon/Wed/Fri until Tue/Thu began 2022-11-16.
    wd=T.day.dt.dayofweek
    possible=((T.day<pd.Timestamp('2021-05-05'))&(wd==4))|((T.day>=pd.Timestamp('2021-05-05'))&(T.day<pd.Timestamp('2021-06-07'))&wd.isin([2,4]))|((T.day>=pd.Timestamp('2021-06-07'))&(T.day<pd.Timestamp('2022-11-16'))&wd.isin([0,2,4]))|((T.day>=pd.Timestamp('2022-11-16'))&wd.isin([0,1,2,3,4]))
    T=T[possible].copy()
    D=T.groupby('day').agg(expiration=('expiration','first'),n_trades=('side','size'),first_entry=('entry_quote_time','min'),last_exit=('option_exit_time','max'),sides=('side',lambda x:','.join(map(str,x)))).reset_index();D['underlying']='QQQ';D['max_dte']=0;D['strike_range']=10;D['query_start']='09:55:00';D['query_end']='15:55:00'
    print('phase0 option manifest:',len(T),'trades on',len(D),'dates','first',D.day.min(),'last',D.day.max());print(D.head().to_string(index=False));TAB.mkdir(parents=True,exist_ok=True);Tall.to_csv(TAB/'v5_phase0_event_manifest_all.csv',index=False);T.to_csv(TAB/'v5_phase0_option_trade_manifest.csv',index=False);D.to_csv(TAB/'v5_phase0_option_date_manifest.csv',index=False)
if __name__=='__main__':main()
