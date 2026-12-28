"""Re-account current phase-0 corrected/PIT v5 with account-specific broker fee schedules.
Moomoo non-US schedule and IBKR US stock fixed schedule only; market half-spread remains the
existing $0.005/share assumption. Capital grid exposes per-order minimum-fee effects.
See docs/MOOMOO_COST_CALIBRATION.md.  This does NOT claim the user's actual IBKR/Moomoo
schedule until trade confirmations are supplied.
"""
from __future__ import annotations
import os,sys
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;sys.path[:0]=[str(HERE),str(HERE/'audit'),str(HERE.parent)]
import review_checks as RC,r3_study as R3,unified_sizing_posthoc as P,noise_core_dd as NC,round3_common as C
from quantkit.backtest.portfolio import build_v5
from event_calendar import FOMC_DECISION
import liquidity_inverse_study as LI
TAB=HERE.parent/'outputs'/'tables';CAPS=(5000,10000,25000,50000,100000,500000)


def mm_nonus(q,px,sell):
    """Official non-US Moomoo ETF schedule, 2026-10-01; $/order."""
    if q<=0:return 0.
    commission=max(.0049*q,.99);platform=max(.005*q,1.);settle=.003*q;cat=.000003*q
    sec=max(.0000206*q*px,.01) if sell else 0.
    return commission+platform+settle+cat+sec


def ibkr_fixed(q,px,sell):
    """IBKR US stock fixed: $0.005/share min $1; sell transaction fee passed through.
    Conservative SEC is included; exchange/most regulatory fees are included in fixed plan."""
    if q<=0:return 0.
    return max(.005*q,1.)+(max(.0000206*q*px,.01) if sell else 0.)


def main():
    E=RC.setup();days,I,om,b=E['days'],E['I'],E['om'],E['b'];o=om.to_numpy();base=RC.v4(E)
    ev=I['e_vt'].fillna(0).to_numpy();bh=I['bh'].to_numpy();w=NC.core_weights(C.load_close('yahoo/QQQ.parquet'))[0]['base'].reindex(I['bh'].index).ffill().fillna(1.).reindex(days).fillna(1.).to_numpy();km=np.maximum(base['k'].kl.where(om,1.).fillna(1.),base['k'].ks.where(om,1.).fillna(1.)).to_numpy();v5=build_v5(w,base['sleeve'].to_numpy(),ev,km,bh,base['port'].to_numpy(),rho=1.5,pit_cap=True);port=v5['port'];sm=v5['sleeve_mult'];kl=base['k'].kl.where(om,1.).fillna(1.).to_numpy();ks=base['k'].ks.where(om,1.).fillna(1.).to_numpy()
    scale=(b.day_close/LI.tqqq_traded_px(days)/3.).reindex(days).fillna(0.)
    fm=set(pd.DatetimeIndex(FOMC_DECISION));F0=E['PHb'][0][1].copy();Ff=E['PHf'][0][1].copy();F0['day']=pd.to_datetime(F0.day);Ff['day']=pd.to_datetime(Ff.day);F=pd.concat([F0[~F0.day.isin(fm)],Ff[Ff.day.isin(fm)]],ignore_index=True).sort_values(['day','clock'])
    # Determine position side for each exit, then map QQQ simulated shares into TQQQ actual shares.
    orders=[]
    for d,g in F.groupby('day',sort=False):
        if d not in days or I['keep'].reindex([d]).iloc[0]<=0:continue
        i=days.get_loc(d);active=0
        for r in g.itertuples(index=False):
            kind=str(r.kind);sh=float(r.shares)
            if kind.startswith('ENTRY'):active=1 if sh>0 else -1
            side=active if active else (1 if sh>0 else -1)
            mult=kl[i] if side>0 else ks[i];q=int(np.floor(abs(sh)*float(scale.loc[d])*mult*sm[i]*500000+1e-9))
            # QQQ fill px -> contemporaneous approximate TQQQ price via day split/ratio factor.
            px=float(r.price)/(3*float(scale.loc[d])) if scale.loc[d]>0 else np.nan
            if q>0 and np.isfinite(px):orders.append(dict(day=d,kind=kind,side=side,buy=sh>0,qty=q,px=px))
            if not kind.startswith('ENTRY'):active=0
    O=pd.DataFrame(orders);print('phase0 orders',len(O),'median qty at $500k',O.qty.median(),'median TQQQ px',O.px.median())
    rows=[]
    for cap in CAPS:
        for nm,fee in [('Moomoo_nonUS',mm_nonus),('IBKR_fixed',ibkr_fixed)]:
            dd=pd.Series(0.,index=days);old=pd.Series(0.,index=days);actual=pd.Series(0.,index=days)
            for r in O.itertuples(index=False):
                q=max(0,int(np.floor(r.qty*cap/500000)))
                # Existing v5 charged generic $0.0045/sh broker commission; replace only that term.
                old.loc[r.day]+=.0045*q;actual.loc[r.day]+=fee(q,r.px,not r.buy)
            delta=(actual-old)/cap;adj=port-delta.to_numpy();eq=np.cumprod(1+adj[o]);rows.append(dict(capital=cap,broker=nm,OOS_SR=RC.srv(adj[o]),ann=adj[o].mean()*252,MDD=(eq/np.maximum.accumulate(eq)-1).min(),annual_broker_fee_bp=actual[o].sum()/cap/(o.sum()/252)*1e4,delta_vs_generic_SR=RC.srv(adj[o])-RC.srv(port[o]),avg_orders_day=(O.qty*cap/500000>=1).groupby(O.day).sum().reindex(days).fillna(0)[o].mean()))
    R=pd.DataFrame(rows);print('\n',R.round(5).to_string(index=False));TAB.mkdir(parents=True,exist_ok=True);R.to_csv(TAB/'v5_broker_cost_grid.csv',index=False);O.to_csv(TAB/'v5_phase0_order_manifest.csv',index=False)
if __name__=='__main__':main()
