"""Historical executable QQQ 0DTE structures following exact v5 phase-0 signals.
Uses cached ThetaData Value 1-minute NBBO; non-US Moomoo option fees; no API key required.
Structures: ITM70 EXACT, OTM30 NOSTOP (first daily v5 entry), 60/25 debit vertical EXACT.
This is direct quote replay before any Monte-Carlo cheap filter; see PROPOSAL_0dte_conditional_pricing.md.
"""
from __future__ import annotations
import os,sys,argparse
from pathlib import Path
from math import log,sqrt,exp
import numpy as np,pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));ROOT=Path(os.environ['ETFT_DATA'])/'raw'/'thetadata'/'QQQ0DTE';TAB=HERE.parent/'outputs'/'tables'


def bsm(cp,S,K,T,s):
    if T<=0:return max((S-K) if cp=='CALL' else (K-S),0.)
    d1=(log(S/K)+.5*s*s*T)/(s*sqrt(T));d2=d1-s*sqrt(T)
    return S*norm.cdf(d1)-K*norm.cdf(d2) if cp=='CALL' else K*norm.cdf(-d2)-S*norm.cdf(-d1)

def iv_delta(cp,price,S,K,T):
    intrinsic=max((S-K) if cp=='CALL' else (K-S),0.);upper=S if cp=='CALL' else K
    if not(intrinsic<price<upper):return np.nan,np.nan
    try:s=brentq(lambda x:bsm(cp,S,K,T,x)-price,1e-4,8.)
    except ValueError:return np.nan,np.nan
    d1=(log(S/K)+.5*s*s*T)/(s*sqrt(T));delta=norm.cdf(d1) if cp=='CALL' else norm.cdf(d1)-1
    return s,delta

def option_fee(n,px,sell):
    """Moomoo non-US option fee: commission+contract+platform+ORF+OCC+CAT+sell SEC."""
    if n<=0:return 0.
    base=max(.65*n,1.99)+(.65+.30+.0122+.025+.0003)*n
    sec=max(.0000206*px*100*n,.01) if sell else 0.
    return base+sec

def quote_snapshot(q,t,max_spread=.25):
    t=pd.Timestamp(t)
    if t.tzinfo is None:t=t.tz_localize('America/New_York')
    z=q[q.timestamp<=t].copy();z=z[(z.bid>0)&(z.ask>=z.bid)];z=z.sort_values('timestamp').groupby(['strike','right'],as_index=False).tail(1).copy()
    z['mid']=(z.bid+z.ask)/2;z['rel_spread']=(z.ask-z.bid)/z.mid.replace(0,np.nan);return z if max_spread is None else z[z.rel_spread<=max_spread]

def close_time(q):
    last=q.timestamp.max();return last.replace(hour=13,minute=0,second=0) if last.hour<14 else last.replace(hour=16,minute=0,second=0)

def with_greeks(z,S,t,close):
    T=max((close-t).total_seconds(),60)/(365.25*24*3600);out=[]
    for r in z.itertuples(index=False):
        iv,de=iv_delta(r.right,float(r.mid),S,float(r.strike),T)
        out.append((iv,de))
    z=z.copy();z['iv']=[x[0] for x in out];z['delta']=[x[1] for x in out];return z

def pick(z,side,target):
    cp='CALL' if side>0 else 'PUT';x=z[(z.right==cp)&z.delta.notna()].copy();
    if not len(x):return None
    x['dist']=(x.delta.abs()-target).abs();return x.sort_values(['dist','rel_spread']).iloc[0]

def size_single(budget,ask):
    n=int(budget//(ask*100));
    while n>0 and n*ask*100+option_fee(n,ask,False)>budget:n-=1
    return n

def pnl_single(ent,ex,budget):
    n=size_single(budget,float(ent.ask));
    if n<1:return None
    fee_in=option_fee(n,float(ent.ask),False)
    if ex is None:
        # No executable bid before planned close: conservatively mark the long option to zero and do not charge a sale fee.
        debit=n*100*float(ent.ask)+fee_in;return n,debit,-debit,0.0,True
    debit=n*100*float(ent.ask)+fee_in;pnl=n*100*(float(ex.bid)-float(ent.ask))-fee_in-option_fee(n,float(ex.bid),True)
    return n,debit,pnl,float(ex.bid),False

def pick_vertical(z,side):
    long=pick(z,side,.60);short=pick(z,side,.25)
    if long is None or short is None or long.strike==short.strike:return None
    # Require standard debit orientation.
    if side>0 and not(long.strike<short.strike):return None
    if side<0 and not(long.strike>short.strike):return None
    return long,short

def pnl_vertical(a,b,xa,xb,budget):
    debit_per=100*(float(a.ask)-float(b.bid));
    if debit_per<=0:return None
    n=int(budget//debit_per)
    while n>0:
        fee_in=option_fee(n,float(a.ask),False)+option_fee(n,float(b.bid),True)
        if n*debit_per+fee_in<=budget:break
        n-=1
    if n<1:return None
    fee_in=option_fee(n,float(a.ask),False)+option_fee(n,float(b.bid),True);debit=n*debit_per+fee_in
    if xa is None or xb is None:return n,debit,-debit,0.0,True
    fee_out=option_fee(n,float(xa.bid),True)+option_fee(n,float(xb.ask),False)
    cashout=n*100*(float(xa.bid)-float(xb.ask));return n,debit,cashout-debit-fee_out,float(xa.bid)-float(xb.ask),False

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--quote-lag-min',type=int,default=0);args=ap.parse_args();lag=pd.Timedelta(minutes=args.quote_lag_min)
    M=pd.read_csv(TAB/'v5_phase0_option_trade_manifest.csv',parse_dates=['day','entry_quote_time','option_exit_time']);rows=[];cache={}
    for day,g in M.groupby('day',sort=True):
        pwide=ROOT/day.strftime('%Y-%m-%d')/'quotes_1m_r20.parquet';p= pwide if pwide.exists() else ROOT/day.strftime('%Y-%m-%d')/'quotes_1m.parquet'
        if not p.exists():continue
        q=pd.read_parquet(p);q['timestamp']=pd.to_datetime(q.timestamp);close=close_time(q)
        # EXACT: every v5 entry/exit. OTM NOSTOP only first entry per day.
        jobs=[('ITM70_EXACT',g,.70,False),('VERT60_25_EXACT',g,None,False),('OTM30_NOSTOP',g.iloc[[0]],.30,True)]
        for strat,gg,target,nostop in jobs:
            for r in gg.itertuples(index=False):
                side=int(r.side);te=pd.Timestamp(r.entry_quote_time);te=te.tz_localize('America/New_York') if te.tzinfo is None else te;td=te-pd.Timedelta(minutes=1);tx=close.replace(hour=15,minute=50) if nostop else pd.Timestamp(r.option_exit_time);tx=tx.tz_localize('America/New_York') if tx.tzinfo is None else tx;tx=min(tx,close-pd.Timedelta(minutes=5))
                # Contract is selected with the decision-bar close and quote available at that decision;
                # execution uses next-minute ask, so no next-bar underlying price leaks into strike choice.
                S=float(r.decision_price);zsel=with_greeks(quote_snapshot(q,td-lag),S,td,close);zfill=quote_snapshot(q,te-lag)
                budget=float(r.budget_base500k)
                if strat=='VERT60_25_EXACT':
                    ab=pick_vertical(zsel,side)
                    if ab is None:continue
                    a,b=ab;ea=zfill[(zfill.strike==a.strike)&(zfill.right==a.right)];eb=zfill[(zfill.strike==b.strike)&(zfill.right==b.right)];x=quote_snapshot(q,tx-lag,max_spread=None);xa=x[(x.strike==a.strike)&(x.right==a.right)];xb=x[(x.strike==b.strike)&(x.right==b.right)]
                    if not len(ea) or not len(eb):continue
                    val=pnl_vertical(ea.iloc[0],eb.iloc[0],xa.iloc[0] if len(xa) else None,xb.iloc[0] if len(xb) else None,budget)
                    if val is None:continue
                    n,debit,pnl,exit_px,forced_zero=val;codes=f'{a.strike}{a.right}/{b.strike}{b.right}';dlong,dshort=a.delta,b.delta;entry_px=float(ea.iloc[0].ask)-float(eb.iloc[0].bid);long_strike=float(a.strike);short_strike=float(b.strike)
                else:
                    a=pick(zsel,side,target)
                    if a is None:continue
                    ea=zfill[(zfill.strike==a.strike)&(zfill.right==a.right)];x=quote_snapshot(q,tx-lag,max_spread=None);xa=x[(x.strike==a.strike)&(x.right==a.right)]
                    if not len(ea):continue
                    val=pnl_single(ea.iloc[0],xa.iloc[0] if len(xa) else None,budget)
                    if val is None:continue
                    n,debit,pnl,exit_px,forced_zero=val;codes=f'{a.strike}{a.right}';dlong,dshort=a.delta,np.nan;entry_px=float(ea.iloc[0].ask);long_strike=float(a.strike);short_strike=np.nan
                rows.append(dict(day=day,strategy=strat,side=side,decision=td,entry=te,exit=tx,budget=budget,contracts=n,debit=debit,pnl=pnl,ret=pnl/debit,code=codes,entry_px=entry_px,exit_px=exit_px,forced_zero_exit=forced_zero,long_strike=long_strike,short_strike=short_strike,delta_long=dlong,delta_short=dshort,year=day.year))
    R=pd.DataFrame(rows);print('replayed rows',len(R),'dates',R.day.nunique() if len(R) else 0,'quote_lag_min',args.quote_lag_min)
    if len(R):
        A=R.groupby('strategy').agg(trades=('pnl','count'),days=('day','nunique'),mean_pnl=('pnl','mean'),median_pnl=('pnl','median'),mean_ret=('ret','mean'),win=('pnl',lambda x:(x>0).mean()),total=('pnl','sum'),top5=('pnl',lambda x:x.nlargest(max(1,int(np.ceil(.05*len(x))))).sum()),debit=('debit','mean')).reset_index();A['top5_pos_profit']=A.top5/A.total.where(A.total>0,np.nan);print(A.round(4).to_string(index=False))
        B=R.groupby(['strategy',pd.cut(R.year,[2020,2022,2026],labels=['dev21-22','test23-26'])]).agg(n=('pnl','count'),mean=('pnl','mean'),ret=('ret','mean')).reset_index();print('\nchronological:');print(B.round(4).to_string(index=False))
    TAB.mkdir(parents=True,exist_ok=True);suffix=f'_lag{args.quote_lag_min}m';R.to_csv(TAB/f'thetadata_v5_structure_trades{suffix}.csv',index=False)
if __name__=='__main__':main()
