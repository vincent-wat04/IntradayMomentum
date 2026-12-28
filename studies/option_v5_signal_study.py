"""Map reconstructed phase-0 v5 Sleeve fills to executable QQQ 0DTE quotes.
See docs/PROPOSAL_0dte_v5_execution.md.  This corrects the prior standalone-breakout framing.
"""
from __future__ import annotations
import glob,json,os,sys
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent))
import option_0dte_breakout_study as O
import ffa_vol_study as FV,sota_stack_study as S,r2_rules_study as RR,r3_study as R3,sleeve_anatomy as SA,liquidity_inverse_study as LI
from etft.intraday.bars import load_bars,Bars
from event_calendar import FOMC_DECISION
ROOT=Path(os.environ.get('HF_DATA','/projects/sandbox/data_hf'))/'optrec';DER=Path(os.environ.get('HF_DATA','/projects/sandbox/data_hf'))/'derived';TAB=HERE.parent/'outputs'/'tables';BUDGET=5000.0

def option_pnl(ent,ex,budget=BUDGET):
    buy=float(ent.ask);sell=float(ex.bid);n=int(budget//(100*buy+2*O.COMM))
    if n<1:return np.nan,0,buy,sell
    return n*100*(sell-buy)-2*O.COMM*n,n,buy,sell


def one_day_bars(d,close_hm,grid):
    u=d[d.code=='US.QQQ'].copy();u=u[(u.bid>0)&(u.ask>u.bid)].sort_values('ts');u['mid']=(u.bid+u.ask)/2;u=u.set_index('ts')
    agg=u.mid.resample('1min').agg(['first','max','min','last']);agg.index+=pd.Timedelta(minutes=1)
    cv=u.vol.resample('1min').last();cv.index+=pd.Timedelta(minutes=1);cv=cv.ffill().cummax();vol=cv.diff();vol.iloc[0]=cv.iloc[0];vol=vol.clip(lower=0)
    day=pd.Timestamp(agg.index[0].date());out={};end_idx=grid.index(close_hm)
    for nm,col in [('o','first'),('h','max'),('l','min'),('c','last')]:
        s=agg[col].copy();s.index=s.index.strftime('%H:%M');s=s.reindex(grid);s=s.ffill()
        if nm!='c':s=s.fillna(agg['last'].iloc[0])
        s.iloc[end_idx+1:]=np.nan;out[nm]=s
    vol.index=vol.index.strftime('%H:%M');out['v']=vol.reindex(grid).fillna(0.);out['v'].iloc[end_idx+1:]=np.nan
    return day,out,end_idx


def ffa_keep(days):
    DER.mkdir(parents=True,exist_ok=True);p=DER/'ffa_p_extended.pkl'
    q,R,r=FV.load()
    if p.exists():s=pd.read_pickle(p)
    else:
        y=np.log(R.to_numpy());start=int(np.searchsorted(R.index,pd.Timestamp('2004-01-01')));F,_=FV.ffa_paper(y,start);s=pd.Series(F[1],index=R.index);s.to_pickle(p)
    rank=S.roll_rank(s);return (~(rank.reindex(days)<=.2).fillna(False)).astype(float),rank.reindex(days)


def build_augmented():
    hist=load_bars('QQQ');grid=list(hist.c.columns);tail=20;files=sorted(glob.glob(str(ROOT/'*'/'quotes_d0.csv.gz')));meta={};rows={k:[] for k in 'ohlcv'};idx=[];last=[];refs=[]
    for f in files:
        chain=json.loads((Path(f).parent/'chains.json').read_text());d=O.read_day(f);hm='13:00' if chain.get('day_type')=='HALF' else '16:00';day,z,li=one_day_bars(d,hm,grid);idx.append(day);last.append(li);refs.append(float(chain['reference_prices']['QQQ']));meta[day]=dict(file=f,chain=chain,close_hm=hm)
        for k in 'ohlcv':rows[k].append(z[k].to_numpy())
    ix=hist.days[-tail:].append(pd.DatetimeIndex(idx));
    def frame(old,k):return pd.concat([old.iloc[-tail:],pd.DataFrame(rows[k],index=idx,columns=grid)])
    o,h,l,c,v=(frame(getattr(hist,k),k) for k in 'ohlcv')
    day_open=o.iloc[:,0];dc=[]
    for i,li in enumerate(list(hist.last_idx.iloc[-tail:].astype(int))+last):dc.append(c.iloc[i,li])
    day_close=pd.Series(dc,index=ix);pca=pd.concat([hist.prev_close_adj.iloc[-tail:],pd.Series(refs,index=idx)]);last_idx=pd.concat([hist.last_idx.iloc[-tail:],pd.Series(last,index=idx)])
    return Bars('QQQ','US',o,h,l,c,v,day_open,day_close,pca,last_idx),meta,pd.DatetimeIndex(idx)


def fills_for_option_days(b,odays):
    keep,rank=ffa_keep(odays);skip=set(odays[keep.to_numpy()==0]);S2,S3,A=RR.band_multipliers(b)
    common=dict(sizing='voltarget',max_lev=4.0,reentry='hold',half_spread=.005,commission=.0045,entry_mult=S3,**SA.BASE)
    rb,Fb=R3.SIM_E(b,checks=SA.chk(0),skip_days=skip,**common)
    fm=set(pd.DatetimeIndex(FOMC_DECISION));nonf=[d for d in b.days if d not in fm]
    rf,Ff=R3.SIM_E(b,checks=[t for t in SA.chk(0) if t>='14:30'],skip_days=set(nonf)|skip,**common)
    def pick(F,ds):
        if F is None or not len(F) or 'day' not in F.columns:return pd.DataFrame(columns=['day','clock','kind','shares','price','commission'])
        return F[pd.to_datetime(F.day).isin(ds)]
    Fb=pick(Fb,[d for d in odays if d not in fm]);Ff=pick(Ff,[d for d in odays if d in fm]);F=pd.concat([Fb,Ff],ignore_index=True)
    if len(F):F=F.sort_values(['day','clock'])
    T=LI.trades_from_fills(F,0) if len(F) else pd.DataFrame();return F,T,keep,rank


def qt(day,clock,entry,close_hm):
    if (not entry) and clock in ('16:00','13:00'):hm='12:50' if close_hm=='13:00' else '15:40';return pd.Timestamp(f'{day.date()} {hm}',tz='America/New_York')
    return pd.Timestamp(f'{day.date()} {clock}',tz='America/New_York')+pd.Timedelta(minutes=1)


def main():
    b,meta,odays=build_augmented();F,T,keep,rank=fills_for_option_days(b,odays);print('option days',len(odays),'FFA kept',int(keep.sum()),'v5 trades',len(T),'trade days',T.day.nunique() if len(T) else 0)
    rows=[]
    for day,g in T.groupby('day'):
        day=pd.Timestamp(day);m=meta[day];d=O.read_day(m['file']);cm=O.contracts(m['chain']);first=g.sort_values('t_in').iloc[0]
        for mode,trades in [('EXACT',g.itertuples(index=False)),('NOSTOP',[first])]:
            for tr in trades:
                side=int(tr.side);et=qt(day,tr.t_in,True,m['close_hm']);snap=O.snapshot(d,et,cm)
                if snap is None or not len(snap):continue
                u=d[d.code=='US.QQQ'].copy();u['mid']=(u.bid+u.ask)/2;spot=float(u.set_index('ts').mid.sort_index().asof(et))
                xt=qt(day,tr.t_out,False,m['close_hm']) if mode=='EXACT' else pd.Timestamp(f"{day.date()} {'12:50' if m['close_hm']=='13:00' else '15:30'}",tz='America/New_York')
                for st,target in O.TARGETS.items():
                    ent=O.choose(snap,side,target,spot)
                    if ent is None:continue
                    ex=O.exit_quote(d,ent.code,xt)
                    if ex is None:continue
                    pnl,n,buy,sell=option_pnl(ent,ex);premium=n*100*buy+2*O.COMM*n
                    under_ret=float(getattr(tr,'pnl_net',np.nan));under_budget=under_ret/.01*BUDGET if np.isfinite(under_ret) else np.nan
                    rows.append(dict(day=day,mode=mode,structure=st,side=side,t_in=tr.t_in,t_out=tr.t_out,quote_entry=et,quote_exit=xt,code=ent.code,delta=ent.delta,pnl=pnl,n=n,premium=premium,return_on_premium=pnl/premium if premium>0 else np.nan,underlying_return=under_ret,underlying_budget=under_budget,ffa_rank=rank.loc[day]))
    R=pd.DataFrame(rows);print('\n== exact v5 signal -> QQQ 0DTE ==')
    if len(R):
        A=R.groupby(['mode','structure']).agg(trades=('pnl','count'),days=('day','nunique'),mean_pnl=('pnl','mean'),median=('pnl','median'),total=('pnl','sum'),win=('pnl',lambda x:(x>0).mean()),mean_rop=('return_on_premium','mean')).reset_index();print(A.round(4).to_string(index=False))
        rng=np.random.default_rng(7);unc=[]
        for (mode,st),g in R.groupby(['mode','structure']):
            x=g.pnl.dropna().to_numpy();boot=np.array([rng.choice(x,len(x),replace=True).mean() for _ in range(10000)]) if len(x) else np.array([np.nan])
            d=(g.pnl-g.underlying_budget).dropna().to_numpy() if mode=='EXACT' else np.array([]);db=np.array([rng.choice(d,len(d),replace=True).mean() for _ in range(10000)]) if len(d) else np.array([np.nan])
            unc.append(dict(mode=mode,structure=st,n=len(x),mean_pnl=np.mean(x),pnl_lo=np.nanpercentile(boot,2.5),pnl_hi=np.nanpercentile(boot,97.5),mean_vs_under=np.mean(d) if len(d) else np.nan,diff_lo=np.nanpercentile(db,2.5),diff_hi=np.nanpercentile(db,97.5)))
        U=pd.DataFrame(unc);print('\nUncertainty:');print(U.round(2).to_string(index=False))
        # daily aggregate because EXACT can re-enter
        D=R.groupby(['mode','structure','day']).pnl.sum().reset_index();print('\nDaily aggregate:');print(D.groupby(['mode','structure']).pnl.agg(['count','mean','median','sum']).round(2).to_string())
    else:U=pd.DataFrame()
    TAB.mkdir(parents=True,exist_ok=True);R.to_csv(TAB/'option_v5_signal_trades.csv',index=False);U.to_csv(TAB/'option_v5_signal_summary.csv',index=False);pd.DataFrame(dict(day=odays,keep=keep.to_numpy(),ffa_rank=rank.to_numpy())).to_csv(TAB/'option_v5_signal_days.csv',index=False)

if __name__=='__main__':main()
