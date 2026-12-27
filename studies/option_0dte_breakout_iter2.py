"""Post-hoc mechanism iteration after the primary 0DTE pilot was negative.
Tests whether the failure came from using too many raw paper-band signals:
- reconstruct current v4 s3 (RV surprise / volume surprise) from optrec underlying snapshots,
- enforce Monday exclusion and FOMC >=14:30,
- test the pre-described 30-minute no-displacement time exit.
Small-sample mechanism diagnostic only; cannot override the registered primary result.
"""
from __future__ import annotations
import glob,json,os,sys
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent))
import option_0dte_breakout_study as O
from etft.intraday.bars import load_bars
from event_calendar import FOMC_DECISION
ROOT=Path(os.environ.get("HF_DATA","/projects/sandbox/data_hf"))/"optrec";TAB=HERE.parent/"outputs"/"tables"


def paths(d,close_hm):
    u=d[d.code=="US.QQQ"].copy();u=u[(u.bid>0)&(u.ask>u.bid)].sort_values("ts");u["mid"]=(u.bid+u.ask)/2
    day=u.ts.iloc[0].date();idx=pd.date_range(f"{day} 09:31",f"{day} {close_hm}",freq="1min",tz="America/New_York")
    p=u.set_index("ts").mid.resample("1min").last();p.index+=pd.Timedelta(minutes=1);p=p.reindex(idx).ffill()
    cv=u.set_index("ts").vol.resample("1min").last();cv.index+=pd.Timedelta(minutes=1);cv=cv.reindex(idx).ffill()
    # pre-open stale volume can appear once; RTH sequence is monotonic after reset
    cv=cv.where(cv>=0).cummax();return p,cv


def signal(p,cv,ref,prof,Srv,Sv,mode,fomc):
    day=p.index[0].date();op=float(p.iloc[0]);hi=max(op,ref);lo=min(op,ref);checks=[x for x in O.CHECK if (not fomc or x>="14:30")]
    lr=np.diff(np.log(np.r_[op,p.to_numpy()]));crv=np.cumsum(lr**2)
    for hm in checks:
        t=pd.Timestamp(f"{day} {hm}",tz="America/New_York")
        if t not in p.index:continue
        k=p.index.get_loc(t);mult=1.
        if mode=="v4s3" and k<len(Srv) and Srv[k]>0 and Sv[k]>0 and cv.iloc[k]>0:
            rvr=crv[k]/Srv[k];vr=cv.iloc[k]/Sv[k];mult=float(np.clip(np.sqrt(rvr/max(vr,1e-12)),1,2))
        px=float(p.iloc[k]);
        if px>hi*(1+prof[k]*mult):return t,1,mult
        if px<lo*(1-prof[k]*mult):return t,-1,mult
    return None,None,np.nan


def main():
    b=load_bars("QQQ");moves=(b.c.div(b.day_open,axis=0)-1).abs().to_numpy();V=b.v.fillna(0).to_numpy();
    price_hist=list(moves[-20:]);rv_hist=[]
    for i in range(len(b.days)-20,len(b.days)):
        op=b.day_open.iloc[i];lr=np.diff(np.log(np.r_[op,b.c.iloc[i].to_numpy()]));rv_hist.append(np.cumsum(lr**2))
    cv_hist=list(np.cumsum(V[-20:],axis=1));daily=(b.day_close/b.prev_close_adj-1).iloc[-14:].tolist();rows=[];signals=[]
    for f in sorted(glob.glob(str(ROOT/"*"/"quotes_d0.csv.gz"))):
        dd=Path(f).parent;chain=json.loads((dd/"chains.json").read_text());day=pd.Timestamp(chain["date"]);close_hm="13:00" if chain.get("day_type")=="HALF" else "16:00"
        d=O.read_day(f);p,cv=paths(d,close_hm);ref=float(chain["reference_prices"]["QQQ"]);prof=np.nanmean(price_hist[-14:],axis=0);Srv=np.nanmean(rv_hist[-20:],axis=0);Sv=np.nanmean(cv_hist[-20:],axis=0)
        if day.dayofweek!=0:
            for mode in ("paper","v4s3"):
                st,side,mult=signal(p,cv,ref,prof,Srv,Sv,mode,day.normalize() in set(pd.DatetimeIndex(FOMC_DECISION)))
                signals.append(dict(day=day,mode=mode,signal=st,side=side,mult=mult))
                if st is None:continue
                cm=O.contracts(chain);spot=float(p.asof(st));snap=O.snapshot(d,st,cm);close_t=pd.Timestamp(f"{day.date()} {'12:50' if close_hm=='13:00' else '15:30'}",tz="America/New_York")
                path=p[(p.index>=st)&(p.index<=close_t)];vv=snap[(snap.bid>0)&(snap.ask>snap.bid)].copy();vv["dist"]=(vv.strike-spot).abs()
                ks=vv.groupby("cp").apply(lambda x:x.sort_values("dist").iloc[0],include_groups=False) if len(vv) else pd.DataFrame();implied=float(ks.ask.sum()/spot) if len(ks)==2 else np.nan
                check_t=min(st+pd.Timedelta(minutes=30),close_t);no_disp=abs(float(p.asof(check_t)/spot-1))<.3*implied if np.isfinite(implied) else False
                for nm,target in O.TARGETS.items():
                    ent=O.choose(snap,side,target,spot)
                    if ent is None:continue
                    for rule,et in (("close",close_t),("30m_if_no_disp",check_t if no_disp else close_t)):
                        ex=O.exit_quote(d,ent.code,et)
                        if ex is None:continue
                        pnl,n,buy,sell=O.trade_pnl(ent,ex,1.)
                        rows.append(dict(day=day,mode=mode,signal=st,side=side,mult=mult,structure=nm,exit_rule=rule,no_disp=no_disp,pnl=pnl,n_contracts=n,ret_budget=pnl/O.RISK if np.isfinite(pnl) else np.nan))
        # update histories after all decisions
        arrp=np.full(390,np.nan);arrp[:len(p)]=np.abs(p.to_numpy()/p.iloc[0]-1);price_hist.append(arrp)
        lr=np.diff(np.log(np.r_[p.iloc[0],p.to_numpy()]));arrr=np.full(390,np.nan);arrr[:len(lr)]=np.cumsum(lr**2);rv_hist.append(arrr)
        arrv=np.full(390,np.nan);arrv[:len(cv)]=cv.to_numpy();cv_hist.append(arrv);daily.append(float(p.iloc[-1]/ref-1))
    R=pd.DataFrame(rows);S=pd.DataFrame(signals)
    print("signals by mode",S.groupby("mode").signal.count().to_dict())
    if len(R):
        A=R.groupby(["mode","structure","exit_rule"]).agg(n=("pnl","count"),mean=("pnl","mean"),median=("pnl","median"),total=("pnl","sum"),win=("pnl",lambda x:(x>0).mean()),no_disp=("no_disp","sum")).reset_index()
        print(A.round(3).to_string(index=False))
    TAB.mkdir(parents=True,exist_ok=True);R.to_csv(TAB/"option_0dte_breakout_iter2.csv",index=False);S.to_csv(TAB/"option_0dte_signals_iter2.csv",index=False)

if __name__=="__main__":main()
