"""Pilot with real executable 0DTE quotes; see docs/PROPOSAL_0dte_breakout_overlay.md.
This is a feasibility/payoff-shape study (32 days), not an adoption backtest.
"""
from __future__ import annotations
import glob,json,os,sys
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent))
from etft.intraday.bars import load_bars
ROOT=Path(os.environ.get("HF_DATA","/projects/sandbox/data_hf"))/"optrec"; TAB=HERE.parent/"outputs"/"tables"; RISK=500.; COMM=.65
CHECK=[f"{h:02d}:{m:02d}" for h in range(10,16) for m in (0,30)][:-1]
TARGETS={"ITM70":.70,"ATM50":.50,"OTM30":.30}


def read_day(path):
    use=["t","code","bid","ask","bidv","askv","last","vol","iv","delta"]
    d=pd.read_csv(path,compression="gzip",usecols=use);d["ts"]=pd.to_datetime(d.t,unit="ms",utc=True).dt.tz_convert("America/New_York")
    return d


def minute_path(u,close_hm):
    u=u.sort_values("ts").drop_duplicates("ts",keep="last");u["mid"]=(u.bid+u.ask)/2
    day=u.ts.iloc[0].date(); idx=pd.date_range(f"{day} 09:31",f"{day} {close_hm}",freq="1min",tz="America/New_York")
    s=u.set_index("ts").mid.resample("1min").last();s.index=s.index+pd.Timedelta(minutes=1);s=s.reindex(idx).ffill();return s


def first_signal(path,profile,ref,close_hm):
    u=path[path.code=="US.QQQ"].copy();u=u[(u.bid>0)&(u.ask>u.bid)]
    if len(u)<20:return None,None,None
    m=minute_path(u,close_hm); day=m.index[0].date(); op=float(m.iloc[0]); hi=max(op,ref);lo=min(op,ref)
    for hm in CHECK:
        t=pd.Timestamp(f"{day} {hm}",tz="America/New_York")
        if t>m.index[-1] or t not in m.index:continue
        k=int((t-pd.Timestamp(f"{day} 09:31",tz="America/New_York")).total_seconds()/60)
        k=np.clip(k,0,len(profile)-1);px=float(m.loc[t])
        if px>hi*(1+profile[k]):return t,1,m
        if px<lo*(1-profile[k]):return t,-1,m
    return None,None,m


def contracts(chain):
    x=pd.DataFrame(chain["contracts"]);x=x[(x.group=="d0")&(x.underlying=="QQQ")]
    return x.set_index("code")[["strike","cp"]]


def snapshot(d,t,cm):
    x=d[(d.ts>=t)&(d.ts<=t+pd.Timedelta(seconds=30))&d.code.isin(cm.index)].copy()
    if not len(x):return x
    x=x.sort_values("ts").drop_duplicates("code",keep="first").join(cm,on="code")
    return x


def choose(x,side,target,spot):
    cp="C" if side>0 else "P";x=x[(x.cp==cp)&(x.bid>0)&(x.ask>x.bid)].copy();x["rel_spread"]=(x.ask-x.bid)/((x.ask+x.bid)/2)
    x=x[x.rel_spread<=.25]
    if not len(x):return None
    ad=x.delta.abs();valid=(ad>=.05)&(ad<=.95)
    if valid.any():
        x=x[valid].copy();x["dist"]=(x.delta.abs()-target).abs();method="delta"
    else:
        shift={.7:-.005 if side>0 else .005,.5:0,.3:.005 if side>0 else -.005}[target]
        want=spot*(1+shift);x["dist"]=(x.strike-want).abs();method="moneyness"
    r=x.sort_values(["dist","rel_spread"]).iloc[0].copy();r["method"]=method;return r


def exit_quote(d,code,t):
    x=d[(d.code==code)&(d.ts<=t)&(d.ts>=t-pd.Timedelta(minutes=2))&(d.ask>0)&(d.ask>=d.bid)].sort_values("ts")
    return None if not len(x) else x.iloc[-1]


def trade_pnl(ent,ex,frac):
    em=(ent.bid+ent.ask)/2;xm=(ex.bid+ex.ask)/2
    buy=em+frac*(ent.ask-em);sell=xm-frac*(xm-ex.bid)
    n=int(RISK//(100*buy+2*COMM))
    if n<1:return np.nan,0,buy,sell
    return n*100*(sell-buy)-2*COMM*n,n,buy,sell


def main():
    b=load_bars("QQQ"); hist=(b.c.div(b.day_open,axis=0)-1).abs(); profile=hist.iloc[-14:].mean().to_numpy()
    daily_ret=(b.day_close/b.prev_close_adj-1);sd14=float(daily_ret.iloc[-14:].std());prev_close=float(b.day_close.iloc[-1])
    rows=[];hurdles=[];quality=[]
    files=sorted(glob.glob(str(ROOT/"*"/"quotes_d0.csv.gz")))
    for f in files:
        dd=Path(f).parent;chain=json.loads((dd/"chains.json").read_text());day=pd.Timestamp(chain["date"]);close_hm="13:00" if chain.get("day_type")=="HALF" else "16:00"
        d=read_day(f);ref=float(chain["reference_prices"]["QQQ"]);sig_t,side,m=first_signal(d,profile,ref,close_hm)
        valid=((d.bid>0)&(d.ask>d.bid));quality.append(dict(day=day,n=len(d),valid=valid.mean(),first=d.ts.min(),last=d.ts.max()))
        if m is not None:
            # update PIT profile only after this day's decision/result; recorded days are sparse but never future
            arr=np.full(390,np.nan);z=np.abs(m.to_numpy()/m.iloc[0]-1);arr[:len(z)]=z
            old=np.vstack([hist.iloc[-13:].to_numpy(),arr]);profile=np.nanmean(old,axis=0)
        if sig_t is None:prev_close=float(m.iloc[-1]) if m is not None else prev_close;continue
        cm=contracts(chain);spot=float(m.asof(sig_t));snap=snapshot(d,sig_t,cm);exit_t=pd.Timestamp(f"{day.date()} {'12:50' if close_hm=='13:00' else '15:30'}",tz="America/New_York")
        # stop/no-stop mechanism from underlying path
        path=m[(m.index>=sig_t)&(m.index<=exit_t)];signed=side*(path/spot-1);mae=float(-signed.min());final=float(signed.iloc[-1]);stop=mae>.5*sd14
        # ATM straddle hurdle (entry ask relative to spot)
        vv=snap[(snap.bid>0)&(snap.ask>snap.bid)].copy();vv["dist"]=(vv.strike-spot).abs();ks=vv.groupby("cp").apply(lambda x:x.sort_values("dist").iloc[0],include_groups=False) if len(vv) else pd.DataFrame()
        if len(ks)==2:hurdles.append(dict(day=day,signal=sig_t,side=side,ask_move=float(ks.ask.sum()/spot),realized_abs=abs(float(path.iloc[-1]/spot-1))))
        for nm,target in TARGETS.items():
            ent=choose(snap,side,target,spot)
            if ent is None:continue
            ex=exit_quote(d,ent.code,exit_t)
            if ex is None:continue
            base=dict(day=day,signal=sig_t,side=side,structure=nm,code=ent.code,strike=ent.strike,delta=ent.delta,method=ent.method,
                      spot=spot,entry_bid=ent.bid,entry_ask=ent.ask,entry_spread=(ent.ask-ent.bid)/((ent.ask+ent.bid)/2),exit_bid=ex.bid,exit_ask=ex.ask,
                      underlying_final=final,mae=mae,tail_stop=stop,stop_then_right=bool(stop and final>0))
            for frac in (1.,.6,.4):
                pnl,n,buy,sell=trade_pnl(ent,ex,frac);rows.append({**base,"spread_frac":frac,"pnl":pnl,"n_contracts":n,"buy":buy,"sell":sell,"ret_budget":pnl/RISK if np.isfinite(pnl) else np.nan})
        prev_close=float(m.iloc[-1]);sd14=float(pd.Series(np.r_[daily_ret.iloc[-13:].to_numpy(),m.iloc[-1]/ref-1]).std())
    R=pd.DataFrame(rows);H=pd.DataFrame(hurdles);Q=pd.DataFrame(quality)
    print(f"optrec days={len(files)}, signal days={R.day.nunique() if len(R) else 0}")
    print("\n== quote quality ==");print(Q.assign(valid=Q.valid*100).describe(include="all").to_string())
    if len(R):
        A=R[R.spread_frac==1].groupby("structure").agg(trades=("pnl","count"),mean_pnl=("pnl","mean"),median_pnl=("pnl","median"),win=("pnl",lambda x:(x>0).mean()),total=("pnl","sum"),mean_return=("ret_budget","mean"),worst=("pnl","min"),spread=("entry_spread","median"),stop_then_right=("stop_then_right","sum"))
        print("\n== ask entry -> bid exit, $500 risk ==");print(A.round(3).to_string())
        B=R.groupby(["structure","spread_frac"]).agg(n=("pnl","count"),mean=("pnl","mean"),total=("pnl","sum"),win=("pnl",lambda x:(x>0).mean())).reset_index();print("\n== spread sensitivity ==");print(B.round(3).to_string(index=False))
        # concentration
        for nm,g in R[R.spread_frac==1].groupby("structure"):
            pos=g[g.pnl>0].pnl.sum();top=g.nlargest(max(1,int(np.ceil(.05*len(g)))),"pnl").pnl.sum();print(nm,"top5%/positive profit",top/pos if pos>0 else np.nan,"skew",g.pnl.skew())
    if len(H):
        H["edge"]=H.realized_abs-H.ask_move;print("\n== ATM straddle ask hurdle ==");print(H[["ask_move","realized_abs","edge"]].describe().round(5).to_string());print("beat ask hurdle",(H.edge>0).mean())
    TAB.mkdir(parents=True,exist_ok=True);R.to_csv(TAB/"option_0dte_breakout_trades.csv",index=False);H.to_csv(TAB/"option_0dte_breakout_hurdle.csv",index=False);Q.to_csv(TAB/"option_0dte_quote_quality.csv",index=False)

if __name__=="__main__":main()
