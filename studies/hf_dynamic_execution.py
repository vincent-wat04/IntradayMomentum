"""Dynamic child-order replay on recorded TQQQ books; docs/PROPOSAL_dynamic_execution.md."""
from __future__ import annotations
import glob,gzip,os,sys,zlib
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(os.environ.get("HF_DATA","/projects/sandbox/data_hf"))/"mdrec";TAB=Path(__file__).resolve().parent.parent/"outputs"/"tables"
TIMES=["10:00","10:30","12:00","14:00","15:40"];SIZES=[5000,10000,20000]
SCHED={"one_shot":None,"2k_10s":(2000,10),"1k_10s":(1000,10),"2k_20s":(2000,20)}


def read_day(d):
    use=["t_bid"]+[f"{x}{i}" for x in ("bp","bs","ap","as") for i in range(1,11)];frames=[]
    for f in glob.glob(str(ROOT/d/"US.TQQQ_book_*.csv.gz")):
        try:frames.append(pd.read_csv(f,compression="gzip",usecols=use,on_bad_lines="skip"))
        except (EOFError,zlib.error,OSError,ValueError):continue
    if not frames:return pd.DataFrame()
    x=pd.concat(frames,ignore_index=True);x["ts"]=pd.to_datetime(x.t_bid,errors="coerce")
    for c in use[1:]:x[c]=pd.to_numeric(x[c],errors="coerce")
    x=x.dropna(subset=["ts","bp1","ap1"]);x=x[x.ap1>x.bp1].sort_values("ts").drop_duplicates(["ts","bp1","ap1","bs1","as1"])
    t=x.ts.dt.time;return x[(t>=pd.Timestamp("09:30").time())&(t<pd.Timestamp("16:00").time())]


def at_or_after(x,t):
    a=x.ts.to_numpy();i=np.searchsorted(a,np.datetime64(t));return None if i>=len(x) else x.iloc[i]


def walk(row,side,q):
    p=np.array([row[f"ap{i}"] if side==1 else row[f"bp{i}"] for i in range(1,11)],float)
    s=np.nan_to_num(np.array([row[f"as{i}"] if side==1 else row[f"bs{i}"] for i in range(1,11)],float),nan=0.)
    ok=np.isfinite(p)&(s>0);p,s=p[ok],s[ok]
    if not len(p):return 0.,0.
    take=np.minimum(s,np.maximum(q-np.r_[0,np.cumsum(s[:-1])],0));return float(np.sum(take*p)),float(np.sum(take))


def execute(x,t,side,Q,spec):
    first=at_or_after(x,t)
    if first is None:return np.nan,0,np.nan
    mid=(first.bp1+first.ap1)/2
    if spec is None:
        notional,filled=walk(first,side,Q)
    else:
        child,step=spec;notional=filled=0.;deadline=t+pd.Timedelta(seconds=120);j=0
        while filled<Q and t+pd.Timedelta(seconds=j*step)<deadline:
            row=at_or_after(x,t+pd.Timedelta(seconds=j*step));
            if row is None:break
            q=min(child,Q-filled);n,f=walk(row,side,q);notional+=n;filled+=f;j+=1
        if filled<Q:
            row=at_or_after(x,deadline)
            if row is not None:
                n,f=walk(row,side,Q-filled);notional+=n;filled+=f
    avg=notional/filled if filled>0 else np.nan;shortfall=side*(avg-mid) if np.isfinite(avg) else np.nan
    return shortfall,filled/Q,avg


def boot_day(diff,day,nb=3000,seed=0):
    z=pd.DataFrame({"x":diff,"d":day}).dropna().groupby("d").x.mean().to_numpy();rng=np.random.default_rng(seed);b=np.array([rng.choice(z,len(z),replace=True).mean() for _ in range(nb)])
    return z.mean(),*np.percentile(b,[2.5,97.5])


def main():
    rows=[]
    for p in sorted(ROOT.iterdir()):
        if not p.is_dir():continue
        x=read_day(p.name)
        if len(x)<5000 or x.ts.min().time()>pd.Timestamp("09:35").time() or x.ts.max().time()<pd.Timestamp("15:55").time():continue
        print(p.name,len(x),flush=True)
        for hm in TIMES:
            t=pd.Timestamp(f"{p.name} {hm}:00")
            for Q in SIZES:
                for side in (-1,1):
                    for nm,spec in SCHED.items():
                        slip,fill,avg=execute(x,t,side,Q,spec);rows.append(dict(day=p.name,T=hm,Q=Q,side=side,schedule=nm,shortfall=slip,fill=fill,avg=avg))
    R=pd.DataFrame(rows);P=R.groupby(["Q","schedule"]).agg(n=("shortfall","count"),mean=("shortfall","mean"),median=("shortfall","median"),p95=("shortfall",lambda x:x.quantile(.95)),min_fill=("fill","min"),full=("fill",lambda x:(x>=.999).mean())).reset_index()
    print("\n== implementation shortfall $/share ==");print(P.round(5).to_string(index=False))
    W=R.pivot(index=["day","T","Q","side"],columns="schedule",values="shortfall")
    out=[]
    for Q in SIZES:
        z=W.loc[pd.IndexSlice[:,:,Q,:],:]
        for nm in SCHED:
            if nm=="one_shot":continue
            d=z[nm]-z.one_shot;m,lo,hi=boot_day(d.to_numpy(),d.index.get_level_values("day"));out.append(dict(Q=Q,schedule=nm,delta=m,lo=lo,hi=hi,n=len(d)))
    O=pd.DataFrame(out);print("\n== paired delta vs one-shot (negative=better) ==");print(O.round(6).to_string(index=False))
    DER=Path(os.environ.get('HF_DATA','/projects/sandbox/data_hf'))/'derived';DER.mkdir(parents=True,exist_ok=True)
    R.to_csv(DER/"hf_dynamic_execution_rows.csv",index=False);P.to_csv(TAB/"hf_dynamic_execution_summary.csv",index=False);O.to_csv(TAB/"hf_dynamic_execution_paired.csv",index=False)

if __name__=="__main__":main()
