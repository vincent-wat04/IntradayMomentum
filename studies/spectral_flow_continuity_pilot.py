"""Mechanism pilot: true signed-flow spectral continuation at v5 entry events.
See docs/PROPOSAL_spectral_directional_continuity.md. Not an entry rule or P&L backtest.
"""
from __future__ import annotations
import glob,gzip,os,sys,zlib
from pathlib import Path
import numpy as np,pandas as pd,statsmodels.api as sm
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent))
import option_v5_signal_study as OV,r2_rules_study as RR,r3_study as R3,sleeve_anatomy as SA
from event_calendar import FOMC_DECISION
ROOT=Path(os.environ.get('HF_DATA','/projects/sandbox/data_hf'))/'mdrec';TAB=HERE.parent/'outputs'/'tables';PERS=(60,180,300)


def ticks(day):
    F=[];use=['time','price','volume','direction','sequence']
    for f in glob.glob(str(ROOT/day/'US.QQQ_ticker_*.csv.gz')):
        try:F.append(pd.read_csv(f,compression='gzip',usecols=use,on_bad_lines='skip'))
        except (EOFError,zlib.error,OSError,ValueError):pass
    if not F:return None
    x=pd.concat(F,ignore_index=True).drop_duplicates('sequence');x['ts']=pd.to_datetime(x['time'],errors='coerce');x['price']=pd.to_numeric(x['price'],errors='coerce');x['volume']=pd.to_numeric(x['volume'],errors='coerce');x=x.dropna(subset=['ts','price','volume']);t=x['ts'].dt.time;x=x[(t>=pd.Timestamp('09:30').time())&(t<pd.Timestamp('16:00').time())]
    if not len(x) or x.ts.min().time()>pd.Timestamp('09:35').time() or x.ts.max().time()<pd.Timestamp('15:55').time():return None
    d=pd.Timestamp(day);sec=((x.ts-d).dt.total_seconds()-(9*3600+30*60)).astype(int).clip(0,23399);x=x.assign(bin=(sec//5).astype(int),q=np.where(x.direction=='BUY',x.volume,np.where(x.direction=='SELL',-x.volume,0)))
    z=x.groupby('bin').agg(q=('q','sum'),v=('volume','sum'),px=('price','last')).reindex(range(4680));z[['q','v']]=z[['q','v']].fillna(0);z.px=z.px.ffill().bfill();return z


def entries():
    b,meta,odays=OV.build_augmented();keep,_=OV.ffa_keep(odays);skip=set(odays[keep.to_numpy()==0]);_,s3,_=RR.band_multipliers(b);fm=set(pd.DatetimeIndex(FOMC_DECISION));rows=[]
    kw=dict(sizing='voltarget',max_lev=4.0,reentry='hold',half_spread=.005,commission=.0045,entry_mult=s3,**SA.BASE)
    for off in range(30):
        _,F=R3.SIM_E(b,checks=SA.chk(off),skip_days=skip,**kw)
        if len(F):
            q=F[F.kind.astype(str).str.startswith('ENTRY')].copy();q['phase']=off;rows.append(q)
        nonf=[d for d in b.days if d not in fm];_,F=R3.SIM_E(b,checks=[t for t in SA.chk(off) if t>='14:30'],skip_days=set(nonf)|skip,**kw)
        if len(F):
            q=F[F.kind.astype(str).str.startswith('ENTRY')].copy();q['phase']=off;rows.append(q)
    E=pd.concat(rows,ignore_index=True);E['day']=pd.to_datetime(E.day);E=E[E.day.isin(odays)].copy();E['side']=np.where(E.kind=='ENTRY_LONG',1,-1);E['entry_ts']=pd.to_datetime(E.day.astype(str)+' '+E.clock)+pd.Timedelta(minutes=1);return E


def score(z,ts,side):
    d=pd.Timestamp(ts.date());idx=int(((ts.tz_localize(None)-pd.Timestamp(f'{d.date()} 09:30')).total_seconds())//5)
    if idx<120 or idx+360>=len(z):return None
    q=z.q.to_numpy();a=q[idx-120:idx].astype(float);scale=np.std(a)+1e-9;t=np.arange(len(a));ad=a-np.polyval(np.polyfit(t,a,1),t);power=np.abs(np.fft.rfft(ad))**2;tot=power[1:].sum()
    best=None
    for P in PERS:
        pb=P//5;X=np.column_stack([np.ones(len(t)),t,np.sin(2*np.pi*t/pb),np.cos(2*np.pi*t/pb)]);be=np.linalg.lstsq(X,a,rcond=None)[0];tf=np.arange(len(a),len(a)+12);pred=np.column_stack([np.ones(len(tf)),tf,np.sin(2*np.pi*tf/pb),np.cos(2*np.pi*tf/pb)])@be;k=round(len(a)/pb);pw=power[k] if k<len(power) else 0
        val=pw/max(tot,1e-9)
        if best is None or val>best[0]:best=(val,P,side*np.mean(pred)/scale)
    imb=side*np.sum(q[idx-60:idx])/max(np.sum(np.abs(q[idx-60:idx])),1);conc,P,fc=best;px=z.px.to_numpy();p0=px[idx]
    ret=lambda h:side*np.log(px[idx+h]/p0) if p0>0 and px[idx+h]>0 else np.nan
    return dict(imb5=imb,spec_conc=conc,dominant_period=P,flow_fcst60=fc,continuity=imb*conc*fc,r1m=ret(12),r5m=ret(60),r30m=ret(360))


def main():
    E=entries();cache={};rows=[]
    for r in E.itertuples(index=False):
        ds=str(r.day.date());
        if ds not in cache:cache[ds]=ticks(ds)
        z=cache[ds]
        if z is None:continue
        q=score(z,pd.Timestamp(r.entry_ts),int(r.side))
        if q is not None:rows.append(dict(day=r.day,phase=r.phase,clock=r.clock,side=r.side,**q))
    R=pd.DataFrame(rows);print('entries',len(R),'days',R.day.nunique())
    if len(R):
        print(R[['imb5','spec_conc','flow_fcst60','continuity','r1m','r5m','r30m']].describe().round(4).to_string())
        out=[]
        for y in ('r1m','r5m','r30m'):
            X=R[['imb5','spec_conc','flow_fcst60','continuity']].copy();X['slot']=(pd.to_datetime(R.clock).dt.hour*60+pd.to_datetime(R.clock).dt.minute-600)//30
            dum=pd.get_dummies(X.pop('slot'),prefix='slot',drop_first=True,dtype=float);X=pd.concat([X,dum],axis=1);ok=np.isfinite(X).all(axis=1)&np.isfinite(R[y]);fit=sm.OLS(R.loc[ok,y],sm.add_constant(X.loc[ok])).fit(cov_type='cluster',cov_kwds={'groups':R.loc[ok,'day']});out.append(dict(target=y,n=int(ok.sum()),days=int(R.loc[ok,'day'].nunique()),cont_beta_bp=fit.params['continuity']*1e4,cont_t=fit.tvalues['continuity'],cont_p=fit.pvalues['continuity'],imb_beta_bp=fit.params['imb5']*1e4,fcst_beta_bp=fit.params['flow_fcst60']*1e4))
        O=pd.DataFrame(out);print('\nclustered conditional regression (includes 30m time-slot fixed effects):');print(O.round(4).to_string(index=False))
        # Day is the independent unit: compute within-day median high-minus-low continuity return spread and daily slopes.
        dr=[]
        for d,g in R.groupby('day'):
            if len(g)<8:continue
            med=g.continuity.median();hi=g[g.continuity>=med].r30m.mean();lo=g[g.continuity<med].r30m.mean();
            z=(g.continuity-g.continuity.mean())/(g.continuity.std()+1e-9);beta=np.linalg.lstsq(np.column_stack([np.ones(len(g)),z]),g.r30m,rcond=None)[0][1]
            dr.append(dict(day=d,n=len(g),hi_lo_bp=(hi-lo)*1e4,slope_bp=beta*1e4))
        D=pd.DataFrame(dr);from scipy.stats import binomtest,ttest_1samp
        print('\nday-level high-minus-low continuity (r30):',D.hi_lo_bp.describe().round(3).to_dict(),'positive_days',int((D.hi_lo_bp>0).sum()),'/',len(D),'sign_p',binomtest(int((D.hi_lo_bp>0).sum()),len(D),.5).pvalue,'t_p',ttest_1samp(D.hi_lo_bp,0).pvalue)
        # Leave-one-day-out sensitivity of the primary r30 coefficient.
        loo=[]
        for d in R.day.unique():
            g=R[R.day!=d];X=g[['imb5','spec_conc','flow_fcst60','continuity']].copy();X['slot']=(pd.to_datetime(g.clock).dt.hour*60+pd.to_datetime(g.clock).dt.minute-600)//30;X=pd.concat([X.drop(columns='slot'),pd.get_dummies(X.slot,prefix='slot',drop_first=True,dtype=float)],axis=1);fit=sm.OLS(g.r30m,sm.add_constant(X)).fit();loo.append(fit.params['continuity']*1e4)
        print('r30 continuity LOO beta bp range',round(min(loo),2),round(max(loo),2))
        D.to_csv(TAB/'spectral_flow_continuity_day.csv',index=False)
    else:O=pd.DataFrame()
    TAB.mkdir(parents=True,exist_ok=True);R.to_csv(TAB/'spectral_flow_continuity_events.csv',index=False);O.to_csv(TAB/'spectral_flow_continuity_summary.csv',index=False)
if __name__=='__main__':main()
