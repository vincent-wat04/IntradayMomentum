"""Frequency-specific volume/flow-price relationship and clock phase locking.
See docs/PROPOSAL_spectral_phase_timing.md. Long history uses sign(return)*volume proxy;
true aggressor-flow tick confirmation remains mechanism-only because of short sample.
"""
from __future__ import annotations
import os,sys
from pathlib import Path
import numpy as np,pandas as pd,statsmodels.api as sm
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent))
from etft.intraday.bars import load_bars
from quantkit.stats.spectral_volume import rolling_season
TAB=HERE.parent/'outputs'/'tables';PERS=(5,10,15,30,60)

def coef(x,P):
    t=np.arange(x.shape[1]);e=np.exp(-2j*np.pi*t/P);return np.nansum(x*e[None,:],axis=1)/np.sqrt(x.shape[1])

def stats_for(z,days):
    z=z[np.isfinite(z)];lock=abs(np.mean(np.exp(1j*np.angle(z))));ang=np.angle(np.mean(z));return lock,ang

def main():
    b=load_bars('QQQ');days=b.days;V=np.nan_to_num(b.v.to_numpy(),nan=0.);S=rolling_season(V,20,10);eps=np.nanmedian(S,axis=1)*.01;eps=np.where(np.isfinite(eps),np.maximum(eps,1),1)
    vr=np.log((V+eps[:,None])/(S+eps[:,None]));vr[~np.isfinite(vr)]=np.nan
    c=b.c.to_numpy();op=b.day_open.to_numpy();r=np.diff(np.log(np.column_stack([op,c])),axis=1);rel=V/np.where(S>0,S,np.nan);q=np.sign(r)*rel
    # winsorize signed-flow proxy cross-sectionally
    q=np.clip(q,-5,5);rows=[];ZV={};ZQ={};ZR={}
    for P in PERS:
        zv,zq,zr=coef(vr,P),coef(q,P),coef(r,P);ZV[P]=zv;ZQ[P]=zq;ZR[P]=zr
        for label,mask in [('all',days.year>=2019),('dev',days.year<=2022),('test',days.year>=2023)]:
            ok=mask&np.isfinite(zv)&np.isfinite(zq)&np.isfinite(zr);a=zv[ok];qq=zq[ok];rr=zr[ok];lock=abs(np.mean(np.exp(1j*np.angle(a))));mean_z=np.mean(a);peak=(-np.angle(mean_z)*P/(2*np.pi))%P
            cross=np.mean(qq*np.conj(rr));coh=abs(cross)**2/(np.mean(abs(qq)**2)*np.mean(abs(rr)**2))
            rows.append(dict(period=P,sample=label,n=ok.sum(),volume_lock=lock,volume_peak_offset=peak,volume_power=np.mean(abs(a)**2),flow_return_coherence=coh,flow_return_phase=np.angle(cross)))
    A=pd.DataFrame(rows);print('== phase locking/coherence ==');print(A.round(4).to_string(index=False))
    # Does past-estimated volume phase modulate the price response to signed flow?
    reg=[];tt=np.arange(29,360)
    for P in PERS:
        z=ZV[P];zr=pd.Series(z.real,index=days).rolling(60,min_periods=30).mean().shift(1).to_numpy();zi=pd.Series(z.imag,index=days).rolling(60,min_periods=30).mean().shift(1).to_numpy();zpast=zr+1j*zi
        obs=[]
        for i,d in enumerate(days):
            if not np.isfinite(zpast[i]):continue
            phi=2*np.pi*tt/P+np.angle(zpast[i]);future=np.array([np.nansum(r[i,m+1:m+31]) for m in tt]);slot=tt//30
            obs.append(pd.DataFrame(dict(day=i,date=d,y=future,q=q[i,tt],r0=r[i,tt],vr=vr[i,tt],cos=np.cos(phi),sin=np.sin(phi),slot=slot)))
        D=pd.concat(obs,ignore_index=True);D['qc']=D.q*D.cos;D['qs']=D.q*D.sin
        for label,g in [('dev',D[D.date.dt.year<=2022]),('test',D[D.date.dt.year>=2023]),('all',D)]:
            dum=pd.get_dummies(g.slot,prefix='s',drop_first=True,dtype=float);X=pd.concat([g[['q','qc','qs','r0','vr']].reset_index(drop=True),dum.reset_index(drop=True)],axis=1);ok=np.isfinite(X).all(1)&np.isfinite(g.y.to_numpy());fit=sm.OLS(g.y.to_numpy()[ok],sm.add_constant(X.loc[ok])).fit(cov_type='cluster',cov_kwds={'groups':g.day.to_numpy()[ok]})
            Rm=np.zeros((2,len(fit.params)));names=list(fit.params.index);Rm[0,names.index('qc')]=1;Rm[1,names.index('qs')]=1;wald=fit.wald_test(Rm,scalar=True)
            reg.append(dict(period=P,sample=label,n=int(ok.sum()),q_beta=fit.params['q']*1e4,q_t=fit.tvalues['q'],interaction_amp=np.hypot(fit.params['qc'],fit.params['qs'])*1e4,joint_p=float(wald.pvalue),qc=fit.params['qc']*1e4,qs=fit.params['qs']*1e4))
    B=pd.DataFrame(reg);print('\n== phase modulation of next-30m return per signed-volume proxy ==');print(B.round(4).to_string(index=False));TAB.mkdir(parents=True,exist_ok=True);A.to_csv(TAB/'spectral_price_phase.csv',index=False);B.to_csv(TAB/'spectral_price_response.csv',index=False)
if __name__=='__main__':main()
