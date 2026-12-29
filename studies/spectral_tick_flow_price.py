"""Mechanism-only true aggressor-flow/price spectral analysis on mdrec QQQ ticks.
Short sample: summarize daily estimates; do not treat ticks as independent observations.
"""
from __future__ import annotations
import glob,gzip,os,zlib
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(os.environ.get('HF_DATA','/projects/sandbox/data_hf'))/'mdrec';TAB=Path(__file__).resolve().parent.parent/'outputs'/'tables';PERS=(60,180,300)

def read_day(p):
 frames=[];use=['time','price','volume','direction','sequence']
 for f in glob.glob(str(p/'US.QQQ_ticker_*.csv.gz')):
  try:frames.append(pd.read_csv(f,compression='gzip',usecols=use,on_bad_lines='skip'))
  except (EOFError,zlib.error,OSError,ValueError):pass
 if not frames:return pd.DataFrame()
 x=pd.concat(frames,ignore_index=True).drop_duplicates('sequence');x['ts']=pd.to_datetime(x.time,errors='coerce');x['price']=pd.to_numeric(x.price,errors='coerce');x['volume']=pd.to_numeric(x.volume,errors='coerce');x=x.dropna(subset=['ts','price','volume']);t=x.ts.dt.time;return x[(t>=pd.Timestamp('09:30').time())&(t<pd.Timestamp('16:00').time())]

def main():
 spec=[];daily=[]
 for p in sorted(ROOT.iterdir()):
  if not p.is_dir():continue
  g=read_day(p)
  if not len(g) or g.ts.min().time()>pd.Timestamp('09:35').time() or g.ts.max().time()<pd.Timestamp('15:55').time():continue
  d=g.ts.dt.normalize().mode().iloc[0];sec=((g.ts-d).dt.total_seconds()-(9*3600+30*60)).astype(int).clip(0,23399);g=g.assign(bin=(sec//5).astype(int),q=np.where(g.direction=='BUY',g.volume,np.where(g.direction=='SELL',-g.volume,0)))
  z=g.groupby('bin').agg(q=('q','sum'),v=('volume','sum'),px=('price','last')).reindex(range(4680));z.px=z.px.ffill().bfill();z[['q','v']]=z[['q','v']].fillna(0);r=np.diff(np.log(z.px.to_numpy()),prepend=np.log(z.px.iloc[0]));q=z.q.to_numpy()/max(z.v.median(),1);t=np.arange(len(z));print(p.name,len(g),flush=True)
  for P in PERS:
   e=np.exp(-2j*np.pi*t/(P/5));zq=np.sum(q*e)/np.sqrt(len(q));zr=np.sum(r*e)/np.sqrt(len(r));spec.append(dict(day=d,period=P,zq_re=zq.real,zq_im=zq.imag,zr_re=zr.real,zr_im=zr.imag))
   h=12;y=np.array([r[i+1:i+1+h].sum() for i in range(len(r)-h)]);tt=t[:-h];qq=q[:-h];X=np.column_stack([np.ones(len(y)),qq,qq*np.cos(2*np.pi*tt/(P/5)),qq*np.sin(2*np.pi*tt/(P/5)),r[:-h],np.sin(2*np.pi*tt/4680),np.cos(2*np.pi*tt/4680)]);b=np.linalg.lstsq(X,y,rcond=None)[0];daily.append(dict(day=d,period=P,q_beta=b[1],qc=b[2],qs=b[3],interaction_amp=np.hypot(b[2],b[3])))
 S=pd.DataFrame(spec);D=pd.DataFrame(daily);rows=[]
 for P,g in S.groupby('period'):
  zq=g.zq_re.to_numpy()+1j*g.zq_im.to_numpy();zr=g.zr_re.to_numpy()+1j*g.zr_im.to_numpy();cross=np.mean(zq*np.conj(zr));coh=abs(cross)**2/(np.mean(abs(zq)**2)*np.mean(abs(zr)**2));h=D[D.period==P];rows.append(dict(period_s=P,days=len(g),coherence=coh,phase=np.angle(cross),q_beta_median=h.q_beta.median()*1e4,q_beta_positive=(h.q_beta>0).mean(),interaction_amp_median=h.interaction_amp.median()*1e4))
 R=pd.DataFrame(rows);print(R.round(4).to_string(index=False));TAB.mkdir(parents=True,exist_ok=True);R.to_csv(TAB/'spectral_tick_flow_price.csv',index=False);D.to_csv(TAB/'spectral_tick_flow_price_daily.csv',index=False)
if __name__=='__main__':main()
