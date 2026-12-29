"""Exploratory reverse engineering of favorable displacement and large 0DTE winner days.
Generates hypotheses only; no thresholds or trading rule are selected.
"""
from __future__ import annotations
import os,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import pointbiserialr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent))
from etft.intraday.bars import load_bars
TAB=HERE.parent/'outputs'/'tables'
FEATS=['sigma14','ffa_rank','ffa_level','ffa_vs_sigma14','yz14','rvon14','har_rvon','yz_vs_c2c','rvon_vs_c2c','har_vs_c2c','s3_entry','b30_n','r30_n','gap_n','lvix_z','dlvix','rvm_panic','rvm_ratio','dur_rate','k_side','sleeve_mult']
SLOW=['sigma14','ffa_rank','ffa_level','ffa_vs_sigma14','yz14','rvon14','har_rvon','yz_vs_c2c','rvon_vs_c2c','har_vs_c2c','lvix_z','dlvix','rvm_ratio']
FAST=['s3_entry','b30_n','r30_n','gap_n','rvm_panic','dur_rate','k_side']
def main():
 M=pd.read_csv(TAB/'v5_phase0_option_trade_manifest.csv',parse_dates=['day','entry_quote_time']);M=M.sort_values('entry_quote_time').drop_duplicates('day');O=pd.read_csv(TAB/'thetadata_v5_structure_trades_lag0m.csv',parse_dates=['day','entry']);O=O[O.strategy=='OTM30_NOSTOP'].drop_duplicates('day');D=O.merge(M,on=['day','side'],how='inner',suffixes=('_opt','_m'));b=load_bars('QQQ');rows=[]
 for r in D.itertuples(index=False):
  d=pd.Timestamp(r.day)
  if d not in b.days or '15:50' not in b.c.columns:continue
  terminal=float(b.c.loc[d,'15:50']);disp=int(r.side)*np.log(terminal/float(r.entry_price));x=dict(day=d,year=d.year,option_ret=r.ret,option_pnl=r.pnl,dir_disp=disp,abs_disp=abs(np.log(terminal/float(r.entry_price))))
  for f in FEATS:x[f]=getattr(r,f,np.nan)
  rows.append(x)
 X=pd.DataFrame(rows).dropna(subset=['option_ret','dir_disp']);X['big_dir']=X.dir_disp>=X.dir_disp.quantile(.8);X['big_opt']=X.option_pnl>=X.option_pnl.quantile(.8);X['opt_win']=X.option_pnl>0
 out=[]
 for f in FEATS:
  if f not in X or X[f].notna().sum()<50:continue
  z=X[[f,'dir_disp','option_ret','big_dir','big_opt','opt_win']].dropna();sd=z[f].std();
  for target in ('big_dir','big_opt','opt_win'):
   a=z[z[target]][f];c=z[~z[target]][f];out.append(dict(feature=f,target=target,n=len(z),mean_event=a.mean(),mean_other=c.mean(),std_diff=(a.mean()-c.mean())/sd if sd>0 else np.nan,auc=roc_auc_score(z[target],z[f]) if z[target].nunique()>1 else np.nan,spearman_disp=z[f].corr(z.dir_disp,method='spearman'),spearman_option=z[f].corr(z.option_ret,method='spearman')))
 R=pd.DataFrame(out);print('top feature differences for big directional displacement:');print(R[R.target=='big_dir'].sort_values('std_diff',key=lambda x:x.abs(),ascending=False).head(15).round(3).to_string(index=False));print('\ntop feature differences for top option P&L:');print(R[R.target=='big_opt'].sort_values('std_diff',key=lambda x:x.abs(),ascending=False).head(15).round(3).to_string(index=False))
 # Annual expanding logistic classification; labels use each training window's 80th percentile.
 pred=[]
 for target,col in [('big_disp','dir_disp'),('big_option','option_pnl')]:
  for fam,fs in [('slow',SLOW),('fast',FAST),('all',SLOW+FAST)]:
   for y in sorted(X.year.unique()):
    tr=X[X.year<y].dropna(subset=fs);te=X[X.year==y].dropna(subset=fs)
    if len(tr)<80 or len(te)<10:continue
    cut=tr[col].quantile(.8);yy=tr[col]>=cut;mu=tr[fs].mean();sd=tr[fs].std().replace(0,1);m=LogisticRegression(C=.2,max_iter=2000,class_weight='balanced').fit((tr[fs]-mu)/sd,yy);p=m.predict_proba((te[fs]-mu)/sd)[:,1];truth=te[col]>=cut;pred.extend(dict(target=target,family=fam,year=y,day=d,pred=pp,y=int(t),outcome=v) for d,pp,t,v in zip(te.day,p,truth,te[col]))
 P=pd.DataFrame(pred);print('\nwalk-forward AUC:')
 if len(P):
  for (target,fam),g in P.groupby(['target','family']):
   print(target,fam,'n',len(g),'AUC',roc_auc_score(g.y,g.pred),'Spearman',g.pred.corr(g.outcome,method='spearman'),'byyear',g.groupby('year').apply(lambda z:roc_auc_score(z.y,z.pred) if z.y.nunique()>1 else np.nan,include_groups=False).round(2).to_dict())
 TAB.mkdir(parents=True,exist_ok=True);X.to_csv(TAB/'thetadata_winner_anatomy_rows.csv',index=False);R.to_csv(TAB/'thetadata_winner_anatomy_features.csv',index=False);P.to_csv(TAB/'thetadata_winner_anatomy_wf.csv',index=False)
if __name__=='__main__':main()
