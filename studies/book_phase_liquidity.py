"""Descriptive TQQQ spread/depth by minute offset modulo 30 on full mdrec days.
Maps decision offset o to earliest fill minute (o+1) under next-bar execution.
"""
from __future__ import annotations
import os,sys
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));import hf_dynamic_execution as H
TAB=HERE.parent/'outputs'/'tables'
def main():
 rows=[]
 for p in sorted(H.ROOT.iterdir()):
  if not p.is_dir():continue
  x=H.read_day(p.name)
  if len(x)<5000 or x.ts.min().time()>pd.Timestamp('09:35').time() or x.ts.max().time()<pd.Timestamp('15:55').time():continue
  mid=(x.bp1+x.ap1)/2;x=x.assign(spread=(x.ap1-x.bp1)/mid*1e4,depth1=x.bs1.fillna(0)+x.as1.fillna(0),offset=x.ts.dt.minute%30)
  for off,g in x.groupby('offset'):rows.append(dict(day=p.name,fill_offset=int(off),spread_bp=g.spread.median(),depth1=g.depth1.median()))
 R=pd.DataFrame(rows);A=R.groupby('fill_offset').agg(spread_bp=('spread_bp','median'),depth1=('depth1','median'),days=('day','nunique')).reset_index();A['decision_offset']=(A.fill_offset-1)%30;A=A.sort_values('decision_offset');print(A.round(3).to_string(index=False));A.to_csv(TAB/'book_phase_liquidity.csv',index=False)
if __name__=='__main__':main()
