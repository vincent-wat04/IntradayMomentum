"""Fetch only QQQ 0DTE quote windows needed by the phase-0 v5 trade manifest.
Run with Python 3.12+ and THETADATA_API_KEY in the process environment. Never put keys in this file.
Examples:
  THETADATA_API_KEY=... python tools/fetch_thetadata_v5_quotes.py --limit 5
  THETADATA_API_KEY=... python tools/fetch_thetadata_v5_quotes.py
"""
from __future__ import annotations
import argparse,os,time
from datetime import date
from pathlib import Path
import pandas as pd


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int,default=0);ap.add_argument('--sleep',type=float,default=.2);ap.add_argument('--start-date',default='');args=ap.parse_args()
    if not os.environ.get('THETADATA_API_KEY'):
        raise SystemExit('THETADATA_API_KEY must be set in the process environment')
    try:from thetadata import ThetaClient
    except ImportError as e:raise SystemExit('Use the isolated Python 3.12 ThetaData environment') from e
    root=Path(os.environ['ETFT_DATA']);repo=Path(__file__).resolve().parents[1];manifest=pd.read_csv(repo/'outputs/tables/v5_phase0_option_date_manifest.csv',parse_dates=['day'])
    if args.start_date:manifest=manifest[manifest.day>=pd.Timestamp(args.start_date)].reset_index(drop=True)
    outroot=root/'raw'/'thetadata'/'QQQ0DTE';outroot.mkdir(parents=True,exist_ok=True);client=ThetaClient(dataframe_type='pandas',timeout=180);rows=[]
    try:
        for j,r in manifest.iterrows():
            if args.limit and j>=args.limit:break
            ds=r.day.date();d=outroot/ds.isoformat();p=d/'quotes_1m.parquet';d.mkdir(parents=True,exist_ok=True)
            if p.exists():
                q=pd.read_parquet(p);rows.append(dict(day=ds,status='cached',rows=len(q),contracts=q[['strike','right']].drop_duplicates().shape[0]));continue
            try:
                q=client.option_history_quote(symbol='QQQ',expiration=ds,date=ds,interval='1m',strike='*',right='both',strike_range=int(r.strike_range),start_time=str(r.query_start),end_time=str(r.query_end),timeout=180)
                if len(q)==0:raise RuntimeError('empty response')
                q.to_parquet(p,index=False);rows.append(dict(day=ds,status='ok',rows=len(q),contracts=q[['strike','right']].drop_duplicates().shape[0]));print(ds,'ok',len(q),flush=True)
            except Exception as e:
                rows.append(dict(day=ds,status=f'{type(e).__name__}: {e}',rows=0,contracts=0));print(ds,'ERROR',type(e).__name__,str(e)[:160],flush=True)
            time.sleep(args.sleep)
    finally:client.close()
    s=pd.DataFrame(rows);s.to_csv(outroot/'fetch_log.csv',index=False);print(s.groupby('status').agg(days=('day','count'),rows=('rows','sum')).to_string())
if __name__=='__main__':main()
