"""Run/resume the CEC suite, preserving the benchmark launcher's JSONL record format."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from statistics import fmean, median

out=Path(__file__).resolve().parent
src=out/'snapshot'
sys.path.insert(0,str(src))
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
from harvest.tests.run_cec2013 import _run_pair
from harvest.tests.cec2013 import CEC2013Function
assert Path(sys.modules[_run_pair.__module__].__file__).resolve().is_relative_to(src)

def stamp():
    return datetime.now(timezone.utc).isoformat()
def save(name,data):
    f=out/name
    t=f.with_suffix('.tmp')
    t.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    t.replace(f)
def validate(r, pair, expected):
    assert (r['function'],r['seed']) == pair
    total,budget=expected[pair[0]]
    assert r['total']==total and r['fe_budget']==budget
    assert 0<=r['found']<=total and 0<r['fe']<=budget and r['accuracy']==1e-5
    assert r['pr']==r['found']/total and r['workers']==8 and r['elapsed_seconds']>0
    assert r['stopping_reason'] in ('all_optima_found','budget')
    assert r['stopping_reason']!='all_optima_found' or r['found']==total

def main():
    import importlib.metadata
    report_path=out/'campaign.json'
    hashes={str(p.relative_to(src)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(src.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    old=report_path.exists()
    meta=json.loads(report_path.read_text()) if old else dict(start_utc=stamp(), functions=list(range(1,19)), seeds=list(range(1,51)), accuracy=1e-5, workers=8, threads_per_worker=1, python=sys.version.split()[0],versions={n:importlib.metadata.version(n) for n in ('numpy','numba','llvmlite','scipy','hnswlib','scikit-learn','cma')}, source_sha256=hashes)
    assert meta['source_sha256']==hashes
    meta.update(status='running',pid=os.getpid(),last_start_utc=stamp(),schedule='function order, 50 seeds per function, parallel within each function')
    save('campaign.json',meta)
    jobs=[(f,s) for f in meta['functions'] for s in meta['seeds']]
    expected={f:(b.get_n_opt(),b.get_fe_budget()) for f in meta['functions'] for b in [CEC2013Function(f)]}
    result_file=out/'runs.jsonl'
    records={}
    if result_file.exists():
        for line in result_file.read_text().splitlines():
            r=json.loads(line); pair=(r['function'],r['seed'])
            validate(r,pair,expected)
            assert pair in jobs and pair not in records
            records[pair]=r
    pending=[pair for pair in jobs if pair not in records]
    errors=[]
    print(f'{stamp()} starting {len(pending)} pairs, already complete {len(records)}, workers=8',flush=True)
    with result_file.open('a',buffering=1) as log, ProcessPoolExecutor(max_workers=8,mp_context=get_context('spawn')) as pool:
        for function in meta['functions']:
            group=[pair for pair in pending if pair[0]==function]
            if not group:
                continue
            print(f'{stamp()} starting F{function:02}, {len(group)} seeds remaining',flush=True)
            future_pairs={pool.submit(_run_pair,*pair):pair for pair in group}
            for fut in as_completed(future_pairs):
                pair=future_pairs[fut]
                try:
                    r=fut.result()
                    r['workers']=8
                    validate(r,pair,expected)
                except Exception as ex:
                    error=dict(function=pair[0],seed=pair[1],when=stamp(),error=repr(ex),traceback=traceback.format_exc())
                    errors.append(error)
                    with (out/'errors.jsonl').open('a') as f: print(json.dumps(error),file=f)
                    print(f'{stamp()} failed F{pair[0]:02} seed {pair[1]}: {ex}',flush=True)
                    continue
                print(json.dumps(r,allow_nan=False),file=log,flush=True)
                records[pair]=r
                if len(records)%20==0 or len(records)==1:
                    print(f"{stamp()} {len(records)}/{len(jobs)} complete, most recent F{pair[0]:02} seed {pair[1]} = {r['found']}/{r['total']} in {r['elapsed_seconds']:.2f}s",flush=True)
            if any(pair not in records for pair in group):
                break
            print(f"{stamp()} F{function:02} complete ({len(meta['seeds'])} seeds)",flush=True)
    missing=[pair for pair in jobs if pair not in records]
    meta.update(status='incomplete' if missing else 'complete',finish_utc=stamp(),complete_pairs=len(records),missing_pairs=missing)
    save('campaign.json',meta)
    if missing:
        sys.exit(f'{len(missing)} missing pairs')
    metrics={}
    for f in meta['functions']:
        rs=[records[f,s] for s in meta['seeds']]
        metrics[f]=dict(runs=len(rs),mean_pr=fmean(r['pr'] for r in rs),full_recoveries=sum(r['found']==r['total'] for r in rs),mean_fe=fmean(r['fe'] for r in rs),mean_seconds=fmean(r['elapsed_seconds'] for r in rs),median_seconds=median(r['elapsed_seconds'] for r in rs))
    summary=dict(functions=meta['functions'],seeds=meta['seeds'],pairs=len(records),mpr=fmean(m['mean_pr'] for m in metrics.values()),full_recoveries=sum(m['full_recoveries'] for m in metrics.values()),evaluations=sum(r['fe'] for r in records.values()),elapsed_campaign_seconds=(datetime.fromisoformat(meta['finish_utc'])-datetime.fromisoformat(meta['start_utc'])).total_seconds(),per_function=metrics)
    save('summary.json',summary)
    print(f"{stamp()} Final MPR {summary['mpr']:.8f} on {len(records)} runs",flush=True)
if __name__=='__main__':
    main()
