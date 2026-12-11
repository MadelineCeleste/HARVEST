"""Audit a finished shared-box CEC2013 campaign and compare its 1,000 matched runs."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median, stdev


def check(value, error):
    if not value:
        raise ValueError(error)


def json_read(path):
    return json.loads(path.read_text())


def distribution(values):
    values = sorted(values)
    def percentile(fraction):
        position = (len(values)-1)*fraction
        i = int(position)
        return values[i] + (values[min(i+1, len(values)-1)]-values[i])*(position-i)
    return dict(min=values[0], p25=percentile(.25), median=median(values), mean=fmean(values),
                p75=percentile(.75), p95=percentile(.95), max=values[-1], sum=math.fsum(values))


def report(directory, refpath):
    baseline = json_read(refpath)
    meta = json_read(directory/'campaign.json')
    check(baseline['runs']==1000 and baseline['variant']=='acceptance_00', 'wrong historical reference')
    check(meta['status']=='complete' and meta['complete_pairs']==1000 and not meta['missing_pairs'], 'campaign not complete')
    check(meta['functions']==list(range(1,21)) and meta['seeds']==list(range(1,51)), 'campaign scope mismatch')
    check(meta['accuracy']==baseline['accuracy']==1e-5 and meta['workers']==8 and meta['threads_per_worker']==1, 'campaign settings mismatch')
    expected={(f,s) for f in meta['functions'] for s in meta['seeds']}
    result={}
    for lineno,line in enumerate((directory/'runs.jsonl').read_text().splitlines(),1):
        row=json.loads(line)
        check(all(type(row[k]) is int for k in ('function','seed','found','total','fe','fe_budget','completed_restarts','workers')), f'line {lineno}: integer field invalid')
        pair=(row['function'],row['seed'])
        check(pair in expected and pair not in result, f'line {lineno}: unexpected or duplicate pair {pair}')
        ref=baseline['per_function'][str(pair[0])]
        check((row['total'],row['fe_budget'])==(ref['total'],ref['fe_budget']) and row['accuracy']==meta['accuracy'] and row['workers']==meta['workers'], f'{pair}: benchmark setting differs')
        check(0<=row['found']<=row['total'] and row['pr']==row['found']/row['total'], f'{pair}: recovery inconsistent')
        check(0<row['fe']<=row['fe_budget'] and row['completed_restarts']>=0, f'{pair}: FE or restart bound invalid')
        check(type(row['elapsed_seconds']) in (int,float) and math.isfinite(row['elapsed_seconds']) and row['elapsed_seconds']>0, f'{pair}: elapsed time invalid')
        check(row['stopping_reason']=='budget' or (row['stopping_reason']=='all_optima_found' and row['found']==row['total']), f'{pair}: stop inconsistent')
        result[pair]=row
    check(set(result)==expected, f'missing {len(expected-set(result))} pairs')

    rows=[]
    for f in meta['functions']:
        vals=[result[f,s] for s in meta['seeds']]
        ref=baseline['per_function'][str(f)]
        check(len(ref['seed_peak_counts'])==50, 'invalid reference count')
        diffs=[v['found']-old for v,old in zip(vals,ref['seed_peak_counts'])]
        times=distribution([v['elapsed_seconds'] for v in vals])
        mpr=fmean(v['pr'] for v in vals)
        full=sum(v['found']==v['total'] for v in vals)
        row=dict(function=f,name=ref['name'],dimension=ref['dimension'],peaks=ref['total'],runs=len(vals),
                 mean_pr=mpr, archived_mean_pr=ref['mean_pr'], delta_mean_pr=mpr-ref['mean_pr'],
                 sd_pr=stdev(v['pr'] for v in vals), mean_found=fmean(v['found'] for v in vals),
                 full_recoveries=full, archived_full_recoveries=ref['full_recovery_runs'],
                 wins=sum(d>0 for d in diffs), ties=sum(d==0 for d in diffs), losses=sum(d<0 for d in diffs),
                 mean_fe=fmean(v['fe'] for v in vals),archived_mean_fe=ref['mean_fe'],
                 total_fe=sum(v['fe'] for v in vals), mean_seconds=times['mean'],
                 median_seconds=times['median'],p95_seconds=times['p95'], min_seconds=times['min'],
                 max_seconds=times['max'],archived_mean_seconds=ref['mean_elapsed_seconds'])
        rows.append(row)
    current_mpr=fmean(v['mean_pr'] for v in rows)
    check(math.isclose(current_mpr,fmean(v['pr'] for v in result.values()),abs_tol=1e-14), 'MPR aggregation mismatch')
    total=lambda key:sum(v[key] for v in rows)
    mpr=baseline['mpr']
    check(math.isclose(mpr, fmean(r['archived_mean_pr'] for r in rows), abs_tol=1e-14), 'archived MPR mismatch')
    function_deltas={label:[r['function'] for r in rows if cmp(r['delta_mean_pr'])] for label,cmp in [('more',lambda x:x>1e-14),('same',lambda x:abs(x)<=1e-14),('fewer',lambda x:x< -1e-14)]}
    matched={key:total(key) for key in ('wins','ties','losses')}
    check(sum(matched.values())==1000, 'paired comparison count mismatch')
    elapsed=(datetime.fromisoformat(meta['finish_utc'])-datetime.fromisoformat(meta['start_utc'])).total_seconds()
    report=dict(pairs=len(result),seed_range=[1,50],accuracy=meta['accuracy'],workers=meta['workers'],
                mpr=current_mpr,archived_mpr=mpr,delta_mpr=current_mpr-mpr,
                delta_percentage_points=100*(current_mpr-mpr),full_recoveries=total('full_recoveries'),
                archived_full_recoveries=baseline['full_recovery_runs'],same_seed_peak_count_comparison=matched,
                functions_by_mean_pr_change=function_deltas,total_fe=total('total_fe'),archived_total_fe=baseline['total_fe'],
                elapsed_seconds_by_run=distribution([v['elapsed_seconds'] for v in result.values()]),
                campaign_elapsed_seconds=elapsed,stopping_reasons=dict(Counter(v['stopping_reason'] for v in result.values())),
                reference_variant=baseline['variant'],reference_location=baseline['source'],
                jsonl_sha256=hashlib.sha256((directory/'runs.jsonl').read_bytes()).hexdigest(),
                mpr_definition='Unweighted mean across the 20 function mean peak ratios. Each function has 50 seeds.',
                timing_note='Per-run wall times share CPU with other workers; archived timings include SQLite recording and earlier concurrency settings.',
                per_function=rows)
    summary=directory/'summary.json'
    if summary.exists():
        s=json_read(summary)
        check(s['pairs']==1000 and s['full_recoveries']==report['full_recoveries'] and s['evaluations']==report['total_fe'] and math.isclose(s['mpr'],current_mpr,abs_tol=1e-14), 'disagrees with launcher summary')
    dest=directory/'comparison.json'
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    tmp.replace(dest)
    dest=directory/'per_function.csv'
    tmp=dest.with_suffix('.tmp')
    with tmp.open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    tmp.replace(dest)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--reference',type=Path,default=Path('/tmp/harvest-cec50-reference.json'))
    args=p.parse_args()
    res=report(args.directory,args.reference)
    print(json.dumps({k:res[k] for k in ('pairs','mpr','archived_mpr','delta_percentage_points','full_recoveries','same_seed_peak_count_comparison','campaign_elapsed_seconds')},indent=2))
