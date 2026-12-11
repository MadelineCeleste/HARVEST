"""Profile one run of the shared box update, with disjoint wall times and row counters."""
import hashlib
import json
from collections import Counter
from functools import wraps
from pathlib import Path
import resource
import sys
import time

import numpy as np
from threadpoolctl import threadpool_info
from harvest import harvest_main as hm
from harvest import _neighbor_update as box
from harvest.tests.run_cec2013 import CEC2013Function, run_one

out = Path(__file__).resolve().parent
prior = json.loads((out.parent/'f18_seed1_shared_box_20261210/F18.json').read_text())
source = Path(hm.__file__).resolve().parent
fingerprints = {str(f.relative_to(source)): hashlib.sha256(f.read_bytes()).hexdigest() for f in source.rglob('*.py')}
assert fingerprints == prior['source_sha256']
stack = []
inc, exc, calls, work = (Counter() for _ in range(4))
clock = time.perf_counter
def meter(fn, tag, tally=None):
    @wraps(fn)
    def measured(*a, **kw):
        name = tag() if callable(tag) else tag
        stack.append(name)
        start = clock()
        try:
            value = fn(*a, **kw)
        finally:
            elapsed = clock() - start
            stack.pop()
            inc[name] += elapsed
            exc[name] += elapsed
            if stack:
                exc[stack[-1]] -= elapsed
            calls[name] += 1
        if tally:
            tally(name, a, value)
        return value
    return measured

def wrap(obj, attr, tag, tally=None):
    setattr(obj,attr,meter(getattr(obj,attr),tag,tally))
def query_context():
    return 'repulsion' if 'sampling.repulse' in stack else 'archive' if 'index.new_rows' in stack else 'other'
def rows(name,args,result):
    work[name+'.rows'] += len(args[0])
def repulse_tally(name,args,result):
    work[name+'.candidates'] += len(args[0])
    work[name+'.rejected'] += np.count_nonzero(result)
def old_tally(name,args,result):
    n_old=len(args[2])
    work['old.all_old_new_pairs'] += n_old*(len(args[1])-n_old)
def screen_tally(name,args,result):
    work['old.pairs_after_box_filter'] += args[4].size

class IndexProbe:
    def __init__(self,index):
        self.index=index
        self.add_items=meter(index.add_items,'native.hnsw_insert',rows)
        self.resize_index=meter(index.resize_index,'native.hnsw_resize')
        self.knn_query=meter(index.knn_query,lambda:'native.knn_'+query_context(),rows)
    def __getattr__(self,key):
        return getattr(self.index,key)
init_tree=hm.dhng.Tree.__init__
def init(self,*a,**kw):
    init_tree(self,*a,**kw)
    self.tree=IndexProbe(self.tree)
hm.dhng.Tree.__init__=init
for obj,attr,tag in [
    (hm.HarvestOptima,'_uniform','sampling.draw'),
    (hm.mu,'greedy_maximin','sampling.maximin'),
    (hm.hv,'hv_clustering','hvc.cluster'),
    (hm.hv,'affine_rank_check','incubation.rank'),
    (hm.in_le,'incubation','incubation.companions'),
    (hm.cmaes.CMAES_opt,'set_CMAEvolSetup','cma.setup'),
    (hm.cmaes.CMAES_opt,'optimize','cma.optimize'),
    (hm.ells,'fit_MVEE','fit.mvee'),
    (hm.ells,'quadratic_core','fit.quadratic'),
    (hm.dhng.Tree,'update_hnsw','index.update'),
    (hm.dhng.Tree,'_archive_neighbors','index.new_rows'),
    (hm.dhng.Tree,'query',lambda:'query.'+query_context()),
    (hm.dhng,'cKDTree',lambda:'query.order_'+query_context()),
    (hm.dhng,'build_dhng','graph.successors'),
    (hm.dhng,'propagate_ownership','graph.propagation'),
    (hm.ells,'shrink_and_assign_cores','geometry.shrink_and_assign'),
    (hm.ells,'compute_pure_owners','geometry.purity'),
    (hm.ells,'check_containement',lambda:'sampling.containment' if 'sampling.draw' in stack else 'geometry.containment'),
    (box,'KDTree','old.build_newcomer_tree'),
    (box,'_sort_ties','old.sort_ties'),
    (box,'_rows_touching_box','old.box_tests'),
    (hm.Evaluator,'eval','evaluation.batch'),
]:
    wrap(obj,attr,tag)
screen=box._screen
wrap(box,'_screen','old.pair_screen',screen_tally)
wrap(hm.dhng.Tree,'_update_old_rows','old.update',old_tally)
wrap(hm.dhng,'repulse','sampling.repulse',repulse_tally)

bench=CEC2013Function(18)
wrap(bench,'f','objective.cec')
score=bench.find_optima
final_seeds=None
def capture(*a):
    global final_seeds
    found,final_seeds=score(*a)
    return found,final_seeds
bench.find_optima=meter(capture,'cec.score')

checkpoints=[]
restart=hm.HarvestOptima.restart
last_progress=0
def checkpoint(opt):
    global last_progress
    snap=inc.copy()
    start=clock()
    try:
        return restart(opt)
    finally:
        row=dict(attempt=len(checkpoints)+1, completed=opt.n_restarts, fe=opt.evaluate.func_evals,
                 elites=len(opt.archive.optima['y']), seconds=clock()-start,
                 draw_seconds=inc['sampling.draw']-snap['sampling.draw'])
        checkpoints.append(row)
        if clock()-last_progress>=30:
            print(json.dumps(row),flush=True)
            last_progress=clock()
hm.HarvestOptima.restart=checkpoint
assert not screen.signatures
cpu_start=time.process_time()
result=run_one(bench,1)
cpu=time.process_time()-cpu_start
assert not stack
assert screen.nopython_signatures
pools=threadpool_info()
assert all(p['num_threads']==1 for p in pools)
exc['other']=result['elapsed_seconds']-sum(exc.values())
assert min(exc.values())>=0,exc
ids=1+np.linalg.norm(final_seeds[:,None,:]-bench.cf_o[None,:,:],axis=2).argmin(axis=1)
assert calls['objective.cec']==result['fe']
assert np.array_equal(np.ascontiguousarray(final_seeds).view('u8'),
                      np.ascontiguousarray(prior['peak_seeds_real']).view('u8'))
assert len(checkpoints)==len(prior['checkpoints']) and all(
    all(row[k]==ref[k] for k in ('attempt','completed','fe','elites')) for row,ref in zip(checkpoints,prior['checkpoints']))
print('Completed',result,flush=True)
result.update(inclusive_seconds=dict(inc),exclusive_seconds=dict(exc),calls=dict(calls),
              work={k:int(v) for k,v in work.items()},checkpoints=checkpoints,cpu_seconds=cpu,
              peak_ids_one_based=ids.tolist(),peak_coordinates_match_previous_bitwise=True,
              restart_counters_match_previous=True,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
              source_sha256=fingerprints,threadpools=pools,prior_seconds=prior['elapsed_seconds'],
              protocol='Single-thread standalone F18 seed 1 run, cold Numba cache, targeted nested wall timers. Source hashes identical to prior shared box run.')
(out/'F18.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
