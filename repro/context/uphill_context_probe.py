"""Freeze a 64D actor and change only its explicit slope/damper cue, never the simulated physics."""
import argparse
import os
from functools import partial
from itertools import product
from pathlib import Path
import sys

from adapt_score import evaluate_body_cells
from adapt_study import result,rows
from body_study import execute,load
from experiment import ROOT,fresh_directory,require,runtime_fingerprint,save_csv,save_json,sha256
from study_protocol import MANIFEST, METHOD, locked

MODES=('true','latent-nominal','direct-nominal','both-nominal')
BUDGETS=(0,32768,81920)
OFFSETS=(46000,96100)


def intervene(actor, mode, target):
    from body_policy import BodyInput,STATE
    import torch
    idx,nominal=(1,3/15) if target=='slope-high' else (2,.4)
    class Cue(BodyInput):
        def forward(self,raw):
            raw=raw.to(self.normalizer.running_mean.device); mod=raw.clone();mod[...,STATE+idx]=nominal
            z=self.predictor.features(mod if mode in ('latent-nominal','both-nominal') else raw)
            direct=(mod if mode in ('direct-nominal','both-nominal') else raw)[...,STATE:]
            return torch.cat((self.normalizer(raw[...,:STATE]),z,direct),-1)
    if mode!='true':
        proc=actor.network_body.processors;proc[0]=Cue(METHOD,proc[0])


def worker(root,seed,cell,port):
    import torch
    meta=load(root/'plan.json');p=meta['protocol'];t=cell['cell'];s=root/f'{t}-s{seed}';prior=result(Path(meta['study']),'adapt',METHOD,seed,t);ref={r['budget']:r for r in load(prior/'curve.json')};src=meta['sources'][str(seed)];records=[]
    for b in BUDGETS:
        f=prior/f'actor-{b}.pt' if b else ROOT/src['path']; digest=sha256(f);require(digest==(ref[b]['actor_sha256'] if b else src['sha256']),'Changed policy');state=torch.load(f,map_location='cpu',weights_only=True);state=state if b else state['Policy']
        for offset,mode in product(OFFSETS,MODES):
            out=fresh_directory(s/f'{b}-{offset}-{mode}');evaluate_body_cells(dict(p,eval_seed_offset=offset),dict(env=str(ROOT/p['eval_env']),cells=[cell]),seed,METHOD,out,port,state,configure_actor=partial(intervene,mode=mode,target=t))
            row,=rows(out/'cells.csv');counts={k:int(row[k]) for k in ('episodes','success','fall','timeout')};require(counts['episodes']==50==sum(counts[k] for k in ('success','fall','timeout')),'Incomplete cue cohort')
            if offset==46000 and mode=='true':require(all(ref[b][k]==v for k,v in counts.items()),'Control counts differ from archived evaluation')
            records.append(dict(target=t,seed=seed,budget=b,transitions=ref[b]['transitions'],mode=mode,eval_rng=seed+offset,actor_sha256=digest,**counts))
    save_csv(s/'counts.csv',records)


def run(root,cpus,port):
    rel=load(MANIFEST);spec=ROOT/rel['protocol']['path'];p,m=locked(spec.parent);require(sha256(spec)==rel['protocol']['sha256'] and runtime_fingerprint(ROOT/p['eval_env'])['env_runtime_sha256']==p['eval_runtime'],'Changed study/release')
    fresh_directory(root);save_json(root/'plan.json',dict(protocol=p,study=str(spec.parent),sources=rel['sources'],modes=MODES,budgets=BUDGETS,offsets=OFFSETS))
    jobs=list(product(range(3),p['cells']));script=Path(__file__).resolve()
    for seed,cell in jobs:
        name = cell['cell']
        out = fresh_directory(root / f'{name}-s{seed}')
        execute(dict(gpu=0,lane=0,cpus=cpus), out,
                [sys.executable,script,'worker','--study',root,'--seed',seed,'--target',name,'--port',port], 3600)
    data=[r for seed,c in jobs for r in rows(root/f"{c['cell']}-s{seed}"/'counts.csv')];save_csv(root/'uphill_cue_counts.csv',data);print('CUE_COMPLETE',len(data),'cells',sum(int(r['episodes']) for r in data),'episodes')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=('run','worker'))
    ap.add_argument('--study',type=Path,required=True)
    ap.add_argument('--seed',type=int,choices=range(3))
    ap.add_argument('--target',choices=('slope-high','damping-high'))
    ap.add_argument('--port',type=int,default=29800)
    ap.add_argument('--cpus',help='Worker affinity (default: first four allowed CPUs)')
    a=ap.parse_args();root=a.study.resolve()
    if a.phase=='run':run(root,a.cpus or ','.join(map(str,sorted(os.sched_getaffinity(0))[:4])),a.port)
    else:worker(root,a.seed,next(c for c in load(root/'plan.json')['protocol']['cells'] if c['cell']==a.target),a.port)
