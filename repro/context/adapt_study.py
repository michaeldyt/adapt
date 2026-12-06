"""Run a paired real-Unity target adaptation study. Protocol/curves: adapt_protocol.json."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256 as digest
import itertools
from pathlib import Path
import shutil
import sys
import time

from adapt_score import evaluate_body_cells
from body_study import execute, load, next_dir, placement, step
from experiment import (HERE, ROOT, fresh_directory, require, runtime_fingerprint,
                        save_csv, save_json, sha256)

DESIGN = HERE / 'adapt_protocol.json'
DEFAULT = ROOT / 'results/stage3-mass-adapt-v1'
DECODER = ROOT / 'results/stage3-source-decoder-v1/decoder.pt'


def plan(study, decoder):
    p = load(DESIGN)
    for role in ('train', 'eval'):
        require(runtime_fingerprint(ROOT / p[role+'_env'])['env_runtime_sha256'] == p[role+'_runtime'],
                'Wrong ' + role + ' Unity Player')
    sources = {}
    for method, folder in p['sources'].items():
        for seed in p['seeds']:
            key = f'{method}-s{seed}'
            src = load(ROOT / 'results' / folder / 'runs' / key / 'trained.json')
            require(1000000 <= src['global_step'] <= 1001000 and sha256(src['checkpoint']) == src['sha256'],
                    'Not an archived final source policy: ' + key)
            sources[key] = {k:src[k] for k in ('checkpoint','sha256','global_step')}
    fresh_directory(study)
    shutil.copyfile(DESIGN, study/DESIGN.name)
    save_json(study/'plan.json', dict(protocol_sha256=sha256(DESIGN), sources=sources, decoder=str(decoder.resolve())))


def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def evaluate_point(study, p, state, seed, method, cell, port, folder):
    fresh_directory(folder)
    evaluate_body_cells(p, dict(env=str(ROOT/p['eval_env']), cells=[cell]), seed, method, folder, port, state)
    r, = rows(folder/'cells.csv')
    counts = {k:int(r[k]) for k in ('success','fall','timeout','episodes')}
    require(sum(counts[k] for k in ('success','fall','timeout')) == counts['episodes'] == p['agents']*p['episodes_per_agent'],
            'Incomplete frozen evaluation')
    return counts


def batch_hash(batch):
    h = digest()
    for k in sorted(batch):
        h.update(k.encode()); h.update(batch[k].tobytes())
    return h.hexdigest()


def worker(study, stage, arm, seed, direction, out, port):
    import torch
    p, m = load(study/DESIGN.name), load(study/'plan.json')
    require(sha256(study/DESIGN.name)==m['protocol_sha256'], 'Changed protocol')
    method = p['arms'][arm]
    cell, = [c for c in p['cells'] if c['cell']==direction]
    src = m['sources'][f'{method}-s{seed}']; checkpoint = Path(src['checkpoint'])
    require(sha256(checkpoint)==src['sha256'], 'Changed source checkpoint')
    if stage=='zero':
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        require(step(saved)==src['global_step'],'Source step mismatch')
        counts=evaluate_point(study,p,saved['Policy'],seed,method,cell,port,out/'eval-0')
        save_json(out/'zero.json',dict(budget=0,transitions=0,issued=0,pending=0,used_labels=0,**counts))
        return

    from adapt_collect import Collector
    from adapt_ppo import Learner
    zero_arm = 'wm-ppo' if arm=='wm-online' else arm
    zero = result(study,'zero',zero_arm,seed,direction)/'zero.json'
    zero_counts = load(zero)
    decoder = Path(m['decoder']) if arm=='wm-online' else None
    if decoder:
        require(sha256(decoder)==load(study/'training.json')['decoder_sha256'], 'Decoder changed')
    train_seed=seed+p['train_seed_offset']
    learner=Learner(method,checkpoint,train_seed,decoder)
    if decoder:
        report=load(decoder.with_name('report.json'))
        source_encoder=ROOT/'results/body-latent-position-v1/position.pt'
        require(report['target_domain_rows']==0 and report['decoder_sha256']==sha256(decoder)
                and report['encoder_sha256']==sha256(source_encoder), 'Unmatched decoder provenance')
        expected=torch.load(source_encoder,map_location='cpu',weights_only=True)
        actual=learner.policy.actor.network_body.processors[0].predictor.state_dict()
        require(actual.keys()==expected.keys() and all(torch.equal(actual[k],v) for k,v in expected.items()),
                'Adaptation encoder differs from decoder pretraining')
    # Construction of the external decoder must not change the first rollout's action stream.
    torch.manual_seed(train_seed)
    sim=Collector(ROOT/p['train_env'],out/'rollouts',port,train_seed,cell)
    transitions=labels=0; budgets=p['budgets']; block=p['rollout']; checkpoints=[]; updates=[]
    try:
        for nominal in range(block,budgets[-1]+1,block):
            t0=time.monotonic(); batch=sim.rollout(learner,nominal-transitions); t1=time.monotonic()
            n=len(batch['reward']); transitions += n
            require(nominal<=transitions<nominal+p['agents'] and transitions+len(sim.pending)==sim.issued,
                    f'Invalid transition ledger: {nominal} {transitions} {sim.issued} {len(sim.pending)}')
            evidence=dict(first_rollout_sha256=batch_hash(batch)) if not updates else {}
            metrics=learner.update(batch); t2=time.monotonic(); labels+=metrics['wm_labels']
            valid=int(batch['label_valid'].sum())
            require(metrics['wm_labels']==(valid if decoder else 0), 'WM supervision coverage differs from protocol')
            updates.append(dict(budget=nominal,transitions=transitions,issued=sim.issued,pending=len(sim.pending),
                                straddled=int(batch['straddled'].sum()),
                                eligible=valid,terminal=int(batch['done'].sum()),sampling_seconds=t1-t0,
                                update_seconds=t2-t1,**evidence,**metrics))
            if nominal in budgets:
                path=out/f'actor-{nominal}.pt'; torch.save(learner.policy.actor.state_dict(),path)
                checkpoints.append(dict(budget=nominal,transitions=transitions,issued=sim.issued,
                                        pending=len(sim.pending),used_labels=labels,actor_sha256=sha256(path)))
    finally:
        sim.close()
    save_json(out/'updates.json',updates)
    points=[zero_counts]
    # Separate production Player, independent RNG; no evaluation prior to/during any learner update.
    for point in checkpoints:
        b=point['budget']; state=torch.load(out/f'actor-{b}.pt',map_location='cpu',weights_only=True)
        counts=evaluate_point(study,p,state,seed,method,cell,port,out/f'eval-{b}')
        points.append({**point,**counts})
    save_json(out/'curve.json',points)


def jobdir(study, stage, arm, seed, direction):
    return study/stage/f'{arm}-s{seed}-{direction}'


def result(study, stage, arm, seed, direction):
    base=jobdir(study,stage,arm,seed,direction)
    return base/load(base/'completed.json')['attempt']


def run(study, stage, lanes):
    p=load(study/DESIGN.name); m=load(study/'plan.json')
    require(sha256(study/DESIGN.name)==m['protocol_sha256'], 'Changed adaptation design')
    arms=[a for a in p['arms'] if stage!='zero' or a!='wm-online']
    jobs=list(itertools.product(p['seeds'],[c['cell'] for c in p['cells']],arms))
    if stage=='adapt':
        inputs=[HERE/f for f in ('adapt_ppo.py','adapt_collect.py','adapt_decoder.py','adapt_study.py')]
        lock=dict(decoder_sha256=sha256(m['decoder']),code={x.name:sha256(x) for x in inputs})
        marker=study/'training.json'
        if not marker.exists(): save_json(marker,lock)
        require(load(marker)==lock,'Code/decoder changed since adaptation started; create a new study')
    def lane(i):
        gpu,cpus=placement(i,lanes)
        for seed,direction,arm in jobs[i::lanes]:
            base=jobdir(study,stage,arm,seed,direction); marker=base/'completed.json'
            if marker.exists(): continue
            out=next_dir(base)
            execute(dict(lane=i,gpu=gpu,cpus=cpus),out,[sys.executable, Path(__file__).resolve(),'worker',
                    '--study',study,'--stage',stage,'--arm',arm,'--seed',seed,'--direction',direction,
                    '--out',out,'--port',31100+10*i],1800)
            save_json(marker,dict(attempt=out.name)); print(f'{stage}: {arm} {seed} {direction}',flush=True)
    with ThreadPoolExecutor(lanes) as ex:
        for f in [ex.submit(lane,i) for i in range(lanes)]: f.result()


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__); cli.add_argument('phase',choices=('plan','zero','adapt','worker'))
    cli.add_argument('--study',type=Path,default=DEFAULT); cli.add_argument('--decoder',type=Path,default=DECODER)
    cli.add_argument('--lanes',type=int,choices=(4,8),default=8)
    cli.add_argument('--stage',choices=('zero','adapt')); cli.add_argument('--arm'); cli.add_argument('--seed',type=int)
    cli.add_argument('--direction'); cli.add_argument('--port',type=int); cli.add_argument('--out',type=Path)
    args=cli.parse_args(); s=args.study.resolve()
    if args.phase=='plan': plan(s,args.decoder)
    elif args.phase=='worker': worker(s,args.stage,args.arm,args.seed,args.direction,args.out,args.port)
    else: run(s,args.phase,args.lanes)
