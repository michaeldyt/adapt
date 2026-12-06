"""Paired Stage-2 PPO on in-pool terrain with out-of-range body physics. See body_protocol.json."""
from collections import defaultdict
import csv
import hashlib
import json
import math
import shutil
import sys

import yaml
from experiment import HERE, ROOT, fresh_directory, require, runtime_fingerprint, save_json, sha256
from factorial_study import execute, level_pool, placement, step, subset, training_audit, write_yaml

BASE = ROOT / 'results/flat-foundation-v1/Walker/checkpoint.pt'
TEMPLATE = ROOT / 'config/ppo/WalkerContext.yaml'
PROTOCOL = HERE / 'body_protocol.json'
KEYS = ('walker_damper_scale', 'walker_left_arm_mass', 'walker_right_arm_mass',
        'walker_left_leg_mass', 'walker_right_leg_mass')
COLS = ('damper_scale', 'left_arm_scale', 'right_arm_scale', 'left_leg_scale', 'right_leg_scale')
FAMILIES = ('id', 'damping', 'mass', 'combined')


def load(path):
    return json.loads(path.read_text())


def grid(p, pool):
    cells = []
    for i, (s, f) in enumerate(p['terrain_anchors']):
        require((s, f) in pool, 'Terrain must be an actual training level')
        for d, damping in p['damper_test'].items():
            for m, masses in p['mass_test'].items():
                lo, hi = p['body_train']['damper']; ml, mh = p['body_train']['limb']
                require((lo <= damping <= hi) == (d == 'id') and
                        all((ml <= value <= mh) == (m == 'id') for value in masses), 'Mislabeled body shift')
                require(masses[0]+masses[1] == masses[2]+masses[3] == 2, 'Expected mass-balanced test points')
                family = FAMILIES[(d != 'id') + 2*(m != 'id')]
                cells.append(dict(cell=f't{i}-{d}-{m}', anchor=i, slope=s, friction=f, damping=d,
                                  mass=m, body=[damping, *masses], family=family))
    return cells


def plan(study, env, methods):
    # From the released one-million-step source plans.
    require(sha256(PROTOCOL) == '29a05d6ef30999e2afb3c041689abff5506b71367652c818e35f910d881693a3'
            and sha256(TEMPLATE) == '7db7c360a172dbc3a7b6e51fe04341870701abdb9d570da200628564ba89057a',
            'Source protocol or PPO template changed')
    p = dict(load(PROTOCOL), methods=list(methods))
    env = env.resolve(strict=True)
    pool = level_pool(HERE / p['train_pool'], []); cells = grid(p, pool)
    require(sha256(HERE / p['train_pool']) == 'a06e92fb76796c3167210c948c481574581bda703440e159db34aeccc71a1db6',
            'Source training pool changed')
    require(sha256(BASE) == p['foundation_sha256'], 'Wrong foundation checkpoint')
    fresh_directory(study)
    for src in (TEMPLATE, HERE / p['train_pool']):
        shutil.copyfile(src, study/src.name)
    save_json(study / PROTOCOL.name, p)
    manifest=dict(env=str(env), runtime=runtime_fingerprint(env)['env_runtime_sha256'],
                  protocol_sha256=sha256(study/PROTOCOL.name), pool_sha256=sha256(HERE/p['train_pool']),
                  template_sha256=sha256(TEMPLATE), cells=cells)
    return p, manifest


def config(study, m, p, seed, method, out, port):
    c = yaml.safe_load((study/TEMPLATE.name).read_text())
    c['behaviors']['Walker'].update(max_steps=p['steps'], trainer_type='body_'+method.replace('-','_')+'_ppo',
                                    init_path=str(study/'inits'/method/'checkpoint.pt'))
    params = c['environment_parameters']
    params.update(terrain_seed=float(seed), walker_dynamics_seed=float(seed), context_mode=1.)
    for i, key in enumerate(KEYS):
        params[key+'_min'], params[key+'_max'] = p['body_train']['limb' if i else 'damper']
    c['env_settings'] = dict(env_path=m['env'], seed=seed, base_port=port, num_envs=1, num_areas=1,
                             timeout_wait=120, max_lifetime_restarts=0,
                             env_args=['-batchmode','-nographics','--route-csv',str(out/'route.csv'),
                                       '--factorial-dir',str(out/'sampler'),'--factorial-pool',str(study/p['train_pool']),
                                       '--factorial-sampler',p['sampler'],'--factorial-seed',str(seed)])
    c.update(engine_settings=dict(time_scale=p['time_scale'],no_graphics=True),torch_settings=dict(device='cuda:0'))
    return c


def body_audit(out, p):
    limits = [p['body_train']['damper'], *[p['body_train']['limb']]*4]
    low = [math.inf]*5; high = [-math.inf]*5; prefixes = defaultdict(list)
    with (out/'route.csv').open(encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            vals = [float(row[k]) for k in COLS]; a = row['agent']
            require(all(l-1e-5 <= v <= h+1e-5 for v,(l,h) in zip(vals,limits)) and
                    float(row['total_mass']) > 0, f'Invalid realized training physics: {row}')
            low = list(map(min,low,vals)); high = list(map(max,high,vals))
            if len(prefixes[a]) < 100:
                prefixes[a].append(','.join(row[k] for k in COLS))
    require(len(prefixes)==p['agents'] and all(len(v)==100 for v in prefixes.values()) and
            len({tuple(v) for v in prefixes.values()})==p['agents'] and
            all(b-a > .9*(hi-lo) for a,b,(lo,hi) in zip(low,high,limits)), 'Insufficient actual body sampling')
    return dict(actual_min=low,actual_max=high,first100_per_agent={
        a:hashlib.sha256('\n'.join(rows).encode()).hexdigest() for a,rows in prefixes.items()})


def next_dir(parent):
    parent.mkdir(parents=True,exist_ok=True)
    return fresh_directory(parent/f'attempt-{len(list(parent.glob("attempt-*")))+1:04d}')


def train(study, m, p, seed, method, run, job, port):
    import torch
    from body_policy import WORLD_METHODS
    out = next_dir(run/'train'); (out/'sampler').mkdir(); c = config(study,m,p,seed,method,out,port)
    cfg = out/'training.yaml'; write_yaml(cfg,c); name = run.name
    execute(job,out,[sys.executable,HERE/'body_policy.py',cfg,'--run-id',name,'--results-dir',out/'training'],10800)
    artifacts = out/'training'/name; ckpt = artifacts/'Walker/checkpoint.pt'
    actual = yaml.safe_load((artifacts/'configuration.yaml').read_text())
    require(all(subset(actual[k],c[k]) for k in ('env_settings','behaviors','engine_settings','torch_settings')), 'PPO configuration mismatch')
    for k,v in c['environment_parameters'].items():
        lessons=actual['environment_parameters'][k]['curriculum']
        require(len(lessons)==1 and subset(lessons[0]['value'],dict(sampler_type='constant',sampler_parameters=dict(value=v))), 'Wrong setting: '+k)
    final = torch.load(ckpt,map_location='cpu',weights_only=False); t = step(final)
    require(p['steps']<=t<=p['steps']+1000,'Wrong final PPO budget')
    initial = torch.load(c['behaviors']['Walker']['init_path'],map_location='cpu',weights_only=True)
    for k in ('Policy','Optimizer:critic'):
        before, after = initial[k], final[k]
        require(before.keys()==after.keys() and any(not w.equal(after[n]) for n,w in before.items() if n.endswith('weight') and 'predictor' not in n), 'No PPO update')
        frozen = [n for n in before if '.predictor.' in n]; require(bool(frozen)==(method in WORLD_METHODS) and all(before[n].equal(after[n]) for n in frozen),'Frozen representation changed')
    audit = training_audit(out,dict(method='raw',sampler='uniform'),level_pool(study/p['train_pool'], []))  # Physics wire is always raw, even for masked policies.
    save_json(run/'trained.json',dict(checkpoint=str(ckpt),sha256=sha256(ckpt),global_step=t,terrain=audit,body=body_audit(out,p)))
