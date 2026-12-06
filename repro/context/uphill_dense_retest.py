"""Replay the original deployment PPO trajectories and repeat with new target RNG. No residual/interpolation."""
import argparse
from pathlib import Path

from adapt_study import result, rows, worker as adapt_worker
from adapt_score import evaluate_body_cells
from body_study import load
from experiment import HERE, ROOT, fresh_directory, require, save_csv, save_json, sha256
from study_protocol import METHOD, locked

METHODS=('none',METHOD)
CELLS=('slope-high','damping-high')
REPEATS={'replay':26000,'new-rng':101000}
PANELS=(88100,93100)
BLOCK=2048
DENSE_END=131072


def work(root, repeat, arm, seed, target, port):
    import torch
    design=load(root/'design.json'); s=root/repeat;p,m=locked(s); key=f'{arm}-s{seed}-{target}';out=s/'jobs'/key
    require(all(sha256(HERE/k)==h for k,h in design['code'].items()),'Scoring or training code changed during study')
    for stage in ('zero','adapt'):
        folder=s/stage/key; run=fresh_directory(folder/'run');adapt_worker(s,stage,arm,seed,target,run,port);save_json(folder/'completed.json',dict(attempt='run'))
    full=result(s,'adapt',arm,seed,target);curve=load(full/'curve.json');updates=load(full/'updates.json');ref=design['references'][key];old=Path(ref['folder'])
    require(sha256(old/'curve.json')==ref['curve_sha256'] and sha256(old/'updates.json')==ref['updates_sha256'],'Changed archive')
    prior={q['budget']:q for q in load(old/'curve.json')};archive_u=load(old/'updates.json');record=[];replayed=0
    require([q['budget'] for q in curve]==p['budgets'] and len(updates)==128 and len(updates)==len(archive_u) and sum(u['ppo_updates'] for u in updates)==3381,'Incomplete training path')
    require(all(u['transitions']==v['transitions'] and u['wm_labels']==0 and u['aux_updates']==0 for u,v in zip(updates,archive_u)), 'Transition/update accounting differs')
    require((archive_u[0]['first_rollout_sha256']==updates[0]['first_rollout_sha256'])==(repeat=='replay'),'Invalid RNG replay or repeat')
    # Replayed nodes must use the same trained actors, not merely produce similar scores.
    for q in curve[1:]:
        b=q['budget'];new=full/f'actor-{b}.pt';require(sha256(new)==q['actor_sha256'],'Changed new actor')
        if repeat=='replay' and b in prior:
            fixed=old/new.name;require(sha256(fixed)==prior[b]['actor_sha256'],'Changed reference actor')
            if q['actor_sha256']!=prior[b]['actor_sha256']:
                x=torch.load(new,map_location='cpu',weights_only=True);y=torch.load(fixed,map_location='cpu',weights_only=True);require(x.keys()==y.keys() and all(torch.equal(x[k],y[k]) for k in x),'Replay diverged at '+str(b))
            replayed+=1
    cell=next(c for c in p['cells'] if c['cell']==target);proto=dict(p,eval_seed_offset=PANELS[1]);src=m['sources'][f'{arm}-s{seed}']
    for q in curve:
        b=q['budget']; checkpoint=full/f'actor-{b}.pt' if b else Path(src['checkpoint']); state=torch.load(checkpoint,map_location='cpu',weights_only=True);folder=fresh_directory(out/f'panel2-{b}')
        evaluate_body_cells(proto,dict(env=str(ROOT/p['eval_env']),cells=[cell]),seed,arm,folder,port,state if b else state['Policy'])
        second,=rows(folder/'cells.csv');first=(full if b else result(s,'zero',arm,seed,target))/f'eval-{b}'
        for offset,score,scored in ((PANELS[0],q,first),(PANELS[1],second,folder)):
            counts={k:int(score[k]) for k in ('episodes','success','fall','timeout')};require(counts['episodes']==100==sum(counts[k] for k in ('success','fall','timeout')),'Unbalanced frozen scores')
            record.append(dict(repeat=repeat,arm=arm,target=target,seed=seed,train_rng=seed+p['train_seed_offset'],eval_rng=seed+offset,budget=b,actual=q['transitions'],source_sha256=src['sha256'],actor_sha256=q.get('actor_sha256',src['sha256']),episode_sha256=sha256(scored/target/'episodes.csv'),**counts))
    save_csv(out/'curve.csv',record);save_json(out/'receipt.json',dict(replayed_nodes=replayed,first_rollout=updates[0]['first_rollout_sha256'],actual=curve[-1]['transitions'],n_ppo=sum(u['ppo_updates'] for u in updates),panels=PANELS))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase', choices=['worker'])
    cli.add_argument('--study', type=Path, required=True)
    cli.add_argument('--repeat', choices=REPEATS, required=True)
    cli.add_argument('--target', choices=CELLS, required=True)
    cli.add_argument('--seed', type=int, choices=range(3), required=True)
    cli.add_argument('--arm', choices=METHODS, required=True)
    cli.add_argument('--port', type=int, required=True)
    a=cli.parse_args()
    work(a.study.resolve(), a.repeat, a.arm, a.seed, a.target, a.port)
