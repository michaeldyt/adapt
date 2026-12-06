"""Re-estimate T70 without interpolating a noisy/nonmonotone success curve or treating episodes as seeds."""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean,median

from adapt_study import rows
from experiment import ROOT,fresh_directory,require,save_csv,save_json
from uphill_dense_retest import BLOCK,CELLS,DENSE_END,METHODS,PANELS,REPEATS,load


def first(points, rule, coarse):
    # points: (nominal budget, actual transitions, successes, episodes).
    def good(i):return 10*i[2]>=7*i[3]
    table={x[0]:x for x in points}; dense=[x for x in points if x[0]<=DENSE_END]
    if rule=='coarse-two':
        seq=[table[k] for k in coarse]; pairs=((a,b,[a,b]) for a,b in zip(seq,seq[1:]))
    elif rule=='dense-two':pairs=((a,b,[a,b]) for a,b in zip(dense,dense[1:]))
    else:
        require(rule in ('lag16k-two','lag16k-all'),'Unknown rule');span=16384//BLOCK
        pairs=((a,dense[i+span],dense[i:i+span+1] if rule=='lag16k-all' else [a,dense[i+span]]) for i,a in enumerate(dense[:-span]))
    for a,b,test in pairs:
        if all(good(x) for x in test):return dict(hit=a[1],confirmed=b[1],hit_budget=a[0],hit_pct=100*a[2]/a[3],confirm_pct=100*b[2]/b[3])
    return dict.fromkeys(('hit','confirmed','hit_budget','hit_pct','confirm_pct'))


def censmed(vals):
    valid=sorted(v for v in vals if v is not None);return valid[len(vals)//2] if len(valid)>len(vals)//2 else None


def summarize(study,out):
    design=load(study/'design.json');old=design['coarse_budgets'];grid=sorted(set(old)|set(range(0,DENSE_END+1,BLOCK)));curves=[];hits=[];paired=[];summ=[];counts=defaultdict(int);zero={}
    hist=rows(ROOT/'docs/four_axis_curves.csv');previous=rows(ROOT/'repro/runtime/archived_dense_thresholds.csv')
    holdout=[];areas=[]
    for repeat,t,s,m in product(REPEATS,CELLS,range(3),METHODS):
        d=study/repeat/'jobs'/f'{m}-s{s}-{t}';rr=rows(d/'curve.csv');receipt=load(d/'receipt.json');require(load(d/'exit.json')['code']==0 and receipt['n_ppo']==3381 and receipt['actual']==262150 and receipt['replayed_nodes']==(len(old)-1 if repeat=='replay' else 0),'Unverified training run')
        require(len(rr)==2*len(grid),'Incomplete dense curve'); tables=defaultdict(dict); id0=dict(repeat=repeat,target=t,seed=s,arm=m)
        for r in rr:
            b,x,n,sc,er=map(int,(r['budget'],r['actual'],r['episodes'],r['success'],r['eval_rng']));off=er-s
            require(r['target']==t and r['arm']==m and r['repeat']==repeat and int(r['seed'])==s and int(r['train_rng'])==s+REPEATS[repeat] and off in PANELS and b not in tables[off] and n==100==sc+int(r['fall'])+int(r['timeout']) and b<=x<b+10,'Invalid scores')
            if not b:
                k=(m,t,s,off);require(zero.setdefault(k,r['episode_sha256'])==r['episode_sha256'],'Identical source scored differently across adaptation RNGs')
            tables[off][b]=(b,x,sc,n);curves.append(r);counts['eval_episodes']+=n
        pooled=[]
        for b in grid:
            a,q=(tables[off][b] for off in PANELS);require(a[:2]==q[:2],'Panels scored different nodes');pooled.append((*a[:2],a[2]+q[2],200))
        # Threshold-free check: trapezoidal time-average success up to the dense cap.
        dense=[pt for pt in pooled if pt[0]<=DENSE_END]
        area=sum((b[1]-a[1])*(a[2]/a[3]+b[2]/b[3])/2 for a,b in zip(dense,dense[1:]))
        areas.append(dict(**id0,actual_cap=dense[-1][1],nodes=len(dense),time_average_success_pct=100*area/dense[-1][1]))
        for panel,points in [('pooled',pooled),*[(str(off),[tables[off][b] for b in grid]) for off in PANELS]]:
            for rule in ('dense-two','coarse-two','lag16k-two','lag16k-all'):
                hits.append(dict(**id0,panel=panel,rule=rule,episodes_per_node=points[0][3],**first(points,rule,old)))
            # A pair selected as passing in one 100-episode panel was never selected on its partner.
            if panel!='pooled':
                off=int(panel);other,=(p for p in PANELS if p!=off);b=first(points,'dense-two',old)['hit_budget']
                a,q=(tables[other][k] for k in (b,b+BLOCK)) if b is not None else (None,None)
                holdout.append(dict(**id0,selection_panel=off,holdout_panel=other,selected_budget=b,
                                    first_holdout_success=a[2] if a else None,next_holdout_success=q[2] if q else None,
                                    denominator=100,replicates_both=min(a[2],q[2])>=70 if a else None))
        if repeat=='replay':
            hg=sorted((q for q in hist if q['target']==t and q['arm']==m and int(q['seed'])==s),key=lambda q:int(q['budget']));require([int(q['budget']) for q in hg]==old,'Missing original coarse measurements')
            pts=[tuple(int(q[k]) for k in ('budget','transitions','success','episodes')) for q in hg];h=first(pts,'coarse-two',old);prev,=[q for q in previous if q['arm']==m and q['target']==t and int(q['seed'])==s];require(h['hit']==int(prev['hit70']) and h['confirmed']==int(prev['confirmed70']),'Threshold differs from archived measurement')
            hits.append(dict(**id0,panel='archived',rule='coarse-two',episodes_per_node=50,**h))
        counts['train_transitions']+=receipt['actual'];counts['runs']+=1;counts['replayed_postupdate_nodes']+=receipt['replayed_nodes']
    groups=defaultdict(dict)
    for h in hits:groups[h['repeat'],h['target'],h['panel'],h['rule']][h['arm'],h['seed']]=h
    for (repeat,t,panel,rule),g in groups.items():
        tag=dict(repeat=repeat,target=t,panel=panel,rule=rule);delta=[]
        for s in range(3):
            p,w=[g[m,s] for m in METHODS];both=p['hit'] is not None and w['hit'] is not None;v=p['hit']-w['hit'] if both else None;delta.append(v)
            paired.append(dict(**tag,seed=s,ppo_hit=p['hit'],wm_hit=w['hit'],ppo_confirmed=p['confirmed'],wm_confirmed=w['confirmed'],ppo_minus_wm_hit=v))
        pmed,wmed=[censmed([g[m,s]['hit'] for s in range(3)]) for m in METHODS]
        summ.append(dict(**tag,ppo_median=pmed,wm_median=wmed,median_gap=pmed-wmed if None not in (pmed,wmed) else None,median_paired_saving=median(delta) if None not in delta else None,mean_paired_saving=mean(delta) if None not in delta else None,
                    paired_hits=sum(v is not None for v in delta),**{f'seed{s}_saving':v for s,v in enumerate(delta)}))
    require(counts['runs']==24 and counts['eval_episodes']==24*len(grid)*200,'Unbalanced final matrix'); fresh_directory(out)
    for name,data in [('curves',curves),('hits',hits),('pairs',paired),('thresholds',summ),('holdout',holdout),('areas',areas)]:save_csv(out/f'uphill_dense_{name}.csv',data)
    save_json(out/'uphill_dense_receipt.json',dict(counts,panels=PANELS,coarse_nodes=old,dense_nominal_cap=DENSE_END,dense_interval=BLOCK,original_source_seeds=3,adaptation_rng_per_source=2,unique_zero_panels=len(zero),seed_unit='Paired source policies; target RNG streams repeat the same 3 sources.',saving_sign='PPO minus WM; positive means fewer WM target interactions.'))
    print(dict(counts),flush=True)
    for q in summ:
        if q['panel']=='pooled' and q['rule'] in ('dense-two','coarse-two','lag16k-all'):print(q,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--study',type=Path,required=True);ap.add_argument('--output',type=Path);a=ap.parse_args();summarize(a.study.resolve(),(a.output or a.study/'analysis').resolve())
