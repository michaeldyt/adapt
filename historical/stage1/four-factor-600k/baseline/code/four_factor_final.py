"""Run four-factor Stage 1 confirmation after the paired budget diagnostic."""
import argparse
import csv
import json
import msvcrt
import random
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

from bilateral_300k import METHODS, SEEDS, checkpoint, sha


def design():
    rng = random.Random(462922)
    def sample(lo, hi, n):
        vals = [round(lo + (hi-lo)*(i+rng.random())/n, 6) for i in range(n)]
        rng.shuffle(vals)
        return vals
    terrains = list(zip(sample(5,7,2), sample(.15,.45,2)))
    terrains += list(zip(sample(7.2,8.5,4), sample(.075,.14,2)+sample(.46,.525,2)))
    cases = []
    def add(group, terrain, left=1, right=1):
        cases.append(dict(id=len(cases), group=group, terrain=terrain,
                          values=[*terrains[terrain],1,1,1,left,right]))
    add("id",0)
    add("id",1)
    for i in (2,5):
        add("terrain",i)
    for i in range(2,6):
        for legs in (((.7,.7),(1.3,1.3)) if i in (2,5) else ((.7,1.3),(1.3,.7))):
            add("joint",i,*legs)
    return dict(design_seed=462922,cases=cases,methods=list(METHODS),seeds=list(SEEDS),
                steps=600000,episodes=100,primary="joint",
                switch_rule="Weak mean exceeds strongest baseline mean and wins >=2 paired seeds against that baseline.",
                target_pp=10)


def train(batch,method,seed,state,pool):
    key = f"{method}/{seed}"
    run = batch.launch(key+"/train",["train",batch.TERRAIN,"--bilateral-band","--dynamics-context",
                       "--method","residual","--seed",seed,"--alpha",.2,"--steps",600000,
                       "--sampler",method,"--checkpoint-interval",300000,"--keep-checkpoints",4],state)
    folder = batch.RUNS/run
    m = batch.read(folder/"run.json")
    batch.require((m["sampler"],m["seed"],m["steps"],m["alpha"],m["bilateral_band"],m["device"],m["from_run"],
                   m["resume_from"])==(method,seed,600000,.2,True,"cpu",None,None),key)
    seen = set()
    with (folder/"episodes.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            i=int(row["joint_level_id"])
            batch.require(0<=i<64 and all(abs(float(row[col])-v)<.00011 for col,v in
                         zip(batch.FIELDS,pool["levels"][i]["values"])),key)
            seen.add(i)
    batch.require(len(seen)==64,key)
    files=(batch.ROOT/"results"/run/"Walker").glob("Walker-*.pt")
    step=max(int(p.stem.split("-")[-1]) for p in files)
    batch.require(600000<=step<601000,key)
    model=dict(source=run,step=step)
    model["sha256"]=sha(checkpoint(batch,model))
    return model


def finish(batch,plan,models,cells,diagnostic,resource):
    root=batch.BATCH
    per_seed={}
    for key,model in models.items():
        groups={name:[] for name in ("id","terrain","joint")}
        for c in plan["cases"]:
            r=cells[f"{key}/{c['id']}"]
            with (batch.RUNS/r["run"]/"episodes.csv").open(newline="") as f:
                counts=Counter(row["outcome"] for row in csv.DictReader(f))
            batch.require(sum(counts.values())==100 and all(r[k]==counts[k] for k in ("success","fall","timeout")),key)
            groups[c["group"]].append(counts["success"])
        rates={g:mean(v) for g,v in groups.items()}
        per_seed[key]=dict(rates,drop=rates["id"]-rates["joint"])
    means={m:{g:mean(per_seed[f"{m}/{s}"][g] for s in SEEDS) for g in ("id","terrain","joint","drop")} for m in METHODS}
    best=max(METHODS[:-1],key=lambda m:means[m]["joint"])
    diffs=[per_seed[f"weak-region/{s}"]["joint"]-per_seed[f"{best}/{s}"]["joint"] for s in SEEDS]
    gain=mean(diffs)
    switch=gain>0 and sum(d>0 for d in diffs)>=2
    batch.save("statistics.json",dict(per_seed=per_seed,means=means,best_baseline=best,paired_diff=diffs,
                                     gain_pp=gain,switch=switch,target_met=gain>=10))
    lines=["# Stage 1 四因素终测","",
           ("建议 Stage 2 使用四因素 Weak-Region 候选模型。" if switch else "建议 Stage 2 沿用早上的双因素 V1。"),
           "",f"Weak-Region 相对最强基线 {best} 的联合越界成功率差值为 {gain:+.2f} 个百分点。"
           f"按 701、702、703 排列的差值为 {', '.join(f'{d:+.2f}' for d in diffs)}。"
           f"相对最强基线提升 10 个百分点的目标{'已达到' if gain>=10 else '未达到'}。","",
           "| 方法 | ID % | 仅地形越界 % | 联合越界 % ± 种子 SD | ID 到联合下降 pp | 701 联合 % | 702 | 703 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m,v in means.items():
        joint=[per_seed[f"{m}/{s}"]["joint"] for s in SEEDS]
        lines.append(f"| {m} | {v['id']:.2f} | {v['terrain']:.2f} | {v['joint']:.2f} ± {stdev(joint):.2f} | "
                     f"{v['drop']:.2f} | "+" | ".join(f"{x:.2f}" for x in joint)+" |")
    lines.extend(["","每模型从同一平地基础策略训练 60 万步，测试 12 个条件、每条件 100 回合。"
                  "主指标为 8 个联合越界条件等权成功率，三个训练种子等权。"
                  "本次比较适用于四因素训练下四种采样策略。V1 的测试范围和预算不同。","",
                  "独立预算诊断见 diagnostic/REPORT.md。诊断集用于筛查 seed 701，终测条件在正式评测前锁定。"])
    (root/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    (root/"RECIPE.md").write_text(
        "# Stage 2 交接\n\n先读 REPORT.md。plan.json 保存 12 个终测条件和切换规则；models.json 按方法和训练种子"
        "索引精确 checkpoint、步数和 SHA-256。模型使用冻结平地 foundation 与 8 维条件残差策略，alpha=0.2。"
        "训练池含 64 组条件，坡度 5–7 度，摩擦 0.15–0.45，双腿质量各 0.8–1.2 倍，双臂与阻尼固定。"
        "Weak-Region 的四个区按 6 度和 0.30 地形阈值划分。\n\n"
        "在已有 recipe-v21 工作区、相同 Walker 环境中，先运行 bilateral_600k.py RECIPE_ROOT，"
        "再运行 four_factor_final.py RECIPE_ROOT。复用模型时按 models.json 定位 results/RUN/Walker/Walker-STEP.pt，"
        "使用 run.py evaluate WalkerFrictionStandard --dynamics-context --method residual --alpha 0.2 "
        "--from-run RUN --from-step STEP --seed SEED --episodes 100，并依 plan.json 指定 --slope、--friction、"
        "--damper-scale、--mass-scale。原训练 run.json、configuration.yaml 和逐回合记录随包交付。"
        "此包依赖正式 Unity 项目及对应 Python 环境。\n",encoding="utf-8")
    files={name:root/name for name in ("REPORT.md","RECIPE.md","models.json","statistics.json","plan.json","cells.json")}
    for name in ("REPORT.md","scores.json","screen.json","plan.json","cells.json"):
        files["diagnostic/"+name]=diagnostic/name
    for k,r in batch.read(diagnostic/"cells.json").items():
        files[f"diagnostic/episodes/{k}.csv"]=batch.RUNS/r["run"]/"episodes.csv"
    for key,m in models.items():
        pt=checkpoint(batch,m)
        batch.require(sha(pt)==m["sha256"],key)
        folder=batch.RUNS/m["source"]
        files[f"models/{key}/{pt.name}"]=pt
        for name in ("configuration.yaml","run.json","episodes.csv","summary.json"):
            files[f"models/{key}/{name}"]=folder/name
    for key,r in cells.items():
        files[f"episodes/{key}.csv"]=batch.RUNS/r["run"]/"episodes.csv"
    files["foundation/checkpoint.pt"]=Path(batch.read(folder/"run.json")["foundation"])
    files[resource.name]=resource
    for p in (Path(__file__),Path(__file__).with_name("bilateral_600k.py"),Path(__file__).with_name("bilateral_300k.py"),
              batch.HERE/"run.py",batch.HERE/"heldout_batch.py",batch.HERE/"budget_probe.py",batch.HERE/"terrain_pools.py",
              batch.HERE/"learn.py",resource.parent.parent/"Scripts/WalkerAgent.JointPool.cs"):
        files["code/"+p.name]=p
    partial=root/"delivery.partial"
    with zipfile.ZipFile(partial,"w",zipfile.ZIP_DEFLATED) as z:
        for name,p in files.items():
            z.write(p,name)
    with zipfile.ZipFile(partial) as z:
        batch.require(z.testzip() is None and set(z.namelist())==set(files),"Invalid archive")
    partial.replace(root/"delivery.zip")
    handoff=Path(__file__).parent/"stage1_final_600k"
    handoff.mkdir(exist_ok=True)
    for name in ("REPORT.md","RECIPE.md","delivery.zip","plan.json","statistics.json"):
        shutil.copy2(root/name,handoff/name)
    batch.require(sha(handoff/"delivery.zip")==sha(root/"delivery.zip"),"Handoff copy mismatch")
    return handoff


def run(batch,cell):
    root=batch.BATCH
    diagnostic=batch.RUNS/"walker-bilateral-600k-budget-v1"
    resource=batch.ROOT/"Project/Assets/ML-Agents/Examples/Walker/Resources/WalkerBilateralBandV2.json"
    plan=design()
    plan["pool_sha256"]=sha(resource)
    prior=batch.read(diagnostic/"plan.json")
    batch.require(plan["pool_sha256"]==prior["pool_sha256"],"Pool mismatch")
    previous=batch.read(batch.RUNS/"walker-bilateral-300k-v2/plan.json")
    pool=batch.read(resource)
    old={tuple(v[:2]) for v in prior["cases"]} | {tuple(c["values"][:2]) for c in previous["cases"]+pool["levels"]}
    batch.require(all(tuple(c["values"][:2]) not in old for c in plan["cases"]),"Terrain overlap")
    if (root/"plan.json").exists():
        batch.require(batch.read(root/"plan.json")==plan,"Plan differs")
    batch.save("plan.json",plan)
    print("Plan locked. Waiting for the six diagnostic models.",flush=True)
    while not (diagnostic/"delivery.zip").exists():
        # Check the existing worker's lock; recover an interrupted diagnostic in place.
        with (diagnostic/"batch.lock").open("a+b") as lock:
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            except OSError:
                running=True
            else:
                running=False
        if running:
            time.sleep(30)
        elif not (diagnostic/"delivery.zip").exists():
            subprocess.run([sys.executable,str(Path(__file__).with_name("bilateral_600k.py")),str(batch.ROOT)],check=True)
    imported=batch.read(diagnostic/"models.json")
    state=batch.read(root/"attempts.json") if (root/"attempts.json").exists() else {}
    models={}
    for s in SEEDS:
        for m in METHODS:
            key=f"{m}/{s}"
            model=imported.get(key+"/600000")
            if m in ("uniform","weak-region"):
                batch.require(model and sha(checkpoint(batch,model))==model["sha256"],key)
            else:
                model=train(batch,m,s,state,pool)
            models[key]=model
            batch.save("models.json",models)
    cells={}
    for key,m in models.items():
        for c in plan["cases"]:
            k=f"{key}/{c['id']}"
            cells[k]=cell(k,m["source"],int(key.split("/")[1]),m["step"],c["values"],state)
            batch.save("cells.json",cells)
    batch.require(len(models)==12 and len(cells)==144,"Incomplete final")
    return finish(batch,plan,models,cells,diagnostic,resource)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    sys.path.insert(0,str(args.root.resolve()/"experiments/residual"))
    from budget_probe import batch,cell
    batch.BATCH=batch.RUNS/"walker-four-factor-final-600k"
    batch.BATCH.mkdir(exist_ok=True)
    with (batch.BATCH/"batch.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        for attempt in range(3):
            try:
                package=run(batch,cell)
                break
            except (OSError,RuntimeError,subprocess.CalledProcessError):
                (batch.BATCH/f"error-{attempt+1}.log").write_text(traceback.format_exc(),encoding="utf-8")
                if attempt==2:
                    raise
    print(package,flush=True)
    subprocess.Popen([sys.executable,"-c","import ctypes,sys;ctypes.windll.user32.MessageBoxW(0,sys.argv[1],'Walker Stage 1',0x10040)",
                      f"Stage 1 四因素终测完成。报告和交付包已校验。\n{package}"],creationflags=subprocess.CREATE_NO_WINDOW)
