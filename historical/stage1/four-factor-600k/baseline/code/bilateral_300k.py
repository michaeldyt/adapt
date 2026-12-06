"""Paired two- versus four-factor Walker confirmation on Windows."""
import argparse
import csv
import ctypes
import hashlib
import json
import msvcrt
import random
import sys
import time
import traceback
import zipfile
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

METHODS = ("uniform", "plr", "plr-sharp", "weak-region")
SEEDS = (701, 702, 703)
GROUPS = ("id", "body", "terrain", "joint")
NAME = "walker-bilateral-300k-v2"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint(batch, model):
    return batch.ROOT / "results" / model["source"] / "Walker" / f"Walker-{model['step']}.pt"


def design():
    rng = random.Random(462911)
    def strata(lo, hi, n):
        v = [round(lo + (hi-lo)*(i+rng.random())/n, 6) for i in range(n)]
        rng.shuffle(v)
        return v
    terrains = list(zip(strata(5,7,2), strata(.15,.45,2)))
    terrains += list(zip(strata(7.2,8.5,4), strata(.075,.14,2) + strata(.46,.525,2)))
    cases = []
    for i, (slope, friction) in enumerate(terrains):
        for left, right in ((1,1), (.7,.7), (1.3,1.3), (.7,1.3), (1.3,.7)):
            group = ("id" if left == 1 else "body") if i < 2 else ("terrain" if left == 1 else "joint")
            cases.append(dict(id=len(cases), terrain=i, group=group, values=[slope, friction, 1,1,1,left,right]))
    return dict(methods=list(METHODS), seeds=list(SEEDS), steps=300000, cases=cases, episodes=100,
                design_seed=462911, primary="joint", validation=[[5.75,.24,1,1,1,.88,1.12],
                [6.65,.38,1,1,1,1.14,.86]], validation_steps=[100000,200000,300000])


def run(batch, cell, pool):
    root = batch.BATCH
    def load(name):
        return batch.read(root / name) if (root / name).exists() else {}
    resource = batch.ROOT / "Project/Assets/ML-Agents/Examples/Walker/Resources/WalkerBilateralBandV2.json"
    if not resource.exists():
        with resource.open("x") as stream:
            json.dump(pool, stream, separators=(",", ":"))
    batch.require(batch.read(resource) == pool, "Training resource changed")
    plan = design()
    plan["pool_sha256"] = sha(resource)
    pairs = {tuple(c["values"][:2]) for c in plan["cases"]}
    avoid = {tuple(level["values"][:2]) for level in pool["levels"]}
    def scan(obj):
        if isinstance(obj, list):
            if len(obj) in (2,7) and all(type(v) in (int,float) for v in obj):
                avoid.add(tuple(obj[:2]))
            else:
                for item in obj:
                    scan(item)
        elif isinstance(obj, dict):
            for item in obj.values():
                scan(item)
    for file in batch.RUNS.glob("*/plan.json"):
        if file.parent != root:
            scan(batch.read(file))
    batch.require(len(pairs)==6 and not pairs.intersection(avoid), "Overlapping terrain")
    batch.require(load("plan.json") in ({},plan), "Locked plan changed")
    batch.save("plan.json", plan)
    state, models = load("attempts.json"), load("models.json")
    original = batch.read(batch.RUNS / "walker-formal-300k-v1/models.json")
    for key, model in original.items():
        batch.require(sha(checkpoint(batch, model)) == model["sha256"], key)
        models["two/"+key] = model
    batch.require(len(original) == 12, "Incomplete two-factor panel")
    retries = load("retries.json")
    def retry(key, operation):
        for attempt in range(3):
            try:
                return operation()
            except (RuntimeError, OSError) as error:
                retries.setdefault(key, []).append(dict(run=state.get(key), error=str(error)))
                batch.save("retries.json", retries)
                if attempt == 2:
                    raise
                time.sleep(4)
    for seed in SEEDS:
        for method in METHODS:
            key = f"four/{method}/{seed}"
            train_key = key + "/train"
            source = retry(train_key, lambda: batch.launch(train_key, ["train",batch.TERRAIN,"--bilateral-band",
                           "--dynamics-context","--seed",seed,"--steps",300000,"--alpha",.2,"--sampler",method,
                           "--checkpoint-interval",100000,"--keep-checkpoints",5], state))
            folder = batch.RUNS / source
            meta = batch.read(folder / "run.json")
            batch.require((meta["seed"],meta["sampler"],meta["steps"],meta["device"],meta["bilateral_band"],
                           meta["alpha"],meta["resume_from"],meta["from_run"]) == (seed,method,300000,"cpu",True,.2,None,None), key)
            seen = set()
            with (folder / "episodes.csv").open(newline="") as stream:
                for row in csv.DictReader(stream):
                    index = int(row["joint_level_id"])
                    batch.require(0 <= index < 64 and all(abs(float(row[col])-v)<=.00011 for col,v in
                                  zip(batch.FIELDS,pool["levels"][index]["values"])), key)
                    seen.add(index)
            batch.require(seen == set(range(64)), key)
            steps = sorted(int(p.stem.split("-")[-1]) for p in (batch.ROOT / "results" / source / "Walker").glob("Walker-*.pt"))
            batch.require(300000 <= steps[-1] < 301000, key)
            model = dict(source=source, step=steps[-1], checkpoints=steps)
            model["sha256"] = sha(checkpoint(batch, model))
            models[key] = model
            batch.save("models.json", models)
    for phase, panel in (("validation",load("validation.json")), ("formal",load("cells.json"))):
        filename = "validation.json" if phase == "validation" else "cells.json"
        for key, model in models.items():
            seed = int(key.split("/")[-1])
            if phase == "validation":
                if not key.startswith("four/"):
                    continue
                checks = [(min(model["checkpoints"],key=lambda s:abs(s-t)) if t<300000 else model["step"],
                           i, values) for t in plan["validation_steps"] for i,values in enumerate(plan["validation"])]
                batch.require(all(abs(checks[i*2][0]-t)<1000 for i,t in enumerate(plan["validation_steps"])),key)
            else:
                checks = [(model["step"], c["id"], c["values"]) for c in plan["cases"]]
            for step,i,values in checks:
                name = f"{phase}/{key}/{step}/{i}"
                result = retry(name, lambda: cell(name,model["source"],seed,step,values,state))
                panel[name] = result
                batch.save(filename,panel)
    return export(batch,plan,models,load("cells.json"),load("validation.json"),resource)


def export(batch,plan,models,cells,validation,resource):
    root = batch.BATCH
    batch.require((len(models),len(cells),len(validation)) == (24,720,72),"Incomplete panel")
    scores = {}
    for key,model in models.items():
        groups = {g:[] for g in GROUPS}
        for c in plan["cases"]:
            r = cells[f"formal/{key}/{model['step']}/{c['id']}"]
            groups[c["group"]].append(r["success"])
        rates = {g:mean(v) for g,v in groups.items()}
        scores[key] = dict(rates,drop=rates["id"]-rates["joint"])
    paired = {m:[scores[f"four/{m}/{s}"]["joint"]-scores[f"two/{m}/{s}"]["joint"] for s in SEEDS] for m in METHODS}
    batch.save("statistics.json",dict(per_seed=scores,paired_joint_gain_pp=paired))
    lines = ["# Walker 左右腿四因素实验 V2","",
             "统一预算为每模型 30 万步，四种方法、三个配对种子。成功率按条件和种子等权。"
             "主指标为 4 块陌生地形与 4 种越界身体的 16 个组合。每格 100 回合。","",
             "|训练组|方法|ID %|仅身体越界 %|仅地形越界 %|联合越界 % ± 种子标准差|ID 到联合下降 pp|",
             "|---|---|---:|---:|---:|---:|---:|"]
    for arm in ("two","four"):
        means = {}
        for m in METHODS:
            rows = [scores[f"{arm}/{m}/{s}"] for s in SEEDS]
            avg = {g:mean(r[g] for r in rows) for g in (*GROUPS,"drop")}
            means[m] = avg["joint"]
            sd = stdev(r["joint"] for r in rows)
            lines.append(f"|{arm}|{m}|{avg['id']:.2f}|{avg['body']:.2f}|{avg['terrain']:.2f}|"
                         f"{avg['joint']:.2f} ± {sd:.2f}|{avg['drop']:.2f}|")
        best = max(METHODS[:-1],key=means.get)
        batch.save(arm+"-comparison.json",dict(best_baseline=best,means=means,weak_gain_pp=means["weak-region"]-means[best]))
    lines += ["","|四因素减双因素，联合成功率变化 pp|701|702|703|平均|","|---|---:|---:|---:|---:|"]
    for m,diffs in paired.items():
        lines.append("|"+m+"|"+"|".join(f"{v:+.2f}" for v in [*diffs,mean(diffs)])+"|")
    for arm in ("two","four"):
        comp=batch.read(root/(arm+"-comparison.json"))
        lines += ["", f"{arm} 组 Weak-Region 相对最强 baseline {comp['best_baseline']} 的差值为 {comp['weak_gain_pp']:+.2f} pp。"]
    lines += ["","|四因素验证成功率，两条件、三种子均值|10 万|20 万|30 万|","|---|---:|---:|---:|"]
    for m in METHODS:
        curves = [[r["success"] for k,r in validation.items() if k.split("/")[2]==m and abs(r["step"]-t)<1000]
                  for t in plan["validation_steps"]]
        batch.require(all(len(values)==6 for values in curves),m)
        lines.append("|"+m+"|"+"|".join(f"{mean(v):.2f}" for v in curves)+"|")
    lines += ["","三种子和两条验证条件只支持对本轮固定预算及所测范围作判断。细分身体条件见 plan.json 和 cells.json。"]
    (root/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    (root/"RECIPE.md").write_text(
        "# Walker 双因素与左右腿四因素比较\n\n从相同 flat-foundation-v1 初始化。双因素复用 V1 十二个模型；"
        "四因素重新训练十二个，同预算和种子。训练坡度 5–7 度、摩擦 0.15–0.45。四因素另给左右腿各配 0.8–1.2 倍质量，"
        "阻尼和双臂固定。训练池 64 个条件，轻重四种配对各 16 个。Weak-Region 沿用地形四分区。\n\n"
        "正式评测先锁定 plan.json 的 30 个条件，验证独立。使用正式 recipe-v21 的 Unity 项目与 Walker Python 环境。"
        "从 V1 正式工作区还原时依次应用 left_leg_range.patch、three_factor_pool.patch、bilateral_300k.patch；"
        "交付包中附有运行时脚本和最终 Unity 采样器。使用已归档 V1 训练运行和 checkpoint，"
        "运行 python bilateral_300k.py RECIPE_ROOT --notify。断点核对已完成单元，未完成训练从头重试。"
        "models.json 列出 checkpoint 标识与 SHA-256；逐回合记录在归档 episodes/ 下。\n",encoding="utf-8")
    files = {p.name:p for p in root.iterdir() if p.suffix in (".json",".md")}
    files[resource.name] = resource
    for p in (Path(__file__),*Path(__file__).parent.glob("*leg*patch"),Path(__file__).with_name("three_factor_pool.patch"),
              Path(__file__).with_name("bilateral_300k.patch"),batch.HERE/"run.py",batch.HERE/"budget_probe.py",
              batch.HERE/"heldout_batch.py",batch.HERE/"learn.py",batch.HERE/"terrain_pools.py",
              resource.parent.parent/"Scripts/WalkerAgent.JointPool.cs"):
        files["code/"+p.name] = p
    for key,model in models.items():
        files["models/"+key+"/"+checkpoint(batch,model).name] = checkpoint(batch,model)
        folder = batch.RUNS / model["source"]
        for name in ("episodes.csv","run.json","configuration.yaml","summary.json"):
            files[f"models/{key}/{name}"]=folder/name
    files["foundation/checkpoint.pt"] = Path(batch.read(folder/"run.json")["foundation"])
    for k,v in {**cells,**validation}.items():
        files[f"episodes/{k}.csv"]=batch.RUNS/v["run"]/"episodes.csv"
    partial=root/"delivery.partial"
    with zipfile.ZipFile(partial,"w",zipfile.ZIP_DEFLATED) as z:
        for name,path in files.items():
            z.write(path,name)
    with zipfile.ZipFile(partial) as z:
        batch.require(set(z.namelist())==set(files) and z.testzip() is None,"ZIP verification failed")
    partial.replace(root/"delivery.zip")
    return root/"REPORT.md"


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe_root",type=Path)
    parser.add_argument("--notify",action="store_true")
    args=parser.parse_args()
    sys.path.insert(0,str(args.recipe_root.resolve()/"experiments/residual"))
    from budget_probe import batch,cell
    from terrain_pools import bilateral_asset
    batch.BATCH=batch.RUNS/NAME
    batch.BATCH.mkdir(exist_ok=True)
    try:
        with (batch.BATCH/"batch.lock").open("a+b") as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            report=run(batch,cell,bilateral_asset())
        print(report,flush=True)
        if args.notify:
            # Keep the batch process independent of how long the dialog stays open.
            import subprocess
            subprocess.Popen([sys.executable,"-c","import ctypes,sys; ctypes.windll.user32.MessageBoxW(0,sys.argv[1],'Walker V2',0x10040)",f"实验完成，交付包已校验。\n{report}"],creationflags=subprocess.CREATE_NO_WINDOW)
    except Exception:
        (batch.BATCH/"last-error.log").write_text(traceback.format_exc(),encoding="utf-8")
        raise
