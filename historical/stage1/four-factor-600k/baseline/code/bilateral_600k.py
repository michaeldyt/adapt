"""Overnight paired Walker budget diagnostic. Uses the recipe-v21 Unity workspace."""
import argparse
import csv
import json
import msvcrt
import sys
import traceback
import zipfile
from pathlib import Path
from statistics import mean

from bilateral_300k import sha


METHODS = ("uniform", "weak-region")
CASES = [[s,f,1,1,1,l,r] for s,f,bodies in (
    (7.41,.096,((.7,.7),(1.3,1.3))),
    (8.22,.124,((.7,1.3),(1.3,.7))),
    (7.63,.482,((.7,1.3),(1.3,.7))),
    (8.39,.509,((.7,.7),(1.3,1.3)))) for l,r in bodies]


def run(batch, cell):
    root = batch.BATCH
    def load(name):
        path = root / name
        return batch.read(path) if path.exists() else {}

    previous = batch.read(batch.RUNS / "walker-bilateral-300k-v2/plan.json")
    pool = batch.ROOT / "Project/Assets/ML-Agents/Examples/Walker/Resources/WalkerBilateralBandV2.json"
    levels = batch.read(pool)["levels"]
    batch.require(sha(pool) == previous["pool_sha256"], "V2 training pool changed")
    old = {tuple(c["values"][:2]) for c in previous["cases"]+levels}
    batch.require(all(tuple(c[:2]) not in old for c in CASES), "Non-independent panel")
    plan = dict(methods=list(METHODS), seeds=[701,702,703], checkpoints=[300000,600000],
                cases=CASES, episodes=100, pool_sha256=sha(pool),
                continuation="Seed 701 Weak gain >= 5pp OR (gain > 0 and final Weak > Uniform).")
    batch.require(load("plan.json") in ({},plan), "Locked plan changed")
    batch.save("plan.json", plan)
    state, models, cells = load("attempts.json"), load("models.json"), load("cells.json")
    scores = {}
    for seed in plan["seeds"]:
        scores[seed] = {}
        for method in METHODS:
            key = f"{method}/{seed}"
            source = batch.launch(key+"/train", ["train",batch.TERRAIN,"--bilateral-band","--dynamics-context",
                                  "--method","residual","--seed",seed,"--alpha",.2,"--steps",600000,
                                  "--checkpoint-interval",300000,"--keep-checkpoints",4,"--sampler",method], state)
            folder = batch.RUNS / source
            meta = batch.read(folder/"run.json")
            batch.require((meta["seed"],meta["sampler"],meta["bilateral_band"],meta["steps"],meta["device"],
                           meta["alpha"],meta["resume_from"],meta["from_run"]) ==
                          (seed,method,True,600000,"cpu",.2,None,None),key)
            seen = set()
            with (folder/"episodes.csv").open(newline="") as stream:
                for row in csv.DictReader(stream):
                    index = int(row["joint_level_id"])
                    batch.require(0 <= index < 64 and all(abs(float(row[col])-v)<.00011
                                  for col,v in zip(batch.FIELDS,levels[index]["values"])),key)
                    seen.add(index)
            batch.require(len(seen)==64,key)
            model_dir = batch.ROOT/"results"/source/"Walker"
            steps = sorted(int(p.stem.split("-")[-1]) for p in model_dir.glob("Walker-*.pt"))
            scores[seed][method] = {}
            for target in plan["checkpoints"]:
                step = steps[-1] if target == 600000 else min(steps,key=lambda s:abs(s-target))
                batch.require(abs(step-target)<1000 and steps[-1]>=600000,key)
                model_key = f"{key}/{target}"
                pt = model_dir/f"Walker-{step}.pt"
                models[model_key] = dict(source=source,step=step,sha256=sha(pt))
                batch.save("models.json",models)
                successes = []
                for i,values in enumerate(CASES):
                    name = f"{model_key}/{i}"
                    result = cell(name,source,seed,step,values,state)
                    cells[name] = result
                    batch.save("cells.json",cells)
                    successes.append(result["success"])
                scores[seed][method][target] = mean(successes)
        batch.save("scores.json",scores)
        weak = scores[seed]["weak-region"]
        if seed == 701:
            gain = weak[600000]-weak[300000]
            extend = gain >= 5 or (gain > 0 and weak[600000] > scores[seed]["uniform"][600000])
            batch.save("screen.json",dict(seed=701,gain_pp=gain,extend=extend))
            if not extend:
                break
    lines = ["# Four-factor Walker budget diagnostic","","Success across eight locked OOD cases, 100 episodes each.",
             "Seed 701 is the screening seed. Seeds 702 and 703 run only if the locked screen passes.","",
             "| Seed | Method | 300k % | 600k % | Change pp |","|---|---|---:|---:|---:|"]
    for seed,row in scores.items():
        for method,rates in row.items():
            lines.append(f"| {seed} | {method} | {rates[300000]:.2f} | {rates[600000]:.2f} | {rates[600000]-rates[300000]:+.2f} |")
    (root/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    with zipfile.ZipFile(root/"delivery.partial","w",zipfile.ZIP_DEFLATED) as z:
        for name in ("REPORT.md","scores.json","plan.json","models.json","screen.json","cells.json"):
            z.write(root/name,name)
        z.write(pool,pool.name)
        z.write(Path(__file__),Path(__file__).name)
        z.write(Path(__file__).with_name("bilateral_300k.py"),"bilateral_300k.py")
        z.write(Path(meta["foundation"]),"foundation/checkpoint.pt")
        for key,m in models.items():
            pt=batch.ROOT/"results"/m["source"]/"Walker"/f"Walker-{m['step']}.pt"
            batch.require(sha(pt)==m["sha256"],key)
            z.write(pt,f"models/{key}/{pt.name}")
            z.write(batch.RUNS/m["source"]/"configuration.yaml",f"models/{key}/configuration.yaml")
        for name,c in cells.items():
            z.write(batch.RUNS/c["run"]/"episodes.csv",f"episodes/{name}.csv")
    with zipfile.ZipFile(root/"delivery.partial") as z:
        batch.require(z.testzip() is None and len(cells)==32*len(scores),"Invalid delivery")
    (root/"delivery.partial").replace(root/"delivery.zip")
    print(root/"REPORT.md",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe_root",type=Path)
    args=parser.parse_args()
    sys.path.insert(0,str(args.recipe_root.resolve()/"experiments/residual"))
    from budget_probe import batch,cell
    batch.BATCH=batch.RUNS/"walker-bilateral-600k-budget-v1"
    batch.BATCH.mkdir(exist_ok=True)
    with (batch.BATCH/"batch.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        for attempt in range(3):
            try:
                run(batch,cell)
                break
            except (OSError,RuntimeError):
                (batch.BATCH/f"error-{attempt+1}.log").write_text(traceback.format_exc(),encoding="utf-8")
                if attempt==2:
                    raise
