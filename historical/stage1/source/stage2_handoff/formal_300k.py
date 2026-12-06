"""Locked, three-seed Walker confirmation study and self-contained evidence export."""
import argparse
import csv
import ctypes
import hashlib
import json
import msvcrt
import random
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path
from statistics import mean, stdev


METHODS = ("uniform", "plr", "plr-sharp", "weak-region")
SEEDS = (701, 702, 703)
PRIMARY = "moderate_compound"
NAME = "walker-formal-300k-v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def design():
    rng = random.Random(462701)
    def paired(lower, upper):
        values = [round(lower + (upper-lower) * (idx+rng.random()) / 2, 6) for idx in range(2)]
        rng.shuffle(values)
        return values
    slopes = [paired(*bounds) for bounds in ((5, 7), (7.2, 8.5), (8.75, 9.5))]
    frictions = [paired(*bounds) for bounds in ((.15, .45), (.075, .14), (.46, .525))]
    cases = []
    for block in range(2):
        for si, slope in enumerate(slopes):
            for fi, friction in enumerate(frictions):
                group = (("id", "friction_only", "friction_only"), ("slope_only", PRIMARY, PRIMARY),
                         ("slope_only", "far_compound", "far_compound"))[si][fi]
                cases.append(dict(id=len(cases), block=block, group=group, slope_band=("id","moderate","far")[si],
                                  friction_band=("id","low","high")[fi], values=[slope[block],friction[block],1,1,1,1,1]))
    return dict(methods=list(METHODS), seeds=list(SEEDS), design_seed=462701, cases=cases, steps=300000,
                episodes_per_cell=100, primary=PRIMARY, target_pp=10, device="cpu",
                verdict="Three-seed mean primary OOD success minus strongest baseline mean >=10pp; no selective stopping.")


def validate_novel(batch, plan):
    pairs = {tuple(case["values"][:2]) for case in plan["cases"]}
    batch.require(len(pairs) == 18, "Duplicate terrain")
    def check(obj):
        if isinstance(obj, dict):
            for item in obj.values():
                check(item)
        elif isinstance(obj, list):
            if len(obj) in (2, 7) and all(isinstance(value, (int,float)) for value in obj):
                batch.require(tuple(obj[:2]) not in pairs, "Overlap with previous terrain")
            else:
                for item in obj:
                    check(item)
    for folder in batch.RUNS.iterdir():
        if folder == batch.BATCH or folder.name.startswith(("frozen-", "train-", "evaluate-")):
            continue
        for name in ("plan.json", "cells.json", "verified-cells.json"):
            if (folder / name).exists():
                check(batch.read(folder / name))


def export(batch, plan, models, cells):
    from math import isclose
    root = batch.BATCH
    groups = ("id", "slope_only", "friction_only", PRIMARY, "far_compound", "all_ood", "low_ood", "high_ood")
    scores = {}
    artifacts = {}
    for key, model in models.items():
        method, seed = key.split("/")
        source, step = model["source"], model["step"]
        folder = batch.RUNS / source
        ck = batch.ROOT / "results" / source / "Walker" / f"Walker-{step}.pt"
        for filename in ("configuration.yaml", "run.json", "episodes.csv", "summary.json"):
            artifacts[f"models/{key}/{filename}"] = folder / filename
        artifacts[f"models/{key}/{ck.name}"] = ck
        score = {group: [] for group in groups}
        for case in plan["cases"]:
            result = cells[f"{key}/{case['id']}"]
            evaluation = batch.RUNS / result["run"]
            with (evaluation / "episodes.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            batch.require(len(rows) == 100 and sorted(Counter(row["agent"] for row in rows).values()) == [10]*10
                          and len({(row["agent"],row["episode"]) for row in rows}) == 100, key)
            counts = Counter(row["outcome"] for row in rows)
            batch.require(sum(counts[outcome] for outcome in ("success","fall","timeout")) == 100 and
                          all(counts[outcome] == result[outcome] for outcome in ("success","fall","timeout")), key)
            batch.require(result["source"] == source and result["step"] == step and result["seed"] == int(seed)
                          and result["values"] == case["values"], key)
            batch.require(all(all(isclose(float(row[field]), expected, abs_tol=.00011) for field,expected in
                          zip(batch.FIELDS,case["values"])) and abs(float(row["ground_dynamic_friction"])-case["values"][1]) < .00011
                          and row["friction_combine"] == "Average" for row in rows), key)
            artifacts[f"evaluation/{key}/{case['id']}/episodes.csv"] = evaluation / "episodes.csv"
            score[case["group"]].append(counts["success"])
            if case["group"] != "id":
                score["all_ood"].append(counts["success"])
                if case["friction_band"] != "id":
                    score[case["friction_band"]+"_ood"].append(counts["success"])
        scores[key] = {group: mean(values) for group, values in score.items()}
    means = {method: {group: dict(mean_pct=mean(scores[f"{method}/{seed}"][group] for seed in SEEDS),
                                  sd_pp=stdev(scores[f"{method}/{seed}"][group] for seed in SEEDS))
                      for group in groups} for method in METHODS}
    gains = {method: [scores[f"weak-region/{seed}"][PRIMARY] - scores[f"{method}/{seed}"][PRIMARY]
                      for seed in SEEDS] for method in METHODS[:-1]}
    best = max(gains, key=lambda method: means[method][PRIMARY]["mean_pct"])
    gap = mean(gains[best])
    batch.save("statistics.json", dict(per_seed=scores, aggregate=means, primary_paired_gain_pp=gains,
               strongest_baseline=best, primary_gain_pp=gap, target_achieved=gap >= plan["target_pp"]))
    lines = ["# Formal Walker 300k confirmation", "", "Primary: moderate double shift; equal condition and seed weights.",
             "", "| Method | ID | Slope only | Friction only | Moderate joint (SD) | Far joint | All OOD |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        columns = [f"{means[method][group]['mean_pct']:.2f}" + (f" (+/- {means[method][group]['sd_pp']:.2f})"
                   if group == PRIMARY else "") for group in groups[:6]]
        lines.append("| " + " | ".join([method, *columns]) + " |")
    lines += ["", f"Primary gain relative to {best}: {gap:+.2f} percentage points.",
              f"Target +10 pp achieved: {gap >= 10}.", "Paired primary differences in seed order 701,702,703:"]
    lines += [f"- vs {method}: " + ", ".join(f"{value:+.2f}" for value in values) for method,values in gains.items()]
    (root / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    for name in ("REPORT.md","statistics.json","plan.json","models.json","cells.json"):
        artifacts[name] = root / name
    for file in (Path(__file__), Path(__file__).with_name("weak_region.py"), batch.HERE / "run.py",
                 batch.HERE / "heldout_batch.py", batch.HERE / "budget_probe.py", batch.HERE / "learn.py", batch.HERE / "terrain_pools.py"):
        artifacts["code/"+file.name] = file
    foundation = Path(batch.read(folder / "run.json")["foundation"])
    artifacts["foundation/checkpoint.pt"] = foundation
    assets = batch.ROOT / "Project/Assets/ML-Agents/Examples/Walker"
    for relative in ("Resources/WalkerTerrainBandV1.json","Scripts/WalkerAgent.JointPool.cs","Scripts/WalkerAgent.FixedRoute.cs"):
        artifacts["walker/"+relative] = assets / relative
    partial = root / "delivery.partial"
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, path in artifacts.items():
            archive.write(path, name)
    with zipfile.ZipFile(partial) as archive:
        batch.require(archive.testzip() is None and len(archive.namelist()) == len(artifacts), "Delivery verification failed")
    partial.replace(root / "delivery.zip")


def run(batch, cell):
    root = batch.BATCH
    plan = design()
    validate_novel(batch, plan)
    plan["training_pool_sha256"] = digest(batch.ROOT / "Project/Assets/ML-Agents/Examples/Walker/Resources/WalkerTerrainBandV1.json")
    if (root / "plan.json").exists():
        batch.require(batch.read(root / "plan.json") == plan, "Locked design differs")
    else:
        batch.save("plan.json", plan)
    def load(name):
        return batch.read(root / name) if (root / name).exists() else {}
    state, models, cells = load("attempts.json"), load("models.json"), load("cells.json")
    for seed in SEEDS:
        for method in METHODS:
            key = f"{method}/{seed}"
            source = batch.launch(key + "/train", ["train",batch.TERRAIN,"--terrain-band","--dynamics-context",
                "--seed",seed,"--sampler",method,"--alpha",.2,"--steps",300000,"--checkpoint-interval",100000,
                "--keep-checkpoints",5], state)
            meta = batch.read(batch.RUNS / source / "run.json")
            batch.require((meta["seed"],meta["sampler"],meta["device"],meta["steps"],meta["alpha"],meta["from_run"],
                           meta["resume_from"]) == (seed,method,"cpu",300000,.2,None,None)
                          and meta["terrain_band"] and meta["dynamics_context"], key)
            with (batch.RUNS / source / "episodes.csv").open() as stream:
                batch.require({int(row["joint_level_id"]) for row in csv.DictReader(stream)} == set(range(64)), key)
            directory = batch.ROOT / "results" / source / "Walker"
            step = max(int(file.stem.split("-")[-1]) for file in directory.glob("Walker-*.pt"))
            batch.require(300000 <= step < 301000, key)
            models[key] = dict(source=source, step=step, sha256=digest(directory / f"Walker-{step}.pt"))
            batch.save("models.json", models)
    for seed in SEEDS:
        for method in METHODS:
            key = f"{method}/{seed}"
            for case in plan["cases"]:
                name = f"{key}/{case['id']}"
                result = cell(name, models[key]["source"], seed, models[key]["step"], case["values"], state)
                if cells.get(name) != result:
                    cells[name] = result
                    batch.save("cells.json", cells)
    batch.require(len(models) == 12 and len(cells) == 216, "Incomplete study")
    export(batch, plan, models, cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("worktree", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--notify", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.worktree.resolve() / "experiments/residual"))
    from budget_probe import batch, cell
    batch.BATCH = batch.RUNS / NAME
    validate_novel(batch, design())
    print("Preflight OK. Free GiB:", round(shutil.disk_usage(batch.RUNS).free / 2**30, 1), flush=True)
    if args.execute:
        batch.BATCH.mkdir(exist_ok=True)
        try:
            with (batch.BATCH / "batch.lock").open("a+b") as lock:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                run(batch, cell)
            message = f"Walker confirmation complete. Verified delivery.zip in {batch.BATCH}"
        except Exception as error:
            message = f"Walker confirmation stopped: {error}"
            raise
        finally:
            if args.notify and "message" in locals():
                ctypes.windll.user32.MessageBoxW(None, message, "Walker formal 300k", 0x00010040)
