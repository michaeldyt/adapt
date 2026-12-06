"""Validate and replay the archived four-factor Stage 1 evaluation panel."""

import csv
import gzip
import hashlib
import io
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

from four_factor import score


DATA = Path(__file__).resolve().parent / "four-factor-600k"
SOURCE = Path(__file__).resolve().parents[2] / "historical/stage1/four-factor-600k"
BASE_METHODS = ("uniform", "plr", "plr-sharp", "weak-region")
METHODS = BASE_METHODS + ("weak-region-4d",)
SEEDS = (701, 702, 703)
OUTCOMES = {"success", "fall", "timeout"}
CELL_COLUMNS = (
    "method",
    "seed",
    "case_id",
    "group",
    "success",
    "fall",
    "timeout",
    "episodes",
    "slope_degrees",
    "ground_friction",
    "left_leg_mass_scale",
    "right_leg_mass_scale",
    "model_source",
    "model_step",
    "model_sha256",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_manifest(root):
    manifest = root / "SHA256SUMS"
    expected = {}
    for line in manifest.read_text(encoding="ascii").splitlines():
        digest, relative = line.split("  ", 1)
        require(relative not in expected, f"duplicate checksum entry: {relative}")
        expected[relative] = digest

    actual = {
        path.relative_to(root).as_posix(): path
        for path in root.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS"
    }
    require(set(actual) == set(expected), "four-factor data files differ from SHA256SUMS")
    for relative, path in actual.items():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        require(digest == expected[relative], f"checksum mismatch: {relative}")


def read_episode_file(path, case, model_key, cell):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))

    require(len(rows) == 100, f"{model_key}: expected 100 logged episodes in {path.name}")
    require(len({(row["agent"], row["episode"]) for row in rows}) == 100,
            f"{model_key}: repeated agent/episode pair in {path.name}")
    agent_counts = Counter(row["agent"] for row in rows)
    require(len(agent_counts) == 10 and set(agent_counts.values()) == {10},
            f"{model_key}: expected 10 episodes from each of 10 Walkers")

    values = case["values"]
    physics_fields = (
        ("slope_degrees", values[0]),
        ("ground_static_friction", values[1]),
        ("ground_dynamic_friction", values[1]),
        ("damper_scale", values[2]),
        ("left_arm_mass_scale", values[3]),
        ("right_arm_mass_scale", values[4]),
        ("left_leg_mass_scale", values[5]),
        ("right_leg_mass_scale", values[6]),
    )
    for row in rows:
        require(row["friction_combine"] == "Average",
                f"{model_key}: unexpected friction combine mode")
        for field, expected in physics_fields:
            require(abs(float(row[field]) - expected) <= 0.00011,
                    f"{model_key}: {field} does not match its locked condition")

    counts = Counter(row["outcome"] for row in rows)
    require(set(counts) <= OUTCOMES, f"{model_key}: unrecognized episode outcome")
    actual = {outcome: counts[outcome] for outcome in ("success", "fall", "timeout")}
    recorded = {outcome: int(cell[outcome]) for outcome in actual}
    require(actual == recorded, f"{model_key}: episode outcomes do not match cells.json")
    return actual


def expected_keys(methods, seeds, cases):
    return {
        f"{method}/{seed}/{case['id']}"
        for method in methods
        for seed in seeds
        for case in cases
    }


def validate_training_records(root, models, methods, seeds, four_d=False):
    require(set(models) == {f"{method}/{seed}" for method in methods for seed in seeds},
            "model identities differ from the planned cohort")
    for method in methods:
        for seed in seeds:
            key = f"{method}/{seed}"
            model = models[key]
            require(model["step"] >= 600000 and len(model["sha256"]) == 64,
                    f"{key}: invalid checkpoint record")
            relative = Path("training")
            if four_d:
                relative /= str(seed)
            else:
                relative /= method
                relative /= str(seed)
            train_dir = root / relative
            metadata = read_json(train_dir / "run-metadata.json")
            require(metadata["run_id"] == model["source"], f"{key}: training source mismatch")
            require(metadata["seed"] == seed and metadata["steps"] == 600000,
                    f"{key}: training metadata do not match the plan")
            compressed = (train_dir / "training-episodes.csv.gz").read_bytes()
            episode_bytes = gzip.decompress(compressed)
            expected_hash = (train_dir / "training-episodes.sha256").read_text(encoding="ascii").split()[0]
            require(hashlib.sha256(episode_bytes).hexdigest() == expected_hash,
                    f"{key}: training-episode log hash mismatch")


def group_scores(cells, methods, cases):
    scores = {}
    for method in methods:
        for seed in SEEDS:
            for group in ("id", "terrain", "joint"):
                rates = [
                    100 * cells[f"{method}/{seed}/{case['id']}"]["success"] / 100
                    for case in cases
                    if case["group"] == group
                ]
                scores[method, seed, group] = statistics.mean(rates)
    return scores


def verify_reported_statistics(plan, baseline_cells, four_d_cells):
    baseline_stats = read_json(DATA / "baseline/statistics.json")
    four_d_stats = read_json(DATA / "weak-region-4d/statistics.json")
    baseline_scores = group_scores(baseline_cells, BASE_METHODS, plan["cases"])
    four_d_scores = group_scores(
        {**baseline_cells, **four_d_cells}, METHODS, plan["cases"]
    )

    for method in BASE_METHODS:
        for seed in SEEDS:
            recorded = baseline_stats["per_seed"][f"{method}/{seed}"]
            for group in ("id", "terrain", "joint"):
                require(abs(recorded[group] - baseline_scores[method, seed, group]) < 1e-9,
                        f"{method}/{seed}: archived {group} summary differs from episode logs")
        for group in ("id", "terrain", "joint"):
            expected_mean = statistics.mean(
                baseline_scores[method, seed, group] for seed in SEEDS
            )
            require(abs(baseline_stats["means"][method][group] - expected_mean) < 1e-9,
                    f"{method}: archived mean {group} summary differs from episode logs")

    for method in METHODS:
        for seed in SEEDS:
            recorded = four_d_stats["per_seed"][method][str(seed)]
            for group in ("id", "terrain", "joint"):
                require(abs(recorded[group] - four_d_scores[method, seed, group]) < 1e-9,
                        f"{method}/{seed}: supplemental {group} summary differs from episode logs")

    paired = [
        four_d_scores["weak-region-4d", seed, "joint"]
        - four_d_scores["uniform", seed, "joint"]
        for seed in SEEDS
    ]
    archived_paired = four_d_stats["paired_vs_baseline"]
    require(all(abs(actual - archived) < 1e-9
                for actual, archived in zip(paired, archived_paired)),
            "archived paired Weak-region-4D vs Uniform values differ")
    paired_vs_original = [
        four_d_scores["weak-region-4d", seed, "joint"]
        - four_d_scores["weak-region", seed, "joint"]
        for seed in SEEDS
    ]
    archived_vs_original = four_d_stats["paired_vs_old"]
    require(all(abs(actual - archived) < 1e-9
                for actual, archived in zip(paired_vs_original, archived_vs_original)),
            "archived paired Weak-region-4D vs Weak-region values differ")


def validate_dataset():
    verify_manifest(DATA)
    verify_manifest(SOURCE)
    baseline = DATA / "baseline"
    four_d = DATA / "weak-region-4d"
    plan = read_json(baseline / "plan.json")
    four_d_plan = read_json(four_d / "plan.json")
    cases = plan["cases"]

    require(plan["steps"] == four_d_plan["steps"] == 600000, "unexpected training budget")
    require(tuple(plan["seeds"]) == SEEDS and tuple(four_d_plan["seeds"]) == SEEDS,
            "unexpected training seeds")
    require(tuple(plan["methods"]) == BASE_METHODS, "unexpected baseline samplers")
    require(four_d_plan["sampler"] == "weak-region-4d", "unexpected supplemental sampler")
    require(four_d_plan["comparison"] == "same cases as completed four-factor final",
            "four-factor supplement was not evaluated on the locked comparison panel")
    require(len(cases) == 12 and [case["id"] for case in cases] == list(range(12)),
            "four-factor plan must contain the 12 locked cases")
    require(Counter(case["group"] for case in cases) == {"id": 2, "terrain": 2, "joint": 8},
            "four-factor case groups differ from the plan")
    require(four_d_plan["cases"] == cases, "baseline and four-dimensional plans differ")

    pool = (DATA / "WalkerBilateralBandV2.json").read_bytes()
    pool_hash = hashlib.sha256(pool).hexdigest()
    require(pool_hash == plan["pool_sha256"] == four_d_plan["pool_sha256"],
            "training-pool hash mismatch")
    require(tuple(plan["seeds"]) == tuple(four_d_plan["seeds"]), "seed cohorts differ")

    baseline_models = read_json(baseline / "models.json")
    four_d_models = read_json(four_d / "models.json")
    baseline_cells = read_json(baseline / "cells.json")
    four_d_cells = read_json(four_d / "cells.json")
    require(set(baseline_cells) == expected_keys(BASE_METHODS, SEEDS, cases),
            "baseline cell ledger is incomplete")
    require(set(four_d_cells) == expected_keys(("weak-region-4d",), SEEDS, cases),
            "four-dimensional cell ledger is incomplete")
    validate_training_records(baseline, baseline_models, BASE_METHODS, SEEDS)
    validate_training_records(four_d, four_d_models, ("weak-region-4d",), SEEDS, four_d=True)
    verify_reported_statistics(plan, baseline_cells, four_d_cells)

    for method, seed, case, cell, models, root in (
        (method, seed, case, (baseline_cells if method != "weak-region-4d" else four_d_cells),
         (baseline_models if method != "weak-region-4d" else four_d_models),
         (baseline if method != "weak-region-4d" else four_d))
        for method in METHODS
        for seed in SEEDS
        for case in cases
    ):
        key = f"{method}/{seed}/{case['id']}"
        record = cell[key]
        model = models[f"{method}/{seed}"]
        require(record["seed"] == seed and record["values"] == case["values"],
                f"{key}: condition identity mismatch")
        require((record["source"], record["step"]) == (model["source"], model["step"]),
                f"{key}: checkpoint identity mismatch")
        if method == "weak-region-4d":
            relative = Path("episodes") / str(seed) / f"{case['id']}.csv"
        else:
            relative = Path("episodes") / method / str(seed) / f"{case['id']}.csv"
        read_episode_file(root / relative, case, key, record)

    return plan, baseline_models, four_d_models, baseline_cells, four_d_cells


def load_normalized_rows():
    with (DATA / "four-factor-cells.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(tuple(reader.fieldnames or ()) == CELL_COLUMNS, "unexpected normalized cell columns")
        return list(reader)


def verify_normalized_rows(rows, plan, baseline_models, four_d_models,
                           baseline_cells, four_d_cells):
    require(len(rows) == 180, "normalized CSV must contain all 180 method/seed/case cells")
    indexed = {}
    cases = {str(case["id"]): case for case in plan["cases"]}
    for row in rows:
        key = (row["method"], int(row["seed"]), int(row["case_id"]))
        require(key not in indexed, f"duplicate normalized cell: {key}")
        indexed[key] = row

    expected = {
        (method, seed, case_id)
        for method in METHODS
        for seed in SEEDS
        for case_id in map(int, cases)
    }
    require(set(indexed) == expected, "normalized CSV cohort differs from the locked plans")

    for method, seed, case_id in sorted(expected):
        cell = (baseline_cells if method != "weak-region-4d" else four_d_cells)[
            f"{method}/{seed}/{case_id}"
        ]
        model = (baseline_models if method != "weak-region-4d" else four_d_models)[
            f"{method}/{seed}"
        ]
        case = cases[str(case_id)]
        row = indexed[method, seed, case_id]
        expected_fields = {
            "group": case["group"],
            "success": str(cell["success"]),
            "fall": str(cell["fall"]),
            "timeout": str(cell["timeout"]),
            "episodes": "100",
            "model_source": model["source"],
            "model_step": str(model["step"]),
            "model_sha256": model["sha256"],
        }
        for field, value in expected_fields.items():
            require(row[field] == value, f"{method}/{seed}/{case_id}: normalized {field} differs")
        for field, value in zip(
            ("slope_degrees", "ground_friction", "left_leg_mass_scale", "right_leg_mass_scale"),
            (case["values"][0], case["values"][1], case["values"][5], case["values"][6]),
        ):
            require(abs(float(row[field]) - value) < 1e-9,
                    f"{method}/{seed}/{case_id}: normalized {field} differs")


def summarize(rows, plan):
    case_groups = {str(case["id"]): case["group"] for case in plan["cases"]}
    scores = {}
    for method in METHODS:
        for seed in SEEDS:
            for group in ("id", "terrain", "joint"):
                cell_rates = [
                    100 * int(row["success"]) / int(row["episodes"])
                    for row in rows
                    if row["method"] == method
                    and int(row["seed"]) == seed
                    and case_groups[row["case_id"]] == group
                ]
                scores[method, seed, group] = statistics.mean(cell_rates)

    print("Four-factor outcomes (condition-weighted mean ± sample SD across training seeds):")
    print("method\tID\tterrain-only\tjoint\tID-to-joint drop")
    for method in METHODS:
        values = {}
        for group in ("id", "terrain", "joint"):
            by_seed = [scores[method, seed, group] for seed in SEEDS]
            values[group] = statistics.mean(by_seed)
            sd = statistics.stdev(by_seed)
            values[group + "_display"] = f"{values[group]:.2f} ± {sd:.2f}"
        drops = [scores[method, seed, "id"] - scores[method, seed, "joint"] for seed in SEEDS]
        values["drop"] = f"{statistics.mean(drops):.2f} ± {statistics.stdev(drops):.2f}"
        print("\t".join((method, values["id_display"], values["terrain_display"],
                         values["joint_display"], values["drop"])))

    joint_ids = [str(case["id"]) for case in plan["cases"] if case["group"] == "joint"]
    score(DATA / "four-factor-cells.csv", joint_ids)


def main():
    plan, baseline_models, four_d_models, baseline_cells, four_d_cells = validate_dataset()
    rows = load_normalized_rows()
    verify_normalized_rows(rows, plan, baseline_models, four_d_models, baseline_cells, four_d_cells)
    summarize(rows, plan)
    print("Validated 180 cells and 18,000 episode records against the archived logs and plans.")
    print("Note: Weak-region-4D was added after the shared evaluation cases were known.")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"Four-factor replay failed: {error}", file=sys.stderr)
        raise SystemExit(1)
