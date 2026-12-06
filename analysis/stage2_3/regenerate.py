"""Recompute Stage 2/3 evaluation tables and adaptation curves from frozen-policy counts."""
import argparse
import csv
import itertools
import json
import math
import statistics as stats
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = HERE.parents[1] / "docs"
MOTION = "world-latent-posvel64-raw"
METHODS = {
    "none": "No-context PPO", "terrain-only": "Terrain only", "raw": "Seven values",
    "interaction": "Handcrafted", "learned": "Encoder", "film": "FiLM", MOTION: "Dynamics-aware (64D)",
}
TARGETS = {"damping-high": "High-damping target", "slope-high": "Uphill target"}
SEEDS = range(3)
# Nominal evaluation schedule, not the x coordinates: rollouts can overshoot these budgets.
SPARSE = (0, 2048, 4096, 8192, 16384, 32768, 49152, 65536, 81920, 98304,
          114688, 131072, 163840, 196608, 229376, 262144)
DENSE = range(0, 131073, 2048)


def load(path):
    with path.open(newline="", encoding="utf-8") as file:
        yield from csv.DictReader(file)


def save(out, name, header, rows):
    with (out / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def successes(row, episodes):
    counts = [int(row[k]) for k in ("success", "fall", "timeout")]
    require(min(counts) >= 0 and sum(counts) == int(row["episodes"]) == episodes,
            f"Unexpected outcome totals: {row}")
    return counts[0]


def t70(points, episodes):
    """Points are ordered (actual transitions, successes). Return first + confirmation."""
    for (x, a), (y, b) in zip(points, points[1:]):
        if 10 * min(a, b) >= 7 * episodes:
            return x, y
    return None, None


def median_hit(hits):
    # All three runs have the same observation horizon. A censored seed ranks after hits;
    # dropping it would incorrectly average the remaining two confirmed times.
    mid = stats.median(math.inf if v is None else v for v in hits)
    return None if math.isinf(mid) else mid


def study_rows(study):
    for target, arm, seed in itertools.product(TARGETS, METHODS, SEEDS):
        run = study / "adapt" / f"{arm}-s{seed}-{target}"
        attempt = json.loads((run / "completed.json").read_text())["attempt"]
        for point in json.loads((run / attempt / "curve.json").read_text()):
            yield dict(point, target=target, arm=arm, seed=seed)


def sparse_results(out, rows):
    series = defaultdict(dict)
    for row in rows:
        if row["target"] not in TARGETS:
            continue
        key = row["target"], row["arm"], int(row["seed"])
        node = int(row["budget"])
        require(node not in series[key], f"Duplicate sparse node {key}, {node}")
        series[key][node] = (int(row["transitions"]), successes(row, 50))
    require(set(series) == set(itertools.product(TARGETS, METHODS, SEEDS)), "Unexpected sparse seed grid")
    zero, seeds, summary, curves = [], [], [], []
    for target, arm in itertools.product(TARGETS, METHODS):
        cells = [series[target, arm, s] for s in SEEDS]
        xs = [cells[0][b][0] for b in SPARSE]
        require(xs[0] == 0 and xs[-1] == 262150 and xs == sorted(set(xs)), "Invalid sparse transition axis")
        hits, finals = [], []
        for s, cell in enumerate(cells):
            require(set(cell) == set(SPARSE) and [cell[b][0] for b in SPARSE] == xs,
                    f"Unmatched checkpoints for {target}, {arm}, seed {s}")
            points = [cell[b] for b in SPARSE]
            first, confirm = t70(points, 50)
            hits.append(first)
            finals.append(2 * points[-1][1])
            seeds.append((target, arm, s, points[0][1], points[-1][1], 50, first, confirm,
                          first is None, xs[-1]))
        for b in SPARSE:
            rates = [2 * c[b][1] for c in cells]  # 50 episodes per seed
            curves.append((target, arm, cells[0][b][0], stats.mean(rates), stats.stdev(rates)))
            if b == 0 and arm in ("learned", "film", MOTION):
                zero.append((target, METHODS[arm], *rates, stats.mean(rates), stats.stdev(rates)))
        summary.append((target, METHODS[arm], median_hit(hits), 3 - hits.count(None), len(hits),
                        xs[-1], stats.mean(finals), stats.stdev(finals)))
    save(out, "stage2_zero_shot.csv", "target method seed0_pct seed1_pct seed2_pct mean_pct sample_sd_pct", zero)
    save(out, "stage3_seeds.csv", "target arm seed zero_success final_success episodes_per_node "
         "t70_transitions confirmation_transitions censored last_transitions", seeds)
    save(out, "stage3_summary.csv", "target method median_t70_transitions n_confirmed n_seeds "
         "final_transitions final_mean_pct final_sample_sd_pct", summary)
    save(out, "stage3_curve_points.csv", "target arm actual_transitions mean_pct sample_sd_pct", curves)
    return curves


def dense_results(out):
    panels = defaultdict(dict)
    for row in load(DOCS / "uphill_dense_curves.csv"):
        b = int(row["budget"])
        if b > DENSE[-1]:  # later sparse checkpoints do not confirm hits in the dense window
            continue
        s = int(row["seed"])
        key = row["repeat"], row["target"], row["arm"], s, b
        rng = int(row["eval_rng"])
        require(rng not in panels[key], f"Duplicate dense panel {key}, {rng}")
        panels[key][rng] = (int(row["actual"]), row["actor_sha256"], successes(row, 100))
    repeats, arms = ("replay", "new-rng"), ("none", MOTION)
    require(set(panels) == set(itertools.product(repeats, TARGETS, arms, SEEDS, DENSE)), "Unexpected dense grid")
    seeds, summary = [], []
    for stream, target in itertools.product(repeats, TARGETS):
        medians, confirms = [], []
        results = {}
        for arm in arms:
            for s in SEEDS:
                points = []
                for b in DENSE:
                    pair = panels[stream, target, arm, s, b]
                    require(set(pair) == {88100+s, 93100+s}, f"Unexpected dense RNGs at {b}")
                    a, c = pair.values()
                    require(a[:2] == c[:2], f"Dense panels evaluated different checkpoints at {b}")
                    points.append((a[0], a[2] + c[2]))
                xs = [x for x, _ in points]
                require(xs == sorted(set(xs)) and xs[0] == 0 and xs[-1] == 131080, "Invalid dense transition axis")
                results[arm, s] = t70(points, 200)
            hits = [results[arm, s][0] for s in SEEDS]
            medians.append(median_hit(hits))
            confirms.append(3 - hits.count(None))
        for s in SEEDS:
            p, pc = results["none", s]
            m, mc = results[MOTION, s]
            seeds.append((target, stream, s, p, pc, m, mc, None if None in (p, m) else p - m))
        p, m = medians
        saving = None if None in medians else p - m
        summary.append((target, stream, p, m, *confirms, saving, None if saving is None else 100 * saving / p))
    save(out, "dense_seeds.csv", "target stream seed ppo_t70 ppo_confirmation motion_t70 motion_confirmation saving_transitions", seeds)
    save(out, "dense_summary.csv", "target stream ppo_median_t70 motion_median_t70 ppo_n_confirmed motion_n_confirmed "
         "saving_transitions saving_pct", summary)


def substitution(out):
    modes = ("true", "latent-nominal", "direct-nominal", "both-nominal")
    panels = defaultdict(dict)
    for row in load(DOCS / "uphill_cue_counts.csv"):
        key = row["target"], int(row["transitions"]), int(row["seed"]), int(row["eval_rng"])
        mode = row["mode"]
        require(mode not in panels[key], f"Duplicate cue measurement {key}, {mode}")
        panels[key][mode] = row["actor_sha256"], successes(row, 50)
    output = []
    for target, x in itertools.product(TARGETS, (0, 32770, 81920)):
        counts = dict.fromkeys(modes, 0)
        for s, base in itertools.product(SEEDS, (46000, 96100)):
            records = panels[target, x, s, base+s]
            require(set(records) == set(modes) and len({v[0] for v in records.values()}) == 1,
                    f"Unmatched cue panels {target}, {x}, {s}, {base}")
            for mode, (_, n) in records.items():
                counts[mode] += n
        for mode, n in counts.items():
            output.append((target, x, mode, n, 300, n / 3, (n - counts['true']) / 3))
    save(out, "substitution.csv", "target actual_transitions input_mode success episodes success_pct difference_from_true_pp", output)


def historical(out):
    ood = {"ood-friction", "ood-uphill", "ood-downhill", "ood-low-uphill", "ood-low-downhill"}
    summary, seeds, contrasts = [], [], []
    for budget in (1200000, 2000000):
        rates = {}
        for arm, s in itertools.product(("learned", "film"), SEEDS):
            path = HERE / "film-cells" / f"b{budget}" / f"{arm}-s{s}-b{budget}" / "cells.csv"
            cells = [r for r in load(path) if r["split"] == "ood"]
            require(len(cells) == 5 and {r['name'] for r in cells} == ood, f"Wrong OOD grid: {path}")
            n = sum(successes(r, 50) for r in cells)
            rates[arm, s] = 100 * n / 250  # equal weight per 50-episode condition
            seeds.append((budget, METHODS[arm], s, n, 250, rates[arm, s]))
        for arm in ("learned", "film"):
            vals = [rates[arm, s] for s in SEEDS]
            summary.append((budget, METHODS[arm], stats.mean(vals), stats.stdev(vals)))
        diffs = [rates['film', s] - rates['learned', s] for s in SEEDS]
        contrasts.append((budget, *diffs, stats.mean(diffs)))
    save(out, "historical_seeds.csv", "source_budget method seed ood_success ood_episodes ood_success_pct", seeds)
    save(out, "historical_summary.csv", "source_budget method ood_mean_pct ood_sample_sd_pct", summary)
    save(out, "historical_paired.csv", "source_budget seed0_film_minus_encoder_pp seed1_pp seed2_pp mean_pp", contrasts)


def plot(out, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # The archived figure shows four arms; the main table includes all seven.
    styles = [("none", "No-context PPO", "#52677d"), ("learned", "Encoder", "#d38b24"),
              ("film", "FiLM", "#8661a8"), (MOTION, "Motion-prediction feature", "#168b83")]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9, 3.8))
    for ax, target, panel in zip(axes, TARGETS, ("(a)", "(b)")):
        for arm, name, color in styles:
            points = [(x / 1000, m, sd) for t, a, x, m, sd in curves if (t, a) == (target, arm)]
            xs, means, _ = zip(*points)
            ax.fill_between(xs, [m-sd for _, m, sd in points], [m+sd for _, m, sd in points],
                            color=color, alpha=0.13, linewidth=0)
            ax.plot(xs, means, color=color, linewidth=2 if arm == MOTION else 1.5, label=name)
        ax.set(xlim=(0, 200), ylim=(0, 100), xticks=range(0, 201, 50), yticks=range(0, 101, 20),
               title=f"{panel} {TARGETS[target]}", xlabel="Target-environment transitions (thousands)")
        ax.set_axisbelow(True)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Route-completion success (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(out / "stage3_adaptation_curves.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="directory for CSVs and the figure")
    parser.add_argument("--tables-only", action="store_true", help="skip PDF generation (stdlib only)")
    parser.add_argument("--study", type=Path, help="score a completed seven-policy target study instead of the archived evaluations")
    args = parser.parse_args()
    # Never mix a new study's four tables with results from other experiments.
    args.output.mkdir(parents=True, exist_ok=args.study is None)
    if args.study is None:
        curves = sparse_results(args.output, load(DOCS / "four_axis_curves.csv"))
        dense_results(args.output)
        substitution(args.output)
        historical(args.output)
    else:
        curves = sparse_results(args.output, study_rows(args.study))
    if not args.tables_only:
        plot(args.output, curves)
    print(f"Wrote Stage 2/3 tables{' and figure' if not args.tables_only else ''} to {args.output}")


if __name__ == "__main__":
    main()
