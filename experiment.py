"""How much random exploration does it take to open up a filter bubble?

Runs the model at several exploration levels with repeated seeds, then repeats a
few levels with more and less picky users, and compares recommenders that trust
clicks quickly or slowly. Everything is saved in results/.
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from filter_bubble import FilterBubbleModel

EXPLORATION = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
PICKINESS = [0.05, 0.1, 0.2, 0.5]  # smaller is pickier; 0.1 is the default
TRUST_AFTER = [1, 5, 10, 20]  # clicks needed before full personalization
SEEDS = range(10)
STEPS = 100
LAST = 20  # results are averaged over the final steps
MEASURES = ["Exposure diversity", "Click diversity", "Mismatch", "Taste shift"]
RESULTS = Path(__file__).parent / "results"

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE = "#257de0", "#f47230"
SHADES = {0.0: "#0e3d7e", 0.1: "#2370cd", 0.3: "#519ced", 1.0: "#84b9f3"}


def run(setting):
    """Run one model and return its measurements at every step."""
    exploration, seed, pickiness, trust_after = setting
    model = FilterBubbleModel(
        exploration=exploration, pickiness=pickiness, trust_after=trust_after, rng=seed
    )
    for _ in range(STEPS):
        model.step()
    data = model.datacollector.get_model_vars_dataframe()
    data.insert(0, "step", range(1, STEPS + 1))
    data.insert(0, "seed", seed)
    data.insert(0, "exploration", exploration)
    data.insert(0, "pickiness", pickiness)
    data.insert(0, "trust_after", trust_after)
    return data


def summarize(runs, by):
    """Average each run's final steps, then compare across seeds."""
    final = runs[runs["step"] > STEPS - LAST]
    per_run = final.groupby([*by, "seed"])[MEASURES].mean()
    return per_run.groupby(by).agg(["mean", "std"])


def plot(runs, summary):
    """Draw exposure over time, then diversity and mismatch by exploration."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": "#c2c2c2",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "axes.axisbelow": True,
        }
    )
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(14, 4.4))

    over_time = runs.groupby(["exploration", "step"])["Exposure diversity"].mean()
    for level, color in SHADES.items():
        line = over_time[level]
        left.plot(line.index, line, color=color, lw=2)
        left.annotate(
            f"{level:.0%} random",
            (STEPS, line.iloc[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
        )
    left.set(xlim=(0, STEPS), ylim=(0, 1.1), xlabel="Step")
    left.set_title("Variety shown, over time", loc="left")

    percent = summary.index * 100

    def line(ax, column, color, label=None):
        ax.errorbar(
            percent,
            summary[column]["mean"],
            yerr=summary[column]["std"],
            color=color,
            lw=2,
            marker="o",
            ms=7,
            mec="white",
            elinewidth=1,
            label=label,
        )

    line(middle, "Exposure diversity", BLUE, "Shown")
    line(middle, "Click diversity", ORANGE, "Clicked")
    middle.set(ylim=(0, 1.1), xlabel="Random items (% of slots)")
    middle.set_title("Variety shown and clicked, at the end", loc="left")
    middle.legend(frameon=False, loc="upper left")

    line(right, "Mismatch", BLUE)
    right.set(ylim=(0, None), xlabel="Random items (% of slots)")
    right.set_title("Distance from taste to clicked item", loc="left")

    fig.text(
        0.01,
        0.01,
        f"Simulated. Mean of {len(SEEDS)} seeds; bars show ±1 SD between seeds. "
        "Variety: 1 = as varied as the whole catalogue.",
        color=MUTED,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=3)
    fig.savefig(RESULTS / "exploration.png", dpi=160)


def main():
    """Run every setting and save the results."""
    RESULTS.mkdir(exist_ok=True)
    with ProcessPoolExecutor() as pool:
        runs = pd.concat(pool.map(run, product(EXPLORATION, SEEDS, [0.1], [1])))
        picky = pd.concat(pool.map(run, product([0.0, 0.3], range(4), PICKINESS, [1])))
        trust = pd.concat(pool.map(run, product([0.0], SEEDS, [0.1], TRUST_AFTER)))
    summary = summarize(runs, ["exploration"])
    by_pickiness = summarize(picky, ["pickiness", "exploration"])
    runs.round(5).to_csv(RESULTS / "runs.csv", index=False)
    save(summary, "summary.csv")
    save(by_pickiness, "pickiness.csv")
    save(summarize(trust, ["trust_after"]), "trust.csv")
    over_time = trust.groupby(["step", "trust_after"])["Exposure diversity"].mean()
    over_time.unstack().round(4).to_csv(RESULTS / "trust_over_time.csv")
    plot(runs, summary)


def save(table, name):
    """Save a summary table with flat column names, and print it."""
    flat = table.round(4)
    flat.columns = [f"{measure} ({stat})" for measure, stat in flat.columns]
    flat.to_csv(RESULTS / name)
    print(flat.to_string(), end="\n\n")


if __name__ == "__main__":
    main()
