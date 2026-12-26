"""What changes when the recommender also uses what other people click?

Compares different weights on popularity. Writes
results/popularity.csv.
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from filter_bubble import FilterBubbleModel
from filter_bubble.agents import spread

POPULARITY = [0, 1, 3, 10]
SEEDS = range(10)
STEPS = 100
LAST = 20  # results are averaged over the final steps
TOP = 20  # items counted as the most popular, 5% of the catalogue
RESULTS = Path(__file__).parent / "results"


def run(setting):
    """Run one model and return its measurements."""
    popularity, seed = setting
    model = FilterBubbleModel(popularity=popularity, rng=seed)
    tastes_before = np.array([user.taste for user in model.agents])
    for step in range(STEPS):
        if step == STEPS - LAST:
            earlier = model.recommender.click_counts.copy()
        model.step()
    recent = np.sort(model.recommender.click_counts - earlier)
    tastes = np.array([user.taste for user in model.agents])
    final = model.datacollector.get_model_vars_dataframe().tail(LAST).mean()
    return {
        "popularity": popularity,
        "seed": seed,
        "Exposure diversity": final["Exposure diversity"],
        "Mismatch": final["Mismatch"],
        "Taste shift": final["Taste shift"],
        "Clicks on top 20": recent[-TOP:].sum() / recent.sum(),
        "Taste variety kept": spread(tastes) / spread(tastes_before),
    }


def main():
    """Run every setting and save the comparison."""
    with ProcessPoolExecutor() as pool:
        runs = pd.DataFrame(pool.map(run, product(POPULARITY, SEEDS)))
    table = runs.drop(columns="seed").groupby("popularity").agg(["mean", "std"])
    table.columns = [f"{measure} ({stat})" for measure, stat in table.columns]
    table.round(4).to_csv(RESULTS / "popularity.csv")
    print(table.round(4).T.to_string())


if __name__ == "__main__":
    main()
