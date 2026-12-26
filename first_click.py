"""Does one bad first click explain why trusting recommenders shift tastes more?

Controls every user's first click, then compares recommenders that trust clicks
quickly or slowly. Writes results/first_click.csv.
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from filter_bubble import FilterBubbleModel
from filter_bubble.agents import User

FIRST_CLICKS = ["best", "normal", "random"]
TRUST_AFTER = [1, 10]
SEEDS = range(14)
STEPS = 100
RESULTS = Path(__file__).parent / "results"


class BestFirstClick(User):
    """A user whose first click is the best match in the whole catalogue."""

    def choose(self, slate):
        """Pick the closest item first, then behave normally."""
        choice = super().choose(slate)
        if self.clicks:
            return choice
        return int(self.distances(np.arange(len(self.model.items))).argmin())


class RandomFirstClick(User):
    """A user whose first click ignores their taste."""

    def choose(self, slate):
        """Pick a random item first, then behave normally."""
        choice = super().choose(slate)
        # Nothing is known before the first click, so the slate is in random order.
        return choice if self.clicks else int(slate[0])


USERS = {"best": BestFirstClick, "normal": User, "random": RandomFirstClick}


def run(setting):
    """Run one model and return how far tastes moved on average."""
    first_click, trust_after, seed = setting

    class Model(FilterBubbleModel):
        user_class = USERS[first_click]

    model = Model(trust_after=trust_after, rng=seed)
    for _ in range(STEPS):
        model.step()
    return first_click, trust_after, seed, model.average("taste_shift")


def main():
    """Run every setting and save the comparison."""
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(run, product(FIRST_CLICKS, TRUST_AFTER, SEEDS)))
    runs = pd.DataFrame(rows, columns=["first_click", "trust_after", "seed", "shift"])

    shift = runs.pivot(
        index=["first_click", "seed"], columns="trust_after", values="shift"
    )
    shift.columns = [f"trust_after={n}" for n in shift.columns]
    shift["gap"] = shift["trust_after=1"] - shift["trust_after=10"]
    by_click = shift.groupby("first_click")
    table = by_click.mean()
    table["gap (std between seeds)"] = by_click["gap"].std()
    table.round(4).to_csv(RESULTS / "first_click.csv")
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
