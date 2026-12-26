"""The users of the recommender system."""

from collections import deque

import numpy as np
from mesa import Agent


class User(Agent):
    """Someone who browses recommendations, clicks one, and is changed by it."""

    def __init__(self, model, taste):
        """Create a user.

        Args:
            model: The model the user belongs to.
            taste: The user's favourite point in topic space.
        """
        super().__init__(model)
        self.initial_taste = taste.copy()
        self.taste = taste.copy()
        self.clicks = deque(maxlen=model.memory)
        self.slate = None
        self.mismatch = 0.0

    def step(self):
        """Look at a slate, click one item, and drift towards it."""
        self.slate = self.model.recommender.recommend(self.clicks)
        choice = self.choose(self.slate)

        self.mismatch = self.distances([choice])[0]
        self.clicks.append(choice)
        self.model.recommender.record_click(choice)
        self.taste += self.model.drift * (self.model.items[choice] - self.taste)

    def choose(self, slate):
        """Pick an item; the closer it is to the user's taste, the likelier."""
        appeal = np.exp(-self.distances(slate) / self.model.pickiness)
        return int(self.model.rng.choice(slate, p=appeal / appeal.sum()))

    def distances(self, item_ids):
        """Return the distance from the user's taste to each item."""
        return np.linalg.norm(self.model.items[item_ids] - self.taste, axis=1)

    @property
    def exposure_diversity(self):
        """How varied the latest slate was, relative to the catalogue.

        About 1 means as varied as random items; near 0 means a tight bubble.
        """
        if self.slate is None:
            return float("nan")
        return spread(self.model.items[self.slate]) / self.model.catalogue_spread

    @property
    def click_diversity(self):
        """How varied the recent clicks were, on the same scale."""
        if len(self.clicks) < 2:
            return float("nan")
        clicked = self.model.items[list(self.clicks)]
        return spread(clicked) / self.model.catalogue_spread

    @property
    def taste_shift(self):
        """How far the user's taste has moved since the start."""
        return float(np.linalg.norm(self.taste - self.initial_taste))


def spread(points):
    """Return the total variance of a set of points.

    Dividing by n - 1 (ddof=1) lets small and large sets be compared fairly.
    """
    return float(points.var(axis=0, ddof=1).sum())
