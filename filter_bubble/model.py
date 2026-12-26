"""The filter-bubble model."""

import numpy as np
from mesa import DataCollector, Model

from filter_bubble.agents import User, spread
from filter_bubble.recommender import Recommender


class FilterBubbleModel(Model):
    """Users and a recommender that shape each other through clicks.

    Items and user tastes are points in a 2D topic space (the unit square).
    Items never act, so they are a plain array rather than Mesa agents.
    """

    user_class = User  # subclasses can swap in users who behave differently

    def __init__(
        self,
        n_users=100,
        n_items=400,
        slate_size=10,
        exploration=0.0,
        focus=3.0,
        drift=0.05,
        pickiness=0.1,
        bandwidth=0.15,
        memory=20,
        trust_after=1,
        popularity=0.0,
        rng=None,
    ):
        """Create the model.

        Args:
            n_users: Number of users.
            n_items: Number of items in the catalogue.
            slate_size: Items shown to each user per step.
            exploration: Chance that a shown item is random (0 to 1).
            focus: How strongly the recommender favours similar items.
            drift: Share of the way a taste moves towards each clicked item.
            pickiness: Smaller values make users stick closer to their taste.
            bandwidth: Distance over which two items count as similar.
            memory: Number of recent clicks the recommender uses per user.
            trust_after: Clicks the recommender needs before it fully trusts them.
            popularity: How strongly items clicked by all users are favoured. At 0,
                users don't affect each other.
            rng: Random seed or generator, for reproducible runs.
        """
        super().__init__(rng=rng)
        if not 0 <= exploration <= 1:
            raise ValueError("exploration must be between 0 and 1")
        if not 2 <= slate_size <= n_items:
            raise ValueError("slate_size must be between 2 and n_items")
        if not 1 <= trust_after <= memory:
            raise ValueError("trust_after must be between 1 and memory")
        if popularity < 0:
            raise ValueError("popularity must not be negative")

        self.drift = drift
        self.pickiness = pickiness
        self.memory = memory

        self.items = self.rng.random((n_items, 2))
        self.catalogue_spread = spread(self.items)
        self.recommender = Recommender(
            self.items,
            slate_size,
            exploration,
            focus,
            bandwidth,
            trust_after,
            popularity,
            self.rng,
        )
        for taste in self.rng.random((n_users, 2)):
            self.user_class(self, taste)

        self.datacollector = DataCollector(
            model_reporters={
                "Exposure diversity": lambda m: m.average("exposure_diversity"),
                "Click diversity": lambda m: m.average("click_diversity"),
                "Mismatch": lambda m: m.average("mismatch"),
                "Taste shift": lambda m: m.average("taste_shift"),
            }
        )

    def step(self):
        """Let every user browse once, then record the averages."""
        self.agents.shuffle_do("step")
        self.datacollector.collect(self)

    def average(self, attribute):
        """Return the mean of an attribute over all users."""
        return float(np.mean(self.agents.get(attribute)))
