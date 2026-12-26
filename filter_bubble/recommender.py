"""A content-based recommender that learns only from clicks."""

import numpy as np


class Recommender:
    """Show each user items similar to the ones they clicked recently.

    The recommender never sees a user's true taste. It can only learn from
    clicks, and users can only click what it showed them. That is the feedback
    loop this model studies.
    """

    def __init__(
        self, items, slate_size, exploration, focus, bandwidth, trust_after, rng
    ):
        """Create a recommender.

        Args:
            items: Array of shape (n_items, 2), each item's place in topic space.
            slate_size: Number of items shown at once.
            exploration: Chance that a trusted slot holds a random item instead
                of a personalized one.
            focus: How strongly similar items are favoured. 0 ignores similarity.
            bandwidth: Distance over which two items count as similar.
            trust_after: Clicks needed before every slot can be personalized.
            rng: NumPy random generator, shared with the model.
        """
        self.items = items
        self.slate_size = slate_size
        self.exploration = exploration
        self.focus = focus
        self.trust_after = trust_after
        self.rng = rng

        distance = np.linalg.norm(items[:, None] - items[None, :], axis=2)
        self.similarity = np.exp(-(distance**2) / (2 * bandwidth**2))

    def scores(self, clicks):
        """Return each item's average similarity to the clicked items."""
        if not clicks:
            return np.ones(len(self.items))
        return self.similarity[list(clicks)].mean(axis=0)

    def recommend(self, clicks):
        """Return the indices of the distinct items to show."""
        # A few clicks could be accidents, so trust grows with each one.
        confidence = min(1, len(clicks) / self.trust_after)
        trusted_slots = round(self.slate_size * confidence)
        n_personal = self.rng.binomial(trusted_slots, 1 - self.exploration)
        n_random = self.slate_size - n_personal

        # The tiny constant keeps every probability above zero.
        weights = self.scores(clicks) ** self.focus + 1e-12
        personal = self.rng.choice(
            len(self.items), n_personal, replace=False, p=weights / weights.sum()
        )
        others = np.setdiff1d(np.arange(len(self.items)), personal)
        return np.concatenate(
            [personal, self.rng.choice(others, n_random, replace=False)]
        )
