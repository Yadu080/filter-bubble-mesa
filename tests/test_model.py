import numpy as np
import pytest

from filter_bubble import FilterBubbleModel


def run(steps=60, **kwargs):
    model = FilterBubbleModel(**{"n_users": 40, "rng": 1, **kwargs})
    for _ in range(steps):
        model.step()
    return model


def final(model, name):
    return model.datacollector.get_model_vars_dataframe()[name].iloc[-1]


def test_same_seed_gives_same_run():
    first, second = (run(20).datacollector.get_model_vars_dataframe() for _ in range(2))
    assert first.equals(second)


def test_random_recommendations_are_as_varied_as_the_catalogue():
    assert final(run(exploration=1.0), "Exposure diversity") == pytest.approx(
        1.0, abs=0.05
    )


def test_zero_focus_means_no_personalization():
    assert final(run(focus=0), "Exposure diversity") == pytest.approx(1.0, abs=0.05)


def test_personalization_narrows_exposure():
    diversity = run().datacollector.get_model_vars_dataframe()["Exposure diversity"]
    assert diversity.iloc[-1] < 0.5 * diversity.iloc[0]


def test_taste_is_fixed_without_drift():
    model = run(10, drift=0)
    assert all(user.taste_shift == 0 for user in model.agents)


@pytest.mark.parametrize("exploration", [0.0, 0.3, 1.0])
def test_slate_has_distinct_items(exploration):
    model = FilterBubbleModel(n_users=1, exploration=exploration, rng=2)
    slate = model.recommender.recommend([0, 1, 2])
    assert len(np.unique(slate)) == len(slate) == 10


def test_slate_can_cover_the_whole_catalogue():
    model = FilterBubbleModel(
        n_users=1, n_items=10, slate_size=10, exploration=0.5, rng=3
    )
    assert sorted(model.recommender.recommend([0])) == list(range(10))


def test_personalization_grows_with_clicks():
    model = FilterBubbleModel(n_users=1, trust_after=10, rng=4)
    recommender = model.recommender

    def average_similarity(n_clicks):
        """Average similarity between the clicked item and the slates shown."""
        slates = [recommender.recommend([0] * n_clicks) for _ in range(200)]
        return recommender.similarity[0, np.concatenate(slates)].mean()

    few, some, many = (average_similarity(n) for n in (1, 5, 10))
    assert few < some < many


def test_popularity_favours_items_others_clicked():
    def times_shown(popularity):
        """Count how often an item clicked by others is shown."""
        model = FilterBubbleModel(n_users=1, focus=0, popularity=popularity, rng=5)
        for _ in range(50):
            model.recommender.record_click(7)
        return sum(7 in model.recommender.recommend([0]) for _ in range(200))

    assert times_shown(5) > 5 * times_shown(0)


def test_model_records_every_click():
    model = run(10, n_users=30)
    assert model.recommender.click_counts.sum() == 300


@pytest.mark.parametrize(
    "bad",
    [
        {"exploration": 1.1},
        {"slate_size": 1},
        {"trust_after": 0},
        {"trust_after": 21},
        {"popularity": -1},
    ],
)
def test_invalid_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        FilterBubbleModel(**bad)
