"""Interactive view of the model. Start it with: solara run app.py"""

import numpy as np
import solara
from matplotlib.figure import Figure
from mesa.visualization import SolaraViz, make_plot_component
from mesa.visualization.utils import update_counter

from filter_bubble import FilterBubbleModel


def slider(label, value, low, high, step, kind="SliderFloat"):
    """Describe one slider for SolaraViz."""
    return {
        "type": kind,
        "label": label,
        "value": value,
        "min": low,
        "max": high,
        "step": step,
    }


model_params = {
    "exploration": slider("Random items (share of slots)", 0.0, 0.0, 1.0, 0.05),
    "focus": slider("Recommender focus", 3.0, 0.0, 6.0, 0.5),
    "trust_after": slider("Clicks before full trust", 1, 1, 20, 1, "SliderInt"),
    "popularity": slider("Weight on what others click", 0.0, 0.0, 10.0, 0.5),
    "drift": slider("Taste drift per click", 0.05, 0.0, 0.3, 0.01),
    "n_users": slider("Users", 50, 10, 150, 10, "SliderInt"),
    "rng": {"type": "InputText", "label": "Random seed", "value": 42},
}


@solara.component
def TopicSpace(model):
    """Show the catalogue, every user's taste, and one user's bubble."""
    update_counter.get()
    fig = Figure(figsize=(5.5, 5.5))
    ax = fig.subplots()
    tastes = np.array([user.taste for user in model.agents])
    user = min(model.agents, key=lambda agent: agent.unique_id)

    ax.scatter(*model.items.T, s=10, color="#c2c2c2", label="Items")
    ax.scatter(*tastes.T, s=28, color="#257de0", ec="white", label="User tastes")
    if user.slate is not None:
        shown = model.items[user.slate]
        ax.scatter(*shown.T, s=28, color="#f47230", ec="white", label="Shown to user 1")
    ax.scatter(
        *user.taste, s=190, marker="*", color="#191919", ec="white", label="User 1"
    )
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[], aspect="equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncols=4, frameon=False)
    fig.tight_layout()
    solara.FigureMatplotlib(fig)


page = SolaraViz(
    FilterBubbleModel(n_users=50, rng=42),
    components=[
        TopicSpace,
        make_plot_component(
            {"Exposure diversity": "#257de0", "Click diversity": "#f47230"}
        ),
    ],
    model_params=model_params,
    name="Filter bubble",
)
page  # noqa: B018
