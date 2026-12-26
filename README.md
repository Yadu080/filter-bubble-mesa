# Filter bubble

An agent-based model, built with [Mesa](https://github.com/mesa/mesa), of how a
recommender system and its users can trap each other in a filter bubble.

**Question:** if a recommender shows some random items, do users escape the bubble?

![Results](results/exploration.png)

## How it works

Items and user tastes are points in a 2D "topic space". At each step, every user:

1. **Sees** 10 items. The recommender favours items similar to the user's last 20
   clicks. Some slots can be random instead (`exploration`).
2. **Clicks** one. Items closer to the user's taste are more likely to be clicked.
3. **Changes** a little. Their taste moves 5% of the way towards the clicked item.

The recommender only sees clicks, and users can only click what it shows. Nothing in
the code tells a bubble to form; it comes out of that loop.

## What I measure

| Measure | Meaning |
|---|---|
| Exposure diversity | How varied the shown items are. 1 = like the whole catalogue |
| Click diversity | The same, for the user's last 20 clicks |
| Mismatch | Distance between a user's taste and the item they clicked |
| Taste shift | How far a user's taste has moved since the start |

## Results

Averages over the last 20 of 100 steps, with 10 random seeds:

| Random items | Exposure diversity | Click diversity | Mismatch |
|---|---|---|---|
| 0% | 0.10 | 0.05 | 0.083 |
| 30% | 0.52 | 0.07 | 0.088 |
| 100% | 1.00 | 0.36 | 0.216 |

- **The bubble forms after one click.** This recommender trusts a single click fully, so
  the second slate is already about 90% less varied.
- **Showing variety is not the same as people using it.** With 30% random items, the
  feed is about 5 times more varied, but clicks hardly change: users skip most of the
  random items.
- **This depends on the users.** For much less picky users (`pickiness=0.5`), the same
  30% raises click diversity from 0.09 to 0.30. See `results/pickiness.csv`.

## Limits

- The settings are plausible guesses, not fitted to real data.
- Topics have only two dimensions, and the catalogue never changes.
- Users don't influence each other, and always click something.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Interactive app:

```bash
solara run app.py
```

Tests, and the experiment (about a minute on 4 cores):

```bash
pytest
python experiment.py
```

## Code

- `filter_bubble/recommender.py`: chooses which items to show
- `filter_bubble/agents.py`: how a user clicks and changes
- `filter_bubble/model.py`: sets everything up and records the measures
