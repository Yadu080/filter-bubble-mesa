# Filter bubble

An agent-based model, built with [Mesa](https://github.com/mesa/mesa), of how a
recommender system and its users can trap each other in a filter bubble.

**Question:** if a recommender shows some random items, do users escape the bubble?

![Results](results/exploration.png)

## How it works

Items and user tastes are points in a 2D "topic space". At each step, every user:

1. **Sees** 10 items. The recommender favours items similar to the user's last 20
   clicks. Some slots can be random instead (`exploration`),
   and it can wait for several clicks before fully trusting them (`trust_after`).
   It can also favour items that everyone clicks (`popularity`).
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
| 0% | 0.10 | 0.05 | 0.082 |
| 30% | 0.52 | 0.07 | 0.087 |
| 100% | 1.00 | 0.36 | 0.216 |

- **The bubble forms after one click.** This recommender trusts a single click fully, so
  the second slate is already about 90% less varied.
- **Showing variety is not the same as people using it.** With 30% random items, the
  feed is about 5 times more varied, but clicks hardly change: users skip most of the
  random items.
- **This depends on the users.** For much less picky users (`pickiness=0.5`), the same
  30% raises click diversity from 0.09 to 0.31. See `results/pickiness.csv`.

### A recommender that builds trust

One click could be accidental or out of curiosity. With `trust_after=10`, the first
click personalizes one slot of ten, the second click two, and so on.

| `trust_after` | Exposure at step 2 | At step 10 | At step 11 | At the end | Taste shift |
|---|---|---|---|---|---|
| 1 (default) | 0.09 | 0.10 | 0.10 | 0.10 | 0.135 |
| 10 | 0.98 | 0.28 | 0.12 | 0.10 | 0.111 |
| 20 | 1.00 | 0.84 | 0.77 | 0.10 | 0.111 |

- **Caution delays the bubble but doesn't prevent it.** It ends up just as narrow.
- **Tastes move about 18% less** when the recommender is cautious.

See `results/trust.csv` and `results/trust_over_time.csv`.

### Why do tastes move less?

One explanation is the first click: a trusting recommender builds the bubble around it,
so a poor first click keeps pulling the user's taste towards the wrong place. To test
this, `first_click.py` controls the first click and measures the taste shift after
100 steps (14 seeds):

| First click | `trust_after=1` | `trust_after=10` | Gap |
|---|---|---|---|
| Best match for the user | 0.093 | 0.098 | -0.005 |
| Normal | 0.138 | 0.115 | +0.024 |
| Random item | 0.286 | 0.124 | +0.162 |

With a perfect first click the gap disappears, and with a random one it grows about
seven times. **Waiting for more clicks doesn't prevent the bubble, but it stops one bad
first click from deciding where the bubble forms.**

### Using what other people click

By default, the recommender only uses a user's own clicks, so users never affect each
other. With `popularity` above 0, items clicked often by everyone are shown more:

| `popularity` | Exposure diversity | Clicks on the top 20 items | Taste shift | Taste variety kept |
|---|---|---|---|---|
| 0 (default) | 0.096 | 15% | 0.135 | 73% |
| 1 | 0.083 | 24% | 0.147 | 67% |
| 3 | 0.077 | 31% | 0.152 | 64% |
| 10 | 0.071 | 40% | 0.160 | 64% |

The top 20 items are 5% of the catalogue. Taste variety kept compares how different
users' tastes are from each other after 100 steps with how different they were at the
start.

- **A few items take over.** Clicks on the top 20 items grow from 15% to 40%.
- **People become more alike.** Tastes move further, and users end up less different
  from each other.
- **Each bubble gets a little narrower**, and users click items slightly closer to their
  taste.

Thanks to AshNicolus, who suggested this in the
[Mesa discussion](https://github.com/mesa/mesa/discussions/5185). See `popularity.py`
and `results/popularity.csv`.

## Limits

- The settings are plausible guesses, not fitted to real data. The first-click test
  uses only the default `drift` and `pickiness`.
- Topics have only two dimensions, and the catalogue never changes.
- Users only influence each other through `popularity`, never directly, and always
  click something.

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

Tests, and the three experiments (a few minutes on 4 cores):

```bash
pytest
python experiment.py
python first_click.py
python popularity.py
```

## Code

- `filter_bubble/recommender.py`: chooses which items to show
- `filter_bubble/agents.py`: how a user clicks and changes
- `filter_bubble/model.py`: sets everything up and records the measures
