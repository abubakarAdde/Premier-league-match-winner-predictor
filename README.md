# Premier League Match Winner Predictor

A Python project that uses machine learning to predict Premier League results. For any two teams in the data, it estimates the chance of a home win, a draw and an away win.

## Results

The model learns from matches played before 1 January 2022, then predicts 148 matches played after that date.

| | Accuracy | Log loss (lower is better) |
| --- | --- | --- |
| **This model** | **54.1%** | **0.973** |
| Baseline: always predict a home win | 43.9% | 1.056 |

Accuracy is how often the most likely result was correct. Log loss also checks whether the probabilities themselves were sensible. The baseline's log loss uses how often each result happened in the training matches.

## Getting started

You need Python 3.11 or newer.

```bash
git clone https://github.com/abubakarAdde/Premier-league-match-winner-predictor.git
cd Premier-league-match-winner-predictor
pip install -r requirements.txt
```

Predict a match, with the home team first:

```bash
python predictor.py predict "Liverpool" "Norwich City"
```

```text
Liverpool vs Norwich City (form as of 25 April 2022)
  Home win  86.8%
  Draw      8.7%
  Away win  4.5%
```

Train the model and print the results above:

```bash
python predictor.py evaluate
```

Run the tests:

```bash
python -m pytest
```

## How it works

1. **Load the data.** The raw file has one row per team per match. These are combined into one row per match, with team names made consistent.
2. **Describe each match.** The model compares the two teams using only what happened before kick-off:

   | Feature | Meaning |
   | --- | --- |
   | `elo_diff` | Difference in Elo rating, a running measure of team strength |
   | `points_diff` | Difference in average points over the last 5 matches |
   | `goal_diff` | Difference in average goal difference over the last 5 matches |
   | `xg_diff` | Difference in average expected goals (xG) difference over the last 5 matches |

3. **Choose a model.** Logistic regression and a random forest are compared on the training matches, always training on earlier matches and checking on later ones. Logistic regression scored better.
4. **Test it.** The chosen model is scored on the 2022 matches, which played no part in training.

## Project structure

| Path | Purpose |
| --- | --- |
| `predictor.py` | Data loading, features, model and command line |
| `data/matches.csv` | Match data |
| `tests/test_predictor.py` | Tests, including a check that a match's score never leaks into its own features |
| `requirements.txt` | Python packages |

## Data

`data/matches.csv` covers 711 matches from 12 September 2020 to 25 April 2022: the full 2020/21 season and most of 2021/22. It includes scores, xG, shots and other match details.

## Limitations

- **The data is old.** Predictions reflect each team's form in April 2022, so they don't apply to today's fixtures. To update them, add newer matches to the CSV in the same format.
- **It never picked a draw in the test.** Draws get a probability, but one was never the most likely result.
- **The test is small.** With 148 matches, the accuracy could easily be several points higher or lower on another set.
- **It doesn't know about** injuries, transfers, line-ups or matches in other competitions.

## Ideas for improvement

- Add more seasons
- Include injuries, rest days and line-ups
- Compare the probabilities with bookmakers' odds
