"""Predict Premier League results (home win, draw or away win).

    python predictor.py evaluate
    python predictor.py predict "Arsenal" "Chelsea"
"""

import argparse
from collections import defaultdict, deque
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).parent / "data" / "matches.csv"
TEST_START = "2022-01-01"  # everything from this date on is held out

FORM_WINDOW = 5  # how many recent matches count as "form"
MIN_HISTORY = 3  # skip matches where either team has played fewer than this

ELO_START = 1500
ELO_K = 20
ELO_HOME_ADVANTAGE = 60

LABELS = {"H": "Home win", "D": "Draw", "A": "Away win"}
FEATURES = ["elo_diff", "points_diff", "goal_diff", "xg_diff"]

# The "opponent" column uses short names; the "team" column uses full ones.
FULL_NAMES = {
    "Brighton": "Brighton and Hove Albion",
    "Manchester Utd": "Manchester United",
    "Newcastle Utd": "Newcastle United",
    "Sheffield Utd": "Sheffield United",
    "Tottenham": "Tottenham Hotspur",
    "West Brom": "West Bromwich Albion",
    "West Ham": "West Ham United",
    "Wolves": "Wolverhampton Wanderers",
}


def load_fixtures(path=DATA_PATH):
    """Turn the raw data (one row per team per match) into one row per match."""
    raw = pd.read_csv(path, parse_dates=["date"])
    raw["opponent"] = raw["opponent"].replace(FULL_NAMES)

    home = raw[raw["venue"] == "Home"].rename(
        columns={
            "team": "home", "opponent": "away",
            "gf": "home_goals", "ga": "away_goals",
            "xg": "home_xg", "xga": "away_xg",
        }
    )
    away = raw[raw["venue"] == "Away"].rename(
        columns={
            "opponent": "home", "team": "away",
            "ga": "home_goals", "gf": "away_goals",
            "xga": "home_xg", "xg": "away_xg",
        }
    )
    columns = ["date", "home", "away", "home_goals", "away_goals", "home_xg", "away_xg"]

    # Most matches appear twice, once from each side. Using both sides also
    # recovers matches where one team's rows are missing from the file.
    fixtures = pd.concat([home[columns], away[columns]])
    fixtures = fixtures.drop_duplicates(["date", "home", "away"])
    fixtures = fixtures.sort_values(["date", "home"]).reset_index(drop=True)

    margin = fixtures["home_goals"] - fixtures["away_goals"]
    fixtures["result"] = margin.map(lambda m: "H" if m > 0 else "A" if m < 0 else "D")
    return fixtures


class TeamHistory:
    """Every team's Elo rating and recent form, updated one match at a time."""

    def __init__(self):
        self.elo = defaultdict(lambda: ELO_START)
        self.recent = defaultdict(lambda: deque(maxlen=FORM_WINDOW))
        self.played = defaultdict(int)

    def features(self, home, away):
        """Describe an upcoming match using only what has happened so far."""
        home_form, away_form = self._form(home), self._form(away)
        return {
            "elo_diff": self.elo[home] - self.elo[away],
            "points_diff": home_form[0] - away_form[0],
            "goal_diff": home_form[1] - away_form[1],
            "xg_diff": home_form[2] - away_form[2],
        }

    def has_enough(self, home, away):
        return min(self.played[home], self.played[away]) >= MIN_HISTORY

    def update(self, match):
        home, away = match.home, match.away
        home_points = {"H": 3, "D": 1, "A": 0}[match.result]
        away_points = {"H": 0, "D": 1, "A": 3}[match.result]
        goals = match.home_goals - match.away_goals
        xg = match.home_xg - match.away_xg
        self.recent[home].append((home_points, goals, xg))
        self.recent[away].append((away_points, -goals, -xg))
        self.played[home] += 1
        self.played[away] += 1

        gap = self.elo[away] - self.elo[home] - ELO_HOME_ADVANTAGE
        expected = 1 / (1 + 10 ** (gap / 400))
        actual = {"H": 1, "D": 0.5, "A": 0}[match.result]
        change = ELO_K * (actual - expected)
        self.elo[home] += change
        self.elo[away] -= change

    def _form(self, team):
        """Average points, goal difference and xG difference in recent matches."""
        matches = self.recent[team]
        if not matches:
            return (0, 0, 0)
        return tuple(sum(values) / len(matches) for values in zip(*matches))


def build_dataset(fixtures):
    """Return the fixtures with pre-match features, plus the final team history."""
    history = TeamHistory()
    rows = []
    for match in fixtures.itertuples(index=False):
        # Read the features BEFORE updating, so a match never sees its own score.
        if history.has_enough(match.home, match.away):
            rows.append({**match._asdict(), **history.features(match.home, match.away)})
        history.update(match)
    return pd.DataFrame(rows), history


def candidate_models():
    return {
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(alpha=10, max_iter=1000)
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=15, random_state=1
        ),
    }


def choose_model(train):
    """Pick the model with the best log loss, cross-validating forward in time."""
    scores = {}
    for name, model in candidate_models().items():
        folds = cross_val_score(
            model, train[FEATURES], train["result"],
            cv=TimeSeriesSplit(n_splits=5), scoring="neg_log_loss",
        )
        scores[name] = -folds.mean()
    best = min(scores, key=scores.get)
    return best, scores


def evaluate(path=DATA_PATH):
    """Train on matches before TEST_START and score on the ones after it."""
    data, _ = build_dataset(load_fixtures(path))
    train = data[data["date"] < TEST_START]
    test = data[data["date"] >= TEST_START]

    best, cv_scores = choose_model(train)
    model = candidate_models()[best].fit(train[FEATURES], train["result"])
    baseline = DummyClassifier(strategy="prior").fit(train[FEATURES], train["result"])

    predicted = model.predict(test[FEATURES])
    return {
        "train_size": len(train),
        "test_size": len(test),
        "cv_scores": cv_scores,
        "model": best,
        "accuracy": accuracy_score(test["result"], predicted),
        "log_loss": log_loss(test["result"], model.predict_proba(test[FEATURES])),
        "baseline_accuracy": accuracy_score(test["result"], baseline.predict(test[FEATURES])),
        "baseline_log_loss": log_loss(test["result"], baseline.predict_proba(test[FEATURES])),
        "confusion": pd.DataFrame(
            confusion_matrix(test["result"], predicted, labels=list(LABELS)),
            index=[f"Actual {label.lower()}" for label in LABELS.values()],
            columns=list(LABELS.values()),
        ),
    }


def find_team(name, teams):
    """Match a team name, ignoring case and accepting the short names too."""
    lookup = {team.lower(): team for team in teams}
    lookup.update({s.lower(): f for s, f in FULL_NAMES.items() if f in teams})
    team = lookup.get(name.strip().lower())
    if team is None:
        raise ValueError(f"Unknown team '{name}'. Choose from: {', '.join(sorted(teams))}")
    return team


def predict_match(home, away, path=DATA_PATH):
    """Return result probabilities for a match played after the data ends."""
    fixtures = load_fixtures(path)
    teams = set(fixtures["home"]) | set(fixtures["away"])
    home, away = find_team(home, teams), find_team(away, teams)
    if home == away:
        raise ValueError("Pick two different teams.")

    data, history = build_dataset(fixtures)
    best, _ = choose_model(data[data["date"] < TEST_START])
    model = candidate_models()[best].fit(data[FEATURES], data["result"])
    upcoming = pd.DataFrame([history.features(home, away)])[FEATURES]
    probabilities = dict(zip(model.classes_, model.predict_proba(upcoming)[0]))
    return home, away, probabilities, fixtures["date"].max()


def print_evaluation(report):
    print(f"Trained on {report['train_size']} matches, tested on {report['test_size']} later ones.\n")
    print("Cross-validated log loss on the training matches (lower is better):")
    for name, score in report["cv_scores"].items():
        print(f"  {name:<22}{score:.3f}")
    print(f"\nChosen model: {report['model']}\n")
    print(f"{'Test results':<24}{'Accuracy':>10}{'Log loss':>10}")
    print(f"{'Model':<24}{report['accuracy']:>10.1%}{report['log_loss']:>10.3f}")
    print(
        f"{'Baseline':<24}{report['baseline_accuracy']:>10.1%}"
        f"{report['baseline_log_loss']:>10.3f}"
    )
    print("\nPredictions (columns) against actual results (rows):")
    print(report["confusion"].to_string())


def main():
    parser = argparse.ArgumentParser(description="Premier League match predictor")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("evaluate", help="measure accuracy on held-out matches")
    predict = commands.add_parser("predict", help="predict one match")
    predict.add_argument("home", help='home team, e.g. "Arsenal"')
    predict.add_argument("away", help='away team, e.g. "Chelsea"')
    args = parser.parse_args()

    if args.command == "evaluate":
        print_evaluation(evaluate())
        return

    try:
        home, away, probabilities, last_date = predict_match(args.home, args.away)
    except ValueError as error:
        parser.error(str(error))
    print(f"{home} vs {away} (form as of {last_date:%d %B %Y})")
    for code, label in LABELS.items():
        print(f"  {label:<10}{probabilities[code]:.1%}")


if __name__ == "__main__":
    main()
