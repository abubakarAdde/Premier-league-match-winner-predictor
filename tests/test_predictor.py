import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
import predictor


@pytest.fixture(scope="module")
def fixtures():
    return predictor.load_fixtures()


def test_each_match_appears_once(fixtures):
    assert not fixtures.duplicated(["home", "away", "date"]).any()
    first_season = fixtures[fixtures["date"] < "2021-08-01"]
    assert len(first_season) == 380


def test_team_names_are_consistent(fixtures):
    first_season = fixtures[fixtures["date"] < "2021-08-01"]
    assert (first_season["home"].value_counts() == 19).all()
    assert (first_season["away"].value_counts() == 19).all()
    assert first_season["home"].nunique() == 20


def test_features_do_not_use_the_match_result(fixtures):
    """Changing the last match's score must not change its own features."""
    changed = fixtures.copy()
    last = changed.index[-1]
    changed.loc[last, ["home_goals", "away_goals", "home_xg", "away_xg"]] = [9, 0, 9.0, 0.0]
    changed.loc[last, "result"] = "H"

    before, _ = predictor.build_dataset(fixtures)
    after, _ = predictor.build_dataset(changed)
    pd.testing.assert_series_equal(
        before.iloc[-1][predictor.FEATURES], after.iloc[-1][predictor.FEATURES]
    )


def test_model_beats_the_baseline():
    report = predictor.evaluate()
    assert report["accuracy"] > report["baseline_accuracy"]
    assert report["log_loss"] < report["baseline_log_loss"]


def test_prediction_is_a_probability_distribution():
    home, away, probabilities, _ = predictor.predict_match("wolves", "Arsenal")
    assert (home, away) == ("Wolverhampton Wanderers", "Arsenal")
    assert set(probabilities) == {"H", "D", "A"}
    assert sum(probabilities.values()) == pytest.approx(1)


@pytest.mark.parametrize("home, away", [("Arsenal", "Arsenal"), ("Arsenal", "Real Madrid")])
def test_bad_teams_are_rejected(home, away):
    with pytest.raises(ValueError):
        predictor.predict_match(home, away)
