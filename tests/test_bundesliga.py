
import pandas as pd
import pytest
from pathlib import Path


# =====================================================
# 1. PROJECT PATHS
# =====================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

TRAIN_FILE = DATA_DIR / "elo_predictions.csv"
TEST_FILE = DATA_DIR / "elo_test_predictions.csv"
ELO_FILE = DATA_DIR / "elo_rating_history.csv"

PROBABILITY_COLUMNS = [
    "p_home_win",
    "p_draw",
    "p_away_win"
]

VALID_RESULTS = {"Home Win", "Draw", "Away Win"}


# =====================================================
# 2. LOAD DATA
# =====================================================

@pytest.fixture(scope="module")
def train():
    # Keep only the actual training period
    data = pd.read_csv(TRAIN_FILE)
    return data[data["season_start_year"] <= 2018].copy()


@pytest.fixture(scope="module")
def test():
    return pd.read_csv(TEST_FILE)


@pytest.fixture(scope="module")
def elo():
    return pd.read_csv(ELO_FILE)


# =====================================================
# 3. FILE AND DATA TESTS
# =====================================================

def test_prediction_files_exist():
    assert TRAIN_FILE.exists()
    assert TEST_FILE.exists()
    assert ELO_FILE.exists()


def test_training_prediction_count(train):
    assert len(train) == 5508


def test_testing_prediction_count(test):
    assert len(test) == 4284


def test_required_prediction_columns(train, test):
    required = {
        "match_id",
        "season_start_year",
        "p_home_win",
        "p_draw",
        "p_away_win",
        "predicted_result",
        "actual_result"
    }

    assert required.issubset(train.columns)
    assert required.issubset(test.columns)


# =====================================================
# 4. TRAINING AND TESTING SEPARATION
# =====================================================

def test_training_seasons(train):
    assert train["season_start_year"].min() >= 2010
    assert train["season_start_year"].max() <= 2018


def test_testing_seasons(test):
    assert test["season_start_year"].min() >= 2019
    assert test["season_start_year"].max() <= 2025


def test_no_match_overlap(train, test):
    train_ids = set(train["match_id"])
    test_ids = set(test["match_id"])

    assert train_ids.isdisjoint(test_ids)


# =====================================================
# 5. PREDICTION PROBABILITY TESTS
# =====================================================

def test_training_probabilities_sum_to_one(train):
    totals = train[PROBABILITY_COLUMNS].sum(axis=1)
    assert (totals.sub(1).abs() < 0.001).all()


def test_testing_probabilities_sum_to_one(test):
    totals = test[PROBABILITY_COLUMNS].sum(axis=1)
    assert (totals.sub(1).abs() < 0.001).all()


def test_probabilities_are_between_zero_and_one(train, test):
    for predictions in [train, test]:
        assert predictions[PROBABILITY_COLUMNS].ge(0).all().all()
        assert predictions[PROBABILITY_COLUMNS].le(1).all().all()


def test_predicted_results_are_valid(train, test):
    for predictions in [train, test]:
        assert set(predictions["predicted_result"]).issubset(
            VALID_RESULTS
        )

        assert set(predictions["actual_result"]).issubset(
            VALID_RESULTS
        )


# =====================================================
# 6. ELO RATING TESTS
# =====================================================

def test_elo_rating_history_is_not_empty(elo):
    assert len(elo) > 0


def test_elo_ratings_are_within_expected_range(elo):
    assert elo["rating_before"].notna().all()
    assert elo["rating_after"].notna().all()

    assert elo["rating_before"].between(1000, 2200).all()
    assert elo["rating_after"].between(1000, 2200).all()


def test_no_duplicate_team_match_ratings(elo):
    duplicates = elo.duplicated(
        subset=["match_id", "team_id"]
    ).sum()

    assert duplicates == 0
