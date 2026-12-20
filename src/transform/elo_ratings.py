
import pandas as pd
import numpy as np
from pathlib import Path

# =========================================================
# 1. PATHS AND SETTINGS
# =========================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"

TRAIN_END_YEAR = 2018

K_VALUES = [10, 15, 20, 25, 30, 35, 40]
HOME_ADVANTAGE_VALUES = [0, 25, 50, 75, 100, 125, 150, 175, 200]

INITIAL_RATING = 1500
RATING_SCALE = 400

LEAGUE_COL = "league_shortcut"
SEASON_COL = "season_start_year"

# =========================================================
# 2. LOAD MATCH DATA
# =========================================================

matches = pd.read_csv(DATA_DIR / "fact_match.csv")

matches = matches[
    (matches["is_finished"] == True)
    & matches["home_goals_ft"].notna()
    & matches["away_goals_ft"].notna()
].copy()

matches["home_goals_ft"] = matches["home_goals_ft"].astype(int)
matches["away_goals_ft"] = matches["away_goals_ft"].astype(int)

matches["kickoff_utc"] = pd.to_datetime(
    matches["kickoff_utc"], errors="coerce", utc=True
)

matches = matches.dropna(subset=["kickoff_utc"])

matches = matches.sort_values(
    ["kickoff_utc", "match_id"]
).reset_index(drop=True)

matches["actual_result"] = np.select(
    [
        matches["home_goals_ft"] > matches["away_goals_ft"],
        matches["home_goals_ft"] == matches["away_goals_ft"]
    ],
    ["Home Win", "Draw"],
    default="Away Win"
)

train_matches = matches[
    matches[SEASON_COL] <= TRAIN_END_YEAR
].copy()

test_matches = matches[
    matches[SEASON_COL] > TRAIN_END_YEAR
].copy()

print("=" * 60)
print("BUNDESLIGA MULTINOMIAL ELO MODEL")
print("=" * 60)

print("Total completed matches:", len(matches))
print("Training matches:", len(train_matches))
print("Testing matches:", len(test_matches))

if len(train_matches) == 0 or len(test_matches) == 0:
    raise ValueError("Training or testing dataset is empty.")

# =========================================================
# 3. MULTINOMIAL LOGISTIC REGRESSION
# =========================================================

def softmax(logits):
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_values = np.exp(logits)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


def encode_results(results):
    mapping = {
        "Home Win": 0,
        "Draw": 1,
        "Away Win": 2
    }
    return np.array([mapping[value] for value in results])


def fit_multinomial_model(rating_differences, actual_results):
    x = np.asarray(rating_differences, dtype=float)
    y = encode_results(actual_results)

    mean_x = np.mean(x)
    std_x = np.std(x)

    if std_x == 0:
        std_x = 1.0

    x_scaled = (x - mean_x) / std_x

    X = np.column_stack([
        np.ones(len(x_scaled)),
        x_scaled
    ])

    Y = np.eye(3)[y]

    weights = np.zeros((2, 3))

    learning_rate = 0.05
    iterations = 5000
    regularization = 0.01

    for _ in range(iterations):
        probabilities = softmax(X @ weights)

        gradient = (X.T @ (probabilities - Y)) / len(X)

        gradient[1:, :] += regularization * weights[1:, :]

        weights -= learning_rate * gradient

    return {
        "mean_x": mean_x,
        "std_x": std_x,
        "weights": weights
    }


def predict_multinomial_probabilities(rating_differences, model):
    x = np.asarray(rating_differences, dtype=float)

    x_scaled = (x - model["mean_x"]) / model["std_x"]

    X = np.column_stack([
        np.ones(len(x_scaled)),
        x_scaled
    ])

    probabilities = softmax(X @ model["weights"])

    return probabilities


# =========================================================
# 4. ELO RATING FUNCTIONS
# =========================================================

def expected_home_score(home_rating, away_rating, home_bonus):
    difference = home_rating + home_bonus - away_rating

    return 1 / (
        1 + 10 ** (-difference / RATING_SCALE)
    )


def goal_difference_multiplier(goal_difference, rating_difference):
    multiplier = np.log(abs(goal_difference) + 1)

    rating_factor = (
        2.2 /
        (2.2 + 0.001 * abs(rating_difference))
    )

    return multiplier * rating_factor


def actual_home_score(result):
    if result == "Home Win":
        return 1.0
    elif result == "Draw":
        return 0.5
    return 0.0


# =========================================================
# 5. RUN CHRONOLOGICAL ELO
# =========================================================

def run_elo(data, k_factor, home_bonus, probability_model=None):
    ratings = {}
    league_averages = {}

    prediction_records = []
    rating_history = []
    team_match_history = []

    for _, match in data.iterrows():

        league = match[LEAGUE_COL]
        match_id = match["match_id"]

        home_team = match["home_team_id"]
        away_team = match["away_team_id"]

        home_goals = int(match["home_goals_ft"])
        away_goals = int(match["away_goals_ft"])

        result = match["actual_result"]

        # Initialize league rating dictionary
        if league not in ratings:
            ratings[league] = {}

        if league not in league_averages:
            league_averages[league] = INITIAL_RATING

        league_ratings = ratings[league]

        # Initialize unseen teams at current league average
        if home_team not in league_ratings:
            league_ratings[home_team] = league_averages[league]

        if away_team not in league_ratings:
            league_ratings[away_team] = league_averages[league]

        home_before = league_ratings[home_team]
        away_before = league_ratings[away_team]

        rating_difference = (
            home_before + home_bonus - away_before
        )

        expected = expected_home_score(
            home_before,
            away_before,
            home_bonus
        )

        # Predict before updating ratings
        if probability_model is not None:

            probabilities = predict_multinomial_probabilities(
                [rating_difference],
                probability_model
            )[0]

            p_home = float(probabilities[0])
            p_draw = float(probabilities[1])
            p_away = float(probabilities[2])

            predicted_classes = [
                "Home Win",
                "Draw",
                "Away Win"
            ]

            predicted_result = predicted_classes[
                int(np.argmax(probabilities))
            ]

            prediction_records.append({
                "match_id": match_id,
                "league_shortcut": league,
                "season_start_year": match[SEASON_COL],
                "kickoff_utc": match["kickoff_utc"],
                "home_team_id": home_team,
                "away_team_id": away_team,
                "home_goals_ft": home_goals,
                "away_goals_ft": away_goals,
                "rating_difference": rating_difference,
                "p_home_win": p_home,
                "p_draw": p_draw,
                "p_away_win": p_away,
                "predicted_result": predicted_result,
                "actual_result": result,
                "actual_draw": int(result == "Draw")
            })

        # Elo update after prediction
        actual = actual_home_score(result)

        goal_difference = home_goals - away_goals

        multiplier = goal_difference_multiplier(
            goal_difference,
            rating_difference
        )

        change = (
            k_factor
            * multiplier
            * (actual - expected)
        )

        home_after = home_before + change
        away_after = away_before - change

        league_ratings[home_team] = home_after
        league_ratings[away_team] = away_after

        # Save rating history
        rating_history.append({
            "match_id": match_id,
            "league_shortcut": league,
            "season_start_year": match[SEASON_COL],
            "team_id": home_team,
            "rating_before": home_before,
            "rating_after": home_after,
            "k_factor": k_factor
        })

        rating_history.append({
            "match_id": match_id,
            "league_shortcut": league,
            "season_start_year": match[SEASON_COL],
            "team_id": away_team,
            "rating_before": away_before,
            "rating_after": away_after,
            "k_factor": k_factor
        })

        team_match_history.append({
            "match_id": match_id,
            "league_shortcut": league,
            "season_start_year": match[SEASON_COL],
            "team_id": home_team,
            "opponent_team_id": away_team,
            "rating_before": home_before,
            "rating_after": home_after,
            "k_factor": k_factor
        })

        team_match_history.append({
            "match_id": match_id,
            "league_shortcut": league,
            "season_start_year": match[SEASON_COL],
            "team_id": away_team,
            "opponent_team_id": home_team,
            "rating_before": away_before,
            "rating_after": away_after,
            "k_factor": k_factor
        })

        # Update league average after match
        league_averages[league] = np.mean(
            list(league_ratings.values())
        )

    final_ratings = []

    for league, team_ratings in ratings.items():
        for team_id, rating in team_ratings.items():
            final_ratings.append({
                "league_shortcut": league,
                "team_id": team_id,
                "final_elo_rating": rating
            })

    return (
        pd.DataFrame(prediction_records),
        pd.DataFrame(rating_history),
        pd.DataFrame(team_match_history),
        pd.DataFrame(final_ratings)
    )


# =========================================================
# 6. MULTICLASS BRIER SCORE
# =========================================================

def multiclass_brier_score(actual_results, probabilities):
    actual_encoded = encode_results(actual_results)
    actual_one_hot = np.eye(3)[actual_encoded]

    return np.mean(
        np.sum((probabilities - actual_one_hot) ** 2, axis=1)
    )


# =========================================================
# 7. TRAINING-ONLY PARAMETER SEARCH
# =========================================================

print("\nStarting training-only parameter search...")

parameter_records = []

for k in K_VALUES:
    for home_bonus in HOME_ADVANTAGE_VALUES:

        _, _, _, _ = run_elo(
            train_matches,
            k,
            home_bonus,
            probability_model=None
        )

        # Build chronological training rating differences
        train_ratings = {}
        league_averages = {}

        differences = []

        for _, match in train_matches.iterrows():

            league = match[LEAGUE_COL]

            if league not in train_ratings:
                train_ratings[league] = {}
                league_averages[league] = INITIAL_RATING

            ratings = train_ratings[league]

            home_team = match["home_team_id"]
            away_team = match["away_team_id"]

            if home_team not in ratings:
                ratings[home_team] = league_averages[league]

            if away_team not in ratings:
                ratings[away_team] = league_averages[league]

            home_before = ratings[home_team]
            away_before = ratings[away_team]

            difference = (
                home_before + home_bonus - away_before
            )

            differences.append(difference)

            expected = expected_home_score(
                home_before,
                away_before,
                home_bonus
            )

            actual = actual_home_score(
                match["actual_result"]
            )

            gd = (
                int(match["home_goals_ft"])
                - int(match["away_goals_ft"])
            )

            multiplier = goal_difference_multiplier(
                gd,
                difference
            )

            change = (
                k * multiplier * (actual - expected)
            )

            ratings[home_team] += change
            ratings[away_team] -= change

            league_averages[league] = np.mean(
                list(ratings.values())
            )

        model = fit_multinomial_model(
            differences,
            train_matches["actual_result"].tolist()
        )

        probabilities = predict_multinomial_probabilities(
            differences,
            model
        )

        brier = multiclass_brier_score(
            train_matches["actual_result"].tolist(),
            probabilities
        )

        parameter_records.append({
            "k_factor": k,
            "home_advantage": home_bonus,
            "training_brier_score": brier
        })

        print(
            f"K={k}, Home={home_bonus}, Brier={brier:.6f}"
        )


parameter_search = pd.DataFrame(parameter_records)

parameter_search = parameter_search.sort_values(
    "training_brier_score"
).reset_index(drop=True)

best_row = parameter_search.iloc[0]

BEST_K = int(best_row["k_factor"])
BEST_HOME_ADVANTAGE = int(best_row["home_advantage"])

print("\nBest parameters:")
print("K factor:", BEST_K)
print("Home advantage:", BEST_HOME_ADVANTAGE)
print(
    "Training Brier:",
    round(best_row["training_brier_score"], 6)
)

# =========================================================
# 8. FIT FINAL PROBABILITY MODEL ON TRAINING ONLY
# =========================================================

print("\nFitting final multinomial model on training data...")

train_differences = []

train_ratings = {}
league_averages = {}

for _, match in train_matches.iterrows():

    league = match[LEAGUE_COL]

    if league not in train_ratings:
        train_ratings[league] = {}
        league_averages[league] = INITIAL_RATING

    ratings = train_ratings[league]

    home_team = match["home_team_id"]
    away_team = match["away_team_id"]

    if home_team not in ratings:
        ratings[home_team] = league_averages[league]

    if away_team not in ratings:
        ratings[away_team] = league_averages[league]

    home_before = ratings[home_team]
    away_before = ratings[away_team]

    difference = (
        home_before + BEST_HOME_ADVANTAGE - away_before
    )

    train_differences.append(difference)

    expected = expected_home_score(
        home_before,
        away_before,
        BEST_HOME_ADVANTAGE
    )

    actual = actual_home_score(match["actual_result"])

    gd = (
        int(match["home_goals_ft"])
        - int(match["away_goals_ft"])
    )

    multiplier = goal_difference_multiplier(
        gd,
        difference
    )

    change = (
        BEST_K * multiplier * (actual - expected)
    )

    ratings[home_team] += change
    ratings[away_team] -= change

    league_averages[league] = np.mean(
        list(ratings.values())
    )

FINAL_PROBABILITY_MODEL = fit_multinomial_model(
    train_differences,
    train_matches["actual_result"].tolist()
)

# =========================================================
# 9. GENERATE CHRONOLOGICAL PREDICTIONS
# =========================================================

print("\nGenerating final predictions...")

(
    all_predictions,
    rating_history,
    team_match_history,
    final_ratings
) = run_elo(
    matches,
    BEST_K,
    BEST_HOME_ADVANTAGE,
    probability_model=FINAL_PROBABILITY_MODEL
)

train_predictions = all_predictions[
    all_predictions[SEASON_COL] <= TRAIN_END_YEAR
].copy()

test_predictions = all_predictions[
    all_predictions[SEASON_COL] > TRAIN_END_YEAR
].copy()

# =========================================================
# 10. EVALUATE MODEL
# =========================================================

def evaluate_predictions(data, label):

    actual = data["actual_result"].tolist()

    probabilities = data[
        ["p_home_win", "p_draw", "p_away_win"]
    ].to_numpy()

    predicted = data["predicted_result"].tolist()

    accuracy = np.mean(
        np.array(actual) == np.array(predicted)
    )

    brier = multiclass_brier_score(
        actual,
        probabilities
    )

    print(f"\n{label} RESULTS")
    print("-" * 40)
    print("Matches:", len(data))
    print("Accuracy:", round(accuracy, 6))
    print("Multiclass Brier Score:", round(brier, 6))

    print("\nPredicted outcome counts:")
    print(data["predicted_result"].value_counts())

    print("\nAverage probabilities:")
    print(
        data[
            ["p_home_win", "p_draw", "p_away_win"]
        ].mean().round(4)
    )

    return accuracy, brier


train_accuracy, train_brier = evaluate_predictions(
    train_predictions,
    "TRAINING"
)

test_accuracy, test_brier = evaluate_predictions(
    test_predictions,
    "TEST"
)

# =========================================================
# 11. SAVE OUTPUT FILES
# =========================================================

all_predictions.to_csv(
    DATA_DIR / "elo_predictions.csv",
    index=False
)

test_predictions.to_csv(
    DATA_DIR / "elo_test_predictions.csv",
    index=False
)

rating_history.to_csv(
    DATA_DIR / "elo_rating_history.csv",
    index=False
)

team_match_history.to_csv(
    DATA_DIR / "elo_team_match_history.csv",
    index=False
)

final_ratings.to_csv(
    DATA_DIR / "final_elo_ratings.csv",
    index=False
)

parameter_search.to_csv(
    DATA_DIR / "elo_parameter_search.csv",
    index=False
)

metrics = pd.DataFrame([{
    "best_k_factor": BEST_K,
    "best_home_advantage": BEST_HOME_ADVANTAGE,
    "train_matches": len(train_predictions),
    "test_matches": len(test_predictions),
    "train_accuracy": train_accuracy,
    "train_brier_score": train_brier,
    "test_accuracy": test_accuracy,
    "test_brier_score": test_brier
}])

metrics.to_csv(
    DATA_DIR / "elo_model_metrics.csv",
    index=False
)

# =========================================================
# 12. VALIDATE PROBABILITIES
# =========================================================

probability_sums = (
    test_predictions["p_home_win"]
    + test_predictions["p_draw"]
    + test_predictions["p_away_win"]
)

if not np.allclose(probability_sums, 1.0, atol=1e-6):
    raise ValueError("Probability validation failed!")

print("\nProbability validation: PASSED")

print("\nFinal Elo ratings - Top 10:")
print(
    final_ratings.sort_values(
        "final_elo_rating",
        ascending=False
    ).head(10).to_string(index=False)
)

print("\nAll output files saved successfully.")
print("Elo model execution completed.")
