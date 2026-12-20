
import pandas as pd
import numpy as np
from pathlib import Path

# =====================================================
# 1. PATHS AND SETTINGS
# =====================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"

TRAIN_START = 2010
TRAIN_END = 2018
TEST_START = 2019
TEST_END = 2025

OUTCOMES = ["Home Win", "Draw", "Away Win"]

PROBABILITY_COLUMNS = [
    "p_home_win",
    "p_draw",
    "p_away_win"
]

# =====================================================
# 2. LOAD PREDICTIONS
# =====================================================

all_predictions = pd.read_csv(
    DATA_DIR / "elo_predictions.csv"
)

test = pd.read_csv(
    DATA_DIR / "elo_test_predictions.csv"
)
print("\nDRAW PREDICTION DIAGNOSTICS")

test = pd.read_csv(
    DATA_DIR / "elo_test_predictions.csv"
)

print("\nDraw probability summary:")
print(test["p_draw"].describe())

print("\nHighest predicted probability counts:")
probability_columns = [
    "p_home_win",
    "p_draw",
    "p_away_win"
]

print(
    test[probability_columns]
    .idxmax(axis=1)
    .value_counts()
)

print("\nMatches where draw probability is highest:")
print(
    test.loc[
        test[probability_columns]
        .idxmax(axis=1) == "p_draw",
        ["p_home_win", "p_draw", "p_away_win"]
    ].head(10)
)
if all_predictions.empty or test.empty:
    raise ValueError("Prediction files are empty.")

# Convert season column to numeric
all_predictions["season_start_year"] = pd.to_numeric(
    all_predictions["season_start_year"]
)

test["season_start_year"] = pd.to_numeric(
    test["season_start_year"]
)

# IMPORTANT:
# elo_predictions.csv contains all seasons.
# Filter it to training seasons only.

train = all_predictions[
    all_predictions["season_start_year"].between(
        TRAIN_START, TRAIN_END
    )
].copy()

test = test[
    test["season_start_year"].between(
        TEST_START, TEST_END
    )
].copy()

# =====================================================
# 3. VALIDATE DATA
# =====================================================

if train.empty or test.empty:
    raise ValueError("Training or testing data is empty.")

if not set(train["actual_result"]).issubset(OUTCOMES):
    raise ValueError("Unexpected training result labels.")

if not set(test["actual_result"]).issubset(OUTCOMES):
    raise ValueError("Unexpected testing result labels.")

if train["season_start_year"].max() >= test["season_start_year"].min():
    raise ValueError("Training and testing periods overlap.")

if test[PROBABILITY_COLUMNS].isna().any().any():
    raise ValueError("Missing Elo prediction probabilities.")

if not np.isfinite(
    test[PROBABILITY_COLUMNS].to_numpy()
).all():
    raise ValueError("Invalid Elo prediction probabilities.")

# Check that probabilities sum to approximately 1
probability_sums = test[PROBABILITY_COLUMNS].sum(axis=1)

if not np.allclose(probability_sums, 1.0, atol=0.001):
    raise ValueError("Elo probabilities do not sum to 1.")

print("DATA VALIDATION PASSED")
print("Training matches:", len(train))
print("Testing matches:", len(test))

# =====================================================
# 4. HISTORICAL BASELINE
# =====================================================

historical_frequencies = (
    train["actual_result"]
    .value_counts(normalize=True)
    .reindex(OUTCOMES, fill_value=0)
)

baseline_probabilities = historical_frequencies.to_numpy()

print("\nHISTORICAL BASELINE PROBABILITIES")

for outcome, probability in zip(
    OUTCOMES, baseline_probabilities
):
    print(f"{outcome}: {probability:.4f}")

# =====================================================
# 5. ACTUAL RESULTS AS ONE-HOT VECTORS
# =====================================================

actual = np.array([
    [1 if result == outcome else 0 for outcome in OUTCOMES]
    for result in test["actual_result"]
])

elo_probabilities = test[
    PROBABILITY_COLUMNS
].to_numpy()

baseline_matrix = np.tile(
    baseline_probabilities,
    (len(test), 1)
)

# =====================================================
# 6. METRICS
# =====================================================

def calculate_brier(actual_values, predicted_values):
    return float(np.mean(
        np.sum(
            (actual_values - predicted_values) ** 2,
            axis=1
        )
    ))


def calculate_accuracy(actual_labels, probabilities):
    predicted_indices = np.argmax(probabilities, axis=1)
    predicted_labels = np.array(OUTCOMES)[predicted_indices]

    return float(np.mean(
        predicted_labels == np.array(actual_labels)
    ))


elo_brier = calculate_brier(
    actual, elo_probabilities
)

baseline_brier = calculate_brier(
    actual, baseline_matrix
)

elo_accuracy = calculate_accuracy(
    test["actual_result"],
    elo_probabilities
)

baseline_accuracy = calculate_accuracy(
    test["actual_result"],
    baseline_matrix
)

comparison = pd.DataFrame([
    {
        "model": "Elo",
        "test_matches": len(test),
        "accuracy": elo_accuracy,
        "brier_score": elo_brier
    },
    {
        "model": "Naive Historical Baseline",
        "test_matches": len(test),
        "accuracy": baseline_accuracy,
        "brier_score": baseline_brier
    }
])

comparison.to_csv(
    DATA_DIR / "model_comparison.csv",
    index=False
)

# =====================================================
# 7. CALIBRATION TABLE
# =====================================================

calibration_rows = []

for index, outcome in enumerate(OUTCOMES):

    probabilities = elo_probabilities[:, index]
    actual_outcomes = actual[:, index]

    calibration_data = pd.DataFrame({
        "predicted_probability": probabilities,
        "actual_outcome": actual_outcomes
    })

    calibration_data["probability_bin"] = pd.cut(
        calibration_data["predicted_probability"],
        bins=np.linspace(0, 1, 11),
        include_lowest=True,
        duplicates="drop"
    )

    grouped = calibration_data.groupby(
        "probability_bin",
        observed=True
    )

    for bin_name, group in grouped:

        calibration_rows.append({
            "outcome": outcome,
            "probability_bin": str(bin_name),
            "matches": len(group),
            "mean_predicted_probability":
                group["predicted_probability"].mean(),
            "actual_frequency":
                group["actual_outcome"].mean()
        })

calibration = pd.DataFrame(calibration_rows)

calibration.to_csv(
    DATA_DIR / "elo_calibration.csv",
    index=False
)

# =====================================================
# 8. CONFUSION MATRIX
# =====================================================

predicted_indices = np.argmax(
    elo_probabilities,
    axis=1
)

predicted_labels = np.array(OUTCOMES)[predicted_indices]

confusion = pd.crosstab(
    pd.Categorical(
        test["actual_result"],
        categories=OUTCOMES
    ),
    pd.Categorical(
        predicted_labels,
        categories=OUTCOMES
    ),
    rownames=["Actual"],
    colnames=["Predicted"],
    dropna=False
)

confusion.to_csv(
    DATA_DIR / "elo_confusion_matrix.csv"
)

# =====================================================
# 9. DISPLAY RESULTS
# =====================================================

print("\n" + "=" * 55)
print("ELO BACKTESTING AND BASELINE COMPARISON")
print("=" * 55)

print("\nTRAINING PERIOD:")
print(
    int(train["season_start_year"].min()),
    "to",
    int(train["season_start_year"].max())
)

print("\nTESTING PERIOD:")
print(
    int(test["season_start_year"].min()),
    "to",
    int(test["season_start_year"].max())
)

print("\nTEST MATCHES:", len(test))

print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))

print("\nCONFUSION MATRIX")
print(confusion)

print("\nCALIBRATION TABLE")
print(calibration.to_string(index=False))

print("\nFILES SAVED:")
print("model_comparison.csv")
print("elo_calibration.csv")
print("elo_confusion_matrix.csv")

print("\nBACKTESTING COMPLETED.")
