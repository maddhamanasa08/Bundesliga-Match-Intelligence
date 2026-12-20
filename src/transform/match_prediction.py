
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"

# Load Elo ratings and team details
ratings = pd.read_csv(DATA_DIR / "final_elo_ratings.csv")
teams = pd.read_csv(DATA_DIR / "dim_team.csv")

ratings = ratings.merge(teams, on="team_id")

rating_dict = dict(
    zip(ratings["team_id"], ratings["elo_rating"])
)

team_names = dict(
    zip(teams["team_id"], teams["team_name"])
)

HOME_ADVANTAGE = 100
DRAW_BASE = 0.25


def predict_match(home_team_id, away_team_id):

    if home_team_id not in rating_dict:
        raise ValueError("Home team has no Elo rating.")

    if away_team_id not in rating_dict:
        raise ValueError("Away team has no Elo rating.")

    home_rating = rating_dict[home_team_id]
    away_rating = rating_dict[away_team_id]

    difference = (
        home_rating + HOME_ADVANTAGE - away_rating
    )

    expected_home = 1 / (
        1 + 10 ** (-difference / 400)
    )

    # Estimate draw probability
    draw_probability = DRAW_BASE * (
        1 - abs(2 * expected_home - 1)
    )

    home_probability = (
        expected_home * (1 - draw_probability)
    )

    away_probability = (
        (1 - expected_home) * (1 - draw_probability)
    )

    total = (
        home_probability +
        draw_probability +
        away_probability
    )

    home_probability /= total
    draw_probability /= total
    away_probability /= total

    probabilities = {
        "Home Win": round(home_probability * 100, 2),
        "Draw": round(draw_probability * 100, 2),
        "Away Win": round(away_probability * 100, 2)
    }

    prediction = max(
        probabilities,
        key=probabilities.get
    )

    return probabilities, prediction


if __name__ == "__main__":

    print("\nAVAILABLE TEAMS")

    for team_id, name in team_names.items():
        if team_id in rating_dict:
            print(f"{team_id}: {name}")

    print("\nEnter team IDs to predict a match.")

    home_id = int(input("Enter Home Team ID: "))
    away_id = int(input("Enter Away Team ID: "))

    probabilities, prediction = predict_match(
        home_id, away_id
    )

    print("\nMATCH PREDICTION")
    print("-----------------------------")
    print("Home:", team_names[home_id])
    print("Away:", team_names[away_id])

    for outcome, probability in probabilities.items():
        print(f"{outcome}: {probability}%")

    print("\nPredicted Outcome:", prediction)
