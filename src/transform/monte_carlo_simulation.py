
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sklearn.linear_model import PoissonRegressor
import os

# =========================================================
# 1. PROJECT SETTINGS
# =========================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"

LEAGUE = "bl1"
SEASON = 2024
AS_OF_MATCHDAY = 20
N_SIMS = 10000
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)

# =========================================================
# 2. LOAD DATA
# =========================================================

matches = pd.read_csv(DATA_DIR / "fact_match.csv")
elo = pd.read_csv(DATA_DIR / "elo_rating_history.csv")
teams = pd.read_csv(DATA_DIR / "dim_team.csv")

matches["kickoff_utc"] = pd.to_datetime(
    matches["kickoff_utc"], utc=True
)

print("Matches loaded:", len(matches))
print("Elo history loaded:", len(elo))

# =========================================================
# 3. PREPARE ELO FEATURES FOR MODEL TRAINING
# =========================================================

rating_data = elo.merge(
    matches[
        [
            "match_id",
            "home_team_id",
            "away_team_id",
            "matchday",
            "kickoff_utc"
        ]
    ],
    on="match_id",
    how="inner"
)

home_ratings = rating_data[
    rating_data["team_id"] == rating_data["home_team_id"]
][["match_id", "rating_before"]].rename(
    columns={"rating_before": "home_elo"}
)

away_ratings = rating_data[
    rating_data["team_id"] == rating_data["away_team_id"]
][["match_id", "rating_before"]].rename(
    columns={"rating_before": "away_elo"}
)

model_data = matches.merge(
    home_ratings, on="match_id", how="inner"
).merge(
    away_ratings, on="match_id", how="inner"
)

model_data["elo_difference"] = (
    model_data["home_elo"] - model_data["away_elo"]
) / 400.0

# =========================================================
# 4. TRAIN POISSON GOAL MODELS
# Training seasons only: 2010-2018
# =========================================================

training = model_data[
    (model_data["league_shortcut"] == LEAGUE)
    & (model_data["season_start_year"] <= 2018)
    & (model_data["is_finished"] == True)
].copy()

training = training.dropna(
    subset=[
        "elo_difference",
        "home_goals_ft",
        "away_goals_ft"
    ]
)

if len(training) == 0:
    raise ValueError("No training matches found.")

X_home = training[["elo_difference"]]
X_away = -training[["elo_difference"]]

home_goal_model = PoissonRegressor(
    alpha=0.1,
    max_iter=1000
)

away_goal_model = PoissonRegressor(
    alpha=0.1,
    max_iter=1000
)

home_goal_model.fit(
    X_home,
    training["home_goals_ft"]
)

away_goal_model.fit(
    X_away,
    training["away_goals_ft"]
)

print("\nPoisson goal models trained.")
print("Training matches:", len(training))

# =========================================================
# 5. SELECT HISTORICAL SEASON AND MATCHDAY
# =========================================================

season_matches = matches[
    (matches["league_shortcut"] == LEAGUE)
    & (matches["season_start_year"] == SEASON)
].copy()

if season_matches.empty:
    raise ValueError("Selected league and season were not found.")

if not 0 <= AS_OF_MATCHDAY <= 34:
    raise ValueError("Matchday must be between 0 and 34.")

played = season_matches[
    (season_matches["matchday"] <= AS_OF_MATCHDAY)
    & (season_matches["is_finished"] == True)
].copy()

remaining = season_matches[
    season_matches["matchday"] > AS_OF_MATCHDAY
].copy()

if remaining.empty:
    raise ValueError("There are no remaining fixtures to simulate.")

team_ids = sorted(
    set(season_matches["home_team_id"].dropna().astype(int))
    | set(season_matches["away_team_id"].dropna().astype(int))
)

team_index = {
    team_id: index
    for index, team_id in enumerate(team_ids)
}

n_teams = len(team_ids)

print("\nSelected league:", LEAGUE)
print("Selected season:", SEASON)
print("As-of matchday:", AS_OF_MATCHDAY)
print("Teams:", n_teams)
print("Matches already played:", len(played))
print("Remaining matches:", len(remaining))

# =========================================================
# 6. CALCULATE CURRENT STANDINGS
# =========================================================

points = np.zeros(n_teams, dtype=float)
goal_difference = np.zeros(n_teams, dtype=float)
goals_for = np.zeros(n_teams, dtype=float)

for _, match in played.iterrows():

    home = team_index[int(match["home_team_id"])]
    away = team_index[int(match["away_team_id"])]

    hg = int(match["home_goals_ft"])
    ag = int(match["away_goals_ft"])

    goals_for[home] += hg
    goals_for[away] += ag

    goal_difference[home] += hg - ag
    goal_difference[away] += ag - hg

    if hg > ag:
        points[home] += 3
    elif hg < ag:
        points[away] += 3
    else:
        points[home] += 1
        points[away] += 1

# =========================================================
# 7. GET ELO RATINGS AS OF SELECTED MATCHDAY
# Do not use final_elo_ratings.csv
# =========================================================

history = elo.merge(
    matches[
        [
            "match_id",
            "matchday",
            "kickoff_utc"
        ]
    ],
    on="match_id",
    how="inner"
)

history = history[
    (history["league_shortcut"] == LEAGUE)
    & (
        (history["season_start_year"] < SEASON)
        | (
            (history["season_start_year"] == SEASON)
            & (history["matchday"] <= AS_OF_MATCHDAY)
        )
    )
].copy()

history = history.sort_values(
    ["season_start_year", "matchday", "kickoff_utc"]
)

current_ratings = (
    history.drop_duplicates(
        subset=["team_id"],
        keep="last"
    )
    .set_index("team_id")["rating_after"]
    .to_dict()
)

# Use 1500 only if a team has no available Elo history.
team_elo = np.array([
    current_ratings.get(team_id, 1500.0)
    for team_id in team_ids
])

# =========================================================
# 8. PREDICT GOALS FOR REMAINING FIXTURES
# =========================================================

remaining = remaining.sort_values(
    ["matchday", "kickoff_utc"]
).reset_index(drop=True)

home_indices = []
away_indices = []
home_lambdas = []
away_lambdas = []

for _, match in remaining.iterrows():

    home_id = int(match["home_team_id"])
    away_id = int(match["away_team_id"])

    home_idx = team_index[home_id]
    away_idx = team_index[away_id]

    elo_diff = (
        team_elo[home_idx] - team_elo[away_idx]
    ) / 400.0

    home_lambda = float(
        home_goal_model.predict(
            pd.DataFrame({"elo_difference": [elo_diff]})
        )[0]
    )

    away_lambda = float(
        away_goal_model.predict(
            pd.DataFrame({"elo_difference": [-elo_diff]})
        )[0]
    )

    home_indices.append(home_idx)
    away_indices.append(away_idx)

    home_lambdas.append(max(home_lambda, 0.05))
    away_lambdas.append(max(away_lambda, 0.05))

home_indices = np.array(home_indices)
away_indices = np.array(away_indices)

home_lambdas = np.array(home_lambdas)
away_lambdas = np.array(away_lambdas)

print("\nGoal predictions prepared.")

# =========================================================
# 9. RUN 10,000 VECTORIZED SIMULATIONS
# =========================================================

sim_points = np.tile(points, (N_SIMS, 1))
sim_gd = np.tile(goal_difference, (N_SIMS, 1))
sim_gf = np.tile(goals_for, (N_SIMS, 1))

# Generate all simulated scores together.
sim_home_goals = np.random.poisson(
    home_lambdas,
    size=(N_SIMS, len(remaining))
)

sim_away_goals = np.random.poisson(
    away_lambdas,
    size=(N_SIMS, len(remaining))
)

# Loop over fixtures, not over simulations.
for j in range(len(remaining)):

    hg = sim_home_goals[:, j]
    ag = sim_away_goals[:, j]

    home = home_indices[j]
    away = away_indices[j]

    sim_gf[:, home] += hg
    sim_gf[:, away] += ag

    sim_gd[:, home] += hg - ag
    sim_gd[:, away] += ag - hg

    home_win = hg > ag
    away_win = hg < ag
    draw = hg == ag

    sim_points[:, home] += (
        3 * home_win + draw
    )

    sim_points[:, away] += (
        3 * away_win + draw
    )

print("\nSimulations completed:", N_SIMS)

# =========================================================
# 10. CALCULATE FINAL RANKINGS AND PROBABILITIES
# =========================================================

# Ranking priority:
# 1. Points
# 2. Goal difference
# 3. Goals scored

rank_order = np.lexsort(
    (sim_gf, sim_gd, sim_points),
    axis=1
)[:, ::-1]

ranks = np.argsort(rank_order, axis=1)

title_probability = np.mean(ranks == 0, axis=0)
top4_probability = np.mean(ranks < 4, axis=0)

# Bottom two positions are counted as relegation positions.
relegation_probability = np.mean(
    ranks >= n_teams - 2,
    axis=0
)

expected_points = np.mean(sim_points, axis=0)

# =========================================================
# 11. CREATE RESULTS TABLE
# =========================================================

team_names = teams.set_index("team_id")["team_name"].to_dict()

results = pd.DataFrame({
    "league_shortcut": LEAGUE,
    "season_start_year": SEASON,
    "as_of_matchday": AS_OF_MATCHDAY,
    "team_id": team_ids,
    "team_name": [
        team_names.get(team_id, str(team_id))
        for team_id in team_ids
    ],
    "expected_points": expected_points,
    "p_title": title_probability,
    "p_top4": top4_probability,
    "p_relegation": relegation_probability,
    "n_sims": N_SIMS
})

results["run_at"] = datetime.now(timezone.utc)

results = results.sort_values(
    "expected_points",
    ascending=False
).reset_index(drop=True)

# =========================================================
# 12. VALIDATE RESULTS
# =========================================================

assert np.isclose(results["p_title"].sum(), 1.0)
assert np.isclose(results["p_top4"].sum(), 4.0)
assert np.isclose(results["p_relegation"].sum(), 2.0)

assert results["expected_points"].notna().all()
assert results["p_title"].between(0, 1).all()
assert results["p_top4"].between(0, 1).all()
assert results["p_relegation"].between(0, 1).all()

print("\nSIMULATION VALIDATION PASSED")

# =========================================================
# 13. SAVE CSV
# =========================================================

output_file = DATA_DIR / "monte_carlo_results.csv"

results.to_csv(output_file, index=False)

print("\nCSV saved:", output_file)

# =========================================================
# 14. SAVE RESULTS TO POSTGRESQL (SAFE RE-RUN)
# =========================================================

load_dotenv(ROOT / ".env")

database_url = os.getenv("DATABASE_URL")

if not database_url:
    raise ValueError("DATABASE_URL not found in .env file.")

engine = create_engine(database_url)

db_results = results[
    [
        "league_shortcut",
        "season_start_year",
        "as_of_matchday",
        "team_id",
        "expected_points",
        "p_title",
        "p_top4",
        "p_relegation",
        "n_sims",
        "run_at"
    ]
].copy()

# Identify the simulation run
selected_league = db_results["league_shortcut"].iloc[0]
selected_season = int(db_results["season_start_year"].iloc[0])
selected_matchday = int(db_results["as_of_matchday"].iloc[0])

try:
    with engine.begin() as connection:

        # Remove previous results for this exact simulation
        connection.execute(
            text("""
                DELETE FROM public.sim_results
                WHERE league_shortcut = :league
                  AND season_start_year = :season
                  AND as_of_matchday = :matchday
            """),
            {
                "league": selected_league,
                "season": selected_season,
                "matchday": selected_matchday
            }
        )

        # Insert the latest simulation results
        db_results.to_sql(
            "sim_results",
            connection,
            schema="public",
            if_exists="append",
            index=False
        )

    print("Previous simulation results replaced successfully.")
    print("Results saved to PostgreSQL: sim_results")

finally:
    engine.dispose()


# =========================================================
# 15. DISPLAY FINAL RESULTS
# =========================================================

print("\nMONTE CARLO SIMULATION RESULTS")
print("=" * 65)

print(
    results[
        [
            "team_name",
            "expected_points",
            "p_title",
            "p_top4",
            "p_relegation"
        ]
    ].to_string(index=False)
)

print("\nMONTE CARLO SIMULATION COMPLETED SUCCESSFULLY.")
