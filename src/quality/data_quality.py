
import pandas as pd
from pathlib import Path


# =====================================================
# 1. PROJECT PATHS
# =====================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"

matches = pd.read_csv(DATA_DIR / "fact_match.csv")
goals = pd.read_csv(DATA_DIR / "fact_goal.csv")
teams = pd.read_csv(DATA_DIR / "dim_team.csv")
elo = pd.read_csv(DATA_DIR / "elo_rating_history.csv")
sim = pd.read_csv(DATA_DIR / "monte_carlo_results.csv")


# =====================================================
# 2. DATA QUALITY CHECKS
# =====================================================

checks = []


def add_check(name, passed, details):
    checks.append({
        "check_name": name,
        "status": "PASS" if passed else "FAIL",
        "details": details
    })


# Check 1: Total matches
add_check(
    "Total matches",
    len(matches) == 9792,
    f"Found {len(matches)} matches; expected 9792"
)

# Check 2: Duplicate match IDs
duplicates = matches["match_id"].duplicated().sum()
add_check(
    "Duplicate match IDs",
    duplicates == 0,
    f"Found {duplicates} duplicate match IDs"
)

# Check 3: Missing home teams
missing_home = matches["home_team_id"].isna().sum()
add_check(
    "Missing home teams",
    missing_home == 0,
    f"Found {missing_home} missing home team IDs"
)

# Check 4: Missing away teams
missing_away = matches["away_team_id"].isna().sum()
add_check(
    "Missing away teams",
    missing_away == 0,
    f"Found {missing_away} missing away team IDs"
)

# Check 5: Same home and away team
same_team = (
    matches["home_team_id"] == matches["away_team_id"]
).sum()
add_check(
    "Home team differs from away team",
    same_team == 0,
    f"Found {same_team} invalid matches"
)

# Check 6: Negative full-time scores
negative_scores = (
    (matches["home_goals_ft"] < 0) |
    (matches["away_goals_ft"] < 0)
).sum()
add_check(
    "Non-negative full-time scores",
    negative_scores == 0,
    f"Found {negative_scores} matches with negative scores"
)

# Check 7: Missing kickoff dates
missing_dates = matches["kickoff_utc"].isna().sum()
add_check(
    "Missing kickoff dates",
    missing_dates == 0,
    f"Found {missing_dates} missing kickoff dates"
)

# Check 8: Match team references
known_teams = set(teams["team_id"])
unknown_teams = (
    ~matches["home_team_id"].isin(known_teams) |
    ~matches["away_team_id"].isin(known_teams)
).sum()
add_check(
    "Valid match team references",
    unknown_teams == 0,
    f"Found {unknown_teams} matches with unknown team IDs"
)

# Check 9: Goal match references
known_matches = set(matches["match_id"])
orphan_goals = (~goals["match_id"].isin(known_matches)).sum()
add_check(
    "Valid goal match references",
    orphan_goals == 0,
    f"Found {orphan_goals} goals without a valid match"
)

# Check 10: Total goals
add_check(
    "Total goals",
    len(goals) == 27982,
    f"Found {len(goals)} goals; expected 27982"
)

# Check 11: Elo rating range
invalid_elo = (
    elo["rating_after"].isna() |
    (elo["rating_after"] < 1000) |
    (elo["rating_after"] > 2200)
).sum()
add_check(
    "Elo rating range",
    invalid_elo == 0,
    f"Found {invalid_elo} invalid Elo ratings"
)

# Check 12: Simulation count
invalid_simulations = (sim["n_sims"] != 10000).sum()
add_check(
    "Simulation count",
    invalid_simulations == 0 and len(sim) == 18,
    f"Found {len(sim)} teams; invalid simulation rows: {invalid_simulations}"
)

# Check 13: Title probabilities sum to one
title_sum = sim["p_title"].sum()
add_check(
    "Title probabilities sum to one",
    abs(title_sum - 1.0) < 0.001,
    f"Title probability sum: {title_sum:.4f}"
)

# Check 14: Probability values are valid
probability_columns = [
    "p_title",
    "p_top4",
    "p_relegation"
]

invalid_probabilities = (
    (sim[probability_columns] < 0) |
    (sim[probability_columns] > 1)
).any(axis=1).sum()

add_check(
    "Simulation probabilities between zero and one",
    invalid_probabilities == 0,
    f"Found {invalid_probabilities} invalid probability rows"
)

# =====================================================
# 3. ADDITIONAL LEAGUE AND SEASON CHECKS
# =====================================================

# Check 15: Every league-season has 306 matches
season_counts = matches.groupby(
    ["league_shortcut", "season_start_year"]
).size()

valid_season_counts = (
    len(season_counts) == 32
    and (season_counts == 306).all()
)

add_check(
    "306 matches per league-season",
    valid_season_counts,
    f"Found {len(season_counts)} league-seasons; "
    f"invalid groups: {(season_counts != 306).sum()}"
)


# Check 16: Every team plays 34 matches per season
home_appearances = matches[
    ["league_shortcut", "season_start_year", "home_team_id"]
].rename(columns={"home_team_id": "team_id"})

away_appearances = matches[
    ["league_shortcut", "season_start_year", "away_team_id"]
].rename(columns={"away_team_id": "team_id"})

all_appearances = pd.concat(
    [home_appearances, away_appearances],
    ignore_index=True
)

team_match_counts = all_appearances.groupby(
    ["league_shortcut", "season_start_year", "team_id"]
).size()

invalid_team_counts = (team_match_counts != 34).sum()

add_check(
    "34 matches per team per season",
    len(team_match_counts) == 576 and invalid_team_counts == 0,
    f"Found {len(team_match_counts)} team-season records; "
    f"invalid records: {invalid_team_counts}"
)


# Check 17: Matchdays cover 1 to 34
matchday_summary = matches.groupby(
    ["league_shortcut", "season_start_year"]
)["matchday"].agg(["min", "max", "nunique"])

valid_matchdays = (
    len(matchday_summary) == 32
    and (matchday_summary["min"] == 1).all()
    and (matchday_summary["max"] == 34).all()
    and (matchday_summary["nunique"] == 34).all()
)

add_check(
    "Matchdays cover 1 to 34",
    valid_matchdays,
    f"Invalid league-season matchday groups: "
    f"{(~(
        (matchday_summary['min'] == 1)
        & (matchday_summary['max'] == 34)
        & (matchday_summary['nunique'] == 34)
    )).sum()}"
)


# Check 18: All matches are finished
finished_values = matches["is_finished"].astype(str).str.lower()

finished_count = finished_values.isin(
    ["true", "1", "1.0"]
).sum()

add_check(
    "All matches are finished",
    finished_count == len(matches),
    f"Finished matches: {finished_count}; "
    f"total matches: {len(matches)}"
)
# =====================================================
# 3. DISPLAY RESULTS
# =====================================================

results = pd.DataFrame(checks)

print("\n" + "=" * 65)
print("BUNDESLIGA DATA QUALITY REPORT")
print("=" * 65)

print(results.to_string(index=False))

passed = (results["status"] == "PASS").sum()
failed = (results["status"] == "FAIL").sum()

print("\n" + "=" * 65)
print(f"TOTAL CHECKS: {len(results)}")
print(f"PASSED: {passed}")
print(f"FAILED: {failed}")
print("=" * 65)

# Save report
output_path = DATA_DIR / "data_quality_report.csv"
results.to_csv(output_path, index=False)

print(f"\nReport saved: {output_path}")

if failed > 0:
    raise ValueError("Data quality validation failed. Review the report.")
else:
    print("\nALL DATA QUALITY CHECKS PASSED.")
