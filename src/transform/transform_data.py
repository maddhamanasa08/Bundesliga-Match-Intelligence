
import csv
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_DIR / "data" / "raw"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Output table columns
TABLE_COLUMNS = {
    "dim_league": [
        "league_shortcut", "league_name", "tier"
    ],
    "dim_team": [
        "team_id", "team_name", "short_name", "icon_url"
    ],
    "dim_venue": [
        "venue_id", "city", "stadium"
    ],
    "fact_match": [
        "match_id", "league_shortcut", "season_start_year",
        "matchday", "kickoff_utc", "home_team_id",
        "away_team_id", "home_goals_ht", "away_goals_ht",
        "home_goals_ft", "away_goals_ft", "is_finished",
        "attendance", "venue_id", "last_update_utc"
    ],
    "fact_goal": [
        "goal_id", "match_id", "minute", "scorer_id",
        "scorer_name", "score_home_after", "score_away_after",
        "is_penalty", "is_own_goal", "is_overtime"
    ],
    "table_validation": [
        "league_shortcut", "season_start_year", "team_id",
        "official_points", "computed_points", "points_diff"
    ]
}

leagues = {}
teams = {}
venues = {}
matches = {}
goals = {}

def to_int(value):
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def get_result(match, kind, result_id=None):
    results = match.get("matchResults") or []

    # First, check resultTypeKind
    for result in results:
        if result.get("resultTypeKind") == kind:
            return result

    # Check resultName as an alternative
    result_names = {
        "After90Minutes": "Endergebnis",
        "HalfTime": "Halbzeit"
    }

    expected_name = result_names.get(kind)

    if expected_name:
        for result in results:
            if result.get("resultName") == expected_name:
                return result

    # Finally, use resultTypeID as fallback
    if result_id is not None:
        for result in results:
            if result.get("resultTypeID") == result_id:
                return result

    return None 


def write_csv(table_name, records):
    output_file = OUTPUT_DIR / f"{table_name}.csv"

    with open(output_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=TABLE_COLUMNS[table_name]
        )
        writer.writeheader()
        writer.writerows(records)

    print(f"{table_name}: {len(records)} records saved")


# Read all raw JSON files
json_files = sorted(RAW_DIR.glob("*.json"))

total_raw_matches = 0
skipped_matches = 0

for json_file in json_files:

    print(f"Processing {json_file.name}")

    with open(json_file, "r", encoding="utf-8") as file:
        data = json.load(file)

    league = json_file.name.split("_")[0]
    season = int(json_file.stem.split("_")[1])

    tier = 1 if league == "bl1" else 2
    league_name = (
        "1. Fussball-Bundesliga"
        if tier == 1
        else "2. Fussball-Bundesliga"
    )

    leagues[league] = {
        "league_shortcut": league,
        "league_name": league_name,
        "tier": tier
    }

    for match in data:

        total_raw_matches += 1

        match_id = to_int(match.get("matchID"))
        home = match.get("team1") or {}
        away = match.get("team2") or {}

        home_id = to_int(home.get("teamId"))
        away_id = to_int(away.get("teamId"))

        kickoff = match.get("matchDateTimeUTC")

        if (
            match_id is None
            or home_id is None
            or away_id is None
            or home_id == away_id
            or not kickoff
        ):
            skipped_matches += 1
            continue

        # Extract teams
        for team in [home, away]:

            team_id = to_int(team.get("teamId"))

            if team_id is not None:
                teams[team_id] = {
                    "team_id": team_id,
                    "team_name": team.get("teamName"),
                    "short_name": team.get("shortName"),
                    "icon_url": team.get("teamIconUrl")
                }

        # Extract venue
        location = match.get("location") or {}
        venue_id = to_int(location.get("locationID"))

        if venue_id is not None:
            venues[venue_id] = {
                "venue_id": venue_id,
                "city": location.get("locationCity"),
                "stadium": location.get("locationStadium")
            }

        # Extract halftime and full-time scores
        halftime = get_result(
            match, "HalfTime", result_id=1
        )

        fulltime = get_result(
            match, "After90Minutes", result_id=2
        )

        matchday = to_int(
            (match.get("group") or {}).get("groupOrderID")
        )

        if matchday is None:
            matchday = 0

        matches[match_id] = {
            "match_id": match_id,
            "league_shortcut": league,
            "season_start_year": season,
            "matchday": matchday,
            "kickoff_utc": kickoff,
            "home_team_id": home_id,
            "away_team_id": away_id,
            "home_goals_ht": (
                to_int(halftime.get("pointsTeam1"))
                if halftime else None
            ),
            "away_goals_ht": (
                to_int(halftime.get("pointsTeam2"))
                if halftime else None
            ),
            "home_goals_ft": (
                to_int(fulltime.get("pointsTeam1"))
                if fulltime else None
            ),
            "away_goals_ft": (
                to_int(fulltime.get("pointsTeam2"))
                if fulltime else None
            ),
            "is_finished": bool(match.get("matchIsFinished")),
            "attendance": to_int(match.get("numberOfViewers")),
            "venue_id": venue_id,
            "last_update_utc": match.get("lastUpdateDateTime")
        }

        # Extract individual goals
        for goal in match.get("goals") or []:

            goal_id = to_int(goal.get("goalID"))

            if goal_id is None:
                continue

            score_home = to_int(goal.get("scoreTeam1"))
            score_away = to_int(goal.get("scoreTeam2"))

            if score_home is None or score_away is None:
                continue

            goals[goal_id] = {
                "goal_id": goal_id,
                "match_id": match_id,
                "minute": to_int(goal.get("matchMinute")),
                "scorer_id": to_int(goal.get("goalGetterID")),
                "scorer_name": goal.get("goalGetterName"),
                "score_home_after": score_home,
                "score_away_after": score_away,
                "is_penalty": bool(goal.get("isPenalty")),
                "is_own_goal": bool(goal.get("isOwnGoal")),
                "is_overtime": bool(goal.get("isOvertime"))
            }


# Prepare table records
records = {
    "dim_league": list(leagues.values()),
    "dim_team": list(teams.values()),
    "dim_venue": list(venues.values()),
    "fact_match": list(matches.values()),
    "fact_goal": list(goals.values()),
    "table_validation": []
}

# Save all processed datasets
for table_name, rows in records.items():
    write_csv(table_name, rows)

print("\n========== TRANSFORMATION SUMMARY ==========")
print("Raw JSON files:", len(json_files))
print("Raw match records:", total_raw_matches)
print("Skipped invalid matches:", skipped_matches)
print("Unique teams:", len(teams))
print("Unique venues:", len(venues))
print("Unique matches:", len(matches))
print("Unique goals:", len(goals))
print("Processed files:", OUTPUT_DIR)
print("============================================")
