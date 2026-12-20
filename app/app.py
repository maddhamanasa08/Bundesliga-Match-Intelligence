
from pathlib import Path
import numpy as np
from sklearn.linear_model import PoissonRegressor
import pandas as pd
import plotly.express as px
import streamlit as st

# =====================================================
# 1. PROJECT PATHS
# =====================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

MATCH_FILE = DATA_DIR / "fact_match.csv"
TEAM_FILE = DATA_DIR / "dim_team.csv"

# =====================================================
# 2. STREAMLIT CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Bundesliga Match Intelligence",
    page_icon="⚽",
    layout="wide"
)

# =====================================================
# 3. LOAD DATA
# =====================================================
@st.cache_data
def load_team_data():
    return pd.read_csv(DATA_DIR / "dim_team.csv")

dim_team = load_team_data()
@st.cache_data
def load_data():
    matches = pd.read_csv(MATCH_FILE)
    teams = pd.read_csv(TEAM_FILE)

    matches["season_start_year"] = pd.to_numeric(
        matches["season_start_year"], errors="coerce"
    )

    matches["matchday"] = pd.to_numeric(
        matches["matchday"], errors="coerce"
    )

    for column in [
        "home_goals_ft",
        "away_goals_ft"
    ]:
        matches[column] = pd.to_numeric(
            matches[column], errors="coerce"
        )

    matches["is_finished"] = (
        matches["is_finished"]
        .astype(str)
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    return matches, teams


try:
    matches, teams = load_data()

except FileNotFoundError:
    st.error(
        "Required CSV files were not found. "
        "Check data/processed/fact_match.csv "
        "and dim_team.csv."
    )
    st.stop()

# =====================================================
# LOAD ELO HISTORY
# =====================================================

@st.cache_data
def load_elo_data():
    elo_ratings = pd.read_csv(
        DATA_DIR / "elo_rating_history.csv"
    )

    elo_matches = pd.read_csv(
        DATA_DIR / "elo_team_match_history.csv"
    )

    return elo_ratings, elo_matches
@st.cache_data
def load_predictions():
    predictions = pd.read_csv(DATA_DIR / "elo_predictions.csv")
    predictions["kickoff_utc"] = pd.to_datetime(
        predictions["kickoff_utc"],
        errors="coerce",
        utc=True
    )
    return predictions

try:
    predictions = load_predictions()
except FileNotFoundError:
    st.error("elo_predictions.csv is missing from data/processed.")
    st.stop()
@st.cache_data
def load_simulation_data():
    return pd.read_csv(DATA_DIR / "monte_carlo_results.csv")

try:
    simulation_data = load_simulation_data()
except FileNotFoundError:
    st.error("monte_carlo_results.csv is missing from data/processed.")
    st.stop()
@st.cache_data
def load_model_metrics():
    return pd.read_csv(DATA_DIR / "elo_model_metrics.csv")

try:
    model_metrics = load_model_metrics()
except FileNotFoundError:
    st.error("elo_model_metrics.csv is missing from data/processed.")
    st.stop()
@st.cache_data
def load_prediction_data():
    train_predictions = pd.read_csv(
        DATA_DIR / "elo_predictions.csv"
    )

    test_predictions = pd.read_csv(
        DATA_DIR / "elo_test_predictions.csv"
    )

    return train_predictions, test_predictions

try:
    elo_ratings, elo_matches = load_elo_data()
    train_predictions, test_predictions = load_prediction_data()

except FileNotFoundError as e:
    st.error(f"Required CSV file is missing: {e}")
    st.stop()

@st.cache_resource
def train_poisson_models():

    # Combine match data with pre-match Elo ratings
    rating_data = matches.merge(
        elo_ratings,
        on="match_id",
        how="inner"
    )

    # Extract home-team pre-match ratings
    home_ratings = rating_data[
        rating_data["team_id"] == rating_data["home_team_id"]
    ][["match_id", "rating_before"]].rename(
        columns={"rating_before": "home_elo"}
    )

    # Extract away-team pre-match ratings
    away_ratings = rating_data[
        rating_data["team_id"] == rating_data["away_team_id"]
    ][["match_id", "rating_before"]].rename(
        columns={"rating_before": "away_elo"}
    )

    # Combine both ratings with match data
    model_data = matches.merge(
        home_ratings,
        on="match_id",
        how="inner"
    ).merge(
        away_ratings,
        on="match_id",
        how="inner"
    )

    model_data["elo_difference"] = (
        model_data["home_elo"] - model_data["away_elo"]
    ) / 400.0

    models = {}

    # Train separate models for each league
    for league_name in model_data["league_shortcut"].unique():

        training = model_data[
            (model_data["league_shortcut"] == league_name)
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

        if training.empty:
            continue

        home_model = PoissonRegressor(
            alpha=0.1,
            max_iter=1000
        )

        away_model = PoissonRegressor(
            alpha=0.1,
            max_iter=1000
        )

        home_model.fit(
            training[["elo_difference"]],
            training["home_goals_ft"]
        )

        away_model.fit(
            -training[["elo_difference"]],
            training["away_goals_ft"]
        )

        models[league_name] = (home_model, away_model)

    return models


poisson_models = train_poisson_models()

# =====================================================
# 4. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("⚽ Bundesliga Intelligence")

st.sidebar.caption(
    "Elo Ratings | Match Predictions | Season Simulations"
)

page = st.sidebar.selectbox(
    "Navigate Dashboard",
    [
        "Time Machine Table",
        "Team Profile",
        "Match Predictor",
        "Title Race",
        "Home Advantage Lab",
        "Model Report Card",
        "Data Health"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Data source: OpenLigaDB\n\n"
    "Leagues: Bundesliga 1 and Bundesliga 2\n\n"
    "Seasons: 2010–2025"
)

# =====================================================
# 5. DASHBOARD HEADER
# =====================================================

st.title("Bundesliga Match Intelligence")

st.caption(
    "Historical football analysis, Elo ratings "
    "and predictive season simulations."
)

# =====================================================
# 6. TIME MACHINE TABLE
# =====================================================

if page == "Time Machine Table":

    st.header("Historical League Standings")

    st.write(
        "Explore Bundesliga standings by selecting "
        "a league, season and matchday."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        league = st.selectbox(
            "Select League",
            ["bl1", "bl2"],
            format_func=lambda x:
                "Bundesliga 1" if x == "bl1"
                else "Bundesliga 2"
        )

    available_seasons = sorted(
        matches.loc[
            matches["league_shortcut"] == league,
            "season_start_year"
        ].dropna().astype(int).unique()
    )

    with col2:
        season = st.selectbox(
            "Select Season",
            available_seasons,
            index=len(available_seasons) - 1
            if available_seasons else None,
            format_func=lambda x:
                f"{x}/{str(x + 1)[-2:]}"
        )

    season_matches = matches[
        (matches["league_shortcut"] == league)
        & (matches["season_start_year"] == season)
        & (matches["is_finished"])
    ].copy()

    if season_matches.empty:
        st.warning("No completed matches found for this selection.")
        st.stop()

    with col3:
        matchdays = sorted(
            season_matches["matchday"]
            .dropna().astype(int).unique()
        )

        selected_matchday = st.select_slider(
            "As of Matchday",
            options=matchdays,
            value=matchdays[-1]
        )

    # -------------------------------------------------
    # FILTER MATCHES UP TO SELECTED MATCHDAY
    # -------------------------------------------------

    selected_matches = season_matches[
        season_matches["matchday"] <= selected_matchday
    ].copy()

    # -------------------------------------------------
    # CREATE HOME AND AWAY TEAM RECORDS
    # -------------------------------------------------

    home = selected_matches[
        [
            "home_team_id",
            "home_goals_ft",
            "away_goals_ft"
        ]
    ].copy()

    home.columns = [
        "team_id",
        "goals_for",
        "goals_against"
    ]

    home["venue"] = "Home"

    away = selected_matches[
        [
            "away_team_id",
            "away_goals_ft",
            "home_goals_ft"
        ]
    ].copy()

    away.columns = [
        "team_id",
        "goals_for",
        "goals_against"
    ]

    away["venue"] = "Away"

    # -------------------------------------------------
    # COMBINE BOTH TEAM RECORDS
    # -------------------------------------------------

    team_matches = pd.concat(
        [home, away],
        ignore_index=True
    )

    team_matches["win"] = (
        team_matches["goals_for"]
        > team_matches["goals_against"]
    ).astype(int)

    team_matches["draw"] = (
        team_matches["goals_for"]
        == team_matches["goals_against"]
    ).astype(int)

    team_matches["loss"] = (
        team_matches["goals_for"]
        < team_matches["goals_against"]
    ).astype(int)

    team_matches["points"] = (
        team_matches["win"] * 3
        + team_matches["draw"]
    )

    # -------------------------------------------------
    # CALCULATE LEAGUE TABLE
    # -------------------------------------------------

    standings = (
        team_matches
        .groupby("team_id")
        .agg(
            MP=("team_id", "count"),
            W=("win", "sum"),
            D=("draw", "sum"),
            L=("loss", "sum"),
            GF=("goals_for", "sum"),
            GA=("goals_against", "sum"),
            Pts=("points", "sum")
        )
        .reset_index()
    )

    standings["GD"] = standings["GF"] - standings["GA"]

    standings = standings.merge(
        teams[["team_id", "team_name"]],
        on="team_id",
        how="left"
    )

    standings = standings[
        [
            "team_name",
            "MP",
            "W",
            "D",
            "L",
            "GF",
            "GA",
            "GD",
            "Pts"
        ]
    ]

    standings = standings.sort_values(
        ["Pts", "GD", "GF"],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    standings.insert(
        0,
        "Position",
        range(1, len(standings) + 1)
    )

    # -------------------------------------------------
    # DISPLAY KEY METRICS
    # -------------------------------------------------

    st.divider()

    total_matches = len(selected_matches)

    total_goals = int(
        selected_matches["home_goals_ft"].sum()
        + selected_matches["away_goals_ft"].sum()
    )

    average_goals = (
        total_goals / total_matches
        if total_matches else 0
    )

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric("Matches Played", total_matches)
    metric2.metric("Total Goals", total_goals)
    metric3.metric("Average Goals", f"{average_goals:.2f}")
    metric4.metric(
        "League Leader",
        standings.iloc[0]["team_name"]
    )

    # -------------------------------------------------
    # DISPLAY STANDINGS
    # -------------------------------------------------

    st.subheader(
        f"{'Bundesliga 1' if league == 'bl1' else 'Bundesliga 2'} "
        f"– {season}/{str(season + 1)[-2:]}"
    )

    st.caption(
        f"Standings after Matchday {selected_matchday}"
    )

    st.dataframe(
        standings,
        use_container_width=True,
        hide_index=True
    )

    # -------------------------------------------------
    # TOP FIVE TEAMS CHART
    # -------------------------------------------------

    st.subheader("Top 5 Teams by Points")

    top_five = standings.head(5).sort_values("Pts")

    fig = px.bar(
        top_five,
        x="Pts",
        y="team_name",
        orientation="h",
        text="Pts",
        title="Top 5 Teams",
        labels={
            "Pts": "Points",
            "team_name": "Team"
        }
    )

    fig.update_layout(
        yaxis_title="",
        xaxis_title="Points",
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Note: Standings use 3 points for a win and 1 for a draw. "
        "Ranking uses points, goal difference and goals scored."
    )

# =====================================================
# 7. OTHER DASHBOARD PAGES
# =====================================================

elif page == "Team Profile":

    st.header("Team Profile")

    st.write(
        "Explore team performance, match statistics "
        "and historical Elo rating progression."
    )

    # Team and league selection
    col1, col2 = st.columns(2)

    with col1:
        selected_league = st.selectbox(
            "Select League",
            ["bl1", "bl2"],
            format_func=lambda x:
                "Bundesliga 1" if x == "bl1"
                else "Bundesliga 2",
            key="profile_league"
        )

    league_matches = matches[
        (matches["league_shortcut"] == selected_league)
        & (matches["is_finished"])
    ].copy()

    league_team_ids = sorted(
        set(league_matches["home_team_id"].dropna().astype(int))
        | set(league_matches["away_team_id"].dropna().astype(int))
    )

    available_teams = teams[
        teams["team_id"].isin(league_team_ids)
    ].sort_values("team_name")

    with col2:
        selected_team_name = st.selectbox(
            "Select Team",
            available_teams["team_name"].tolist(),
            key="profile_team"
        )

    selected_team_id = int(
        available_teams.loc[
            available_teams["team_name"] == selected_team_name,
            "team_id"
        ].iloc[0]
    )

    # Filter selected team's matches
    team_matches = league_matches[
        (league_matches["home_team_id"] == selected_team_id)
        | (league_matches["away_team_id"] == selected_team_id)
    ].copy()

    # Calculate home and away results
    is_home = team_matches["home_team_id"] == selected_team_id

    team_matches["goals_for"] = (
        team_matches["home_goals_ft"].where(
            is_home, team_matches["away_goals_ft"]
        )
    )

    team_matches["goals_against"] = (
        team_matches["away_goals_ft"].where(
            is_home, team_matches["home_goals_ft"]
        )
    )

    team_matches["result"] = "Draw"

    team_matches.loc[
        team_matches["goals_for"] > team_matches["goals_against"],
        "result"
    ] = "Win"

    team_matches.loc[
        team_matches["goals_for"] < team_matches["goals_against"],
        "result"
    ] = "Loss"

    wins = int((team_matches["result"] == "Win").sum())
    draws = int((team_matches["result"] == "Draw").sum())
    losses = int((team_matches["result"] == "Loss").sum())

    total_goals_for = int(team_matches["goals_for"].sum())
    total_goals_against = int(team_matches["goals_against"].sum())

    total_points = wins * 3 + draws

    # Display team metrics
    st.divider()

    st.subheader(selected_team_name)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Matches", len(team_matches))
    c2.metric("Wins", wins)
    c3.metric("Draws", draws)
    c4.metric("Losses", losses)

    c5, c6, c7 = st.columns(3)

    c5.metric("Total Points", total_points)
    c6.metric("Goals Scored", total_goals_for)
    c7.metric("Goals Conceded", total_goals_against)

    # Elo rating progression
    st.divider()
    st.subheader("Elo Rating Progression")

    team_elo = elo_ratings[
        (elo_ratings["team_id"] == selected_team_id)
        & (elo_ratings["league_shortcut"] == selected_league)
    ].copy()

    team_elo = team_elo.merge(
        matches[["match_id", "kickoff_utc"]],
        on="match_id",
        how="left"
    )

    team_elo["kickoff_utc"] = pd.to_datetime(
        team_elo["kickoff_utc"],
        errors="coerce",
        utc=True
    )

    team_elo = team_elo.dropna(
        subset=["kickoff_utc", "rating_after"]
    ).sort_values("kickoff_utc")

    if not team_elo.empty:

        fig_elo = px.line(
            team_elo,
            x="kickoff_utc",
            y="rating_after",
            title=f"{selected_team_name} – Elo Rating History",
            labels={
                "kickoff_utc": "Match Date",
                "rating_after": "Elo Rating"
            }
        )

        fig_elo.add_hline(
            y=1500,
            line_dash="dash",
            annotation_text="Initial Elo: 1500"
        )

        st.plotly_chart(
            fig_elo,
            use_container_width=True
        )

        latest_elo = team_elo.iloc[-1]["rating_after"]

        st.metric(
            "Latest Elo Rating",
            f"{latest_elo:.2f}"
        )

    else:
        st.warning("No Elo history found for this team.")

    # Home vs Away performance
    st.divider()
    st.subheader("Home vs Away Performance")

    home_matches = team_matches[
        team_matches["home_team_id"] == selected_team_id
    ]

    away_matches = team_matches[
        team_matches["away_team_id"] == selected_team_id
    ]

    comparison = pd.DataFrame({
        "Venue": ["Home", "Away"],
        "Wins": [
            (home_matches["result"] == "Win").sum(),
            (away_matches["result"] == "Win").sum()
        ],
        "Draws": [
            (home_matches["result"] == "Draw").sum(),
            (away_matches["result"] == "Draw").sum()
        ],
        "Losses": [
            (home_matches["result"] == "Loss").sum(),
            (away_matches["result"] == "Loss").sum()
        ]
    })

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    # Recent matches
    st.divider()
    st.subheader("Recent Match History")

    recent = team_matches.merge(
        teams[["team_id", "team_name"]],
        left_on="home_team_id",
        right_on="team_id",
        how="left"
    ).rename(columns={"team_name": "Home Team"})

    recent = recent.drop(columns=["team_id"])

    recent = recent.merge(
        teams[["team_id", "team_name"]],
        left_on="away_team_id",
        right_on="team_id",
        how="left"
    ).rename(columns={"team_name": "Away Team"})

    recent = recent.drop(columns=["team_id"])

    recent["Date"] = pd.to_datetime(
        recent["kickoff_utc"],
        errors="coerce",
        utc=True
    )

    recent["Score"] = (
        recent["home_goals_ft"].astype(str)
        + " - "
        + recent["away_goals_ft"].astype(str)
    )

    recent = recent.sort_values(
        "Date",
        ascending=False
    )

    st.dataframe(
        recent[
            ["Date", "Home Team", "Away Team", "Score"]
        ].head(10),
        use_container_width=True,
        hide_index=True
    )

elif page == "Match Predictor":

    st.title("⚽ Match Predictor")
    st.write("Predict match outcomes using our trained Elo model.")

    # League selection
    league = st.selectbox(
        "Select League",
        sorted(predictions["league_shortcut"].dropna().unique()),
        key="predict_league"
    )

    league_data = predictions[
        predictions["league_shortcut"] == league
    ].copy()

    # Season selection
    season = st.selectbox(
        "Select Season",
        sorted(
            league_data["season_start_year"].dropna().unique(),
            reverse=True
        ),
        key="predict_season"
    )

    season_data = league_data[
        league_data["season_start_year"] == season
    ].copy()

    # Team names
    team_options = dim_team[
        ["team_id", "team_name"]
    ].drop_duplicates()

    team_options["team_id"] = team_options["team_id"].astype(int)

    team_map = dict(
        zip(team_options["team_id"], team_options["team_name"])
    )

    # Select teams
    home_team = st.selectbox(
        "Select Home Team",
        sorted(season_data["home_team_id"].unique()),
        format_func=lambda x: team_map.get(int(x), str(x)),
        key="predict_home"
    )

    away_options = sorted(
        season_data[
            season_data["home_team_id"] == home_team
        ]["away_team_id"].unique()
    )

    if not away_options:
        away_options = sorted(
            season_data["away_team_id"].unique()
        )

    away_team = st.selectbox(
        "Select Away Team",
        away_options,
        format_func=lambda x: team_map.get(int(x), str(x)),
        key="predict_away"
    )

    # Find matching prediction
    selected_match = season_data[
        (season_data["home_team_id"] == home_team) &
        (season_data["away_team_id"] == away_team)
    ]

    if selected_match.empty:
        st.warning("No prediction found for this team combination.")
    else:
        match = selected_match.iloc[0]

        st.subheader(
            f"{team_map.get(int(home_team), home_team)} vs "
            f"{team_map.get(int(away_team), away_team)}"
        )

        if pd.notna(match["kickoff_utc"]):
            st.write(
                "Match date:",
                match["kickoff_utc"].strftime("%d %B %Y")
            )

        st.write("### Outcome probabilities")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Home Win",
            f"{match['p_home_win'] * 100:.1f}%"
        )

        col2.metric(
            "Draw",
            f"{match['p_draw'] * 100:.1f}%"
        )

        col3.metric(
            "Away Win",
            f"{match['p_away_win'] * 100:.1f}%"
        )

        st.write("### Probability distribution")

        probability_chart = pd.DataFrame({
            "Outcome": ["Home Win", "Draw", "Away Win"],
            "Probability": [
                match["p_home_win"],
                match["p_draw"],
                match["p_away_win"]
            ]
        })

        st.bar_chart(
            probability_chart.set_index("Outcome")
        )

        st.write(
            "**Model prediction:**",
            match["predicted_result"]
        )

        st.write(
            "**Actual result:**",
            match["actual_result"]
        )

        st.write("### Scoreline Probability Heatmap")

        home_model, away_model = poisson_models[league]

        # Get pre-match Elo difference for the selected match
        home_rating = elo_ratings[
            (elo_ratings["match_id"] == match["match_id"]) &
            (elo_ratings["team_id"] == home_team)
        ]["rating_before"]

        away_rating = elo_ratings[
            (elo_ratings["match_id"] == match["match_id"]) &
            (elo_ratings["team_id"] == away_team)
        ]["rating_before"]

        if home_rating.empty or away_rating.empty:
            st.warning("Pre-match Elo ratings are unavailable for this match.")
        else:
            elo_difference = (
                float(home_rating.iloc[0]) -
                float(away_rating.iloc[0])
            ) / 400.0

            expected_home_goals = home_model.predict(
                pd.DataFrame({"elo_difference": [elo_difference]})
            )[0]

            expected_away_goals = away_model.predict(
                pd.DataFrame({"elo_difference": [-elo_difference]})
            )[0]

            # Calculate probabilities for scorelines 0–5
            from scipy.stats import poisson

            goals = np.arange(6)

            home_probabilities = poisson.pmf(
                goals, expected_home_goals
            )

            away_probabilities = poisson.pmf(
                goals, expected_away_goals
            )

            scoreline_matrix = np.outer(
                home_probabilities,
                away_probabilities
            )

            scoreline_df = pd.DataFrame(
                scoreline_matrix,
                index=[f"Home {g}" for g in goals],
                columns=[f"Away {g}" for g in goals]
            )

            st.caption(
                f"Expected goals — Home: {expected_home_goals:.2f} | "
                f"Away: {expected_away_goals:.2f}"
            )

            import plotly.express as px

            fig = px.imshow(
                scoreline_df * 100,
                text_auto=".1f",
                aspect="auto",
                labels={
                    "x": "Away team goals",
                    "y": "Home team goals",
                    "color": "Probability (%)"
                },
                title="Predicted Scoreline Probabilities (%)"
            )

            st.plotly_chart(fig, use_container_width=True)

elif page == "Title Race":

    st.title("🏆 Bundesliga Title Race")
    st.write("Explore league standings and probabilities from 10,000 Monte Carlo simulations.")

    # Select league
    league = st.selectbox(
        "Select League",
        sorted(simulation_data["league_shortcut"].unique()),
        key="title_league"
    )

    league_data = simulation_data[
        simulation_data["league_shortcut"] == league
    ].copy()

    # Select season
    season = st.selectbox(
        "Select Season",
        sorted(league_data["season_start_year"].unique(), reverse=True),
        key="title_season"
    )

    season_data = league_data[
        league_data["season_start_year"] == season
    ].copy()

    # Select simulation matchday
    matchdays = sorted(season_data["as_of_matchday"].unique())

    matchday = st.selectbox(
        "Select As-of Matchday",
        matchdays,
        index=len(matchdays) - 1,
        key="title_matchday"
    )

    results = season_data[
        season_data["as_of_matchday"] == matchday
    ].copy()

    results = results.sort_values(
        "p_title", ascending=False
    ).reset_index(drop=True)

    # Convert probabilities into percentages
    results["Title Probability (%)"] = results["p_title"] * 100
    results["Top 4 Probability (%)"] = results["p_top4"] * 100
    results["Relegation Probability (%)"] = results["p_relegation"] * 100

    # Key metrics
    champion = results.iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Title Favourite",
        champion["team_name"]
    )

    col2.metric(
        "Title Probability",
        f"{champion['p_title'] * 100:.2f}%"
    )

    col3.metric(
        "Simulations",
        f"{int(results['n_sims'].iloc[0]):,}"
    )

    st.divider()

    # Title race chart
    st.subheader("Title Winning Probabilities")

    st.bar_chart(
        results.set_index("team_name")["Title Probability (%)"]
    )

    # Top 4 chart
    st.subheader("Top 4 Qualification Probabilities")

    st.bar_chart(
        results.sort_values("p_top4", ascending=False)
        .set_index("team_name")["Top 4 Probability (%)"]
    )

    # Relegation chart
    st.subheader("Relegation Probabilities")

    st.bar_chart(
        results.sort_values("p_relegation", ascending=False)
        .set_index("team_name")["Relegation Probability (%)"]
    )

    # Full results table
    st.subheader("Complete Simulation Results")

    display_results = results[
        [
            "team_name",
            "expected_points",
            "Title Probability (%)",
            "Top 4 Probability (%)",
            "Relegation Probability (%)",
            "n_sims"
        ]
    ].copy()

    display_results.insert(
        0,
        "Position",
        range(1, len(display_results) + 1)
    )

    st.dataframe(
        display_results.round(2),
        use_container_width=True,
        hide_index=True
    )

elif page == "Home Advantage Lab":

    st.title("🏟️ Home Advantage Lab")

    st.write(
        "Analyze home advantage across Bundesliga seasons "
        "and investigate the impact of restricted stadium attendance."
    )

    league = st.selectbox(
        "Select League",
        sorted(matches["league_shortcut"].dropna().unique()),
        key="home_advantage_league"
    )

    league_data = matches[
        (matches["league_shortcut"] == league) &
        (matches["is_finished"] == True)
    ].copy()

    # Calculate match outcomes
    league_data["home_win"] = (
        league_data["home_goals_ft"] >
        league_data["away_goals_ft"]
    )

    league_data["draw"] = (
        league_data["home_goals_ft"] ==
        league_data["away_goals_ft"]
    )

    league_data["away_win"] = (
        league_data["home_goals_ft"] <
        league_data["away_goals_ft"]
    )

    # Season-wise statistics
    season_stats = league_data.groupby(
        "season_start_year"
    ).agg(
        total_matches=("match_id", "count"),
        home_wins=("home_win", "sum"),
        draws=("draw", "sum"),
        away_wins=("away_win", "sum")
    ).reset_index()

    season_stats["Home Win (%)"] = (
        season_stats["home_wins"] /
        season_stats["total_matches"] * 100
    )

    season_stats["Draw (%)"] = (
        season_stats["draws"] /
        season_stats["total_matches"] * 100
    )

    season_stats["Away Win (%)"] = (
        season_stats["away_wins"] /
        season_stats["total_matches"] * 100
    )

    # Overall metrics
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Home Wins",
        f"{league_data['home_win'].mean() * 100:.2f}%"
    )

    col2.metric(
        "Draws",
        f"{league_data['draw'].mean() * 100:.2f}%"
    )

    col3.metric(
        "Away Wins",
        f"{league_data['away_win'].mean() * 100:.2f}%"
    )

    st.divider()

    # Season comparison
    st.subheader("Match Outcomes Across Seasons")

    chart_data = season_stats.set_index(
        "season_start_year"
    )[
        ["Home Win (%)", "Draw (%)", "Away Win (%)"]
    ]

    st.line_chart(chart_data)

    st.subheader("Home Win Rate by Season")

    st.bar_chart(
        season_stats.set_index("season_start_year")[
            "Home Win (%)"
        ]
    )

    st.divider()

    # COVID attendance analysis
    st.subheader("COVID-19: Attendance and Home Advantage")

    covid_data = league_data[
        league_data["season_start_year"] == 2020
    ].copy()

    if "attendance" not in covid_data.columns:
        st.warning(
            "Attendance data is unavailable. "
            "Check the fact_match.csv columns."
        )

    elif covid_data.empty:
        st.warning("No 2020/21 season data found.")

    else:
        covid_data["attendance_status"] = np.where(
            covid_data["attendance"].isna() |
            (covid_data["attendance"] == 0),
            "Zero or Unknown Attendance",
            "Recorded Attendance"
        )

        attendance_stats = covid_data.groupby(
            "attendance_status"
        ).agg(
            total_matches=("match_id", "count"),
            home_wins=("home_win", "sum"),
            draws=("draw", "sum"),
            away_wins=("away_win", "sum")
        ).reset_index()

        attendance_stats["Home Win (%)"] = (
            attendance_stats["home_wins"] /
            attendance_stats["total_matches"] * 100
        )

        attendance_stats["Draw (%)"] = (
            attendance_stats["draws"] /
            attendance_stats["total_matches"] * 100
        )

        attendance_stats["Away Win (%)"] = (
            attendance_stats["away_wins"] /
            attendance_stats["total_matches"] * 100
        )

        st.dataframe(
            attendance_stats.round(2),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Zero or unknown attendance is used as a proxy for "
            "matches without recorded spectators. Missing attendance "
            "does not prove that a match was played behind closed doors."
        )

        zero_attendance = attendance_stats[
            attendance_stats["attendance_status"] ==
            "Zero or Unknown Attendance"
        ]

        recorded_attendance = attendance_stats[
            attendance_stats["attendance_status"] ==
            "Recorded Attendance"
        ]

        if not zero_attendance.empty and not recorded_attendance.empty:

            col1, col2 = st.columns(2)

            col1.metric(
                "Zero / Unknown Attendance",
                f"{zero_attendance['Home Win (%)'].iloc[0]:.2f}%"
            )

            col2.metric(
                "Recorded Attendance",
                f"{recorded_attendance['Home Win (%)'].iloc[0]:.2f}%"
            )

    st.divider()

    # Detailed table
    st.subheader("Season-wise Statistics")

    st.dataframe(
        season_stats.round(2),
        use_container_width=True,
        hide_index=True
    )

elif page == "Model Report Card":

    st.title("📊 Model Report Card")

    st.write(
        "Evaluate the performance of the Bundesliga Elo prediction model."
    )

    metrics = model_metrics.iloc[0]

    # Model parameters
    st.subheader("Optimized Model Parameters")

    col1, col2 = st.columns(2)

    col1.metric(
        "Best K-Factor",
        f"{metrics['best_k_factor']:.0f}"
    )

    col2.metric(
        "Home Advantage",
        f"{metrics['best_home_advantage']:.0f}"
    )

    # Elo vs Baseline comparison
    st.subheader("Elo Model vs Naive Baseline")

    comparison_data = pd.read_csv(
        DATA_DIR / "model_comparison.csv"
    )

    st.dataframe(
        comparison_data.round(4),
        use_container_width=True,
        hide_index=True
    )

    elo_result = comparison_data[
        comparison_data["model"].str.contains(
            "Elo", case=False, na=False
        )
    ]

    baseline_result = comparison_data[
        comparison_data["model"].str.contains(
            "baseline", case=False, na=False
        )
    ]

    if not elo_result.empty and not baseline_result.empty:

        elo_accuracy = elo_result["accuracy"].iloc[0]
        baseline_accuracy = baseline_result["accuracy"].iloc[0]

        elo_brier = elo_result["brier_score"].iloc[0]
        baseline_brier = baseline_result["brier_score"].iloc[0]

        col1, col2 = st.columns(2)

        col1.metric(
            "Elo Accuracy Improvement",
            f"{(elo_accuracy - baseline_accuracy) * 100:.2f} percentage points"
        )

        col2.metric(
            "Brier Score Improvement",
            f"{baseline_brier - elo_brier:.4f}"
        )

    # Calibration analysis
    st.divider()

    st.subheader("Probability Calibration")

    calibration_data = pd.read_csv(
        DATA_DIR / "elo_calibration.csv"
    )

    st.write(
        "Compare the model's predicted probabilities with "
        "the actual frequency of each match outcome."
    )

    outcomes = sorted(
        calibration_data["outcome"].dropna().unique()
    )

    for outcome in outcomes:

        outcome_data = calibration_data[
            calibration_data["outcome"] == outcome
        ].copy()

        outcome_data = outcome_data.sort_values(
            "probability_bin"
        )

        st.write(f"**{outcome}**")

        calibration_chart = outcome_data[
            [
                "mean_predicted_probability",
                "actual_frequency"
            ]
        ].copy()

        calibration_chart = calibration_chart.rename(
            columns={
                "mean_predicted_probability": "Predicted Probability",
                "actual_frequency": "Actual Frequency"
            }
        )

        calibration_chart.index = outcome_data[
            "probability_bin"
        ].astype(str)

        st.line_chart(calibration_chart)

        st.dataframe(
            outcome_data,
            use_container_width=True,
            hide_index=True
        )

    # Confusion Matrix
    st.divider()

    st.subheader("Confusion Matrix")

    confusion_data = pd.read_csv(
        DATA_DIR / "elo_confusion_matrix.csv"
    )

    confusion_data = confusion_data.set_index("Actual")

    st.write(
        "Rows represent actual match outcomes. "
        "Columns represent predicted match outcomes."
    )

    st.dataframe(
        confusion_data,
        use_container_width=True
    )

    import plotly.express as px

    confusion_fig = px.imshow(
        confusion_data,
        text_auto=True,
        aspect="auto",
        labels={
            "x": "Predicted Outcome",
            "y": "Actual Outcome",
            "color": "Number of Matches"
        },
        title="Elo Model Confusion Matrix"
    )

    st.plotly_chart(
        confusion_fig,
        use_container_width=True
    )

    st.divider()

    # Training performance
    st.subheader("Training Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Training Matches",
        f"{int(metrics['train_matches']):,}"
    )

    col2.metric(
        "Training Accuracy",
        f"{metrics['train_accuracy'] * 100:.2f}%"
    )

    col3.metric(
        "Training Brier Score",
        f"{metrics['train_brier_score']:.4f}"
    )

    # Testing performance
    st.subheader("Testing Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Testing Matches",
        f"{int(metrics['test_matches']):,}"
    )

    col2.metric(
        "Testing Accuracy",
        f"{metrics['test_accuracy'] * 100:.2f}%"
    )

    col3.metric(
        "Testing Brier Score",
        f"{metrics['test_brier_score']:.4f}"
    )

    st.divider()

    # Accuracy comparison
    st.subheader("Training vs Testing Accuracy")

    accuracy_data = pd.DataFrame({
        "Dataset": ["Training", "Testing"],
        "Accuracy (%)": [
            metrics["train_accuracy"] * 100,
            metrics["test_accuracy"] * 100
        ]
    })

    st.bar_chart(
        accuracy_data.set_index("Dataset")
    )

    # Brier comparison
    st.subheader("Training vs Testing Brier Score")

    brier_data = pd.DataFrame({
        "Dataset": ["Training", "Testing"],
        "Brier Score": [
            metrics["train_brier_score"],
            metrics["test_brier_score"]
        ]
    })

    st.bar_chart(
        brier_data.set_index("Dataset")
    )

    st.info(
        "A lower Brier score indicates better probabilistic prediction. "
        "Testing performance is the more important measure of "
        "generalization to unseen matches."
    )

    st.warning(
        "Model limitation: Draw probability is included in the model, "
        "but draws were never the highest-probability predicted outcome "
        "in the test dataset. This is an area for future improvement."
    )

elif page == "Data Health":

    st.title("🩺 Data Health")
    st.write(
        "Monitor the quality and reliability of the Bundesliga dataset."
    )

    # Load data quality report
    @st.cache_data
    def load_quality_report():
        return pd.read_csv(DATA_DIR / "data_quality_report.csv")

    quality_report = load_quality_report()

    # Normalize status
    quality_report["status"] = (
        quality_report["status"].astype(str).str.upper().str.strip()
    )

    passed = (quality_report["status"] == "PASS").sum()
    failed = (quality_report["status"] == "FAIL").sum()
    total = len(quality_report)

    pass_rate = passed / total * 100 if total else 0

    # Main metrics
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Checks", total)
    col2.metric("Passed Checks", passed)
    col3.metric("Failed Checks", failed)

    st.metric("Data Quality Pass Rate", f"{pass_rate:.2f}%")

    st.progress(pass_rate / 100)

    st.divider()

    # Status message
    if failed == 0 and total > 0:
        st.success("All data-quality checks passed!")
    else:
        st.warning("Some data-quality checks need attention.")

    # Report table
    st.subheader("Data Quality Check Details")

    st.dataframe(
        quality_report,
        use_container_width=True,
        hide_index=True
    )

    # Pass/fail chart
    st.subheader("Data Quality Summary")

    status_summary = pd.DataFrame({
        "Status": ["PASS", "FAIL"],
        "Number of Checks": [passed, failed]
    })

    st.bar_chart(
        status_summary.set_index("Status")
    )

    # Failed checks
    if failed > 0:
        st.subheader("Failed Checks")
        st.dataframe(
            quality_report[
                quality_report["status"] == "FAIL"
            ],
            use_container_width=True,
            hide_index=True
        )
