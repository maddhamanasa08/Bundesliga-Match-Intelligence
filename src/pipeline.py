
import subprocess
import sys
from pathlib import Path

from prefect import flow, task, get_run_logger


# =====================================================
# 1. PROJECT PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw"


# =====================================================
# 2. RUN PYTHON SCRIPTS
# =====================================================

@task(name="Run project script")
def run_script(script_path: str):
    logger = get_run_logger()

    full_path = PROJECT_ROOT / script_path

    if not full_path.exists():
        raise FileNotFoundError(f"Script not found: {full_path}")

    logger.info(f"Running: {script_path}")

    subprocess.run(
        [sys.executable, str(full_path)],
        cwd=PROJECT_ROOT,
        check=True
    )

    logger.info(f"Completed: {script_path}")


# =====================================================
# 3. RUN PYTEST AUTOMATED TESTS
# =====================================================

@task(name="Run automated pytest tests")
def run_pytest():

    logger = get_run_logger()

    logger.info("Starting automated pytest tests...")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/test_bundesliga.py",
            "-v"
        ],
        cwd=PROJECT_ROOT,
        check=True
    )

    logger.info("All automated pytest tests passed.")


# =====================================================
# 4. VALIDATE RAW DATA
# =====================================================

@task(name="Validate raw JSON files")
def validate_raw_data():

    logger = get_run_logger()

    json_files = list(RAW_DIR.glob("*.json"))

    logger.info(f"Raw JSON files found: {len(json_files)}")

    if len(json_files) != 32:
        raise ValueError(
            f"Expected 32 JSON files, found {len(json_files)}"
        )

    logger.info("Raw data validation passed.")


# =====================================================
# 5. VALIDATE PROCESSED DATA
# =====================================================

@task(name="Validate processed CSV files")
def validate_processed_data():

    import pandas as pd

    logger = get_run_logger()

    required_files = [
        "dim_league.csv",
        "dim_team.csv",
        "dim_venue.csv",
        "fact_match.csv",
        "fact_goal.csv",
        "table_validation.csv",
    ]

    for filename in required_files:

        path = DATA_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Required processed file missing: {filename}"
            )

    matches = pd.read_csv(DATA_DIR / "fact_match.csv")
    goals = pd.read_csv(DATA_DIR / "fact_goal.csv")

    logger.info(f"Processed matches: {len(matches)}")
    logger.info(f"Processed goals: {len(goals)}")

    if len(matches) != 9792:
        raise ValueError(
            f"Expected 9792 matches, found {len(matches)}"
        )

    if len(goals) != 27982:
        raise ValueError(
            f"Expected 27982 goals, found {len(goals)}"
        )

    logger.info("Processed data validation passed.")


# =====================================================
# 6. MAIN PREFECT FLOW
# =====================================================

@flow(
    name="Bundesliga Match Intelligence Pipeline",
    log_prints=True
)
def bundesliga_pipeline():

    print("=" * 60)
    print("BUNDESLIGA MATCH INTELLIGENCE PIPELINE")
    print("=" * 60)

    # Step 1: Validate raw JSON files
    validate_raw_data()

    # Step 2: Transform JSON into processed CSV files
    run_script("src/transform/transform_data.py")

    # Step 3: Validate processed CSV files
    validate_processed_data()

    # Step 4: Load data into PostgreSQL
    run_script("src/load/load_data.py")

    # Step 5: Generate Elo ratings and predictions
    run_script("src/transform/elo_ratings.py")

    # Step 6: Backtesting and calibration
    run_script("src/transform/backtesting.py")

    # Step 7: Monte Carlo season simulation
    run_script("src/transform/monte_carlo_simulation.py")

    # Step 8: Run 18 data quality checks
    run_script("src/quality/data_quality.py")

    # Step 9: Run 14 automated pytest tests
    run_pytest()

    print("=" * 60)
    print("ALL 9 PIPELINE STAGES COMPLETED SUCCESSFULLY")
    print("=" * 60)


# =====================================================
# 7. EXECUTION
# =====================================================

if __name__ == "__main__":
    bundesliga_pipeline()
