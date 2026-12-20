
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

# Load database connection
load_dotenv(PROJECT_ROOT / ".env")
DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL not found in .env file")

engine = create_engine(DATABASE_URL)

# Tables must load in this order because of foreign keys
TABLES = [
    "dim_league",
    "dim_team",
    "dim_venue",
    "fact_match",
    "fact_goal",
    "table_validation",
]

# Primary keys for conflict handling
PRIMARY_KEYS = {
    "dim_league": ["league_shortcut"],
    "dim_team": ["team_id"],
    "dim_venue": ["venue_id"],
    "fact_match": ["match_id"],
    "fact_goal": ["goal_id"],
    "table_validation": [
        "league_shortcut",
        "season_start_year",
        "team_id",
    ],
}

# Columns that must be converted to timestamps
TIMESTAMP_COLUMNS = {
    "kickoff_utc",
    "last_update_utc",
}


def load_table(table_name):
    csv_path = DATA_DIR / f"{table_name}.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    if df.empty:
        print(f"{table_name}: 0 records (CSV is empty; skipped)")
        return 0

    # Convert empty values to None
    df = df.astype(object).where(pd.notna(df), None)

    # Convert timestamp fields into datetime values
    for column in TIMESTAMP_COLUMNS.intersection(df.columns):
        df[column] = pd.to_datetime(
            df[column],
            errors="coerce",
            utc=True
        )

    staging_table = f"stg_{table_name}"

    # Upload CSV data into a temporary staging table
    df.to_sql(
        staging_table,
        engine,
        schema="public",
        if_exists="replace",
        index=False,
        method="multi",
        chunksize=1000,
    )

    columns = list(df.columns)

    quoted_columns = ", ".join(
        f'"{column}"' for column in columns
    )

    # Explicitly convert timestamp columns in PostgreSQL
    select_columns = ", ".join(
        (
            f'NULLIF("{column}"::text, \'\')::timestamptz AS "{column}"'
            if column in TIMESTAMP_COLUMNS
            else f'"{column}"'
        )
        for column in columns
    )

    primary_keys = PRIMARY_KEYS[table_name]

    conflict_columns = ", ".join(
        f'"{column}"' for column in primary_keys
    )

    update_columns = [
        column for column in columns
        if column not in primary_keys
    ]

    if update_columns:
        update_clause = ", ".join(
            f'"{column}" = EXCLUDED."{column}"'
            for column in update_columns
        )

        conflict_action = f"DO UPDATE SET {update_clause}"
    else:
        conflict_action = "DO NOTHING"

    sql = f"""
        INSERT INTO public."{table_name}" ({quoted_columns})
        SELECT {select_columns}
        FROM public."{staging_table}"
        ON CONFLICT ({conflict_columns})
        {conflict_action};
    """

    # Load into final table and remove staging table
    with engine.begin() as connection:
        connection.execute(text(sql))
        connection.execute(
            text(f'DROP TABLE public."{staging_table}"')
        )

    return len(df)


def main():
    print("=" * 50)
    print("BUNDESLIGA POSTGRESQL DATA LOADER")
    print("=" * 50)

    try:
        with engine.connect() as connection:
            database = connection.execute(
                text("SELECT current_database()")
            ).scalar()

        print(f"Connected database: {database}")
        print("-" * 50)

        for table in TABLES:
            count = load_table(table)
            print(f"{table}: {count} records loaded")

        print("-" * 50)
        print("FINAL DATABASE RECORD COUNTS")

        with engine.connect() as connection:
            for table in TABLES:
                count = connection.execute(
                    text(f'SELECT COUNT(*) FROM public."{table}"')
                ).scalar()

                print(f"{table}: {count}")

        print("=" * 50)
        print("DATA LOADING COMPLETED")
        print("=" * 50)

    except Exception as error:
        print("\nDATA LOADING FAILED")
        print(f"Error: {error}")
        raise

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
