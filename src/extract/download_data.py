
import json
import time
from pathlib import Path

import requests

# Project folders
PROJECT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://api.openligadb.de"

# Leagues and seasons
LEAGUES = ["bl1", "bl2"]
SEASONS = range(2010, 2026)

session = requests.Session()
session.headers.update({
    "User-Agent": "Bundesliga-Match-Intelligence/1.0"
})

successful = 0
failed = 0

for league in LEAGUES:
    for season in SEASONS:

        filename = f"{league}_{season}.json"
        file_path = RAW_DIR / filename

        url = f"{BASE_URL}/getmatchdata/{league}/{season}"

        print(f"Downloading: {filename}")

        try:
            response = session.get(url, timeout=30)
            response.raise_for_status()

            matches = response.json()

            if not isinstance(matches, list):
                raise ValueError("Unexpected API response format")

            # Save raw API response
            with open(file_path, "w", encoding="utf-8") as file:
                json.dump(matches, file, indent=4, ensure_ascii=False)

            print(f"Success: {len(matches)} matches downloaded")
            successful += 1

        except (requests.RequestException, ValueError) as error:
            print(f"Failed: {filename} - {error}")
            failed += 1

        time.sleep(1)

print("\n========== DOWNLOAD SUMMARY ==========")
print(f"Successful requests: {successful}")
print(f"Failed requests: {failed}")
print(f"Expected requests: 32")
print(f"Saved files location: {RAW_DIR}")
