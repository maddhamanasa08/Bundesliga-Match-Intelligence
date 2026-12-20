
import json
from pathlib import Path

# Locate raw JSON files
PROJECT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_DIR / "data" / "raw"

files = sorted(RAW_DIR.glob("*.json"))

print("=" * 60)
print("BUNDESLIGA DATASET INSPECTION")
print("=" * 60)

print("Total JSON files:", len(files))

total_matches = 0
valid_files = 0

# Check every downloaded file
for file_path in files:
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, list):
            match_count = len(data)
            total_matches += match_count
            valid_files += 1

            print(f"{file_path.name}: {match_count} matches")
        else:
            print(f"{file_path.name}: Unexpected data format")

    except Exception as error:
        print(f"{file_path.name}: ERROR - {error}")

print("\n" + "=" * 60)
print("TOTAL MATCHES:", total_matches)
print("VALID JSON FILES:", valid_files)
print("=" * 60)

# Inspect one non-empty match file
sample_file = None

for file_path in files:
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list) and data:
        sample_file = file_path
        sample_matches = data
        break

if sample_file is None:
    print("No non-empty match file found.")
else:
    first_match = sample_matches[0]

    print("\nSAMPLE FILE:", sample_file.name)
    print("\nMATCH OBJECT KEYS:")
    print(list(first_match.keys()))

    print("\nFIRST MATCH DETAILS:")
    print(json.dumps(first_match, indent=4, ensure_ascii=False))

    print("\nHOME TEAM:")
    print(first_match.get("team1"))

    print("\nAWAY TEAM:")
    print(first_match.get("team2"))

    print("\nMATCH RESULTS:")
    print(json.dumps(
        first_match.get("matchResults", []),
        indent=4,
        ensure_ascii=False
    ))

    print("\nGOALS:")
    print(json.dumps(
        first_match.get("goals", []),
        indent=4,
        ensure_ascii=False
    ))

    print("\nVENUE:")
    print(json.dumps(
        first_match.get("location"),
        indent=4,
        ensure_ascii=False
    ))
