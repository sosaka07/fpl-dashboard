import os
import json
import time
import requests

# =====================================================
# CONFIGURATION
# =====================================================

API_KEY = "13a03f9026c347dbb25e7288daf68164"

BASE_URL = "https://api.football-data.org/v4"

HEADERS = {
    "X-Auth-Token": API_KEY
}

COMPETITION = "PL"

# 2025 = 2025/26 season
SEASON = 2025

SAVE_FOLDER = "premier_league_data"

# =====================================================
# CREATE SAVE DIRECTORY
# =====================================================

os.makedirs(SAVE_FOLDER, exist_ok=True)

# =====================================================
# FUNCTION TO DOWNLOAD DATA
# =====================================================

def get_data(endpoint, params=None):
    url = BASE_URL + endpoint

    while True:
        print(f"Downloading {url}")
        response = requests.get(
            url,
            headers=HEADERS,
            params=params
        )

        if response.status_code == 200:
            return response.json()
        
        elif response.status_code == 429:
            try:
                error_data = response.json()
                message = error_data.get("message", "")
            except Exception:
                message = response.text
            
            print(f"⚠️ Rate limit hit: {message}")
            print("Sleeping for 60 seconds before retrying...")
            time.sleep(60)
            continue

        print("Error:", response.status_code)
        print(response.text)
        return None


# =====================================================
# SAVE JSON
# =====================================================

def save_json(filename, data):
    path = os.path.join(SAVE_FOLDER, filename)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)

    print(f"Saved -> {path}")


# =====================================================
# 1. COMPETITION INFO
# =====================================================

comp_path = os.path.join(SAVE_FOLDER, "competition.json")
if os.path.exists(comp_path):
    print(f"Skipping (Already Exists) -> {comp_path}")
else:
    competition = get_data(f"/competitions/{COMPETITION}")
    if competition:
        save_json("competition.json", competition)
    time.sleep(6.5)

# =====================================================
# 2. TEAMS
# =====================================================

teams_path = os.path.join(SAVE_FOLDER, "teams.json")
if os.path.exists(teams_path):
    print(f"Skipping (Already Exists) -> {teams_path}")
    with open(teams_path, "r", encoding="utf-8") as f:
        teams = json.load(f)
else:
    teams = get_data(f"/competitions/{COMPETITION}/teams")
    if teams:
        save_json("teams.json", teams)
    time.sleep(6.5)

# =====================================================
# 3. STANDINGS
# =====================================================

standings_path = os.path.join(SAVE_FOLDER, "standings.json")
if os.path.exists(standings_path):
    print(f"Skipping (Already Exists) -> {standings_path}")
else:
    standings = get_data(
        f"/competitions/{COMPETITION}/standings",
        {"season": SEASON}
    )
    if standings:
        save_json("standings.json", standings)
    time.sleep(6.5)

# =====================================================
# 4. MATCHES
# =====================================================

matches_path = os.path.join(SAVE_FOLDER, "matches.json")
if os.path.exists(matches_path):
    print(f"Skipping (Already Exists) -> {matches_path}")
else:
    matches = get_data(
        f"/competitions/{COMPETITION}/matches",
        {"season": SEASON}
    )
    if matches:
        save_json("matches.json", matches)
    time.sleep(6.5)

# =====================================================
# 5. DOWNLOAD EACH TEAM'S MATCH HISTORY
# =====================================================

if teams:
    teams_folder = os.path.join(SAVE_FOLDER, "teams")
    os.makedirs(teams_folder, exist_ok=True)

    for team in teams["teams"]:
        team_id = team["id"]
        team_name = team["name"]

        filename = (
            team_name.lower()
            .replace(" ", "_")
            .replace("/", "_")
            + ".json"
        )
        
        file_path = os.path.join(teams_folder, filename)
        if os.path.exists(file_path):
            print(f"\nSkipping (Already Exists) -> {filename}")
            continue

        print(f"\nFetching {team_name}")

        data = get_data(
            f"/teams/{team_id}/matches",
            {"season": SEASON}
        )

        if data:
            with open(
                file_path,
                "w",
                encoding="utf-8"
            ) as f:
                json.dump(data, f, indent=4)

            print(f"Saved {filename}")

        # Increased sleep duration to 6.5 seconds to strictly adhere to the 10 requests/minute free limit
        time.sleep(6.5)

print("\n==============================")
print("Download Complete!")
print("==============================")
