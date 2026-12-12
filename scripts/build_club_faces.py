"""Pick one face per Premier League club for the Floodlights Home.

Writes assets/club_faces.json: {club: {name, code, photo}}. Run by hand when the
squads or kits change; the app only reads the file, so Home never waits on it.
Photos are the Premier League's own: private local use, never published.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests

OUT = Path(__file__).resolve().parent.parent / "assets" / "club_faces.json"
API = "https://fantasy.premierleague.com/api/bootstrap-static/"
PHOTO = "https://resources.premierleague.com/premierleague25/photos/players/{size}/{code}.png"
# FPL's club names where they differ from football-data's, which the app uses.
NAMES = {"Coventry City": "Coventry", "Hull City": "Hull", "Ipswich Town": "Ipswich",
         "Man Utd": "Man United", "Spurs": "Tottenham"}


def this_season(p: dict) -> dict | None:
    """The player's photo if it was taken since they joined, else None."""
    for size in ("500x500", "110x140"):
        url = PHOTO.format(size=size, code=p["code"])
        r = requests.head(url, timeout=10)
        if r.ok:
            taken = parsedate_to_datetime(r.headers["Last-Modified"]).date().isoformat()
            if taken > max(p.get("team_join_date") or "", "2026-07-01"):
                return {"name": p["web_name"], "code": p["code"], "photo": url, "taken": taken}
    return None


def main() -> None:
    boot = requests.get(API, timeout=20).json()

    def pick(team):
        squad = [p for p in boot["elements"]
                 if p["team"] == team["id"] and p["element_type"] in (3, 4)]
        squad.sort(key=lambda p: -p["minutes"] * (0.3 + float(p["expected_goal_involvements_per_90"])))
        face = next((f for f in map(this_season, squad[:10]) if f), None)
        return NAMES.get(team["name"], team["name"]), face

    with ThreadPoolExecutor(6) as ex:
        faces = {k: v for k, v in ex.map(pick, boot["teams"]) if v}
    OUT.write_text(json.dumps(faces, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    print(f"{len(faces)} of {len(boot['teams'])} clubs", "missing:",
          sorted({NAMES.get(t["name"], t["name"]) for t in boot["teams"]} - set(faces)))


if __name__ == "__main__":
    main()
