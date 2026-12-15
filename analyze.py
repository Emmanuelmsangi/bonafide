import json, statistics
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
import requests

OUT = Path("data/predictions.json")
HEADERS = {"User-Agent": "Bonafide-AI-American-Football-Predictor/1.0"}
YEAR = datetime.now(timezone.utc).year
ESPN = "https://site.api.espn.com/apis/site/v2/sports/football"

def fetch_scoreboard(league, year, season_type, groups=None):
    params = {"dates": str(year), "seasontype": str(season_type), "limit": 500}
    if groups:
        params["groups"] = str(groups)
    r = requests.get(f"{ESPN}/{league}/scoreboard", params=params, headers=HEADERS, timeout=35)
    r.raise_for_status()
    return r.json().get("events", [])

def parse_event(event, league):
    try:
        comp = event["competitions"][0]
        competitors = comp["competitors"]
        home = next(x for x in competitors if x.get("homeAway") == "home")
        away = next(x for x in competitors if x.get("homeAway") == "away")
        home_name = home["team"].get("displayName") or home["team"].get("name")
        away_name = away["team"].get("displayName") or away["team"].get("name")
        date = event.get("date")
        if not home_name or not away_name or not date:
            return None
        status = (event.get("status") or {}).get("type") or comp.get("status", {}).get("type", {})
        completed = bool(status.get("completed")) or status.get("state") == "post"
        def score(side):
            raw = side.get("score")
            if raw in (None, ""):
                return None
            try:
                return float(raw)
            except (TypeError, ValueError):
                return None
        hp, ap = score(home), score(away)
        if completed and (hp is None or ap is None):
            return None
        return {
            "id": str(event.get("id") or f"{league}-{date}-{away_name}-{home_name}"),
            "date": date, "home": home_name, "away": away_name,
            "home_points": hp if completed else None,
            "away_points": ap if completed else None,
            "completed": completed
        }
    except (KeyError, StopIteration, TypeError):
        return None

def espn_games(league):
    # ESPN's public scoreboard accepts a calendar year. Include the next year
    # so late-season bowl/playoff games crossing New Year are not missed.
    years = range(max(2022, YEAR - 4), YEAR + 2)
    unique = {}
    for year in years:
        # Pull regular-season and postseason slates explicitly; a bare
        # scoreboard request may return only the featured/current slate.
        for season_type in (2, 3):
            events = fetch_scoreboard(
                league, year, season_type,
                groups=80 if league == "college-football" else None
            )
            for event in events:
                game = parse_event(event, league.upper())
                if game:
                    unique[game["id"]] = game
    games = list(unique.values())
    history = [g for g in games if g["completed"]]
    future = []
    now = datetime.now(timezone.utc)
    for g in games:
        if g["completed"]:
            continue
        try:
            dt = datetime.fromisoformat(g["date"].replace("Z", "+00:00"))
            if dt >= now:
                future.append(g)
        except ValueError:
            continue
    history.sort(key=lambda x: x["date"])
    future.sort(key=lambda x: x["date"])
    return history, future

def rolling(team, games):
    rows = []
    for g in games:
        if g["home"] == team:
            rows.append((g["date"], g["home_points"], g["away_points"]))
        elif g["away"] == team:
            rows.append((g["date"], g["away_points"], g["home_points"]))
    return sorted(rows, key=lambda x: x[0], reverse=True)[:5]

def volatility_buffer(values):
    if len(values) < 3:
        return 6.0
    sd = statistics.pstdev(values)
    return round(max(3.5, min(8.0, 2.5 + 0.30 * sd)), 1)

def project(game, history, league):
    home, away = game["home"], game["away"]
    hf, af = rolling(home, history), rolling(away, history)
    if min(len(hf), len(af)) < 3:
        return None
    avg = lambda rows, i: sum(x[i] for x in rows) / len(rows)
    league_scores = [score for g in history[-500:] for score in (g["home_points"], g["away_points"]) if score is not None]
    baseline = statistics.mean(league_scores) if league_scores else (22 if league == "NFL" else 28)
    hp = .85 * (.58 * avg(hf, 1) + .42 * avg(af, 2) + 1.25) + .15 * baseline
    ap = .85 * (.58 * avg(af, 1) + .42 * avg(hf, 2)) + .15 * baseline
    totalbuf = volatility_buffer([x[1] + x[2] for x in hf + af])
    homebuf = volatility_buffer([x[1] for x in hf] + [x[2] for x in af])
    awaybuf = volatility_buffer([x[1] for x in af] + [x[2] for x in hf])
    n = min(len(hf), len(af))
    return {
        "id": game["id"], "league": league, "date": game["date"],
        "home": home, "away": away,
        "home_points": round(hp, 1), "away_points": round(ap, 1),
        "total_points": round(hp + ap, 1),
        "home_buffer": homebuf, "away_buffer": awaybuf, "total_buffer": totalbuf,
        "sample": n, "valid_total": True, "valid_home": True, "valid_away": True,
        "confidence_score": round(max(0, 100 - abs(totalbuf - 4.5) * 7 - (5 - n) * 9), 1),
        "confidence": "HIGH" if n == 5 and max(totalbuf, homebuf, awaybuf) <= 5.5 else "MEDIUM",
        "rank_score": round(n * 10 - totalbuf, 1)
    }

def build_league(espn_name, label):
    history, future = espn_games(espn_name)
    result = []
    for game in future:
        p = project(game, history, label)
        if p:
            result.append(p)
    return result, len(history), len(future)

def main():
    games, notes = [], []
    for espn_name, label in (("nfl", "NFL"), ("college-football", "NCAA FBS")):
        try:
            result, completed, upcoming = build_league(espn_name, label)
            games.extend(result)
            notes.append(f"{label}: {len(result)} games projected from {completed} completed results ({upcoming} scheduled games found).")
        except Exception as e:
            notes.append(f"{label} feed error: {type(e).__name__}: {e}")
    # Rank games separately for each local calendar day. Publish up to
    # five strongest eligible games per day across NFL and NCAA FBS.
    local_tz = ZoneInfo("America/Chicago")
    by_day = {}
    for game in games:
        dt = datetime.fromisoformat(game["date"].replace("Z", "+00:00"))
        day = dt.astimezone(local_tz).date().isoformat()
        by_day.setdefault(day, []).append(game)
    total_eligible = len(games)
    selected = []
    daily_counts = {}
    for day, day_games in sorted(by_day.items()):
        day_games.sort(
            key=lambda x: (
                x.get("confidence_score", 0),
                x.get("rank_score", 0),
                x.get("sample", 0),
            ),
            reverse=True,
        )
        chosen = day_games[:5]
        daily_counts[day] = len(chosen)
        selected.extend(chosen)
    games = sorted(selected, key=lambda x: x["date"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "games": games,
        "notice": " ".join(notes) + f" Daily Top 5 filter: showing up to five highest-ranked eligible games per calendar day across NFL and NCAA FBS ({total_eligible} eligible fixtures reviewed; {len(daily_counts)} game days). " + "Data source: ESPN public scoreboard (no API key required). Model uses each team's last five completed games and requires at least three. Projections are estimates, not odds or guarantees. Enter your sportsbook line; PASS is deliberate when the model edge is too small."
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(payload["notice"])
    print(f"Published {len(games)} total fixtures.")

if __name__ == "__main__":
    main()
