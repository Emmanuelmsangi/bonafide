import json, statistics, math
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
    # Estimate outright winner chance from recent scoring-margin variation.
    # This is a model estimate, not a sportsbook probability or guarantee.
    recent_margins = [(x[1] - x[2]) for x in hf] + [(x[1] - x[2]) for x in af]
    margin_sd = max(7.0, statistics.pstdev(recent_margins)) if len(recent_margins) >= 4 else 14.0
    z = (hp - ap) / (margin_sd * math.sqrt(2))
    home_win_probability = 0.5 * (1 + math.erf(z))
    predicted_winner = home if hp >= ap else away
    win_probability = home_win_probability if hp >= ap else 1 - home_win_probability
    return {
        "id": game["id"], "league": league, "date": game["date"],
        "home": home, "away": away,
        "home_points": round(hp, 1), "away_points": round(ap, 1),
        "total_points": round(hp + ap, 1),
        "predicted_winner": predicted_winner,
        "win_probability": round(100 * win_probability, 1),
        "home_win_probability": round(100 * home_win_probability, 1),
        "margin_sd": round(margin_sd, 1),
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
    return result, history, future


def load_tracker():
    if not OUT.exists():
        return []
    try:
        data = json.loads(OUT.read_text(encoding="utf-8"))
        saved = data.get("tracker", {}).get("records")
        if saved is not None:
            return saved
        # One-time migration: preserve games from the report that existed
        # before the tracker was introduced.
        migrated = []
        for game in data.get("games", []):
            row = dict(game)
            row.update({
                "predicted_home_points": game["home_points"],
                "predicted_away_points": game["away_points"],
                "predicted_total_points": game["total_points"],
                "predicted_winner": (
                    game["home"] if game["home_points"] > game["away_points"]
                    else game["away"] if game["away_points"] > game["home_points"]
                    else "TIE"
                ),
                "predicted_at": data.get("generated_at"),
                "settled": False,
                "actual_home_points": None,
                "actual_away_points": None,
            })
            migrated.append(row)
        return migrated
    except (OSError, json.JSONDecodeError, AttributeError):
        return []


def update_tracker(records, predictions, completed_games):
    # Preserve the first published forecast for each fixture so evaluation
    # cannot improve artificially by overwriting old predictions.
    by_id = {str(row.get("id")): row for row in records if row.get("id")}
    for game in predictions:
        gid = str(game["id"])
        if gid not in by_id:
            row = dict(game)
            row.update({
                "predicted_home_points": game["home_points"],
                "predicted_away_points": game["away_points"],
                "predicted_total_points": game["total_points"],
                "predicted_winner": (
                    game["home"] if game["home_points"] > game["away_points"]
                    else game["away"] if game["away_points"] > game["home_points"]
                    else "TIE"
                ),
                "predicted_at": datetime.now(timezone.utc).isoformat(),
                "settled": False,
                "actual_home_points": None,
                "actual_away_points": None,
            })
            by_id[gid] = row

    finals = {str(g["id"]): g for g in completed_games if g.get("completed")}
    for gid, row in by_id.items():
        final = finals.get(gid)
        if not final or row.get("settled"):
            continue
        ah, aa = final.get("home_points"), final.get("away_points")
        if ah is None or aa is None:
            continue
        row["actual_home_points"] = ah
        row["actual_away_points"] = aa
        row["actual_total_points"] = ah + aa
        row["actual_winner"] = (
            row["home"] if ah > aa else row["away"] if aa > ah else "TIE"
        )
        row["home_error"] = round(abs(row["predicted_home_points"] - ah), 1)
        row["away_error"] = round(abs(row["predicted_away_points"] - aa), 1)
        row["total_error"] = round(abs(row["predicted_total_points"] - (ah + aa)), 1)
        row["winner_correct"] = row["predicted_winner"] == row["actual_winner"]
        row["settled"] = True
        row["settled_at"] = datetime.now(timezone.utc).isoformat()

    return sorted(by_id.values(), key=lambda x: x.get("date", ""))


def tracker_summary(records):
    settled = [r for r in records if r.get("settled")]
    count = len(settled)
    mean = lambda key: round(sum(r[key] for r in settled) / count, 1) if count else None
    return {
        "total_predictions": len(records),
        "settled": count,
        "pending": len(records) - count,
        "winner_accuracy": round(100 * sum(bool(r.get("winner_correct")) for r in settled) / count, 1) if count else None,
        "home_score_mae": mean("home_error"),
        "away_score_mae": mean("away_error"),
        "total_score_mae": mean("total_error"),
        "records": list(reversed(records[-500:])),
    }

def main():
    games, notes, completed_games, scheduled_games = [], [], [], []
    for espn_name, label in (("nfl", "NFL"), ("college-football", "NCAA FBS")):
        try:
            result, history, upcoming = build_league(espn_name, label)
            games.extend(result)
            completed_games.extend(history)
            scheduled_games.extend(upcoming)
            notes.append(f"{label}: {len(result)} games projected from {len(history)} completed results ({len(upcoming)} scheduled games found).")
        except Exception as e:
            notes.append(f"{label} feed error: {type(e).__name__}: {e}")
    # Pick from one slate only: today in America/Chicago; if there are
    # no scheduled games today, move to the next calendar day with games.
    local_tz = ZoneInfo("America/Chicago")
    today = datetime.now(local_tz).date()
    scheduled_by_day = {}
    for fixture in scheduled_games:
        try:
            dt = datetime.fromisoformat(fixture["date"].replace("Z", "+00:00"))
            day = dt.astimezone(local_tz).date()
            if day >= today:
                scheduled_by_day.setdefault(day.isoformat(), 0)
                scheduled_by_day[day.isoformat()] += 1
        except (KeyError, ValueError):
            continue
    target_day = min(scheduled_by_day) if scheduled_by_day else None
    total_eligible = len(games)
    day_games = [
        g for g in games
        if target_day and datetime.fromisoformat(
            g["date"].replace("Z", "+00:00")
        ).astimezone(local_tz).date().isoformat() == target_day
    ]
    qualified = [g for g in day_games if g.get("win_probability", 0) >= 60.0]
    qualified.sort(
        key=lambda x: (
            x.get("win_probability", 0),
            x.get("confidence_score", 0),
            x.get("rank_score", 0),
            x.get("sample", 0),
        ),
        reverse=True,
    )
    games = sorted(qualified[:5], key=lambda x: x["date"])
    tracker_records = update_tracker(load_tracker(), games, completed_games)
    tracker = tracker_summary(tracker_records)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "games": games,
        "target_date": target_day,
        "tracker": tracker,
        "notice": " ".join(notes) + (
            f" Daily slate: {target_day} (America/Chicago), {scheduled_by_day.get(target_day, 0)} scheduled games scanned; showing up to five qualifying picks from this date only, ranked by model-estimated outright winner chance (minimum 60%)."
            if target_day else
            " No upcoming NFL or NCAA FBS fixtures were found."
        ) + f" {total_eligible} upcoming games had enough recent data to project. " + "Data source: ESPN public scoreboard (no API key required). Model uses each team's last five completed games and requires at least three. Projections are estimates, not odds or guarantees."
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(payload["notice"])
    print(f"Published {len(games)} total fixtures.")

if __name__ == "__main__":
    main()
