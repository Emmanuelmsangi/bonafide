import json, statistics, math
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
import requests

OUT = Path("data/predictions.json")
HEADERS = {"User-Agent": "Bonafide-AI-American-Football-Predictor/2.0"}
YEAR = datetime.now(timezone.utc).year
ESPN = "https://site.api.espn.com/apis/site/v2/sports/football"
LEAGUES = (("nfl", "NFL"), ("college-football", "NCAA FBS"))
MIN_FORM_GAMES = 3
MAX_FORM_GAMES = 5
ELO_SCALE = 400.0


def fetch_scoreboard(league, year, season_type, groups=None):
    params = {"dates": str(year), "seasontype": str(season_type), "limit": 500}
    if groups:
        params["groups"] = str(groups)
    response = requests.get(
        f"{ESPN}/{league}/scoreboard",
        params=params,
        headers=HEADERS,
        timeout=35,
    )
    response.raise_for_status()
    return response.json().get("events", [])


def parse_event(event, league):
    try:
        competition = event["competitions"][0]
        competitors = competition["competitors"]
        home = next(x for x in competitors if x.get("homeAway") == "home")
        away = next(x for x in competitors if x.get("homeAway") == "away")
        home_name = home["team"].get("displayName") or home["team"].get("name")
        away_name = away["team"].get("displayName") or away["team"].get("name")
        date = event.get("date")
        if not home_name or not away_name or not date:
            return None
        status = (event.get("status") or {}).get("type") or competition.get("status", {}).get("type", {})
        completed = bool(status.get("completed")) or status.get("state") == "post"

        def score(side):
            raw = side.get("score")
            if raw in (None, ""):
                return None
            try:
                return float(raw)
            except (TypeError, ValueError):
                return None

        home_points, away_points = score(home), score(away)
        if completed and (home_points is None or away_points is None):
            return None
        return {
            "id": str(event.get("id") or f"{league}-{date}-{away_name}-{home_name}"),
            "date": date,
            "home": home_name,
            "away": away_name,
            "home_points": home_points if completed else None,
            "away_points": away_points if completed else None,
            "completed": completed,
        }
    except (KeyError, StopIteration, TypeError):
        return None


def espn_games(league):
    years = range(max(2022, YEAR - 4), YEAR + 2)
    unique = {}
    for year in years:
        for season_type in (2, 3):
            events = fetch_scoreboard(
                league,
                year,
                season_type,
                groups=80 if league == "college-football" else None,
            )
            for event in events:
                game = parse_event(event, league.upper())
                if game:
                    unique[game["id"]] = game

    games = list(unique.values())
    history = [g for g in games if g["completed"]]
    now = datetime.now(timezone.utc)
    future = []
    for game in games:
        if game["completed"]:
            continue
        try:
            game_time = datetime.fromisoformat(game["date"].replace("Z", "+00:00"))
            if game_time >= now:
                future.append(game)
        except ValueError:
            continue
    history.sort(key=lambda x: x["date"])
    future.sort(key=lambda x: x["date"])
    return history, future


def parse_time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def weighted_mean(values):
    if not values:
        return 0.0
    weights = [0.82 ** i for i in range(len(values))]
    return sum(v * w for v, w in zip(values, weights)) / sum(weights)


def new_team_state():
    return {"elo": 1500.0, "off_rating": 0.0, "def_rating": 0.0, "games": [], "last_date": None, "games_played": 0}


def get_team_state(states, team):
    if team not in states:
        states[team] = new_team_state()
    return states[team]


def form_for(state):
    return state["games"][:MAX_FORM_GAMES]


def normal_probability(margin, standard_deviation):
    sd = max(standard_deviation, 1.0)
    return 0.5 * (1.0 + math.erf(margin / (sd * math.sqrt(2.0))))


def logistic_probability(rating_difference):
    exponent = max(-8.0, min(8.0, -rating_difference / ELO_SCALE * math.log(10)))
    return 1.0 / (1.0 + math.exp(exponent))


def volatility_buffer(values, floor=4.0):
    if len(values) < 3:
        return 7.0
    sd = statistics.pstdev(values)
    return round(max(floor, min(10.0, 3.0 + 0.32 * sd)), 1)


def project_from_state(game, states, league, league_average):
    home, away = game["home"], game["away"]
    home_state, away_state = get_team_state(states, home), get_team_state(states, away)
    home_form, away_form = form_for(home_state), form_for(away_state)
    if min(len(home_form), len(away_form)) < MIN_FORM_GAMES:
        return None

    home_scored = weighted_mean([g["scored"] for g in home_form])
    home_allowed = weighted_mean([g["allowed"] for g in home_form])
    away_scored = weighted_mean([g["scored"] for g in away_form])
    away_allowed = weighted_mean([g["allowed"] for g in away_form])

    # Dedicated points model: recent matchup form plus opponent-adjusted
    # offensive and defensive ratings learned only from completed prior games.
    home_advantage = 2.0 if league == "NFL" else 2.5
    elo_difference = home_state["elo"] - away_state["elo"]
    raw_home = 0.56 * home_scored + 0.44 * away_allowed
    raw_away = 0.56 * away_scored + 0.44 * home_allowed
    rating_home = league_average + home_state["off_rating"] + away_state["def_rating"] + home_advantage / 2
    rating_away = league_average + away_state["off_rating"] + home_state["def_rating"] - home_advantage / 2
    home_points = 0.45 * raw_home + 0.55 * rating_home
    away_points = 0.45 * raw_away + 0.55 * rating_away
    # Regress early-season and limited-history estimates toward league scoring.
    shrink = 0.06 if min(home_state["games_played"], away_state["games_played"]) >= 5 else 0.14
    home_points = (1.0 - shrink) * home_points + shrink * (league_average + home_advantage / 2)
    away_points = (1.0 - shrink) * away_points + shrink * (league_average - home_advantage / 2)
    home_points = max(3.0, min(55.0 if league == "NFL" else 75.0, home_points))
    away_points = max(3.0, min(55.0 if league == "NFL" else 75.0, away_points))

    home_margins = [g["scored"] - g["allowed"] for g in home_form]
    away_margins = [g["scored"] - g["allowed"] for g in away_form]
    margin_variances = []
    if len(home_margins) >= 2:
        margin_variances.append(statistics.pvariance(home_margins))
    if len(away_margins) >= 2:
        margin_variances.append(statistics.pvariance(away_margins))
    volatility_floor = 14.0 if league == "NFL" else 17.0
    margin_sd = max(volatility_floor, math.sqrt(sum(margin_variances) / len(margin_variances)) if margin_variances else volatility_floor)

    score_probability = normal_probability(home_points - away_points, margin_sd)
    elo_home_advantage = 55.0 if league == "NFL" else 65.0
    elo_probability = logistic_probability(elo_difference + elo_home_advantage)
    # Elo contributes more than a raw score-margin estimate to reduce noisy
    # winner calls from a handful of unusually high- or low-scoring games.
    home_win_probability = 0.65 * elo_probability + 0.35 * score_probability
    home_win_probability = max(0.03, min(0.97, home_win_probability))

    predicted_winner = home if home_win_probability >= 0.5 else away
    win_probability = home_win_probability if predicted_winner == home else 1.0 - home_win_probability
    sample = min(len(home_form), len(away_form))

    total_values = [g["scored"] + g["allowed"] for g in home_form + away_form]
    home_values = [g["scored"] for g in home_form] + [g["allowed"] for g in away_form]
    away_values = [g["scored"] for g in away_form] + [g["allowed"] for g in home_form]
    total_buffer = volatility_buffer(total_values, 5.0)
    home_buffer = volatility_buffer(home_values, 4.0)
    away_buffer = volatility_buffer(away_values, 4.0)

    form_quality = sample / MAX_FORM_GAMES * 55.0
    history_quality = min(25.0, min(home_state["games_played"], away_state["games_played"]) * 2.5)
    stability_quality = max(0.0, 20.0 - (margin_sd - volatility_floor) * 0.65)
    confidence_score = round(max(0.0, min(100.0, form_quality + history_quality + stability_quality)), 1)
    confidence_label = "HIGH" if confidence_score >= 82 else "MEDIUM" if confidence_score >= 65 else "LOW"

    return {
        "id": game["id"],
        "league": league,
        "date": game["date"],
        "home": home,
        "away": away,
        "home_points": round(home_points, 1),
        "away_points": round(away_points, 1),
        "total_points": round(home_points + away_points, 1),
        "predicted_winner": predicted_winner,
        "win_probability": round(100.0 * win_probability, 1),
        "home_win_probability": round(100.0 * home_win_probability, 1),
        "away_win_probability": round(100.0 * (1.0 - home_win_probability), 1),
        "elo_home": round(home_state["elo"], 1),
        "elo_away": round(away_state["elo"], 1),
        "elo_difference": round(elo_difference, 1),
        "margin_sd": round(margin_sd, 1),
        "home_buffer": home_buffer,
        "away_buffer": away_buffer,
        "total_buffer": total_buffer,
        "sample": sample,
        "valid_total": True,
        "valid_home": True,
        "valid_away": True,
        "confidence_score": confidence_score,
        "confidence": confidence_label,
        "winner_signal": "CLEAR LEAN" if win_probability >= 0.62 else "LEAN" if win_probability >= 0.56 else "NO CLEAR EDGE",
        "rank_score": round((win_probability - 0.5) * 100 + confidence_score * 0.12, 2),
    }


def update_ratings(game, states, league, league_average):
    home_state = get_team_state(states, game["home"])
    away_state = get_team_state(states, game["away"])
    game_time = parse_time(game["date"])
    for state in (home_state, away_state):
        last_date = state.get("last_date")
        if last_date:
            days_gap = (game_time - last_date).days
            if days_gap > 240:
                state["elo"] = 1500.0 + (state["elo"] - 1500.0) * 0.35
                state["off_rating"] *= 0.20
                state["def_rating"] *= 0.20
                state["games"] = []
                state["games_played"] = 0
        state["last_date"] = game_time

    home_elo, away_elo = home_state["elo"], away_state["elo"]
    hfa = 55.0 if league == "NFL" else 65.0
    expected_home = logistic_probability(home_elo - away_elo + hfa)
    home_score, away_score = game["home_points"], game["away_points"]
    actual_home = 1.0 if home_score > away_score else 0.0 if home_score < away_score else 0.5
    margin = abs(home_score - away_score)
    k_factor = 20.0 if league == "NFL" else 24.0
    margin_multiplier = min(2.0, 1.0 + 0.006 * margin)
    change = k_factor * margin_multiplier * (actual_home - expected_home)
    home_state["elo"] += change
    away_state["elo"] -= change

    # Learn team offense and defense from the pre-game scoring expectation.
    # A positive defensive rating means the team tends to concede more points.
    home_advantage = 2.0 if league == "NFL" else 2.5
    expected_home_points = league_average + home_state["off_rating"] + away_state["def_rating"] + home_advantage / 2
    expected_away_points = league_average + away_state["off_rating"] + home_state["def_rating"] - home_advantage / 2
    alpha = 0.16 if league == "NFL" else 0.13
    home_state["off_rating"] = max(-12.0, min(12.0, home_state["off_rating"] + alpha * (home_score - expected_home_points)))
    away_state["off_rating"] = max(-12.0, min(12.0, away_state["off_rating"] + alpha * (away_score - expected_away_points)))
    home_state["def_rating"] = max(-12.0, min(12.0, home_state["def_rating"] + alpha * (away_score - expected_away_points)))
    away_state["def_rating"] = max(-12.0, min(12.0, away_state["def_rating"] + alpha * (home_score - expected_home_points)))

    home_state["games"].insert(0, {"scored": home_score, "allowed": away_score, "date": game["date"]})
    away_state["games"].insert(0, {"scored": away_score, "allowed": home_score, "date": game["date"]})
    home_state["games"] = home_state["games"][:MAX_FORM_GAMES]
    away_state["games"] = away_state["games"][:MAX_FORM_GAMES]
    home_state["games_played"] += 1
    away_state["games_played"] += 1


def legacy_baseline(game, states, league_average, league):
    home_form = form_for(get_team_state(states, game["home"]))
    away_form = form_for(get_team_state(states, game["away"]))
    if min(len(home_form), len(away_form)) < MIN_FORM_GAMES:
        return None
    avg = lambda rows, key: sum(g[key] for g in rows) / len(rows)
    home_points = 0.85 * (0.58 * avg(home_form, "scored") + 0.42 * avg(away_form, "allowed") + 1.25) + 0.15 * league_average
    away_points = 0.85 * (0.58 * avg(away_form, "scored") + 0.42 * avg(home_form, "allowed")) + 0.15 * league_average
    return home_points, away_points


def score_backtest(metrics, prediction, game):
    actual_home, actual_away = game["home_points"], game["away_points"]
    predicted_home = prediction["home_points"]
    predicted_away = prediction["away_points"]
    actual_home_win = 1.0 if actual_home > actual_away else 0.0 if actual_home < actual_away else 0.5
    probability = prediction["home_win_probability"] / 100.0
    predicted_winner = prediction["predicted_winner"]
    actual_winner = game["home"] if actual_home > actual_away else game["away"] if actual_away > actual_home else "TIE"
    metrics["games"] += 1
    metrics["winner_correct"] += int(predicted_winner == actual_winner)
    metrics["brier_sum"] += (probability - actual_home_win) ** 2
    clipped = max(0.001, min(0.999, probability))
    metrics["log_loss_sum"] += -(actual_home_win * math.log(clipped) + (1.0 - actual_home_win) * math.log(1.0 - clipped))
    metrics["home_abs_error"] += abs(predicted_home - actual_home)
    metrics["away_abs_error"] += abs(predicted_away - actual_away)
    metrics["total_abs_error"] += abs(predicted_home + predicted_away - actual_home - actual_away)


def empty_metrics():
    return {
        "games": 0, "winner_correct": 0, "brier_sum": 0.0,
        "log_loss_sum": 0.0, "home_abs_error": 0.0,
        "away_abs_error": 0.0, "total_abs_error": 0.0,
    }


def finish_metrics(metrics):
    n = metrics["games"]
    if not n:
        return {"games": 0, "winner_accuracy": None, "brier_score": None, "log_loss": None,
                "home_score_mae": None, "away_score_mae": None, "total_score_mae": None}
    return {
        "games": n,
        "winner_accuracy": round(100.0 * metrics["winner_correct"] / n, 1),
        "brier_score": round(metrics["brier_sum"] / n, 4),
        "log_loss": round(metrics["log_loss_sum"] / n, 4),
        "home_score_mae": round(metrics["home_abs_error"] / n, 1),
        "away_score_mae": round(metrics["away_abs_error"] / n, 1),
        "total_score_mae": round(metrics["total_abs_error"] / n, 1),
    }


def build_league(espn_name, label):
    history, future = espn_games(espn_name)
    states = {}
    league_scores = []
    new_metrics, baseline_metrics = empty_metrics(), empty_metrics()
    recent_new_metrics, recent_baseline_metrics = empty_metrics(), empty_metrics()
    recent_cutoff_year = YEAR - 2
    eligible_history = 0

    for game in history:
        league_average = statistics.mean(league_scores[-500:]) if league_scores else (22.0 if label == "NFL" else 28.0)
        prediction = project_from_state(game, states, label, league_average)
        if prediction:
            eligible_history += 1
            score_backtest(new_metrics, prediction, game)
            recent_year = parse_time(game["date"]).year
            if recent_year >= recent_cutoff_year:
                score_backtest(recent_new_metrics, prediction, game)
            baseline = legacy_baseline(game, states, league_average, label)
            if baseline:
                home_points, away_points = baseline
                baseline_prediction = {
                    "home_points": home_points,
                    "away_points": away_points,
                    "predicted_winner": game["home"] if home_points >= away_points else game["away"],
                    "home_win_probability": 100.0 * normal_probability(
                        home_points - away_points,
                        max(14.0 if label == "NFL" else 17.0, prediction["margin_sd"]),
                    ),
                }
                score_backtest(baseline_metrics, baseline_prediction, game)
                if recent_year >= recent_cutoff_year:
                    score_backtest(recent_baseline_metrics, baseline_prediction, game)
        update_ratings(game, states, label, league_average)
        league_scores.extend([game["home_points"], game["away_points"]])

    league_average = statistics.mean(league_scores[-500:]) if league_scores else (22.0 if label == "NFL" else 28.0)
    projections = []
    for game in future:
        prediction = project_from_state(game, states, label, league_average)
        if prediction:
            projections.append(prediction)

    backtest = {
        "new_model": finish_metrics(new_metrics),
        "last_five_baseline": finish_metrics(baseline_metrics),
        "recent_seasons": {
            "from_year": recent_cutoff_year,
            "new_model": finish_metrics(recent_new_metrics),
            "last_five_baseline": finish_metrics(recent_baseline_metrics),
        },
        "eligible_historical_games": eligible_history,
        "method": "Walk-forward: every historical prediction uses only games completed before that fixture.",
    }

    # Calibrate PASS thresholds against recent walk-forward forecast errors.
    # The model's recent out-of-sample MAE is a better minimum safety margin
    # than recent-score volatility alone, especially for NCAA scoring.
    recent = backtest["recent_seasons"]["new_model"]
    total_error_floor = 0.85 * (recent.get("total_score_mae") or 0.0)
    home_error_floor = 0.85 * (recent.get("home_score_mae") or 0.0)
    away_error_floor = 0.85 * (recent.get("away_score_mae") or 0.0)
    for projection in projections:
        projection["total_buffer"] = round(max(projection["total_buffer"], total_error_floor), 1)
        projection["home_buffer"] = round(max(projection["home_buffer"], home_error_floor), 1)
        projection["away_buffer"] = round(max(projection["away_buffer"], away_error_floor), 1)

    return projections, history, future, backtest


def load_tracker():
    if not OUT.exists():
        return []
    try:
        data = json.loads(OUT.read_text(encoding="utf-8"))
        saved = data.get("tracker", {}).get("records")
        if saved is not None:
            return saved
        migrated = []
        for game in data.get("games", []):
            row = dict(game)
            row.update({
                "predicted_home_points": game["home_points"],
                "predicted_away_points": game["away_points"],
                "predicted_total_points": game["total_points"],
                "predicted_winner": game.get("predicted_winner") or (
                    game["home"] if game["home_points"] > game["away_points"]
                    else game["away"] if game["away_points"] > game["home_points"] else "TIE"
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
    by_id = {str(row.get("id")): row for row in records if row.get("id")}
    for game in predictions:
        gid = str(game["id"])
        if gid not in by_id:
            row = dict(game)
            row.update({
                "predicted_home_points": game["home_points"],
                "predicted_away_points": game["away_points"],
                "predicted_total_points": game["total_points"],
                "predicted_winner": game["predicted_winner"],
                "predicted_win_probability": game["win_probability"],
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
        actual_home, actual_away = final.get("home_points"), final.get("away_points")
        if actual_home is None or actual_away is None:
            continue
        row["actual_home_points"] = actual_home
        row["actual_away_points"] = actual_away
        row["actual_total_points"] = actual_home + actual_away
        row["actual_winner"] = (
            row["home"] if actual_home > actual_away
            else row["away"] if actual_away > actual_home else "TIE"
        )
        row["home_error"] = round(abs(row["predicted_home_points"] - actual_home), 1)
        row["away_error"] = round(abs(row["predicted_away_points"] - actual_away), 1)
        row["total_error"] = round(abs(row["predicted_total_points"] - (actual_home + actual_away)), 1)
        row["winner_correct"] = row["predicted_winner"] == row["actual_winner"]
        row["settled"] = True
        row["settled_at"] = datetime.now(timezone.utc).isoformat()

    return sorted(by_id.values(), key=lambda x: x.get("date", ""))


def tracker_summary(records):
    settled = [r for r in records if r.get("settled")]
    count = len(settled)
    mean = lambda rows, key: round(sum(r[key] for r in rows) / len(rows), 1) if rows and all(r.get(key) is not None for r in rows) else None
    by_league = {}
    for league in ("NFL", "NCAA FBS"):
        rows = [r for r in settled if r.get("league") == league]
        by_league[league] = {
            "settled": len(rows),
            "winner_accuracy": round(100.0 * sum(bool(r.get("winner_correct")) for r in rows) / len(rows), 1) if rows else None,
            "home_score_mae": mean(rows, "home_error"),
            "away_score_mae": mean(rows, "away_error"),
            "total_score_mae": mean(rows, "total_error"),
        }
    return {
        "total_predictions": len(records),
        "settled": count,
        "pending": len(records) - count,
        "winner_accuracy": round(100.0 * sum(bool(r.get("winner_correct")) for r in settled) / count, 1) if count else None,
        "home_score_mae": mean(settled, "home_error"),
        "away_score_mae": mean(settled, "away_error"),
        "total_score_mae": mean(settled, "total_error"),
        "by_league": by_league,
        "records": list(reversed(records[-500:])),
    }


def main():
    games, notes, completed_games, scheduled_games, backtests = [], [], [], [], {}
    for espn_name, label in LEAGUES:
        try:
            result, history, upcoming, backtest = build_league(espn_name, label)
            games.extend(result)
            completed_games.extend(history)
            scheduled_games.extend(upcoming)
            backtests[label] = backtest
            notes.append(
                f"{label}: {len(result)} games projected from {len(history)} completed results "
                f"({len(upcoming)} scheduled games found); walk-forward backtest covered "
                f"{backtest['new_model']['games']} historical fixtures."
            )
        except Exception as error:
            notes.append(f"{label} feed/model error: {type(error).__name__}: {error}")

    local_tz = ZoneInfo("America/Chicago")
    today = datetime.now(local_tz).date()
    total_eligible = len(games)
    by_day = {}
    for game in games:
        try:
            local_day = parse_time(game["date"]).astimezone(local_tz).date()
            if local_day >= today:
                by_day.setdefault(local_day.isoformat(), []).append(game)
        except (KeyError, ValueError):
            continue

    target_day = min(by_day) if by_day else None
    day_games = by_day.get(target_day, []) if target_day else []
    day_games.sort(
        key=lambda x: (
            x.get("rank_score", 0),
            x.get("confidence_score", 0),
            x.get("sample", 0),
        ),
        reverse=True,
    )
    games = sorted(day_games[:10], key=lambda x: x["date"])

    tracker_records = update_tracker(load_tracker(), games, completed_games)
    tracker = tracker_summary(tracker_records)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "games": games,
        "target_date": target_day,
        "tracker": tracker,
        "backtest": backtests,
        "notice": " ".join(notes) + (
            f" Daily slate: {target_day} (America/Chicago). Showing up to ten games from this date only, "
            f"ranked by model edge and data confidence from {len(day_games)} eligible fixtures."
            if target_day else
            " No upcoming NFL or NCAA FBS fixtures have enough recent data to project."
        ) + f" {total_eligible} upcoming games had enough recent data across all dates. "
        "The revised model combines separate NFL/NCAA Elo ratings, weighted last-five scoring form, "
        "opponent defense, home advantage, historical walk-forward validation, and OVER/UNDER buffers calibrated to recent out-of-sample score errors. "
        "Winner probabilities are model estimates, not guarantees. The tracker preserves the first published prediction."
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(payload["notice"])
    for league, result in backtests.items():
        print(f"{league} walk-forward: {json.dumps(result['new_model'])}")
        print(f"{league} last-five baseline: {json.dumps(result['last_five_baseline'])}")
    print(f"Published {len(games)} fixtures for target day {target_day}.")


if __name__ == "__main__":
    main()
