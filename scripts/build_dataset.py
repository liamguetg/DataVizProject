"""Build Power BI-ready tables for the NFL close-game analysis.

Input:  data/raw/games.csv (nflverse/nfldata, one row per game)
Output: data/processed/*.csv

Usage:  python3 scripts/build_dataset.py
"""

import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "games.csv"
OUT = ROOT / "data" / "processed"

FIRST_SEASON = 2010
LAST_SEASON = 2024
CLOSE_MARGIN = 7
# Exponent commonly used for the NFL (Football Outsiders / Pro-Football-Reference).
PYTH_EXPONENT = 2.37
# Standard deviation of NFL final margins around the spread; only used when moneylines are missing.
SPREAD_SD = 13.45
# Extra close wins (vs. betting-odds expectation) needed to count as above/below expected.
CLUTCH_THRESHOLD = 1.5

RELOCATIONS = {"SD": "LAC", "STL": "LA", "OAK": "LV"}

TEAMS = {
    "ARI": ("Arizona Cardinals", "NFC", "NFC West"),
    "ATL": ("Atlanta Falcons", "NFC", "NFC South"),
    "BAL": ("Baltimore Ravens", "AFC", "AFC North"),
    "BUF": ("Buffalo Bills", "AFC", "AFC East"),
    "CAR": ("Carolina Panthers", "NFC", "NFC South"),
    "CHI": ("Chicago Bears", "NFC", "NFC North"),
    "CIN": ("Cincinnati Bengals", "AFC", "AFC North"),
    "CLE": ("Cleveland Browns", "AFC", "AFC North"),
    "DAL": ("Dallas Cowboys", "NFC", "NFC East"),
    "DEN": ("Denver Broncos", "AFC", "AFC West"),
    "DET": ("Detroit Lions", "NFC", "NFC North"),
    "GB": ("Green Bay Packers", "NFC", "NFC North"),
    "HOU": ("Houston Texans", "AFC", "AFC South"),
    "IND": ("Indianapolis Colts", "AFC", "AFC South"),
    "JAX": ("Jacksonville Jaguars", "AFC", "AFC South"),
    "KC": ("Kansas City Chiefs", "AFC", "AFC West"),
    "LA": ("Los Angeles Rams", "NFC", "NFC West"),
    "LAC": ("Los Angeles Chargers", "AFC", "AFC West"),
    "LV": ("Las Vegas Raiders", "AFC", "AFC West"),
    "MIA": ("Miami Dolphins", "AFC", "AFC East"),
    "MIN": ("Minnesota Vikings", "NFC", "NFC North"),
    "NE": ("New England Patriots", "AFC", "AFC East"),
    "NO": ("New Orleans Saints", "NFC", "NFC South"),
    "NYG": ("New York Giants", "NFC", "NFC East"),
    "NYJ": ("New York Jets", "AFC", "AFC East"),
    "PHI": ("Philadelphia Eagles", "NFC", "NFC East"),
    "PIT": ("Pittsburgh Steelers", "AFC", "AFC North"),
    "SEA": ("Seattle Seahawks", "NFC", "NFC West"),
    "SF": ("San Francisco 49ers", "NFC", "NFC West"),
    "TB": ("Tampa Bay Buccaneers", "NFC", "NFC South"),
    "TEN": ("Tennessee Titans", "AFC", "AFC South"),
    "WAS": ("Washington Commanders", "NFC", "NFC East"),
}


def win_value(points_for, points_against):
    if points_for > points_against:
        return 1.0
    if points_for < points_against:
        return 0.0
    return 0.5


def pct(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else None


def moneyline_prob(moneyline):
    ml = float(moneyline)
    return -ml / (-ml + 100) if ml < 0 else 100 / (ml + 100)


def pregame_home_prob(game):
    """Home team's pregame win probability from betting odds, with the bookmaker margin removed."""
    if game["home_moneyline"] and game["away_moneyline"]:
        home = moneyline_prob(game["home_moneyline"])
        away = moneyline_prob(game["away_moneyline"])
        return home / (home + away)
    # spread_line is the home team's expected margin of victory.
    return 0.5 * (1 + math.erf(float(game["spread_line"]) / (SPREAD_SD * math.sqrt(2))))


def logit(p):
    return math.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def fit_close_game_factor(team_games):
    """Fit k so that sigmoid(k * logit(pregame prob)) matches how often teams actually win close games.

    Pregame odds cover the whole game; once a game is known to have ended close, the favourite's
    edge is smaller, so the odds overstate favourites (and understate underdogs) in close games.
    """
    data = [(logit(g["pregame_win_prob"]), g["result"] == "W")
            for g in team_games if g["is_close"] and g["result"] != "T"]

    def log_likelihood(k):
        return sum(math.log(sigmoid(k * x)) if won else math.log(1 - sigmoid(k * x)) for x, won in data)

    lo, hi = 0.0, 2.0
    for _ in range(60):
        a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if log_likelihood(a) < log_likelihood(b):
            lo = a
        else:
            hi = b
    return (lo + hi) / 2


def add_close_game_probs(team_games, k):
    for g in team_games:
        prob = sigmoid(k * logit(g["pregame_win_prob"]))
        g["close_game_win_prob"] = round(prob, 4)
        g["close_win_vs_expected"] = round(g["win_value"] - prob, 4) if g["is_close"] else None
        g["pregame_win_prob"] = round(g["pregame_win_prob"], 4)


def win_distribution(probs):
    """Probability of each possible win total, given each game's win probability."""
    dist = [1.0]
    for p in probs:
        nxt = [0.0] * (len(dist) + 1)
        for wins, chance in enumerate(dist):
            nxt[wins] += chance * (1 - p)
            nxt[wins + 1] += chance * p
        dist = nxt
    return dist


def chance_at_least(probs, wins):
    return round(sum(win_distribution(probs)[wins:]), 4)


def chance_at_most(probs, wins):
    return round(sum(win_distribution(probs)[:wins + 1]), 4)


def close_luck_fields(close_games):
    """Expected close wins and how likely the actual close record was by luck alone."""
    # Ties are left out of the chance calculations because they are neither a win nor a loss.
    decided = [g for g in close_games if g["result"] != "T"]
    probs = [g["close_game_win_prob"] for g in decided]
    wins = sum(g["result"] == "W" for g in decided)
    actual = sum(g["win_value"] for g in close_games)
    expected = sum(g["close_game_win_prob"] for g in close_games)
    return {
        "expected_close_wins": round(expected, 2),
        "close_wins_over_expected": round(actual - expected, 2),
        "chance_at_least_this_many_close_wins": chance_at_least(probs, wins),
        "chance_at_most_this_many_close_wins": chance_at_most(probs, wins),
    }


def load_team_games():
    """Reshape one row per game into one row per team per game."""
    team_games = []
    with RAW.open(newline="") as f:
        for g in csv.DictReader(f):
            season = int(g["season"])
            if g["game_type"] != "REG" or not FIRST_SEASON <= season <= LAST_SEASON:
                continue
            if g["home_score"] == "" or g["away_score"] == "":
                continue
            home_score, away_score = int(g["home_score"]), int(g["away_score"])
            home_prob = pregame_home_prob(g)
            sides = [
                (g["home_team"], g["away_team"], home_score, away_score, "Home", home_prob),
                (g["away_team"], g["home_team"], away_score, home_score, "Away", 1 - home_prob),
            ]
            for team, opp, pf, pa, venue, prob in sides:
                franchise = RELOCATIONS.get(team, team)
                margin = pf - pa
                win = win_value(pf, pa)
                team_games.append({
                    "game_id": g["game_id"],
                    "season": season,
                    "week": int(g["week"]),
                    "gameday": g["gameday"],
                    "team": franchise,
                    "team_abbr_at_time": team,
                    "team_name": TEAMS[franchise][0],
                    "opponent": RELOCATIONS.get(opp, opp),
                    "home_away": venue,
                    "points_for": pf,
                    "points_against": pa,
                    "margin": margin,
                    "abs_margin": abs(margin),
                    "result": "W" if win == 1 else "L" if win == 0 else "T",
                    "win_value": win,
                    "is_close": int(abs(margin) <= CLOSE_MARGIN),
                    "game_type": "Close (<=7)" if abs(margin) <= CLOSE_MARGIN else "Not close (>7)",
                    "overtime": int(g["overtime"] or 0),
                    "pregame_win_prob": prob,
                })
    return team_games


def build_team_seasons(team_games):
    groups = defaultdict(list)
    for tg in team_games:
        groups[(tg["season"], tg["team"])].append(tg)

    rows = []
    for (season, team), games in sorted(groups.items()):
        close = [g for g in games if g["is_close"]]
        other = [g for g in games if not g["is_close"]]
        pf = sum(g["points_for"] for g in games)
        pa = sum(g["points_against"] for g in games)
        wins = sum(g["win_value"] for g in games)
        close_wins = sum(g["win_value"] for g in close)
        other_wins = sum(g["win_value"] for g in other)
        pyth_pct = pf ** PYTH_EXPONENT / (pf ** PYTH_EXPONENT + pa ** PYTH_EXPONENT)
        expected_wins = pyth_pct * len(games)
        name, conference, division = TEAMS[team]
        rows.append({
            "season": season,
            "team": team,
            "team_name": name,
            "conference": conference,
            "division": division,
            "games": len(games),
            "wins": sum(g["result"] == "W" for g in games),
            "losses": sum(g["result"] == "L" for g in games),
            "ties": sum(g["result"] == "T" for g in games),
            "win_pct": pct(wins, len(games)),
            "points_for": pf,
            "points_against": pa,
            "point_diff": pf - pa,
            "close_games": len(close),
            "close_wins": sum(g["result"] == "W" for g in close),
            "close_losses": sum(g["result"] == "L" for g in close),
            "close_ties": sum(g["result"] == "T" for g in close),
            "close_win_pct": pct(close_wins, len(close)),
            "close_record": f"{sum(g['result'] == 'W' for g in close)}-{sum(g['result'] == 'L' for g in close)}"
                            + (f"-{sum(g['result'] == 'T' for g in close)}" if any(g["result"] == "T" for g in close) else ""),
            "non_close_games": len(other),
            "non_close_win_pct": pct(other_wins, len(other)),
            "pyth_win_pct": round(pyth_pct, 4),
            "expected_wins": round(expected_wins, 2),
            "wins_over_expected": round(wins - expected_wins, 2),
            "expected_close_win_pct": pct(sum(g["close_game_win_prob"] for g in close), len(close)),
            **close_luck_fields(close),
        })
    for row in rows:
        row["close_vs_expected_group"] = clutch_group(row["close_wins_over_expected"])
    return rows


def clutch_group(extra_wins):
    if extra_wins >= CLUTCH_THRESHOLD:
        return f"Above expected (+{CLUTCH_THRESHOLD} or more)"
    if extra_wins <= -CLUTCH_THRESHOLD:
        return f"Below expected (-{CLUTCH_THRESHOLD} or less)"
    return "As expected"


def build_year_over_year(team_seasons):
    by_key = {(r["season"], r["team"]): r for r in team_seasons}
    rows = []
    for (season, team), cur in sorted(by_key.items()):
        nxt = by_key.get((season + 1, team))
        if not nxt:
            continue
        rows.append({
            "season": season,
            "next_season": season + 1,
            "team": team,
            "team_name": cur["team_name"],
            "close_games": cur["close_games"],
            "close_win_pct": cur["close_win_pct"],
            "next_close_games": nxt["close_games"],
            "next_close_win_pct": nxt["close_win_pct"],
            "close_win_pct_change": round(nxt["close_win_pct"] - cur["close_win_pct"], 4)
            if cur["close_win_pct"] is not None and nxt["close_win_pct"] is not None else None,
            "non_close_win_pct": cur["non_close_win_pct"],
            "next_non_close_win_pct": nxt["non_close_win_pct"],
            "win_pct": cur["win_pct"],
            "next_win_pct": nxt["win_pct"],
            "wins": cur["wins"] + 0.5 * cur["ties"],
            "next_wins": nxt["wins"] + 0.5 * nxt["ties"],
            "win_change": (nxt["wins"] + 0.5 * nxt["ties"]) - (cur["wins"] + 0.5 * cur["ties"]),
            "wins_over_expected": cur["wins_over_expected"],
            "next_wins_over_expected": nxt["wins_over_expected"],
            "point_diff": cur["point_diff"],
            "next_point_diff": nxt["point_diff"],
            "close_win_pct_group": close_group(cur["close_win_pct"]),
            "expected_close_win_pct": cur["expected_close_win_pct"],
            "next_expected_close_win_pct": nxt["expected_close_win_pct"],
            "close_wins_over_expected": cur["close_wins_over_expected"],
            "next_close_wins_over_expected": nxt["close_wins_over_expected"],
            "close_vs_expected_group": cur["close_vs_expected_group"],
        })
    return rows


def build_team_summary(team_games, team_seasons):
    """One row per franchise across all seasons: is close-game overperformance consistent?"""
    seasons_by_team = defaultdict(list)
    for s in team_seasons:
        seasons_by_team[s["team"]].append(s)
    close_by_team = defaultdict(list)
    for g in team_games:
        if g["is_close"]:
            close_by_team[g["team"]].append(g)

    rows = []
    for team, seasons in sorted(seasons_by_team.items()):
        close = close_by_team[team]
        extras = [s["close_wins_over_expected"] for s in seasons]
        best = max(seasons, key=lambda s: s["close_wins_over_expected"])
        worst = min(seasons, key=lambda s: s["close_wins_over_expected"])
        wins = sum(g["result"] == "W" for g in close)
        losses = sum(g["result"] == "L" for g in close)
        ties = sum(g["result"] == "T" for g in close)
        name, conference, division = TEAMS[team]
        luck = close_luck_fields(close)
        rows.append({
            "team": team,
            "team_name": name,
            "conference": conference,
            "division": division,
            "seasons": len(seasons),
            "close_games": len(close),
            "close_record": f"{wins}-{losses}" + (f"-{ties}" if ties else ""),
            "close_win_pct": pct(wins + 0.5 * ties, len(close)),
            "expected_close_win_pct": pct(sum(g["close_game_win_prob"] for g in close), len(close)),
            "expected_close_wins": luck["expected_close_wins"],
            "close_wins_over_expected": luck["close_wins_over_expected"],
            "avg_close_wins_over_expected_per_season": round(sum(extras) / len(extras), 2),
            "seasons_above_expected": sum(e > 0 for e in extras),
            "seasons_below_expected": sum(e < 0 for e in extras),
            "seasons_at_or_above_threshold": sum(e >= CLUTCH_THRESHOLD for e in extras),
            "seasons_at_or_below_threshold": sum(e <= -CLUTCH_THRESHOLD for e in extras),
            "best_season": best["season"],
            "best_season_close_wins_over_expected": best["close_wins_over_expected"],
            "worst_season": worst["season"],
            "worst_season_close_wins_over_expected": worst["close_wins_over_expected"],
            "chance_at_least_this_many_close_wins": luck["chance_at_least_this_many_close_wins"],
            "chance_at_most_this_many_close_wins": luck["chance_at_most_this_many_close_wins"],
        })
    return sorted(rows, key=lambda r: -r["close_wins_over_expected"])


def close_group(value):
    if value is None:
        return "No close games"
    if value >= 0.65:
        return "High (>=65%)"
    if value <= 0.35:
        return "Low (<=35%)"
    return "Middle (35-65%)"


def correlation(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    n = len(pairs)
    mx = sum(p[0] for p in pairs) / n
    my = sum(p[1] for p in pairs) / n
    cov = sum((x - mx) * (y - my) for x, y in pairs)
    vx = sum((x - mx) ** 2 for x, _ in pairs)
    vy = sum((y - my) ** 2 for _, y in pairs)
    return cov / math.sqrt(vx * vy)


def build_summary(team_games, team_seasons, yoy):
    def mean(values):
        values = [v for v in values if v is not None]
        return sum(values) / len(values) if values else None

    total_games = len(team_games) // 2
    close_games = sum(g["is_close"] for g in team_games) // 2
    metrics = [
        ("Seasons analyzed", f"{FIRST_SEASON}-{LAST_SEASON}"),
        ("Regular-season games", total_games),
        ("Close games (<=7 pts)", close_games),
        ("Share of games that are close", round(close_games / total_games, 4)),
        ("Team-seasons", len(team_seasons)),
        ("Correlation: close win % year N vs N+1",
         round(correlation([r["close_win_pct"] for r in yoy], [r["next_close_win_pct"] for r in yoy]), 3)),
        ("Correlation: non-close win % year N vs N+1",
         round(correlation([r["non_close_win_pct"] for r in yoy], [r["next_non_close_win_pct"] for r in yoy]), 3)),
        ("Correlation: point differential year N vs N+1",
         round(correlation([r["point_diff"] for r in yoy], [r["next_point_diff"] for r in yoy]), 3)),
        ("Correlation: close win % vs wins over expected (same season)",
         round(correlation([s["close_win_pct"] for s in team_seasons],
                           [s["wins_over_expected"] for s in team_seasons]), 3)),
    ]
    for group in ("High (>=65%)", "Middle (35-65%)", "Low (<=35%)"):
        subset = [r for r in yoy if r["close_win_pct_group"] == group]
        metrics += [
            (f"{group} close win %: team-seasons", len(subset)),
            (f"{group} close win %: avg close win % (year N)", round(mean([r["close_win_pct"] for r in subset]), 4)),
            (f"{group} close win %: avg close win % (year N+1)", round(mean([r["next_close_win_pct"] for r in subset]), 4)),
            (f"{group} close win %: avg win change next season", round(mean([r["win_change"] for r in subset]), 2)),
        ]
    metrics += [
        ("Correlation: close win % vs expected close win % from odds (same season)",
         round(correlation([s["close_win_pct"] for s in team_seasons],
                           [s["expected_close_win_pct"] for s in team_seasons]), 3)),
        ("Correlation: expected close win % from odds year N vs N+1",
         round(correlation([r["expected_close_win_pct"] for r in yoy],
                           [r["next_expected_close_win_pct"] for r in yoy]), 3)),
        ("Correlation: close wins over expected year N vs N+1",
         round(correlation([r["close_wins_over_expected"] for r in yoy],
                           [r["next_close_wins_over_expected"] for r in yoy]), 3)),
    ]
    for group in (f"Above expected (+{CLUTCH_THRESHOLD} or more)", "As expected",
                  f"Below expected (-{CLUTCH_THRESHOLD} or less)"):
        subset = [r for r in yoy if r["close_vs_expected_group"] == group]
        metrics += [
            (f"{group}: team-seasons", len(subset)),
            (f"{group}: avg close wins over expected (year N)",
             round(mean([r["close_wins_over_expected"] for r in subset]), 2)),
            (f"{group}: avg close wins over expected (year N+1)",
             round(mean([r["next_close_wins_over_expected"] for r in subset]), 2)),
        ]
    return [{"metric": m, "value": v} for m, v in metrics]


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows):>5} rows -> {path.relative_to(ROOT)}")


def main():
    team_games = load_team_games()
    close_factor = fit_close_game_factor(team_games)
    add_close_game_probs(team_games, close_factor)
    team_seasons = build_team_seasons(team_games)
    yoy = build_year_over_year(team_seasons)
    team_summary = build_team_summary(team_games, team_seasons)
    summary = build_summary(team_games, team_seasons, yoy)
    summary.insert(5, {"metric": "Close-game odds adjustment factor (k)", "value": round(close_factor, 3)})

    write_csv(OUT / "team_games.csv", team_games)
    write_csv(OUT / "team_seasons.csv", team_seasons)
    write_csv(OUT / "year_over_year.csv", yoy)
    write_csv(OUT / "team_summary.csv", team_summary)
    write_csv(OUT / "summary_metrics.csv", summary)

    print()
    for row in summary:
        print(f"{row['metric']}: {row['value']}")


if __name__ == "__main__":
    main()
