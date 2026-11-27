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
            sides = [
                (g["home_team"], g["away_team"], home_score, away_score, "Home"),
                (g["away_team"], g["home_team"], away_score, home_score, "Away"),
            ]
            for team, opp, pf, pa, venue in sides:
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
        })
    return rows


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
        })
    return rows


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
    team_seasons = build_team_seasons(team_games)
    yoy = build_year_over_year(team_seasons)
    summary = build_summary(team_games, team_seasons, yoy)

    write_csv(OUT / "team_games.csv", team_games)
    write_csv(OUT / "team_seasons.csv", team_seasons)
    write_csv(OUT / "year_over_year.csv", yoy)
    write_csv(OUT / "summary_metrics.csv", summary)

    print()
    for row in summary:
        print(f"{row['metric']}: {row['value']}")


if __name__ == "__main__":
    main()
