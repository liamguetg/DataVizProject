# COMM 335 Data Viz: NFL Close Games

**Question (draft):** Are NFL teams that win a high percentage of close games genuinely better at performing under pressure, or are they simply getting lucky? (2010–2024 regular seasons)

A **close game** is any game decided by 7 points or fewer (ties included).

## Rebuilding the data

```bash
python3 scripts/build_dataset.py
```

No packages needed (standard-library Python 3). To refresh the raw file:

```bash
curl -L -o data/raw/games.csv https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv
```

## Files (load `data/processed/` into Power BI)

| File | Grain | Use |
| --- | --- | --- |
| `team_games.csv` | One row per team per game (7,806) | Game-level detail, close vs. not close, win probabilities |
| `team_seasons.csv` | One row per team per season (480) | Records, close-game win %, expected wins, close wins over expected |
| `year_over_year.csv` | Team season N paired with N+1 (448) | Does close-game success (raw and over expected) repeat? |
| `team_summary.csv` | One row per franchise, 2010–2024 (32) | Is a team's close-game overperformance consistent across seasons? |
| `summary_metrics.csv` | One row per metric | Headline numbers for KPI cards |

All files share `season` and `team`. Relocated franchises are merged under their current code (SD→LAC, STL→LA, OAK→LV); `team_abbr_at_time` keeps the original.

### Key calculated columns

- `close_win_pct`: close-game wins ÷ close games (ties count as half a win).
- `expected_wins`: Pythagorean expectation, `PF^2.37 / (PF^2.37 + PA^2.37) × games`.
- `wins_over_expected`: actual wins − expected wins (positive = won more than scoring suggests).
- `close_win_pct_group`: High (≥65%), Middle, or Low (≤35%) close-game win %.
- `pregame_win_prob` (games): the team's chance of winning before kickoff, from the betting moneylines with the bookmaker margin removed. One 2017 game without moneylines uses the point spread instead.
- `close_game_win_prob` (games): the pregame probability adjusted to the chance of winning *given the game ends within 7 points*. Pregame odds overstate favourites in close games (70% favourites win only about 60% of close games), so probabilities are shrunk toward 50% with `sigmoid(k × logit(pregame_win_prob))`. `k` (about 0.59) is fitted on all close games league-wide and is stable across periods (0.56 for 2010–16, 0.62 for 2017–24).
- `expected_close_wins` / `expected_close_win_pct`: the sum / average of `close_game_win_prob` over a team's close games. This is the "they're just good" part: how many close games a team of that quality should win.
- `close_wins_over_expected`: actual close wins − expected close wins. This is the "clutch or luck" part.
- `chance_at_least_this_many_close_wins` / `chance_at_most_...`: probability of a close record at least this good (or this bad) by luck alone, given each game's `close_game_win_prob`. Ties are left out of these two columns.
- `close_vs_expected_group`: Above expected (+1.5 close wins or more), As expected, or Below expected (−1.5 or less).
- `seasons_above_expected` (team summary): how many of the 15 seasons the team beat its expected close wins.

## Data transformations

1. Filtered to regular-season games, 2010–2024 (3,903 games; the 2022 BUF–CIN game was cancelled).
2. Reshaped each game into two team rows (home and away perspective).
3. Flagged close games with absolute margin ≤ 7.
4. Aggregated to team-seasons and calculated win %, point differential, and Pythagorean expected wins.
5. Converted betting moneylines into pregame win probabilities, then adjusted them for games that ended close.
6. Summed those probabilities into expected close wins per team-season and per franchise, and compared them with actual close wins.
7. Joined each team-season to the same franchise's following season.
8. Summarized each franchise across all 15 seasons to test whether overperformance is consistent.

## Source

nflverse. (n.d.). *nfldata: Games* [Data set]. GitHub. https://github.com/nflverse/nfldata
