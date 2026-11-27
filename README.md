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
| `team_games.csv` | One row per team per game (7,806) | Game-level detail, close vs. not close |
| `team_seasons.csv` | One row per team per season (480) | Records, close-game win %, expected wins |
| `year_over_year.csv` | Team season N paired with N+1 (448) | Does close-game success repeat? |
| `summary_metrics.csv` | One row per metric | Headline numbers for KPI cards |

All files share `season` and `team`. Relocated franchises are merged under their current code (SD→LAC, STL→LA, OAK→LV); `team_abbr_at_time` keeps the original.

### Key calculated columns

- `close_win_pct`: close-game wins ÷ close games (ties count as half a win).
- `expected_wins`: Pythagorean expectation, `PF^2.37 / (PF^2.37 + PA^2.37) × games`.
- `wins_over_expected`: actual wins − expected wins (positive = won more than scoring suggests).
- `close_win_pct_group`: High (≥65%), Middle, or Low (≤35%) close-game win %.

## Data transformations

1. Filtered to regular-season games, 2010–2024 (3,903 games; the 2022 BUF–CIN game was cancelled).
2. Reshaped each game into two team rows (home and away perspective).
3. Flagged close games with absolute margin ≤ 7.
4. Aggregated to team-seasons and calculated win %, point differential, and Pythagorean expected wins.
5. Joined each team-season to the same franchise's following season.

## Source

nflverse. (n.d.). *nfldata: Games* [Data set]. GitHub. https://github.com/nflverse/nfldata
