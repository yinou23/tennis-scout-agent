#!/usr/bin/env python3
"""Build wta_year_end_rankings in data/wta.db from Sackmann WTA ranking files.

Mirrors how atp_year_end_rankings was built for ATP: for each
(player_id, year) keep the row with the latest ranking_date in that
calendar year. Ranking files (HF mirror of Sackmann tennis_wta):
wta_rankings_80s/90s/00s/10s/20s/current.csv, header
ranking_date,rank,player,points,tours; 'player' holds a player_id.

Writes a new table wta_year_end_rankings (player_id, year, ranking,
points, ranking_date), PK (player_id, year). Does not touch any ATP
table. Backs up data/wta.db first.

Usage (repo root): .venv/bin/python scripts/build_wta_rankings.py
"""

import csv
import shutil
import sqlite3
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw" / "tennis_wta"
DB_PATH = REPO_ROOT / "data" / "wta.db"
BACKUP_PATH = REPO_ROOT / "data" / "wta.db.bak-phase3-rankings"

FILES = ["wta_rankings_80s.csv", "wta_rankings_90s.csv",
         "wta_rankings_00s.csv", "wta_rankings_10s.csv",
         "wta_rankings_20s.csv", "wta_rankings_current.csv"]


def to_int(v):
    if v is None:
        return None
    v = str(v).strip()
    if v == "":
        return None
    try:
        return int(v)
    except ValueError:
        return int(float(v))


def main():
    missing = [f for f in FILES if not (RAW_DIR / f).exists()]
    if missing:
        print(f"ERROR: missing ranking files: {missing}", file=sys.stderr)
        return 1
    if not BACKUP_PATH.exists():
        shutil.copy2(DB_PATH, BACKUP_PATH)
        print(f"Backed up {DB_PATH.name} -> {BACKUP_PATH.name}")

    best = {}  # (player_id, year) -> (ranking_date, ranking, points)
    n_rows = 0
    for fname in FILES:
        with open(RAW_DIR / fname, newline="") as f:
            for r in csv.DictReader(f):
                n_rows += 1
                rd = (r.get("ranking_date") or "").strip()
                if len(rd) != 8 or not rd.isdigit():
                    continue
                year = int(rd[:4])
                pid = to_int(r.get("player"))
                rank = to_int(r.get("rank"))
                pts = to_int(r.get("points"))
                if pid is None or rank is None:
                    continue
                key = (pid, year)
                prev = best.get(key)
                if prev is None or rd > prev[0]:
                    best[key] = (rd, rank, pts)
    print(f"Read {n_rows} ranking rows -> {len(best)} (player, year) pairs")

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS wta_year_end_rankings")
    cur.execute(
        "CREATE TABLE wta_year_end_rankings ("
        " player_id INTEGER, year INTEGER, ranking INTEGER,"
        " points INTEGER, ranking_date DATE,"
        " PRIMARY KEY (player_id, year))")
    cur.execute(
        "CREATE INDEX idx_wta_year_end_rank ON wta_year_end_rankings "
        "(year, ranking)")
    rows = [(pid, y, rank, pts, f"{rd[:4]}-{rd[4:6]}-{rd[6:8]}")
            for (pid, y), (rd, rank, pts) in sorted(best.items())]
    cur.executemany(
        "INSERT INTO wta_year_end_rankings "
        "(player_id, year, ranking, points, ranking_date) "
        "VALUES (?, ?, ?, ?, ?)", rows)
    conn.commit()
    n = cur.execute("SELECT COUNT(*) FROM wta_year_end_rankings").fetchone()[0]
    yr = cur.execute("SELECT MIN(year), MAX(year) FROM wta_year_end_rankings").fetchone()
    pts_cov = cur.execute(
        "SELECT COUNT(*) FROM wta_year_end_rankings WHERE points IS NOT NULL").fetchone()[0]
    print(f"wta_year_end_rankings: {n} rows, years {yr[0]}-{yr[1]}, "
          f"points present {pts_cov}/{n}")
    # Validation coverage: both players' prior-year ranking present
    # on scored 2023-2024 matches (the mirror of ATP's 99.7%).
    cov = cur.execute(
        "SELECT COUNT(*), SUM(CASE WHEN ra.ranking IS NOT NULL "
        "AND rb.ranking IS NOT NULL THEN 1 ELSE 0 END) "
        "FROM wta_matches m "
        "LEFT JOIN wta_year_end_rankings ra "
        "  ON ra.player_id = m.winner_id "
        "  AND ra.year = CAST(substr(m.tourney_date, 1, 4) AS INTEGER) - 1 "
        "LEFT JOIN wta_year_end_rankings rb "
        "  ON rb.player_id = m.loser_id "
        "  AND rb.year = CAST(substr(m.tourney_date, 1, 4) AS INTEGER) - 1 "
        "WHERE m.tourney_date >= '2023-01-01' "
        "AND m.tourney_date <= '2024-12-31' "
        "AND m.tourney_level IN ('W','P','PM','I','T1','T2','T3','T4','T5','F','G')").fetchone()
    print(f"Validation 2023-2024 scored matches: {cov[0]}, "
          f"both prior-year rankings present: {cov[1]} "
          f"({cov[1] / cov[0]:.1%})")
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
