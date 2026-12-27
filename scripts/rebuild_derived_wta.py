#!/usr/bin/env python3
"""Rebuild the derived tables in data/wta.db directly in SQLite.

WTA mirror of scripts/rebuild_derived_sqlite.py (ATP). Same logic,
same walk order (tourney_date, tourney_id, match_num), same K=32,
same 1500 start, same parse_score. Only the table prefix changes
(atp_ -> wta_) and the database file.

Level codes: NO level filtering -- every match counts toward Elo,
exactly like the ATP rebuild. WTA level codes in this DB (see
wta-phase1-data-report.md): G (Slam), F (Finals), D (team:
Federation/Fed/BJK Cup), O (Olympics), P / PM / I (Premier /
Premier Mandatory / International, 2009-2026), T1-T5 (Tier I-V,
1985-2008), W (undocumented in the dictionary; observed to be
pre-2000 regular tour events, 70,079 rows). The level-code mapping
(W/P/PM/I/T1-T5 -> A) is a MODEL-stage decision, not a rebuild
decision; it does not change these tables.

Rebuilt tables:
- wta_elo_history, wta_elo_current   (compute_elo.py logic)
- wta_surface_elo_history            (compute_surface_elo.py logic)
- wta_match_games                    (compute_games.py logic)

Form tables (wta_form_history / wta_games_form_history) are NOT
rebuilt here -- /report does not read them. Build them separately
if a consumer needs them.

Safety: rebuilds into a COPY of the DB, verifies row counts and
spot-checks (Riyadh Finals 2025 present, Swiatek/Sabalenka current
Elo sane), and only then swaps the copy over data/wta.db. The
pre-rebuild DB is kept as data/wta.db.bak-rebuild-20261208.

DATA_AS_OF = 2026-11-22 (last match day in the TML 2026 file; merged
2026-12-27 from stats.tennismylife.org/data/2026_wta.csv, 2,592 rows.
wta_matches max tourney_date is 2026-11-16 under the Monday-of-week
convention -- the last event week started Mon Nov 16, last match Sun
Nov 22. Main tour only; no 125s.)

Usage (repo root, project venv):
    .venv/bin/python scripts/rebuild_derived_wta.py
"""

import shutil
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from elo import DEFAULT_K, INITIAL_ELO, update_elo  # noqa: E402
from score_parser import parse_score  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "data" / "wta.db"
WORK_PATH = REPO_ROOT / "data" / "wta.db.rebuild"
BAK_PATH = REPO_ROOT / "data" / "wta.db.bak-rebuild-20261208"


def rebuild(conn):
    cur = conn.cursor()
    cur.execute(
        "SELECT tourney_id, match_num, tourney_date, winner_id, loser_id, "
        "surface, score FROM wta_matches "
        "WHERE winner_id IS NOT NULL AND loser_id IS NOT NULL "
        "ORDER BY tourney_date, tourney_id, match_num"
    )
    matches = cur.fetchall()
    print(f"Matches to process: {len(matches)}")

    ratings = {}
    matches_played = {}
    last_date = {}
    elo_history = []
    overall = {}
    surface_rating = {}
    surface_n = {}
    surface_rows = []
    games_rows = []
    missing_surface = 0
    complete = incomplete = failed = 0

    for (tid, mnum, tdate, wid, lid, surface, score) in matches:
        # --- overall Elo (compute_elo.py) ---
        w = ratings.get(wid, INITIAL_ELO)
        l = ratings.get(lid, INITIAL_ELO)
        w_new, l_new, expected = update_elo(w, l, k=DEFAULT_K)
        ratings[wid] = w_new
        ratings[lid] = l_new
        matches_played[wid] = matches_played.get(wid, 0) + 1
        matches_played[lid] = matches_played.get(lid, 0) + 1
        last_date[wid] = tdate
        last_date[lid] = tdate
        elo_history.append(
            (tid, mnum, tdate, wid, lid, w, l, w_new, l_new, expected))

        # --- surface Elo (compute_surface_elo.py) ---
        w_over = overall.get(wid, INITIAL_ELO)
        l_over = overall.get(lid, INITIAL_ELO)
        w_over_new, l_over_new, _ = update_elo(w_over, l_over, k=DEFAULT_K)
        overall[wid] = w_over_new
        overall[lid] = l_over_new
        if surface is None:
            missing_surface += 1
            surface_rows.append(
                (tid, mnum, tdate, wid, lid, None,
                 w_over, l_over, None, None, 0, 0, None, None))
        else:
            w_key = (wid, surface)
            l_key = (lid, surface)
            w_surf = surface_rating.get(w_key, INITIAL_ELO)
            l_surf = surface_rating.get(l_key, INITIAL_ELO)
            w_n = surface_n.get(w_key, 0)
            l_n = surface_n.get(l_key, 0)
            w_surf_new, l_surf_new, _ = update_elo(w_surf, l_surf,
                                                   k=DEFAULT_K)
            surface_rating[w_key] = w_surf_new
            surface_rating[l_key] = l_surf_new
            surface_n[w_key] = w_n + 1
            surface_n[l_key] = l_n + 1
            surface_rows.append(
                (tid, mnum, tdate, wid, lid, surface,
                 w_over, l_over, w_surf, l_surf, w_n, l_n,
                 w_surf_new, l_surf_new))

        # --- match games (compute_games.py) ---
        wg, lg, is_complete = parse_score(score)
        if wg is None:
            failed += 1
            pct = None
        else:
            pct = (wg / (wg + lg)) if is_complete and (wg + lg) > 0 else None
            if is_complete:
                complete += 1
            else:
                incomplete += 1
        games_rows.append((tid, mnum, wg, lg, pct, 1 if is_complete else 0))

    # --- write (drop + recreate, same schema as the ATP tables) ---
    cur.execute("DROP TABLE IF EXISTS wta_elo_history")
    cur.execute("DROP TABLE IF EXISTS wta_elo_current")
    cur.execute("DROP TABLE IF EXISTS wta_surface_elo_history")
    cur.execute("DROP TABLE IF EXISTS wta_match_games")
    cur.execute(
        'CREATE TABLE "wta_elo_history" ("tourney_id" TEXT, "match_num" INTEGER, '
        '"tourney_date" DATE, "winner_id" INTEGER, "loser_id" INTEGER, '
        '"winner_elo_before" REAL, "loser_elo_before" REAL, '
        '"winner_elo_after" REAL, "loser_elo_after" REAL, '
        '"expected_winner_prob" REAL, PRIMARY KEY ("tourney_id", "match_num"))')
    cur.execute(
        'CREATE TABLE "wta_elo_current" ("player_id" INTEGER, "elo" REAL, '
        '"matches_played" INTEGER, "last_match_date" DATE, '
        'PRIMARY KEY ("player_id"))')
    cur.execute(
        'CREATE TABLE "wta_surface_elo_history" ("tourney_id" TEXT, "match_num" INTEGER, '
        '"tourney_date" DATE, "winner_id" INTEGER, "loser_id" INTEGER, "surface" TEXT, '
        '"winner_overall_before" REAL, "loser_overall_before" REAL, '
        '"winner_surface_before" REAL, "loser_surface_before" REAL, '
        '"winner_surface_n_before" INTEGER, "loser_surface_n_before" INTEGER, '
        '"winner_surface_after" REAL, "loser_surface_after" REAL, '
        'PRIMARY KEY ("tourney_id", "match_num"))')
    cur.execute(
        'CREATE TABLE "wta_match_games" ("tourney_id" TEXT, "match_num" INTEGER, '
        '"winner_games" INTEGER, "loser_games" INTEGER, "winner_games_pct" REAL, '
        '"is_complete" INTEGER, PRIMARY KEY ("tourney_id", "match_num"))')
    for i in range(0, len(elo_history), 5000):
        cur.executemany(
            "INSERT INTO wta_elo_history VALUES (?,?,?,?,?,?,?,?,?,?)",
            elo_history[i:i + 5000])
    cur.executemany(
        "INSERT INTO wta_elo_current VALUES (?,?,?,?)",
        [(pid, ratings[pid], matches_played[pid], last_date[pid])
         for pid in ratings])
    for i in range(0, len(surface_rows), 5000):
        cur.executemany(
            "INSERT INTO wta_surface_elo_history VALUES "
            "(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            surface_rows[i:i + 5000])
    for i in range(0, len(games_rows), 5000):
        cur.executemany(
            "INSERT INTO wta_match_games VALUES (?,?,?,?,?,?)",
            games_rows[i:i + 5000])
    conn.commit()
    print(f"elo_history rows: {len(elo_history)}; "
          f"players rated: {len(ratings)}")
    print(f"surface rows: {len(surface_rows)}; "
          f"missing surface: {missing_surface}")
    print(f"games: complete={complete} incomplete={incomplete} "
          f"failed={failed}")


def verify(conn):
    cur = conn.cursor()
    checks = {}
    for t in ("wta_elo_history", "wta_elo_current",
              "wta_surface_elo_history", "wta_match_games"):
        cur.execute(f"SELECT COUNT(*) FROM {t}")
        checks[t] = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM wta_matches")
    n_matches = cur.fetchone()[0]
    assert checks["wta_elo_history"] == n_matches, checks
    assert checks["wta_surface_elo_history"] == n_matches, checks
    assert checks["wta_match_games"] == n_matches, checks
    # Riyadh Finals 2025 (tid 2025-808) must be present in all three
    # per-match tables, 15 matches (4 groups x 3 + SF x 2 + F).
    for t in ("wta_elo_history", "wta_surface_elo_history",
              "wta_match_games"):
        cur.execute(
            f"SELECT COUNT(*) FROM {t} WHERE tourney_id = '2025-808'")
        assert cur.fetchone()[0] == 15, (t, "Riyadh Finals 2025 rows")
    # Roland Garros 2026 (tid 2026-520) must be present, 127 matches.
    for t in ("wta_elo_history", "wta_surface_elo_history",
              "wta_match_games"):
        cur.execute(
            f"SELECT COUNT(*) FROM {t} WHERE tourney_id = '2026-520'")
        assert cur.fetchone()[0] == 127, (t, "Roland Garros 2026 rows")
    # Current Elo sanity: Iga Swiatek and Aryna Sabalenka.
    cur.execute(
        "SELECT p.first_name, p.last_name, ROUND(c.elo, 1), "
        "c.matches_played, c.last_match_date FROM wta_elo_current c "
        "JOIN wta_players p ON p.player_id = c.player_id "
        "WHERE (p.first_name, p.last_name) IN "
        "(('Iga', 'Swiatek'), ('Aryna', 'Sabalenka')) "
        "ORDER BY c.elo DESC")
    top = cur.fetchall()
    print("Swiatek/Sabalenka current Elo:", top)
    assert len(top) == 2
    assert all(e > 1800 for _, _, e, _, _ in top), top
    # Top 10 current Elo, for the report.
    cur.execute(
        "SELECT p.first_name, p.last_name, ROUND(c.elo, 1), "
        "c.matches_played, c.last_match_date FROM wta_elo_current c "
        "JOIN wta_players p ON p.player_id = c.player_id "
        "ORDER BY c.elo DESC LIMIT 10")
    print("Top 10 current Elo:")
    for row in cur.fetchall():
        print(" ", row)
    print("verify OK:", checks)
    return checks


def main():
    assert DB_PATH.exists(), DB_PATH
    if WORK_PATH.exists():
        WORK_PATH.unlink()
    shutil.copy2(DB_PATH, WORK_PATH)
    conn = sqlite3.connect(WORK_PATH)
    try:
        rebuild(conn)
        verify(conn)
    finally:
        conn.close()
    # Swap in: the pre-rebuild DB is kept as BAK_PATH (a copy was
    # already made before running; the swap below replaces it with
    # the identical pre-rebuild file, same as the ATP script).
    if BAK_PATH.exists():
        BAK_PATH.unlink()
    DB_PATH.rename(BAK_PATH)
    WORK_PATH.rename(DB_PATH)
    print(f"swapped in rebuilt DB; pre-rebuild DB kept at {BAK_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
