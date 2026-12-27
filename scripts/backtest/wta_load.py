"""WTA data loaders for the backtest.

Mirrors logreg.load_matches_with_serve / load_dob /
load_year_end_rankings / load_ioc, but reads the wta_* tables in
data/wta.db instead of the atp_* tables in data/tsa.db. Same column
set, same walk order (tourney_date, tourney_id, match_num), same
end_year convention.
"""

import datetime as _dt
import sqlite3
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WTA_DB_PATH = REPO_ROOT / "data" / "wta.db"


def get_wta_connection():
    """Open a sqlite3 connection to data/wta.db."""
    return sqlite3.connect(WTA_DB_PATH)


def load_matches_with_serve_wta(conn, end_year=2026):
    """All WTA matches to end_year, in walk order, with serve columns,
    score, minutes and best_of (needed by the fatigue / WElo /
    Glicko / age states)."""
    cur = conn.cursor()
    cur.execute(
        "SELECT tourney_id, match_num, tourney_date, tourney_name, surface, "
        "round, tourney_level, winner_id, loser_id, winner_name, loser_name, "
        "w_sv_gms, w_bp_faced, w_bp_saved, l_sv_gms, l_bp_faced, l_bp_saved, "
        "w_svpt, w_1st_in, w_1st_won, w_2nd_won, w_ace, w_df, "
        "l_svpt, l_1st_in, l_1st_won, l_2nd_won, l_ace, l_df, "
        "score, minutes, best_of "
        "FROM wta_matches WHERE winner_id IS NOT NULL AND loser_id IS NOT NULL "
        "AND tourney_date <= ? ORDER BY tourney_date, tourney_id, match_num",
        (f"{end_year}-12-31",),
    )
    cols = [d[0] for d in cur.description]
    matches = []
    for row in cur.fetchall():
        m = dict(zip(cols, row))
        m["tourney_date"] = _dt.date.fromisoformat(str(m["tourney_date"]))
        matches.append(m)
    return matches


def load_dob_wta(conn):
    """player_id -> dob date (None where unknown), from wta_players."""
    cur = conn.cursor()
    cur.execute("SELECT player_id, dob FROM wta_players")
    out = {}
    for pid, dob in cur.fetchall():
        out[pid] = _dt.date.fromisoformat(str(dob)) if dob else None
    return out


def load_year_end_rankings_wta(conn):
    """(player_id, year) -> (ranking, points) from wta_year_end_rankings.

    Same convention as the ATP loader: a match in year Y uses the
    year-end ranking of year Y-1 (ranking_date is late December of
    that year, so it is strictly pre-match). Points are present for
    55,531/55,905 rows (99.3%); the gaps are pre-2020 years.
    """
    cur = conn.cursor()
    cur.execute("SELECT player_id, year, ranking, points "
                "FROM wta_year_end_rankings")
    return {(pid, y): (r, p) for pid, y, r, p in cur.fetchall()}


def load_ioc_wta(conn):
    """player_id -> IOC nationality code (None where unknown).

    Same limitation as the ATP loader: one listed nationality per
    player in wta_players (the player's current/listed nationality,
    not necessarily the one held at match time).
    """
    cur = conn.cursor()
    cur.execute("SELECT player_id, ioc FROM wta_players")
    return {pid: ioc for pid, ioc in cur.fetchall() if ioc}


def load_hand_wta(conn):
    """player_id -> hand ('R'/'L'/'U'/None), from wta_players.

    Coverage is thin at player level (only 2,209/7,489 players with
    a main-tour match have R/L) but high at match level: in
    2023-2024, 5,055/5,187 main-tour matches (97.5%) have both
    hands known, and 920 (17.7%) are left-vs-right pairings.
    """
    cur = conn.cursor()
    cur.execute("SELECT player_id, hand FROM wta_players")
    return {pid: h for pid, h in cur.fetchall()}
