#!/usr/bin/env python3
"""ESPN ingestion + TML backfill for TSA on nd (Phase A3).

Runs on nd, keeps /Users/claw/tsa/data/tsa.db and wta.db current after
the Dec 2026 freeze, so snapshot.py's LOCAL Elo scorer never reads
stale data.

Sources (all free, unauthenticated, stdlib only):
  ESPN scoreboard (every 4h):
    https://site.api.espn.com/apis/site/v2/sports/tennis/{atp,wta}/scoreboard?dates=YYYYMMDD
    Payload shape (verified 2026-12-30 on nd):
      events[] = tournaments; each event has groupings[]; grouping
      slug 'mens-singles' / 'womens-singles' (doubles skipped);
      grouping competitions[] = matches, each with date, round
      {id, displayName}, status.type.name (STATUS_FINAL /
      STATUS_RETIRED / STATUS_WALKOVER / ...), competitors[] with
      athlete.displayName, winner bool, linescores [{value, tiebreak}],
      curatedRank.current, and notes[] with the result string
      (e.g. '... 1-6 7-6 (7-1) 2-0 ret').
  TML CSV (daily 03:00 UTC, serve-stat backfill):
    GitHub Sackmann first, then Tennis My Life stats site:
      https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master/atp_matches_2027.csv
      https://raw.githubusercontent.com/JeffSackmann/tennis_wta/master/wta_matches_2027.csv
      https://stats.tennismylife.org/data/2027_atp.csv
      https://stats.tennismylife.org/data/2027_wta.csv
    The 2027 files do not exist yet (both 404 as of 2026-12-30);
    that is logged, not an error, and ESPN stays the primary
    source until they appear.

What it writes, per tour DB (tsa.db / wta.db):
  - <tour>_matches: new completed/retired/walkover singles matches.
    tourney_id is 'ESPN-<event id>' for ESPN rows (e.g. ESPN-339-2026)
    or the TML tourney_id for TML rows. Dedupe NEVER uses tourney_id
    or match_num (ESPN and TML number differently, and the DB stamps
    the tournament START date while ESPN stamps the match date).
    A match is a duplicate if a row already exists with the same
    winner/loser, the same canonical stage (ESPN 'Group Stage' and
    Sackmann 'RR' are the same stage; 'Round 1..4' and R128..R16 all
    collapse to 'R'), a tourney_date within 14 days, and overlapping
    tournament-name tokens ('Nitto ATP Finals' vs DB 'Tour Finals'
    share 'finals'). The stage check is what keeps legitimate
    RR-then-F rematches in one event as two rows. This also dedupes
    ESPN rows against TML rows of the same match.
  - espn_ingest_log: one row per ESPN competition seen, keyed by
    (tourney_year, tourney_norm, player_a, player_b, round) where
    (player_a, player_b) is the canonical sorted pair, with
    outcome_status CHECK IN ('COMPLETED','RET','WO','CANCELLED'),
    score_raw, espn_competition_id, fetched_at. Re-running the same
    date upserts (INSERT OR REPLACE on that key).
  - Elo, incrementally: only the newly inserted matches are replayed
    in chronological order (tourney_date, tourney_id, match_num)
    with the repo's K=32 update (scripts/elo.py), appending to
    <tour>_elo_history / <tour>_surface_elo_history /
    <tour>_match_games and updating <tour>_elo_current. RET/WO count
    for Elo exactly as TML rows do (the advancing player won); the
    outcome_status in espn_ingest_log / tsa_eval.match_results is
    what lets evaluation filter them out later.
  - Players: resolved by exact full name against <tour>_players
    (case-insensitive). An unknown name gets a new player row with
    id = max(player_id)+1 and is logged; the id is stable from then on.
  - Surface: ESPN carries none. Lookup order: (1) the most common
    surface for the same normalized tournament name in DB history,
    (2) KNOWN_SURFACES below, (3) NULL (overall Elo still updates;
    surface Elo is skipped, same as the repo's rebuild script does
    for missing surfaces).

State + lag: /Users/claw/tsa/data/ingest_state.json records per tour
the last ESPN run, matches inserted, last TML fetch result, the
TML file's max date, and tml_lag_hours (hours from the TML file's
max date to now). If a TML file exists and tml_lag_hours > 168 an
'ALERT tml_lag_hours=...' line is printed (cron log). During the
off-season, when no 2027 file exists anywhere, the lag line says
'not yet published' and no alert fires.
elo_data_lag_hours (hours from the DB's MAX(tourney_date) to now)
is recorded by snapshot.py on every snapshot row, not here.

Usage:
  python3 espn_ingest.py [--tour atp|wta|both] [--days N] [--tml]
  --days N: how many past days of ESPN scoreboard to pull (default 7)
  --tml:    also do the daily TML CSV pull
Exit 0 even when a source is unreachable; failures are logged.
"""

import argparse
import csv
import io
import json
import os
import re
import sqlite3
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path


def _default_data_dir():
    """nd path if present, else the repo's data/ dir (dev copy)."""
    nd_path = Path("/Users/claw/tsa/data")
    if (nd_path / "tsa.db").exists():
        return nd_path
    repo_data = Path(__file__).resolve().parent.parent.parent / "data"
    if (repo_data / "tsa.db").exists():
        return repo_data
    return nd_path


DATA_DIR = Path(os.environ.get("TSA_DATA_DIR", "")) if os.environ.get("TSA_DATA_DIR") else _default_data_dir()
STATE_PATH = DATA_DIR / "ingest_state.json"
ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/tennis/{tour}/scoreboard"
TML_URLS = {
    "atp": [
        "https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master/atp_matches_2027.csv",
        "https://stats.tennismylife.org/data/2027_atp.csv",
    ],
    "wta": [
        "https://raw.githubusercontent.com/JeffSackmann/tennis_wta/master/wta_matches_2027.csv",
        "https://stats.tennismylife.org/data/2027_wta.csv",
    ],
}
# ESPN status.type.name -> outcome_status
STATUS_MAP = {
    "STATUS_FINAL": "COMPLETED",
    "STATUS_RETIRED": "RET",
    "STATUS_WALKOVER": "WO",
    "STATUS_CANCELLED": "CANCELLED",
    "STATUS_FORFEIT": "CANCELLED",
    "STATUS_DEFAULT": "CANCELLED",
}
# Tournaments whose surface is not in DB history yet (verified venues).
KNOWN_SURFACES = {
    "nitto atp finals": "Hard",
    "atp finals": "Hard",
    "ieb+ argentina open": "Clay",
    "argentina open": "Clay",
    "lp open by ind": "Clay",
    "lp open": "Clay",
}
ROUND_ORDER = {
    "Qualifying Final": 0, "Round 1": 1, "Round 2": 2, "Round 3": 3,
    "Round 4": 4, "Quarterfinal": 5, "Semifinal": 6, "Final": 7,
    "Group Stage": 1,
}
# ESPN display round -> Sackmann round code, where the mapping is
# unambiguous. "Round N" has no fixed Sackmann code (it is R128 in a
# 128-draw, R32 in a 32-draw), so it is stored as-is.
ESPN_ROUND_MAP = {
    "Group Stage": "RR",
    "Semifinal": "SF",
    "Final": "F",
    "Quarterfinal": "QF",
}
# Words too generic to prove two tournament names are the same event.
_GENERIC_TOURNEY_WORDS = {"atp", "wta", "open", "tour", "championships",
                          "championship", "masters", "cup", "classic", "the", "de", "la"}
_SET_RE = re.compile(r"^(\d+)-(\d+)(?:\(\d+\))?$")
_INCOMPLETE_MARKERS = {"RET", "W/O", "WO", "DEF", "ABN", "RET."}
INITIAL_ELO = 1500.0
DEFAULT_K = 32.0

DB_PATHS = {"atp": DATA_DIR / "tsa.db", "wta": DATA_DIR / "wta.db"}


def log(msg):
    print(f"[{datetime.now(timezone.utc).isoformat()}] {msg}", flush=True)


def _tour(tour):
    return "wta" if str(tour).strip().lower() == "wta" else "atp"


def _table(tour, name):
    return f"{_tour(tour)}_{name}"


def norm_name(name):
    return re.sub(r"\s+", " ", (name or "").strip().lower())


def norm_tourney(name):
    return re.sub(r"\s+", " ", (name or "").strip().lower())


def parse_score(score):
    """Copy of scripts/score_parser.py parse_score (stdlib)."""
    if score is None:
        return None, None, False
    score = str(score).strip()
    if score == "":
        return None, None, False
    wg = lg = 0
    for token in score.split():
        if token.upper() in _INCOMPLETE_MARKERS:
            if wg == 0 and lg == 0:
                return None, None, False
            return wg, lg, False
        m = _SET_RE.match(token)
        if not m:
            return None, None, False
        wg += int(m.group(1))
        lg += int(m.group(2))
    if wg == 0 and lg == 0:
        return None, None, False
    return wg, lg, True


def expected_win_prob(a, b):
    return 1.0 / (1.0 + 10.0 ** ((b - a) / 400.0))


def update_elo(w, l, k=DEFAULT_K):
    exp = expected_win_prob(w, l)
    delta = k * (1.0 - exp)
    return w + delta, l - delta, exp


# ---------------------------------------------------------------- ESPN fetch

def fetch_json(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "TSA-espn-ingest/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def espn_competitions(tour, day):
    """Singles competitions with a final status for one scoreboard date."""
    url = f"{ESPN_BASE.format(tour=tour)}?dates={day.strftime('%Y%m%d')}"
    try:
        status, payload = fetch_json(url)
    except Exception as exc:  # noqa: BLE001 - a failed fetch is logged, not fatal
        log(f"[espn:{tour}] {day.date()} fetch failed: {type(exc).__name__}:{exc}")
        return []
    if status != 200 or not isinstance(payload, dict):
        log(f"[espn:{tour}] {day.date()} HTTP {status}")
        return []
    out = []
    for event in payload.get("events", []) or []:
        tourney_name = event.get("name") or ""
        event_id = event.get("id") or ""
        for grouping in event.get("groupings", []) or []:
            slug = (grouping.get("grouping") or {}).get("slug") or ""
            if not slug.endswith("-singles"):
                continue
            for comp in grouping.get("competitions", []) or []:
                st = ((comp.get("status") or {}).get("type") or {}).get("name")
                if st not in STATUS_MAP:
                    continue
                out.append((tourney_name, event_id, comp))
    return out


def build_score(comp):
    """Sackmann score string from linescores, winner's games first.

    Tiebreaks: ESPN gives the winner's tiebreak points and the
    loser's; Sackmann writes the loser's points in parens, e.g.
    7-6(1) for a 7-1 tiebreak. RET appends ' RET'; WO is 'W/O'.
    Returns (score, outcome_status).
    """
    st = ((comp.get("status") or {}).get("type") or {}).get("name")
    outcome = STATUS_MAP.get(st, "COMPLETED")
    if outcome == "WO":
        return "W/O", outcome
    comps = comp.get("competitors", []) or []
    winner = loser = None
    for c in comps:
        if c.get("winner") is True:
            winner = c
        else:
            loser = c
    if winner is None or loser is None or len(comps) != 2:
        return None, outcome
    w_ls = winner.get("linescores", []) or []
    l_ls = loser.get("linescores", []) or []
    sets = []
    for i in range(max(len(w_ls), len(l_ls))):
        wv = w_ls[i].get("value") if i < len(w_ls) else None
        lv = l_ls[i].get("value") if i < len(l_ls) else None
        if wv is None or lv is None:
            continue
        token = f"{int(wv)}-{int(lv)}"
        w_tb = w_ls[i].get("tiebreak")
        l_tb = l_ls[i].get("tiebreak")
        if w_tb is not None and l_tb is not None and (int(wv) == 7 or int(lv) == 7):
            token += f"({int(l_tb)})"
        sets.append(token)
    score = " ".join(sets) if sets else None
    if outcome == "RET" and score:
        score += " RET"
    return score, outcome


# ---------------------------------------------------------------- DB helpers

def ensure_log_table(conn, tour):
    conn.execute(
        """CREATE TABLE IF NOT EXISTS espn_ingest_log (
            tourney_year INTEGER NOT NULL,
            tourney_norm TEXT NOT NULL,
            player_a TEXT NOT NULL,
            player_b TEXT NOT NULL,
            round TEXT,
            outcome_status TEXT CHECK (outcome_status IN
                ('COMPLETED','RET','WO','CANCELLED')),
            score_raw TEXT,
            espn_competition_id TEXT,
            tourney_name TEXT,
            tourney_date TEXT,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (tourney_year, tourney_norm, player_a, player_b, round)
        )"""
    )
    conn.commit()


def resolve_player(conn, tour, display_name):
    """Return player_id for an ESPN/TML name; insert a new row if unknown."""
    cur = conn.cursor()
    cur.execute(
        f"""SELECT player_id FROM {_table(tour, "players")}
            WHERE LOWER(first_name || ' ' || last_name) = LOWER(?)""",
        (display_name.strip(),),
    )
    row = cur.fetchone()
    if row:
        return row[0]
    parts = display_name.strip().split()
    first = " ".join(parts[:-1])
    last = parts[-1] if parts else display_name.strip()
    cur.execute(f"SELECT COALESCE(MAX(player_id), 0) FROM {_table(tour, 'players')}")
    new_id = cur.fetchone()[0] + 1
    cur.execute(
        f"""INSERT INTO {_table(tour, "players")}
            (player_id, first_name, last_name) VALUES (?, ?, ?)""",
        (new_id, first, last),
    )
    log(f"[{tour}] new player: {display_name} -> id {new_id}")
    return new_id


def surface_for(conn, tour, tourney_name):
    cur = conn.cursor()
    cur.execute(
        f"""SELECT surface, COUNT(*) FROM {_table(tour, "matches")}
            WHERE LOWER(tourney_name) = LOWER(?) AND surface IS NOT NULL
            GROUP BY surface ORDER BY COUNT(*) DESC LIMIT 1""",
        (tourney_name,),
    )
    row = cur.fetchone()
    if row:
        return row[0]
    return KNOWN_SURFACES.get(norm_tourney(tourney_name))


def canonical_stage(round_name):
    """Collapse round labels to the stage that decides rematches.

    A pair can meet twice in one event only as RR-then-knockout
    (e.g. Tour Finals RR then F), so the stage, not the raw round
    string, is what dedupe must compare. ESPN 'Group Stage' and
    Sackmann 'RR' are the same stage; 'Round 1..4' and R128..R16
    all collapse to 'R' because a pair meets at most once in the
    early rounds of one event.
    """
    r = (round_name or "").strip()
    if r in ("RR", "Group Stage"):
        return "RR"
    if r in ("SF", "Semifinal"):
        return "SF"
    if r in ("F", "Final"):
        return "F"
    if r in ("QF", "Quarterfinal"):
        return "QF"
    if "qualif" in r.lower():
        return "Q"
    if r in ("R128", "R64", "R32", "R16") or re.match(r"^Round \d+$", r):
        return "R"
    return r or "?"


def tourney_names_overlap(a, b):
    """True if two tournament names are plausibly the same event.

    Needed because the same event is named differently across
    sources ('Nitto ATP Finals' vs DB 'Tour Finals' share
    'finals'; 'IEB+ Argentina Open' vs 'Buenos Aires' share
    nothing). Identical normalized names always match (this is
    the common case for repeat fetches of one ESPN event, and it
    matters: short names like 'LP Open by IND' have NO word
    longer than 3 letters outside the generic set, so a
    word-intersection test alone would never match them).
    Otherwise, sharing one distinctive word (len > 3, not in the
    generic set) counts as a match.
    """
    na, nb = norm_tourney(a), norm_tourney(b)
    if na == nb:
        return True
    if na and nb and (na in nb or nb in na):
        return True
    def words(name):
        toks = re.split(r"[^a-z0-9]+", norm_tourney(name))
        return {t for t in toks if len(t) > 3 and t not in _GENERIC_TOURNEY_WORDS}
    wa, wb = words(a), words(b)
    return bool(wa & wb)


def match_exists(conn, tour, tourney_date, round_name, winner_name,
                 loser_name, tourney_name=""):
    """Cross-source dedupe for one match.

    A row is a duplicate if it has the same winner/loser, the same
    canonical stage, a tourney_date within 14 days (the DB stamps
    the tournament START date, ESPN/TML stamp the match/tournament
    date, and events run up to ~2 weeks), and overlapping
    tournament-name tokens. The stage matters: the same pair CAN
    legitimately meet twice in one event (RR then F), and those
    must both be kept. The date window matters the other way:
    the same pair meeting in the same stage of back-to-back events
    must not be collapsed, which the name-overlap check guards.
    Every skip is logged by the caller via the returned row.
    """
    cur = conn.cursor()
    try:
        base = datetime.fromisoformat(tourney_date).date()
    except ValueError:
        return None
    stage = canonical_stage(round_name)
    cur.execute(
        f"""SELECT tourney_id, tourney_name, tourney_date, round,
                   winner_name, loser_name
            FROM {_table(tour, "matches")}
            WHERE winner_name = ? AND loser_name = ?""",
        (winner_name, loser_name),
    )
    for tid, tname, tdate, rnd, _, _ in cur.fetchall():
        if canonical_stage(rnd) != stage:
            continue
        try:
            other = datetime.fromisoformat(tdate).date()
        except ValueError:
            continue
        if abs((base - other).days) > 14:
            continue
        if tourney_name and tname and not tourney_names_overlap(tourney_name, tname):
            continue
        return (tid, tname, tdate, rnd)
    return None


def next_match_num(conn, tour, tourney_id):
    cur = conn.cursor()
    cur.execute(
        f"""SELECT COALESCE(MAX(match_num), 0) FROM {_table(tour, "matches")}
            WHERE tourney_id = ?""",
        (tourney_id,),
    )
    return cur.fetchone()[0] + 1


def insert_match(conn, tour, row):
    """row: dict of atp_matches/wta_matches columns. Returns True if new."""
    cols = (
        "tourney_id", "tourney_name", "surface", "draw_size", "tourney_level",
        "tourney_date", "match_num", "winner_id", "winner_seed", "winner_entry",
        "winner_name", "winner_hand", "winner_ht", "winner_ioc", "winner_age",
        "loser_id", "loser_seed", "loser_entry", "loser_name", "loser_hand",
        "loser_ht", "loser_ioc", "loser_age", "score", "best_of", "round",
        "minutes", "w_ace", "w_df", "w_svpt", "w_1st_in", "w_1st_won",
        "w_2nd_won", "w_sv_gms", "w_bp_saved", "w_bp_faced", "l_ace", "l_df",
        "l_svpt", "l_1st_in", "l_1st_won", "l_2nd_won", "l_sv_gms",
        "l_bp_saved", "l_bp_faced", "winner_rank", "winner_rank_points",
        "loser_rank", "loser_rank_points",
    )
    vals = [row.get(c) for c in cols]
    conn.execute(
        f"INSERT INTO {_table(tour, 'matches')} ({', '.join(cols)}) "
        f"VALUES ({', '.join('?' * len(cols))})",
        vals,
    )
    return True


def update_elo_incremental(conn, tour, new_matches):
    """Replay only new_matches (dicts, chronological) through K=32 Elo.

    new_matches: list of dicts with tourney_id, match_num, tourney_date,
    winner_id, loser_id, surface, score. Appends to the history tables
    and refreshes <tour>_elo_current. Same walk order and K as
    scripts/rebuild_derived_sqlite.py.
    """
    if not new_matches:
        return 0
    cur = conn.cursor()
    ratings = {}
    played = {}
    last_date = {}
    for pid, elo, n, ld in cur.execute(
        f"SELECT player_id, elo, matches_played, last_match_date "
        f"FROM {_table(tour, 'elo_current')}"
    ):
        ratings[pid] = float(elo)
        played[pid] = int(n or 0)
        last_date[pid] = ld
    # Surface state: last history row per (player, surface), built in
    # one ordered pass over the surface history table.
    surf_rating = {}
    surf_n = {}
    overall = dict(ratings)
    for (wid, lid, surface, w_after, w_n, l_after, l_n) in cur.execute(
        f"SELECT winner_id, loser_id, surface, winner_surface_after, "
        f"winner_surface_n_before, loser_surface_after, "
        f"loser_surface_n_before FROM {_table(tour, 'surface_elo_history')} "
        f"ORDER BY tourney_date, tourney_id, match_num"
    ):
        if surface is None:
            continue
        surf_rating[(wid, surface)] = float(w_after)
        surf_n[(wid, surface)] = int(w_n) + 1
        surf_rating[(lid, surface)] = float(l_after)
        surf_n[(lid, surface)] = int(l_n) + 1
    elo_rows, surf_rows, games_rows = [], [], []
    for m in sorted(new_matches,
                    key=lambda r: (r["tourney_date"], r["tourney_id"], r["match_num"])):
        wid, lid = m["winner_id"], m["loser_id"]
        tdate = m["tourney_date"]
        w = ratings.get(wid, INITIAL_ELO)
        l = ratings.get(lid, INITIAL_ELO)
        w_new, l_new, exp = update_elo(w, l)
        ratings[wid], ratings[lid] = w_new, l_new
        played[wid] = played.get(wid, 0) + 1
        played[lid] = played.get(lid, 0) + 1
        last_date[wid] = last_date[lid] = tdate
        elo_rows.append((m["tourney_id"], m["match_num"], tdate, wid, lid,
                         w, l, w_new, l_new, exp))
        surface = m.get("surface")
        w_over = overall.get(wid, INITIAL_ELO)
        l_over = overall.get(lid, INITIAL_ELO)
        w_over_new, l_over_new, _ = update_elo(w_over, l_over)
        overall[wid], overall[lid] = w_over_new, l_over_new
        if surface is None:
            surf_rows.append((m["tourney_id"], m["match_num"], tdate, wid, lid,
                              None, w_over, l_over, None, None, 0, 0, None, None))
        else:
            w_key, l_key = (wid, surface), (lid, surface)
            w_surf = surf_rating.get(w_key, INITIAL_ELO)
            l_surf = surf_rating.get(l_key, INITIAL_ELO)
            w_n = surf_n.get(w_key, 0)
            l_n = surf_n.get(l_key, 0)
            w_s_new, l_s_new, _ = update_elo(w_surf, l_surf)
            surf_rating[w_key], surf_rating[l_key] = w_s_new, l_s_new
            surf_n[w_key], surf_n[l_key] = w_n + 1, l_n + 1
            surf_rows.append((m["tourney_id"], m["match_num"], tdate, wid, lid,
                              surface, w_over, l_over, w_surf, l_surf, w_n, l_n,
                              w_s_new, l_s_new))
        wg, lg, complete = parse_score(m.get("score"))
        pct = (wg / (wg + lg)) if complete and wg is not None and (wg + lg) > 0 else None
        games_rows.append((m["tourney_id"], m["match_num"], wg, lg, pct,
                           1 if complete else 0))
    cur.executemany(
        f"INSERT OR REPLACE INTO {_table(tour, 'elo_history')} VALUES "
        f"(?,?,?,?,?,?,?,?,?,?)", elo_rows)
    cur.executemany(
        f"INSERT OR REPLACE INTO {_table(tour, 'surface_elo_history')} VALUES "
        f"(?,?,?,?,?,?,?,?,?,?,?,?,?,?)", surf_rows)
    cur.executemany(
        f"INSERT OR REPLACE INTO {_table(tour, 'match_games')} VALUES "
        f"(?,?,?,?,?,?)", games_rows)
    cur.executemany(
        f"INSERT OR REPLACE INTO {_table(tour, 'elo_current')} VALUES (?,?,?,?)",
        [(pid, ratings[pid], played[pid], last_date[pid]) for pid in ratings
         if pid in {m['winner_id'] for m in new_matches} |
                    {m['loser_id'] for m in new_matches}])
    conn.commit()
    return len(new_matches)


# ---------------------------------------------------------------- ESPN ingest

def ingest_espn(tour, days, now=None):
    now = now or datetime.now(timezone.utc)
    db_path = DB_PATHS[tour]
    if not db_path.exists():
        log(f"[espn:{tour}] DB missing: {db_path}; skipping")
        return {"inserted": 0, "seen": 0}
    conn = sqlite3.connect(str(db_path))
    try:
        ensure_log_table(conn, tour)
        seen = inserted = 0
        new_matches = []
        fetched_at = now.isoformat().replace("+00:00", "Z")
        for back in range(days):
            day = (now - timedelta(days=back)).date()
            for tourney_name, event_id, comp in espn_competitions(tour, datetime(day.year, day.month, day.day, tzinfo=timezone.utc)):
                seen += 1
                comp_date = (comp.get("date") or "")[:10]
                round_name = ((comp.get("round") or {}).get("displayName")
                              or comp.get("round") or "")
                score, outcome = build_score(comp)
                comps = comp.get("competitors", []) or []
                names = [ (c.get("athlete") or {}).get("displayName", "")
                          for c in comps ]
                winner_name = loser_name = None
                for c, nm in zip(comps, names):
                    if c.get("winner") is True:
                        winner_name = nm
                    else:
                        loser_name = nm
                if not winner_name or not loser_name or len(comps) != 2:
                    log(f"[espn:{tour}] skip comp {comp.get('id')}: "
                        f"cannot determine winner/loser")
                    continue
                # Log row keyed per the A3 spec.
                pair = sorted([norm_name(winner_name), norm_name(loser_name)])
                year = int(comp_date[:4]) if comp_date[:4].isdigit() else now.year
                conn.execute(
                    """INSERT OR REPLACE INTO espn_ingest_log
                       (tourney_year, tourney_norm, player_a, player_b, round,
                        outcome_status, score_raw, espn_competition_id,
                        tourney_name, tourney_date, fetched_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    (year, norm_tourney(tourney_name), pair[0], pair[1],
                     round_name, outcome, score, str(comp.get("id")),
                     tourney_name, comp_date, fetched_at),
                )
                dup = match_exists(conn, tour, comp_date, round_name,
                                   winner_name, loser_name, tourney_name)
                if dup:
                    log(f"[espn:{tour}] dup skip: {winner_name} bt {loser_name} "
                        f"({tourney_name} {comp_date} {round_name}) matches "
                        f"existing {dup[0]} {dup[1]} {dup[2]} {dup[3]}")
                    continue
                winner_id = resolve_player(conn, tour, winner_name)
                loser_id = resolve_player(conn, tour, loser_name)
                tourney_id = f"ESPN-{event_id}" if event_id else "ESPN-unknown"
                rank = {}
                for c, nm in zip(comps, names):
                    cr = c.get("curatedRank") or {}
                    rank[nm] = cr.get("current")
                surface = surface_for(conn, tour, tourney_name)
                if surface is None:
                    log(f"[espn:{tour}] no surface for '{tourney_name}'; "
                        f"overall Elo only")
                row = {
                    "tourney_id": tourney_id,
                    "tourney_name": tourney_name,
                    "surface": surface,
                    "draw_size": None,
                    "tourney_level": None,
                    "tourney_date": comp_date,
                    "match_num": next_match_num(conn, tour, tourney_id),
                    "winner_id": winner_id, "winner_seed": None,
                    "winner_entry": None, "winner_name": winner_name,
                    "winner_hand": None, "winner_ht": None, "winner_ioc": None,
                    "winner_age": None,
                    "loser_id": loser_id, "loser_seed": None,
                    "loser_entry": None, "loser_name": loser_name,
                    "loser_hand": None, "loser_ht": None, "loser_ioc": None,
                    "loser_age": None,
                    # Store the Sackmann round code where the mapping is
                # unambiguous (Group Stage -> RR, ...); "Round N" stays.
                "score": score, "best_of": 3,
                "round": ESPN_ROUND_MAP.get(round_name, round_name),
                    "minutes": None,
                    "w_ace": None, "w_df": None, "w_svpt": None,
                    "w_1st_in": None, "w_1st_won": None, "w_2nd_won": None,
                    "w_sv_gms": None, "w_bp_saved": None, "w_bp_faced": None,
                    "l_ace": None, "l_df": None, "l_svpt": None,
                    "l_1st_in": None, "l_1st_won": None, "l_2nd_won": None,
                    "l_sv_gms": None, "l_bp_saved": None, "l_bp_faced": None,
                    "winner_rank": rank.get(winner_name),
                    "winner_rank_points": None,
                    "loser_rank": rank.get(loser_name),
                    "loser_rank_points": None,
                }
                insert_match(conn, tour, row)
                new_matches.append(row)
                inserted += 1
        conn.commit()
        n_elo = update_elo_incremental(conn, tour, new_matches)
        log(f"[espn:{tour}] seen={seen} inserted={inserted} elo_updated={n_elo}")
        return {"inserted": inserted, "seen": seen}
    finally:
        conn.close()


# ---------------------------------------------------------------- TML pull

def _to_int(v):
    try:
        return int(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _to_float(v):
    try:
        return float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def ingest_tml(tour, now=None):
    """Daily TML CSV pull. Returns dict with source/max_date/lag/inserted."""
    now = now or datetime.now(timezone.utc)
    db_path = DB_PATHS[tour]
    result = {"source": None, "max_date": None, "lag_hours": None,
              "inserted": 0, "status": "not_published"}
    if not db_path.exists():
        result["status"] = "no_db"
        return result
    text = None
    for url in TML_URLS[tour]:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "TSA-tml-ingest/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status == 200:
                    text = resp.read().decode("utf-8-sig")
                    result["source"] = url
                    break
        except urllib.error.HTTPError as exc:
            log(f"[tml:{tour}] {url} HTTP {exc.code}")
        except Exception as exc:  # noqa: BLE001
            log(f"[tml:{tour}] {url} failed: {type(exc).__name__}:{exc}")
    if text is None:
        log(f"[tml:{tour}] no 2027 file published yet (all sources 404/unreachable)")
        return result
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        result["status"] = "empty_file"
        return result
    result["max_date"] = max((r.get("tourney_date") or "") for r in rows)
    try:
        max_dt = datetime.fromisoformat(result["max_date"]).replace(tzinfo=timezone.utc)
        result["lag_hours"] = round((now - max_dt).total_seconds() / 3600.0, 1)
    except ValueError:
        pass
    conn = sqlite3.connect(str(db_path))
    try:
        new_matches = []
        for r in rows:
            w_name = (r.get("winner_name") or "").strip()
            l_name = (r.get("loser_name") or "").strip()
            tdate = (r.get("tourney_date") or "").strip()
            rnd = (r.get("round") or "").strip()
            if not w_name or not l_name or not tdate:
                continue
            dup = match_exists(conn, tour, tdate, rnd, w_name, l_name,
                               (r.get("tourney_name") or "").strip())
            if dup:
                log(f"[tml:{tour}] dup skip: {w_name} bt {l_name} "
                    f"({r.get('tourney_name')} {tdate} {rnd}) matches "
                    f"existing {dup[0]} {dup[1]} {dup[2]} {dup[3]}")
                continue
            winner_id = resolve_player(conn, tour, w_name)
            loser_id = resolve_player(conn, tour, l_name)
            row = {
                "tourney_id": (r.get("tourney_id") or "").strip(),
                "tourney_name": (r.get("tourney_name") or "").strip(),
                "surface": (r.get("surface") or "").strip() or None,
                "draw_size": _to_int(r.get("draw_size")),
                "tourney_level": (r.get("tourney_level") or "").strip() or None,
                "tourney_date": tdate,
                "match_num": _to_int(r.get("match_num")) or 0,
                "winner_id": winner_id,
                "winner_seed": _to_int(r.get("winner_seed")),
                "winner_entry": (r.get("winner_entry") or "").strip() or None,
                "winner_name": w_name, "winner_hand": (r.get("winner_hand") or "").strip() or None,
                "winner_ht": _to_int(r.get("winner_ht")),
                "winner_ioc": (r.get("winner_ioc") or "").strip() or None,
                "winner_age": _to_float(r.get("winner_age")),
                "loser_id": loser_id,
                "loser_seed": _to_int(r.get("loser_seed")),
                "loser_entry": (r.get("loser_entry") or "").strip() or None,
                "loser_name": l_name, "loser_hand": (r.get("loser_hand") or "").strip() or None,
                "loser_ht": _to_int(r.get("loser_ht")),
                "loser_ioc": (r.get("loser_ioc") or "").strip() or None,
                "loser_age": _to_float(r.get("loser_age")),
                "score": (r.get("score") or "").strip() or None,
                "best_of": _to_int(r.get("best_of")),
                "round": rnd,
                "minutes": _to_int(r.get("minutes")),
                "w_ace": _to_int(r.get("w_ace")), "w_df": _to_int(r.get("w_df")),
                "w_svpt": _to_int(r.get("w_svpt")), "w_1st_in": _to_int(r.get("w_1stIn")),
                "w_1st_won": _to_int(r.get("w_1stWon")), "w_2nd_won": _to_int(r.get("w_2ndWon")),
                "w_sv_gms": _to_int(r.get("w_SvGms")), "w_bp_saved": _to_int(r.get("w_bpSaved")),
                "w_bp_faced": _to_int(r.get("w_bpFaced")),
                "l_ace": _to_int(r.get("l_ace")), "l_df": _to_int(r.get("l_df")),
                "l_svpt": _to_int(r.get("l_svpt")), "l_1st_in": _to_int(r.get("l_1stIn")),
                "l_1st_won": _to_int(r.get("l_1stWon")), "l_2nd_won": _to_int(r.get("l_2ndWon")),
                "l_sv_gms": _to_int(r.get("l_SvGms")), "l_bp_saved": _to_int(r.get("l_bpSaved")),
                "l_bp_faced": _to_int(r.get("l_bpFaced")),
                "winner_rank": _to_int(r.get("winner_rank")),
                "winner_rank_points": _to_int(r.get("winner_rank_points")),
                "loser_rank": _to_int(r.get("loser_rank")),
                "loser_rank_points": _to_int(r.get("loser_rank_points")),
            }
            insert_match(conn, tour, row)
            new_matches.append(row)
        conn.commit()
        result["inserted"] = update_elo_incremental(conn, tour, new_matches)
        result["status"] = "ok"
        log(f"[tml:{tour}] source={result['source']} rows={len(rows)} "
            f"max_date={result['max_date']} lag_hours={result['lag_hours']} "
            f"inserted={result['inserted']}")
        if result["lag_hours"] is not None and result["lag_hours"] > 168:
            log(f"ALERT tml_lag_hours={result['lag_hours']} tour={tour} "
                f"(TML file lags >7 days)")
        return result
    finally:
        conn.close()


# ---------------------------------------------------------------- state

def load_state():
    try:
        return json.loads(STATE_PATH.read_text())
    except Exception:
        return {}


def save_state(state):
    STATE_PATH.write_text(json.dumps(state, indent=1, sort_keys=True))


def main(argv=None):
    parser = argparse.ArgumentParser(description="ESPN + TML ingestion for TSA on nd.")
    parser.add_argument("--tour", default="both", choices=("atp", "wta", "both"))
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--tml", action="store_true", help="also do the daily TML CSV pull")
    parser.add_argument("--start-date", default=None,
                        help="YYYY-MM-DD to count --days back from (default: today; "
                             "testing/backfill only)")
    parser.add_argument("--db-dir", default=None, help="override DATA_DIR (testing)")
    args = parser.parse_args(argv)
    global DATA_DIR, STATE_PATH, DB_PATHS
    if args.db_dir:
        DATA_DIR = Path(args.db_dir)
        STATE_PATH = DATA_DIR / "ingest_state.json"
        DB_PATHS = {"atp": DATA_DIR / "tsa.db", "wta": DATA_DIR / "wta.db"}
    tours = ("atp", "wta") if args.tour == "both" else (args.tour,)
    state = load_state()
    now = datetime.now(timezone.utc)
    anchor = now
    if args.start_date:
        anchor = datetime.fromisoformat(args.start_date).replace(tzinfo=timezone.utc)
    for tour in tours:
        esp = ingest_espn(tour, args.days, now=anchor)
        st = state.setdefault(tour, {})
        st["last_espn_run"] = now.isoformat().replace("+00:00", "Z")
        st["espn_seen"] = esp.get("seen", 0)
        st["espn_inserted"] = esp.get("inserted", 0)
        if args.tml:
            tml = ingest_tml(tour, now=now)
            st["tml_status"] = tml["status"]
            st["tml_source"] = tml["source"]
            st["tml_max_date"] = tml["max_date"]
            st["tml_lag_hours"] = tml["lag_hours"]
            st["tml_inserted"] = tml["inserted"]
    save_state(state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
