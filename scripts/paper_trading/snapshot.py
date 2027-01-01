"""Paper-trading snapshot recorder for the 2027 season.

Two-stage anchor design (user, 2026-11-19):
  A single job, intended to run every 10 minutes, does two
  things on each run:
  (a) Discover upcoming matches from the live backend and
      record any newly seen match (anchor "first_seen").
      First sight is the practical meaning of "market open":
      a market opens when the matchup is set, and this is
      the first run that sees it.
  (b) For each known upcoming match, record a snapshot when
      the current time reaches an anchor: start_time minus
      1 hour ("1h_before") and start_time minus 5 minutes
      ("5min_before"). The 5-minute anchor is effectively
      the closing price; the 1-hour anchor is the price at
      a time a bet would actually be placed.
  Anchors are recomputed from the latest known start_time
  on every run, so a moved start time moves its anchors.
  A run may land up to ~10 minutes after an anchor (the
  10-minute cadence), so an anchor is recorded if the run
  lands within a 15-minute grace window after it, capped
  at start + 5 minutes so a snapshot never reaches into
  live play. An anchor missed by more than that is logged
  as missed, not backfilled: the label must stay honest
  about when the snapshot was taken.

  One row per match per anchor. Dedup is per (anchor,
  tournament, player_a, player_b, start_time), not per
  hour. "first_seen" is recorded once per pairing per
  tournament, even if the start time later moves; the
  time-based anchors are per start_time, so a moved start
  legitimately creates a new anchor time.

Record everything raw. No betting rule is baked in: no
edge threshold, no stake, no platform choice. Any rule is
a filter applied later, over snapshots joined to results.

Storage decision (user, 2026-11-19): storing market prices
in this private log falls under Kalshi Developer Agreement
section 3.1's exception ("except for purposes of
facilitating your own trading on Kalshi"), with no sharing
with third parties, no redistribution, and no commercial
use. See the exception note in scripts/market_odds.py.
This log is private only: its prices, profit comparisons,
and any charts built from it stay off the public TSA site
and out of any public page, and are for the user's own
reference and for improving the model.

Sources:
  GET  /matches  -> the soonest upcoming ATP matches (live,
                   read-only, no key). Its polymarket field is
                   UNFILTERED: an untraded market shows 0.5/0.5
                   with volume null, which is not a price.
                   Market prices are therefore always re-read
                   from /market, never taken from /matches.
  GET  /market   -> {"polymarket": {...} or None,
                     "kalshi": {...} or None}, each with
                   prob_a / prob_b (0-1). A venue with no
                   tradeable market returns None, recorded
                   as NULL, never as 0.5.
  LOCAL Elo     -> model probabilities are computed ON nd
                   against nd's local DB copies
                   (/Users/claw/tsa/data/tsa.db, wta.db) by
                   local_scorer.py, a stdlib replica of
                   scripts/tennis_tools.py get_match_probability
                   (K32 overall Elo + surface blend prior100 +
                   calibration a=0.8, b=0.0). The old POST
                   /report path is GONE (A3, 2026-12-30): Cloud
                   Run bakes tsa.db/wta.db into the image at
                   build time (frozen Dec 2026), so every
                   snapshot that called it silently recorded
                   frozen Dec 2026 Elo. Local scoring reads
                   DBs that espn_ingest.py keeps current
                   (ESPN every 4h, TML daily 03:00 UTC).
                   model_data_as_of is the local DB's live
                   MAX(tourney_date); elo_data_lag_hours is
                   recorded on every row (hours from that max
                   date to now).
  LOCAL locked   -> (D3e/D3f, 2026-12-30; qual-merged adoption,
                   2026-12-31; D4-combo chall wiring, 2026-12-31):
                   the ADOPTED 2027 logreg models -- ATP 23-col
                   qual-merged+chall (twentytwo_col_qualmerge.py)
                   and WTA 21-col qual-merged+chall
                   (wta_twenty_col_qm.py) -- via
                   local_scorer.get_locked_probability, over a
                   full-history replay of the local tour DB
                   (~5-10 s per run, cached per DB version +
                   weekly CSV fingerprint + qual-feed fingerprint
                   + module content hash).
                   Elo in both models INCLUDES tour qualifying
                   (fed into the main Elo walk); Challenger + ITF
                   live only in the redefined ChallEloState, and
                   chall_elo_diff IS the adopted 23rd (ATP) /
                   21st (WTA) column (chall coef ATP +0.074022,
                   WTA +0.110258; locked-test Briers ATP 0.214389,
                   WTA frozen 0.211451 / supplementary 0.211624).
                   Recorded as prob_20col_a/b: the COLUMN NAME is
                   retained from the C0 20-col arm because the
                   frozen evidence gate is judged from these
                   columns; the per-row locked_model_version
                   column names the exact qual-merged+chall model
                   (ATP 23-col qual-merged+chall / WTA 21-col
                   qual-merged+chall full-rebuild run5). The
                   qual-merged-WITHOUT-chall models (ATP 22-col /
                   WTA 20-col) remain reachable in local_scorer
                   only (get_qm_nochall_probability, reference
                   checks); the pre-adoption frozen models
                   (twentytwo_col.py / wta_twenty_col.py) remain
                   reachable in local_scorer only
                   (get_frozen_probability, regression checks);
                   snapshot.py never calls them. The old 20-col
                   arm (twenty_col.py) is superseded and no
                   longer called; WTA rows get locked probs too
                   (previously NULL: the WTA 13-col model had
                   failed its locked test).
  LOCAL news    -> (C4b, 2026-12-30): news-adjusted probabilities
                   for both arms from news_adjust.py (route-1,
                   scoring version event-route1-20261230), as of
                   the snapshot time: prob_elo_news_a/b and
                   prob_20col_news_a/b, each with a conservative
                   sub-arm (prob_*_news_sub_a/b, +/-0.20067
                   logit), plus the per-match contribution
                   news_delta_logit (delta_match, A-B, clipped
                   +/-0.50), news_delta_pp (pp shift at a 50%
                   baseline) and news_event_ids (JSON list of
                   contributing event_ids). A news failure (no
                   events file, wrong scoring version, or no
                   contributing event for either player) records
                   NULL adjusted probs and an empty contribution
                   and never touches the base probabilities.
                   The prob_20col_news_* keys now carry the
                   news-adjusted LOCKED-arm probs (same frozen
                   column names as above). These columns
                   are what the frozen evidence gate
                   (files/evidence-gate-2027.md) is judged from:
                   S_flag is |news_delta_logit| >= 0.02, anchors
                   are 5min_before (closing) and 1h_before
                   (operational scouting).

Caveats (read before running on a schedule):
  - /matches returns at most 4 matches and carries no
    surface. Surface comes from TOURNAMENT_SURFACES below
    (currently only the ATP Finals -> Hard). A match with
    no known surface is recorded with surface NULL and the
    model probability is overall-Elo-only
    (surface_applied = 0). Extend the map from the ATP
    calendar before the 2027 season starts.
  - /matches is a 4-match window: a match can be missed if
    more than 4 matches start between runs. The 10-minute
    cadence keeps the window turning over fast; during Slam
    weeks the window is the main residual risk.

Usage:
  python3 scripts/paper_trading/snapshot.py [--db PATH] [--api URL]
  [--data-dir PATH]
  Exit 0 even when individual matches fail; a failed local
  scoring is recorded with NULL model probabilities and the
  error in report_error, a failed /market with NULL prices.
  --now ISO is test-only: pretend the current time is ISO
  (UTC), to verify anchor logic against a throwaway DB.
  Never point --now at the real paper_2027.db: it would
  record rows stamped with a fake time.
"""

import argparse
import json
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Local Elo scorer (same directory). A3: model probabilities come
# from nd's local DBs, never from Cloud Run POST /report.
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import local_scorer
except ImportError:  # pragma: no cover - scorer missing: rows get NULLs
    local_scorer = None
# C4b: route-1 news adjustment (same directory). Missing module
# means the news arms stay NULL; the Elo / 20-col arms are
# unaffected.
try:
    import news_adjust
except ImportError:  # pragma: no cover - news module missing
    news_adjust = None

DEFAULT_API = "https://tsa-api-957404752219.us-east1.run.app"
# Model string from local_scorer (replica of tennis_tools.py
# get_match_probability). Old rows keep the version they were
# recorded under.
MODEL_VERSION = (
    local_scorer.MODEL_VERSION
    if local_scorer is not None
    else "K32 overall Elo + surface blend prior100 + calibration a=0.8, b=0.0 (local nd)"
)


def _default_data_dir():
    """nd's data dir if present, else the repo's data/ dir (dev copy)."""
    nd_path = Path("/Users/claw/tsa/data")
    if (nd_path / "tsa.db").exists():
        return nd_path
    repo_data = Path(__file__).resolve().parent.parent.parent / "data"
    if (repo_data / "tsa.db").exists():
        return repo_data
    return nd_path

# Tournament name (lowercase substring) -> surface. /matches
# carries no surface, so this map is the only source. Extend
# from the ATP calendar before the 2027 season starts.
TOURNAMENT_SURFACES = {
    "atp world tour finals": "Hard",
    "atp finals": "Hard",
    # C4b: Australian Open is a hard-court Slam (both tours).
    "australian open": "Hard",
}

ANCHORS = ("first_seen", "1h_before", "5min_before")
# A run may land up to ~10 minutes after an anchor (the
# 10-minute cadence plus fetch time), so 15 minutes of grace
# keeps normal jitter inside the label. Past that, the
# anchor is missed and logged, not backfilled.
GRACE_MINUTES = 15

SCHEMA = """
CREATE TABLE IF NOT EXISTS snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    snapshot_time TEXT NOT NULL,
    snapshot_hour TEXT NOT NULL,
    anchor TEXT,
    match_date TEXT,
    tournament TEXT,
    player_a TEXT NOT NULL,
    player_b TEXT NOT NULL,
    surface TEXT,
    surface_applied INTEGER,
    start_time TEXT,
    model_version TEXT NOT NULL,
    locked_model_version TEXT,
    model_data_as_of TEXT,
    model_prob_a REAL,
    model_prob_b REAL,
    model_prob_a_blended REAL,
    model_prob_b_blended REAL,
    prob_20col_a REAL,
    prob_20col_b REAL,
    prob_elo_news_a REAL,
    prob_elo_news_b REAL,
    prob_elo_news_sub_a REAL,
    prob_elo_news_sub_b REAL,
    prob_20col_news_a REAL,
    prob_20col_news_b REAL,
    prob_20col_news_sub_a REAL,
    prob_20col_news_sub_b REAL,
    news_delta_logit REAL,
    news_delta_pp REAL,
    news_event_ids TEXT,
    poly_prob_a REAL,
    poly_prob_b REAL,
    poly_volume REAL,
    poly_slug TEXT,
    poly_fetched_at TEXT,
    kalshi_prob_a REAL,
    kalshi_prob_b REAL,
    kalshi_price_cents REAL,
    kalshi_volume REAL,
    kalshi_ticker TEXT,
    kalshi_fetched_at TEXT,
    report_error TEXT,
    elo_data_lag_hours REAL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (anchor, tournament, player_a, player_b, start_time)
);
CREATE TABLE IF NOT EXISTS results (
    tournament TEXT,
    player_a TEXT NOT NULL,
    player_b TEXT NOT NULL,
    start_time TEXT,
    winner TEXT,
    winner_source TEXT,
    resolved_at TEXT,
    notes TEXT,
    outcome_status TEXT,
    score_raw TEXT,
    market_settlement TEXT,
    PRIMARY KEY (tournament, player_a, player_b, start_time)
);
"""

# Columns of the v1 snapshots table (no anchor column, UNIQUE
# on the hour bucket). Used only by the v1 -> v2 migration.
_V1_COLUMNS = (
    "id", "snapshot_time", "snapshot_hour", "match_date", "tournament",
    "player_a", "player_b", "surface", "surface_applied", "start_time",
    "model_version", "model_data_as_of", "model_prob_a", "model_prob_b",
    "model_prob_a_blended", "model_prob_b_blended",
    "poly_prob_a", "poly_prob_b", "poly_volume", "poly_slug", "poly_fetched_at",
    "kalshi_prob_a", "kalshi_prob_b", "kalshi_price_cents", "kalshi_volume",
    "kalshi_ticker", "kalshi_fetched_at", "report_error", "created_at",
)


def _now_iso(now=None):
    now = now or datetime.now(timezone.utc)
    return now.isoformat().replace("+00:00", "Z")


def _hour_bucket(now):
    bucket = now.replace(minute=0, second=0, microsecond=0)
    return bucket.isoformat().replace("+00:00", "Z")


def _parse_iso(value):
    """Parse an ISO timestamp to an aware UTC datetime, or None."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _http_json(method, url, body=None, timeout=20, attempts=3):
    """GET/POST JSON, return (status, parsed dict or None, error str or None).

    Transient failures (connection errors, timeouts, HTTP 5xx, and HTTP
    400) are retried with backoff (3s, then 6s); the backend drops
    connections intermittently (~7% of runs, e.g. RemoteDisconnected
    mid-body), and a retry inside the same run usually recovers, which
    matters for the time-critical 1h_before / 5min_before anchors. A
    400 is retried too: the only 400 seen so far (2026-12-06 11:40Z)
    was a transient frontend/proxy blip, not the app (the /matches
    handler has no 400 path), and the same request succeeded a minute
    later. Only 404 and 422 return immediately: a deterministic
    rejection such as 422 no_elo_row cannot succeed on retry. When an
    error payload carries a detail error (e.g. {"detail": {"error":
    "no_elo_row:match"}}), it is appended to the error string; when it
    does not, a short excerpt of the raw body (up to 200 chars,
    whitespace-collapsed) is appended instead, so the next 400/500 can
    be attributed to the layer that produced it (proxy HTML page, GFE
    text, ...) instead of leaving just a bare status code.
    """
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "User-Agent": "TSA-paper-trading/1.0"},
        method=method,
    )
    last = (None, None, "no_attempt")
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8")), None
        except urllib.error.HTTPError as exc:
            try:
                raw = exc.read().decode("utf-8", errors="replace")
            except Exception:
                raw = ""
            try:
                payload = json.loads(raw)
            except Exception:
                payload = None
            err = f"http_{exc.code}"
            if isinstance(payload, dict):
                detail = payload.get("detail")
                if isinstance(detail, dict):
                    detail_err = detail.get("error")
                    if isinstance(detail_err, str) and detail_err:
                        err = f"{err}:{detail_err}"
            if err == f"http_{exc.code}":
                snippet = " ".join(raw.split())[:200]
                if snippet:
                    err = f"{err}:{snippet}"
            if exc.code in (404, 422):
                return exc.code, payload, err
            last = (exc.code, payload, err)
        except Exception as exc:  # noqa: BLE001 - a failed fetch is a NULL, not a crash
            last = (None, None, f"{type(exc).__name__}:{exc}")
        if attempt < attempts - 1:
            wait = 3 * (attempt + 1)
            print(f"  retrying {method} {url} (attempt {attempt + 2}/{attempts}) "
                  f"after {last[2]}; waiting {wait}s", flush=True)
            time.sleep(wait)
    return last


def _surface_for(tournament):
    name = (tournament or "").strip().lower()
    for key, surface in TOURNAMENT_SURFACES.items():
        if key in name:
            return surface
    return None


# Best-of-5 is a 20-col feature (age_x_bo5, elo_x_bo5) and a clutch
# input. /matches carries no best_of, so infer it from the
# tournament name: the four Slams and Davis Cup are best-of-5 for
# men, everything else best-of-3. This is an approximation on the
# tournament-name string only (the /matches name format is not
# pinned down); a wrong best_of moves the 20-col probability a
# little (Sinner/Alcaraz 2027-01-05: 0.4606 at bo3 vs 0.4892 at
# bo5) but never the Elo arm, which does not use it.
_BEST_OF_5_MARKERS = (
    "australian open", "roland garros", "french open", "wimbledon",
    "us open", "u.s. open", "davis cup",
)


def _best_of_for(tournament):
    name = (tournament or "").strip().lower()
    return 5 if any(m in name for m in _BEST_OF_5_MARKERS) else 3


def _as_float(value):
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _venue_probs(venue):
    """Return (prob_a, prob_b, extra dict) for one /market venue, or Nones."""
    if not isinstance(venue, dict):
        return None, None, {}
    return _as_float(venue.get("prob_a")), _as_float(venue.get("prob_b")), venue


def ensure_schema(conn):
    """Create the schema, migrating a v1 snapshots table if present.

    v1 had no anchor column and a UNIQUE on the hour bucket,
    which would block two anchors of one match in the same
    hour. v2 adds anchor and re-keys the UNIQUE on
    (anchor, tournament, player_a, player_b, start_time).
    The v1 rows were all recorded at first sight, so they
    migrate as anchor='first_seen'.
    """
    cols = [row[1] for row in conn.execute("PRAGMA table_info(snapshots)")]
    if cols and "anchor" not in cols:
        conn.executescript(f"""
        CREATE TABLE snapshots_new (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            snapshot_time TEXT NOT NULL,
            snapshot_hour TEXT NOT NULL,
            anchor TEXT,
            match_date TEXT,
            tournament TEXT,
            player_a TEXT NOT NULL,
            player_b TEXT NOT NULL,
            surface TEXT,
            surface_applied INTEGER,
            start_time TEXT,
            model_version TEXT NOT NULL,
            model_data_as_of TEXT,
            model_prob_a REAL,
            model_prob_b REAL,
            model_prob_a_blended REAL,
            model_prob_b_blended REAL,
            poly_prob_a REAL,
            poly_prob_b REAL,
            poly_volume REAL,
            poly_slug TEXT,
            poly_fetched_at TEXT,
            kalshi_prob_a REAL,
            kalshi_prob_b REAL,
            kalshi_price_cents REAL,
            kalshi_volume REAL,
            kalshi_ticker TEXT,
            kalshi_fetched_at TEXT,
            report_error TEXT,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            UNIQUE (anchor, tournament, player_a, player_b, start_time)
        );
        INSERT INTO snapshots_new ({", ".join(_V1_COLUMNS[:3])}, anchor, {", ".join(_V1_COLUMNS[3:])})
        SELECT {", ".join(_V1_COLUMNS[:3])}, 'first_seen', {", ".join(_V1_COLUMNS[3:])}
        FROM snapshots;
        DROP TABLE snapshots;
        ALTER TABLE snapshots_new RENAME TO snapshots;
        """)
        conn.commit()
        count = conn.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
        print(f"[migrate] snapshots v1 -> v2: {count} rows now anchor='first_seen'", flush=True)
    conn.executescript(SCHEMA)
    conn.commit()
    # A3: older snapshots tables (pre-decoupling) lack
    # elo_data_lag_hours; add it when missing. Old rows keep NULL.
    # C0: same treatment for the 20-col arm columns.
    scols = {row[1] for row in conn.execute("PRAGMA table_info(snapshots)")}
    if "elo_data_lag_hours" not in scols:
        conn.execute("ALTER TABLE snapshots ADD COLUMN elo_data_lag_hours REAL")
        conn.commit()
    for col in ("prob_20col_a", "prob_20col_b"):
        if col not in scols:
            conn.execute(f"ALTER TABLE snapshots ADD COLUMN {col} REAL")
    # C4b: news-adjusted arms + per-match contribution. Same
    # treatment: old rows keep NULLs / empty contribution.
    # D3e/D3f: the locked-model version string, recorded per row.
    if "locked_model_version" not in scols:
        conn.execute("ALTER TABLE snapshots ADD COLUMN locked_model_version TEXT")
    for col, ddl in (
        ("prob_elo_news_a", "REAL"), ("prob_elo_news_b", "REAL"),
        ("prob_elo_news_sub_a", "REAL"), ("prob_elo_news_sub_b", "REAL"),
        ("prob_20col_news_a", "REAL"), ("prob_20col_news_b", "REAL"),
        ("prob_20col_news_sub_a", "REAL"), ("prob_20col_news_sub_b", "REAL"),
        ("news_delta_logit", "REAL"), ("news_delta_pp", "REAL"),
        ("news_event_ids", "TEXT"),
    ):
        if col not in scols:
            conn.execute(f"ALTER TABLE snapshots ADD COLUMN {col} {ddl}")
    conn.commit()
    # B10: migrate older results tables that lack the outcome
    # columns (same migration as scripts/paper_trading/resolve.py
    # _ensure_results_columns; kept in sync).
    rcols = {row[1] for row in conn.execute("PRAGMA table_info(results)")}
    for col, ddl in (
        ("outcome_status", "ALTER TABLE results ADD COLUMN outcome_status TEXT"),
        ("score_raw", "ALTER TABLE results ADD COLUMN score_raw TEXT"),
        ("market_settlement", "ALTER TABLE results ADD COLUMN market_settlement TEXT"),
    ):
        if col not in rcols:
            conn.execute(ddl)
    conn.commit()


def _anchor_recorded(conn, anchor, tournament, player_a, player_b, start_time=None):
    """True if this anchor is already recorded for the match.

    first_seen is once per pairing per tournament, whatever
    the start time (a moved start does not re-open it). The
    time-based anchors are per start_time: a moved start
    legitimately creates a new anchor time.
    """
    if anchor == "first_seen":
        row = conn.execute(
            "SELECT 1 FROM snapshots WHERE anchor='first_seen' AND tournament=? "
            "AND player_a=? AND player_b=? LIMIT 1",
            (tournament, player_a, player_b),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT 1 FROM snapshots WHERE anchor=? AND tournament=? AND player_a=? "
            "AND player_b=? AND start_time=? LIMIT 1",
            (anchor, tournament, player_a, player_b, start_time),
        ).fetchone()
    return row is not None


def _due_anchors(conn, tournament, player_a, player_b, start_time, now):
    """Return (due, pending, missed) anchor lists for one match.

    due: [(anchor, anchor_time)] to record on this run.
    pending: [(anchor, anchor_time)] not yet due.
    missed: [(anchor, anchor_time)] whose grace window passed
    without a snapshot (logged, never backfilled).
    """
    due, pending, missed = [], [], []
    grace = timedelta(minutes=GRACE_MINUTES)
    start_dt = _parse_iso(start_time)
    if start_dt is None:
        # No start time: only first_seen is meaningful.
        if not _anchor_recorded(conn, "first_seen", tournament, player_a, player_b):
            due.append(("first_seen", now))
        return due, pending, missed
    # First sight of a match that already started is not
    # useful; first_seen only counts before the start.
    if now < start_dt and not _anchor_recorded(conn, "first_seen", tournament, player_a, player_b):
        due.append(("first_seen", now))
    for anchor, anchor_time in (
        ("1h_before", start_dt - timedelta(hours=1)),
        ("5min_before", start_dt - timedelta(minutes=5)),
    ):
        if _anchor_recorded(conn, anchor, tournament, player_a, player_b, start_time):
            continue
        # The grace window ends at the earlier of anchor + 15
        # minutes and start + 5 minutes. The start cap matters
        # for 5min_before: its grace would otherwise run 10
        # minutes into play, and an in-play price is not a
        # pre-match price. A run landing at the scheduled
        # start still catches the anchor (it is the closing
        # price), but a run 5+ minutes into the match does not.
        window_end = min(anchor_time + grace, start_dt + timedelta(minutes=5))
        if anchor_time <= now <= window_end:
            due.append((anchor, anchor_time))
        elif now < anchor_time:
            pending.append((anchor, anchor_time))
        else:
            missed.append((anchor, anchor_time))
    return due, pending, missed


def _local_model_values(player_a, player_b, surface, tour, data_dir, now,
                        match_date=None, best_of=3, tournament=None):
    """Model probs from nd's LOCAL DBs via local_scorer (A3 + D3e/D3f + C4b,
    qual-merged adoption 2026-12-31; D4-combo chall wiring 2026-12-31).

    Returns a dict with the Elo arm (model_a/b, model_a/b_bl,
    model_as_of, surface_applied, lag_hours), the locked logreg arm
    (prob_20col_a/b -- column name retained from C0, see header;
    ATP 23-col qual-merged+chall + WTA 21-col qual-merged+chall
    full-rebuild run5, Elo incl. tour qual, chall_elo_diff as the
    23rd / 21st column, with locked_model_version naming the exact
    model), the overall Elo ratings (elo_a/b, for the eval-DB
    writer), and the news arm (prob_*_news_* and news_* keys from
    news_adjust.adjust_match_probs, as of the snapshot time `now`). error is None on success; a locked-arm failure is
    reported in the error string as a "locked:..." suffix and leaves
    the Elo values intact (the Elo arm never depends on the locked
    arm). A news failure leaves the news keys NULL and the base
    probs intact (the news arm never touches the base arms). A failure
    is a NULL row with report_error set, never a crash.
    """
    out = {
        "model_a": None, "model_b": None, "model_a_bl": None,
        "model_b_bl": None, "model_as_of": None, "surface_applied": None,
        "lag_hours": None, "error": None,
        "prob_20col_a": None, "prob_20col_b": None,
        "locked_model_version": None,
        "elo_a": None, "elo_b": None,
        "prob_elo_news_a": None, "prob_elo_news_b": None,
        "prob_elo_news_sub_a": None, "prob_elo_news_sub_b": None,
        "prob_20col_news_a": None, "prob_20col_news_b": None,
        "prob_20col_news_sub_a": None, "prob_20col_news_sub_b": None,
        "news_delta_logit": None, "news_delta_pp": None,
        "news_event_ids": "[]",
    }
    if local_scorer is None:
        out["error"] = "local_scorer_missing"
        return out
    tour = "wta" if str(tour).strip().lower() == "wta" else "atp"
    db_path = Path(data_dir) / ("wta.db" if tour == "wta" else "tsa.db")
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"local_db_open:{exc}"
        return out
    try:
        try:
            res = local_scorer.get_match_probability(conn, player_a, player_b,
                                                     surface, tour)
            lag = local_scorer.elo_data_lag_hours(conn, tour, now=now)
        except Exception as exc:  # noqa: BLE001
            out["error"] = f"local_scorer:{exc}"
            return out
        out["lag_hours"] = lag
        if res is None:
            out["error"] = "local_no_player"
            return out
        if isinstance(res, dict) and res.get("ambiguous"):
            cands = res.get("candidates") or []
            names = ", ".join(c.get("name", "?") for c in cands)
            out["error"] = f"local_ambiguous:{res.get('side')}:{names}"
            return out
        if isinstance(res, dict) and "player_a" not in res:
            # Early-return shape from get_match_probability: the player
            # exists in the players table but has no Elo row.
            out["error"] = f"local_no_elo:{res.get('name')}"
            return out
        # D3e/D3f, qual-merged adoption 2026-12-31, D4-combo chall
        # wiring 2026-12-31: locked arm (ATP 23-col
        # qual-merged+chall + WTA 21-col qual-merged+chall; same
        # conn, state cached per DB file + weekly CSV fingerprint
        # + qual-feed fingerprint + module content hash). The Elo
        # values above are final whatever happens here.
        # prob_20col_a/b keep the C0 column name (frozen evidence
        # gate); locked_model_version names the exact
        # qual-merged+chall model.
        prob_locked_a = prob_locked_b = None
        locked_version = None
        err_locked = None
        try:
            rlocked = local_scorer.get_locked_probability(
                conn, player_a, player_b, surface, match_date,
                best_of=best_of, tour=tour, data_dir=data_dir,
                tournament=tournament)
        except Exception as exc:  # noqa: BLE001
            rlocked = {"error": f"locked:{exc}"}
        if isinstance(rlocked, dict) and "prob_a_locked" in rlocked:
            prob_locked_a = rlocked["prob_a_locked"]
            prob_locked_b = rlocked["prob_b_locked"]
            locked_version = rlocked.get("model")
        elif isinstance(rlocked, dict) and rlocked.get("ambiguous"):
            cands = rlocked.get("candidates") or []
            names = ", ".join(c.get("name", "?") for c in cands)
            err_locked = f"locked_ambiguous:{rlocked.get('side')}:{names}"
        elif isinstance(rlocked, dict) and rlocked.get("error"):
            err_locked = str(rlocked["error"])
        elif rlocked is None:
            err_locked = "locked_no_player"
        out["error"] = err_locked
        pa = res["player_a"]
        pb = res["player_b"]
        applied = 1 if (surface is not None and pa.get("surface_elo") is not None
                        and pb.get("surface_elo") is not None) else 0
        out.update({
            "model_a": res["prob_a_calibrated"],
            "model_b": res["prob_b_calibrated"],
            "model_a_bl": res["prob_a_blended"],
            "model_b_bl": res["prob_b_blended"],
            "model_as_of": res.get("data_as_of"),
            "surface_applied": applied,
            "prob_20col_a": prob_locked_a,
            "prob_20col_b": prob_locked_b,
            "locked_model_version": locked_version,
            "elo_a": pa.get("overall_elo"),
            "elo_b": pb.get("overall_elo"),
        })
        # C4b: news-adjusted arms, as of the snapshot time. The
        # events file lives in data_dir on nd
        # (/Users/claw/tsa/data/news-events.json); news_adjust
        # resolves it and falls back to the repo copy. A news
        # failure keeps the NULLs above; the base arms are final
        # whatever happens here. The logreg base passed here is
        # the LOCKED-arm prob; the parameter keeps its C0 name
        # (p_20col_a) because the output keys are the frozen
        # prob_20col_news_* columns.
        if news_adjust is not None:
            try:
                news = news_adjust.adjust_match_probs(
                    out["model_a"], prob_locked_a, player_a, player_b, now,
                    data_dir=data_dir)
            except Exception as exc:  # noqa: BLE001
                news = None
                out["error"] = (f"{err_locked};news:{exc}" if err_locked
                                else f"news:{exc}")
            if news:
                out.update(news)
        return out
    finally:
        conn.close()


def _fetch_match_values(api_base, player_a, player_b, surface,
                        tour="atp", data_dir=None, now=None,
                        match_date=None, tournament=None):
    """Fetch model probs (LOCAL Elo, A3; LOCAL locked logreg, D3e/D3f
    qual-merged 2026-12-31 + D4-combo chall wiring 2026-12-31; LOCAL news, C4b) and market prices.

    /market still comes from Cloud Run (live prices, not frozen
    data). The model probabilities come from nd's local DBs, NOT
    from POST /report (removed: Cloud Run's DBs are frozen at
    build time, Dec 2026). match_date is the match date (ISO
    string) for the locked-arm fatigue windows; tournament feeds
    the best-of-5 inference and the ATP home country for the
    locked arm. Returns a dict of the values one snapshot row
    needs. Failures become NULLs with report_error set, never a crash.
    """
    out = {
        "model_a": None, "model_b": None, "model_a_bl": None, "model_b_bl": None,
        "model_as_of": None, "surface_applied": None, "report_error": None,
        "lag_hours": None,
        "prob_20col_a": None, "prob_20col_b": None,
        "locked_model_version": None,
        "elo_a": None, "elo_b": None,
        "prob_elo_news_a": None, "prob_elo_news_b": None,
        "prob_elo_news_sub_a": None, "prob_elo_news_sub_b": None,
        "prob_20col_news_a": None, "prob_20col_news_b": None,
        "prob_20col_news_sub_a": None, "prob_20col_news_sub_b": None,
        "news_delta_logit": None, "news_delta_pp": None,
        "news_event_ids": "[]",
        "poly_a": None, "poly_b": None, "poly_volume": None, "poly_slug": None,
        "poly_fetched": None, "kal_a": None, "kal_b": None, "kal_cents": None,
        "kal_volume": None, "kal_ticker": None, "kal_fetched": None,
    }
    local = _local_model_values(
        player_a, player_b, surface, tour, data_dir, now,
        match_date=match_date, best_of=_best_of_for(tournament),
        tournament=tournament)
    out.update(local)
    out["report_error"] = local.get("error")
    m_status, m_payload, m_err = _http_json(
        "GET",
        f"{api_base}/market?player_a={urllib.parse.quote(player_a)}"
        f"&player_b={urllib.parse.quote(player_b)}",
        timeout=20,
    )
    if m_err is None and isinstance(m_payload, dict):
        poly_a, poly_b, poly = _venue_probs(m_payload.get("polymarket"))
        out["poly_a"], out["poly_b"] = poly_a, poly_b
        if poly:
            out["poly_volume"] = _as_float(poly.get("volume"))
            out["poly_slug"] = poly.get("slug")
            out["poly_fetched"] = poly.get("fetched_at")
        kal_a, kal_b, kal = _venue_probs(m_payload.get("kalshi"))
        out["kal_a"], out["kal_b"] = kal_a, kal_b
        if kal:
            out["kal_volume"] = _as_float(kal.get("volume"))
            out["kal_cents"] = _as_float(kal.get("price_cents"))
            out["kal_ticker"] = kal.get("ticker")
            out["kal_fetched"] = kal.get("fetched_at")
    else:
        print(f"  /market failed: {m_err}", flush=True)
    return out


def _insert_snapshot(conn, snapshot_time, hour, anchor, match_date, tournament,
                     player_a, player_b, surface, start_time, values):
    """Insert one anchor row. Returns True if inserted, False if duplicate."""
    row = (
        snapshot_time, hour, anchor, match_date, tournament, player_a, player_b,
        surface, values["surface_applied"], start_time, MODEL_VERSION,
        values.get("locked_model_version"),
        values["model_as_of"],
        values["model_a"], values["model_b"],
        values["model_a_bl"], values["model_b_bl"],
        values.get("prob_20col_a"), values.get("prob_20col_b"),
        values.get("prob_elo_news_a"), values.get("prob_elo_news_b"),
        values.get("prob_elo_news_sub_a"), values.get("prob_elo_news_sub_b"),
        values.get("prob_20col_news_a"), values.get("prob_20col_news_b"),
        values.get("prob_20col_news_sub_a"), values.get("prob_20col_news_sub_b"),
        values.get("news_delta_logit"), values.get("news_delta_pp"),
        values.get("news_event_ids", "[]"),
        values["poly_a"], values["poly_b"], values["poly_volume"],
        values["poly_slug"], values["poly_fetched"],
        values["kal_a"], values["kal_b"], values["kal_cents"],
        values["kal_volume"], values["kal_ticker"], values["kal_fetched"],
        values["report_error"], values.get("lag_hours"),
    )
    try:
        cur = conn.execute(
            """INSERT OR IGNORE INTO snapshots (
                snapshot_time, snapshot_hour, anchor, match_date, tournament,
                player_a, player_b, surface, surface_applied, start_time,
                model_version, locked_model_version, model_data_as_of,
                model_prob_a, model_prob_b,
                model_prob_a_blended, model_prob_b_blended,
                prob_20col_a, prob_20col_b,
                prob_elo_news_a, prob_elo_news_b,
                prob_elo_news_sub_a, prob_elo_news_sub_b,
                prob_20col_news_a, prob_20col_news_b,
                prob_20col_news_sub_a, prob_20col_news_sub_b,
                news_delta_logit, news_delta_pp, news_event_ids,
                poly_prob_a, poly_prob_b, poly_volume, poly_slug, poly_fetched_at,
                kalshi_prob_a, kalshi_prob_b, kalshi_price_cents,
                kalshi_volume, kalshi_ticker, kalshi_fetched_at,
                report_error, elo_data_lag_hours
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            row,
        )
        conn.commit()
    except Exception as exc:  # noqa: BLE001 - one bad row must not kill the run
        print(f"  DB insert failed ({anchor}): {exc}", flush=True)
        return False
    return cur.rowcount == 1


# ---------------------------------------------------------------------------
# Eval-DB writer (C4b). tsa_eval.db's prediction_snapshots is the
# canonical eval DB (A4), but no repo code wrote to it -- the shadow
# pipeline reads paper_2027.db only. This writer closes that gap for
# the news arms: pass --eval-db PATH (e.g. /Users/claw/tsa/tsa_eval.db)
# and every paper row is mirrored into prediction_snapshots with the
# same Elo / 20-col / Elo+News / 20-col+News arms plus the news
# contribution. The writer migrates the eval table (adds the sub-arm
# and contribution columns) the same way ensure_schema migrates the
# paper table. Wiring it into the scheduled snapshot cron is a
# follow-up (one-line cron change); until then the paper DB is the
# live record and this writer is opt-in only.
#   Known gap: is_focus_match is written NULL. Its A4 formula needs
#   live ranks (min(rank_A,rank_B)<=20 OR tourney_level in (G,M,PM,F)
#   AND max<=50) and a tournament-level map the snapshot does not
#   currently carry; the gate does not use is_focus_match (S_flag
#   comes from news_delta_logit), so a NULL is honest, not a loss.
# ---------------------------------------------------------------------------

_EVAL_NEWS_COLUMNS = (
    ("prob_a_elo_news_sub", "REAL"),
    ("prob_b_elo_news_sub", "REAL"),
    ("prob_a_20col_news_sub", "REAL"),
    ("prob_b_20col_news_sub", "REAL"),
    ("news_delta_logit", "REAL"),
    ("news_delta_pp", "REAL"),
    ("news_event_ids", "TEXT"),
    ("locked_model_version", "TEXT"),
)


def _ensure_eval_schema(conn):
    """Create prediction_snapshots if absent; add C4b columns if not."""
    cols = {row[1] for row in conn.execute(
        "PRAGMA table_info(prediction_snapshots)")}
    if not cols:
        conn.execute("""
        CREATE TABLE prediction_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            snapshot_time TEXT,
            anchor TEXT,
            tour TEXT,
            tournament TEXT,
            player_a TEXT,
            player_b TEXT,
            surface TEXT,
            start_time TEXT,
            model_version TEXT,
            locked_model_version TEXT,
            model_data_as_of TEXT,
            elo_data_lag_hours REAL,
            elo_a REAL,
            elo_b REAL,
            model_prob_a REAL,
            model_prob_b REAL,
            prob_a_elo_news REAL,
            prob_b_elo_news REAL,
            prob_a_20col REAL,
            prob_b_20col REAL,
            prob_a_20col_news REAL,
            prob_b_20col_news REAL,
            prob_a_elo_news_sub REAL,
            prob_b_elo_news_sub REAL,
            prob_a_20col_news_sub REAL,
            prob_b_20col_news_sub REAL,
            news_delta_logit REAL,
            news_delta_pp REAL,
            news_event_ids TEXT,
            is_focus_match INTEGER,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        )""")
        conn.commit()
        return
    for col, ddl in _EVAL_NEWS_COLUMNS:
        if col not in cols:
            conn.execute(
                f"ALTER TABLE prediction_snapshots ADD COLUMN {col} {ddl}")
    conn.commit()


def _write_eval_snapshot(eval_conn, snapshot_time, anchor, tour, match_date,
                         tournament, player_a, player_b, surface, start_time,
                         values):
    """Mirror one paper row into tsa_eval.db prediction_snapshots.

    Dedupes on (anchor, tournament, player_a, player_b, start_time)
    like the paper table. Returns True if inserted. Never raises:
    a failed eval write is logged and the paper row stands.
    """
    try:
        _ensure_eval_schema(eval_conn)
        row = eval_conn.execute(
            "SELECT 1 FROM prediction_snapshots WHERE anchor=? AND tournament=? "
            "AND player_a=? AND player_b=? AND start_time=? LIMIT 1",
            (anchor, tournament, player_a, player_b, start_time),
        ).fetchone()
        if row is not None:
            return False
        eval_conn.execute(
            """INSERT INTO prediction_snapshots (
                snapshot_time, anchor, tour, tournament, player_a, player_b,
                surface, start_time, model_version, locked_model_version,
                model_data_as_of,
                elo_data_lag_hours, elo_a, elo_b,
                model_prob_a, model_prob_b,
                prob_a_elo_news, prob_b_elo_news,
                prob_a_20col, prob_b_20col,
                prob_a_20col_news, prob_b_20col_news,
                prob_a_elo_news_sub, prob_b_elo_news_sub,
                prob_a_20col_news_sub, prob_b_20col_news_sub,
                news_delta_logit, news_delta_pp, news_event_ids,
                is_focus_match
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL)""",
            (
                snapshot_time, anchor, tour, tournament, player_a, player_b,
                surface, start_time, MODEL_VERSION,
                values.get("locked_model_version"),
                values["model_as_of"],
                values.get("lag_hours"), values.get("elo_a"), values.get("elo_b"),
                values["model_a"], values["model_b"],
                values.get("prob_elo_news_a"), values.get("prob_elo_news_b"),
                values.get("prob_20col_a"), values.get("prob_20col_b"),
                values.get("prob_20col_news_a"), values.get("prob_20col_news_b"),
                values.get("prob_elo_news_sub_a"), values.get("prob_elo_news_sub_b"),
                values.get("prob_20col_news_sub_a"), values.get("prob_20col_news_sub_b"),
                values.get("news_delta_logit"), values.get("news_delta_pp"),
                values.get("news_event_ids", "[]"),
            ),
        )
        eval_conn.commit()
        return True
    except Exception as exc:  # noqa: BLE001 - eval mirror must never kill the run
        print(f"  eval-DB write failed ({anchor}): {exc}", flush=True)
        return False


def snapshot_once(api_base, db_path, now=None, data_dir=None, tour="atp",
                  eval_db_path=None):
    """One snapshot run. Returns (inserted, skipped, failed).

    tour comes from the /matches payload ("tour": "atp"); the local
    scorer reads that tour's DB. data_dir defaults to
    _default_data_dir() (nd's /Users/claw/tsa/data, else repo data/).
    """
    api_base = api_base.rstrip("/")
    now = now or datetime.now(timezone.utc)
    data_dir = Path(data_dir) if data_dir else _default_data_dir()
    conn = sqlite3.connect(str(db_path))
    eval_conn = None
    if eval_db_path:
        try:
            eval_conn = sqlite3.connect(str(eval_db_path))
        except Exception as exc:  # noqa: BLE001 - eval mirror is opt-in
            print(f"[{_now_iso(now)}] eval DB open failed: {exc}; "
                  f"continuing with paper DB only", flush=True)
            eval_conn = None
    try:
        ensure_schema(conn)
        snapshot_time = _now_iso(now)
        hour = _hour_bucket(now)
        status, payload, err = _http_json("GET", f"{api_base}/matches", timeout=20)
        if err is not None or not isinstance(payload, dict):
            print(f"[{snapshot_time}] /matches failed: {err}", flush=True)
            return 0, 0, 1
        matches = payload.get("matches") or []
        tour = (payload.get("tour") or tour or "atp").lower()
        print(f"[{snapshot_time}] /matches returned {len(matches)} matches (tour={tour})", flush=True)
        if not matches:
            print(f"[{snapshot_time}] no upcoming matches; nothing to record", flush=True)
            return 0, 0, 0
        inserted = skipped = failed = 0
        for match in matches:
            if not isinstance(match, dict):
                continue
            player_a = (match.get("player_a") or "").strip()
            player_b = (match.get("player_b") or "").strip()
            if not player_a or not player_b:
                print(f"[{snapshot_time}] skip match with missing players: {match}", flush=True)
                failed += 1
                continue
            tournament = match.get("tournament")
            start_time = match.get("start_time")
            surface = _surface_for(tournament)
            start_dt = _parse_iso(start_time)
            # No early skip for started matches here: a run
            # landing at the scheduled start still catches
            # the 5min_before anchor (it is the closing
            # price). _due_anchors decides per anchor.
            # Note a moved start time against the first-seen row.
            old = conn.execute(
                "SELECT DISTINCT start_time FROM snapshots WHERE anchor='first_seen' "
                "AND tournament=? AND player_a=? AND player_b=?",
                (tournament, player_a, player_b),
            ).fetchall()
            old_starts = {row[0] for row in old if row[0]}
            if old_starts and start_time not in old_starts:
                print(
                    f"[{snapshot_time}] {player_a} vs {player_b}: start_time moved "
                    f"from {sorted(old_starts)} to {start_time}; anchors follow the new time",
                    flush=True,
                )
            due, pending, missed = _due_anchors(
                conn, tournament, player_a, player_b, start_time, now
            )
            for anchor, anchor_time in missed:
                print(
                    f"[{snapshot_time}] {player_a} vs {player_b}: anchor {anchor} "
                    f"({anchor_time.isoformat()}) missed (grace {GRACE_MINUTES} min passed)",
                    flush=True,
                )
            if not due:
                for anchor, anchor_time in pending:
                    print(
                        f"[{snapshot_time}] {player_a} vs {player_b}: next anchor "
                        f"{anchor} at {anchor_time.isoformat().replace('+00:00', 'Z')}",
                        flush=True,
                    )
                skipped += 1
                continue
            # One fetch per match per run, shared by every due anchor.
            match_date = start_time[:10] if isinstance(start_time, str) and len(start_time) >= 10 else None
            values = _fetch_match_values(api_base, player_a, player_b, surface,
                                         tour=tour, data_dir=data_dir, now=now,
                                         match_date=match_date,
                                         tournament=tournament)
            for anchor, anchor_time in due:
                ok = _insert_snapshot(
                    conn, snapshot_time, hour, anchor, match_date, tournament,
                    player_a, player_b, surface, start_time, values,
                )
                if ok:
                    inserted += 1
                    if eval_conn is not None:
                        _write_eval_snapshot(
                            eval_conn, snapshot_time, anchor, tour, match_date,
                            tournament, player_a, player_b, surface, start_time,
                            values)
                    print(
                        f"[{snapshot_time}] recorded [{anchor}]: {player_a} vs {player_b} "
                        f"({tournament}, surface={surface}, applied={values['surface_applied']}) "
                        f"model={values['model_a']}/{values['model_b']} "
                        f"locked={values.get('prob_20col_a')}/{values.get('prob_20col_b')} "
                        f"elo+news={values.get('prob_elo_news_a')}/{values.get('prob_elo_news_b')} "
                        f"locked+news={values.get('prob_20col_news_a')}/{values.get('prob_20col_news_b')} "
                        f"news_dlogit={values.get('news_delta_logit')} "
                        f"news_dpp={values.get('news_delta_pp')} "
                        f"news_events={values.get('news_event_ids')} "
                        f"(local, as_of={values['model_as_of']}, "
                        f"lag_h={values['lag_hours']}) "
                        f"poly={values['poly_a']}/{values['poly_b']} "
                        f"kalshi={values['kal_a']}/{values['kal_b']} "
                        f"err={values['report_error']}",
                        flush=True,
                    )
                else:
                    skipped += 1
                    print(
                        f"[{snapshot_time}] duplicate [{anchor}]: {player_a} vs {player_b}",
                        flush=True,
                    )
        print(
            f"[{snapshot_time}] done: {inserted} inserted, {skipped} skipped, "
            f"{failed} failed",
            flush=True,
        )
        return inserted, skipped, failed
    finally:
        conn.close()
        if eval_conn is not None:
            eval_conn.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Snapshot upcoming matches for paper trading.")
    parser.add_argument("--db", default=None, help="SQLite DB path (default: paper_2027.db next to this script)")
    parser.add_argument("--api", default=DEFAULT_API, help="Live backend base URL (only /matches and /market; model probs are local)")
    parser.add_argument("--data-dir", default=None, help="Local Elo DB dir (default: /Users/claw/tsa/data on nd, else repo data/)")
    parser.add_argument("--eval-db", default=None, help="Opt-in: also mirror each row into this tsa_eval.db prediction_snapshots table (C4b). Not wired into the cron yet.")
    parser.add_argument("--now", default=None, help="Test-only: pretend the current time is this ISO timestamp (UTC). Never use with the real DB.")
    args = parser.parse_args(argv)
    db_path = Path(args.db) if args.db else Path(__file__).resolve().parent / "paper_2027.db"
    now = _parse_iso(args.now) if args.now else None
    if args.now and now is None:
        print(f"invalid --now value: {args.now}", file=sys.stderr)
        return 2
    inserted, _skipped, _failed = snapshot_once(args.api, db_path, now=now,
                                                data_dir=args.data_dir,
                                                eval_db_path=args.eval_db)
    # Exit 0 even when individual matches failed: failures are
    # logged per match and recorded with NULLs, never fatal.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
