"""Local Elo scorer for nd (TSA Phase A3).

Stdlib-only replica of scripts/tennis_tools.py get_match_probability
(K32 overall Elo + surface blend prior=100 + calibration a=0.8, b=0.0),
reading nd's local SQLite copies (/Users/claw/tsa/data/tsa.db, wta.db)
instead of calling Cloud Run POST /report (whose DBs are frozen at
build time, Dec 2026).

Formulae (identical to the repo):
  blended = w*surface_elo + (1-w)*overall_elo, w = n_surf/(n_surf+100)
  p_blended = 1 / (1 + 10**(-(blended_a-blended_b)/400))
  p_cal = sigmoid(0.8 * logit(p_blended))   [calibrated_prob, a=0.8, b=0.0]
Surface Elo is read from <tour>_surface_elo_history (last row per
player+surface); overall Elo from <tour>_elo_current. Player lookup
is the repo's find_players (exact full-name or last-name match,
case-insensitive); ambiguous / missing names return None / dict.

data_as_of is computed LIVE from the DB (MAX(tourney_date) in the
matches table), never the repo's hardcoded TOUR_DATA_AS_OF, so it
moves when the ingestion script adds matches.

Also exposes elo_data_lag_hours(): hours from the DB's latest
tourney_date (taken as 00:00 UTC that day) to now. The snapshot job
records it on every row; the ingestion script alerts when the TML
source lags.
"""

import hashlib
import math
import os
import sqlite3
import sys
import threading
from datetime import date, datetime, timezone
from pathlib import Path

# 20-col arm (Phase C, Worker 1 C0): stdlib port of the frozen
# logreg_round4 20-col model. Imported lazily-tolerant: if the
# module is missing the Elo arm still works and the 20-col arm
# reports local_20col_missing.
# SUPERSEDED (Phase D, D3e, 2026-12-30) by the locked arm below
# (ATP 22-col / WTA 20-col). Kept so rows recorded before the lock
# can still be reproduced; snapshot.py no longer calls it.
try:
    import twenty_col
except ImportError:  # pragma: no cover - module lives beside this file
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import twenty_col
    except ImportError:
        twenty_col = None

# Locked arm (Phase D, D3e/D3f): the locked 2027 models -- ATP 22-col
# (twentytwo_col.py) and WTA 20-col (wta_twenty_col.py). Same
# lazy-tolerant import pattern as the 20-col arm above.
try:
    import twentytwo_col
except ImportError:  # pragma: no cover - module lives beside this file
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import twentytwo_col
    except ImportError:
        twentytwo_col = None
try:
    import wta_twenty_col
except ImportError:  # pragma: no cover - module lives beside this file
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import wta_twenty_col
    except ImportError:
        wta_twenty_col = None

# Qual-merged arm (Phase D, qual-merge adoption, 2026-12-31; D4
# combo, adopted 2026-12-31 ~11:57 EST by Au): the ADOPTED 2027
# models -- ATP 23-col qual-merged+chall
# (twentytwo_col_qualmerge.py) and WTA 21-col qual-merged+chall
# (wta_twenty_col_qm.py). Same lazy-tolerant import pattern as the
# frozen arm below. These are what _locked_module returns now; the
# qual-merged-WITHOUT-chall models (22-col / 20-col, same modules'
# QUALMERGE_*/QM_* constants) stay reachable via
# get_qm_nochall_probability for reference, and the frozen modules
# stay imported so the pre-adoption path remains reachable for
# regression checks (get_frozen_probability).
try:
    import twentytwo_col_qualmerge
except ImportError:  # pragma: no cover - module lives beside this file
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import twentytwo_col_qualmerge
    except ImportError:
        twentytwo_col_qualmerge = None
try:
    import wta_twenty_col_qm
except ImportError:  # pragma: no cover - module lives beside this file
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import wta_twenty_col_qm
    except ImportError:
        wta_twenty_col_qm = None

# D6 layoff-offset arm (layoff_offset.py). Lazy-tolerant like the
# locked arms above: if the module is missing, the arm reports
# layoff_offset_missing and the locked arm still works.
try:
    import layoff_offset
except ImportError:  # pragma: no cover - module lives beside this file
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        import layoff_offset
    except ImportError:
        layoff_offset = None

INITIAL_ELO = 1500.0
DEFAULT_K = 32.0
PRIOR = 100
SURFACES = ("Hard", "Clay", "Grass", "Carpet")
CAL_A = 0.8
CAL_B = 0.0

MODEL_VERSION = (
    "K32 overall Elo + surface blend prior100 + calibration a=0.8, b=0.0 (local nd)"
)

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
DB_PATHS = {"atp": DATA_DIR / "tsa.db", "wta": DATA_DIR / "wta.db"}


def _tour(tour):
    return "wta" if isinstance(tour, str) and tour.strip().lower() == "wta" else "atp"


def _table(tour, name):
    return f"{_tour(tour)}_{name}"


def expected_win_prob(rating_a, rating_b):
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def update_elo(winner_rating, loser_rating, k=DEFAULT_K):
    expected = expected_win_prob(winner_rating, loser_rating)
    delta = k * (1.0 - expected)
    return winner_rating + delta, loser_rating - delta, expected


def blended_elo(surface_elo, overall_elo, n_surface, prior=PRIOR):
    surface_elo = float(surface_elo)
    overall_elo = float(overall_elo)
    if prior is None:
        return overall_elo
    if n_surface is None or n_surface <= 0:
        return overall_elo
    if prior == 0:
        return surface_elo
    w = n_surface / (n_surface + prior)
    return w * surface_elo + (1.0 - w) * overall_elo


def _logit(prob):
    prob = min(max(prob, 1e-9), 1.0 - 1e-9)
    return math.log(prob / (1.0 - prob))


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def calibrated_prob(blended_prob, a=CAL_A, b=CAL_B):
    return _sigmoid(a * _logit(blended_prob) + b)


def find_players(conn, name, tour="atp"):
    name = name.strip()
    cur = conn.cursor()
    cur.execute(
        f"""
        SELECT player_id, first_name, last_name
        FROM {_table(tour, "players")}
        WHERE LOWER(first_name || ' ' || last_name) = LOWER(?)
           OR LOWER(last_name) = LOWER(?)
        ORDER BY last_name, first_name
        """,
        (name, name),
    )
    return cur.fetchall()


def surface_current(conn, player_id, surface, tour="atp"):
    """(surface_elo, surface_matches) as of the last match, repo logic."""
    cur = conn.cursor()
    cur.execute(
        f"""
        SELECT winner_id, winner_surface_after, winner_surface_n_before,
               loser_surface_after, loser_surface_n_before
        FROM {_table(tour, "surface_elo_history")}
        WHERE surface = ? AND (winner_id = ? OR loser_id = ?)
        ORDER BY tourney_date DESC, tourney_id DESC, match_num DESC
        LIMIT 1
        """,
        (surface, player_id, player_id),
    )
    row = cur.fetchone()
    if row is None:
        return None, 0
    winner_id, w_after, w_n, l_after, l_n = row
    if winner_id == player_id:
        return float(w_after), int(w_n) + 1
    return float(l_after), int(l_n) + 1


def data_as_of(conn, tour="atp"):
    """Latest tourney_date in the matches table (live, not hardcoded)."""
    cur = conn.cursor()
    cur.execute(f"SELECT MAX(tourney_date) FROM {_table(tour, 'matches')}")
    row = cur.fetchone()
    return row[0] if row else None


def elo_data_lag_hours(conn, tour="atp", now=None):
    """Hours from the DB's latest match date (00:00 UTC) to now."""
    as_of = data_as_of(conn, tour)
    if not as_of:
        return None
    now = now or datetime.now(timezone.utc)
    try:
        as_of_dt = datetime.fromisoformat(as_of).replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    return round((now - as_of_dt).total_seconds() / 3600.0, 1)


def get_match_probability(conn, name_a, name_b, surface=None, tour="atp"):
    """Replica of tennis_tools.get_match_probability.

    Returns None if either name matches no player; an
    {"ambiguous": True, ...} dict on a multi-match; otherwise the
    full dict with prob_a_blended / prob_b_blended (pre-calibration)
    and prob_a_calibrated / prob_b_calibrated, plus per-player Elo
    details and the live data_as_of.
    """
    tour = _tour(tour)
    players = {}
    for side, name in (("a", name_a), ("b", name_b)):
        candidates = find_players(conn, name, tour)
        if not candidates:
            return None
        if len(candidates) > 1:
            return {
                "ambiguous": True,
                "side": side,
                "candidates": [
                    {"player_id": pid, "name": f"{first} {last}".strip()}
                    for pid, first, last in candidates
                ],
            }
        players[side] = candidates[0]
    if surface is not None and surface not in SURFACES:
        surface = None
    result_players = {}
    blended_elos = {}
    for side in ("a", "b"):
        player_id, first_name, last_name = players[side]
        cur = conn.cursor()
        cur.execute(
            f"SELECT elo FROM {_table(tour, 'elo_current')} WHERE player_id = ?",
            (player_id,),
        )
        row = cur.fetchone()
        if row is None:
            return {
                "player_id": player_id,
                "name": f"{first_name} {last_name}".strip(),
                "overall_elo": None,
                "note": "Player exists in players table but has no Elo row.",
            }
        overall_elo = float(row[0])
        if surface is None:
            surf_elo, surf_n = None, 0
            blended = overall_elo
        else:
            surf_elo, surf_n = surface_current(conn, player_id, surface, tour)
            if surf_elo is None:
                blended = overall_elo
            else:
                blended = blended_elo(surf_elo, overall_elo, surf_n, PRIOR)
        blended_elos[side] = float(blended)
        result_players[side] = {
            "player_id": player_id,
            "name": f"{first_name} {last_name}".strip(),
            "overall_elo": round(overall_elo, 1),
            "surface": surface,
            "surface_elo": round(float(surf_elo), 1) if surf_elo is not None else None,
            "surface_matches": int(surf_n),
            "blended_elo": round(float(blended), 1),
        }
    p_blended = expected_win_prob(blended_elos["a"], blended_elos["b"])
    p_cal = calibrated_prob(p_blended, a=CAL_A, b=CAL_B)
    return {
        "player_a": result_players["a"],
        "player_b": result_players["b"],
        "surface": surface,
        "model": MODEL_VERSION,
        "prob_a_blended": round(float(p_blended), 4),
        "prob_b_blended": round(float(1.0 - p_blended), 4),
        "prob_a_calibrated": round(float(p_cal), 4),
        "prob_b_calibrated": round(float(1.0 - p_cal), 4),
        "data_as_of": data_as_of(conn, tour),
    }


def open_db(tour="atp"):
    path = DB_PATHS[_tour(tour)]
    if not path.exists():
        raise FileNotFoundError(f"local DB not found: {path}")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    return conn


# ---------------------------------------------------------------------------
# 20-col arm (Phase C): frozen ATP logreg, see twenty_col.py.
# ATP ONLY -- the WTA 13-col model failed its locked test (z=-0.97),
# so tour="wta" returns None (not applicable), never a WTA number.
# SUPERSEDED (Phase D, D3e, 2026-12-30) by the locked arm below.
# ---------------------------------------------------------------------------

# Single lock serializing ALL heavy state builds (20-col, locked,
# frozen): a full-history replay peaks at ~1.1 GB and takes ~35 s
# on Cloud Run's 1 vCPU / 2 Gi container (max-instances 1), so two
# concurrent builds -- e.g. an ATP /report and a WTA /report, or
# a /report racing the 9-minute keepalive -- exceed the memory
# limit and OOM-kill the container. Seen live 2027-01-02 as 503 /
# 429 on the keepalive and dropped /report connections. A caller
# that finds its tour already cached takes the fast path without
# the lock; on a miss it takes the lock, re-checks the cache, and
# only then builds, so a concurrent caller waits instead of
# building in parallel. RLock (not Lock): the build path must
# never deadlock the process if a future code path re-enters a
# state getter from inside a build on the same thread.
_STATE_BUILD_LOCK = threading.RLock()

# Cache of built TwentyColState, keyed by (db path, mtime_ns, size):
# a full-history replay is ~5 s on the nd-class DB (200,830 matches;
# measured on the VM 2026-12-30: load 1.8 s + walk 4.6 s), so one
# replay per snapshot run is accepted and shared by every match in
# that run via this cache. The key invalidates when the DB file
# changes (ingestion), so a later run replays against fresh data.
_TWENTYCOL_CACHE = {}

TWENTYCOL_MODEL_VERSION = (
    twenty_col.MODEL_VERSION if twenty_col is not None else None
)


def _20col_db_key(tour="atp", data_dir=None):
    tour = _tour(tour)
    directory = Path(data_dir) if data_dir else DATA_DIR
    path = directory / ("wta.db" if tour == "wta" else "tsa.db")
    try:
        stat = path.stat()
        return str(path), stat.st_mtime_ns, stat.st_size
    except OSError:
        return str(path), None, None


def get_20col_state(tour="atp", data_dir=None):
    """TwentyColState built from the local atp DB (full replay).

    Cached per DB file version (see _TWENTYCOL_CACHE). Raises
    FileNotFoundError if the DB is absent, ImportError if the
    twenty_col module is missing. Tour must be atp.
    """
    if twenty_col is None:
        raise ImportError("twenty_col module not available")
    if _tour(tour) != "atp":
        raise ValueError("20-col arm is ATP-only")
    key = _20col_db_key(tour, data_dir)
    state = _TWENTYCOL_CACHE.get(key)
    if state is not None:
        return state
    # Serialized build (see _STATE_BUILD_LOCK): a second caller
    # waits here and re-checks the cache instead of replaying
    # the same state in parallel.
    with _STATE_BUILD_LOCK:
        state = _TWENTYCOL_CACHE.get(key)
        if state is not None:
            return state
        # Keep at most one cached state: a stale DB version must not
        # linger once ingestion has replaced the file.
        _TWENTYCOL_CACHE.clear()
        path = Path(key[0])
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            state = twenty_col.build_state(conn)
        finally:
            conn.close()
        _TWENTYCOL_CACHE[key] = state
        return state


def get_20col_probability(conn, name_a, name_b, surface=None,
                          match_date=None, best_of=3, tour="atp",
                          data_dir=None):
    """Frozen 20-col probability that A beats B, ATP only.

    conn is an open connection to the tour DB (used for the player
    lookup); the feature state is built from the atp DB file
    (cached per file version -- the first call in a process pays
    the ~5 s replay, later calls reuse it). match_date is the
    match date (datetime.date or ISO string; defaults to today
    UTC); best_of is 3 or 5 (snapshot.py infers 5 for Slams /
    Davis Cup from the tournament name, else 3).

    Returns None if tour is WTA (arm not applicable) or either
    name matches no player; an {"ambiguous": True, ...} dict on a
    multi-match; an {"error": ...} dict on a state failure;
    otherwise {"prob_a_20col", "prob_b_20col", "model",
    "features", "data_as_of"} with prob_b = 1 - prob_a.

    Orientation (important): the frozen model was fit and locked-
    tested with A = the LOWER player id, and two columns
    (age_x_hold_diff, age_x_load7) are even under a swap, so the
    model is not symmetric. This function therefore always scores
    in the lower-id orientation and maps the result back to the
    named sides, so swapped names give complementary probabilities
    and the number reproduces the locked-test definition.
    """
    if _tour(tour) != "atp":
        return None
    if twenty_col is None:
        return {"error": "twenty_col_missing"}
    if match_date is None:
        match_date = datetime.now(timezone.utc).date()
    elif isinstance(match_date, str):
        match_date = date.fromisoformat(match_date[:10])
    players = {}
    for side, name in (("a", name_a), ("b", name_b)):
        candidates = find_players(conn, name, tour)
        if not candidates:
            return None
        if len(candidates) > 1:
            return {
                "ambiguous": True,
                "side": side,
                "candidates": [
                    {"player_id": pid, "name": f"{first} {last}".strip()}
                    for pid, first, last in candidates
                ],
            }
        players[side] = candidates[0]
    try:
        state = get_20col_state(tour="atp", data_dir=data_dir)
    except (FileNotFoundError, ImportError, ValueError) as exc:
        return {"error": f"20col_state:{exc}"}
    id_a, id_b = players["a"][0], players["b"][0]
    if id_a < id_b:
        p_canon, feats = state.probability_with_features(
            id_a, id_b, surface, match_date, best_of)
        p_a = p_canon
    else:
        p_canon, feats = state.probability_with_features(
            id_b, id_a, surface, match_date, best_of)
        p_a = 1.0 - p_canon
    return {
        "prob_a_20col": round(float(p_a), 4),
        "prob_b_20col": round(float(1.0 - p_a), 4),
        "model": twenty_col.MODEL_VERSION,
        "features": {k: round(float(v), 4) for k, v in feats.items()},
        "data_as_of": data_as_of(conn, tour),
    }


# ---------------------------------------------------------------------------
# Locked arm (Phase D, D3e/D3f, adopted 2026-12-31 by Au on BOTH
# tours; D4 combo adopted 2026-12-31 ~11:57 EST by Au): the
# qual-merged+chall 2027 logreg models -- ATP 23-col
# (twentytwo_col_qualmerge.py) and WTA 21-col
# (wta_twenty_col_qm.py). Elo in both models INCLUDES tour
# qualifying (fed into the main Elo walk); Challenger + ITF live
# only in the redefined ChallEloState, and chall_elo_diff IS the
# adopted 23rd / 21st column of each model. This is the default
# logreg arm: snapshot.py records its probs as prob_20col_a/b.
# The qual-merged-WITHOUT-chall models (ATP 22-col / WTA 20-col,
# same modules' QUALMERGE_*/QM_* constants) are kept reachable
# via get_qm_nochall_probability for reference only; the frozen
# pre-adoption models (twentytwo_col.py / wta_twenty_col.py) are
# kept reachable via get_frozen_probability for regression checks
# only; the 20-col arm above is superseded and kept only for
# reproducing pre-lock rows.
# ---------------------------------------------------------------------------

# Exact per-row model strings recorded in locked_model_version.
# They name the qual-merged+chall model, its source JSON, C, and
# the Elo definition (tour qual included, ChallEloState C+ITF).
# Deliberately NOT the modules' MODEL_VERSION literals: those do
# not state the Elo definition.
LOCKED_MODEL_VERSIONS = {
    "atp": (
        "23-col qual-merged+chall (d4combo_locked_test_atp.json refit, "
        "C=0.01, no intercept, Elo incl. tour qual, ChallEloState C+ITF)"
    ),
    "wta": (
        "21-col qual-merged+chall full-rebuild run5 "
        "(d4combo_locked_test_wta.json candidate refit, "
        "C=1.0, no intercept, Elo incl. tour qual, ChallEloState C+ITF)"
    ),
}

# Exact per-row model strings of the qual-merged-WITHOUT-chall
# reference path (get_qm_nochall_probability): the models the
# locked arm returned before the D4-combo wiring (2026-12-31),
# i.e. the qual-merge adoption strings. Kept so rows recorded
# on 2026-12-31 before the wiring can still be reproduced.
QM_NOCHALL_MODEL_VERSIONS = {
    "atp": (
        "22-col qual-merged (qualmerge_locked_test_atp.json refit, "
        "C=0.01, no intercept, Elo incl. tour qual)"
    ),
    "wta": (
        "20-col qual-merged full-rebuild run5 "
        "(qualmerge_locked_test_wta.json candidate refit, "
        "C=1.0, no intercept, Elo incl. tour qual)"
    ),
}

# Qual-merged-without-chall constants, per tour, as (coef attr,
# scaler-mean attr, scaler-scale attr, n_cols, column-list attr)
# on the qual-merged module. The no-chall probability applies
# these to the first n_cols features of the locked state's
# probability_with_features (the chall column is appended last,
# so the first n_cols features are exactly the qual-merged
# model's columns).
_QM_NOCHALL_ATTRS = {
    "atp": ("QUALMERGE_COEF", "QUALMERGE_SCALER_MEAN",
            "QUALMERGE_SCALER_SCALE", 22, "ADOPTED_COLUMNS_QM"),
    "wta": ("QM_COEF", "QM_SCALER_MEAN",
            "QM_SCALER_SCALE", 20, "ADOPTED_COLUMNS"),
}

# Cache of built locked states, keyed by (tour, db path, mtime_ns,
# size, weekly fingerprint, qual-feed fingerprint, module content
# hash): a full-history replay is ~5-10 s, so one replay per
# snapshot run is accepted and shared by every match in that run.
# The key invalidates when the DB file changes (ingestion), the
# weekly ranking CSVs change (refresh), the qual-feed CSVs change
# (feed rewrite), or the arm's module file changes (a coefficient
# or wiring edit -- e.g. the D4-combo chall wiring), so a later
# run replays against fresh data and fresh code.
_LOCKED_CACHE = {}
_FROZEN_CACHE = {}


def _locked_module(tour="atp"):
    return twentytwo_col_qualmerge if _tour(tour) == "atp" else wta_twenty_col_qm


def _qm_nochall_module(tour="atp"):
    """Qual-merged-WITHOUT-chall reference path
    (get_qm_nochall_probability, V4): the SAME qual-merged
    modules as the locked arm -- the no-chall coefficients live
    in them (QUALMERGE_*/QM_* constants), applied in
    local_scorer to the locked state's first 22 / 20 features.
    No separate module exists or is needed."""
    return _locked_module(tour)


def qm_nochall_model_version(tour="atp"):
    """MODEL_VERSION string of the qual-merged-without-chall
    reference arm for the tour, or None if its module is
    missing."""
    mod = _qm_nochall_module(tour)
    if mod is None:
        return None
    return QM_NOCHALL_MODEL_VERSIONS[_tour(tour)]


def _frozen_module(tour="atp"):
    """Pre-adoption frozen models (twentytwo_col / wta_twenty_col).

    Regression path only (get_frozen_probability, V4). Never the
    default locked arm since the Dec 31, 2026 adoption."""
    return twentytwo_col if _tour(tour) == "atp" else wta_twenty_col


def locked_model_version(tour="atp"):
    """MODEL_VERSION string of the locked arm for the tour, or None
    if its module is missing."""
    mod = _locked_module(tour)
    if mod is None:
        return None
    return LOCKED_MODEL_VERSIONS[_tour(tour)]


def frozen_model_version(tour="atp"):
    """MODEL_VERSION string of the pre-adoption frozen arm for the
    tour, or None if its module is missing."""
    mod = _frozen_module(tour)
    return mod.MODEL_VERSION if mod is not None else None


def _state_db_key(tour="atp", data_dir=None, module=None):
    tour = _tour(tour)
    directory = Path(data_dir) if data_dir else DATA_DIR
    path = directory / ("wta.db" if tour == "wta" else "tsa.db")
    try:
        stat = path.stat()
        db_part = (str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        db_part = (str(path), None, None)
    # Weekly ranking CSVs feed the locked models: their fingerprint
    # joins the key so a rankings refresh invalidates the cache.
    # The qual-merged modules import _default_weekly_glob from the
    # frozen modules, so the attribute exists on both.
    weekly_part = None
    mod = module if module is not None else _locked_module(tour)
    if mod is not None:
        try:
            import glob as _glob
            pattern = mod._default_weekly_glob(data_dir)
            weekly_part = tuple(sorted(
                (str(p), os.stat(p).st_mtime_ns, os.stat(p).st_size)
                for p in _glob.glob(pattern)))
        except Exception:  # noqa: BLE001 - fingerprint is best-effort
            weekly_part = None
    # Qual-feed CSVs feed the qual-merged models (the frozen
    # modules have no _default_qual_glob, so their key is
    # unaffected): a feed rewrite invalidates the cache.
    qual_part = None
    if mod is not None:
        try:
            import glob as _glob
            qual_fn = getattr(mod, "_default_qual_glob", None)
            if qual_fn is not None:
                pattern = qual_fn(data_dir)
                qual_part = tuple(sorted(
                    (str(p), os.stat(p).st_mtime_ns, os.stat(p).st_size)
                    for p in _glob.glob(pattern)))
        except Exception:  # noqa: BLE001 - fingerprint is best-effort
            qual_part = None
    # Module file content: the arm's module carries the adopted
    # coefficients (D4-combo 23/21-col since Dec 31, 2026 ~11:57
    # EST). A module edit -- a coefficient change, a wiring
    # change -- must invalidate the cache even when the DB and
    # the CSVs are untouched, or a stale state would keep
    # scoring with the old model.
    module_part = None
    if mod is not None:
        try:
            module_part = hashlib.sha256(
                Path(mod.__file__).read_bytes()).hexdigest()
        except Exception:  # noqa: BLE001 - fingerprint is best-effort
            module_part = None
    return (tour,) + db_part + (weekly_part, qual_part, module_part)


def _locked_db_key(tour="atp", data_dir=None):
    return _state_db_key(tour, data_dir, module=_locked_module(tour))


def _frozen_db_key(tour="atp", data_dir=None):
    return _state_db_key(tour, data_dir, module=_frozen_module(tour))


def get_locked_state(tour="atp", data_dir=None):
    """Locked-model state built from the local tour DB (full replay).

    Cached per (DB file version, weekly CSV fingerprint) -- see
    _LOCKED_CACHE. Raises FileNotFoundError if the DB is absent or
    no weekly ranking CSV matches, ImportError if the arm's module
    is missing.
    """
    mod = _locked_module(tour)
    if mod is None:
        raise ImportError(f"locked arm module not available (tour={tour})")
    key = _locked_db_key(tour, data_dir)
    state = _LOCKED_CACHE.get(key)
    if state is not None:
        return state
    # Serialized build (see _STATE_BUILD_LOCK): a concurrent
    # caller for the other tour waits here and re-checks the
    # cache instead of replaying in parallel and OOM-killing
    # the container.
    with _STATE_BUILD_LOCK:
        state = _LOCKED_CACHE.get(key)
        if state is not None:
            return state
        # Keep at most one cached state: a stale DB version must not
        # linger once ingestion has replaced the file.
        _LOCKED_CACHE.clear()
        path = Path(key[1])
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            state = mod.build_state(conn, data_dir=data_dir)
        finally:
            conn.close()
        _LOCKED_CACHE[key] = state
        return state


def get_frozen_state(tour="atp", data_dir=None):
    """Pre-adoption frozen-model state built from the local tour DB
    (full replay). Regression path only (V4): cached per (DB file
    version, weekly CSV fingerprint) -- see _FROZEN_CACHE. Raises
    FileNotFoundError if the DB is absent or no weekly ranking CSV
    matches, ImportError if the arm's module is missing.
    """
    mod = _frozen_module(tour)
    if mod is None:
        raise ImportError(f"frozen arm module not available (tour={tour})")
    key = _frozen_db_key(tour, data_dir)
    state = _FROZEN_CACHE.get(key)
    if state is not None:
        return state
    # Serialized build (see _STATE_BUILD_LOCK): same reason as
    # get_locked_state -- a concurrent build would replay in
    # parallel and risk the container's memory limit.
    with _STATE_BUILD_LOCK:
        state = _FROZEN_CACHE.get(key)
        if state is not None:
            return state
        # Keep at most one cached state: a stale DB version must not
        # linger once ingestion has replaced the file.
        _FROZEN_CACHE.clear()
        path = Path(key[1])
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            state = mod.build_state(conn, data_dir=data_dir)
        finally:
            conn.close()
        _FROZEN_CACHE[key] = state
        return state


def get_locked_probability(conn, name_a, name_b, surface=None,
                           match_date=None, best_of=3, tour="atp",
                           data_dir=None, tournament=None):
    """Locked-model probability that A beats B (ATP 23-col
    qual-merged+chall, WTA 21-col qual-merged+chall; D4 combo
    adopted Dec 31, 2026 ~11:57 EST).

    conn is an open connection to the tour DB (used for the player
    lookup); the feature state is built from the tour DB file
    (cached per file version + weekly CSV fingerprint + qual-feed
    fingerprint -- the first call in a process pays the ~5-10 s
    replay, later calls reuse it). match_date is the match date
    (datetime.date or ISO string; defaults to today UTC); best_of
    is 3 or 5 (snapshot.py infers 5 for Slams / Davis Cup from the
    tournament name, else 3). tournament is the tournament name
    (feeds the ATP home country; event_games_diff is 0.0 live --
    no tourney_id -- see twentytwo_col_qualmerge.py /
    wta_twenty_col_qm.py).

    Returns None if either name matches no player; an
    {"ambiguous": True, ...} dict on a multi-match; an {"error": ...}
    dict on a state failure; otherwise {"prob_a_locked",
    "prob_b_locked", "model", "features", "data_as_of"} with
    prob_b = 1 - prob_a.

    Orientation (important): both locked models were fit and
    locked-tested with A = the LOWER player id, and each has an
    even-under-swap column (age_x_hold_diff / age_x_load7), so the
    models are not symmetric. This function therefore always scores
    in the lower-id orientation and maps the result back to the
    named sides, so swapped names give complementary probabilities
    and the number reproduces the locked-test definition.
    """
    tour = _tour(tour)
    mod = _locked_module(tour)
    if mod is None:
        return {"error": "locked_arm_missing"}
    if match_date is None:
        match_date = datetime.now(timezone.utc).date()
    elif isinstance(match_date, str):
        match_date = date.fromisoformat(match_date[:10])
    players = {}
    for side, name in (("a", name_a), ("b", name_b)):
        candidates = find_players(conn, name, tour)
        if not candidates:
            return None
        if len(candidates) > 1:
            return {
                "ambiguous": True,
                "side": side,
                "candidates": [
                    {"player_id": pid, "name": f"{first} {last}".strip()}
                    for pid, first, last in candidates
                ],
            }
        players[side] = candidates[0]
    try:
        state = get_locked_state(tour=tour, data_dir=data_dir)
    except (FileNotFoundError, ImportError, ValueError) as exc:
        return {"error": f"locked_state:{exc}"}
    id_a, id_b = players["a"][0], players["b"][0]
    try:
        if tour == "atp":
            if id_a < id_b:
                p_canon, feats = state.probability_with_features(
                    id_a, id_b, surface, match_date, best_of,
                    tourney_name=tournament)
                p_a = p_canon
            else:
                p_canon, feats = state.probability_with_features(
                    id_b, id_a, surface, match_date, best_of,
                    tourney_name=tournament)
                p_a = 1.0 - p_canon
        else:
            if id_a < id_b:
                p_canon, feats = state.probability_with_features(
                    id_a, id_b, surface, match_date)
                p_a = p_canon
            else:
                p_canon, feats = state.probability_with_features(
                    id_b, id_a, surface, match_date)
                p_a = 1.0 - p_canon
    except (FileNotFoundError, ValueError) as exc:
        return {"error": f"locked_state:{exc}"}
    return {
        "prob_a_locked": round(float(p_a), 4),
        "prob_b_locked": round(float(1.0 - p_a), 4),
        "model": LOCKED_MODEL_VERSIONS[tour],
        "features": {k: round(float(v), 4) for k, v in feats.items()},
        "data_as_of": data_as_of(conn, tour),
    }


def get_qm_nochall_probability(conn, name_a, name_b, surface=None,
                               match_date=None, best_of=3, tour="atp",
                               data_dir=None, tournament=None):
    """Qual-merged-WITHOUT-chall probability that A beats B (ATP
    22-col qual-merged, WTA 20-col qual-merged full-rebuild run5).

    Reference path only (V4): the models the locked arm returned
    before the D4-combo wiring (2026-12-31), kept so rows
    recorded on 2026-12-31 before the wiring can still be
    reproduced. Same lookup, canonical lower-id orientation, and
    return shape as get_locked_probability, and the SAME locked
    state (get_locked_state -- the walk is identical; only the
    coefficient application differs): the first 22 / 20 features
    of state.probability_with_features, scored with the modules'
    QUALMERGE_*/QM_* coefficients + scaler (the chall column is
    appended last, so the first 22 / 20 features are exactly the
    qual-merged model's columns). The "model" string is the
    qual-merge adoption string (QM_NOCHALL_MODEL_VERSIONS).
    Never the default locked arm since the Dec 31, 2026 D4-combo
    adoption.
    """
    tour = _tour(tour)
    mod = _qm_nochall_module(tour)
    if mod is None:
        return {"error": "qm_nochall_arm_missing"}
    if match_date is None:
        match_date = datetime.now(timezone.utc).date()
    elif isinstance(match_date, str):
        match_date = date.fromisoformat(match_date[:10])
    players = {}
    for side, name in (("a", name_a), ("b", name_b)):
        candidates = find_players(conn, name, tour)
        if not candidates:
            return None
        if len(candidates) > 1:
            return {
                "ambiguous": True,
                "side": side,
                "candidates": [
                    {"player_id": pid, "name": f"{first} {last}".strip()}
                    for pid, first, last in candidates
                ],
            }
        players[side] = candidates[0]
    try:
        state = get_locked_state(tour=tour, data_dir=data_dir)
    except (FileNotFoundError, ImportError, ValueError) as exc:
        return {"error": f"locked_state:{exc}"}
    coef_attr, mean_attr, scale_attr, n_cols, cols_attr = \
        _QM_NOCHALL_ATTRS[tour]
    coef = getattr(mod, coef_attr)
    scaler_mean = getattr(mod, mean_attr)
    scaler_scale = getattr(mod, scale_attr)
    columns = getattr(mod, cols_attr)
    id_a, id_b = players["a"][0], players["b"][0]
    try:
        if tour == "atp":
            if id_a < id_b:
                _p, feats = state.probability_with_features(
                    id_a, id_b, surface, match_date, best_of,
                    tourney_name=tournament)
                lo_feats = feats
                a_is_lo = True
            else:
                _p, feats = state.probability_with_features(
                    id_b, id_a, surface, match_date, best_of,
                    tourney_name=tournament)
                lo_feats = feats
                a_is_lo = False
        else:
            if id_a < id_b:
                _p, feats = state.probability_with_features(
                    id_a, id_b, surface, match_date)
                lo_feats = feats
                a_is_lo = True
            else:
                _p, feats = state.probability_with_features(
                    id_b, id_a, surface, match_date)
                lo_feats = feats
                a_is_lo = False
        x = [float(lo_feats[c]) for c in columns[:n_cols]]
        z = sum(c * (v - m) / s for c, v, m, s in
                zip(coef, x, scaler_mean, scaler_scale))
        p_canon = _sigmoid(z)
        p_a = p_canon if a_is_lo else 1.0 - p_canon
    except (FileNotFoundError, ValueError) as exc:
        return {"error": f"locked_state:{exc}"}
    return {
        "prob_a_locked": round(float(p_a), 4),
        "prob_b_locked": round(float(1.0 - p_a), 4),
        "model": QM_NOCHALL_MODEL_VERSIONS[tour],
        "features": {k: round(float(v), 4) for k, v in feats.items()},
        "data_as_of": data_as_of(conn, tour),
    }


def get_frozen_probability(conn, name_a, name_b, surface=None,
                           match_date=None, best_of=3, tour="atp",
                           data_dir=None, tournament=None):
    """Pre-adoption frozen-model probability that A beats B (ATP
    22-col frozen, WTA 20-col frozen; d071241).

    Regression path only (V4): same lookup, canonical lower-id
    orientation, and return shape as get_locked_probability, but
    scored through the frozen modules (twentytwo_col.py /
    wta_twenty_col.py) and their frozen Elo (tour qual NOT
    included). Use it to reproduce the d071241 spot checks
    (ATP Sinner vs Alcaraz Hard Australian Open 0.4963/0.5037;
    WTA Sabalenka vs Swiatek 0.4512/0.5488). Never the default
    locked arm since the Dec 31, 2026 qual-merge adoption. The
    qual-merged-without-chall reference path is separate
    (get_qm_nochall_probability).
    """
    tour = _tour(tour)
    mod = _frozen_module(tour)
    if mod is None:
        return {"error": "frozen_arm_missing"}
    if match_date is None:
        match_date = datetime.now(timezone.utc).date()
    elif isinstance(match_date, str):
        match_date = date.fromisoformat(match_date[:10])
    players = {}
    for side, name in (("a", name_a), ("b", name_b)):
        candidates = find_players(conn, name, tour)
        if not candidates:
            return None
        if len(candidates) > 1:
            return {
                "ambiguous": True,
                "side": side,
                "candidates": [
                    {"player_id": pid, "name": f"{first} {last}".strip()}
                    for pid, first, last in candidates
                ],
            }
        players[side] = candidates[0]
    try:
        state = get_frozen_state(tour=tour, data_dir=data_dir)
    except (FileNotFoundError, ImportError, ValueError) as exc:
        return {"error": f"frozen_state:{exc}"}
    id_a, id_b = players["a"][0], players["b"][0]
    try:
        if tour == "atp":
            if id_a < id_b:
                p_canon, feats = state.probability_with_features(
                    id_a, id_b, surface, match_date, best_of,
                    tourney_name=tournament)
                p_a = p_canon
            else:
                p_canon, feats = state.probability_with_features(
                    id_b, id_a, surface, match_date, best_of,
                    tourney_name=tournament)
                p_a = 1.0 - p_canon
        else:
            if id_a < id_b:
                p_canon, feats = state.probability_with_features(
                    id_a, id_b, surface, match_date)
                p_a = p_canon
            else:
                p_canon, feats = state.probability_with_features(
                    id_b, id_a, surface, match_date)
                p_a = 1.0 - p_canon
    except (FileNotFoundError, ValueError) as exc:
        return {"error": f"frozen_state:{exc}"}
    return {
        "prob_a_locked": round(float(p_a), 4),
        "prob_b_locked": round(float(1.0 - p_a), 4),
        "model": mod.MODEL_VERSION,
        "features": {k: round(float(v), 4) for k, v in feats.items()},
        "data_as_of": data_as_of(conn, tour),
    }


# ---------------------------------------------------------------------------
# D6 layoff-offset arm (Phase D): prediction-time logit offset on the
# locked model. OPT-IN ONLY -- get_locked_probability above is
# unchanged and remains the default. The arm is NOT adopted: on
# validation 2023-2024 it does not help either tour (WTA
# D=-0.000020, z=-0.60; ATP D=+0.000015, z=+1.22; see
# scripts/backtest/outputs/d6_layoff_offset.json). It is wired here
# so it can be recorded as a shadow arm (e.g. in snapshot.py)
# without touching the locked path.
# ---------------------------------------------------------------------------

def get_locked_probability_with_layoff(conn, name_a, name_b, surface=None,
                                       match_date=None, best_of=3, tour="atp",
                                       data_dir=None, tournament=None):
    """Locked-model probability plus the D6 layoff-offset arm.

    Same lookup / canonical lower-id orientation as
    get_locked_probability, then the layoff offset from
    layoff_offset.py applied in that orientation and mapped back
    to the named sides. Layoff days are read from the state's
    approx-dated fatigue state against the actual match date
    (live, the match date is what approx_match_date estimates).
    beta is the frozen train fit per tour (layoff_offset.BETA_*).

    Returns None / {"ambiguous": ...} / {"error": ...} exactly as
    get_locked_probability; otherwise {"prob_a_locked",
    "prob_b_locked", "prob_a_layoff", "prob_b_layoff",
    "layoff_days_a", "layoff_days_b", "layoff_delta_logit",
    "layoff_beta", "model", "data_as_of"} with full (unrounded)
    probabilities. prob_b_layoff = 1 - prob_a_layoff by the
    swap-symmetry of the offset.
    """
    tour = _tour(tour)
    mod = _locked_module(tour)
    if mod is None:
        return {"error": "locked_arm_missing"}
    if layoff_offset is None:
        return {"error": "layoff_offset_missing"}
    if match_date is None:
        match_date = datetime.now(timezone.utc).date()
    elif isinstance(match_date, str):
        match_date = date.fromisoformat(match_date[:10])
    players = {}
    for side, name in (("a", name_a), ("b", name_b)):
        candidates = find_players(conn, name, tour)
        if not candidates:
            return None
        if len(candidates) > 1:
            return {
                "ambiguous": True,
                "side": side,
                "candidates": [
                    {"player_id": pid, "name": f"{first} {last}".strip()}
                    for pid, first, last in candidates
                ],
            }
        players[side] = candidates[0]
    try:
        state = get_locked_state(tour=tour, data_dir=data_dir)
    except (FileNotFoundError, ImportError, ValueError) as exc:
        return {"error": f"locked_state:{exc}"}
    beta = layoff_offset.BETA_ATP if tour == "atp" else layoff_offset.BETA_WTA
    if beta is None:
        return {"error": "layoff_beta_not_frozen"}
    id_a, id_b = players["a"][0], players["b"][0]
    try:
        if id_a < id_b:
            lo_id, hi_id = id_a, id_b
            a_is_lo = True
        else:
            lo_id, hi_id = id_b, id_a
            a_is_lo = False
        if tour == "atp":
            p_canon, feats = state.probability_with_features(
                lo_id, hi_id, surface, match_date, best_of,
                tourney_name=tournament)
        else:
            p_canon, feats = state.probability_with_features(
                lo_id, hi_id, surface, match_date)
        days_lo, days_hi = state.layoff_days(lo_id, hi_id, match_date)
        delta = layoff_offset.offset_logit(days_lo, days_hi, beta)
        p_canon_adj = layoff_offset.apply_offset(
            p_canon, days_lo, days_hi, beta)
        p_a = p_canon_adj if a_is_lo else 1.0 - p_canon_adj
        p_a_locked = p_canon if a_is_lo else 1.0 - p_canon
        days_a = days_lo if a_is_lo else days_hi
        days_b = days_hi if a_is_lo else days_lo
    except (FileNotFoundError, ValueError) as exc:
        return {"error": f"locked_state:{exc}"}
    return {
        "prob_a_locked": float(p_a_locked),
        "prob_b_locked": float(1.0 - p_a_locked),
        "prob_a_layoff": float(p_a),
        "prob_b_layoff": float(1.0 - p_a),
        "layoff_days_a": days_a,
        "layoff_days_b": days_b,
        "layoff_delta_logit": float(delta if a_is_lo else -delta),
        "layoff_beta": beta,
        "model": LOCKED_MODEL_VERSIONS[tour],
        "features": {k: round(float(v), 4) for k, v in feats.items()},
        "data_as_of": data_as_of(conn, tour),
    }


if __name__ == "__main__":
    import sys

    a, b = sys.argv[1], sys.argv[2]
    surface = sys.argv[3] if len(sys.argv) > 3 else "Hard"
    tour = sys.argv[4] if len(sys.argv) > 4 else "atp"
    with open_db(tour) as conn:
        res = get_match_probability(conn, a, b, surface, tour)
        print(res)
        print("elo_data_lag_hours:", elo_data_lag_hours(conn, tour))
