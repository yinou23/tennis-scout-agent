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

import math
import os
import sqlite3
import sys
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
# Locked arm (Phase D, D3e/D3f): locked 2027 logreg models.
# ATP 22-col (twentytwo_col.py) + WTA 20-col (wta_twenty_col.py).
# This is the default logreg arm: snapshot.py records its probs as
# prob_locked_a/b. The 20-col arm above is superseded and kept only
# for reproducing pre-lock rows.
# ---------------------------------------------------------------------------

# Cache of built locked states, keyed by (tour, db path, mtime_ns,
# size, weekly fingerprint): a full-history replay is ~5-10 s, so
# one replay per snapshot run is accepted and shared by every match
# in that run. The key invalidates when the DB file changes
# (ingestion) or the weekly ranking CSVs change (refresh), so a
# later run replays against fresh data.
_LOCKED_CACHE = {}


def _locked_module(tour="atp"):
    return twentytwo_col if _tour(tour) == "atp" else wta_twenty_col


def locked_model_version(tour="atp"):
    """MODEL_VERSION string of the locked arm for the tour, or None
    if its module is missing."""
    mod = _locked_module(tour)
    return mod.MODEL_VERSION if mod is not None else None


def _locked_db_key(tour="atp", data_dir=None):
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
    weekly_part = None
    mod = _locked_module(tour)
    if mod is not None:
        try:
            import glob as _glob
            pattern = mod._default_weekly_glob(data_dir)
            weekly_part = tuple(sorted(
                (str(p), os.stat(p).st_mtime_ns, os.stat(p).st_size)
                for p in _glob.glob(pattern)))
        except Exception:  # noqa: BLE001 - fingerprint is best-effort
            weekly_part = None
    return (tour,) + db_part + (weekly_part,)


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


def get_locked_probability(conn, name_a, name_b, surface=None,
                           match_date=None, best_of=3, tour="atp",
                           data_dir=None, tournament=None):
    """Locked-model probability that A beats B (ATP 22-col, WTA 20-col).

    conn is an open connection to the tour DB (used for the player
    lookup); the feature state is built from the tour DB file
    (cached per file version + weekly CSV fingerprint -- the first
    call in a process pays the ~5-10 s replay, later calls reuse
    it). match_date is the match date (datetime.date or ISO string;
    defaults to today UTC); best_of is 3 or 5 (snapshot.py infers 5
    for Slams / Davis Cup from the tournament name, else 3).
    tournament is the tournament name (feeds the ATP home country;
    event_games_diff is 0.0 live -- no tourney_id -- see
    twentytwo_col.py / wta_twenty_col.py).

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
        "model": mod.MODEL_VERSION,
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
