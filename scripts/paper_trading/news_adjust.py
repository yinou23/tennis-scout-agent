"""Match-level news adjustment (TSA Phase C, C4b).

Computes, for one match, the route-1 news delta as of the PREDICTION
time (snapshot_time) and the news-adjusted probabilities for each
base arm (Elo, locked logreg). Stdlib only.

Design (frozen route-1, Carbon; see scripts/build_news_events.py):
  delta_e(t) = direction * Gate_entity * Gate_channel * M(sev)
               * q_evidence * G(t),  G(t) = decay(t) * m_clean(t)
  delta_player = clip_player_delta(sum of the player's open events)
  delta_match  = clip_match_delta(delta_A - delta_B)   (+/-0.50 logit)
  p_adj        = sigmoid(logit(p_base) + delta_match)
  p_adj_sub    = sigmoid(logit(p_base) + clip_subarm_delta(delta_match))
                 (conservative sub-arm, +/-0.20067 logit = +/-5.0pp)

As-of-prediction-time rules (this module's whole point):
  * Only items with published_at strictly earlier than prediction_at
    count. Items published later are excluded from direction /
    severity / sources / gate_entity / the decay clock. The scored
    output (news-events.json) does not retain the raw log's
    processed_at, so published_at is the clock used here; that is
    safe for live snapshots because the events file is rebuilt daily
    and snapshots are never backfilled -- every item in the file was
    processed before the build, and every prediction_at the live
    pipeline stamps is after the build it read. (A backfilled
    prediction_at earlier than the build would need the raw log's
    processed_at; snapshot.py never backfills.)
  * decay(t) is recomputed from the age at prediction_at (tournament
    freeze preserved: no decay until the tournament ends, 0 after).
  * m_clean(t) is recomputed from completed matches with
    open_date <= match_date < prediction date (date granularity: the
    DB carries dates only; a player cannot play two main-tour
    singles matches in one day, so a match dated the prediction
    date is the predicted match itself, not clean evidence yet).
    The schedule mirrors build_news_events._match_closure exactly:
    0.5**n_completed, 0.25 for matches 7-12 after a major layoff,
    auto-close at 3 (13 after a major layoff); only matches after
    the latest RET count when one happened since opening.
  * The half-life bucket is taken as-of-build (stored
    half_life_hours): the bucket depends on item tags, which the
    scored output does not retain. The window between the daily
    build and a prediction is < 24 h, so a bucket change inside it
    (a surgery tag / RET arriving after the build) is rare; the
    item filter above still excludes such an item's own
    direction/severity contribution.

Clip logic is IMPORTED from build_news_events (clip_player_delta,
clip_match_delta, clip_subarm_delta, q_evidence_of, TOURNAMENT_END,
M_SEV, GATE_CHANNEL, load_matches_by_player) -- never duplicated.

Failure contract: load failure (no events file, unreadable JSON,
wrong scoring version) returns None. So does a match where neither
player has any contributing event (both per-player deltas 0): the
caller records NULL adjusted probabilities and an empty
contribution, and never touches the base probabilities. NOTE for
the gate evaluation: a NULL news arm on a zero-delta match means
"no news signal", NOT "adjusted == base"; the Stage 1/2 queries
must coalesce NULL to the base arm when computing D_overall, or
zero-delta matches drop out of the overall guardrail.
"""

import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# build_news_events.py lives beside this module on nd (synced into
# paper_trading/) and one level up in the repo (scripts/).
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import build_news_events as bne
except ImportError:  # pragma: no cover - repo layout fallback
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import build_news_events as bne

SCORING_VERSION = bne.SCORING_VERSION

# Matches are ingested per (date, status); a full load is ~1 s, so
# cache per DB-file version (same pattern as local_scorer 20-col).
_MATCHES_CACHE = {}
_EVENTS_CACHE = {}


def _parse_time(value):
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


def _logit(prob):
    prob = min(max(prob, 1e-9), 1.0 - 1e-9)
    return math.log(prob / (1.0 - prob))


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def _default_events_path(data_dir=None):
    """nd data dir first, then the repo's web/public copy."""
    if data_dir:
        cand = Path(data_dir) / "news-events.json"
        if cand.exists():
            return cand
    nd_path = Path("/Users/claw/tsa/data/news-events.json")
    if nd_path.exists():
        return nd_path
    repo_path = Path(__file__).resolve().parent.parent.parent / "web" / "public" / "news-events.json"
    if repo_path.exists():
        return repo_path
    return nd_path


def _default_data_dir():
    nd_path = Path("/Users/claw/tsa/data")
    if (nd_path / "tsa.db").exists():
        return nd_path
    repo_data = Path(__file__).resolve().parent.parent.parent / "data"
    if (repo_data / "tsa.db").exists():
        return repo_data
    return nd_path


def _db_key(data_dir):
    directory = Path(data_dir) if data_dir else _default_data_dir()
    key = []
    for name in ("tsa.db", "wta.db"):
        path = directory / name
        try:
            stat = path.stat()
            key.append((str(path), stat.st_mtime_ns, stat.st_size))
        except OSError:
            key.append((str(path), None, None))
    return tuple(key)


def load_events(events_path=None, data_dir=None):
    """Parsed news-events.json (cached per file version), or None.

    None on missing file, unreadable JSON, or a scoring version
    other than the frozen route-1 one: a stale v1 file must never
    silently feed route-1 deltas.
    """
    path = Path(events_path) if events_path else _default_events_path(data_dir)
    try:
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return None
    cached = _EVENTS_CACHE.get(key)
    if cached is not None:
        return cached
    _EVENTS_CACHE.clear()
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or doc.get("scoring_version") != SCORING_VERSION:
        return None
    if not isinstance(doc.get("events"), list):
        return None
    _EVENTS_CACHE[key] = doc
    return doc


def load_matches(data_dir=None):
    """{player: [(tourney_date, outcome_status), ...]} (cached)."""
    directory = Path(data_dir) if data_dir else _default_data_dir()
    key = _db_key(directory)
    cached = _MATCHES_CACHE.get(key)
    if cached is not None:
        return cached
    _MATCHES_CACHE.clear()
    by_player = bne.load_matches_by_player(
        directory / "tsa.db", directory / "wta.db")
    _MATCHES_CACHE[key] = by_player
    return by_player


def _closure_multiplier_asof(open_date, matches, pred_date):
    """m_clean as of the prediction date; mirrors _match_closure.

    matches: [(date, status)] for the player. Counts COMPLETED
    matches with open_date <= date < pred_date; when a RET
    happened since opening, only matches after the latest RET
    count (the RET restarts the clock). major_layoff uses the
    extended tail (0.25 for matches 7-12, close at 13); otherwise
    0.5**n, close at 3. Returns (multiplier, closed, n_effective,
    has_ret, ret_date).
    """
    has_ret = False
    ret_date = None
    for match_date, status in matches:
        if match_date < open_date or match_date >= pred_date:
            continue
        if status == "RET":
            has_ret = True
            if ret_date is None or match_date > ret_date:
                ret_date = match_date
    if has_ret:
        n_effective = sum(
            1 for match_date, status in matches
            if status == "COMPLETED" and match_date > ret_date
            and match_date < pred_date)
    else:
        n_effective = sum(
            1 for match_date, status in matches
            if status == "COMPLETED" and open_date <= match_date < pred_date)
    return n_effective, has_ret, ret_date


def _m_clean(n_effective, major_layoff):
    if major_layoff:
        if n_effective >= 13:
            return 0.0, True
        if n_effective >= 7:
            return 0.25, False
        return 0.5 ** n_effective, False
    if n_effective >= 3:
        return 0.0, True
    return 0.5 ** n_effective, False


def _event_delta_asof(ev, prediction_at, matches_by_player):
    """Per-event delta_e recomputed as of prediction_at, or None.

    None if the event has no item published strictly before
    prediction_at (not yet known). Returns (delta_e, event_id).
    """
    items = [i for i in ev.get("items", [])
             if (_parse_time(i.get("published_at")) or prediction_at) < prediction_at]
    if not items:
        return None
    # B2: only substantive (clinical / status-update) items drive
    # severity, direction, and the decay clock; fall back to all
    # items when an event has no substantive item at all.
    substantive = [i for i in items if i.get("is_clinical_or_status_update")]
    driving = substantive if substantive else items
    direction = driving[-1]["direction"]
    severity = max(i["severity"] for i in driving)
    sources = sorted({i["source"] for i in items})
    q_evidence = bne.q_evidence_of(sources)
    gate_entity = 1 if any(
        bne.surname(ev["player"]).lower() in
        (i.get("title", "") + " " + i.get("summary", "")).lower()
        for i in items) else 0
    gate_channel = bne.GATE_CHANNEL.get(ev.get("group"), 0)
    m_sev = bne.M_SEV[severity]

    # Decay clock (B4): last substantive update; a mid-match RET
    # refreshes it to the RET date (B7). Both as of prediction_at.
    last_update_dt = _parse_time(driving[-1]["published_at"])
    player = ev["player"]
    open_date = items[0]["published_at"][:10]
    pred_date = prediction_at.date().isoformat()
    matches = matches_by_player.get(player, [])
    n_effective, has_ret, ret_date = _closure_multiplier_asof(
        open_date, matches, pred_date)
    if has_ret and ret_date:
        ret_dt = _parse_time(ret_date + "T00:00:00Z")
        if ret_dt and ret_dt > last_update_dt:
            last_update_dt = ret_dt

    # Route-1 persistence time factor. Tournament freeze (B5)
    # preserved: no decay until the tournament ends, 0 after.
    tourney = ev.get("tournament")
    if tourney and tourney in bne.TOURNAMENT_END:
        end = _parse_time(bne.TOURNAMENT_END[tourney])
        decay = 1.0 if prediction_at < end else 0.0
    elif ev.get("half_life_hours"):
        age_hours = (prediction_at - last_update_dt).total_seconds() / 3600.0
        decay = 0.5 ** (age_hours / float(ev["half_life_hours"]))
    else:
        hl = bne.HALF_LIFE_HOURS.get(ev.get("event_type"), 48)
        age_hours = (prediction_at - last_update_dt).total_seconds() / 3600.0
        decay = 0.5 ** (age_hours / hl)

    major_layoff = bool(ev.get("major_layoff"))
    m_clean, _closed = _m_clean(n_effective, major_layoff)
    persistence_G = decay * m_clean
    delta_e = (direction * gate_entity * gate_channel * m_sev
               * q_evidence * persistence_G)
    # B1: an injury/withdrawal event never scores positive.
    if ev.get("group") == "injury" and delta_e > 0:
        delta_e = 0.0
    return delta_e, ev["event_id"]


def _player_delta_asof(player, events, prediction_at, matches_by_player):
    """(clipped per-player delta, [contributing event_ids])."""
    total = 0.0
    contributing = []
    for ev in events:
        if ev.get("player") != player:
            continue
        res = _event_delta_asof(ev, prediction_at, matches_by_player)
        if res is None:
            continue
        delta_e, event_id = res
        if delta_e == 0.0:
            continue
        total += delta_e
        contributing.append(event_id)
    return bne.clip_player_delta(total), contributing


def get_news_adjustment(player_a, player_b, prediction_at,
                        events_path=None, data_dir=None,
                        events_doc=None, matches_by_player=None):
    """Route-1 news adjustment for one match as of prediction_at.

    prediction_at: aware datetime (or ISO string). Returns None on
    a news failure (no/unreadable/wrong-version events file) or
    when neither player has a contributing event; otherwise a dict
    with delta_a / delta_b (per-player clipped), delta_match
    (L_match-clipped A-B), delta_match_subarm (sub-arm-clipped),
    delta_pp (100*(sigmoid(delta_match)-0.5), the pp shift at a
    50% baseline), event_ids (contributing, both players), and
    scoring_version.
    """
    if isinstance(prediction_at, str):
        prediction_at = _parse_time(prediction_at)
    if prediction_at is None:
        return None
    doc = events_doc or load_events(events_path, data_dir)
    if doc is None:
        return None
    events = doc.get("events") or []
    matches = (matches_by_player if matches_by_player is not None
               else load_matches(data_dir))
    delta_a, ids_a = _player_delta_asof(
        player_a, events, prediction_at, matches)
    delta_b, ids_b = _player_delta_asof(
        player_b, events, prediction_at, matches)
    if not ids_a and not ids_b:
        return None
    delta_match = bne.clip_match_delta(delta_a - delta_b)
    delta_sub = bne.clip_subarm_delta(delta_match)
    return {
        "delta_a": round(delta_a, 4),
        "delta_b": round(delta_b, 4),
        "delta_match": round(delta_match, 4),
        "delta_match_subarm": round(delta_sub, 4),
        "delta_pp": round(100.0 * (_sigmoid(delta_match) - 0.5), 2),
        "event_ids": sorted(set(ids_a) | set(ids_b)),
        "scoring_version": doc.get("scoring_version"),
    }


def adjust_match_probs(p_elo_a, p_20col_a, player_a, player_b,
                       prediction_at, events_path=None, data_dir=None,
                       events_doc=None, matches_by_player=None):
    """Adjusted probabilities for both arms, or all-None on failure.

    p_elo_a / p_20col_a are player A's base probabilities (0-1);
    p_20col_a is the locked logreg arm (ATP 22-col / WTA 20-col,
    D3e/D3f; the key name is retained from the C0 20-col arm) and
    may be None when the locked arm failed, in which case only the
    Elo+News arms are recorded and 20-col+News stays NULL.
    Returns a dict with the snapshot columns:
    prob_elo_news_a/b, prob_elo_news_sub_a/b,
    prob_20col_news_a/b, prob_20col_news_sub_a/b,
    news_delta_logit, news_delta_pp, news_event_ids (JSON string).
    """
    none_out = {
        "prob_elo_news_a": None, "prob_elo_news_b": None,
        "prob_elo_news_sub_a": None, "prob_elo_news_sub_b": None,
        "prob_20col_news_a": None, "prob_20col_news_b": None,
        "prob_20col_news_sub_a": None, "prob_20col_news_sub_b": None,
        "news_delta_logit": None, "news_delta_pp": None,
        "news_event_ids": "[]",
    }
    if p_elo_a is None:
        return none_out
    adj = get_news_adjustment(
        player_a, player_b, prediction_at,
        events_path=events_path, data_dir=data_dir,
        events_doc=events_doc, matches_by_player=matches_by_player)
    if adj is None:
        return none_out
    out = dict(none_out)
    dm = adj["delta_match"]
    dsub = adj["delta_match_subarm"]
    out["prob_elo_news_a"] = round(_sigmoid(_logit(p_elo_a) + dm), 4)
    out["prob_elo_news_b"] = round(1.0 - out["prob_elo_news_a"], 4)
    out["prob_elo_news_sub_a"] = round(_sigmoid(_logit(p_elo_a) + dsub), 4)
    out["prob_elo_news_sub_b"] = round(1.0 - out["prob_elo_news_sub_a"], 4)
    if p_20col_a is not None:
        out["prob_20col_news_a"] = round(_sigmoid(_logit(p_20col_a) + dm), 4)
        out["prob_20col_news_b"] = round(1.0 - out["prob_20col_news_a"], 4)
        out["prob_20col_news_sub_a"] = round(_sigmoid(_logit(p_20col_a) + dsub), 4)
        out["prob_20col_news_sub_b"] = round(1.0 - out["prob_20col_news_sub_a"], 4)
    out["news_delta_logit"] = adj["delta_match"]
    out["news_delta_pp"] = adj["delta_pp"]
    out["news_event_ids"] = json.dumps(adj["event_ids"])
    return out


if __name__ == "__main__":
    import sys as _sys

    a, b = _sys.argv[1], _sys.argv[2]
    pred = _sys.argv[3] if len(_sys.argv) > 3 else None
    pred_dt = _parse_time(pred) if pred else datetime.now(timezone.utc)
    elo_a = float(_sys.argv[4]) if len(_sys.argv) > 4 else None
    col_a = float(_sys.argv[5]) if len(_sys.argv) > 5 else None
    print(get_news_adjustment(a, b, pred_dt))
    if elo_a is not None:
        print(adjust_match_probs(elo_a, col_a, a, b, pred_dt))
