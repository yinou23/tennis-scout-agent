#!/usr/bin/env python3
"""Build the TSA news review data file from the daily crawl log.

Reads ~/workspace/goals/tennis-scout-agent/files/news-log.json
(11 items as of 2026-11-30), clusters items into EVENTS (not items:
an event is the scoring unit, items are evidence that updates it),
scores each event on every dimension, and writes
web/public/news-events.json for the /news review page.

Event model, settled with Wing 2026-11-30 (see
files/news-feature-plan-20261128.md section 11), as amended by the
Phase B bug fixes (2026-12-30, fixes B1-B12; scoring formula
unchanged, still event-v1-20261210):
  - Event identity: same player + same body part (injury /
    withdrawal) or same topic (personal) or same player + form,
    or same player (controversy), items within 90 days of the
    event's last item, and no completed
    match played in between. A completed match closes the event;
    a later report on the same body part is a NEW event.
    Body part comes from the item's structured tags ONLY (B6);
    the old regex scan of title/summary is removed ("hit back"
    used to create a back-injury event). A follow-up with no
    body part merges into the player's most recent open injury
    event within 90 days (B3). An item is clustered under EVERY
    player it names, not just players[0] (B9).
  - Substance (B2): each item is tagged
    is_clinical_or_status_update. Only substantive items
    (Tier 1/2 editorial reporting, or an item carrying a
    clinical tag such as surgery/withdrawal) may set severity,
    direction, or the decay clock. Opinion/commentary items
    (e.g. a Tennis365 pundit piece) are kept as evidence but
    never overwrite those dimensions. Severity is the MAX over
    substantive items, so a severe clinical fact is not
    overwritten by a later mild follow-up.
  - Clock (B4): decay runs from last_substantive_update_at,
    the latest substantive item. A republication (no new info)
    does not refresh the clock; only a substantive update does.
  - Half-life is set per event at creation from type + severity,
    and may be revised by a follow-up: withdrawal from a named
    tournament does not decay until that tournament ends;
    surgery/injury 7 days; coaching 14 days;
    form praise 48h. (B8: the dead "scare" 24h half-life is
    removed; no event_type triggers it.)
  - Tournament-end freeze (B5): the no-decay-until-tournament-
    ends rule applies ONLY to a genuine absence/withdrawal
    event, i.e. an injury-group event with a withdrawal item
    that names the tournament as the event withdrawn FROM
    ("withdraws from the Australian Open"). Merely mentioning
    the tournament name does not freeze an event.
  - Match closure (B7): for injury-group events, count the
    player's completed non-RET matches since the event opened
    (from data/tsa.db / data/wta.db). Multiplier
    m_clean = 0.5 ** n_completed; the event auto-closes
    (status closed, final 0) after 3 completed non-RET
    matches. A mid-match RET keeps the event open, refreshes
    the clock to the RET date, and floors severity at >= 4.
    Surgery / major layoff (>240d; proxied here by a surgery
    tag or a severity-5 Slam withdrawal, since the log carries
    no layoff-duration field) uses the extended tail instead:
    multiplier 0.25 for matches 7-12, closing after 12.
    A walkover (0 points played) counts as neither a completed
    match nor a RET.
  - Chronic conditions (a persistent player health state, e.g.
    Nadal's foot) are NOT built in v1; the event schema leaves
    a player_health_state hook for later.

Phase C (2026-12-30): route-1 formula (Carbon, decided in
final-reviews-synthesis-20261230.md, decisions 1/2/5; Carbon
review SS28 row 1 + SS31 Q2). Replaces the v1 formula as the
primary scoring; scoring version event-route1-20261230.
  - logit(P_adj) = logit(P_base) + k * delta_match, k = 1.0
    pooled across ATP+WTA in Year 1 (not fitted). delta_match
    is the symmetric A-minus-B sum of per-event delta_e.
  - Per event: delta_e = d_e * Gate_entity * Gate_channel *
    M(sev) * q_evidence * G, with M = {1:0.04, 2:0.10, 3:0.18,
    4:0.28, 5:0.40} keyed on the legacy severity (B2 max over
    substantive items, floored at 4 after a RET).
  - final_score_pp = 100 * (sigmoid(delta_e) - 0.5): the
    per-event value in pp at a 50% baseline, from the event's
    own UNCLIPPED delta_e. The clips are NOT applied per
    event in this script; they are enforced at aggregation
    time (see clip helpers below): L_player = 0.40 logit
    clips a player's summed delta_e over that player's open
    events, and L_match = 0.50 logit clips delta_match (A-B)
    at match time, in the match scorer (snapshot.py / eval
    pipeline), which is where a match context exists. The
    per-event sub-arm delta_logit_subarm = clip(delta_e,
    +/-0.20067) (+/-5.0pp); in the sub-arm the player and
    match clips are likewise +/-0.20067. This script reports
    per-player open-event sums and their L_player-clipped
    values in the top-level player_deltas dict so the clip
    is verifiable here; the match-level clip has no match
    context in this script and is enforced downstream.
  - Gate_entity in {0,1}: 1 if the player's surname appears
    in the title or summary of at least one item in the
    event (entity match is a pass/fail gate, not a
    multiplier; replaces the v1 relevance 1.0/0.6/0.2
    penalty). Clustering only places an item under a player
    the classifier named, so this is 1 for every event in
    the current log; the gate exists so a future mis-tagged
    item scores 0 instead of a discounted score.
  - Gate_channel in {0,1}: 1 for the injury group only
    (injury + withdrawal event types: physical impairment /
    layoff return, i.e. Carbon's injury / prior_withdrawal /
    RET channel). 0 for form, coaching, personal,
    controversy, other. INTERPRETATION (recorded, not in
    the reviews): Carbon's "confirmed_out" has no
    event_type in this log's classifier, so there is no
    separate handling for it; withdrawal events score
    through the injury channel (they ARE the
    prior_withdrawal evidence — Draper/Berrettini/Keys AO
    withdrawals keep scoring negative). A pure
    confirmed-out item with no injury content does not
    exist in the current classifier.
  - C3: form and coaching score exactly 0.00pp in the
    primary arm (Gate_channel = 0). Coaching records a
    shadow value (final_score_pp_shadow_coaching, from a
    shadow delta computed with the gate forced to 1);
    form NEVER gets a shadow value.
  - q_evidence in [0.25, 1.0], one rubric for the whole
    event over its DISTINCT sources: 1.00 official notice
    (source ATP/WTA) / first-party quote / video; 0.85
    independent beat reporter (named Bluesky journalists)
    or Tier-2 sports desk (ESPN/BBC/Tennis.com/Ubitennis/
    Tennis Now/Tennis Majors/Tennis Abstract) or >=2
    distinct reports; 0.60 single aggregator without
    direct quote (Tennis365, X Tennis); 0.25
    uncorroborated forum/rumor (r/tennis, unlisted
    sources). Per-source q_s from the rubric; combined
    across distinct sources by noisy-OR:
    q = min(0.85, 1 - prod_s (1 - q_s)), EXCEPT a single
    official source (q_s = 1.00) is never downgraded by
    the combination: if any source has q_s = 1.00 then
    q_evidence = 1.00. (Literal noisy-OR capped at 0.85
    would make the rubric's 1.00 tier unreachable, so
    the cap applies only to the combination of
    non-official reports; this is the only self-consistent
    reading of Carbon SS31 Q2.)
  - Persistence G = 0.5 ** (age_hours / half_life) *
    m_clean, reusing the Phase B _match_closure
    multiplier for the 0.5 ** n_clean factor (including
    the 0.25 extended tail for matches 7-12 after a major
    layoff, and 0.0 once closed). Half-life buckets
    (Carbon): illness/scare 48h; minor injury (sev 1-2)
    7d; moderate injury / prior RET (sev >= 3, or a RET
    since opening) 21d; surgery / major layoff 60d.
    "Major layoff" is the Phase B proxy (surgery tag or
    sev-5 genuine Slam withdrawal), since the log carries
    no layoff-duration field. The B5 tournament-end
    freeze is preserved: a genuine withdrawal event does
    not decay (G_time = 1.0) until that tournament ends,
    and scores 0 after it ends (same as v1).
  - Recovery news only pulls q or M toward 0, never adds
    points: the B1 hard invariant is preserved — on
    injury/withdrawal events delta_e is clamped to <= 0
    (a recovery item may lower severity/decay/close the
    event, never flip it positive).
  - The v1 intermediates (credibility, relevance,
    raw_score_pp) are still computed and kept in the
    output for audit/compatibility, but they no longer
    feed final_score_pp. The frontend reads
    final_score_pp (route-1) and raw_score_pp (legacy v1,
    shown as "原始分" when it differs).

Dimension scoring (v1 priors, all labelled as such on the page):
  - direction: direction of the latest substantive item;
    contested=true when items in the event disagree.
  - severity: MAX severity over substantive items (B2).
  - credibility: source tier (Tier 1 official/player 1.0, Tier 2
    ESPN/BBC/wire 0.8, Tier 3 aggregator 0.5, Tier 4 single social
    0.25, Tier 5 rumour 0.1; unlisted source defaults Tier 3).
    Effective credibility = tier x (1.0 if corroborated else 0.5).
    Corroborated = 2+ independent sources, or any Tier 1 source.
  - relevance: 1.0 if a player surname is in the title, 0.6 if
    only in the summary, 0.2 if only in a roundup mention.
  - novelty: 1.0 at the event level. Follow-ups do not add
    novelty; they update dimensions instead.
  - decay: 0.5 ** (age_hours / half_life_hours), computed at
    generation time from the event's last substantive update.
    For a genuine tournament withdrawal, decay stays 1.0 until
    that tournament ends.
  - performance channel gate: injury/withdrawal = yes;
    coaching_change = weak; form = already in Elo (flagged);
    personal/other/controversy = no, final score 0 with the
    reason shown. Controversy is a flag only (decided 2026-12-09):
    severe public-opinion events are logged under their own type
    so 2027 data can be accumulated; no score until then.
  - raw score (v1, legacy audit only since Phase C) = direction
    x (severity/5) x credibility x relevance x novelty x
    decay_v1 x m_clean (B7). It is still computed and kept as
    raw_score_pp, but since Phase C it no longer feeds
    final_score_pp: the primary score is the route-1 value
    (see the Phase C block above), final_score_pp =
    100 * (sigmoid(delta_e) - 0.5). (B1: on injury/withdrawal
    events delta_e is clamped to <= 0: a recovery/positive
    item may pull severity toward 0 or close the event, never
    flip the event positive.)

This script computes display numbers only. It never changes a
probability and never writes to the database.
"""
import json
import math
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_LOG = Path.home() / "workspace/goals/tennis-scout-agent/files/news-log.json"
DEFAULT_OUT = Path.home() / "workspace/tsa-vm/tennis-scout-agent/web/public/news-events.json"
# Player tables, for the per-event "tour" field only (2026-12-28).
# The tour tag drives the ATP/WTA filter on the /news page; it
# never touches scoring or clustering.
REPO_ROOT = Path(__file__).resolve().parent.parent
ATP_DB = REPO_ROOT / "data" / "tsa.db"
WTA_DB = REPO_ROOT / "data" / "wta.db"

BODY_PARTS = [
    "knee", "ankle", "wrist", "shoulder", "back", "hip", "foot",
    "elbow", "hamstring", "thigh", "calf", "groin", "neck",
    "finger", "toe", "abdomen", "rib", "achilles",
]

# Source -> (tier, tier value). Unlisted sources default to Tier 3.
# Phase B (B11, 2026-12-30): tier keys must be the names actually
# emitted. Drip's x_tennis emits the single blended name "X Tennis"
# (not per-account names), so "ATPMediaInfo", "WTA_Insider" and
# "EntryLists" never matched anything and are removed. "X Tennis"
# is a blended feed, so it cannot inherit the Tier 1 of individual
# official accounts; it is Tier 3. Note: x_tennis is currently
# stale/disabled and the $0 rule forbids paid Apify actors, so
# this entry is dormant until the feed is revived. "ESPN Tennis"
# / "BBC Tennis" occur in the log (1 item each) and previously
# fell through to the Tier 3 default; they are Tier 2 like ESPN /
# BBC. "Tennis365" (147/245 items) is listed explicitly at its
# default Tier 3 (aggregator) so the majority source is not
# silently re-tiered by a future default change. Carayol /
# Cambers are Bluesky beat reporters present in Drip but
# previously omitted; Tier 3 like the other named journalists.
# Both surname and full-name keys are listed because Drip emits
# the short form on Bluesky.
SOURCE_TIERS = {
    "ESPN": (2, 0.8),
    "ESPN Tennis": (2, 0.8),
    "BBC": (2, 0.8),
    "BBC Tennis": (2, 0.8),
    "ATP": (1, 1.0),
    "Tennis.com": (2, 0.8),
    # 2026-11-30, user decision: r/tennis is a single social source,
    # Tier 4 (0.25) per the tier table, not the Tier 3 default.
    "r/tennis": (4, 0.25),
    # Aggregator; Tier 3, the same as the unlisted default, listed
    # explicitly because it is the majority source in the log.
    "Tennis365": (3, 0.5),
    # 2026-11-30, Muse decision (user delegated tiering; nd confirms
    # the selected sources are all reliable): new Drip sources.
    # Established editorial outlets -> Tier 2, same class as ESPN/BBC.
    "Ubitennis": (2, 0.8),
    "Tennis Now": (2, 0.8),
    "Tennis Majors": (2, 0.8),
    "Tennis Abstract": (2, 0.8),
    # Named professional journalists on Bluesky -> Tier 3 (default).
    # Not Tier 4: unlike r/tennis, these are bylined professionals
    # whose reputation depends on accuracy.
    "Michal Samulski": (3, 0.5),
    "Jose Morgado": (3, 0.5),
    "Reem Abulleil": (3, 0.5),
    "Carayol": (3, 0.5),
    "Tumaini Carayol": (3, 0.5),
    "Cambers": (3, 0.5),
    "Simon Cambers": (3, 0.5),
    # Drip x_tennis emits this one blended name for its whole X
    # feed. Tier 3: a blended feed cannot inherit Tier 1 from
    # any single official account inside it.
    "X Tennis": (3, 0.5),
}

# Sources whose items count as clinical / status updates (B2):
# Tier 1/2 editorial reporting. Aggregator / social sources
# (Tennis365, r/tennis, X Tennis) are NOT in this set: their
# items are opinion/commentary unless they carry a clinical tag.
CLINICAL_OR_STATUS_SOURCES = {
    "ATP", "ESPN", "ESPN Tennis", "BBC", "BBC Tennis",
    "Tennis.com", "Ubitennis", "Tennis Now", "Tennis Majors",
    "Tennis Abstract",
}
# Structured tags that mark an item clinical even from a
# non-editorial source (B2). 'comeback' / 'recovery' are NOT in
# this set: they also tag pundit speculation ("returning in 3
# months is optimistic", "urged to avoid an absurd comeback").
CLINICAL_TAGS = {"surgery", "withdrawal"}


def is_clinical_or_status_update(item):
    """B2: True if the item may set severity / direction / clock.

    Editorial (Tier 1/2) reporting, or any item carrying a
    clinical tag. Everything else (Tennis365 / r/tennis pundit
    pieces, fan reaction, player-social-post interpretation) is
    opinion/commentary: kept as evidence, never overwrites a
    dimension. The tag is computed from structured fields only
    (source + tags), never from title/summary text.
    """
    if item.get("source") in CLINICAL_OR_STATUS_SOURCES:
        return True
    tags = {t.lower() for t in item.get("tags", [])}
    return bool(tags & CLINICAL_TAGS)


def outcome_status_of_score(score):
    """B7/B10: outcome status of a Sackmann score string.

    'WO' -- pre-match walkover (score "W/O" / "WO" / "Walkover",
    bare "RET", or empty: 0 points played). 'RET' -- mid-match
    retirement (score contains RET with games played, e.g.
    "6-3 3-1 RET"). 'COMPLETED' -- anything else. Mirrors
    scripts/backtest/features.py parse_score: bare "RET" and
    empty scores count as walkover there too (no games played).
    """
    if score is None:
        return "WO"
    s = str(score).strip()
    if s == "" or s in ("W/O", "WO", "Walkover") or s.upper() == "RET":
        return "WO"
    if "RET" in s.upper():
        return "RET"
    return "COMPLETED"


def load_matches_by_player(atp_db_path, wta_db_path):
    """B7: {player full name: [(tourney_date, outcome_status), ...]}.

    Read-only, from data/tsa.db (atp_matches) and data/wta.db
    (wta_matches). Both winner and loser rows count: a completed
    match counts for both players.
    """
    by_player = {}
    for db_path in (atp_db_path, wta_db_path):
        if not Path(db_path).exists():
            continue
        conn = sqlite3.connect("file:%s?mode=ro" % db_path, uri=True)
        try:
            tables = {r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            table = ("atp_matches" if "atp_matches" in tables
                     else "wta_matches")
            rows = conn.execute(
                "SELECT tourney_date, winner_name, loser_name, score "
                "FROM %s WHERE winner_name IS NOT NULL "
                "AND loser_name IS NOT NULL" % table
            ).fetchall()
        finally:
            conn.close()
        for tourney_date, winner, loser, score in rows:
            status = outcome_status_of_score(score)
            by_player.setdefault(winner, []).append((tourney_date, status))
            by_player.setdefault(loser, []).append((tourney_date, status))
    for matches in by_player.values():
        matches.sort()
    return by_player


# Tournament end dates (decay stays 1.0 until then for withdrawals).
TOURNAMENT_END = {
    "australian open": "2027-01-31T00:00:00Z",
}

# Half-life in hours per event kind. Withdrawal from a named
# tournament uses TOURNAMENT_END instead of a half-life.
# B8 (2026-12-30): the "scare" 24h entry is removed; no
# event_type triggers it, so it was dead code.
HALF_LIFE_HOURS = {
    "injury": 168,        # 7 days
    "withdrawal": 168,    # 7 days; no named tournament -> same as injury
    "coaching_change": 336,  # 14 days
    "form": 48,
    "personal": 48,
    "controversy": 48,  # severe public-opinion event; flag only
    "other": 48,
}

EVENT_GROUP = {
    "injury": "injury",
    "withdrawal": "injury",
    "coaching_change": "coaching",
    "form": "form",
    "personal": "personal",
    "controversy": "controversy",
    "other": "other",
}

# Performance channel gate: does this event kind plausibly move
# on-court performance? "no" forces the final score to 0.
CHANNEL = {
    "injury": ("yes", ""),
    "coaching": ("weak", "教练变动只影响备战，分值本来就小"),
    "form": ("already-in-elo", "状态赞美已在 Elo 里，疑似重复计算"),
    "personal": ("no", "个人事件，无直接表现通道"),
    "controversy": ("no", "严重舆论事件，暂只记录不计分，2027 赛季后定"),
    "other": ("no", "非单打相关事件，单打模型不计"),
}

# --- Route-1 (Carbon, Phase C, 2026-12-30) ---
SCORING_VERSION = "event-route1-20261230"
# Conditional impact M(sev), in logit units (Carbon SS28 row 1).
M_SEV = {1: 0.04, 2: 0.10, 3: 0.18, 4: 0.28, 5: 0.40}
# Two-tier guardrail (logit): per-player clip, match-level clip,
# and the conservative sub-arm clip (+/-5.0pp at a 50% baseline).
L_PLAYER = 0.40
L_MATCH = 0.50
L_SUBARM = 0.20067
K_ROUTE1 = 1.0  # pooled across ATP+WTA in Year 1; not fitted.

# Route-1 channel gate by event group (Carbon SS31 Q2): 1 only
# for physical impairment / layoff return (the injury group:
# injury + withdrawal event types). Form, coaching, personal,
# controversy, other are 0 in the primary arm (C3 zeroes form
# and coaching; the rest were already 0 under v1's "no").
GATE_CHANNEL = {
    "injury": 1,
    "coaching": 0,
    "form": 0,
    "personal": 0,
    "controversy": 0,
    "other": 0,
}

# Per-source q_evidence rubric values (Carbon SS31 Q2).
# 1.00: official notice (ATP/WTA) / first-party quote / video.
#   The log carries no quote/video flag, so only the official
#   sources map to 1.00 here.
# 0.85: independent beat reporter or Tier-2 sports desk.
# 0.60: single aggregator without direct quote.
# 0.25: uncorroborated forum/rumor (also the unlisted default).
SOURCE_Q = {
    "ATP": 1.00,
    "WTA": 1.00,
    "ESPN": 0.85,
    "ESPN Tennis": 0.85,
    "BBC": 0.85,
    "BBC Tennis": 0.85,
    "Tennis.com": 0.85,
    "Ubitennis": 0.85,
    "Tennis Now": 0.85,
    "Tennis Majors": 0.85,
    "Tennis Abstract": 0.85,
    "Michal Samulski": 0.85,
    "Jose Morgado": 0.85,
    "Reem Abulleil": 0.85,
    "Carayol": 0.85,
    "Tumaini Carayol": 0.85,
    "Cambers": 0.85,
    "Simon Cambers": 0.85,
    "Tennis365": 0.60,
    "X Tennis": 0.60,
    "r/tennis": 0.25,
}

# Route-1 half-life buckets in hours (Carbon SS31 Q2):
# scare/illness 48h, minor injury 7d, moderate injury /
# prior RET 21d, surgery / major layoff 60d.
HALF_LIFE_ROUTE1_HOURS = {
    "illness": 48,
    "minor": 168,       # 7 days
    "moderate": 504,    # 21 days
    "surgery": 1440,    # 60 days
}
# Coaching has no Carbon bucket (gate 0 in the primary arm);
# the shadow value reuses the legacy 14-day half-life.
HALF_LIFE_SHADOW_COACHING_HOURS = 336


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def delta_to_pp(delta_logit):
    """Route-1 per-event value in pp at a 50% baseline:
    100 * (sigmoid(delta) - 0.5). delta = -0.20067 -> -5.0pp;
    delta = -0.40 -> -9.9pp."""
    return 100.0 * (sigmoid(delta_logit) - 0.5)


def clip_player_delta(delta_logit):
    """L_player: clip a player's summed delta_e to +/-0.40 logit.
    Enforced when summing a player's open events, at match
    time — NOT per event in this script."""
    return max(-L_PLAYER, min(L_PLAYER, delta_logit))


def clip_match_delta(delta_match):
    """L_match: clip delta_match (A minus B) to +/-0.50 logit.
    Enforced at match time in the match scorer, which is the
    only place a match context exists."""
    return max(-L_MATCH, min(L_MATCH, delta_match))


def clip_subarm_delta(delta_logit):
    """Conservative sub-arm: clip to +/-0.20067 logit (+/-5.0pp).
    The sub-arm uses +/-0.20067 wherever the primary arm uses
    L_player / L_match."""
    return max(-L_SUBARM, min(L_SUBARM, delta_logit))


def q_evidence_of(sources):
    """Route-1 q_evidence for an event from its DISTINCT sources.

    Per-source q_s from the SOURCE_Q rubric; combined by
    noisy-OR q = min(0.85, 1 - prod_s (1 - q_s)), except an
    official source (q_s = 1.00) is never downgraded by the
    combination: any 1.00 source gives q_evidence = 1.00.
    A single source returns its own rubric value unchanged
    (single 0.85 desk -> 0.85; single 0.60 aggregator -> 0.60;
    single 0.25 forum -> 0.25). Two 0.60 aggregators ->
    min(0.85, 1 - 0.4*0.4) = 0.84, i.e. >=2 distinct reports
    uplift toward the 0.85 tier, as the rubric requires.
    """
    qs = [SOURCE_Q.get(s, 0.25) for s in sources]
    if not qs:
        return 0.25
    if max(qs) >= 1.00:
        return 1.00
    combined = 1.0
    for q in qs:
        combined *= (1.0 - q)
    return round(min(0.85, 1.0 - combined), 3)


def gate_entity_of(ev):
    """Route-1 Gate_entity: 1 if the player's surname appears in
    the title or summary of at least one item in the event, else
    0. A pass/fail gate, not a multiplier."""
    player_surname = surname(ev["player"]).lower()
    for i in ev["items"]:
        text = (i.get("title", "") + " " + i.get("summary", "")).lower()
        if player_surname in text:
            return 1
    return 0


def route1_half_life(ev, severity, closure):
    """Route-1 half-life bucket for an injury-group event.

    Returns (hours, label). Surgery tag or the Phase B major
    layoff proxy -> 60d; illness tag -> 48h; severity >= 3 or a
    RET since opening -> 21d; otherwise (sev 1-2) 7d.
    """
    tags = {t.lower() for i in ev["items"] for t in i.get("tags", [])}
    if "surgery" in tags or closure["major_layoff"]:
        return HALF_LIFE_ROUTE1_HOURS["surgery"], "60 天（手术/大停赛）"
    if "illness" in tags:
        return HALF_LIFE_ROUTE1_HOURS["illness"], "48 小时（illness/scare）"
    if severity >= 3 or closure["has_ret"]:
        return HALF_LIFE_ROUTE1_HOURS["moderate"], "21 天（中度伤/既往 RET）"
    return HALF_LIFE_ROUTE1_HOURS["minor"], "7 天（轻伤）"



def parse_time(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def body_part_of(item):
    """B6: body part from the item's structured tags ONLY.

    The old regex scan of title/summary is removed: it created
    a back-injury event from "hit back" and split one knee
    injury into several events. Tags are assigned by the
    classifier; if no body-part tag is present, the part is
    None (B3 merges such follow-ups into the player's most
    recent open injury event).
    """
    tags = {t.lower() for t in item.get("tags", [])}
    for part in BODY_PARTS:
        if part in tags:
            return part
    return None


def topic_of(item):
    tags = [t for t in item.get("tags", []) if t not in ("injury", "withdrawal", "form", "personal", "other")]
    names = [p.lower() for p in item.get("players", [])]
    surnames = [surname(p).lower() for p in item.get("players", [])]
    for t in tags:
        low = t.lower()
        if low in names or low in surnames or low in BODY_PARTS:
            continue
        return t
    return None


# Withdrawal phrases that must directly precede the tournament
# name for the tournament-end freeze (B5). The tournament must
# be the event withdrawn FROM: "withdraws from the Australian
# Open" freezes; "withdraws from [an exhibition], aims to play
# [the] Australian Open" and "pulls out of Brisbane to protect
# his Australian Open [campaign]" do not -- the withdrawn event
# there is the exhibition / Brisbane, not the Open.
_WITHDRAWAL_PHRASES = (
    r"withdraw\w*\s+from",
    r"pull\w*\s+out\s+of",
    r"sit\w*\s+out",
    r"opt\w*\s+to\s+sit\s+out",
    r"rule\w*\s+\w+\s+out\s+of",
    r"out\s+of",
    r"miss\w*",
    r"won't\s+make",
    r"not\s+play\w*",
)


def withdrawal_tournament_of(item):
    """B5: tournament name iff this withdrawal item withdraws
    FROM that tournament. Returns None otherwise (including
    when the item merely mentions the tournament, or withdraws
    from a different event while naming the tournament as the
    thing being protected or aimed at). Only withdrawal items
    are considered; a non-withdrawal item never freezes."""
    if item.get("event_type") != "withdrawal":
        return None
    text = " ".join([item.get("title", ""), item.get("summary", "")]).lower()
    for name in TOURNAMENT_END:
        for phrase in _WITHDRAWAL_PHRASES:
            if re.search(phrase + r"\s+(?:the\s+)?" + re.escape(name), text):
                return name
    return None


def surname(name):
    return name.strip().split()[-1]


def load_player_names(db_path, table):
    """Full names ('First Last') in a player table. Read-only."""
    conn = sqlite3.connect("file:%s?mode=ro" % db_path, uri=True)
    try:
        rows = conn.execute(
            "SELECT first_name || ' ' || last_name FROM %s "
            "WHERE first_name IS NOT NULL AND last_name IS NOT NULL" % table
        ).fetchall()
    finally:
        conn.close()
    return {r[0] for r in rows}


def tour_of(players, atp_names, wta_names):
    """Tour of an event from its players, in priority order.

    The first player resolving to exactly one tour decides; a
    name present in both tables decides nothing (ambiguous);
    when no player resolves, the event is 'unknown' and the
    /news page shows it under both tours."""
    if atp_names is None or wta_names is None:
        return "unknown"
    for p in players:
        in_atp = p in atp_names
        in_wta = p in wta_names
        if in_atp and not in_wta:
            return "atp"
        if in_wta and not in_atp:
            return "wta"
    return "unknown"


def relevance_of(item):
    title = item.get("title", "")
    summary = item.get("summary", "")
    for p in item.get("players", []):
        if surname(p).lower() in title.lower():
            return 1.0
    for p in item.get("players", []):
        if surname(p).lower() in summary.lower():
            return 0.6
    return 0.2


def _played_completed_between(player, last_dt, cur_dt, matches_by_player):
    """B7 (clustering): True if the player completed a non-RET
    match after the event's last item and on/before the new item.
    A completed match in between splits the event: the new item
    starts a NEW event. RET and walkover matches do not split
    (RET keeps the event open; a walkover is 0 points played).
    Only injury-group events split on matches played."""
    if not matches_by_player:
        return False
    last_date = last_dt.date().isoformat()
    cur_date = cur_dt.date().isoformat()
    for match_date, status in matches_by_player.get(player, []):
        if last_date < match_date <= cur_date and status == "COMPLETED":
            return True
    return False


def cluster_items(items, matches_by_player=None):
    """Group sorted items into events. Returns a list of events,
    each a dict with an 'items' list in published order.

    B9: an item is clustered under EVERY player it names, not
    just players[0]; a multi-player item joins (or starts) one
    event per named player. B3: an injury follow-up with no body
    part (part None) merges into the player's most recent open
    injury event within 90 days, unless the item names a
    different explicit body part (then only an event with that
    part matches). Candidates are searched most-recent-first so
    a None-part follow-up lands on the newest open event.
    """
    events = []
    for item in sorted(items, key=lambda i: i["published_at"]):
        group = EVENT_GROUP[item["event_type"]]
        part = body_part_of(item) if group == "injury" else None
        topic = topic_of(item) if group == "personal" else None
        for player in item["players"]:
            placed = False
            for ev in reversed(events):
                if ev["group"] != group:
                    continue
                if ev["player"] != player:
                    continue
                if group == "injury" and part is not None and ev.get("body_part") != part:
                    continue
                if group == "personal" and ev.get("topic") != topic:
                    continue
                last = parse_time(ev["items"][-1]["published_at"])
                cur = parse_time(item["published_at"])
                if (cur - last).total_seconds() > 90 * 86400:
                    continue
                if group == "injury" and _played_completed_between(
                        player, last, cur, matches_by_player):
                    continue
                ev["items"].append(item)
                placed = True
                break
            if not placed:
                events.append({
                    "group": group,
                    "player": player,
                    "body_part": part,
                    "topic": topic,
                    "items": [item],
                })
    return events


def _match_closure(ev, matches_by_player):
    """B7: match-closure state for an injury-group event.

    Counts the player's completed non-RET matches since the
    event opened (first item's date). Returns n_completed,
    whether a mid-match RET happened since opening (and its
    latest date), the major-layoff flag, the clean multiplier
    m_clean, and whether the event auto-closes.

    Decided schedule (Carbon + Sonnet tail): m_clean =
    0.5 ** n_completed; auto-close after 3 completed non-RET
    matches. A mid-match RET keeps the event open: the
    recovery clock restarts at the RET, so only matches
    completed AFTER the latest RET count toward closure, and
    severity floors at >= 4. Surgery / major layoff (>240d)
    uses the extended tail: multiplier 0.25 for matches 7-12,
    closing after 12. The log carries no layoff-duration
    field, so "major layoff" is proxied by a surgery tag or a
    severity-5 genuine Slam withdrawal (B5 rule); that proxy
    is an open question, not a measured duration.

    Only injury-group events close on matches played. A
    walkover (0 points played) is neither a completed match
    nor a RET.
    """
    base = {"n_completed": 0, "has_ret": False, "ret_date": None,
            "major_layoff": False, "multiplier": 1.0,
            "closed": False, "close_reason": ""}
    if ev["group"] != "injury":
        return base
    player = ev["player"]
    open_date = parse_time(ev["items"][0]["published_at"]).date().isoformat()
    n_completed = 0
    has_ret = False
    ret_date = None
    for match_date, status in (matches_by_player or {}).get(player, []):
        if match_date < open_date:
            continue
        if status == "COMPLETED":
            n_completed += 1
        elif status == "RET":
            has_ret = True
            if ret_date is None or match_date > ret_date:
                ret_date = match_date
    tags = {t.lower() for i in ev["items"] for t in i.get("tags", [])}
    major_layoff = ("surgery" in tags or any(
        i.get("event_type") == "withdrawal" and i.get("severity") == 5
        and withdrawal_tournament_of(i) is not None
        for i in ev["items"]))
    if has_ret:
        # Only matches completed after the latest RET count as
        # clean evidence; the RET itself restarts the clock.
        n_after_ret = sum(
            1 for match_date, status in
            (matches_by_player or {}).get(player, [])
            if status == "COMPLETED" and ret_date is not None
            and match_date > ret_date)
        n_effective = n_after_ret
    else:
        n_effective = n_completed
    if major_layoff:
        if n_effective >= 13:
            closed, mult = True, 0.0
            reason = "closed: 13+ completed matches after a major layoff"
        elif n_effective >= 7:
            closed, mult = False, 0.25
            reason = ""
        else:
            closed, mult = False, 0.5 ** n_effective
            reason = ""
    else:
        if n_effective >= 3:
            closed, mult = True, 0.0
            reason = "closed: 3 completed matches since opening"
        else:
            closed, mult = False, 0.5 ** n_effective
            reason = ""
    base.update({"n_completed": n_completed, "has_ret": has_ret,
                 "ret_date": ret_date, "major_layoff": major_layoff,
                 "multiplier": mult, "closed": closed,
                 "close_reason": reason})
    return base


def score_event(ev, now, atp_names=None, wta_names=None, matches_by_player=None):
    items = ev["items"]
    # B2: only substantive (clinical / status-update) items drive
    # severity, direction, and the decay clock. Opinion /
    # commentary items are evidence only; they never overwrite a
    # dimension. If an event has no substantive item at all
    # (e.g. all-Tennis365), fall back to all items so the event
    # still scores, and say so in the output.
    substantive = [i for i in items if is_clinical_or_status_update(i)]
    driving = substantive if substantive else items
    latest_sub = driving[-1]
    sources = sorted({i["source"] for i in items})
    tiers = [SOURCE_TIERS.get(s, (3, 0.5)) for s in sources]
    tier_value = max(v for _, v in tiers)
    tier_label = "Tier %d" % min(t for t, _ in tiers)
    corroborated = len(sources) >= 2 or any(t == 1 for t, _ in tiers)
    credibility = tier_value * (1.0 if corroborated else 0.5)

    directions = {i["direction"] for i in items}
    contested = len(directions) > 1

    # B5: the tournament-end freeze applies ONLY to a genuine
    # absence/withdrawal event: an injury-group event with a
    # withdrawal item that withdraws FROM the tournament.
    # Any other mention of the tournament name does not freeze.
    tourney = None
    if ev["group"] == "injury":
        for i in items:
            tourney = withdrawal_tournament_of(i) or tourney

    # B7: match closure (injury group only).
    closure = _match_closure(ev, matches_by_player)

    # B2: severity is the MAX over substantive items, so a severe
    # clinical fact (surgery sev 4, AO withdrawal sev 5) is not
    # overwritten by a later mild follow-up.
    severity = max(i["severity"] for i in driving)
    direction = latest_sub["direction"]
    if closure["has_ret"]:
        # B7: a mid-match RET floors severity at >= 4.
        severity = max(severity, 4)

    # B4: the decay clock runs from the last SUBSTANTIVE update.
    # A republication does not refresh it. A mid-match RET
    # refreshes it to the RET date (B7).
    last_sub_dt = parse_time(latest_sub["published_at"])
    last_update_dt = last_sub_dt
    if closure["has_ret"] and closure["ret_date"]:
        ret_dt = parse_time(closure["ret_date"] + "T00:00:00Z")
        if ret_dt > last_update_dt:
            last_update_dt = ret_dt

    # Legacy v1 time decay (feeds raw_score_pp ONLY, for audit):
    # old HALF_LIFE_HOURS, tournament freeze unchanged, so
    # raw_score_pp stays exactly the v1 number.
    if tourney:
        end = parse_time(TOURNAMENT_END[tourney])
        decay_v1 = 1.0 if now < end else 0.0
    else:
        hl_v1 = HALF_LIFE_HOURS.get(latest_sub["event_type"], 48)
        age_hours = (now - last_update_dt).total_seconds() / 3600
        decay_v1 = 0.5 ** (age_hours / hl_v1)

    # Route-1 persistence time factor. Tournament freeze (B5)
    # preserved: no decay until the tournament ends, 0 after.
    # Injury group uses the Carbon half-life buckets; coaching
    # uses the legacy 14d half-life for its shadow value only
    # (primary gate is 0); other groups keep the legacy value
    # (moot: gate 0).
    if tourney:
        end = parse_time(TOURNAMENT_END[tourney])
        half_life_label = "到 %s 结束前不衰减" % tourney
        decay = 1.0 if now < end else 0.0
        half_life_hours = None
    elif ev["group"] == "injury":
        half_life_hours, half_life_label = route1_half_life(
            ev, severity, closure)
        decay = 0.5 ** (age_hours / half_life_hours)
    elif ev["group"] == "coaching":
        half_life_hours = HALF_LIFE_SHADOW_COACHING_HOURS
        half_life_label = "336 小时（教练影子列沿用旧 14 天）"
        decay = 0.5 ** (age_hours / half_life_hours)
    else:
        half_life_hours = HALF_LIFE_HOURS.get(latest_sub["event_type"], 48)
        half_life_label = "%d 小时" % half_life_hours
        decay = 0.5 ** (age_hours / half_life_hours)

    relevance = max(relevance_of(i) for i in items)
    novelty = 1.0
    # Legacy v1 intermediate (audit only; no longer feeds final).
    raw = (direction * (severity / 5.0) * credibility * relevance
           * novelty * decay_v1 * closure["multiplier"])

    channel, channel_reason = CHANNEL[ev["group"]]
    gate_notes = [channel_reason] if channel_reason else []

    # --- Route-1 (Phase C): delta_e = d * Gate_entity *
    # Gate_channel * M(sev) * q_evidence * G, with G = decay *
    # m_clean (Phase B closure multiplier). final_score_pp =
    # 100 * (sigmoid(delta_e) - 0.5) from the UNCLIPPED per-event
    # delta_e; L_player / L_match clips apply at aggregation /
    # match time, not here.
    gate_entity = gate_entity_of(ev)
    gate_channel = GATE_CHANNEL[ev["group"]]
    m_sev = M_SEV[severity]
    q_evidence = q_evidence_of(sources)
    persistence_G = decay * closure["multiplier"]
    delta_e = (direction * gate_entity * gate_channel * m_sev
               * q_evidence * persistence_G)
    # B1 (preserved): an injury/withdrawal event never scores
    # positive. Recovery news pulls toward 0, never flips it.
    b1_clamped = False
    if ev["group"] == "injury" and delta_e > 0:
        delta_e = 0.0
        b1_clamped = True
        gate_notes.append("恢复性消息不翻正：伤病事件最终分封顶为 0 (B1)")
    delta_subarm = clip_subarm_delta(delta_e)
    if closure["closed"]:
        # m_clean is already 0.0, so delta_e is 0; record why.
        gate_notes.append(closure["close_reason"])
    if gate_channel == 0 and ev["group"] in ("form", "coaching"):
        gate_notes.append("Route-1 主臂 gate_channel=0，最终分 0.00pp (C3)")
    final_pp = delta_to_pp(delta_e)
    final_pp_subarm = delta_to_pp(delta_subarm)

    # C3 shadow: weak coaching ONLY, never form. The shadow
    # delta is what the event would score with the channel gate
    # forced to 1 (same M, q, G). No B1 clamp: B1 covers
    # injury/withdrawal only.
    shadow_delta = None
    shadow_pp = None
    if ev["group"] == "coaching":
        shadow_delta = (direction * gate_entity * m_sev
                        * q_evidence * persistence_G)
        shadow_pp = delta_to_pp(shadow_delta)
    if not substantive:
        gate_notes.append("无实质性条目：以全部条目计分 (B2 回退)")

    # Per-item change notes, for the review page.
    seen_sources = set()
    prev_severity = None
    prev_direction = None
    item_notes = []
    for idx, i in enumerate(items):
        notes = []
        if not is_clinical_or_status_update(i):
            # B2: opinion/commentary never overwrites a dimension.
            notes.append("观点/评论：不改严重度/方向/时钟 (B2)")
        if idx == 0:
            notes.append("事件建立")
        else:
            if i["severity"] != prev_severity:
                notes.append("严重度 %d → %d" % (prev_severity, i["severity"]))
            if i["direction"] != prev_direction:
                notes.append("方向翻转（%+d → %+d）" % (prev_direction, i["direction"]))
            if i["source"] not in seen_sources:
                notes.append("新增来源 %s，印证成立" % i["source"])
            if not notes:
                notes.append("转载，无维度变化，时钟不刷新")
        seen_sources.add(i["source"])
        prev_severity = i["severity"]
        prev_direction = i["direction"]
        item_notes.append(notes)

    severity_history = []
    for i in items:
        if not severity_history or severity_history[-1] != i["severity"]:
            severity_history.append(i["severity"])

    return {
        "event_id": "%s-%s-%s" % (
            surname(ev["player"]).lower(),
            ev["group"],
            items[0]["published_at"][:10],
        ),
        "player": ev["player"],
        "players": sorted({p for i in items for p in i["players"]}),
        "tour": tour_of(
            [ev["player"]] + sorted(
                {p for i in items for p in i["players"]} - {ev["player"]}
            ),
            atp_names,
            wta_names,
        ),
        "group": ev["group"],
        "event_type": latest_sub["event_type"],
        "body_part": ev.get("body_part"),
        "topic": ev.get("topic"),
        "tournament": tourney,
        "status": "closed" if closure["closed"] else "open",
        "direction": direction,
        "contested": contested,
        "severity": severity,
        "severity_history": severity_history,
        "credibility": round(credibility, 2),
        "credibility_detail": "%s %s，%s" % (
            tier_label,
            " + ".join(sources),
            "已印证" if corroborated else "未印证（×0.5）",
        ),
        "relevance": relevance,
        "novelty": novelty,
        "half_life": half_life_label,
        "half_life_hours": half_life_hours,
        "last_update": last_update_dt.isoformat().replace("+00:00", "Z"),
        "last_substantive_update_at": latest_sub["published_at"],
        "decay_now": round(decay, 3),
        "raw_score_pp": round(raw * 5, 2),
        "final_score_pp": round(final_pp, 2),
        # Route-1 (Phase C) audit fields. delta_logit is the
        # event's own UNCLIPPED per-event logit contribution;
        # L_player (+/-0.40, per-player sum) and L_match
        # (+/-0.50, A-B) clip at aggregation / match time, not
        # here. delta_logit_subarm is the +/-0.20067-clipped
        # counterpart (+/-5.0pp sub-arm).
        "delta_logit": round(delta_e, 4),
        "delta_logit_subarm": round(delta_subarm, 4),
        "final_score_pp_subarm": round(final_pp_subarm, 2),
        "q_evidence": q_evidence,
        "q_evidence_detail": "%s → q=%.2f" % (
            " + ".join("%s %.2f" % (s, SOURCE_Q.get(s, 0.25))
                       for s in sources),
            q_evidence,
        ),
        "gate_entity": gate_entity,
        "gate_channel": gate_channel,
        "M_sev": m_sev,
        "persistence_G": round(persistence_G, 4),
        # C3 shadow: weak coaching only (None otherwise, and
        # NEVER for form events).
        "delta_logit_shadow_coaching": (
            round(shadow_delta, 4) if shadow_delta is not None else None),
        "final_score_pp_shadow_coaching": (
            round(shadow_pp, 2) if shadow_pp is not None else None),
        "performance_channel": channel,
        "gate_note": "；".join(gate_notes),
        "b1_clamped_to_zero": b1_clamped,
        "matches_completed_since_open": closure["n_completed"],
        "matches_clean_multiplier": closure["multiplier"],
        "major_layoff": closure["major_layoff"],
        "has_retirement_since_open": closure["has_ret"],
        "retirement_date": closure["ret_date"],
        "closure_reason": closure["close_reason"],
        "player_health_state": None,
        "items": [
            {
                "title": i["title"],
                "summary": i["summary"],
                "source": i["source"],
                "url": i["url"],
                "published_at": i["published_at"],
                "event_type": i["event_type"],
                "direction": i["direction"],
                "severity": i["severity"],
                "is_clinical_or_status_update": is_clinical_or_status_update(i),
                "notes": item_notes[k],
            }
            for k, i in enumerate(items)
        ],
    }


def main():
    log_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LOG
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUT
    log = json.loads(log_path.read_text())
    now = datetime.now(timezone.utc)
    # B7: match data for closure + the clustering split. Read-only.
    matches_by_player = load_matches_by_player(ATP_DB, WTA_DB)
    events = cluster_items(log["items"], matches_by_player)
    atp_names = load_player_names(ATP_DB, "atp_players")
    wta_names = load_player_names(WTA_DB, "wta_players")
    scored = [score_event(ev, now, atp_names, wta_names, matches_by_player)
              for ev in events]
    scored.sort(key=lambda e: e["last_update"], reverse=True)
    # Route-1 per-player sums (open events only; closed events
    # contribute delta 0 anyway) with the L_player clip applied,
    # for audit and for the match scorer to consume. The
    # L_match clip (+/-0.50 on A-B) needs a match context and is
    # enforced downstream in the match scorer, not here.
    player_deltas = {}
    for e in scored:
        if e["status"] != "open":
            continue
        p = player_deltas.setdefault(e["player"], {
            "delta_logit_sum": 0.0, "delta_logit_subarm_sum": 0.0})
        p["delta_logit_sum"] += e["delta_logit"]
        p["delta_logit_subarm_sum"] += e["delta_logit_subarm"]
    for p in player_deltas.values():
        p["delta_logit_sum"] = round(p["delta_logit_sum"], 4)
        p["delta_logit_clipped"] = round(
            clip_player_delta(p["delta_logit_sum"]), 4)
        p["delta_logit_subarm_sum"] = round(p["delta_logit_subarm_sum"], 4)
        p["delta_logit_subarm_clipped"] = round(
            clip_subarm_delta(p["delta_logit_subarm_sum"]), 4)
    out = {
        "generated_at": now.isoformat(),
        "source_log": str(log_path),
        "source_items": len(log["items"]),
        "event_count": len(scored),
        # Phase C (2026-12-30): route-1 formula (Carbon, decided).
        # The v1 formula is retired as the primary scoring; its
        # intermediates survive only as audit fields
        # (credibility / relevance / raw_score_pp).
        "scoring_version": SCORING_VERSION,
        "fix_date": "2026-12-30",
        # Fixes embodied in THIS script's run. B10 (Elo / locked
        # test / paper-trading walkover handling) and B12 (review
        # doc L_max note) live in other files; see the Phase B
        # report for their evidence. C1 = route-1 formula,
        # C3 = form/coaching forced to 0.00pp in the primary arm.
        "fixes_applied": ["B1", "B2", "B3", "B4", "B5", "B6", "B7",
                          "B8", "B9", "B11", "C1", "C3"],
        "route1": {
            "formula": ("delta_e = d * Gate_entity * Gate_channel * "
                        "M(sev) * q_evidence * G; "
                        "final_score_pp = 100*(sigmoid(delta_e)-0.5)"),
            "k": K_ROUTE1,
            "M_sev": M_SEV,
            "L_player_logit": L_PLAYER,
            "L_match_logit": L_MATCH,
            "L_subarm_logit": L_SUBARM,
            "clips_enforced": (
                "L_player (+/-0.40) on the per-player open-event "
                "sum, reported in player_deltas; L_match (+/-0.50) "
                "on delta_match (A-B) at match time in the match "
                "scorer; sub-arm clips are +/-0.20067 throughout. "
                "Per-event delta_logit is UNCLIPPED."),
        },
        "player_deltas": player_deltas,
        "rules_note": (
            "事件是计分单位，条目是证据。时钟只在实质性进展时刷新，"
            "转载/观点评论不刷新（B2/B4）。伤病事件最终分 <= 0 (B1)。"
            "退赛冻结只适用于真正从该站退赛的事件 (B5)。"
            "伤病事件按已打完的比赛闭合：m_clean=0.5^n，3 场后关闭；"
            "中途退赛保持开放、严重度 >= 4；大手术/长期缺阵用 0.25 尾部 (B7)。"
            "表现通道为 no 的事件最终分为 0，原因见 gate_note。"
            "主打分是路线 1（Carbon，2026-12-30）：delta_e = 方向 × 实体门 × "
            "通道门 × M(严重度) × q_evidence × G，final = "
            "100×(sigmoid(delta_e)−0.5)；单人求和封顶 ±0.40 logit、"
            "整场封顶 ±0.50 logit，保守子臂 ±0.20067 logit（±5.0pp）。"
            "form/coaching 在主臂里强制 0.00pp（C3，gate_channel=0）；"
            "教练另记影子列 final_score_pp_shadow_coaching，form 没有影子列。"
            "v1 中间量（credibility/relevance/raw_score_pp）只作审计保留。"
        ),
        "events": scored,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("events=%d items=%d -> %s" % (len(scored), len(log["items"]), out_path))
    for e in scored:
        print("  %s | %s | %s | %s | %s | dir %+d sev %d M %.2f q %.2f G %.3f dlogit %+.4f sub %+.4f final %+.2fpp subarm %+.2fpp | %d items | n_completed=%d m=%.3f" % (
            e["event_id"], e["player"], e["tour"], e["group"], e["status"],
            e["direction"],
            e["severity"], e["M_sev"], e["q_evidence"],
            e["persistence_G"], e["delta_logit"], e["delta_logit_subarm"],
            e["final_score_pp"], e["final_score_pp_subarm"],
            len(e["items"]),
            e["matches_completed_since_open"],
            e["matches_clean_multiplier"]))
    closed = [e for e in scored if e["status"] == "closed"]
    print("closed by match closure (B7): %d" % len(closed))
    for e in closed:
        print("  closed: %s | %s" % (e["event_id"], e["closure_reason"]))
    unknown = [e for e in scored if e["tour"] == "unknown"]
    print("tour: atp=%d wta=%d unknown=%d" % (
        sum(1 for e in scored if e["tour"] == "atp"),
        sum(1 for e in scored if e["tour"] == "wta"),
        len(unknown)))
    for e in unknown:
        print("  unknown: %s | %s" % (e["event_id"], ", ".join(e["players"])))


if __name__ == "__main__":
    main()
