"""WTA 21-column logreg scorer, QUAL-MERGED Elo + chall_elo_diff
variant (TSA Phase D, D4 combo).

Adopted model: Au adopted D4 on BOTH tours Dec 31 2026 ~11:57 EST.
This module wires the adopted WTA model -- the locked 21-col set
= qual-merged 20-col (run 5, scripts/backtest/outputs/
qualmerge_locked_test_wta.json) + chall_elo_diff, refit on the
full-rebuild qual-merged train rows (2016-2022, 16,016 rows) with
the FRESH current-feed chall walk as the 21st column
(scripts/backtest/outputs/d4combo_locked_test_wta.json,
refit.candidate_coef; locked-test Brier 0.211451 frozen /
0.211624 supplementary / 0.211036 validation).

The FROZEN-Elo scorer is untouched in wta_twenty_col.py and stays
available: `wta_twenty_col.build_state` / `WtaTwentyColState` is
the old path (Phase 2 regression check V4). This module is the new
path, with the SAME interface shape so local_scorer.py can call it
the same way: `build_state(conn, weekly=None, data_dir=None)` and
`state.probability(a_id, b_id, surface, date, tourney_id=None,
weekly_date=None)` / `probability_with_features(...)`.

What changes vs the frozen scorer (exactly three things, mirroring
scripts/backtest/run_d4combo_locked_test_wta.py):
(1) QUAL-MERGE: the MAIN EloState also updates on tour-qualifying
    matches -- levels G/P/PM/I, rounds Q1-Q4 -- from the WTA qual
    CSVs (wta_matches_qual_itf_*.csv). Qual rows are interleaved
    chronologically with the DB main-draw matches: before the
    features of each main match are read, every tour-qual match
    whose sort key (date, tourney_id, 0, round_rank, match_num) is
    strictly less than the main match's sort key
    (date, tourney_id, 1, match_num) is fed to the main Elo with
    the SAME call the main walk uses (elo.update(w, l, surface) --
    walkovers ARE fed, the frozen quirk; same-player rows are
    skipped). Qual rounds sort BEFORE main-draw rounds within a
    tournament week (round_rank Q1=1, Q2=2, Q3=3, Q4=4). NO other
    walk-forward state ever sees a tour-qual match, so every
    non-Elo column is bit-identical to the frozen rows and only
    the Elo-derived columns move (elo_diff itself, the Elo
    interactions, the serve residuals against overall Elo, the form
    residuals against the Elo-implied probability) + p_base.
(2) CHALL: a ChallEloState walks the SUB-TOUR feed (Challenger +
    ITF only -- every qual-CSV row that is NOT tour-qual, i.e.
    tour qual G/P/PM/I Q1-Q4 EXCLUDED, because tour qual is in
    the main Elo now) interleaved the same way, contributing
    chall_elo_diff as the 21st column. The sub-tour pointer
    advances while chall_qual_sort_key (date, tourney_id, 0,
    match_num) is strictly less than the main match's sort key;
    update_match skips walkovers and same-player rows (the D4
    rule, mirroring scripts/backtest/features.py ChallEloState).
    The 20-col walk did NOT maintain a ChallEloState at all --
    chall_elo_diff was not in the adopted 20-col set.
(3) COEFFICIENTS + SCALER: the refit coefficients from the
    d4combo JSON (candidate_coef) and the Standardizer fit on the
    qual-merged train rows (2016-2022, 16,016 rows) with the
    fresh chall walk as the 21st column. The scaler's first 20
    entries reproduce the QM scaler bit-for-bit (max |diff| 0.0);
    the 21st entry is the chall column's train mean 10.744453035327876
    / population std 117.61238900508653. The refit moves elo_diff
    0.744774 -> 0.699554 and chall_elo_diff enters at +0.110258.

ChallEloState is REDEFINED to Challenger + ITF only (the sub-tour
feed): `load_qual_feeds()` splits the qual CSVs into (tour_qual,
sub_tour) as a verified partition, and the challenger arm reads
only the sub-tour rows.

Data notes:
- Main-draw matches: data/wta.db via wta_twenty_col.load_history
  (same rows/order as the backtest builder).
- Tour qual: data/raw/tennis_wta/wta_matches_qual_itf_*.csv
  (60 files). The d4combo reference run fed 642,818 rows
  (tour-qual 35,185, sub-tour 607,633). The live files were
  REWRITTEN Dec 31 2026 16:08 UTC by the feed-fix agent
  (dedupe fix + VB backfill + player-map resolutions): 642,818
  rows on current disk, unchanged since the d4combo run. The
  tour-qual COUNT is still 35,185, but the CONTENT moved in 30
  rows vs run 5 -- 28 player-ID remap slots (10 minted/resolved
  IDs, incl. the 8 corrections of 13:19 UTC) plus 1 score/winner
  correction (US Open Q3 match 101). The module reads the
  CURRENT feed by design (live scoring must track the fixed
  feed); the run-1 verification below replays the reconstructed
  locked-test feed (see Verification) and the run-2 numbers
  quantify the drift.
  fed qual to 2026-12-31; this module loads every row on disk by
  default (identical on the current disk: 0 rows after 2026-12-31)
  and takes an optional end_date for a point-in-time replay.
- Weekly rankings: same glob as the frozen module
  (wta_rankings_*.csv, ending 2026-06-08 on this machine).
- K=32, surface-blend prior 100, calibration a=0.8/b=0.0 -- the
  same EloState defaults as the frozen walk.

Verification (d4combo reference rows, 62,979 rows, via the
sandbox-extracted /tmp/d4combo_wta_rows_extract.json -- the
d4combo_wta_rows.pkl itself is loaded ONLY inside
/opt/hatch/bin/run-sandboxed, never in an ordinary shell).
RUN 1 -- locked-test feed (tour-qual reconstructed: the 13:09 UTC
pre-second-fix VB file + the 10 player-ID remaps that were in
run 5's feed -- the 8 corrections of 13:19 UTC plus 900005 ->
215946 and 260416 -> 214839 -- applied in memory; sub-tour =
CURRENT feed, because the d4combo candidate's 21st column is the
FRESH current-feed walk per the coordinator's ruling, option a):
V0 max |feature diff| = 0.0, 0 rows off by >1e-9 (all 21 cols);
V1 frozen 0.211451 (n=3,675, diff 0.0), supplementary 0.211624
(n=4,961, diff 0.0), validation 0.211036 (n=5,089, diff 0.0);
test prob list vs JSON candidate_p_winner max |diff| 2.2e-16,
0 rows off; Sabalenka-Swiatek replay (2025-520/225, RG SF Clay)
0.4523848135939824 vs JSON 0.45238481359398236 (diff +5.6e-17);
chall counters fed 602,173 / unfed 1,719 / walkovers 3,730 /
same-player 11 / players 27,948 -- exactly the JSON
chall_scope.walk_counters; Elo Sabalenka 2124.9149 / Swiatek
2108.0059 (diff 0.0). ALL GATES PASSED -- the module is a
bit-exact port of the d4combo walk. RUN 2 -- current live feed
(post-16:08 UTC rewrite; feed on disk UNCHANGED since the
d4combo run: 642,818 rows, tour 35,185 / sub 607,633): V0 max
|diff| 32.0 (elo_diff, 2026-560 match 58), 258 rows off, all
Elo-derived columns only (elo_diff, elo_x_rdshrink,
age_x_close, elo_x_highrd); chall_elo_diff 0 rows off; V1
frozen 0.211451 (diff 0.0), supplementary 0.211629
(diff +4.94e-06), validation 0.211036 (diff 0.0); Elo
Sabalenka 2124.9150 (+0.0001), Swiatek 2108.0059 (+0.0000).
The drift is the feed (the 30 tour-qual player-ID remaps of
the second fix), not the module. Do NOT re-baseline by
re-running the locked test; the adopted model is defined by the
locked test on its feed. Live check Dec 31 2026:
P(Sabalenka beats Swiatek, Hard, 2026-12-31) = 0.4697843577782108
via build_state + probability (20-col base on the same features
0.472186). See /tmp/verify_d4_wta.py (run 1 = locked-test feed,
run 2 = current live feed).
"""

import csv
import datetime as _dt
import glob
import math
import os
from pathlib import Path

from wta_twenty_col import (  # noqa: E402
    ADOPTED_COLUMNS,
    EloState,
    GlickoState,
    WeeklyRankings,
    WtaTwentyColState,
    _default_weekly_glob,
    _is_scored,
    _sigmoid,
    approx_match_date,
    load_history,
    parse_score,
)

MODEL_VERSION = (
    "21-col logreg, QUAL-MERGED Elo + chall_elo_diff "
    "(d4combo_locked_test_wta.json candidate refit), "
    "C=1.0 l1=0.0, no intercept"
)
MODEL_SOURCE = (
    "scripts/backtest/outputs/d4combo_locked_test_wta.json refit"
)

# Full refit coefficient set, read from the run 5 JSON
# (refit.candidate_coef, in candidate_columns order = ADOPTED_COLUMNS).
# elo_diff coef +0.744774 (locked frozen -0.171446, sign flips).
QM_COEF = [0.7447735533341855, -0.07591442096157927, -0.01697350161460216, 0.11281528730061777, -0.0520193229759629, -0.049968996082366886, -0.055052952466088254, -0.1987654924093391, -0.126540026365925, 0.058751805383229064, -0.04650222611752391, 0.009082260343103502, -0.14093598954959233, 0.1842869430785482, -0.03128333921169509, -0.017301386527996235, 0.22902368402436826, 0.14360188183758138, 0.004780880178834801, -0.00844882424940339]
# Standardizer fit on the qual-merged train rows (2016-2022,
# 16,016 rows) from qualmerge_wta_rows.pkl -- the same fit the run 5
# refit used (Standardizer: mean / population std, zero scale -> 1).
# Cross-checked Dec 31 2026: an independent sklearn refit on these
# rows reproduces the JSON coefficients exactly (max |diff| 0.0).
QM_SCALER_MEAN = [25.42188641211318, -0.5120504495504495, 1.0939685314685315, 2.5658716283716285, 1.620392331912813, 35.700534684811466, -15.092061506906301, 18.501334794574067, 4.2095968713011835, 2.7898603041976577, 4.268185955044271, 0.005847560240746033, 0.20103271119535782, 0.16658324237883196, 0.00924075924075924, 0.0010614385614385615, 7.249128946911616, 6.029330492318262, -0.2584290709290709, 24.28183823565525]
QM_SCALER_SCALE = [161.52874372724136, 17.598789368993483, 32.81341194666332, 49.023508159221606, 54.63516171829812, 149.65321424755368, 57.17024586396147, 126.67391341985656, 3.9857932063639567, 2.9049358518574895, 188.30786327235043, 0.12728203087738257, 1.4332357850405548, 1.1428490426780697, 0.3583449621037776, 0.42735084354433, 73.52447598092427, 59.638869146247444, 11.246664957090923, 120.16914103809066]

# D4-COMBO 21-col adopted set (Au adopted D4 on both tours Dec 31
# 2026 ~11:57 EST): qual-merged 20-col + chall_elo_diff, refit on
# the full-rebuild qual-merged train rows (2016-2022, 16,016 rows)
# with the FRESH current-feed chall walk as the 21st column
# (scripts/backtest/outputs/d4combo_locked_test_wta.json,
# refit.candidate_coef, candidate_columns order). The QM 20-coef /
# 20-col scaler above are UNCHANGED (the 20-col base); the 21-col
# refit re-fits all 21 coefficients, so elo_diff moves 0.744774 ->
# 0.699554 and chall_elo_diff enters at +0.110258.
ADOPTED_COLUMNS_21 = ADOPTED_COLUMNS + ["chall_elo_diff"]
D4_COEF = [0.6995544277480881, -0.07306141500430721, -0.01609251954842845, 0.10974134413008703, -0.05291462014964938, -0.019210889295328545, -0.03055382532922817, -0.15947052478086418, -0.11351248993771676, 0.047601713176790766, -0.04606988827486351, 0.012247433705944328, -0.10140131523635945, 0.1242977373402594, -0.03242643984419527, -0.018464920115098645, 0.23247131162662843, 0.13471465736103927, 0.004799481905565011, -0.018892694901753944, 0.1102578427318549]
# D4 scaler: Standardizer fit on the same 16,016 train rows, on the
# 66-col array sliced to the 21 candidate columns -- exactly the
# refit's fit (scripts/backtest/run_d4combo_locked_test_wta.py
# _fit). The first 20 entries reproduce QM_SCALER_MEAN/SCALE
# bit-for-bit (max |diff| 0.0, verified Dec 31 2026 from the
# d4combo rows extract); the 21st entry is the chall column's
# train mean / population std: mean 10.744453035327876, scale
# 117.61238900508653 (numpy mean/std, ddof=0, zero scale -> 1).
D4_SCALER_MEAN = QM_SCALER_MEAN + [10.744453035327876]
D4_SCALER_SCALE = QM_SCALER_SCALE + [117.61238900508653]

# Frozen test window cutoff (run 5): 2025 + 2026H1 to 2026-05-25.
FROZEN_TEST_CUTOFF = _dt.date(2026, 5, 25)
# Reference qual-feed end date (run 5): qual fed to 2026-12-31.
QM_TEST_END_DATE = _dt.date(2026, 12, 31)

# Tour-qual scope (run 5): levels G/P/PM/I, rounds Q1-Q4.
# NOTE: the coordinator brief said rounds Q1-Q3; the reference
# implementation (run_qualmerge_elo_wta_rerun.py) and its JSON both
# use Q1-Q4 (G/Q4 adds 9 rows). Q1-Q4 is what reproduces V0/V1,
# so the module follows the reference, not the brief.
TOUR_QUAL_LEVELS = {"G", "P", "PM", "I"}
TOUR_QUAL_ROUNDS = {"Q1", "Q2", "Q3", "Q4"}
ROUND_RANK = {"Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4, "Q5": 5}

# Levels that count as Challenger/Qualifying outright (D4 loader):
# level C, or any numeric ITF tier. Any other level counts only as
# a qualifying round (Q1-Q5).
CHALL_QUAL_LEVELS = {"C"}


def _is_qual_round(round_str):
    r = (round_str or "").strip()
    return len(r) >= 2 and r[0] == "Q" and r[1:].isdigit()


def _is_chall_qual_match(m):
    """True iff m is a Challenger/Qualifying match (D4 loader guard).

    Level C / numeric ITF tier counts outright; any other level
    counts only as a qualifying round (Q1-Q5). A main-draw
    main-tour row returns False -- the loader fails loudly on it
    instead of feeding it to any Elo state.
    """
    level = (m.get("tourney_level") or "").strip()
    if level in CHALL_QUAL_LEVELS or level.isdigit():
        return True
    return _is_qual_round(m.get("round"))


def _is_tour_qual(m):
    """True iff m is a tour-qualifying match in scope: level
    G/P/PM/I and round Q1-Q4."""
    return (m.get("tourney_level") in TOUR_QUAL_LEVELS
            and m.get("round") in TOUR_QUAL_ROUNDS)


def _tour_qual_sort_key(m):
    """Sort key for a tour-qualifying match: (date, tourney_id, 0,
    round_rank, match_num). The 0 puts it before main-draw matches
    of the same (date, tourney_id); round_rank puts Q1 before Q2
    before Q3 before Q4 within the week (match_num alone is NOT
    round-monotone in the 1970s files). The tourney_id is
    normalized (second review §1): one side zero-padded
    ('2026-0540') and the other not ('2026-540') would otherwise
    break same-week interleaving."""
    return (m["tourney_date"], _norm_tourney_id(m["tourney_id"]), 0,
            ROUND_RANK.get(m.get("round"), 9), m["match_num"])


def _main_match_sort_key(m):
    """Sort key for a main-tour match: (date, tourney_id, 1,
    match_num). Main matches keep their existing relative order;
    the 1 only separates them from qual matches of the same
    (date, tourney_id). Tourney_id normalized as in
    _tour_qual_sort_key (second review §1)."""
    return (m["tourney_date"], _norm_tourney_id(m["tourney_id"]), 1,
            m["match_num"])


def _chall_qual_sort_key(m):
    """Sort key for a Challenger/Qualifying match: (date,
    tourney_id, 0, match_num). Tourney_id normalized as in
    _tour_qual_sort_key (second review §1)."""
    return (m["tourney_date"], _norm_tourney_id(m["tourney_id"]), 0,
            m["match_num"])


def _norm_tourney_id(tid):
    """Normalize a tourney_id for cross-source comparison: strip
    leading zeros from a numeric event number ('2026-0540' ->
    '2026-540'); non-numeric ids pass through unchanged."""
    parts = (tid or "").split("-", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0] + "-" + str(int(parts[1]))
    return tid or ""


def _default_qual_glob(data_dir=None):
    """Qual CSV glob: env override, then the repo data tree, then
    <data_dir>/raw/tennis_wta. Returns the first glob with a match."""
    env = os.environ.get("TSA_WTA_QUAL_GLOB", "")
    candidates = []
    if env:
        candidates.append(env)
    repo_root = Path(__file__).resolve().parent.parent.parent
    candidates.append(str(repo_root / "data" / "raw" / "tennis_wta"
                          / "wta_matches_qual_itf_*.csv"))
    if data_dir:
        candidates.append(str(Path(data_dir) / "raw" / "tennis_wta"
                              / "wta_matches_qual_itf_*.csv"))
    for pat in candidates:
        if glob.glob(pat):
            return pat
    return candidates[0]


# --- WTA dedupe fix (Au decision, Dec 31 2026 ~17:39 EST) --------------
# NOTE (Dec 31 2026): the ITF backfill rewrote the 2025/2026
# Valuebetennis files as full-year files, re-listing matches the
# Sackmann archive files already hold. The undeduped walk fed both
# copies: 732 tour-qual rows double-fed into the main Elo and 259
# sub-tour rows double-fed into ChallEloState (verified by
# independent CSV recount Dec 31 2026: 732 tour + 259 sub cross
# keys, every one exactly one VB copy + one-or-two archive copies).
# Au approved the dedupe fix the same day ("dedupe is a must-do").
# The re-baselined WTA Elo baselines are the POST-DEDUPE values
# (pre-dedupe Sabalenka 2136.25 / Swiatek 2120.45 superseded).
# Re-baselined AGAIN Dec 31 2026 ~21:26 EST (Au accepted the new
# baselines after the converter + qual-merge second-round fixes):
# Sabalenka 2132.28 -> 2125.4510623660353, Swiatek 2116.78 ->
# 2109.3107164006374. Full-precision values below are from the
# qual-merged walk on the current (fixed) feed, verified by an
# independent second walk (diff 0.0). Recorded here mirroring the
# ATP module's QUALMERGE_ELO (a recorded constant; the live walk
# computes Elo from the feed and does not read this dict).
QUALMERGE_ELO = {"Sabalenka": 2125.4510623660353,
                 "Swiatek": 2109.3107164006374}
# The RUN 1 / RUN 2 verification note in the module docstring is
# historical record and is NOT rewritten by this change.
def _is_vb_backfill(src):
    """True iff src is a Valuebetennis-backfill file. Suffix-based
    (second review, Sonnet #2 / Neon WTA Bug 2): the old hardcoded
    2025/2026 filename set stopped deduping the day the 2027 file
    appeared."""
    return (src or "").endswith("_valuebetennis.csv")


def dedupe_qual(rows, label):
    """Drop the Valuebetennis-backfill copy of any match the
    Sackmann archive already lists, AND drop archive-internal
    duplicate copies of a match the archive lists twice.
    Dedupe key is (normalized tourney_id, winner_id, loser_id,
    round) -- normalized (second review §1): the converter used
    to zero-pad 3-digit suffixes ('2026-0709') while the archive
    stores them bare ('2026-709'), so raw-string keys never
    matched and every 3-digit-suffix event double-fed the Elo.

    Archive-internal dedupe (Decision 3, Au decision Dec 31 2026
    "难道不修么?" -- yes, fix it): the archive files list 11,943
    keys twice (11,943 extra rows, e.g. the 1979 Toronto Futures
    block listed twice inside its own Sackmann file), all level-C
    sub-tour, 0 in tour-qual. Every group is exactly two copies
    of the same row -- same score, same match_num, same file --
    verified by independent CSV recount Dec 31 2026, so keeping
    the first occurrence in feed order and dropping the second
    cannot change any field the walk reads. The Elo update
    depends only on (winner, loser, surface), so which copy
    survives cannot move the walk -- only the count matters.
    (The Dec 31 2026 docstring figure "11,894 keys" was counted
    on the pre-converter-fix file set; the recount on the current
    disk is 11,943 keys / 11,943 extra rows.)
    Rows without a "src" tag (e.g. pre-loaded feeds) are never
    dropped by the VB branch; the archive-internal branch drops
    only non-VB rows whose key was already kept.
    Returns (kept, dropped) where dropped entries record both
    copies (match_num + score) for the audit trail.
    """
    non_vb_first = {}
    for m in rows:
        if not _is_vb_backfill(m.get("src")):
            k = (_norm_tourney_id(m["tourney_id"]), m["winner_id"],
                 m["loser_id"], (m.get("round") or "").strip())
            non_vb_first.setdefault(k, m)
    kept = []
    dropped = []
    vb_seen = {}
    arch_seen = set()
    for m in rows:
        k = (_norm_tourney_id(m["tourney_id"]), m["winner_id"],
             m["loser_id"], (m.get("round") or "").strip())
        if _is_vb_backfill(m.get("src")) and k in non_vb_first:
            prev = non_vb_first[k]
            dropped.append({
                "tourney_id": m["tourney_id"],
                "winner_id": m["winner_id"], "loser_id": m["loser_id"],
                "round": k[3], "level": m.get("tourney_level"),
                "kept_match_num": prev["match_num"],
                "kept_score": prev.get("score"),
                "kept_src": prev.get("src"),
                "dropped_match_num": m["match_num"],
                "dropped_score": m.get("score"),
                "dropped_src": m.get("src"),
                "same_score": prev.get("score") == m.get("score"),
            })
        elif _is_vb_backfill(m.get("src")) and k in vb_seen:
            prev = vb_seen[k]
            dropped.append({
                "tourney_id": m["tourney_id"],
                "winner_id": m["winner_id"], "loser_id": m["loser_id"],
                "round": k[3], "level": m.get("tourney_level"),
                "kept_match_num": prev["match_num"],
                "kept_score": prev.get("score"),
                "kept_src": prev.get("src"),
                "dropped_match_num": m["match_num"],
                "dropped_score": m.get("score"),
                "dropped_src": m.get("src"),
                "same_score": prev.get("score") == m.get("score"),
                "dup_kind": "vb-cross-year",
            })
        elif not _is_vb_backfill(m.get("src")) and k in arch_seen:
            # Decision 3: archive-internal duplicate -- the archive
            # lists this match twice; keep the first occurrence.
            prev = non_vb_first[k]
            dropped.append({
                "tourney_id": m["tourney_id"],
                "winner_id": m["winner_id"], "loser_id": m["loser_id"],
                "round": k[3], "level": m.get("tourney_level"),
                "kept_match_num": prev["match_num"],
                "kept_score": prev.get("score"),
                "kept_src": prev.get("src"),
                "dropped_match_num": m["match_num"],
                "dropped_score": m.get("score"),
                "dropped_src": m.get("src"),
                "same_score": prev.get("score") == m.get("score"),
                "dup_kind": "archive-internal",
            })
        else:
            if _is_vb_backfill(m.get("src")):
                vb_seen.setdefault(k, m)
            else:
                arch_seen.add(k)
            kept.append(m)
    return kept, dropped


def load_qual_feeds(patterns=None, end_date=None, data_dir=None):
    """Load the WTA qual CSVs and split them into the two feeds.

    Returns (tour_qual, sub_tour, stats):
    - tour_qual: tour-qualifying matches (levels G/P/PM/I, rounds
      Q1-Q4), sorted by _tour_qual_sort_key -- the feed for the
      MAIN Elo in the qual-merged walk.
    - sub_tour: everything else (Challenger + ITF), sorted by
      _chall_qual_sort_key -- the REDEFINED ChallEloState feed
      (tour qual excluded; the 20-col walk does not use it, since
      chall_elo_diff is not in the adopted set).
    The split is a verified partition: len(tour) + len(sub) ==
    n_rows_kept, and no in-scope tour-qual row leaks into sub_tour.
    Each feed is then deduped by dedupe_qual (Dec 31 2026 fix,
    extended by Decision 3 the same day): the VB-backfill copy
    of any key the Sackmann archive already lists is dropped
    (1,808 tour + 2,503 sub on the current disk), AND archive-internal
    duplicate copies are dropped (11,943 sub-tour rows on the
    current disk, 0 in tour-qual; see dedupe_qual), so
    len(tour) + len(sub) == n_rows_kept - n_deduped. stats carries
    the pre-dedupe counts plus the dropped records for the audit
    trail.

    Parsing mirrors scripts/backtest/features.py
    load_chall_qual_matches exactly (same date/id parsing, same
    skip rules, same fail-loud guard on non-Challenger/Qualifying
    rows). end_date drops rows dated after it (the run 5 reference
    used 2026-12-31; None loads every row on disk -- identical on
    the current disk, where 0 rows postdate 2026-12-31).
    """
    if patterns is None:
        patterns = [_default_qual_glob(data_dir)]
    files = []
    for p in patterns:
        files.extend(sorted(glob.glob(p)))
    if not files:
        raise FileNotFoundError(
            f"no WTA qual files match: {patterns}")
    rows = []
    stats = {"n_files": len(files), "n_rows_read": 0,
             "n_rows_kept": 0, "n_dropped_after_end_date": 0,
             "n_skipped_no_ids": 0, "n_skipped_bad_date": 0,
             "levels": {}, "rounds": {}}
    for path in files:
        with open(path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                stats["n_rows_read"] += 1
                raw_date = (r.get("tourney_date") or "").strip()
                try:
                    d = _dt.date(int(raw_date[:4]), int(raw_date[4:6]),
                                 int(raw_date[6:8]))
                except (ValueError, IndexError):
                    stats["n_skipped_bad_date"] += 1
                    continue
                if end_date is not None and d > end_date:
                    stats["n_dropped_after_end_date"] += 1
                    continue
                try:
                    w_id = int(r["winner_id"])
                    l_id = int(r["loser_id"])
                    mnum = int(r["match_num"])
                except (TypeError, ValueError):
                    stats["n_skipped_no_ids"] += 1
                    continue
                m = {
                    "tourney_id": r.get("tourney_id"),
                    "tourney_name": r.get("tourney_name") or None,
                    "surface": r.get("surface") or None,
                    "tourney_level": (r.get("tourney_level") or "").strip(),
                    "tourney_date": d,
                    "match_num": mnum,
                    "winner_id": w_id,
                    "loser_id": l_id,
                    "score": r.get("score") or None,
                    "round": (r.get("round") or "").strip(),
                    # Source file (basename): dedupe_qual needs it to
                    # tell a Valuebetennis-backfill re-listing from
                    # the Sackmann archive copy (added Dec 31 2026).
                    "src": os.path.basename(path),
                }
                if not _is_chall_qual_match(m):
                    raise ValueError(
                        f"non-Challenger/Qualifying row in {path}: "
                        f"level={m['tourney_level']!r} "
                        f"round={m['round']!r} "
                        f"tourney={m['tourney_id']!r} "
                        f"match_num={mnum}")
                stats["levels"][m["tourney_level"]] = \
                    stats["levels"].get(m["tourney_level"], 0) + 1
                stats["rounds"][m["round"]] = \
                    stats["rounds"].get(m["round"], 0) + 1
                rows.append(m)
                stats["n_rows_kept"] += 1
    tour = [m for m in rows if _is_tour_qual(m)]
    sub = [m for m in rows if not _is_tour_qual(m)]
    assert len(tour) + len(sub) == len(rows), "qual split lost rows"
    assert not any(_is_tour_qual(m) for m in sub), \
        "tour-qual row leaked into the sub-tour feed"
    # Dedupe fix (Dec 31 2026, Au decision): drop the VB-backfill
    # copy of any key the archive already lists. Pre-dedupe counts
    # are kept in stats for the audit trail.
    stats["tour_qual_raw"] = len(tour)
    stats["sub_tour_raw"] = len(sub)
    tour, tour_dropped = dedupe_qual(tour, "tour-qual")
    sub, sub_dropped = dedupe_qual(sub, "sub-tour")
    stats["tour_qual_deduped"] = tour_dropped
    stats["sub_tour_deduped"] = sub_dropped
    assert len(tour) + len(sub) == len(rows) - len(tour_dropped) \
        - len(sub_dropped), "dedupe lost rows"
    tour.sort(key=_tour_qual_sort_key)
    sub.sort(key=_chall_qual_sort_key)
    stats["n_tour_qual"] = len(tour)
    stats["n_sub_tour"] = len(sub)
    stats["date_range"] = (
        str(min(m["tourney_date"] for m in rows)) if rows else None,
        str(max(m["tourney_date"] for m in rows)) if rows else None)
    return tour, sub, stats


def load_tour_qual(patterns=None, end_date=None, data_dir=None):
    """(tour_qual, stats): the tour-qual feed for the main Elo walk
    only. See load_qual_feeds for the split and parsing rules."""
    tour, _sub, stats = load_qual_feeds(patterns, end_date, data_dir)
    return tour, stats


class ChallEloState:
    """Parallel Elo fed ONLY on the sub-tour feed (Challenger + ITF;
    tour qual EXCLUDED -- it is in the main Elo now).

    A verbatim stdlib port of scripts/backtest/features.py
    ChallEloState, over the same EloState the main walk uses
    (twenty_col.EloState: K=32, prior 100, 1500 start), so
    chall_elo_diff is directly comparable with elo_diff.
    update_match() skips walkovers (no on-court information) and
    same-player rows (the 199999 placeholder); retirements update
    normally. diff() is the blended ChallElo(A) - ChallElo(B),
    0.0 when neither player has sub-tour history.
    """

    def __init__(self):
        self._elo = EloState()
        self._seen = set()
        self.n_fed = 0
        self.n_skipped_walkover = 0
        self.n_skipped_same_player = 0

    def update_match(self, m):
        """Apply one sub-tour match result."""
        w_id, l_id = m["winner_id"], m["loser_id"]
        if w_id is None or l_id is None:
            return
        if w_id == l_id:
            self.n_skipped_same_player += 1
            return
        _wg, _lg, _sets, _retired, walkover = parse_score(m.get("score"))
        if walkover:
            self.n_skipped_walkover += 1
            return
        self._elo.update(w_id, l_id, m.get("surface"))
        self._seen.add(w_id)
        self._seen.add(l_id)
        self.n_fed += 1

    def diff(self, player_a, player_b, surface):
        """Blended ChallElo(A) - blended ChallElo(B)."""
        blended_a, _, _, _ = self._elo.blended(player_a, surface)
        blended_b, _, _, _ = self._elo.blended(player_b, surface)
        return blended_a - blended_b

    def has_history(self, player_id):
        """True once the player has played a fed sub-tour match."""
        return player_id in self._seen

    def n_players(self):
        return len(self._seen)


class WtaTwentyColQmState(WtaTwentyColState):
    """Walk-forward state for the adopted qual-merged 21-col model
    (D4 combo: qual-merged 20-col + chall_elo_diff).

    Same 20 features, same states, same walk order as the frozen
    WtaTwentyColState -- except the MAIN EloState also updates on
    tour-qualifying matches interleaved by sort key (see module
    docstring), AND a ChallEloState walks the sub-tour feed
    (Challenger + ITF only, tour qual excluded) interleaved the
    same way, contributing chall_elo_diff as the 21st column.
    `probability` / `probability_with_features` use the refit D4
    coefficients + D4 scaler instead of the QM 20-col ones.

    Feed accounting (set by walk, for audit): qm_tour_fed,
    qm_tour_skipped_same, qm_tour_walkovers_fed, qm_tour_unfed
    (rows whose sort key is not less than any main match's key --
    they affect no row). qm_qual_wins_by_event maps
    (norm_tourney_id, winner_id) -> tour-qual wins fed so far
    (the run 5 ordering spot-check hook). Chall accounting:
    qm_chall_fed, qm_chall_skipped_walkover,
    qm_chall_skipped_same, qm_chall_unfed, qm_chall_players --
    the walk counters of the reference ChallEloState walk
    (d4combo JSON chall_scope.walk_counters: fed 602,173,
    skipped_walkover 3,730, skipped_same 11, players 27,948,
    unfed 1,719 on the current feed).
    """

    def __init__(self, dob, tour_mean_minutes, weekly, tour_qual=None,
                 sub_tour=None):
        super().__init__(dob, tour_mean_minutes, weekly)
        self.tour_qual = list(tour_qual) if tour_qual is not None else []
        self.sub_tour = list(sub_tour) if sub_tour is not None else []
        self.chall = ChallEloState()
        self.qm_tour_fed = 0
        self.qm_tour_skipped_same = 0
        self.qm_tour_walkovers_fed = 0
        self.qm_tour_unfed = 0
        self.qm_qual_wins_by_event = {}
        self.qm_chall_fed = 0
        self.qm_chall_skipped_walkover = 0
        self.qm_chall_skipped_same = 0
        self.qm_chall_unfed = 0
        self.qm_chall_players = 0

    def elo_overall(self, player_id):
        """Current overall (unblended) Elo for a player."""
        return self.elo._overall(player_id)

    def chall_elo_diff(self, a_id, b_id, surface):
        """Current chall_elo_diff (A minus B) on the sub-tour Elo."""
        return self.chall.diff(a_id, b_id, surface)

    def features(self, a_id, b_id, surface, date,
                 tourney_id=None, weekly_date=None):
        """The 21 adopted columns as raw (unstandardised) A-minus-B
        diffs, in ADOPTED_COLUMNS_21 order: the frozen 20 plus
        chall_elo_diff, read from the ChallEloState at the same
        point (pre-match, both feed pointers already advanced)."""
        x = super().features(a_id, b_id, surface, date,
                             tourney_id, weekly_date)
        x.append(self.chall.diff(a_id, b_id, surface))
        return x

    def probability(self, a_id, b_id, surface, date,
                    tourney_id=None, weekly_date=None):
        """P(A beats B) from the adopted qual-merged 21-col model
        (no intercept). Same orientation rule as the frozen scorer:
        callers MUST use A = the lower player id (one column,
        age_x_load7, is even under a swap)."""
        x = self.features(a_id, b_id, surface, date,
                          tourney_id, weekly_date)
        z = sum(c * (v - m) / s for c, v, m, s in
                zip(D4_COEF, x, D4_SCALER_MEAN, D4_SCALER_SCALE))
        return _sigmoid(z)

    def probability_with_features(self, a_id, b_id, surface, date,
                                  tourney_id=None, weekly_date=None):
        """(p_a, features dict) -- same as probability, plus the raw
        21 features keyed by column name."""
        x = self.features(a_id, b_id, surface, date,
                          tourney_id, weekly_date)
        z = sum(c * (v - m) / s for c, v, m, s in
                zip(D4_COEF, x, D4_SCALER_MEAN, D4_SCALER_SCALE))
        return _sigmoid(z), dict(zip(ADOPTED_COLUMNS_21, x))

    def walk(self, matches, on_scored=None):
        """Replay every match in order, with the tour-qual feed
        interleaved into the MAIN Elo only, and the sub-tour feed
        interleaved into the ChallEloState only.

        Before the features of each main match are read, BOTH
        pointers advance: every tour-qual match whose sort key is
        strictly less than the current main match's sort key is fed
        to the main Elo (elo.update(w, l, surface); walkovers fed
        per the frozen quirk; same-player rows skipped), and every
        sub-tour match whose chall sort key is strictly less than
        the main match's sort key is fed to the ChallEloState
        (update_match: walkovers and same-player rows skipped).
        No other walk-forward state ever sees a qual match.
        Glicko week handling is identical to the frozen walk.
        """
        tour_qual = self.tour_qual
        n_tour = len(tour_qual)
        ti = 0
        sub_tour = self.sub_tour
        n_sub = len(sub_tour)
        si = 0
        for m in matches:
            week = GlickoState._week_of(m["tourney_date"])
            if self._glicko_week is None:
                self._glicko_week = week
            if week != self._glicko_week:
                self._flush_glicko_bucket()
                self._glicko_week = week
            # QUAL-MERGE: advance the tour-qual pointer before any
            # feature is read for this match.
            mkey = _main_match_sort_key(m)
            while ti < n_tour and _tour_qual_sort_key(tour_qual[ti]) < mkey:
                qm = tour_qual[ti]
                ti += 1
                if qm["winner_id"] == qm["loser_id"]:
                    self.qm_tour_skipped_same += 1
                    continue
                _wg, _lg, _sets, _ret, _wo = parse_score(qm.get("score"))
                if _wo:
                    self.qm_tour_walkovers_fed += 1
                self.elo.update(qm["winner_id"], qm["loser_id"],
                                qm.get("surface"))
                self.qm_tour_fed += 1
                key_q = (_norm_tourney_id(qm["tourney_id"]),
                         qm["winner_id"])
                self.qm_qual_wins_by_event[key_q] = \
                    self.qm_qual_wins_by_event.get(key_q, 0) + 1
            # D4 CHALL: advance the sub-tour pointer the same way,
            # into the ChallEloState only (same pointer logic as
            # the reference walk A in
            # scripts/backtest/run_d4combo_locked_test_wta.py:
            # chall_qual_sort_key < main_match_sort_key).
            while si < n_sub and _chall_qual_sort_key(sub_tour[si]) < mkey:
                self.chall.update_match(sub_tour[si])
                si += 1
            if on_scored is not None and m["tourney_date"].year >= 2001 \
                    and _is_scored(m):
                on_scored(m, self)
            self.update(m)
        self.qm_tour_unfed = n_tour - ti
        self.qm_chall_unfed = n_sub - si
        self.qm_chall_fed = self.chall.n_fed
        self.qm_chall_skipped_walkover = self.chall.n_skipped_walkover
        self.qm_chall_skipped_same = self.chall.n_skipped_same_player
        self.qm_chall_players = self.chall.n_players()


def build_state(conn, weekly=None, data_dir=None, tour_qual=None,
                sub_tour=None, end_date=None):
    """Replay the whole wta DB once with the tour-qual feed merged
    into the main Elo and the sub-tour feed merged into the
    ChallEloState; returns a WtaTwentyColQmState as of now.

    Same signature shape as wta_twenty_col.build_state (conn,
    weekly, data_dir), plus optional tour_qual / sub_tour
    (pre-loaded feeds from load_qual_feeds; loaded here when
    either is None, in a single CSV pass) and end_date (qual-feed
    cutoff; None loads every row on disk). The final Glicko week
    bucket is left pending by design, exactly as in the frozen
    module.
    """
    if weekly is None:
        weekly = WeeklyRankings.from_csv_glob(
            _default_weekly_glob(data_dir))
    if tour_qual is None or sub_tour is None:
        tour_all, sub_all, qual_stats = load_qual_feeds(
            end_date=end_date, data_dir=data_dir)
        if tour_qual is None:
            tour_qual = tour_all
        if sub_tour is None:
            sub_tour = sub_all
    else:
        qual_stats = {"n_tour_qual": len(tour_qual),
                      "n_sub_tour": len(sub_tour)}
    matches, dob, tour_mean_min = load_history(conn)
    state = WtaTwentyColQmState(dob, tour_mean_min, weekly,
                                tour_qual=tour_qual, sub_tour=sub_tour)
    state.walk(matches)
    state.n_matches_replayed = len(matches)
    state.weekly_coverage = weekly.coverage()
    state.qual_stats = qual_stats
    return state
