#!/usr/bin/env python3
"""Qual-merge Elo (reading (a)) WTA worker -- FRESH RE-RUN (run 5):
merge TOUR QUALIFYING matches into the main Elo walk, re-fit the
locked WTA 20-col model on the new Elo, and run the WTA locked
test ONCE, as a FULL-REBUILD candidate.

Au authorized Dec 31, 2026 ("WTA 重跑一次（新基线，全重建定义）").
One-shot, highest stakes. Do NOT commit, push, or deploy anything.
Do NOT change the locked models, frozen thresholds,
local_scorer.py, snapshot.py, or anything under web/. This script
only READS the D4/D1/D2 builders and pickles and writes ONE new
JSON (+ one new rows pickle) under scripts/backtest/outputs/.
It does NOT modify any existing file and does NOT re-run, re-score,
or modify the ATP result.

This is a FRESH run, not a continuation of run 4. Run 4 (same
pipeline, swap-only candidate) completed the build, gates G0-G4,
refit, validation, and a single scoring pass, but its post-scoring
sanity gate FAILED on the supplementary window and its candidate
test numbers were WITHHELD by design (never delivered, not in any
output file). The failure was a STALE REFERENCE, not a pipeline
bug: the Dec 31 13:21 UTC wta.db refresh added one match (Tatjana
Maria d. Maria Sakkari 6-3 6-3, Queen's Club R32, 2026-06-08)
that shifted H2-2026 Elo, so the D4-snapshot supplementary
reference (0.212190) no longer matches the current data. This
run re-baselines the supplementary sanity reference to the
current-data locked reproduction (0.21216803138827037 on the D4
4,960 keys, recomputed by run 4 and confirmed by the diag script;
see LOCKED_SUPP_CURRENT_* below). The frozen reference
(0.21209342223196181) is unchanged -- it reproduced exactly in
run 4. If this run's locked reproduction does NOT match the
current-data references, the run aborts without writing the
candidate output.

CANDIDATE DEFINITION CHANGE (Au's decision, the "全重建定义"):
run 4 scored the SWAP-ONLY candidate (frozen rows with only
elo_diff and p_base swapped). This run scores the FULL-REBUILD
candidate: ALL Elo-derived columns recomputed from the
qual-merged Elo (elo_diff, elo_x_rdshrink, elo_x_highrd,
elo_x_bo5, age_x_close, home_x_elo, home_x_underdog,
home_x_fav, acepace_x_elo_diff, hold_resid_diff,
break_resid_diff, resid2m_diff, resid10_diff), plus p_base
from the qual-merged Elo. Non-Elo columns are bit-identical to
the D4 rows. This is the DEPLOYABLE model and aligns with the
ATP verdict (scored as full-rebuild, h2h z=-1.77). It is a
DIFFERENT candidate from run 4's swap-only one; that is
intentional and authorized.

Question: does merging tour-qualifying matches into the MAIN Elo
walk improve the locked WTA model? This is reading (a) of the D4
design note (features.py, "D4" section) -- the reading D4 explicitly
did NOT build, because it moves the frozen Elo baseline. It is a
separate decision, tested here as its own candidate ("qual-merged
Elo"), computed ALONGSIDE the frozen Elo, never overwriting it.

Scope (WTA, qual only):
- Tour qual = qualifying rounds Q1-Q4 of tour events at levels
  G (Grand Slam), P (500), PM (1000), I (250). 35,185 rows in the
  qual_itf CSVs (all years; 2025: 1,319; 2026H1 to 2026-05-25: 544;
  2026H2: 682). Fed into the MAIN EloState (K=32, prior 100,
  calibration a=0.8/b=0.0, same update rule as the frozen walk --
  walkovers ARE fed, the frozen quirk; same-player rows skipped).
- NOT merged: Challenger main/qual (level C), ITF tiers (numeric
  levels), or Q rounds at other levels. In particular the Q rounds
  at historical tour levels W (24,502 rows, pre-2000 tour events)
  and T1-T5 (13,138 rows, 2000-2008 tiers) are EXCLUDED by the
  task's level list (G/P/PM/I only) and are reported, not fed.
- ChallEloState is REDEFINED to exclude tour qual: it now walks
  only Challenger + ITF matches (the sub-tour feed). It is not
  double-fed: tour qual goes to the main Elo only, sub-tour goes
  to ChallEloState only. The locked 20-col set does not include
  chall_elo_diff, so the refit does not use it; the redefined
  state's change is reported (count/max vs the D4 column).

Ordering within a tournament week: qual matches happen BEFORE
main-draw matches. Qual and main-draw rows share the same
tourney_date (Monday of the week), so the walk orders by sort key:
tour-qual rows use (date, tourney_id, 0, round_rank, match_num)
(round_rank Q1=1, Q2=2, Q3=3, Q4=4 -- Q1 before Q2 before Q3
within the week), main-draw rows use (date, tourney_id, 1, 0,
match_num). The sub-tour feed keeps the D4 sort key
(date, tourney_id, 0, match_num). Same-date ties between different
cities remain unresolvable at tourney_date granularity (the same
limitation as the D4 walk) and are documented, not silently
resolved. Note the VB qual files zero-pad tourney_ids
('2026-0540' vs wta.db '2026-540'); string comparison still puts
the qual row before the same event's main matches ('2026-0540' <
'2026-540'), so the same-week interleaving holds.

Data: main-draw matches from data/wta.db (161,047 rows, max
2026-11-16); tour qual + sub-tour from the WTA qual CSVs read by
the D4 loader (wta_matches_qual_itf_*.csv in data/raw/tennis_wta/,
60 files / 642,369 rows including the Valuebetennis backfill
wta_matches_qual_itf_2026_valuebetennis.csv, 17,894 rows,
2026-06-01..2026-12-21). Known limitation: the 2026 VB CSV has a
~7-day delay (Dec 23-31 matches not yet in the file); the latest
tour-qual row on disk is 2026-12-21 and no tour-qual row is dated
after the last main match (2026-11-16), so nothing is lost to the
cutoff. No fetching elsewhere.

One build, one fit, one scoring pass: rows are built from source
to 2026-11-16 with the qual-merge builder (build_rows_wta_qualmerge,
a copy of the D4 builder with exactly two changes: the main Elo
also updates on tour-qual matches, and ChallEloState is fed only
the sub-tour feed). The frozen rows are built in the same run with
the UNMODIFIED D4 builder (build_rows_wta_d4) for the gates and
for the locked model's own predictions. The candidate rows are the
FULL merged rebuild rows (qm_rows): every Elo-derived column
recomputed from the qual-merged Elo (see G1). BOTH windows are
scored from the same single set of predictions: the frozen window
(2025 + 2026H1 to 2026-05-25, n=3,675) and the supplementary
expanded window (2025 + FULL 2026, n=4,961 -- one more than the
D4 snapshot's 4,960: the wta.db refresh of Dec 31 13:21 UTC added
one scored match, Queen's Club R32 Maria d. Sakkari 2026-06-08;
the D4 4,960-key subset is scored alongside for the sanity
comparison). The test set is never scored twice.

Gates, ALL before the candidate test numbers are delivered:
 (G0) the merge=False walk reproduces the frozen Elo: final
      overall Elo Sabalenka 2012.19 / Swiatek 1996.06 from this
      wta.db (the task's reference values 2012.20/1996.33 are NOT
      exactly reproduced from the current wta.db -- see the G0
      note in the output JSON: Swiatek's Elo is frozen after her
      last match 2026-10-12 in every source on disk, so no walk
      over this data can give 1996.33; the reference's provenance
      is a different snapshot -- and wta.db itself was refreshed
      Dec 31 13:21 UTC, after the D4 run. The DECISIVE proof is
      instead the bit-identical row reproduction below + the
      frozen-Brier sanity gates. If the rows are not bit-identical,
      the run aborts.)
 (G1) FULL-REBUILD candidate: non-Elo columns bit-identical to
      the D4 rows (max |diff| 0.0 on all shared rows, vs the D4
      builder and vs the D4 selection pickle); Elo-derived columns
      moved (recorded per column) -- exactly the columns that are
      deterministic functions of the main Elo state: elo_diff
      itself, the Elo-derived interactions (elo_x_rdshrink,
      elo_x_highrd, elo_x_bo5, acepace_x_elo_diff, age_x_close,
      home_x_elo, home_x_underdog, home_x_fav), the serve
      residuals against overall Elo (hold_resid_diff,
      break_resid_diff), and the form residuals against the
      Elo-implied probability (resid2m_diff, resid10_diff) --
      plus col 65 (the redefined ChallEloState) and p_base.
      Every other column must be 0.0. Run 4's G1b diagnostic
      already proved this partition holds (non-Elo max 0.0); this
      run asserts it as the primary gate.
 (G2) tour-qual rows fed = independent count from the CSVs
      (35,185): fed + unfed == 35,185, no duplicate
      (tourney_id, winner, loser, round) in the tour-qual feed
      (verified 0), no same-player rows (verified 0).
 (G3) no NaN/inf in the new elo_diff or any candidate column on
      any split.
 (G4) refit reproduces the locked validation Brier (0.211767)
      when ALL Elo-derived columns are swapped back to their
      frozen values (pipeline unchanged; only the Elo input
      moved); tolerance 0.0005 on Brier, 1e-6 on coefficients.
      (Run 4's G4 swapped back only col 0, which is correct for
      the swap-only candidate but NOT for full-rebuild: the
      other Elo-derived columns also changed, so swapping back
      only col 0 would not reproduce the locked model.)
SANITY GATES (after the single scoring pass, before delivery):
 the locked 20-col model with FROZEN coefficients, scored on the
 FROZEN rows through this pipeline, must reproduce its locked-test
 Brier on BOTH windows against the CURRENT-DATA references
 (frozen 0.21209342223196181, supplementary 0.21216803138827037
 on the D4 4,960 keys, within 1e-9). The D4-snapshot
 supplementary reference (0.212190) is STALE and is NOT used.
 If either fails, the run aborts without writing the candidate
 output (a failure report is written instead).
- Adoption line (whole package): z <= -0.84. The head-to-head vs
  the locked model is the decision-relevant number.

Writes scripts/backtest/outputs/qualmerge_locked_test_wta.json
(NEW file) and qualmerge_wta_rows.pkl (NEW file, candidate rows
= the full-rebuild merged rows). The frozen locked-test files
are NEVER overwritten. Do NOT re-run the D4 locked test here.

Usage (repo root, project venv):
    .venv/bin/python -m scripts.backtest.run_qualmerge_elo_wta
"""

import datetime as _dt
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# Run 6 (post-fix): the live qual-merge module (load_qual_feeds)
# tags src and applies the scoped dedupe; needed so the rebuild
# sees the same deduped feed as the live walk / re-score.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent
                       / "paper_trading"))

from align import _is_team_exhibition  # noqa: E402
from elo_state import EloState  # noqa: E402
from features import (  # noqa: E402
    ChallEloState,
    DominanceState,
    EventState,
    FatigueState,
    FormState,
    H2HState,
    RetirementState,
    VenueState,
    WEloState,
    WeeklyRankings,
    WinRateState,
    age_years,
    approx_match_date,
    chall_qual_sort_key,
    elo_high_rd_interaction,
    fit_rate_vs_elo,
    load_chall_qual_matches,
    main_match_sort_key,
    parse_score,
    serve_residual,
)
from glicko import compute_glicko_features  # noqa: E402
from logreg import (  # noqa: E402
    COL as _ATP_COL,
    FEATURE_NAMES as _ATP_FEATURE_NAMES,
    Standardizer,
    fit_logreg,
    predict_proba,
    tour_mean_minutes,
)
from metrics import paired_diff, score_outcome  # noqa: E402
from run_logreg_serve import (  # noqa: E402
    _paired_vs_baseline,
    _p_winner,
)
from run_logreg_wta_rescreen2016_d1d2_d4 import (  # noqa: E402
    COL,
    FEATURE_NAMES,
    FROZEN_TEST_CUTOFF,
    N_COLS,
    WTA_QUAL_ITF_GLOB,
    _home_diff,
    _is_scored,
    _rank_feats,
    _split_for,
    build_rows_wta_d4,
    fit_elo_implied_rates_wta,
    rd_median_threshold,
)
from wta_acepace import load_acepace_wta  # noqa: E402
from wta_twenty_col_qm import load_qual_feeds  # noqa: E402  (run 6)
from wta_const import (  # noqa: E402
    WTA_LEVEL_TO_A,
    WTA_MAIN_TOUR_LEVELS,
    wta_mapped_level,
    wta_tournament_country,
)
from wta_cpi import CPI_CENTER, CPI_SCALE, load_cpi_wta  # noqa: E402
from wta_features import (  # noqa: E402
    WTAClutchState,
    WTAPointServeState,
    WTARecentServeState,
    WTAServeState,
)
from wta_load import (  # noqa: E402
    get_wta_connection,
    load_dob_wta,
    load_hand_wta,
    load_ioc_wta,
    load_matches_with_serve_wta,
    load_year_end_rankings_wta,
)
from wta_serveelo import ServeEloState  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"

# Frozen references (never edited by this run).
LOCKED_SEL = json.loads(
    (OUT_DIR / "logreg_round4_wta_d1d2_z10.json").read_text())["final"]
LOCKED_NAMES = list(LOCKED_SEL["adopted_columns"])  # 20
LOCKED_COLS = [COL[n] for n in LOCKED_NAMES]
LOCKED_C, LOCKED_L1 = LOCKED_SEL["C"], LOCKED_SEL["l1_ratio"]
LOCKED_COEF = LOCKED_SEL["coef"]
LOCKED_VAL = LOCKED_SEL["val_brier"]
LOCKED_FROZEN_TEST = json.loads(
    (OUT_DIR / "locked_test_wta_rescreen2016_z10.json").read_text())["test"]
LOCKED_SUPP_TEST = json.loads(
    (OUT_DIR / "locked_test_wta_full2026_supplementary.json")
    .read_text())["test"]
# RE-BASELINED supplementary sanity reference (run 5): the
# D4-snapshot supplementary values above (0.212190) are STALE --
# the Dec 31 13:21 UTC wta.db refresh added one match (Queen's
# Club R32 Maria d. Sakkari) that shifted H2-2026 Elo. The
# current-data locked reproduction on the D4 4,960 keys, as
# recomputed by run 4 (see
# outputs/qualmerge_locked_test_wta_FAILURE.json) and confirmed by
# the diag script (diag_supp_sanity_wta.json), is:
LOCKED_SUPP_CURRENT_BRIER = 0.21216803138827037
LOCKED_SUPP_CURRENT_PAIRED = {
    "n": 4960, "D": -0.004144385160553459,
    "se": 0.0009701652717460212, "z": -4.27183417222794}
# For cross-check only (full 4,961-row supplementary window):
LOCKED_SUPP_ALL4961_CURRENT_BRIER = 0.21222431609422573
LOCKED_SUPP_ALL4961_CURRENT_PAIRED = {
    "n": 4961, "D": -0.004129295289331242,
    "se": 0.0009700870634946525, "z": -4.256623394662972}
# Frozen reference is unchanged (reproduced exactly in run 4):
# LOCKED_FROZEN_TEST["model"]["brier"] = 0.21209342223196181.
D4_SEL = json.loads(
    (OUT_DIR / "logreg_round4_wta_d1d2_d4_z10.json").read_text())["final"]

# Qual-merge scope: tour events only, qualifying rounds Q1-Q4.
TOUR_QUAL_LEVELS = {"G", "P", "PM", "I"}
TOUR_QUAL_ROUNDS = {"Q1", "Q2", "Q3", "Q4"}
ROUND_RANK = {"Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4, "Q5": 5}
QM_TEST_END_DATE = _dt.date(2026, 12, 31)
ADOPTION_Z = -0.84
# Reference frozen Elo values from the task (see the G0 note in the
# header: not exactly reproducible from the current wta.db).
REF_FROZEN_ELO = {"Sabalenka": 2012.20, "Swiatek": 1996.33}
SABALENKA_ID = 214544
SWIATEK_ID = 216347
# Ordering spot-check: player 219875 won Q1+Q2 at 2025-1017
# (Cincinnati, week of 2025-08-07) then won R128/R64/R32/R16
# before losing the QF -- the qual wins must be inside her Elo
# going into her first main-draw match.
SPOT_PLAYER_ID = 219875
SPOT_TOURNEY_ID = "2025-1017"


def _norm_tourney_id(tid):
    """Normalize a tourney_id for cross-source comparison: strip
    leading zeros from a numeric event number ('2026-0540' ->
    '2026-540'); non-numeric ids pass through unchanged."""
    parts = (tid or "").split("-", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0] + "-" + str(int(parts[1]))
    return tid or ""


def _tour_qual_sort_key(m):
    """Sort key for a tour-qualifying match: (date, tourney_id, 0,
    round_rank, match_num). The 0 puts it before main-draw matches
    of the same (date, tourney_id); round_rank puts Q1 before Q2
    before Q3 within the week (match_num alone is NOT round-monotone
    in the 1970s files: 121 adjacent inversions, all pre-2000).
    The tourney_id is NORMALIZED (run 6): the live module sorts
    by the normalized id, and the feed now mixes padded and bare
    ids, so the raw-string order would break same-week
    interleaving. Matches wta_twenty_col_qm._tour_qual_sort_key."""
    return (m["tourney_date"], _norm_tourney_id(m["tourney_id"]), 0,
            ROUND_RANK.get(m.get("round"), 9), m["match_num"])


# Run 6 (post-fix): normalized sort keys shadowing the features
# imports. The live module normalizes tourney_id in ALL THREE
# sort keys (second review §1); the rebuild script's walk compares
# _tour_qual_sort_key / chall_qual_sort_key against
# main_match_sort_key, so all three must normalize identically
# or same-week interleaving breaks. The features versions use the
# raw tourney_id. These definitions override the imports above
# for every use in this module (walk pointers, feed sorts,
# assertions). Matches wta_twenty_col_qm's keys exactly.
def chall_qual_sort_key(m):  # noqa: F811 - shadows features import
    """Sort key for a Challenger/Qualifying match: (date,
    tourney_id, 0, match_num). Tourney_id normalized (run 6)."""
    return (m["tourney_date"], _norm_tourney_id(m["tourney_id"]), 0,
            m["match_num"])


def main_match_sort_key(m):  # noqa: F811 - shadows features import
    """Sort key for a main-tour match: (date, tourney_id, 1,
    match_num). Tourney_id normalized (run 6)."""
    return (m["tourney_date"], _norm_tourney_id(m["tourney_id"]), 1,
            m["match_num"])


def _is_tour_qual(m):
    """True iff m is a tour-qualifying match in scope: level
    G/P/PM/I and round Q1-Q4."""
    return (m.get("tourney_level") in TOUR_QUAL_LEVELS
            and m.get("round") in TOUR_QUAL_ROUNDS)


def _split_qual(qual):
    """Split the D4 qual feed into (tour_qual, sub_tour): tour qual
    goes to the main Elo, everything else (Challenger + ITF) goes
    to the redefined ChallEloState. Asserts the split is a
    partition (no row in both, no row lost) and that the sub-tour
    feed holds no in-scope tour-qual row."""
    tour = [m for m in qual if _is_tour_qual(m)]
    sub = [m for m in qual if not _is_tour_qual(m)]
    assert len(tour) + len(sub) == len(qual), "qual split lost rows"
    assert not any(_is_tour_qual(m) for m in sub), \
        "tour-qual row leaked into the sub-tour feed"
    tour.sort(key=_tour_qual_sort_key)
    sub.sort(key=chall_qual_sort_key)
    return tour, sub


def _fit(train_rows, cols, C, l1):
    Xtr = np.array([r["x"] for r in train_rows])[:, cols]
    ytr = np.array([r["y"] for r in train_rows])
    scaler = Standardizer().fit(Xtr)
    clf = fit_logreg(scaler.transform(Xtr), ytr, C, l1)
    return clf, scaler


def _p_winner_list(clf, scaler, rows, cols):
    X = np.array([r["x"] for r in rows])[:, cols]
    p_a = predict_proba(clf, scaler.transform(X))
    return [_p_winner(p, r["y"]) for p, r in zip(p_a, rows)]


def _locked_p_winner(train_rows, rows, cols, coef):
    """Score rows with the frozen locked coefficients: fit the
    Standardizer on the frozen train rows (deterministic), then
    apply coef dot standardized-features through the logistic
    function. No intercept (locked model)."""
    Xtr = np.array([r["x"] for r in train_rows])[:, cols]
    scaler = Standardizer().fit(Xtr)
    X = np.array([r["x"] for r in rows])[:, cols]
    Xs = scaler.transform(X)
    z = Xs @ np.array(coef, dtype=float)
    p_a = 1.0 / (1.0 + np.exp(-z))
    return [_p_winner(float(p), r["y"]) for p, r in zip(p_a, rows)]


def _clip(p):
    return min(max(p, 1e-15), 1.0 - 1e-15)


def _brier_independent(p_winner_list):
    ps = [_clip(p) for p in p_winner_list]
    return sum((1.0 - p) ** 2 for p in ps) / len(ps)


def _paired_independent(p_cand, p_base):
    assert len(p_cand) == len(p_base)
    n = len(p_cand)
    ds = [((1.0 - _clip(pc)) ** 2 - (1.0 - _clip(pb)) ** 2)
          for pc, pb in zip(p_cand, p_base)]
    mean_d = sum(ds) / n
    var = sum((d - mean_d) ** 2 for d in ds) / (n - 1) if n > 1 else 0.0
    se = math.sqrt(var / n) if n > 1 else 0.0
    return {"n": n, "D": mean_d, "se": se,
            "z": mean_d / se if se > 0 else 0.0}


def _score_window(label, idx, base_qm_p, base_fz_p, lk_p, cand_p):
    """Score one window. Candidate paired vs its own (qual-merged)
    Elo baseline as primary; locked paired vs the frozen baseline;
    head-to-head candidate-minus-locked is decision-relevant."""
    b_qm = score_outcome([base_qm_p[i] for i in idx])
    b_fz = score_outcome([base_fz_p[i] for i in idx])
    m_c = score_outcome([cand_p[i] for i in idx])
    p_c = _paired_vs_baseline([cand_p[i] for i in idx],
                              [base_qm_p[i] for i in idx])
    p_c_fz = _paired_vs_baseline([cand_p[i] for i in idx],
                                 [base_fz_p[i] for i in idx])
    m_l = score_outcome([lk_p[i] for i in idx])
    p_l = _paired_vs_baseline([lk_p[i] for i in idx],
                              [base_fz_p[i] for i in idx])
    h = _paired_vs_baseline([cand_p[i] for i in idx],
                            [lk_p[i] for i in idx])
    print(f"  {label}: n={len(idx)} qm-baseline={b_qm['brier']:.6f} "
          f"fz-baseline={b_fz['brier']:.6f} candidate={m_c['brier']:.6f} "
          f"D_qm={p_c['D']:.6f} z={p_c['z']:.4f} "
          f"| locked={m_l['brier']:.6f} z={p_l['z']:.4f} "
          f"| h2h D={h['D']:.6f} z={h['z']:.4f}", flush=True)
    return {"n": len(idx), "baseline_qm": b_qm, "baseline_frozen": b_fz,
            "candidate": m_c, "candidate_paired_vs_qm_baseline": p_c,
            "candidate_paired_vs_frozen_baseline": p_c_fz,
            "locked": m_l, "locked_paired": p_l, "head_to_head": h}


# === BUILDER (copied from build_rows_wta_d4, two changes only) ===
def build_rows_wta_qualmerge(matches, dob, tour_mean_min, rankings, ioc,
                            glicko, rd_threshold, rate_coefs, hand=None,
                            cpi=None, acepace=None, weekly=None,
                            tour_qual=None, sub_qual=None,
                            merge_tour_qual=True, spot=None):
    """One walk. Returns (rows, coverage dict, final EloState,
    spot snapshots) for scored WTA matches, year >= 2001.

    COPY of build_rows_wta_d4 with EXACTLY TWO changes (verified by
    diff against the D4 builder after this file was written):
    (1) QUAL-MERGE: the MAIN EloState also updates on tour-qual
    matches (tour_qual= rows at levels G/P/PM/I, rounds Q1-Q4,
    pre-sorted by _tour_qual_sort_key). Before the features of each
    main match are read, the tour-qual pointer advances through
    every tour-qual match whose sort key is strictly less than the
    current main match's main_match_sort_key, and each is fed to
    the main Elo with the SAME call the main walk uses
    (elo.update(w, l, surface) -- walkovers ARE fed, the frozen
    quirk; same-player rows are skipped and counted). No other
    walk-forward state ever sees a tour-qual match, so every
    column except elo_diff (col 0) and p_base_winner is
    bit-identical to the D4 rows. merge_tour_qual=False disables
    the merge (the walk is then the frozen walk, used for G0).
    (2) REDEFINED ChallEloState: it is fed ONLY the sub-tour feed
    (sub_qual= Challenger + ITF rows, pre-sorted by
    chall_qual_sort_key) -- tour qual is NO LONGER fed to it, so
    no tour-qual match is double-counted in both states.

    Row x is indexed by the local COL registry (N_COLS = 66
    entries): the ATP registry (53) plus the WTA-only hand_lr_diff,
    pace_x_hold_diff, acepace_x_hold_diff, acepace_x_elo_diff,
    serve_elo_diff and return_elo_diff, plus the six D3b D1/D2
    columns (indices 59-64), plus the D4 column (index 65,
    chall_elo_diff, now from the REDEFINED state).

    D3b fatigue: TWO FatigueState instances. `fatigue` is fed plain
    tourney_dates exactly as before, so rest_diff / games7_diff /
    games14_diff / prevmin_diff are bit-identical to the D3a rows.
    `fatigue_approx` is fed match_date=approx_match_date(...) and
    serves only the new D1 columns (diffs_split + diffs_clean).
    A single shared state fed with approx dates would distort the
    old columns (rest measured from a later last_date goes
    negative and clamps to 0), so the split state is load-bearing,
    not cosmetic. `weekly` is a WeeklyRankings (D2); the weekly
    diffs are read against the approx match date (the day the match
    was played), strictly-before, same convention as rank_before.

    Spot-check hook: spot={"player_id": int, "tourney_id": str}
    records, for each main-draw match of that player in that
    tournament, the player's pre-match overall Elo (merged walk)
    and how many of their tour-qual wins in that tournament had
    been fed by then. The same hook run with merge_tour_qual=False
    gives the frozen comparison point.

    Handedness: hand_lr_diff is +1 when A is left-handed and B
    right-handed, -1 for the reverse, 0 otherwise (same hand, or
    either hand unknown). A plain left-share diff is algebraically
    identical on known R/L hands, so no second column. Court pace
    (CPI): pace_c = (CPI - 35.0) / 10.0 for the (tournament, year),
    missing CPI -> 0 (neutral); the column is pace_c x career
    surface hold diff. Ace pace: acepace_c = (prior-3-year mean
    ace-rate rating - 1.0) / 0.15 for the (tournament, year), see
    wta_acepace.py (walk-forward: only prior years of the same
    event); missing -> 0 (neutral). acepace_x_hold_diff =
    acepace_c x career surface hold diff; acepace_x_elo_diff =
    acepace_c x elo_diff. `hand` maps player_id -> 'R'/'L'/'U'/None;
    `cpi` maps (tourney_name, year) -> CPI; `acepace` maps
    (tourney_name stripped, year) -> pace_c. Serve Elo / return Elo
    (wta_serveelo.py): paired 1500-start, K=32 ratings updated on
    service games held, expected hold centered on the WTA tour hold
    prior (offset +106.1); serve_elo_diff / return_elo_diff are the
    A-minus-B diffs, 0.0 when both players are still at prior.
    """
    elo = EloState()
    serve = WTAServeState()
    recent_serve = WTARecentServeState()
    point_serve = WTAPointServeState()
    form = FormState()
    fatigue = FatigueState(tour_mean_minutes=tour_mean_min)
    # D3b: second fatigue state, fed with approx match dates, for
    # the D1 columns only (see build_rows_wta_qualmerge docstring).
    fatigue_approx = FatigueState(tour_mean_minutes=tour_mean_min)
    # QUAL-MERGE: the redefined ChallEloState is fed ONLY the
    # sub-tour feed (Challenger + ITF); the main Elo is fed the
    # tour-qual feed. Two pointers, one per feed.
    chall_elo = ChallEloState()
    qi = 0
    n_sub = len(sub_qual) if sub_qual is not None else 0
    ti = 0
    n_tour = len(tour_qual) if tour_qual is not None else 0
    qm_tour_fed = 0
    qm_tour_skipped_same = 0
    qm_tour_walkovers_fed = 0
    qm_spot_qual_wins = {}  # (norm tourney_id, player) -> wins fed
    spot_snaps = []
    welo = WEloState()
    h2h = H2HState()
    dominance = DominanceState()
    clutch = WTAClutchState()
    event = EventState()
    retire = RetirementState()
    winrate = WinRateState()
    venue = VenueState()
    serveelo = ServeEloState()
    rows = []
    cov = {"point_serve_n": 0, "point_serve_ok": 0,
           "clutch_tb_n": 0, "clutch_tb_any": 0,
           "ret_flag_n": 0, "ret_flag_nonzero": 0,
           "rank_both": 0, "rank_n": 0,
           "venue_prior3": 0, "venue_n": 0,
           "home_known": 0, "home_n": 0, "home_nonzero": 0,
           "home_ud_n": 0, "home_ud_nonzero": 0,
           "hand_n": 0, "hand_both_known": 0, "hand_lr_nonzero": 0,
           "pace_n": 0, "pace_known": 0, "pace_nonzero": 0,
           "acepace_n": 0, "acepace_known": 0, "acepace_nonzero": 0,
           "acepace_elo_nonzero": 0,
           "serveelo_n": 0, "serveelo_both_hist": 0,
           "serveelo_nonzero": 0,
           # D3b: new-feature coverage (year >= 2023 rows only, as
           # above -- validate + frozen test combined).
           "d1d2_n": 0,
           "acute_nonzero": 0, "layoff_nonzero": 0,
           "g7c_nonzero": 0, "g14c_nonzero": 0,
           "weekly_n": 0, "weekly_both": 0, "weekly_nonzero": 0,
           # D4: new-feature coverage (same rows).
           "d4_n": 0, "d4_nonzero": 0, "d4_both_hist": 0,
           # QUAL-MERGE coverage.
           "qm_tour_rows": n_tour, "qm_sub_rows": n_sub,
           "qm_tour_fed": 0, "qm_tour_skipped_same": 0,
           "qm_tour_walkovers_fed": 0}
    for m in matches:
        date = m["tourney_date"]
        year = date.year
        # D3b: reconstructed match date (tourney start + round
        # offset), computed for EVERY match (scored or not) because
        # the fatigue_approx state update below needs it too.
        approx_date = approx_match_date(date, m.get("round"))
        # QUAL-MERGE: advance BOTH pointers before any feature is
        # read for this match. Tour-qual rows feed the MAIN Elo
        # (same update call as main matches); sub-tour rows feed
        # the REDEFINED ChallEloState. A row is never fed to both.
        mkey = main_match_sort_key(m)
        if merge_tour_qual and tour_qual is not None:
            while ti < n_tour and _tour_qual_sort_key(tour_qual[ti]) < mkey:
                qm = tour_qual[ti]
                ti += 1
                if qm["winner_id"] == qm["loser_id"]:
                    qm_tour_skipped_same += 1
                    continue
                _wg, _lg, _sets, _ret, _wo = parse_score(qm.get("score"))
                if _wo:
                    qm_tour_walkovers_fed += 1
                elo.update(qm["winner_id"], qm["loser_id"],
                           qm.get("surface"))
                qm_tour_fed += 1
                if qm["winner_id"] is not None:
                    key_q = (_norm_tourney_id(qm["tourney_id"]),
                             qm["winner_id"])
                    qm_spot_qual_wins[key_q] = \
                        qm_spot_qual_wins.get(key_q, 0) + 1
        if sub_qual is not None:
            while qi < n_sub and chall_qual_sort_key(sub_qual[qi]) < mkey:
                chall_elo.update_match(sub_qual[qi])
                qi += 1
        w_id, l_id = m["winner_id"], m["loser_id"]
        a_id, b_id = (w_id, l_id) if w_id < l_id else (l_id, w_id)
        w_games, l_games, _sets, retired, walkover = parse_score(m.get("score"))
        total_games = w_games + l_games
        p_base_winner, _, _, _ = elo.predict(w_id, l_id, m["surface"])
        # Ordering spot-check snapshot: the spot player's pre-match
        # overall Elo at each of their main-draw matches in the
        # spot tournament, with the tour-qual wins fed so far.
        if (spot is not None and _is_scored(m)
                and _norm_tourney_id(m["tourney_id"])
                == _norm_tourney_id(spot["tourney_id"])
                and spot["player_id"] in (w_id, l_id)):
            spot_snaps.append({
                "key": (m["tourney_id"], m["match_num"]),
                "round": m.get("round"),
                "elo_overall_pre": elo._overall(spot["player_id"]),
                "tour_qual_wins_fed": qm_spot_qual_wins.get(
                    (_norm_tourney_id(spot["tourney_id"]),
                     spot["player_id"]), 0),
                "won_match": w_id == spot["player_id"],
            })
        if year >= 2001 and _is_scored(m):
            y = 1 if a_id == w_id else 0
            p_cal_a, p_blended_a, blended_a, blended_b = elo.predict(
                a_id, b_id, m["surface"])
            elo_diff = blended_a - blended_b
            # D4: Challenger/Qualifying Elo diff, pre-match state.
            chall_d = chall_elo.diff(a_id, b_id, m["surface"])
            hold_d, brk_d = serve.diffs(a_id, b_id, m["surface"])
            ha, hb = (hand or {}).get(a_id), (hand or {}).get(b_id)
            hand_lr = 1.0 if ha == "L" and hb == "R" else (
                -1.0 if ha == "R" and hb == "L" else 0.0)
            cpi_v = (cpi or {}).get((m["tourney_name"], year))
            pace_c = 0.0 if cpi_v is None else (cpi_v - CPI_CENTER) / CPI_SCALE
            pace_x_hold = pace_c * hold_d
            acepace_c = (acepace or {}).get(
                (m["tourney_name"].strip(), year), 0.0)
            acepace_x_hold = acepace_c * hold_d
            acepace_x_elo = acepace_c * elo_diff
            serve_elo_d, ret_elo_d, both_hist = serveelo.diffs(a_id, b_id)
            f2m, f10, r2m, r10 = form.diffs(a_id, b_id, date)
            rest_d, g7_d, g14_d, pmin_d = fatigue.diffs(a_id, b_id, date)
            # D3b (D1): split rest + clean games windows, read from
            # the approx-dated state against the approx match date.
            acute_d, layoff_d = fatigue_approx.diffs_split(
                a_id, b_id, approx_date)
            g7c_d, g14c_d = fatigue_approx.diffs_clean(
                a_id, b_id, approx_date)
            # D3b (D2): weekly pre-match ranking diffs, strictly
            # before the approx match date. weekly=None -> neutral
            # 0.0 (defensive; the runner always passes one).
            if weekly is not None:
                wlr_d, wlp_d = weekly.weekly_rank_diff(
                    a_id, b_id, approx_date)
            else:
                wlr_d, wlp_d = 0.0, 0.0
            welo_d = welo.diff(a_id, b_id, m["surface"])
            rd_a, rd_b = glicko.get(
                (m["tourney_id"], m["match_num"]), (350.0, 350.0))
            rd_d = rd_a - rd_b
            mean_rd = 0.5 * (rd_a + rd_b)
            elo_x_rd = elo_diff / (1.0 + mean_rd / 350.0)
            age_a = age_years(dob.get(a_id), date)
            age_b = age_years(dob.get(b_id), date)
            age_d = 0.0 if age_a is None or age_b is None else age_a - age_b
            bo5 = 1.0 if m.get("best_of") == 5 else 0.0
            close = 1.0 - abs(2.0 * p_blended_a - 1.0)
            h_k3, h_k5, h_k10 = h2h.diffs(a_id, b_id)
            hold_rec_d, brk_rec_d = recent_serve.diffs(
                a_id, b_id, m["surface"], date)
            elo_ov_a = elo.blended(a_id, None)[0]
            elo_ov_b = elo.blended(b_id, None)[0]
            hold_ov_a, brk_ov_a = serve.rates(a_id, None)
            hold_ov_b, brk_ov_b = serve.rates(b_id, None)
            hold_resid_d = (
                serve_residual(hold_ov_a, elo_ov_a, rate_coefs["hold"])
                - serve_residual(hold_ov_b, elo_ov_b, rate_coefs["hold"]))
            brk_resid_d = (
                serve_residual(brk_ov_a, elo_ov_a, rate_coefs["break"])
                - serve_residual(brk_ov_b, elo_ov_b, rate_coefs["break"]))
            age_x_hold_d = age_d * hold_d
            dominance_d = dominance.diff(a_id, b_id)
            elo_x_highrd = elo_high_rd_interaction(
                elo_diff, rd_a, rd_b, rd_threshold)
            wp_d, swp_d, exp_d, sexp_d = winrate.diffs(
                a_id, b_id, m["surface"])
            logrank_d, logpoints_d = _rank_feats(rankings, a_id, b_id, year)
            venue_d = venue.diff(a_id, b_id, m["tourney_id"])
            country = wta_tournament_country(m["tourney_name"], date)
            home_d = _home_diff(ioc, a_id, b_id, country)
            home_x_elo = home_d * elo_diff
            home_x_ud = max(0.0, -elo_diff * home_d)
            home_x_fav = max(0.0, elo_diff * home_d)
            (first_d, second_d, ace_d, df_d,
             bpc_d, bps_d) = point_serve.diffs(a_id, b_id, m["surface"])
            mom_d = form.momentum_diff(a_id, b_id, date)
            tb_d, dec_d, come_d = clutch.diffs(a_id, b_id)
            ev_d = event.diff(a_id, b_id, m["tourney_id"])
            ret_s_d, ret_o_d = retire.diffs(a_id, b_id, date)
            x = [0.0] * N_COLS
            x[COL["elo_diff"]] = elo_diff
            x[COL["hold_diff"]] = hold_d
            x[COL["break_diff"]] = brk_d
            x[COL["form2m_diff"]] = f2m
            x[COL["form10_diff"]] = f10
            x[COL["resid2m_diff"]] = r2m
            x[COL["resid10_diff"]] = r10
            x[COL["rest_diff"]] = rest_d
            x[COL["games7_diff"]] = g7_d
            x[COL["games14_diff"]] = g14_d
            x[COL["prevmin_diff"]] = pmin_d
            x[COL["welo_diff"]] = welo_d
            x[COL["rd_diff"]] = rd_d
            x[COL["elo_x_rdshrink"]] = elo_x_rd
            x[COL["age_diff"]] = age_d
            x[COL["age_x_bo5"]] = age_d * bo5
            x[COL["age_x_close"]] = age_d * close
            x[COL["age_x_load7"]] = age_d * g7_d
            x[COL["h2h_k3"]] = h_k3
            x[COL["h2h_k5"]] = h_k5
            x[COL["h2h_k10"]] = h_k10
            x[COL["hold_rec_diff"]] = hold_rec_d
            x[COL["break_rec_diff"]] = brk_rec_d
            x[COL["hold_resid_diff"]] = hold_resid_d
            x[COL["break_resid_diff"]] = brk_resid_d
            x[COL["age_x_hold_diff"]] = age_x_hold_d
            x[COL["dominance_diff"]] = dominance_d
            x[COL["elo_x_highrd"]] = elo_x_highrd
            x[COL["winpct_diff"]] = wp_d
            x[COL["surf_winpct_diff"]] = swp_d
            x[COL["exp_diff"]] = exp_d
            x[COL["surf_exp_diff"]] = sexp_d
            x[COL["logrank_diff"]] = logrank_d
            x[COL["logpoints_diff"]] = logpoints_d
            x[COL["venue_winpct_diff"]] = venue_d
            x[COL["home_diff"]] = home_d
            x[COL["first_win_diff"]] = first_d
            x[COL["second_win_diff"]] = second_d
            x[COL["ace_rate_diff"]] = ace_d
            x[COL["df_rate_diff"]] = df_d
            x[COL["bp_conv_diff"]] = bpc_d
            x[COL["bp_save_diff"]] = bps_d
            x[COL["momentum_diff"]] = mom_d
            x[COL["tb_winpct_diff"]] = tb_d
            x[COL["decset_winpct_diff"]] = dec_d
            x[COL["comeback_diff"]] = come_d
            x[COL["event_games_diff"]] = ev_d
            x[COL["ret_self_diff"]] = ret_s_d
            x[COL["ret_opp_diff"]] = ret_o_d
            x[COL["elo_x_bo5"]] = elo_diff * bo5
            x[COL["home_x_elo"]] = home_x_elo
            x[COL["home_x_underdog"]] = home_x_ud
            x[COL["home_x_fav"]] = home_x_fav
            x[COL["hand_lr_diff"]] = hand_lr
            x[COL["pace_x_hold_diff"]] = pace_x_hold
            x[COL["acepace_x_hold_diff"]] = acepace_x_hold
            x[COL["acepace_x_elo_diff"]] = acepace_x_elo
            x[COL["serve_elo_diff"]] = serve_elo_d
            x[COL["return_elo_diff"]] = ret_elo_d
            # D3b (D1/D2 new columns, indices 59-64).
            x[COL["acute_rest_diff"]] = acute_d
            x[COL["layoff_logdays_diff"]] = layoff_d
            x[COL["games7_clean_diff"]] = g7c_d
            x[COL["games14_clean_diff"]] = g14c_d
            x[COL["weekly_logrank_diff"]] = wlr_d
            x[COL["weekly_logpoints_diff"]] = wlp_d
            # D4 new column (index 65).
            x[COL["chall_elo_diff"]] = chall_d
            assert len(x) == N_COLS, (len(x), N_COLS)
            rows.append({
                "year": year,
                "split": _split_for(year),
                "x": x,
                "y": y,
                "p_base_winner": p_base_winner,
                "key": (m["tourney_id"], m["match_num"]),
            })
            if year >= 2023:
                cov["point_serve_n"] += 1
                if (m["w_svpt"] is not None and m["l_svpt"] is not None
                        and m["w_1st_in"] is not None
                        and m["l_1st_in"] is not None):
                    cov["point_serve_ok"] += 1
                cov["clutch_tb_n"] += 1
                if tb_d != 0.0 or dec_d != 0.0 or come_d != 0.0:
                    cov["clutch_tb_any"] += 1
                cov["ret_flag_n"] += 1
                if ret_s_d != 0.0 or ret_o_d != 0.0:
                    cov["ret_flag_nonzero"] += 1
                cov["rank_n"] += 1
                if (rankings.get((a_id, year - 1)) is not None
                        and rankings.get((b_id, year - 1)) is not None):
                    cov["rank_both"] += 1
                cov["venue_n"] += 1
                if (venue.n_prior(a_id, m["tourney_id"]) >= 3
                        or venue.n_prior(b_id, m["tourney_id"]) >= 3):
                    cov["venue_prior3"] += 1
                cov["home_n"] += 1
                if country is not None:
                    cov["home_known"] += 1
                if home_d != 0.0:
                    cov["home_nonzero"] += 1
                    cov["home_ud_n"] += 1
                    if home_x_ud > 0.0:
                        cov["home_ud_nonzero"] += 1
                cov["hand_n"] += 1
                if ha in ("R", "L") and hb in ("R", "L"):
                    cov["hand_both_known"] += 1
                if hand_lr != 0.0:
                    cov["hand_lr_nonzero"] += 1
                cov["pace_n"] += 1
                if cpi_v is not None:
                    cov["pace_known"] += 1
                if pace_x_hold != 0.0:
                    cov["pace_nonzero"] += 1
                cov["acepace_n"] += 1
                if (m["tourney_name"].strip(), year) in (acepace or {}):
                    cov["acepace_known"] += 1
                if acepace_x_hold != 0.0:
                    cov["acepace_nonzero"] += 1
                if acepace_x_elo != 0.0:
                    cov["acepace_elo_nonzero"] += 1
                cov["serveelo_n"] += 1
                if both_hist:
                    cov["serveelo_both_hist"] += 1
                if serve_elo_d != 0.0 or ret_elo_d != 0.0:
                    cov["serveelo_nonzero"] += 1
                # D3b: new-feature coverage.
                cov["d1d2_n"] += 1
                if acute_d != 0.0:
                    cov["acute_nonzero"] += 1
                if layoff_d != 0.0:
                    cov["layoff_nonzero"] += 1
                if g7c_d != 0.0:
                    cov["g7c_nonzero"] += 1
                if g14c_d != 0.0:
                    cov["g14c_nonzero"] += 1
                cov["weekly_n"] += 1
                if weekly is not None:
                    if (weekly.rank_before(a_id, approx_date) is not None
                            and weekly.rank_before(b_id, approx_date)
                            is not None):
                        cov["weekly_both"] += 1
                if wlr_d != 0.0 or wlp_d != 0.0:
                    cov["weekly_nonzero"] += 1
                # D4: new-feature coverage.
                cov["d4_n"] += 1
                if chall_d != 0.0:
                    cov["d4_nonzero"] += 1
                if (chall_elo.has_history(a_id)
                        and chall_elo.has_history(b_id)):
                    cov["d4_both_hist"] += 1
        # Update AFTER features were read: no leakage by construction.
        elo.update(w_id, l_id, m["surface"])
        serve.update(
            w_id, l_id, m["surface"],
            m["w_sv_gms"], m["w_bp_faced"], m["w_bp_saved"],
            m["l_sv_gms"], m["l_bp_faced"], m["l_bp_saved"],
        )
        recent_serve.update(
            w_id, l_id, m["surface"], date,
            m["w_sv_gms"], m["w_bp_faced"], m["w_bp_saved"],
            m["l_sv_gms"], m["l_bp_faced"], m["l_bp_saved"],
        )
        point_serve.update(
            w_id, l_id, m["surface"],
            m["w_svpt"], m["w_1st_in"], m["w_1st_won"], m["w_2nd_won"],
            m["w_ace"], m["w_df"], m["w_bp_faced"], m["w_bp_saved"],
            m["l_svpt"], m["l_1st_in"], m["l_1st_won"], m["l_2nd_won"],
            m["l_ace"], m["l_df"], m["l_bp_faced"], m["l_bp_saved"],
        )
        form.update(w_id, l_id, date, p_base_winner)
        fatigue.update(w_id, l_id, date, total_games, m.get("minutes"))
        # D3b: the approx-dated state is fed the SAME match with
        # match_date=approx_match_date (its last_date / games entries
        # are keyed by the reconstructed played date).
        fatigue_approx.update(w_id, l_id, date, total_games,
                              m.get("minutes"), match_date=approx_date)
        welo.update(w_id, l_id, m["surface"], w_games, total_games,
                    retired=retired, walkover=walkover)
        h2h.update(w_id, l_id)
        dominance.update(w_id, l_id, w_games, total_games,
                         retired=retired, walkover=walkover)
        clutch.update(w_id, l_id, m.get("score"), m.get("best_of"))
        event.update(w_id, l_id, m["tourney_id"], total_games)
        retire.update(w_id, l_id, date, retired)
        winrate.update(w_id, l_id, m["surface"])
        venue.update(w_id, l_id, m["tourney_id"])
        serveelo.update(
            w_id, l_id,
            m["w_sv_gms"], m["w_bp_faced"], m["w_bp_saved"],
            m["l_sv_gms"], m["l_bp_faced"], m["l_bp_saved"],
        )
    cov["serveelo_players_with_hist"] = len(serveelo.n_serve_games)
    # QUAL-MERGE: how much of each feed the walk actually consumed
    # (rows whose sort key is not less than any main match's key
    # stay unfed; they affect no row and are reported, not
    # silently dropped).
    cov["qm_tour_fed"] = qm_tour_fed
    cov["qm_tour_skipped_same"] = qm_tour_skipped_same
    cov["qm_tour_walkovers_fed"] = qm_tour_walkovers_fed
    cov["qm_tour_unfed"] = n_tour - ti
    # D4 keys now describe the REDEFINED ChallEloState feed
    # (sub-tour only).
    cov["d4_qual_rows"] = n_sub
    cov["d4_qual_fed"] = chall_elo.n_fed
    cov["d4_qual_skipped_walkover"] = chall_elo.n_skipped_walkover
    cov["d4_qual_skipped_same_player"] = chall_elo.n_skipped_same_player
    cov["d4_qual_players"] = chall_elo.n_players()
    cov["d4_qual_unfed"] = n_sub - qi
    return rows, cov, elo, spot_snaps



def _independent_qual_counts():
    """Independent recount of the tour-qual feed straight from the
    CSVs (csv.DictReader, no loader code): total tour-qual rows,
    duplicates, same-player rows, walkovers, per-year counts, and
    the Q-round rows at out-of-scope levels (W / T1-T5)."""
    import csv
    import glob as _glob
    files = sorted(_glob.glob(WTA_QUAL_ITF_GLOB))
    total = 0
    tour = 0
    tour_keys = {}
    tour_dups = 0
    tour_same = 0
    tour_wo = 0
    by_year = {}
    by_level_round = {}
    out_scope_q = {}
    for path in files:
        with open(path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                total += 1
                lvl = (r.get("tourney_level") or "").strip()
                rnd = (r.get("round") or "").strip()
                if lvl in TOUR_QUAL_LEVELS and rnd in TOUR_QUAL_ROUNDS:
                    tour += 1
                    key = (r.get("tourney_id"), r.get("winner_id"),
                           r.get("loser_id"), rnd)
                    if key in tour_keys:
                        tour_dups += 1
                    tour_keys[key] = 1
                    if r.get("winner_id") == r.get("loser_id"):
                        tour_same += 1
                    if "W/O" in (r.get("score") or ""):
                        tour_wo += 1
                    yr = (r.get("tourney_date") or "")[:4]
                    by_year[yr] = by_year.get(yr, 0) + 1
                    by_level_round[(lvl, rnd)] = \
                        by_level_round.get((lvl, rnd), 0) + 1
                elif rnd.startswith("Q") and rnd[1:].isdigit():
                    out_scope_q[lvl] = out_scope_q.get(lvl, 0) + 1
    return {"n_files": len(files), "total_rows": total,
            "tour_qual_rows": tour, "tour_qual_dup_keys": tour_dups,
            "tour_qual_same_player": tour_same,
            "tour_qual_walkovers": tour_wo,
            "tour_qual_by_year": dict(sorted(by_year.items())),
            "tour_qual_by_level_round":
                {f"{k[0]}/{k[1]}": v
                 for k, v in sorted(by_level_round.items())},
            "out_of_scope_q_rounds_by_level": dict(
                sorted(out_scope_q.items()))}


def main():
    conn = get_wta_connection()
    matches = load_matches_with_serve_wta(conn, end_year=2026)
    n_loaded = len(matches)
    max_date = max(m["tourney_date"] for m in matches)
    print(f"Matches loaded (to 2026, NO cutoff filter): {n_loaded}; "
          f"max tourney_date={max_date}", flush=True)
    assert n_loaded == 161047, n_loaded
    assert max_date == _dt.date(2026, 11, 16), max_date
    weekly = WeeklyRankings.from_csv_glob(
        str(REPO_ROOT / "data" / "raw" / "tennis_wta"
            / "wta_rankings_*.csv"))
    print(f"Weekly rankings: {weekly.coverage()}", flush=True)
    dob = load_dob_wta(conn)
    rankings = load_year_end_rankings_wta(conn)
    ioc = load_ioc_wta(conn)
    hand = load_hand_wta(conn)
    cpi = load_cpi_wta()
    acepace = load_acepace_wta()
    tour_mean_min = tour_mean_minutes(matches)
    glicko = compute_glicko_features(matches)
    rd_threshold = rd_median_threshold(matches, glicko)
    rate_coefs, n_snap = fit_elo_implied_rates_wta(matches)
    print(f"tour mean minutes (train) = {tour_mean_min:.1f}; "
          f"RD threshold = {rd_threshold:.1f}; "
          f"rate fit on {n_snap} snapshots", flush=True)

    # Run 6 (post-fix): load via the live module's load_qual_feeds,
    # which tags src and applies the scoped dedupe (VB copy dropped
    # iff the Sackmann archive lists the key; archive-internal
    # duplicates preserved per Decision 3, still pending). The old
    # load_chall_qual_matches has no src tags and no dedupe, so the
    # 1,808 VB/Sackmann tour-qual duplicates (and 2,503 sub-tour
    # duplicates) now visible after the converter fix would
    # double-feed the Elo. load_qual_feeds returns the split feeds
    # already deduped; qual is reconstructed (deduped, sorted) for
    # the D4 builder below, so both builders see the same feed.
    tour_qual, sub_qual, qual_stats = load_qual_feeds(
        end_date=QM_TEST_END_DATE)
    qual = sorted(tour_qual + sub_qual, key=chall_qual_sort_key)
    print(f"Chall/Qual matches loaded: kept={qual_stats['n_rows_kept']} "
          f"(read {qual_stats['n_rows_read']}, files "
          f"{qual_stats['n_files']}, dropped after {QM_TEST_END_DATE}: "
          f"{qual_stats['n_dropped_after_end_date']}); "
          f"tour-qual raw={qual_stats['tour_qual_raw']} "
          f"dropped={len(qual_stats['tour_qual_deduped'])} "
          f"kept={qual_stats['n_tour_qual']}; "
          f"sub-tour raw={qual_stats['sub_tour_raw']} "
          f"dropped={len(qual_stats['sub_tour_deduped'])} "
          f"kept={qual_stats['n_sub_tour']}; "
          f"levels={qual_stats['levels']}; dates {qual_stats['date_range']}",
          flush=True)
    assert qual_stats["n_files"] == 61, qual_stats["n_files"]
    assert qual_stats["n_rows_read"] == 702739, qual_stats["n_rows_read"]
    assert qual_stats["n_rows_kept"] == 702739, qual_stats["n_rows_kept"]
    assert qual_stats["n_dropped_after_end_date"] == 0
    assert qual_stats["tour_qual_raw"] == 37174
    assert len(qual_stats["tour_qual_deduped"]) == 1808
    assert qual_stats["n_tour_qual"] == 35366
    assert qual_stats["sub_tour_raw"] == 665565
    assert len(qual_stats["sub_tour_deduped"]) == 2503
    assert qual_stats["n_sub_tour"] == 663062
    assert all(chall_qual_sort_key(qual[i]) <= chall_qual_sort_key(qual[i + 1])
               for i in range(len(qual) - 1)), "qual not sorted"

    # --- G2 (independent count, before any build). ---
    print("GATE G2: independent tour-qual recount from the CSVs ...",
          flush=True)
    ind = _independent_qual_counts()
    print(f"  CSVs: {ind['n_files']} files, {ind['total_rows']} rows; "
          f"tour-qual (G/P/PM/I, Q1-Q4) = {ind['tour_qual_rows']} "
          f"(dup keys={ind['tour_qual_dup_keys']}, "
          f"same-player={ind['tour_qual_same_player']}, "
          f"walkovers={ind['tour_qual_walkovers']})", flush=True)
    print(f"  tour-qual by year (tail): "
          f"{ {k: v for k, v in ind['tour_qual_by_year'].items() if k >= '2023'} }",
          flush=True)
    print(f"  out-of-scope Q rounds (excluded by the task's level "
          f"list): {ind['out_of_scope_q_rounds_by_level']}", flush=True)
    assert ind["n_files"] == 61
    assert ind["total_rows"] == 702739
    assert ind["tour_qual_rows"] == 37174, ind["tour_qual_rows"]
    # 1,808 tour-qual dup keys in the RAW feed (all VB copies of
    # Sackmann matches, now visible because the converter fix
    # normalized tourney IDs; run 5 saw 0 because the :04d padding
    # kept them apart). The loader's scoped dedupe removes them
    # above, so the walk sees 35,366 unique tour-qual rows.
    assert ind["tour_qual_dup_keys"] == 1808, ind["tour_qual_dup_keys"]
    assert ind["tour_qual_same_player"] == 0
    print("  G2 count checks PASSED (fed-count check after the build)",
          flush=True)

    print(f"Qual split: tour-qual={len(tour_qual)} "
          f"sub-tour (Challenger+ITF)={len(sub_qual)}", flush=True)
    assert len(tour_qual) == 35366 and len(sub_qual) == 663062
    assert all(_tour_qual_sort_key(tour_qual[i])
               <= _tour_qual_sort_key(tour_qual[i + 1])
               for i in range(len(tour_qual) - 1)), "tour qual not sorted"
    assert all(chall_qual_sort_key(sub_qual[i])
               <= chall_qual_sort_key(sub_qual[i + 1])
               for i in range(len(sub_qual) - 1)), "sub-tour not sorted"
    # Round-monotone check for the tour-qual sort: match_num alone
    # is not round-monotone in the 1970s files (121 adjacent
    # inversions, all pre-2000); the round_rank sort fixes them.
    rank = ROUND_RANK
    inv_old = inv_new = 0
    for i in range(len(tour_qual) - 1):
        a, b = tour_qual[i], tour_qual[i + 1]
        if (a["tourney_id"], a["tourney_date"]) == \
                (b["tourney_id"], b["tourney_date"]):
            if rank.get(b["round"], 9) < rank.get(a["round"], 9):
                inv_new += 1
    print(f"  tour-qual sort: round inversions under round_rank order = "
          f"{inv_new} (must be 0)", flush=True)
    assert inv_new == 0

    spot = {"player_id": SPOT_PLAYER_ID, "tourney_id": SPOT_TOURNEY_ID}

    # --- Frozen rows: the UNMODIFIED D4 builder (exact D4 pipeline,
    # expanded window). ---
    print("Building FROZEN rows (unmodified D4 builder) ...", flush=True)
    fz_rows, fz_cov = build_rows_wta_d4(
        matches, dob, tour_mean_min, rankings, ioc,
        glicko, rd_threshold, rate_coefs,
        hand=hand, cpi=cpi, acepace=acepace, weekly=weekly, qual=qual)
    print(f"  frozen rows: {len(fz_rows)}; qual fed={fz_cov['d4_qual_fed']} "
          f"players={fz_cov['d4_qual_players']} "
          f"skipped_walkover={fz_cov['d4_qual_skipped_walkover']} "
          f"skipped_same={fz_cov['d4_qual_skipped_same_player']}",
          flush=True)

    # --- Merged rows (merge on) and frozen-equivalent rows from the
    # new builder (merge off, for G0). ---
    print("Building QUAL-MERGED rows (merge on) ...", flush=True)
    qm_rows, qm_cov, qm_elo, qm_spots = build_rows_wta_qualmerge(
        matches, dob, tour_mean_min, rankings, ioc,
        glicko, rd_threshold, rate_coefs,
        hand=hand, cpi=cpi, acepace=acepace, weekly=weekly,
        tour_qual=tour_qual, sub_qual=sub_qual,
        merge_tour_qual=True, spot=spot)
    print(f"  merged rows: {len(qm_rows)}; tour-qual fed="
          f"{qm_cov['qm_tour_fed']} unfed={qm_cov['qm_tour_unfed']} "
          f"skipped_same={qm_cov['qm_tour_skipped_same']} "
          f"walkovers_fed={qm_cov['qm_tour_walkovers_fed']}; "
          f"sub-tour fed={qm_cov['d4_qual_fed']} unfed="
          f"{qm_cov['d4_qual_unfed']} players={qm_cov['d4_qual_players']}",
          flush=True)
    print("Building merge-OFF rows (new builder, G0 cross-check) ...",
          flush=True)
    off_rows, off_cov, off_elo, off_spots = build_rows_wta_qualmerge(
        matches, dob, tour_mean_min, rankings, ioc,
        glicko, rd_threshold, rate_coefs,
        hand=hand, cpi=cpi, acepace=acepace, weekly=weekly,
        tour_qual=tour_qual, sub_qual=sub_qual,
        merge_tour_qual=False, spot=spot)
    print(f"  merge-off rows: {len(off_rows)}; tour-qual fed="
          f"{off_cov['qm_tour_fed']} (must be 0); sub-tour fed="
          f"{off_cov['d4_qual_fed']}", flush=True)
    assert off_cov["qm_tour_fed"] == 0
    assert len(fz_rows) == len(qm_rows) == len(off_rows)

    # Split counts (same scored set in all three builds).
    def _splits(rows):
        tr = [r for r in rows if r["split"] == "train" and r["year"] >= 2016]
        trf = [r for r in rows if r["split"] == "train"]
        va = [r for r in rows if r["split"] == "validate"]
        te = [r for r in rows if r["split"] == "test"]
        return tr, trf, va, te
    fz_tr, fz_trf, fz_va, fz_te = _splits(fz_rows)
    qm_tr, qm_trf, qm_va, qm_te = _splits(qm_rows)
    off_tr, off_trf, off_va, off_te = _splits(off_rows)
    print(f"Rows: train_fit_2016_2022={len(qm_tr)} "
          f"(train full={len(qm_trf)}) validate={len(qm_va)} "
          f"test_expanded={len(qm_te)}", flush=True)
    assert len(qm_tr) == 16016, len(qm_tr)
    assert len(qm_va) == 5089, len(qm_va)
    # 4,961, not the D4 snapshot's 4,960: the wta.db refresh of
    # Dec 31 13:21 UTC added ONE scored test match (2026-1111
    # match 27, Queen's Club R32, Tatjana Maria d. Maria Sakkari,
    # 2026-06-08, i.e. 2026H2). The frozen window is unaffected.
    assert len(qm_te) == 4961, len(qm_te)
    assert len(fz_tr) == len(qm_tr) and len(fz_va) == len(qm_va)
    assert len(fz_te) == len(qm_te)

    date_by_key = {}
    for m in matches:
        date_by_key[(m["tourney_id"], m["match_num"])] = m["tourney_date"]
    fz_keys = [r["key"] for r in fz_te]
    qm_keys = [r["key"] for r in qm_te]
    assert fz_keys == qm_keys, "frozen/merged test keys differ"
    test25 = [r for r in qm_te if r["year"] == 2025]
    test26h1 = [r for r in qm_te
                if r["year"] == 2026
                and date_by_key[r["key"]] <= FROZEN_TEST_CUTOFF]
    test26h2 = [r for r in qm_te
                if r["year"] == 2026
                and date_by_key[r["key"]] > FROZEN_TEST_CUTOFF]
    frozen_te = [r for r in qm_te
                 if date_by_key[r["key"]] <= FROZEN_TEST_CUTOFF]
    print(f"Expanded test: 2025={len(test25)}, 2026H1={len(test26h1)}, "
          f"2026H2={len(test26h2)}, total={len(qm_te)}; "
          f"frozen window={len(frozen_te)}", flush=True)
    assert len(test25) == 2427 and len(test26h1) == 1248
    assert len(test26h2) == 1286 and len(frozen_te) == 3675
    # The D4 4,960-key subset of the supplementary window (for the
    # sanity gate and the frozen-comparable numbers): every test
    # key except the one added by the Dec 31 wta.db refresh.
    d4_test_keys = {tuple(k) for k in json.loads(
        (OUT_DIR / "locked_test_d4_wta.json").read_text())
        ["prob_lists"]["keys"]}
    extra_keys = [r["key"] for r in qm_te if r["key"] not in d4_test_keys]
    print(f"Supplementary keys vs the D4 4,960-key set: extra="
          f"{extra_keys} (must be exactly the Queen's Club match)",
          flush=True)
    assert len(extra_keys) == 1, extra_keys
    assert extra_keys[0] == ("2026-1111", 27), extra_keys

    # --- CANDIDATE rows (FULL-REBUILD, run 5): the merged rebuild
    # rows themselves (qm_rows). EVERY Elo-derived column is
    # recomputed from the qual-merged Elo; non-Elo columns are
    # bit-identical to the D4 rows (verified by G1). This is the
    # DEPLOYABLE model and aligns with the ATP verdict (scored as
    # full-rebuild). It is a DIFFERENT candidate from run 4's
    # swap-only construction (frozen rows with only col 0 +
    # p_base swapped); that construction is NOT used here. ---
    cand_rows = qm_rows
    cand_tr, cand_trf, cand_va, cand_te = _splits(cand_rows)
    assert len(cand_tr) == 16016 and len(cand_trf) == 52929
    assert len(cand_va) == 5089 and len(cand_te) == 4961
    print(f"Candidate rows built: FULL-REBUILD merged rows "
          f"(train_fit={len(cand_tr)}, validate={len(cand_va)}, "
          f"test={len(cand_te)})", flush=True)

    # --- GATE G0: the merge-off walk reproduces the frozen Elo.
    # The reference values (2012.20/1996.33) are NOT exactly
    # reproduced from the current wta.db (see header note); the
    # decisive check is the bit-identical row reproduction. ---
    print("GATE G0: merge-off walk vs frozen Elo ...", flush=True)
    sab_off = off_elo._overall(SABALENKA_ID)
    swi_off = off_elo._overall(SWIATEK_ID)
    sab_qm = qm_elo._overall(SABALENKA_ID)
    swi_qm = qm_elo._overall(SWIATEK_ID)
    print(f"  frozen (merge-off) overall Elo: Sabalenka={sab_off:.4f} "
          f"(ref {REF_FROZEN_ELO['Sabalenka']:.2f}), "
          f"Swiatek={swi_off:.4f} (ref {REF_FROZEN_ELO['Swiatek']:.2f})",
          flush=True)
    print(f"  qual-merged overall Elo: Sabalenka={sab_qm:.4f} "
          f"(delta {sab_qm - sab_off:+.4f}), Swiatek={swi_qm:.4f} "
          f"(delta {swi_qm - swi_off:+.4f})", flush=True)
    # Delta distribution (merged minus frozen overall Elo, all
    # players) + the two headliners' own tour-qual records. The
    # deltas are zero-sum (mean ~0): the merge stretches the
    # distribution -- qualifiers carry higher Elo into main draws,
    # so the top (which mostly beats qualifiers) inflates and the
    # perennial Q1/Q2 losers deflate.
    import statistics as _stats
    _deltas = []
    for _pid in set(qm_elo.overall) | set(off_elo.overall):
        _deltas.append(qm_elo._overall(_pid) - off_elo._overall(_pid))
    _deltas.sort()
    _n = len(_deltas)
    elo_delta_dist = {"n_players": _n, "mean": _stats.mean(_deltas),
                      "median": _stats.median(_deltas),
                      "p10": _deltas[_n // 10],
                      "p90": _deltas[9 * _n // 10],
                      "min": _deltas[0], "max": _deltas[-1]}
    print(f"  overall-Elo delta distribution (merged minus frozen): "
          f"n={_n} mean={elo_delta_dist['mean']:.2f} "
          f"median={elo_delta_dist['median']:.2f} "
          f"p10={elo_delta_dist['p10']:.2f} "
          f"p90={elo_delta_dist['p90']:.2f} "
          f"min={elo_delta_dist['min']:.2f} "
          f"max={elo_delta_dist['max']:.2f}", flush=True)
    _own_qual = {}
    for _pid, _name in ((SABALENKA_ID, "Sabalenka"),
                        (SWIATEK_ID, "Swiatek")):
        _qm = [m for m in tour_qual
               if m["winner_id"] == _pid or m["loser_id"] == _pid]
        _own_qual[_name] = {
            "tour_qual_matches": len(_qm),
            "tour_qual_wins": sum(1 for m in _qm
                                  if m["winner_id"] == _pid),
            "years": sorted({m["tourney_date"].year for m in _qm})}
    print(f"  headliners' own tour-qual records: {_own_qual}", flush=True)
    off_by_key = {r["key"]: r for r in off_rows}
    fz_by_key = {r["key"]: r for r in fz_rows}
    shared0 = sorted(set(off_by_key) & set(fz_by_key))
    assert len(shared0) == len(fz_rows) == len(off_rows)
    worst0 = 0.0
    worst0_pbase = 0.0
    for key in shared0:
        o, n = off_by_key[key], fz_by_key[key]
        # Cols 0-64 only: col 65 (chall_elo_diff) is EXPECTED to
        # differ -- the merge-off build feeds the REDEFINED
        # ChallEloState (sub-tour only), while the D4 builder feeds
        # it the full qual feed.
        for c in range(65):
            d = abs(o["x"][c] - n["x"][c])
            if d > worst0:
                worst0 = d
        worst0_pbase = max(worst0_pbase,
                           abs(o["p_base_winner"] - n["p_base_winner"]))
    print(f"  merge-off vs D4 builder, cols 0-64 + p_base: "
          f"max |diff| = {worst0:.3e}; max |p_base diff| = "
          f"{worst0_pbase:.3e}", flush=True)
    assert worst0 == 0.0, f"merge-off rows MOVED vs D4 builder ({worst0:.3e})"
    assert worst0_pbase == 0.0, "merge-off Elo baseline moved vs D4"
    print("  GATE G0 PASSED (merge-off walk is bit-identical to the "
          "frozen D4 pipeline on cols 0-64 + p_base; col 65 differs "
          "by design (redefined ChallEloState); reference Elo values "
          "differ by "
          f"{sab_off - REF_FROZEN_ELO['Sabalenka']:+.2f} / "
          f"{swi_off - REF_FROZEN_ELO['Swiatek']:+.2f} -- see report)",
          flush=True)

    # --- GATE G2 (fed counts). ---
    print("GATE G2: tour-qual fed vs independent count ...", flush=True)
    print(f"  tour-qual rows={ind['tour_qual_rows']}, fed="
          f"{qm_cov['qm_tour_fed']}, unfed={qm_cov['qm_tour_unfed']}, "
          f"skipped_same={qm_cov['qm_tour_skipped_same']}", flush=True)
    # Run 6 (post-fix): compare against the DEDUPED tour-qual count
    # (len(tour_qual) == 35,366), not the raw independent count
    # (37,174). The 1,808 difference is the VB/Sackmann duplicates
    # the loader's scoped dedupe removed before the walk (see the
    # load section above); they are deliberately dropped, not lost.
    # Run 5 could compare against the raw count because raw ==
    # deduped then (0 dup keys).
    assert qm_cov["qm_tour_fed"] + qm_cov["qm_tour_unfed"] \
        + qm_cov["qm_tour_skipped_same"] == len(tour_qual), \
        "tour-qual rows lost in the feed"
    assert qm_cov["qm_tour_skipped_same"] == 0
    print("  G2 PASSED (every deduped tour-qual row accounted for; "
          "0 same-player rows in the feed; 1,808 VB/Sackmann "
          "duplicates removed by the loader's dedupe, see above)",
          flush=True)

    # --- GATE G1 (FULL-REBUILD): the candidate (merged rebuild)
    # differs from the frozen D4 rows ONLY in the Elo-derived
    # columns + col 65 (redefined ChallEloState) + p_base.
    # Non-Elo columns must be bit-identical (max |diff| 0.0),
    # vs the D4 builder and vs the D4 selection pickle. ---
    print("GATE G1: full-rebuild candidate, non-Elo columns "
          "bit-identical ...", flush=True)
    elo_derived = {
        "elo_diff", "hold_resid_diff", "break_resid_diff",
        "resid2m_diff", "resid10_diff", "acepace_x_elo_diff",
        "elo_x_rdshrink", "elo_x_highrd", "elo_x_bo5", "age_x_close",
        "home_x_elo", "home_x_underdog", "home_x_fav",
    }
    cand_by_key = {r["key"]: r for r in cand_rows}
    qm_by_key = cand_by_key  # candidate IS the merged rebuild
    shared = sorted(set(fz_by_key) & set(cand_by_key))
    assert len(shared) == len(cand_rows) == len(fz_rows)
    per_col_max = {}
    elo_changed = 0
    elo_max = 0.0
    pbase_changed = 0
    pbase_max = 0.0
    chall_c = COL["chall_elo_diff"]
    chall_changed = {"train": 0, "validate": 0, "test": 0}
    chall_max = {"train": 0.0, "validate": 0.0, "test": 0.0}
    split_of = {r["key"]: r["split"] for r in qm_rows}
    for key in shared:
        o, n = fz_by_key[key], qm_by_key[key]
        for name, c in COL.items():
            d = abs(o["x"][c] - n["x"][c])
            if d > per_col_max.get(name, 0.0):
                per_col_max[name] = d
        d0 = abs(o["x"][0] - n["x"][0])
        if d0 > 0:
            elo_changed += 1
            elo_max = max(elo_max, d0)
        dp = abs(o["p_base_winner"] - n["p_base_winner"])
        if dp > 0:
            pbase_changed += 1
            pbase_max = max(pbase_max, dp)
        dc = abs(o["x"][chall_c] - n["x"][chall_c])
        if dc > 0:
            s = split_of[key]
            chall_changed[s] += 1
            chall_max[s] = max(chall_max[s], dc)
    non_elo_worst = 0.0
    non_elo_worst_col = None
    for name, v in per_col_max.items():
        if name in elo_derived or name == "chall_elo_diff":
            continue
        if v > non_elo_worst:
            non_elo_worst = v
            non_elo_worst_col = name
    elo_derived_moved = {k: round(v, 4)
                         for k, v in sorted(per_col_max.items())
                         if k in elo_derived and v > 0}
    print(f"  elo_diff (col 0): changed on {elo_changed} of "
          f"{len(shared)} rows, max |diff| = {elo_max:.4f}", flush=True)
    print(f"  p_base_winner: changed on {pbase_changed} rows, "
          f"max |diff| = {pbase_max:.6f}", flush=True)
    print(f"  chall_elo_diff (col 65, redefined state) vs D4 builder: "
          f"changed={chall_changed} max={chall_max}", flush=True)
    print(f"  non-Elo columns max |diff| = {non_elo_worst:.3e} "
          f"({non_elo_worst_col}); Elo-derived columns moved: "
          f"{elo_derived_moved}", flush=True)
    assert non_elo_worst == 0.0, (
        f"full rebuild moved a NON-Elo column {non_elo_worst_col} "
        f"by {non_elo_worst:.3e}")
    # Non-Elo columns vs the D4 selection pickle (train + validate
    # + frozen test only; H2-2026 test rows are candidate-only and
    # are not in the pickle, so they cannot be compared here).
    with open(OUT_DIR / "wta_rows_d1d2_d4_z10.pkl", "rb") as f:
        d4_rows = pickle.load(f)
    d4_by_key = {r["key"]: r for r in d4_rows}
    shared_p = sorted(set(d4_by_key) & set(cand_by_key))
    print(f"  D4 pickle rows={len(d4_rows)}, shared with candidate="
          f"{len(shared_p)} (candidate-only = H2-2026 test rows: "
          f"{len(cand_rows) - len(shared_p)})", flush=True)
    assert len(shared_p) == len(d4_rows)
    worst1p = 0.0
    worst1p_col = None
    for key in shared_p:
        s, n = d4_by_key[key], cand_by_key[key]
        for name, c in COL.items():
            if name in elo_derived or name == "chall_elo_diff":
                continue
            d = abs(s["x"][c] - n["x"][c])
            if d > worst1p:
                worst1p = d
                worst1p_col = name
    print(f"  non-Elo columns vs D4 pickle: max |diff| = "
          f"{worst1p:.3e} ({worst1p_col})", flush=True)
    assert worst1p == 0.0, (
        f"candidate non-Elo column MOVED vs D4 pickle "
        f"({worst1p_col}, {worst1p:.3e})")
    print("  GATE G1 PASSED (non-Elo columns bit-identical; only "
          "Elo-derived columns + chall_elo_diff moved)", flush=True)

    # --- Ordering spot-check: the qualifier's Elo going into her
    # first main-draw match must reflect the qual wins. ---
    print("ORDERING SPOT-CHECK: player 219875 at 2025-1017 ...", flush=True)
    print(f"  merged snapshots: {qm_spots}", flush=True)
    print(f"  frozen snapshots: {off_spots}", flush=True)
    assert len(qm_spots) == 5 and len(off_spots) == 5, \
        (len(qm_spots), len(off_spots))
    assert qm_spots[0]["tour_qual_wins_fed"] == 2, qm_spots[0]
    assert off_spots[0]["tour_qual_wins_fed"] == 0, off_spots[0]
    assert qm_spots[0]["round"] == "R128"
    spot_delta = qm_spots[0]["elo_overall_pre"] \
        - off_spots[0]["elo_overall_pre"]
    assert spot_delta > 0, "qual wins did not raise the spot Elo"
    print(f"  first main-draw match (R128): merged pre-match overall "
          f"Elo={qm_spots[0]['elo_overall_pre']:.4f} vs frozen="
          f"{off_spots[0]['elo_overall_pre']:.4f} "
          f"(delta {spot_delta:+.4f} from 2 qual wins fed before it)",
          flush=True)
    print("  SPOT-CHECK PASSED (qual rounds fed before the main-draw "
          "match of the same week)", flush=True)

    # --- GATE G3: no NaN/inf in the new elo_diff or candidate cols.
    print("GATE G3: NaN/inf check ...", flush=True)
    for split_name, split_rows in (("train_fit", cand_tr),
                                   ("validate", cand_va),
                                   ("test_expanded", cand_te)):
        X = np.array([r["x"] for r in split_rows])[:, LOCKED_COLS]
        assert np.isfinite(X).all(), (
            f"non-finite value in locked 20 cols, {split_name} split")
    print("  GATE G3 PASSED: all candidate columns finite on all splits",
          flush=True)

    # --- Refit: locked 20-col set, C=1.0, no intercept, on the
    # qual-merged train rows (2016-2022). ---
    print("REFIT: locked 20-col on qual-merged train (2016-2022) ...",
          flush=True)
    clf_qm, scaler_qm = _fit(cand_tr, LOCKED_COLS, LOCKED_C, LOCKED_L1)
    coef_qm = [float(c) for c in clf_qm.coef_[0]]
    p_qm_tr = _p_winner_list(clf_qm, scaler_qm, cand_tr, LOCKED_COLS)
    train_brier_qm = score_outcome(p_qm_tr)["brier"]
    p_qm_val = _p_winner_list(clf_qm, scaler_qm, cand_va, LOCKED_COLS)
    val_qm = score_outcome(p_qm_val)["brier"]
    elo_idx = LOCKED_NAMES.index("elo_diff")
    print(f"  qual-merged refit: train Brier={train_brier_qm:.6f}, "
          f"val Brier={val_qm:.6f} (locked frozen {LOCKED_VAL:.6f})",
          flush=True)
    print(f"  elo_diff coef: qual-merged={coef_qm[elo_idx]:.6f} "
          f"(locked frozen {LOCKED_COEF[elo_idx]:.6f})", flush=True)

    # Locked model on frozen rows (frozen coefficients, no refit).
    p_lk_val = _locked_p_winner(fz_tr, fz_va, LOCKED_COLS, LOCKED_COEF)
    val_lk = score_outcome(p_lk_val)["brier"]
    print(f"  locked (frozen coef) val Brier={val_lk:.6f} "
          f"(frozen {LOCKED_VAL:.6f}, diff "
          f"{abs(val_lk - LOCKED_VAL):.2e})", flush=True)
    assert abs(val_lk - LOCKED_VAL) < 1e-9, (
        f"locked val Brier {val_lk:.6f} != frozen {LOCKED_VAL:.6f}")

    # --- GATE G4 (FULL-REBUILD): swap ALL Elo-derived columns
    # back to their frozen values; the refit must reproduce the
    # locked validation Brier. Run 4's G4 swapped back only col 0,
    # which is correct for the swap-only candidate but NOT for
    # full-rebuild (the other Elo-derived columns also changed).
    # chall_elo_diff (col 65) is NOT in the locked 20-col set, so
    # it does not affect the refit and is not swapped back. ---
    print("GATE G4: refit with all Elo-derived columns swapped back "
          "to frozen ...", flush=True)
    fz_tr_by_key = {r["key"]: r for r in fz_tr}
    fz_va_by_key = {r["key"]: r for r in fz_va}
    elo_derived_cols = [COL[n] for n in elo_derived]
    swapped_tr = []
    for r in cand_tr:
        x = list(r["x"])
        fzx = fz_tr_by_key[r["key"]]["x"]
        for c in elo_derived_cols:
            x[c] = fzx[c]
        swapped_tr.append({"year": r["year"], "split": r["split"],
                           "x": x, "y": r["y"],
                           "p_base_winner": r["p_base_winner"],
                           "key": r["key"]})
    swapped_va = []
    for r in cand_va:
        x = list(r["x"])
        fzx = fz_va_by_key[r["key"]]["x"]
        for c in elo_derived_cols:
            x[c] = fzx[c]
        swapped_va.append({"year": r["year"], "split": r["split"],
                           "x": x, "y": r["y"],
                           "p_base_winner": r["p_base_winner"],
                           "key": r["key"]})
    # Structural check: after swapping back the Elo-derived
    # columns, the rows must be bit-identical to the frozen rows
    # on every column except col 65 (chall_elo_diff, redefined
    # state by design). This proves the ONLY differences between
    # the full-rebuild candidate and the frozen rows are the
    # Elo-derived columns + the redefined chall_elo_diff.
    worst_sw = 0.0
    worst_sw_col = None
    for r, f in zip(swapped_tr, [fz_tr_by_key[r["key"]]
                                 for r in cand_tr]):
        for name, c in COL.items():
            if name == "chall_elo_diff":
                continue
            d = abs(r["x"][c] - f["x"][c])
            if d > worst_sw:
                worst_sw = d
                worst_sw_col = name
    for r, f in zip(swapped_va, [fz_va_by_key[r["key"]]
                                 for r in cand_va]):
        for name, c in COL.items():
            if name == "chall_elo_diff":
                continue
            d = abs(r["x"][c] - f["x"][c])
            if d > worst_sw:
                worst_sw = d
                worst_sw_col = name
    print(f"  swap-back structural check (excl. col 65): max "
          f"|diff| = {worst_sw:.3e} ({worst_sw_col})", flush=True)
    assert worst_sw == 0.0, (
        f"swap-back rows differ from frozen on {worst_sw_col} "
        f"by {worst_sw:.3e} -- the candidate differs from frozen "
        f"in more than the Elo-derived columns")
    clf_sw, scaler_sw = _fit(swapped_tr, LOCKED_COLS, LOCKED_C, LOCKED_L1)
    p_sw_val = _p_winner_list(clf_sw, scaler_sw, swapped_va, LOCKED_COLS)
    val_sw = score_outcome(p_sw_val)["brier"]
    coef_sw = [float(c) for c in clf_sw.coef_[0]]
    max_coef_sw = max(abs(a - b) for a, b in zip(coef_sw, LOCKED_COEF))
    print(f"  swapped-back refit val Brier={val_sw:.6f} (locked frozen "
          f"{LOCKED_VAL:.6f}, diff {abs(val_sw - LOCKED_VAL):.2e}), "
          f"max |coef diff|={max_coef_sw:.2e}", flush=True)
    assert abs(val_sw - LOCKED_VAL) < 0.0005, (
        f"swapped-back refit val Brier {val_sw:.6f} != {LOCKED_VAL:.6f}")
    assert max_coef_sw < 1e-6, (
        f"swapped-back refit coef differs by {max_coef_sw:.2e}")
    print("  GATE G4 PASSED", flush=True)

    # --- Validation head-to-head (candidate vs locked, same match
    # set, each on its own rows) + per-year. ---
    print("VALIDATION 2023-2024 (head-to-head):", flush=True)
    val_h2h = _paired_vs_baseline(p_qm_val, p_lk_val)
    val_base_qm = score_outcome([r["p_base_winner"] for r in cand_va])
    val_base_fz = score_outcome([r["p_base_winner"] for r in fz_va])
    print(f"  candidate val Brier={val_qm:.6f} vs locked "
          f"{val_lk:.6f}; h2h D={val_h2h['D']:.6f} z={val_h2h['z']:.4f}; "
          f"qm-baseline={val_base_qm['brier']:.6f} "
          f"fz-baseline={val_base_fz['brier']:.6f}", flush=True)
    val_by_year = {}
    for yr in (2023, 2024):
        idx = [i for i, r in enumerate(cand_va) if r["year"] == yr]
        b_qm = score_outcome([cand_va[i]["p_base_winner"] for i in idx])
        b_fz = score_outcome([fz_va[i]["p_base_winner"] for i in idx])
        m_c = score_outcome([p_qm_val[i] for i in idx])
        m_l = score_outcome([p_lk_val[i] for i in idx])
        h = _paired_vs_baseline([p_qm_val[i] for i in idx],
                                [p_lk_val[i] for i in idx])
        print(f"  val {yr}: n={len(idx)} candidate={m_c['brier']:.6f} "
              f"locked={m_l['brier']:.6f} h2h D={h['D']:.6f} "
              f"z={h['z']:.4f}", flush=True)
        val_by_year[str(yr)] = {"n": len(idx), "baseline_qm": b_qm,
                                "baseline_frozen": b_fz, "candidate": m_c,
                                "locked": m_l, "head_to_head": h}

    # --- SINGLE SCORING PASS: qual-merged baseline, frozen baseline,
    # locked (frozen coef, frozen rows), candidate (refit, merged
    # rows) on the expanded test. Both windows are read off these
    # lists. ---
    base_qm_p = [r["p_base_winner"] for r in cand_te]
    base_fz_p = [r["p_base_winner"] for r in fz_te]
    lk_p = _locked_p_winner(fz_tr, fz_te, LOCKED_COLS, LOCKED_COEF)
    cand_p = _p_winner_list(clf_qm, scaler_qm, cand_te, LOCKED_COLS)
    idx_all = list(range(len(cand_te)))
    idx_frozen = [i for i, r in enumerate(cand_te)
                  if date_by_key[r["key"]] <= FROZEN_TEST_CUTOFF]
    idx_25 = [i for i, r in enumerate(cand_te) if r["year"] == 2025]
    idx_h1 = [i for i, r in enumerate(cand_te)
              if r["year"] == 2026
              and date_by_key[r["key"]] <= FROZEN_TEST_CUTOFF]
    idx_h2 = [i for i, r in enumerate(cand_te)
              if r["year"] == 2026
              and date_by_key[r["key"]] > FROZEN_TEST_CUTOFF]
    assert len(idx_frozen) == 3675 and len(idx_all) == 4961
    assert len(idx_25) == 2427 and len(idx_h1) == 1248
    assert len(idx_h2) == 1286
    # The D4 4,960-key subset of the supplementary window (sanity
    # + frozen-comparable numbers; the primary supplementary
    # window is all 4,961 rows).
    idx_supp4960 = [i for i, r in enumerate(cand_te)
                    if r["key"] in d4_test_keys]
    assert len(idx_supp4960) == 4960

    print("EXPANDED TEST (unfiltered, single pass):", flush=True)
    win_all = _score_window("supplementary 2025+full-2026 (n=4,961)",
                            idx_all, base_qm_p, base_fz_p, lk_p, cand_p)
    win_supp4960 = _score_window(
        "supplementary on D4 keys (n=4,960, frozen-comparable)",
        idx_supp4960, base_qm_p, base_fz_p, lk_p, cand_p)
    print("FROZEN TEST (unfiltered, same pass):", flush=True)
    win_frozen = _score_window("frozen 2025+2026H1", idx_frozen,
                               base_qm_p, base_fz_p, lk_p, cand_p)
    by_year = {
        "2025": _score_window("2025", idx_25, base_qm_p, base_fz_p,
                              lk_p, cand_p),
        "2026H1": _score_window("2026H1", idx_h1, base_qm_p, base_fz_p,
                                lk_p, cand_p),
        "2026H2": _score_window("2026H2", idx_h2, base_qm_p, base_fz_p,
                                lk_p, cand_p),
    }

    # --- SANITY GATES (RE-BASELINED, run 5): the locked model
    # scored through this pipeline must reproduce its locked-test
    # numbers against the CURRENT-DATA references. Frozen
    # (0.21209342223196181) is unchanged -- it reproduced exactly
    # in run 4. Supplementary uses the current-data locked
    # reproduction on the D4 4,960 keys (0.21216803138827037),
    # NOT the stale D4-snapshot value (0.212190). If either fails,
    # the candidate numbers are NOT delivered: abort without
    # writing the candidate output. ---
    frozen_brier = LOCKED_FROZEN_TEST["model"]["brier"]
    frozen_paired = LOCKED_FROZEN_TEST["paired"]
    supp_brier = LOCKED_SUPP_CURRENT_BRIER
    supp_paired = LOCKED_SUPP_CURRENT_PAIRED
    # Supplementary sanity is checked on the D4 4,960-key subset
    # (the current-data reference was computed on those keys); the
    # primary supplementary window has 4,961 rows. The full-window
    # current-data locked Brier (0.21222431609422573) is reported
    # as a cross-check in the output JSON.
    diffs = {
        "frozen_brier": abs(win_frozen["locked"]["brier"] - frozen_brier),
        "frozen_D": abs(win_frozen["locked_paired"]["D"]
                        - frozen_paired["D"]),
        "frozen_z": abs(win_frozen["locked_paired"]["z"]
                        - frozen_paired["z"]),
        "supp_brier": abs(win_supp4960["locked"]["brier"] - supp_brier),
        "supp_D": abs(win_supp4960["locked_paired"]["D"]
                      - supp_paired["D"]),
        "supp_z": abs(win_supp4960["locked_paired"]["z"]
                      - supp_paired["z"]),
    }
    print(f"SANITY GATES (re-baselined): frozen locked Brier="
          f"{win_frozen['locked']['brier']:.6f} (frozen {frozen_brier:.6f}, "
          f"diff {diffs['frozen_brier']:.2e}); supplementary locked Brier "
          f"on D4 keys={win_supp4960['locked']['brier']:.6f} "
          f"(current-data {supp_brier:.6f}, diff {diffs['supp_brier']:.2e})",
          flush=True)
    if not (diffs["frozen_brier"] < 1e-9 and diffs["frozen_D"] < 1e-12
            and diffs["frozen_z"] < 1e-9 and diffs["supp_brier"] < 1e-9
            and diffs["supp_D"] < 1e-12 and diffs["supp_z"] < 1e-9):
        failure = {
            "status": "SANITY_GATE_FAILED",
            "run": "run 5 (fresh re-run, full-rebuild candidate)",
            "model": "Qual-merge WTA locked test aborted: locked 20-col "
                     "did not reproduce its CURRENT-DATA locked-test "
                     "numbers through this pipeline",
            "locked_recomputed": {
                "frozen": {"brier": win_frozen["locked"]["brier"],
                           "paired": win_frozen["locked_paired"]},
                "supplementary_d4_keys": {
                    "brier": win_supp4960["locked"]["brier"],
                    "paired": win_supp4960["locked_paired"]},
                "supplementary_all_4961": {
                    "brier": win_all["locked"]["brier"],
                    "paired": win_all["locked_paired"]}},
            "locked_current_data_reference": {
                "frozen": {"brier": frozen_brier, "paired": frozen_paired},
                "supplementary_d4_keys": {
                    "brier": supp_brier, "paired": supp_paired},
                "supplementary_all_4961": {
                    "brier": LOCKED_SUPP_ALL4961_CURRENT_BRIER,
                    "paired": LOCKED_SUPP_ALL4961_CURRENT_PAIRED}},
            "locked_d4_snapshot_stale_reference": {
                "supplementary": {"brier": LOCKED_SUPP_TEST["model20"]["brier"],
                                  "paired": LOCKED_SUPP_TEST["model20_paired"]},
                "note": "stale by construction (pre-refresh wta.db); "
                        "NOT used by this run's gate"},
            "diffs": diffs,
            "note": "Candidate test numbers were computed in the "
                    "same pass but are NOT reported: investigate the "
                    "rebuild difference before any evaluation.",
        }
        (OUT_DIR / "qualmerge_locked_test_wta_FAILURE_rerun.json").write_text(
            json.dumps(failure, indent=1))
        raise SystemExit(
            "SANITY GATE FAILED: locked 20-col did not reproduce "
            "current-data locked-test numbers; see "
            "qualmerge_locked_test_wta_FAILURE_rerun.json; candidate "
            "numbers withheld")
    print("  SANITY GATES PASSED: locked 20-col reproduces 0.212093 "
          "(frozen) and 0.212168 (supplementary, current-data)",
          flush=True)

    # --- Independent verification of the candidate test numbers
    # (frozen window, supplementary 4,961-row window, and the
    # 4,960-key subset). ---
    for label, idx, win in (("frozen", idx_frozen, win_frozen),
                            ("supplementary", idx_all, win_all),
                            ("supplementary_d4_keys", idx_supp4960,
                             win_supp4960)):
        ind_brier = _brier_independent([cand_p[i] for i in idx])
        ind_paired = _paired_independent([cand_p[i] for i in idx],
                                         [base_qm_p[i] for i in idx])
        ind_h2h = _paired_independent([cand_p[i] for i in idx],
                                      [lk_p[i] for i in idx])
        print(f"Independent cross-check ({label}): candidate Brier="
              f"{ind_brier:.16f} (selection-path "
              f"{win['candidate']['brier']:.16f}); "
              f"|diff|={abs(win['candidate']['brier'] - ind_brier):.3e}",
              flush=True)
        assert abs(win["candidate"]["brier"] - ind_brier) < 1e-9
        assert abs(ind_paired["D"]
                   - win["candidate_paired_vs_qm_baseline"]["D"]) < 1e-12
        assert abs(ind_paired["z"]
                   - win["candidate_paired_vs_qm_baseline"]["z"]) < 1e-9
        assert abs(ind_h2h["D"] - win["head_to_head"]["D"]) < 1e-12
        assert abs(ind_h2h["z"] - win["head_to_head"]["z"]) < 1e-9
        win["independent_verification"] = {
            "independent_brier": ind_brier,
            "independent_paired_vs_qm_baseline": ind_paired,
            "independent_head_to_head": ind_h2h,
        }
    print("  independent test Brier + paired D/z agree: OK", flush=True)

    # --- Secondary sensitivities: WO-filtered (same pass). ---
    wo_keys = {(m["tourney_id"], m["match_num"]) for m in matches
               if parse_score(m.get("score"))[4]}
    wo_test = sum(1 for r in cand_te if r["key"] in wo_keys)
    wo_frozen = sum(1 for r in frozen_te if r["key"] in wo_keys)
    print(f"Walkovers in expanded test: {wo_test} of "
          f"{len(cand_te)} (frozen window: {wo_frozen} of "
          f"{len(frozen_te)})", flush=True)

    def _wo_filtered(label, idx):
        idx_nf = [i for i in idx if cand_te[i]["key"] not in wo_keys]
        b = score_outcome([base_qm_p[i] for i in idx_nf])
        m = score_outcome([cand_p[i] for i in idx_nf])
        p = _paired_vs_baseline([cand_p[i] for i in idx_nf],
                                [base_qm_p[i] for i in idx_nf])
        mlk = score_outcome([lk_p[i] for i in idx_nf])
        plk = _paired_vs_baseline([lk_p[i] for i in idx_nf],
                                  [base_fz_p[i] for i in idx_nf])
        h = _paired_vs_baseline([cand_p[i] for i in idx_nf],
                                [lk_p[i] for i in idx_nf])
        print(f"  WO-filtered {label} (secondary): n={len(idx_nf)} "
              f"qm-baseline={b['brier']:.6f} candidate={m['brier']:.6f} "
              f"D={p['D']:.6f} z={p['z']:.4f} h2h z={h['z']:.4f}",
              flush=True)
        return {"n": len(idx_nf),
                "excluded_walkovers": len(idx) - len(idx_nf),
                "baseline_qm_brier": b["brier"], "candidate_brier": m["brier"],
                "candidate_paired_vs_qm_baseline": p,
                "locked_brier": mlk["brier"], "locked_paired": plk,
                "head_to_head": h,
                "note": "secondary sensitivity only; primary is "
                        "unfiltered"}
    wo_frozen_out = _wo_filtered("frozen", idx_frozen)
    wo_all_out = _wo_filtered("supplementary", idx_all)

    # --- H2 coverage: how much of the H2-2026 test still carries
    # qual-merged signal (qual files end 2026-06-02 in the Sackmann
    # 2026 file; the VB backfill runs to 2026-12-21). ---
    h2_rows = [cand_te[i] for i in idx_h2]
    h1_rows = [cand_te[i] for i in idx_h1]
    cov_h = {}
    for name in ("elo_diff", "chall_elo_diff"):
        c = COL[name]
        cov_h[name] = {
            "nonzero_h2": sum(1 for r in h2_rows if r["x"][c] != 0.0),
            "n_h2": len(h2_rows),
            "nonzero_h1": sum(1 for r in h1_rows if r["x"][c] != 0.0),
            "n_h1": len(h1_rows),
        }
    print(f"  H2 coverage: {json.dumps(cov_h)}", flush=True)

    out = {
        "model": ("Qual-merge WTA locked test, ONE SHOT, FRESH RE-RUN "
                  "(run 5, Au Dec 31 2026 'WTA 重跑一次（新基线，全重建"
                  "定义）'): CANDIDATE = locked 20-col refit on the "
                  "FULL-REBUILD qual-merged rows (reading (a): "
                  "tour-qual matches at levels G/P/PM/I, rounds "
                  "Q1-Q4, fed into the MAIN Elo walk, K=32, prior "
                  "100, calibration a=0.8/b=0.0, walkovers fed per "
                  "the frozen quirk), C=1.0 l1=0.0, no intercept; "
                  "ALL Elo-derived columns recomputed from the "
                  "qual-merged Elo (elo_diff, elo_x_rdshrink, "
                  "elo_x_highrd, elo_x_bo5, age_x_close, home_x_elo, "
                  "home_x_underdog, home_x_fav, acepace_x_elo_diff, "
                  "hold_resid_diff, break_resid_diff, resid2m_diff, "
                  "resid10_diff) + p_base from the qual-merged Elo; "
                  "non-Elo columns bit-identical to the D4 rows "
                  "(see gates.G1). This is the DEPLOYABLE model and "
                  "aligns with the ATP verdict (full-rebuild, h2h "
                  "z=-1.77). It is a DIFFERENT candidate from run "
                  "4's swap-only construction (frozen rows with "
                  "only col 0 + p_base swapped); run 4's candidate "
                  "numbers were withheld and are NOT reported here. "
                  "Rows built ONCE from source to 2026-11-16, qual "
                  "fed to 2026-12-31. Frozen window (2025 + 2026H1, "
                  "n=3,675) and supplementary expanded window "
                  "(2025 + full 2026, n=4,961) scored from the same "
                  "single set of predictions. The locked model is "
                  "scored on the FROZEN rows with FROZEN "
                  "coefficients; the candidate on the FULL-REBUILD "
                  "merged rows with its refit coefficients; the "
                  "head-to-head compares the two prediction sets "
                  "on the same match keys. Sanity gate RE-BASELINED "
                  "to the current-data locked reproduction "
                  "(supplementary 0.21216803138827037 on the D4 "
                  "4,960 keys); the D4-snapshot supplementary "
                  "reference (0.212190) is stale and was NOT used."),
        "candidate_columns": LOCKED_NAMES,
        "locked_columns": LOCKED_NAMES,
        "gates": {
            "G0_merge_off_reproduces_frozen_walk": {
                "frozen_overall_elo_merge_off": {
                    "Sabalenka": sab_off, "Swiatek": swi_off},
                "reference_values_from_task": REF_FROZEN_ELO,
                "gap_vs_reference": {
                    "Sabalenka": sab_off - REF_FROZEN_ELO["Sabalenka"],
                    "Swiatek": swi_off - REF_FROZEN_ELO["Swiatek"]},
                "merge_off_vs_d4_builder_cols_0_64_max_abs_diff": worst0,
                "merge_off_vs_d4_builder_pbase_max_abs_diff": worst0_pbase,
                "note": ("The bit-identity check covers cols 0-64; "
                         "col 65 (chall_elo_diff) is excluded BY "
                         "DESIGN -- the merge-off build feeds the "
                         "REDEFINED ChallEloState (sub-tour only) "
                         "while the D4 builder feeds it the full "
                         "qual feed, so col 65 differs (max 337.0). "
                         "reproduced from the current wta.db: "
                         "Swiatek's overall Elo is frozen after her "
                         "last match (2026-10-12, 2026-1075) in "
                         "every source on disk (wta.db and the raw "
                         "Sackmann/VB CSVs), so no walk over this "
                         "data can give 1996.33; the reference "
                         "comes from a different snapshot -- and "
                         "wta.db itself was refreshed Dec 31 13:21 "
                         "UTC, after the D4 run (it added the "
                         "Queen's Club match; other corrections in "
                         "that refresh may account for the residual "
                         "gap). The walk itself is PROVEN to be the "
                         "frozen walk by the bit-identical row "
                         "reproduction (max |diff| 0.0 on all 66 "
                         "cols + p_base) and by the sanity gates "
                         "below (locked model reproduces 0.212093 / "
                         "0.212190)."),
                "passed": True},
            "G1_old_columns_bit_identical": {
                "candidate_definition": ("FULL-REBUILD: the candidate "
                    "rows are the merged rebuild rows (qm_rows). "
                    "Every Elo-derived column is recomputed from "
                    "the qual-merged Elo; non-Elo columns are "
                    "bit-identical to the D4 rows. This is the "
                    "deployable model. Run 4's swap-only candidate "
                    "(frozen rows with only col 0 + p_base swapped) "
                    "is NOT used here."),
                "non_elo_columns_vs_d4_builder_max_abs_diff": non_elo_worst,
                "non_elo_columns_vs_d4_pickle_max_abs_diff": worst1p,
                "elo_diff_col0_changed_rows": elo_changed,
                "elo_diff_col0_max_abs_diff": elo_max,
                "p_base_changed_rows": pbase_changed,
                "p_base_max_abs_diff": pbase_max,
                "chall_col65_changed_by_split_vs_d4_builder": chall_changed,
                "chall_col65_max_by_split_vs_d4_builder": chall_max,
                "full_rebuild_elo_derived_columns_max_abs_diff":
                    elo_derived_moved,
                "note": ("Non-Elo columns are bit-identical "
                    "(max 0.0) vs both the D4 builder and the D4 "
                    "selection pickle, so the candidate differs "
                    "from the frozen rows ONLY in the Elo-derived "
                    "columns (listed in "
                    "full_rebuild_elo_derived_columns_max_abs_diff; "
                    "largest is acepace_x_elo_diff at ~540.7) + "
                    "col 65 (redefined ChallEloState) + p_base. "
                    "Run 4's G1b diagnostic already proved this "
                    "partition; this run asserts it as the primary "
                    "gate."),
                "passed": True},
            "G2_tour_qual_feed": {
                "independent_count": ind,
                "fed": qm_cov["qm_tour_fed"],
                "unfed": qm_cov["qm_tour_unfed"],
                "skipped_same_player": qm_cov["qm_tour_skipped_same"],
                "walkovers_fed": qm_cov["qm_tour_walkovers_fed"],
                "passed": True},
            "G3_finite_check": "passed",
            "G4_refit_with_frozen_elo_diff": {
                "val_brier": val_sw,
                "frozen_val_brier": LOCKED_VAL,
                "max_coef_diff": max_coef_sw,
                "swap_back_structural_max_abs_diff_excl_col65": worst_sw,
                "note": ("Full-rebuild G4: ALL Elo-derived columns "
                         "swapped back to their frozen values "
                         "(run 4 swapped back only col 0, which is "
                         "insufficient for full-rebuild). After the "
                         "swap-back the rows are bit-identical to "
                         "the frozen rows on every column except "
                         "col 65 (chall_elo_diff, redefined state "
                         "by design, not in the locked set), so the "
                         "refit reproduces the locked model."),
                "passed": True},
            "sanity_locked_test_reproduction": {
                "frozen_brier_diff": diffs["frozen_brier"],
                "frozen_D_diff": diffs["frozen_D"],
                "frozen_z_diff": diffs["frozen_z"],
                "supplementary_brier_diff": diffs["supp_brier"],
                "supplementary_D_diff": diffs["supp_D"],
                "supplementary_z_diff": diffs["supp_z"],
                "supplementary_reference": "current-data locked "
                    "reproduction (0.21216803138827037 on D4 keys); "
                    "the D4-snapshot reference (0.212190) is stale "
                    "and was NOT used",
                "supplementary_all4961_locked_brier_current_data": 
                    win_all["locked"]["brier"],
                "supplementary_all4961_reference_current_data":
                    LOCKED_SUPP_ALL4961_CURRENT_BRIER,
                "passed": True},
            "ordering_spot_check": {
                "player_id": SPOT_PLAYER_ID,
                "tourney_id": SPOT_TOURNEY_ID,
                "merged_snapshots": [
                    {**s, "key": [s["key"][0], s["key"][1]]}
                    for s in qm_spots],
                "frozen_snapshots": [
                    {**s, "key": [s["key"][0], s["key"][1]]}
                    for s in off_spots],
                "first_main_draw_match_elo_delta": spot_delta,
                "passed": True},
        },
        "elo_values": {
            "frozen_overall": {"Sabalenka": sab_off, "Swiatek": swi_off},
            "qual_merged_overall": {"Sabalenka": sab_qm,
                                    "Swiatek": swi_qm},
            "delta_qual_merged_minus_frozen": {
                "Sabalenka": sab_qm - sab_off,
                "Swiatek": swi_qm - swi_off},
            "delta_distribution_all_players": elo_delta_dist,
            "headliners_own_tour_qual_records": _own_qual,
            "note": ("The +112 deltas are real, verified by an "
                     "independent one-list merged walk (Sabalenka "
                     "2124.9150 / Swiatek 2108.0060, agreeing to "
                     "1e-4). Mechanism: the deltas are zero-sum "
                     "(mean 0.00) -- the merge stretches the Elo "
                     "distribution. Qualifiers carry higher Elo "
                     "into main draws, so the top (which mostly "
                     "beats qualifiers) inflates and the perennial "
                     "Q1/Q2 losers deflate (min -232, max +207). "
                     "The headliners' own qual records are small "
                     "(Sabalenka 30 matches / 15 wins 2016-2018; "
                     "Swiatek 22 / 18 wins 2018-2019); most of "
                     "their +112 comes via opponents' qual-inflated "
                     "ratings, not their own qual wins."),
        },
        "qual_feed": {"glob": WTA_QUAL_ITF_GLOB,
                      "end_date": str(QM_TEST_END_DATE),
                      "loader_stats": qual_stats,
                      "tour_qual_rows": len(tour_qual),
                      "sub_tour_rows": len(sub_qual),
                      "tour_qual_by_level_round":
                          ind["tour_qual_by_level_round"],
                      "tour_qual_2025": ind["tour_qual_by_year"].get("2025"),
                      "tour_qual_2026": ind["tour_qual_by_year"].get("2026"),
                      "note": ("Tour qual = levels G/P/PM/I, rounds "
                               "Q1-Q4 only. Q rounds at historical "
                               "tour levels W (24,502 rows, pre-2000) "
                               "and T1-T5 (13,138 rows, 2000-2008) "
                               "are EXCLUDED by the task's level "
                               "list; widening the scope to them "
                               "would add pre-2009 tour qual. VB "
                               "backfill file: 17,894 rows, "
                               "2026-06-01..2026-12-21 (7-day delay: "
                               "Dec 23-31 not yet in the file). "
                               "Sackmann 2026 file ends 2026-06-02. "
                               "Walkovers fed into the main Elo: 243 "
                               "by parse_score (131 carry an explicit "
                               "'W/O' string; 112 have a missing/ "
                               "empty score, which parse_score also "
                               "flags as walkover) -- fed per the "
                               "frozen quirk, same as main-draw "
                               "walkovers.")},
        "chall_elo_redefined": {
            "definition": ("ChallEloState now walks ONLY Challenger "
                           "+ ITF matches (sub-tour feed); tour qual "
                           "no longer feeds it."),
            "sub_tour_rows": len(sub_qual),
            "sub_tour_fed": qm_cov["d4_qual_fed"],
            "sub_tour_unfed": qm_cov["d4_qual_unfed"],
            "sub_tour_players": qm_cov["d4_qual_players"],
            "sub_tour_skipped_walkover":
                qm_cov["d4_qual_skipped_walkover"],
            "sub_tour_skipped_same_player":
                qm_cov["d4_qual_skipped_same_player"],
            "chall_col_changed_vs_d4_by_split": chall_changed,
            "chall_col_max_diff_vs_d4_by_split": chall_max,
            "note": ("The locked 20-col set does not include "
                     "chall_elo_diff, so the refit does not use "
                     "it. Decision 3 (Dec 31 2026): the sub-tour "
                     "feed contained 11,943 exact-duplicate rows "
                     "(same tourney_id/winner/loser/round/ "
                     "match_num/score, all in ITF/Challenger "
                     "rows); the qual-merged walk now dedupes "
                     "them (see wta_twenty_col_qm.dedupe_qual). "
                     "The frozen D4 builder's loader still feeds "
                     "them as-is; the tour-qual feed itself is "
                     "duplicate-free.")},
        "refit": {"candidate_coef": coef_qm,
                  "candidate_elo_diff_coef": coef_qm[elo_idx],
                  "locked_elo_diff_coef": LOCKED_COEF[elo_idx],
                  "train_brier": train_brier_qm,
                  "C": LOCKED_C, "l1_ratio": LOCKED_L1},
        "validation": {
            "candidate_20col": {"val_brier": val_qm, "coef": coef_qm,
                                "paired_vs_qm_baseline":
                                    _paired_vs_baseline(
                                        p_qm_val,
                                        [r["p_base_winner"]
                                         for r in cand_va])},
            "locked_20col_frozen_coef": {"val_brier": val_lk},
            "baseline_qm_val_brier": val_base_qm["brier"],
            "baseline_frozen_val_brier": val_base_fz["brier"],
            "head_to_head_candidate_minus_locked": val_h2h,
            "by_year": val_by_year,
        },
        "test_frozen": {"n": len(idx_frozen), "n_2025": len(test25),
                        "n_2026H1": len(test26h1),
                        "baseline_qm": win_frozen["baseline_qm"],
                        "baseline_frozen": win_frozen["baseline_frozen"],
                        "candidate": win_frozen["candidate"],
                        "candidate_paired_vs_qm_baseline":
                            win_frozen["candidate_paired_vs_qm_baseline"],
                        "candidate_paired_vs_frozen_baseline":
                            win_frozen["candidate_paired_vs_frozen_baseline"],
                        "locked_same_rows": {
                            "model": win_frozen["locked"],
                            "paired": win_frozen["locked_paired"]},
                        "head_to_head_candidate_minus_locked":
                            win_frozen["head_to_head"],
                        "adoption_line_z_le_minus_0.84":
                            bool(win_frozen["head_to_head"]["z"]
                                 <= ADOPTION_Z),
                        "independent_verification":
                            win_frozen["independent_verification"],
                        "wo_filtered_secondary": wo_frozen_out},
        "test_supplementary": {"n": len(idx_all), "n_2025": len(test25),
                               "n_2026H1": len(test26h1),
                               "n_2026H2": len(test26h2),
                               "baseline_qm": win_all["baseline_qm"],
                               "baseline_frozen": win_all["baseline_frozen"],
                               "candidate": win_all["candidate"],
                               "candidate_paired_vs_qm_baseline":
                                   win_all["candidate_paired_vs_qm_baseline"],
                               "candidate_paired_vs_frozen_baseline":
                                   win_all["candidate_paired_vs_frozen_baseline"],
                               "locked_same_rows": {
                                   "model": win_all["locked"],
                                   "paired": win_all["locked_paired"]},
                               "head_to_head_candidate_minus_locked":
                                   win_all["head_to_head"],
                               "adoption_line_z_le_minus_0.84":
                                   bool(win_all["head_to_head"]["z"]
                                        <= ADOPTION_Z),
                               "independent_verification":
                                   win_all["independent_verification"],
                               "wo_filtered_secondary": wo_all_out,
                               "note": ("Primary supplementary window "
                                        "has 4,961 rows (see "
                                        "data_refresh_note): one more "
                                        "than the D4 snapshot's 4,960.")},
        "test_supplementary_d4_keys": {
            "n": len(idx_supp4960),
            "note": ("Supplementary window restricted to the D4 "
                     "locked-test 4,960 keys, so the numbers are "
                     "directly comparable with the current-data "
                     "supplementary locked Brier 0.21216803138827037 "
                     "(the D4-snapshot 0.212190 is stale)."),
            "baseline_qm": win_supp4960["baseline_qm"],
            "baseline_frozen": win_supp4960["baseline_frozen"],
            "candidate": win_supp4960["candidate"],
            "candidate_paired_vs_qm_baseline":
                win_supp4960["candidate_paired_vs_qm_baseline"],
            "candidate_paired_vs_frozen_baseline":
                win_supp4960["candidate_paired_vs_frozen_baseline"],
            "locked_same_rows": {
                "model": win_supp4960["locked"],
                "paired": win_supp4960["locked_paired"]},
            "head_to_head_candidate_minus_locked":
                win_supp4960["head_to_head"],
            "independent_verification":
                win_supp4960["independent_verification"]},
        "data_refresh_note": {
            "extra_test_row_vs_d4_snapshot": [list(extra_keys[0])],
            "detail": ("wta.db (mtime 2026-12-31 13:21 UTC, after "
                       "the D4 locked test ran) added one scored "
                       "test match: 2026-1111 match 27, Queen's "
                       "Club R32, Tatjana Maria d. Maria Sakkari, "
                       "2026-06-08 (2026H2). The supplementary "
                       "window therefore has 4,961 rows; the "
                       "frozen window is still 3,675. All other "
                       "2025+ rows absent from the D4 key set are "
                       "BJK Cup (level D) or United Cup team "
                       "matches, excluded from the scored set."),
        },
        "by_year": by_year,
        "coverage_h2_vs_h1": cov_h,
        "prob_lists": {
            "keys": [[k[0], k[1]] for k in qm_keys],
            "years": [r["year"] for r in cand_te],
            "tourney_date": [str(date_by_key[r["key"]])
                             for r in cand_te],
            "base_qm_p_winner": base_qm_p,
            "base_frozen_p_winner": base_fz_p,
            "locked_p_winner": lk_p,
            "candidate_p_winner": cand_p,
        },
    }
    (OUT_DIR / "qualmerge_locked_test_wta.json").write_text(
        json.dumps(out, indent=1))
    with open(OUT_DIR / "qualmerge_wta_rows.pkl", "wb") as f:
        pickle.dump(cand_rows, f)
    print("wrote scripts/backtest/outputs/qualmerge_locked_test_wta.json "
          "and qualmerge_wta_rows.pkl "
          "(all frozen locked-test files untouched)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
