#!/usr/bin/env python3
"""ATP RE-SCREEN, Phase D, D4 + 10% THRESHOLD RUN (2026-12-31). COPY of
run_logreg_round4_atp_d1d2_z10.py with the D4 Challenger/Qualifying
Elo feature wired in (the z10 file and its default behavior are
untouched; the frozen 21-col 10% pipeline stays reproducible).
Does NOT run the locked test, does NOT adopt a model, does NOT
commit, does NOT deploy.

D4 (see features.py, "D4" section, for the full design note):
interpretation (b) -- a SEPARATE parallel Elo (ChallEloState),
updated only on Challenger/Qualifying matches from Sackmann
atp_matches_qual_chall_*.csv, read as one extra A-minus-B column
chall_elo_diff (index 59) alongside the existing elo_diff. The
main Elo is untouched (reading (a) -- feeding Chall/Qual matches
into the main Elo update -- would move the frozen Elo baseline
and every locked model built on it, and is a separate decision
for Au). The D4 column is tested as a fresh batch on top of the
final adopted set ("chall-elo-d4", z <= -1.282) after the D1/D2
swaps, plus a re-check at the final (C, l1_ratio). It has no old
counterpart, so no replacement rule applies to it.

Changes vs run_logreg_round4_atp_d1d2_z10.py:
1. One new column (index 59, appended so 0-58 are unchanged):
   chall_elo_diff.
2. build_rows_d1d2_d4 takes qual=Chall/Qual rows and feeds a
   ChallEloState through a pointer that advances through the qual
   matches sorted by chall_qual_sort_key, strictly before the
   current main match's main_match_sort_key (see features.py).
   No other walk-forward state ever sees a qual match, so
   columns 0-49 stay bit-identical to round-4 (verified by the
   same identity check) and columns 53-58 bit-identical to the
   D1/D2 rows.
3. --out-tag defaults to "_atp_d1d2_d4_z10" (a bare run can no
   longer overwrite logreg_round4_atp_d1d2_z10.json or any ATP
   rows pickle).

Outputs: logreg_round4_atp_d1d2_d4_z10.json +
atp_rows_round4_atp_d1d2_d4_z10.pkl. The locked test is never run
here; no test rows exist in this run.

Usage (repo root, project venv):
    .venv/bin/python -m scripts.backtest.run_logreg_round4_atp_d1d2_d4_z10

Original D3 docstring follows. COPY of run_logreg_round4.py
with the D1/D2 features wired in (the round-4 file and its default
behavior are untouched; the frozen 20-col pipeline stays
reproducible). Worker 5, ATP forward selection on the improved
feature set. Does NOT run the locked test, does NOT adopt a model,
does NOT commit, does NOT deploy.

Scope (Au, Dec 30, 2026): D1/D2 apply to ATP as well as WTA.
D1 (rest split + approx-match-date games windows) and D2 (weekly
pre-match rankings) are tour-agnostic improvements; this runner
re-screens the ATP model on the improved pool.

Changes vs run_logreg_round4.py:
1. Six new columns (indices 53-58 of the extended registry,
   appended so 0-52 of the shared ATP registry are unchanged):
   acute_rest_diff, layoff_logdays_diff, games7_clean_diff,
   games14_clean_diff (D1), weekly_logrank_diff,
   weekly_logpoints_diff (D2).
2. build_rows_d1d2 takes weekly=WeeklyRankings and feeds a SECOND
   FatigueState (fatigue_approx) with match_date=approx_match_date
   for the new D1 features. The original FatigueState keeps being
   fed plain tourney_dates, so rest_diff / games7_diff /
   games14_diff / prevmin_diff are BIT-IDENTICAL to the round-4
   rows (verified by the identity check in main() against a fresh
   run_logreg_round4.build_rows on the same matches). Feeding approx
   dates into the shared state would have distorted the old
   features (rest measured from a later last_date goes negative
   and clamps to 0).
3. Selection data is 2001-2024 ONLY: load_matches_with_serve(conn)
   defaults to end_year=2024, exactly as round-4 does, so NO
   2025-2026 row exists in this run at all (no test rows are built,
   none are read). The locked test is never run here.
4. Entry threshold (Au, Dec 30, 2026 -- 10% run): z <= -1.282
   (10% one-sided), replacing the 5% -1.645. The batch ORDER is the
   round-4 order (point-serve, momentum, clutch, event-games,
   retirement, elo-x-bo5) on top of the 16-col base, so the trace
   is directly comparable to logreg_round4.json; the D1/D2 swaps
   are tested after the round-4 batches, then re-checked against
   the final set at the final (C, l1_ratio).
5. Replacement rule (Worker 3 bug #7, same as WTA D3b): the new
   features correlate strongly with the old ones, so they enter
   only as REPLACEMENTS. The D1 batch is tested as a swap against
   the adopted old fatigue columns (or fresh if the old batch was
   dropped); the D2 batch likewise against the year-end ranking
   columns. run_batch refuses any adoption that would put a new
   feature and its old counterpart in the same set, and the final
   set is asserted replacement-clean before output.
6. --out-tag defaults to "_atp_d1d2_d4_z10" (a bare run can no
   longer overwrite logreg_round4.json, the 5% file, the D1/D2
   z10 file, or any ATP rows pickle).
7. Refit gate (mandatory): after selection, the chosen columns are
   refit on train (2001-2022) at the FROZEN hyperparameters
   (C=0.01, l1_ratio=0.0) and must reproduce the selection
   validation Brier within +/-0.0005, or the run STOPS with a
   mismatch (no output is written).
8. Independent verification (Au: "二次核准数据和步骤，不要出错"):
   the final validation Brier and the paired D/z vs the Elo
   baseline are recomputed from the raw probability lists by
   independent code (not metrics.paired_diff / score_outcome),
   and every adopted batch's entry z is re-run independently from
   the saved per-batch probability lists. A disagreement stops
   the run before output is written.

Known limitation (same as WTA D3b, NOT fixed here): age_x_load7
is age_diff * games7_diff (the OLD games7 window). If the D1
swap replaces games7_diff with games7_clean_diff, age_x_load7
still references the old window. No age_x_load7_clean column is
introduced in this run: the improved pool is exactly the existing
ATP features + the six D1/D2 columns + the one D4 column.

Outputs: logreg_round4_atp_d1d2_d4_z10.json + atp_rows_round4_atp_d1d2_d4_z10.pkl.
The locked test is never run here; no test rows exist in this run.

Usage (repo root, project venv):
    .venv/bin/python -m scripts.backtest.run_logreg_round4_atp_d1d2_d4_z10

Original round-4 docstring follows (procedure unchanged except
the threshold and the D1/D2 additions above):

  Round-4 features: cross-model benchmark items 1-6, tested on top
  of the 16-column adopted set from the benchmark round.
  (see run_logreg_round4.py for the full item list)
"""

import argparse
import datetime as _dt
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from align import MAIN_TOUR_LEVELS, _is_team_exhibition  # noqa: E402
from db import get_connection  # noqa: E402
from elo_state import EloState  # noqa: E402
from features import (  # noqa: E402
    ChallEloState,
    ClutchState,
    EventState,
    FatigueState,
    FormState,
    PointServeState,
    RecentServeState,
    RetirementState,
    ServeState,
    WeeklyRankings,
    WinRateState,
    age_years,
    approx_match_date,
    chall_qual_sort_key,
    load_chall_qual_matches,
    main_match_sort_key,
    parse_score,
)
from logreg import (  # noqa: E402
    COL as ORIG_COL,
    FEATURE_NAMES as ORIG_FEATURE_NAMES,
    load_dob,
    load_matches_with_serve,
    load_year_end_rankings,
    tour_mean_minutes,
)
from metrics import paired_diff  # noqa: E402
from run_logreg_serve import (  # noqa: E402
    _fit_and_select,
    _matched_pinnacle_keys,
    _paired_vs_baseline,
    _p_winner,
)

import run_logreg_round4 as r4_orig  # noqa: E402
import run_logreg_serve as _rls  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"

# --- Extended registry: shared ATP registry (53 cols, 0-52)
# unchanged, six D1/D2 columns appended (53-58), one D4 column
# appended (59). ---
FEATURE_NAMES = list(ORIG_FEATURE_NAMES) + [
    "acute_rest_diff", "layoff_logdays_diff",
    "games7_clean_diff", "games14_clean_diff",
    "weekly_logrank_diff", "weekly_logpoints_diff",
    "chall_elo_diff",
]
COL = {name: i for i, name in enumerate(FEATURE_NAMES)}
N_COLS = len(FEATURE_NAMES)  # 60: ATP registry (53) + 6 D1/D2 + 1 D4
# _fit_and_select resolves FEATURE_NAMES in its own module
# namespace; point it at the extended list (indices 0-52
# unchanged). This rebinds only the imported reference inside
# this process; the shared ATP files on disk are untouched.
_rls.FEATURE_NAMES = FEATURE_NAMES

# ATP weekly ranking files (Sackmann). They live OUTSIDE the repo, in
# the tsa-vm data tree (NOT <repo>/data/tennis_atp, which does not
# exist -- the first run of this script failed on exactly that path).
# Verified on this machine by Worker 3 / the task brief: 7 files,
# 3,420,455 rows, 1973-08-27 -> 2026-06-08. The runner prints the
# actual loaded coverage and asserts it covers validation (2023-2024)
# fully.
ATP_WEEKLY_GLOB = str(REPO_ROOT.parent / "data" / "tennis_atp"
                      / "atp_rankings_*.csv")

# D4: ATP Challenger/Qualifying files (Sackmann). Same tsa-vm data
# tree as the weekly rankings (NOT <repo>/data, which has no ATP
# raw files). Verified on this machine: 49 files, 1978-2026,
# 240,471 rows; the runner loads to 2024 only (end_date below).
ATP_QUAL_CHALL_GLOB = str(REPO_ROOT.parent / "data" / "tennis_atp"
                          / "atp_matches_qual_chall_*.csv")
# D4 selection window: matches loaded to 2024 only, same as the
# main-tour load (load_matches_with_serve default end_year=2024).
D4_END_DATE = _dt.date(2024, 12, 31)

BASELINE = {"val_brier": 0.21846441507745834, "vs_pinnacle_D": 0.01626537711788756}
# Adopted set after the benchmark round (logreg_benchmark.json).
BASE_NAMES = ["elo_diff", "rest_diff", "games7_diff", "games14_diff",
              "prevmin_diff", "age_diff", "age_x_bo5", "age_x_close",
              "age_x_load7", "hold_rec_diff", "break_rec_diff",
              "age_x_hold_diff", "exp_diff", "surf_exp_diff",
              "logrank_diff", "logpoints_diff"]
BASE_VAL_BRIER = 0.21282268218640088  # refit must reproduce this
# This runner builds 59 columns: 50 round-4 columns (indices
# 0-49; indices 50-52 of the shared registry -- home_x_* -- are
# not built by round-4 and stay 0.0 here) + 6 new D1/D2 columns
# (indices 53-58).
ROUND4_N_COLS = 50

# Entry bar (Au, Dec 30, 2026): z <= -1.282 (10% one-sided),
# replacing the 5% -1.645.
Z_BAR = -1.282
# One-sided tail labels for the z-bars used in the Dec 30 sweep, so a
# --z-bar override labels its output file correctly (a hardcoded "10%"
# string would mislabel every sweep file).
Z_LABELS = {-2.0: "2.5%", -1.645: "5%", -1.282: "10%",
            -1.0: "16%", -0.84: "20%", -0.5: "31%"}
# Frozen hyperparameters for the refit gate.
FROZEN_C = 0.01
FROZEN_L1 = 0.0
REFIT_TOL = 0.0005

# D1/D2 replacement map: new column -> old column(s) it replaces.
# acute_rest + layoff_logdays jointly split rest_diff; the two
# clean games windows replace games7/games14; the weekly-rank
# diffs replace the year-end ranking diffs (D2's purpose).
# D4: chall_elo_diff has NO old counterpart (it is a new signal
# alongside elo_diff, not a replacement), so it appears in
# neither map; the run_batch guard lets it through as a fresh add.
NEW_D4_COLS = ["chall_elo_diff"]
NEW_D1D2_COLS = ["acute_rest_diff", "layoff_logdays_diff",
                 "games7_clean_diff", "games14_clean_diff",
                 "weekly_logrank_diff", "weekly_logpoints_diff"]
REPLACEMENTS = {
    "acute_rest_diff": ["rest_diff"],
    "layoff_logdays_diff": ["rest_diff"],
    "games7_clean_diff": ["games7_diff"],
    "games14_clean_diff": ["games14_diff"],
    "weekly_logrank_diff": ["logrank_diff"],
    "weekly_logpoints_diff": ["logpoints_diff"],
}
REPLACED_BY = {}
for _new, _olds in REPLACEMENTS.items():
    for _old in _olds:
        REPLACED_BY.setdefault(_old, []).append(_new)


def _is_scored(m):
    return m["tourney_level"] in MAIN_TOUR_LEVELS and not _is_team_exhibition(m["tourney_name"])


def _split_for(year):
    # Matches are loaded to 2024 only, so the test branch is
    # unreachable in this run (no 2025-2026 rows exist). Kept for
    # parity with run_logreg_round4.
    if year <= 2022:
        return "train"
    if year <= 2024:
        return "validate"
    return "test"


def _rank_feats(rankings, a_id, b_id, year):
    """(logrank_diff, logpoints_diff) from the previous year's
    year-end ranking. Identical to run_logreg_round4._rank_feats."""
    ra = rankings.get((a_id, year - 1))
    rb = rankings.get((b_id, year - 1))
    if ra is None or rb is None or ra[0] is None or rb[0] is None:
        logrank_d = 0.0
    else:
        logrank_d = math.log(rb[0]) - math.log(ra[0])
    if ra is None or rb is None or ra[1] is None or rb[1] is None:
        logpoints_d = 0.0
    else:
        logpoints_d = math.log(ra[1] + 1) - math.log(rb[1] + 1)
    return logrank_d, logpoints_d


def build_rows_d1d2_d4(matches, dob, tour_mean_min, rankings, weekly=None,
                      qual=None):
    """One walk. Returns rows for scored matches, year >= 2001, plus
    a coverage dict for the new features.

    Row x is indexed by the extended COL registry (N_COLS = 60
    entries). Columns 0-49 are built by the IDENTICAL computation
    as run_logreg_round4.build_rows, so the base refit must
    reproduce 0.2128 and the identity check in main() must find
    zero movement on those columns. Columns 50-52 (home_x_*) are
    not built by round-4 and stay 0.0 here, as there.

    D1/D2 wiring (mirrors WTA D3b): TWO FatigueState instances.
    `fatigue` is fed plain tourney_dates exactly as before.
    `fatigue_approx` is fed match_date=approx_match_date(...) and
    serves only the new D1 columns (diffs_split + diffs_clean).
    `weekly` is a WeeklyRankings (D2); the weekly diffs are read
    against the approx match date, strictly-before, same
    convention as rank_before.

    D4 wiring: ONE ChallEloState, fed ONLY on Challenger/
    Qualifying matches (qual= rows from load_chall_qual_matches,
    pre-sorted by chall_qual_sort_key). Before the features of
    each main match are read, the pointer advances through every
    qual match whose sort key is strictly less than the current
    main match's main_match_sort_key -- i.e. only Chall/Qual
    matches from tournaments starting on or before this match's
    tournament start date are ever visible (no lookahead; a
    qualifier's main-draw match sees their qualifying wins
    because qual matches sort before main-draw matches of the
    same (date, tourney_id)). No other state ever sees a qual
    match, so columns 0-58 are bit-identical to the D1/D2 rows.
    qual=None -> chall_elo_diff stays 0.0 (defensive; main()
    always passes one).
    """
    elo = EloState()
    serve = ServeState()
    recent_serve = RecentServeState()
    point_serve = PointServeState()
    form = FormState()
    fatigue = FatigueState(tour_mean_minutes=tour_mean_min)
    # D1: second fatigue state, fed with approx match dates, for
    # the D1 columns only (see module docstring).
    fatigue_approx = FatigueState(tour_mean_minutes=tour_mean_min)
    # D4: parallel Challenger/Qualifying Elo (see module docstring).
    chall_elo = ChallEloState()
    qi = 0
    n_qual = len(qual) if qual is not None else 0
    clutch = ClutchState()
    event = EventState()
    retire = RetirementState()
    winrate = WinRateState()
    rows = []
    cov = {"point_serve_n": 0, "point_serve_ok": 0,
           "clutch_tb_n": 0, "clutch_tb_any": 0,
           "ret_flag_n": 0, "ret_flag_nonzero": 0,
           # D1/D2: new-feature coverage (year >= 2023 rows only).
           "d1d2_n": 0,
           "acute_nonzero": 0, "layoff_nonzero": 0,
           "g7c_nonzero": 0, "g14c_nonzero": 0,
           "weekly_n": 0, "weekly_both": 0, "weekly_nonzero": 0,
           # D4: new-feature coverage (year >= 2023 rows only).
           "d4_n": 0, "d4_nonzero": 0, "d4_both_hist": 0}
    for m in matches:
        date = m["tourney_date"]
        year = date.year
        # D1: reconstructed match date (tourney start + round
        # offset), computed for EVERY match (scored or not) because
        # the fatigue_approx state update below needs it too.
        approx_date = approx_match_date(date, m.get("round"))
        # D4: advance the Challenger/Qualifying pointer before any
        # feature is read for this match (see function docstring).
        if qual is not None:
            mkey = main_match_sort_key(m)
            while qi < n_qual and chall_qual_sort_key(qual[qi]) < mkey:
                chall_elo.update_match(qual[qi])
                qi += 1
        w_id, l_id = m["winner_id"], m["loser_id"]
        a_id, b_id = (w_id, l_id) if w_id < l_id else (l_id, w_id)
        w_games, l_games, _sets, retired, walkover = parse_score(m.get("score"))
        total_games = w_games + l_games
        p_base_winner, _, _, _ = elo.predict(w_id, l_id, m["surface"])
        if year >= 2001 and _is_scored(m):
            y = 1 if a_id == w_id else 0
            p_cal_a, p_blended_a, blended_a, blended_b = elo.predict(
                a_id, b_id, m["surface"])
            elo_diff = blended_a - blended_b
            # D4: Challenger/Qualifying Elo diff, pre-match state.
            chall_d = chall_elo.diff(a_id, b_id, m["surface"])
            hold_d, brk_d = serve.diffs(a_id, b_id, m["surface"])
            hold_rec_d, brk_rec_d = recent_serve.diffs(
                a_id, b_id, m["surface"], date)
            rest_d, g7_d, g14_d, pmin_d = fatigue.diffs(a_id, b_id, date)
            # D1: split rest + clean games windows, read from the
            # approx-dated state against the approx match date.
            acute_d, layoff_d = fatigue_approx.diffs_split(
                a_id, b_id, approx_date)
            g7c_d, g14c_d = fatigue_approx.diffs_clean(
                a_id, b_id, approx_date)
            # D2: weekly pre-match ranking diffs, strictly before
            # the approx match date. weekly=None -> neutral 0.0
            # (defensive; main() always passes one).
            if weekly is not None:
                wlr_d, wlp_d = weekly.weekly_rank_diff(
                    a_id, b_id, approx_date)
            else:
                wlr_d, wlp_d = 0.0, 0.0
            age_a = age_years(dob.get(a_id), date)
            age_b = age_years(dob.get(b_id), date)
            age_d = 0.0 if age_a is None or age_b is None else age_a - age_b
            bo5 = 1.0 if m.get("best_of") == 5 else 0.0
            close = 1.0 - abs(2.0 * p_blended_a - 1.0)
            # --- round-4 columns ---
            (first_d, second_d, ace_d, df_d,
             bpc_d, bps_d) = point_serve.diffs(a_id, b_id, m["surface"])
            mom_d = form.momentum_diff(a_id, b_id, date)
            tb_d, dec_d, come_d = clutch.diffs(a_id, b_id)
            ev_d = event.diff(a_id, b_id, m["tourney_id"])
            ret_s_d, ret_o_d = retire.diffs(a_id, b_id, date)
            _wp_d, _swp_d, exp_d, sexp_d = winrate.diffs(
                a_id, b_id, m["surface"])
            logrank_d, logpoints_d = _rank_feats(rankings, a_id, b_id, year)
            x = [0.0] * N_COLS
            x[COL["elo_diff"]] = elo_diff
            x[COL["rest_diff"]] = rest_d
            x[COL["games7_diff"]] = g7_d
            x[COL["games14_diff"]] = g14_d
            x[COL["prevmin_diff"]] = pmin_d
            x[COL["age_diff"]] = age_d
            x[COL["age_x_bo5"]] = age_d * bo5
            x[COL["age_x_close"]] = age_d * close
            x[COL["age_x_load7"]] = age_d * g7_d
            x[COL["hold_rec_diff"]] = hold_rec_d
            x[COL["break_rec_diff"]] = brk_rec_d
            x[COL["age_x_hold_diff"]] = age_d * hold_d
            x[COL["exp_diff"]] = exp_d
            x[COL["surf_exp_diff"]] = sexp_d
            x[COL["logrank_diff"]] = logrank_d
            x[COL["logpoints_diff"]] = logpoints_d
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
            # D1/D2 new columns (indices 53-58).
            x[COL["acute_rest_diff"]] = acute_d
            x[COL["layoff_logdays_diff"]] = layoff_d
            x[COL["games7_clean_diff"]] = g7c_d
            x[COL["games14_clean_diff"]] = g14c_d
            x[COL["weekly_logrank_diff"]] = wlr_d
            x[COL["weekly_logpoints_diff"]] = wlp_d
            # D4 new column (index 59).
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
                # D1/D2: new-feature coverage.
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
        # D1: the approx-dated state is fed the SAME match with
        # match_date=approx_match_date (its last_date / games entries
        # are keyed by the reconstructed played date).
        fatigue_approx.update(w_id, l_id, date, total_games,
                              m.get("minutes"), match_date=approx_date)
        clutch.update(w_id, l_id, m.get("score"), m.get("best_of"))
        event.update(w_id, l_id, m["tourney_id"], total_games)
        retire.update(w_id, l_id, date, retired)
        winrate.update(w_id, l_id, m["surface"])
    # D4: how much of the qual file the walk actually consumed
    # (rows dated after the last main match stay unfed; they
    # affect no row and are reported, not silently dropped).
    cov["d4_qual_rows"] = n_qual
    cov["d4_qual_fed"] = chall_elo.n_fed
    cov["d4_qual_skipped_walkover"] = chall_elo.n_skipped_walkover
    cov["d4_qual_skipped_same_player"] = chall_elo.n_skipped_same_player
    cov["d4_qual_players"] = chall_elo.n_players()
    return rows, cov


def _summarize(result, label, base_p_win, cur_p_win, val_rows, matched_keys):
    """Attach paired diffs + vs-Pinnacle D; strip the prob list."""
    p_win = result["p_winner_val"]
    result["paired_vs_baseline"] = _paired_vs_baseline(p_win, base_p_win)
    result["paired_vs_current_best"] = _paired_vs_baseline(p_win, cur_p_win)
    for key in ("paired_vs_baseline", "paired_vs_current_best"):
        result[key] = {k: (float(v) if isinstance(v, float) else v)
                       for k, v in result[key].items()}
    val_pos = {r["key"]: i for i, r in enumerate(val_rows)}
    keys = [k for k in matched_keys if k in val_pos]
    result["vs_pinnacle"] = paired_diff(
        [p_win[val_pos[k]] for k in keys],
        [matched_keys[k] for k in keys])
    del result["p_winner_val"]
    d = result["paired_vs_current_best"]
    print(f"  {label}: C={result['C']} l1={result['l1_ratio']} "
          f"val Brier={result['val_brier']:.4f} "
          f"vs current-best D={d['D']:.4f} z={d['z']:.2f} "
          f"vs baseline D={result['paired_vs_baseline']['D']:.4f} "
          f"z={result['paired_vs_baseline']['z']:.2f} "
          f"vs Pinnacle D={result['vs_pinnacle']['D']:.4f}")
    return result


def _fit_fixed(train_rows, rows, cols, C, l1_ratio):
    """One fit at a fixed (C, l1_ratio); returns probs + metrics.
    Mirror of the WTA D3b _fit_fixed, on the extended ATP registry."""
    from logreg import Standardizer, fit_logreg, predict_proba
    from metrics import score_outcome
    Xtr = np.array([r["x"] for r in train_rows])[:, cols]
    ytr = np.array([r["y"] for r in train_rows])
    X = np.array([r["x"] for r in rows])[:, cols]
    y = np.array([r["y"] for r in rows])
    scaler = Standardizer().fit(Xtr)
    clf = fit_logreg(scaler.transform(Xtr), ytr, C, l1_ratio)
    p_a = predict_proba(clf, scaler.transform(X))
    p_win = [_p_winner(p, yy) for p, yy in zip(p_a, y)]
    m = score_outcome(p_win)
    return {
        "C": C, "l1_ratio": l1_ratio, "val_brier": m["brier"],
        "val_log_loss": m["log_loss"], "val_accuracy": m["accuracy"],
        "coef": [float(c) for c in clf.coef_[0]],
        "feature_names": [FEATURE_NAMES[c] for c in cols],
        "p_winner_val": p_win,
    }


# ---------------------------------------------------------------------------
# Independent verification helpers (Au: "二次核准"). These re-derive
# the numbers from the raw probability lists with plain arithmetic
# only -- they do NOT call metrics.paired_diff / score_outcome /
# run_logreg_serve._paired_vs_baseline, so a bug in those paths
# cannot hide in both computations.
# ---------------------------------------------------------------------------

def _clip_indep(p):
    return min(max(p, 1e-15), 1.0 - 1e-15)


def _brier_independent(p_winner_list):
    """mean((1 - p_winner)^2), plain arithmetic."""
    ps = [_clip_indep(p) for p in p_winner_list]
    return sum((1.0 - p) ** 2 for p in ps) / len(ps)


def _paired_independent(p_cand, p_base):
    """Paired Brier D / se / z, candidate minus base, plain
    arithmetic (same formula as metrics.paired_diff, re-derived)."""
    assert len(p_cand) == len(p_base)
    n = len(p_cand)
    ds = [((1.0 - _clip_indep(pc)) ** 2 - (1.0 - _clip_indep(pb)) ** 2)
          for pc, pb in zip(p_cand, p_base)]
    mean_d = sum(ds) / n
    var = sum((d - mean_d) ** 2 for d in ds) / (n - 1) if n > 1 else 0.0
    se = math.sqrt(var / n) if n > 1 else 0.0
    return {"n": n, "D": mean_d, "se": se,
            "z": mean_d / se if se > 0 else 0.0}


def _pearson(xs, ys):
    """Pearson correlation, plain arithmetic."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs)
                    * sum((y - my) ** 2 for y in ys))
    return num / den if den > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description="ATP re-screen D1/D2 (validation only)")
    ap.add_argument("--z-bar", type=float, default=Z_BAR,
                    help="adoption bar: paired Brier z vs current best "
                         "(default -1.282, Au Dec 30 2026; 10% one-sided)")
    ap.add_argument("--out-tag", type=str, default="_atp_d1d2_d4_z10",
                    help="suffix for output files (default _atp_d1d2_d4_z10; "
                         "a bare run must NOT overwrite logreg_round4.json, "
                         "the 5% file, or the D1/D2 z10 file)")
    args = ap.parse_args()
    z_bar = args.z_bar
    print(f"z-bar = {z_bar}; out-tag = {args.out_tag!r}")

    conn = get_connection()
    # end_year defaults to 2024 (same call as round-4): selection
    # uses ONLY 2001-2024 data. No 2025-2026 row exists in this run.
    matches = load_matches_with_serve(conn)
    max_date = max(m["tourney_date"] for m in matches)
    min_date = min(m["tourney_date"] for m in matches)
    print(f"Matches loaded (to 2024): {len(matches)}; date range "
          f"{min_date} -> {max_date}")
    assert max_date.year <= 2024, (
        f"LEAKAGE GUARD: loaded matches run to {max_date}, past 2024; "
        f"selection must use 2001-2024 only")
    # D2: weekly pre-match rankings (Sackmann weekly files, loaded
    # once; they end 2026-06-08, which covers train+validation).
    weekly = WeeklyRankings.from_csv_glob(ATP_WEEKLY_GLOB)
    cov_w = weekly.coverage()
    print(f"Weekly rankings loaded: n_rows={cov_w[0]} "
          f"n_players={cov_w[1]} dates {cov_w[2]} -> {cov_w[3]} "
          f"(dup keys dropped: {weekly.n_dup_keys_dropped}, "
          f"dup rows dropped: {weekly.n_dup_rows_dropped})")
    assert cov_w[2] <= _dt.date(2023, 1, 1) and cov_w[3] >= _dt.date(2024, 12, 31), (
        f"weekly rankings {cov_w[2]}->{cov_w[3]} do not cover validation 2023-2024")
    dob = load_dob(conn)
    rankings = load_year_end_rankings(conn)
    tour_mean_min = tour_mean_minutes(matches)
    print(f"tour mean minutes (train) = {tour_mean_min:.1f}; "
          f"year-end ranking rows = {len(rankings)}")
    # D4: Challenger/Qualifying matches (Sackmann qual_chall files,
    # to 2024 only -- same window as the main-tour load).
    qual, qual_stats = load_chall_qual_matches(
        [ATP_QUAL_CHALL_GLOB], end_date=D4_END_DATE)
    print(f"Chall/Qual matches loaded: kept={qual_stats['n_rows_kept']} "
          f"(read {qual_stats['n_rows_read']}, "
          f"dropped after {D4_END_DATE}: "
          f"{qual_stats['n_dropped_after_end_date']}, skipped: "
          f"{qual_stats['n_skipped_no_ids'] + qual_stats['n_skipped_bad_date']}); "
          f"levels={qual_stats['levels']}; dates {qual_stats['date_range']}")
    assert all(chall_qual_sort_key(qual[i]) <= chall_qual_sort_key(qual[i + 1])
               for i in range(len(qual) - 1)), (
        "qual matches are not sorted by chall_qual_sort_key; "
        "the pointer advance in build_rows_d1d2_d4 requires it")

    rows, cov = build_rows_d1d2_d4(matches, dob, tour_mean_min, rankings,
                                  weekly=weekly, qual=qual)
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "validate"]
    test_rows = [r for r in rows if r["split"] == "test"]
    print(f"Rows: train={len(train_rows)} validate={len(val_rows)} "
          f"test={len(test_rows)} (test must be 0: loaded to 2024 only)")
    assert len(test_rows) == 0, (
        f"test rows {len(test_rows)} != 0; a 2025-2026 row leaked in")
    # Round-4 reference counts (logreg_round4.json): train 59,167,
    # validate 5,464. The walk must reproduce them exactly.
    assert len(train_rows) == 59167, (
        f"train rows {len(train_rows)} != round-4 59167")
    assert len(val_rows) == 5464, (
        f"validation rows {len(val_rows)} != round-4 5464")
    print("  split counts verified: train=59167, validate=5464 "
          "(round-4), test=0")
    # Row counts by year (leakage double-check: no 2025-2026 rows,
    # validation years exactly 2023-2024).
    by_year = {}
    for r in rows:
        by_year[r["year"]] = by_year.get(r["year"], 0) + 1
    val_years = sorted({r["year"] for r in val_rows})
    print(f"  validation years: {val_years}; "
          f"2023 rows={by_year.get(2023)}, 2024 rows={by_year.get(2024)}; "
          f"max row year={max(by_year)}")
    assert val_years == [2023, 2024], val_years
    assert max(by_year) == 2024, max(by_year)

    # --- Identity check vs the ORIGINAL round-4 builder: old
    # columns (0-49) and the Elo baseline probability must be
    # bit-identical on every shared row key. Any movement means
    # the D1/D2 wiring changed an old builder (the two-
    # FatigueState split is supposed to prevent exactly that) --
    # fail loudly instead of selecting on moved features.
    print("Identity check vs run_logreg_round4.build_rows ...",
          flush=True)
    orig_rows, _orig_cov = r4_orig.build_rows(
        matches, dob, tour_mean_min, rankings)
    orig_by_key = {r["key"]: r for r in orig_rows}
    new_by_key = {r["key"]: r for r in rows}
    shared = sorted(set(orig_by_key) & set(new_by_key))
    print(f"  shared rows={len(shared)}, "
          f"orig-only={len(set(orig_by_key) - set(new_by_key))}, "
          f"new-only={len(set(new_by_key) - set(orig_by_key))}",
          flush=True)
    assert len(shared) == len(rows) == len(orig_rows), (
        f"row-key mismatch: shared {len(shared)}, new {len(rows)}, "
        f"orig {len(orig_rows)}")
    max_diff = {c: 0.0 for c in range(ROUND4_N_COLS)}
    max_pbase_diff = 0.0
    for key in shared:
        o, n = orig_by_key[key], new_by_key[key]
        assert len(o["x"]) == ROUND4_N_COLS and len(n["x"]) == N_COLS, (
            key, len(o["x"]), len(n["x"]))
        for c in range(ROUND4_N_COLS):
            d = abs(o["x"][c] - n["x"][c])
            if d > max_diff[c]:
                max_diff[c] = d
        max_pbase_diff = max(max_pbase_diff,
                             abs(o["p_base_winner"] - n["p_base_winner"]))
    worst = max(max_diff.values())
    print(f"  old columns 0-49: max |diff| over {len(shared)} shared "
          f"rows = {worst:.3e} (worst column: "
          f"{max(max_diff, key=max_diff.get)}); "
          f"max |p_base_winner diff| = {max_pbase_diff:.3e}", flush=True)
    assert worst == 0.0, (
        f"old columns MOVED vs round-4 (max |diff| {worst:.3e}); "
        f"rebuild is not a clean extension")
    assert max_pbase_diff == 0.0, (
        f"Elo baseline moved vs round-4 ({max_pbase_diff:.3e})")
    print("  identity check PASSED: old columns bit-identical", flush=True)

    # --- ATP correlations: new vs old features, on validation rows
    # (WTA 2023 walk reported games7_clean vs games7 0.86,
    # games14_clean vs games14 0.91, acute_rest vs rest_diff 0.45,
    # layoff_logdays vs rest_diff 0.51). ---
    corrs = {}
    for new_name, old_name in (
            ("games7_clean_diff", "games7_diff"),
            ("games14_clean_diff", "games14_diff"),
            ("acute_rest_diff", "rest_diff"),
            ("layoff_logdays_diff", "rest_diff"),
            ("weekly_logrank_diff", "logrank_diff"),
            ("weekly_logpoints_diff", "logpoints_diff"),
            ("chall_elo_diff", "elo_diff")):
        corrs[f"{new_name}__vs__{old_name}"] = _pearson(
            [r["x"][COL[new_name]] for r in val_rows],
            [r["x"][COL[old_name]] for r in val_rows])
    print("Correlations (validation rows, n=5464):")
    for k, v in corrs.items():
        print(f"  {k}: {v:.3f}")

    # --- New-feature coverage / ranges per split (a dead or
    # degenerate new column must be visible before selection). ---
    def _new_col_cov(rs):
        out = {}
        for name in NEW_D1D2_COLS + NEW_D4_COLS:
            c = COL[name]
            vals = [r["x"][c] for r in rs]
            nz = sum(1 for v in vals if v != 0.0)
            out[name] = {
                "n": len(rs),
                "nonzero": nz,
                "nonzero_share": nz / len(rs) if rs else None,
                "min": min(vals) if vals else None,
                "max": max(vals) if vals else None,
            }
        return out
    new_cov = {}
    for label, rs in (("train_2001_2022", train_rows),
                      ("validate_2023_2024", val_rows)):
        new_cov[label] = _new_col_cov(rs)
        print(f"  new-feature coverage {label}: " + "; ".join(
            f"{name} {new_cov[label][name]['nonzero']}/{len(rs)} "
            f"({new_cov[label][name]['nonzero_share']:.1%}, "
            f"[{new_cov[label][name]['min']:.3g}, "
            f"{new_cov[label][name]['max']:.3g}])"
            for name in NEW_D1D2_COLS + NEW_D4_COLS))

    print(f"Validation coverage: point-serve data present "
          f"{cov['point_serve_ok']}/{cov['point_serve_n']} "
          f"({cov['point_serve_ok'] / cov['point_serve_n']:.1%}); "
          f"any clutch column nonzero "
          f"{cov['clutch_tb_any']}/{cov['clutch_tb_n']} "
          f"({cov['clutch_tb_any'] / cov['clutch_tb_n']:.1%}); "
          f"any retirement flag nonzero "
          f"{cov['ret_flag_nonzero']}/{cov['ret_flag_n']} "
          f"({cov['ret_flag_nonzero'] / cov['ret_flag_n']:.1%}); "
          f"weekly both ranked {cov['weekly_both']}/{cov['weekly_n']} "
          f"({cov['weekly_both'] / cov['weekly_n']:.1%}), "
          f"weekly nonzero {cov['weekly_nonzero']}/{cov['weekly_n']} "
          f"({cov['weekly_nonzero'] / cov['weekly_n']:.1%})")
    print(f"D4 coverage (validation rows): chall_elo nonzero "
          f"{cov['d4_nonzero']}/{cov['d4_n']} "
          f"({cov['d4_nonzero'] / cov['d4_n']:.1%}); both players "
          f"with Chall/Qual history {cov['d4_both_hist']}/{cov['d4_n']} "
          f"({cov['d4_both_hist'] / cov['d4_n']:.1%}); qual rows fed "
          f"{cov['d4_qual_fed']}/{cov['d4_qual_rows']} "
          f"(skipped W/O {cov['d4_qual_skipped_walkover']}, "
          f"same-player {cov['d4_qual_skipped_same_player']}), "
          f"players with Chall/Qual history {cov['d4_qual_players']}")
    matched_keys = _matched_pinnacle_keys(matches)
    base_p_win = [r["p_base_winner"] for r in val_rows]
    base_brier = _brier_independent(base_p_win)
    print(f"ATP Elo-baseline validation Brier (independent) = "
          f"{base_brier:.6f} (baseline file: 0.2188076901657965 "
          f"pooled n=6144; scored-set n here is 5464)")
    print(f"Pinnacle closing matched on validation: {len(matched_keys)}")

    base_cols = [COL[n] for n in BASE_NAMES]
    cur_best, _ = _fit_and_select(train_rows, val_rows, base_cols, "base")
    cur_p_win = cur_best["p_winner_val"]
    _summarize(cur_best, "base (benchmark final)", base_p_win, cur_p_win,
               val_rows, matched_keys)
    assert abs(cur_best["val_brier"] - BASE_VAL_BRIER) < 0.0005, (
        f"base refit {cur_best['val_brier']:.4f} does not reproduce 0.2128")
    print("  base refit reproduces logreg_benchmark 0.2128: OK")

    results = {"base": cur_best}
    adopted_cols = list(base_cols)
    # Selection trace for the independent re-verification at the
    # end: label -> (p_win list of the tested model, p_win list of
    # the then-current best it was tested against, recorded D/z).
    trace_p = {"base": (list(cur_p_win), None, None, None)}

    def run_batch(label, extra_cols, note=None):
        """Test one batch on top of the current best. Adopt iff
        paired z vs current best <= z_bar. Replacement guard:
        refuse any batch that would put a new D1/D2 feature
        alongside its already adopted old counterpart (or vice
        versa); the swap tests are the only path between old/new."""
        nonlocal adopted_cols, cur_best, cur_p_win
        for c in extra_cols:
            name = FEATURE_NAMES[c]
            for old in REPLACEMENTS.get(name, []):
                if COL[old] in adopted_cols:
                    print(f"  {label}: REFUSED by replacement rule "
                          f"({name} cannot coexist with adopted {old}); "
                          f"use the swap test")
                    return False
            for new in REPLACED_BY.get(name, []):
                if COL[new] in adopted_cols:
                    print(f"  {label}: REFUSED by replacement rule "
                          f"({name} cannot coexist with adopted {new}); "
                          f"use the swap test")
                    return False
        extra = [c for c in extra_cols if c not in adopted_cols]
        if not extra:
            print(f"  {label}: skipped (all columns already adopted)")
            return False
        cols = adopted_cols + extra
        prev_p = list(cur_p_win)
        best, _grid = _fit_and_select(train_rows, val_rows, cols, label)
        p_test = list(best["p_winner_val"])
        _summarize(best, label, base_p_win, cur_p_win, val_rows, matched_keys)
        d = best["paired_vs_current_best"]
        adopted = d["z"] <= z_bar
        best["adopted"] = adopted
        best["note"] = note
        results[label] = best
        trace_p[label] = (p_test, prev_p, d["D"], d["z"])
        print(f"    -> {'ADOPT' if adopted else 'DROP'} "
              f"(paired z vs current best = {d['z']:.2f})")
        if adopted:
            adopted_cols = list(cols)
            refit, _ = _fit_and_select(train_rows, val_rows, cols,
                                       label + " (adopted refit)")
            cur_p_win = refit["p_winner_val"]
            cur_best = best
        return adopted

    def run_swap_or_fresh(label, new_cols, old_cols, note=None):
        """D1/D2 replacement test for a new-feature group.

        If any old counterpart is in the adopted set, test the SWAP:
        adopted minus the old columns plus the new ones, head-to-head
        vs the current best (which contains the old ones). Adopt iff
        paired z <= z_bar; adoption REMOVES the old columns.
        If no old counterpart is adopted, test the new columns as a
        fresh batch on top of the adopted set (same rule).
        (Mirror of WTA D3b run_swap_or_fresh.)"""
        nonlocal adopted_cols, cur_best, cur_p_win
        new_idx = [COL[n] for n in new_cols]
        old_idx = [COL[n] for n in old_cols]
        old_in = [c for c in old_idx if c in adopted_cols]
        if old_in:
            mode = "swap"
            cols = ([c for c in adopted_cols if c not in old_idx]
                    + new_idx)
            replaced = [FEATURE_NAMES[c] for c in old_in]
        else:
            mode = "fresh"
            cols = adopted_cols + new_idx
            replaced = []
        prev_p = list(cur_p_win)
        best, _grid = _fit_and_select(train_rows, val_rows, cols, label)
        p_test = list(best["p_winner_val"])
        _summarize(best, label, base_p_win, cur_p_win, val_rows,
                   matched_keys)
        d = best["paired_vs_current_best"]
        adopted = d["z"] <= z_bar
        best["adopted"] = adopted
        best["mode"] = mode
        best["replaced"] = replaced
        best["note"] = note
        results[label] = best
        trace_p[label] = (p_test, prev_p, d["D"], d["z"])
        print(f"    -> {'ADOPT (' + mode + ')' if adopted else 'DROP (' + mode + ')'} "
              f"(paired z vs current best = {d['z']:.2f})"
              + (f"; replaced {replaced}" if adopted and replaced else ""))
        if adopted:
            adopted_cols = list(cols)
            refit, _ = _fit_and_select(train_rows, val_rows, cols,
                                       label + " (adopted refit)")
            cur_p_win = refit["p_winner_val"]
            cur_best = best
        return adopted

    # ---- round-4 batches, in the original order, at z <= -1.282 (10%) ----
    print("== round-4 round (z-bar -1.282, 10%) ==")
    run_batch("point-serve", [
        COL["first_win_diff"], COL["second_win_diff"],
        COL["ace_rate_diff"], COL["df_rate_diff"],
        COL["bp_conv_diff"], COL["bp_save_diff"],
    ], note="tour priors from train 2001-2022; NULL serve columns "
            "do not update the state")
    run_batch("momentum", [COL["momentum_diff"]],
              note="trajectory, not level; form level/residual dropped")
    run_batch("clutch", [
        COL["tb_winpct_diff"], COL["decset_winpct_diff"],
        COL["comeback_diff"],
    ], note="shrunk toward 0.5 / 0.5 / 0.19; literature says clutch "
            "persistence is weak")
    run_batch("event-games", [COL["event_games_diff"]],
              note="in-tournament progression, distinct from games7/14")
    run_batch("retirement", [
        COL["ret_self_diff"], COL["ret_opp_diff"],
    ], note="60-day window; RET marks the loser as the retiree")
    run_batch("elo-x-bo5", [COL["elo_x_bo5"]],
              note="one column; age_x_bo5 exists but elo x bo5 never tried")

    # ---- D1/D2 swaps, after the round-4 batches ----
    print("== D1/D2 swap round ==")
    run_swap_or_fresh(
        "fatigue-d1",
        ["acute_rest_diff", "layoff_logdays_diff",
         "games7_clean_diff", "games14_clean_diff"],
        ["rest_diff", "games7_diff", "games14_diff"],
        note="D1: acute_rest (min(days,7)) + layoff_logdays "
             "(ln(days/60) when days>60) + games7/14 windows before "
             "the approx match date; replaces rest_diff/games7_diff/"
             "games14_diff, never alongside them (Worker 3 bug #7)")
    run_swap_or_fresh(
        "ranking-d2",
        ["weekly_logrank_diff", "weekly_logpoints_diff"],
        ["logrank_diff", "logpoints_diff"],
        note="D2: weekly ranking strictly before the approx match "
             "date; replaces the year-end logrank/logpoints diffs, "
             "never alongside them (Worker 3 bug #7)")

    # ---- D4 test, after the D1/D2 swaps ----
    # Fresh add on top of the current best (no old counterpart, so
    # no swap): does a separate Challenger/Qualifying Elo carry
    # signal beyond the main-tour Elo already in the set?
    print("== D4 round ==")
    run_batch(
        "chall-elo-d4",
        [COL["chall_elo_diff"]],
        note="D4: separate Challenger/Qualifying Elo (K=32, surface "
             "blend prior 100, same formulas as the locked Elo), "
             "updated only on Chall/Qual matches, W/O skipped; "
             "A-minus-B blended diff. Tested as a fresh add: it has "
             "no old counterpart to replace.")

    # ---- D1/D2/D4 re-checks on validation (mirror of WTA D3b) ----
    # The new-feature groups get a second chance against the FULL
    # final set (after the standard batches above), at the final
    # model's (C, l1_ratio), as swap tests when their old
    # counterparts are in the final set, else as fresh adds. Same
    # z <= -1.282 bar. A swap adoption removes the old columns.
    # D4 has no old counterpart, so its re-check is always fresh.
    print("== D1/D2/D4 re-checks on validation ==")
    d1d2_rechecks = {}
    recheck_C, recheck_l1 = cur_best["C"], cur_best["l1_ratio"]
    recheck_base_p = list(cur_p_win)
    for label, new_names, old_names in (
        ("fatigue-d1-recheck",
         ["acute_rest_diff", "layoff_logdays_diff",
          "games7_clean_diff", "games14_clean_diff"],
         ["rest_diff", "games7_diff", "games14_diff"]),
        ("ranking-d2-recheck",
         ["weekly_logrank_diff", "weekly_logpoints_diff"],
         ["logrank_diff", "logpoints_diff"]),
        ("chall-elo-d4-recheck",
         ["chall_elo_diff"],
         []),
    ):
        new_idx = [COL[n] for n in new_names]
        old_idx = [COL[n] for n in old_names]
        if any(c in adopted_cols for c in new_idx):
            d1d2_rechecks[label] = {
                "adopted": False,
                "note": "already in the final set; no re-check needed",
            }
            print(f"  re-check {label}: already in final set, no re-check")
            continue
        old_in = [c for c in old_idx if c in adopted_cols]
        if old_in:
            mode = "swap"
            cols = ([c for c in adopted_cols if c not in old_idx]
                    + new_idx)
        else:
            mode = "fresh"
            cols = adopted_cols + new_idx
        prev_p = list(cur_p_win)
        res = _fit_fixed(train_rows, val_rows, cols, recheck_C, recheck_l1)
        p_win = list(res["p_winner_val"])
        paired = _paired_vs_baseline(p_win, recheck_base_p)
        entry = {
            "cols": new_names,
            "mode": mode,
            "replaced": [FEATURE_NAMES[c] for c in old_in],
            "C": recheck_C, "l1_ratio": recheck_l1,
            "val_brier": res["val_brier"],
            "paired_vs_final": {k: (float(v) if isinstance(v, float) else v)
                                for k, v in paired.items()},
            "trigger_rate": (
                sum(1 for r in val_rows
                    if any(r["x"][c] != 0.0 for c in new_idx))
                / len(val_rows)),
        }
        adopted = paired["z"] <= z_bar
        entry["adopted"] = bool(adopted)
        d1d2_rechecks[label] = entry
        trace_p[label] = (p_win, prev_p, paired["D"], paired["z"])
        print(f"  re-check {label} ({mode}): val Brier={res['val_brier']:.4f} "
              f"vs final D={paired['D']:.4f} z={paired['z']:.2f} "
              f"-> {'ADOPT' if adopted else 'DROP'}")
        if adopted:
            adopted_cols = list(cols)
            refit, _ = _fit_and_select(train_rows, val_rows, adopted_cols,
                                       f"final ({label} adopted)")
            _summarize(refit, f"final ({label} adopted)",
                       base_p_win, recheck_base_p, val_rows, matched_keys)
            cur_best = refit
            cur_p_win = refit["p_winner_val"]
            recheck_base_p = list(cur_p_win)
            recheck_C, recheck_l1 = cur_best["C"], cur_best["l1_ratio"]

    # ---- Replacement-clean assertion. If this fires, the selection
    # logic has a bug -- stop, do not write output. ----
    for _new, _olds in REPLACEMENTS.items():
        if COL[_new] in adopted_cols:
            for _old in _olds:
                assert COL[_old] not in adopted_cols, (
                    f"replacement rule violated: {_new} and {_old} "
                    f"both in the final set")
    final_names = [FEATURE_NAMES[c] for c in adopted_cols]
    print(f"Replacement rule verified: final set is clean "
          f"({final_names})")
    print(f"Final adopted set: {final_names}")
    print(f"Final validation Brier={cur_best['val_brier']:.4f} "
          f"vs Pinnacle D={cur_best['vs_pinnacle']['D']:.4f}")

    # ---- Final fit for the record + independent verification ----
    # Refit the final columns (grid search, as the selection does)
    # and cross-check every number by an independent path before
    # anything is written.
    final_refit, _ = _fit_and_select(train_rows, val_rows, adopted_cols,
                                     "final (record refit)")
    final_p = list(final_refit["p_winner_val"])
    sel_brier = final_refit["val_brier"]
    ind_brier = _brier_independent(final_p)
    ind_paired = _paired_independent(final_p, base_p_win)
    print(f"Independent cross-check: selection Brier={sel_brier:.16f}; "
          f"independent Brier={ind_brier:.16f}; "
          f"|diff|={abs(sel_brier - ind_brier):.3e}")
    assert abs(sel_brier - ind_brier) < 1e-9, (
        f"validation Brier disagrees between paths: selection "
        f"{sel_brier:.16f} vs independent {ind_brier:.16f}")
    print(f"  independent paired vs Elo baseline: D={ind_paired['D']:.16f} "
          f"se={ind_paired['se']:.6g} z={ind_paired['z']:.6f}")
    # _fit_and_select stores paired_vs_baseline on the best dict.
    assert abs(ind_paired["D"] - final_refit["paired_vs_baseline"]["D"]) < 1e-12, (
        "paired D disagrees between paths")
    assert abs(ind_paired["z"] - final_refit["paired_vs_baseline"]["z"]) < 1e-9, (
        "paired z disagrees between paths")
    print("  independent Brier + paired D/z agree with the selection path: OK")
    # Re-run every adopted batch's entry z independently from the
    # saved probability lists and confirm the adoption decision.
    print("Independent re-verification of entry z per adopted step:")
    for label, (p_test, p_prev, rec_D, rec_z) in trace_p.items():
        if label == "base" or p_prev is None:
            continue
        ind = _paired_independent(p_test, p_prev)
        adopted_rec = results.get(label, {}).get("adopted", None)
        if adopted_rec is None:
            adopted_rec = d1d2_rechecks.get(label, {}).get("adopted", None)
        ok = (abs(ind["D"] - rec_D) < 1e-12
              and abs(ind["z"] - rec_z) < 1e-9
              and ((ind["z"] <= z_bar) == bool(adopted_rec)))
        print(f"  {label}: recorded D={rec_D:.6f} z={rec_z:.4f}; "
              f"independent D={ind['D']:.6f} z={ind['z']:.4f}; "
              f"adopted={adopted_rec}; {'OK' if ok else 'MISMATCH'}")
        assert ok, f"entry-z re-verification failed for {label}"
    print("  all entry z re-verified independently: OK")

    # ---- Refit gate (mandatory): frozen hyperparameters must
    # reproduce the selection validation Brier within +/-0.0005. ----
    gate = _fit_fixed(train_rows, val_rows, adopted_cols,
                      FROZEN_C, FROZEN_L1)
    gate_brier = gate["val_brier"]
    gate_diff = abs(gate_brier - sel_brier)
    print(f"Refit gate: frozen (C={FROZEN_C}, l1={FROZEN_L1}) refit "
          f"Brier={gate_brier:.6f} vs selection Brier={sel_brier:.6f}; "
          f"|diff|={gate_diff:.6f} (tol {REFIT_TOL})")
    assert gate_diff <= REFIT_TOL, (
        f"REFIT GATE FAILED: frozen-hyperparameter refit {gate_brier:.6f} "
        f"does not reproduce selection Brier {sel_brier:.6f} "
        f"(|diff| {gate_diff:.6f} > {REFIT_TOL}); STOP, do not proceed")
    print("  refit gate PASSED")

    final = {
        "adopted_columns": final_names,
        "val_brier": sel_brier,
        "paired_vs_baseline": final_refit["paired_vs_baseline"],
        "vs_pinnacle": final_refit.get("vs_pinnacle"),
        "C": final_refit["C"],
        "l1_ratio": final_refit["l1_ratio"],
        "coef": final_refit["coef"],
        "coverage": cov,
        "baseline_val_brier": base_brier,
    }
    # vs_pinnacle needs the matched-keys computation (final_refit
    # from _fit_and_select has no vs_pinnacle; compute it here the
    # same way _summarize does).
    val_pos = {r["key"]: i for i, r in enumerate(val_rows)}
    keys = [k for k in matched_keys if k in val_pos]
    final["vs_pinnacle"] = paired_diff(
        [final_p[val_pos[k]] for k in keys],
        [matched_keys[k] for k in keys])
    print(f"Final validation Brier={final['val_brier']:.6f} "
          f"vs Pinnacle D={final['vs_pinnacle']['D']:.6f}")

    # Cache the rows (test rows do not exist in this run).
    rows_cache = OUT_DIR / f"atp_rows_round4{args.out_tag}.pkl"
    OUT_DIR.mkdir(exist_ok=True)
    with open(rows_cache, "wb") as f:
        pickle.dump(rows, f)
    print(f"Cached {len(rows)} rows -> {rows_cache}")

    out = {
        "model": "logistic regression, no intercept, features as A-minus-B diffs (ATP re-screen D1/D2)",
        "run_date": _dt.date.today().isoformat(),
        "scoring_set": "ATP main-tour non-team matches, validation 2023-2024",
        "baseline": BASELINE,
        "base": {"columns": BASE_NAMES, "val_brier": BASE_VAL_BRIER},
        "selection_rule": (f"adopt iff paired Brier z vs current best <= {z_bar} "
                           f"(Au Dec 30 2026, {Z_LABELS.get(z_bar, '?')} one-sided; "
                           f"10% run is z <= -1.282)"),
        "selection_order": ("16-col base -> point-serve -> momentum -> "
                            "clutch -> event-games -> retirement -> elo-x-bo5 "
                            "-> fatigue-d1 swap/fresh -> ranking-d2 swap/fresh "
                            "-> chall-elo-d4 fresh "
                            "-> D1/D2/D4 re-checks at final (C, l1_ratio)"),
        "data": {
            "db": "data/tsa.db (atp_matches, loaded to 2024 only)",
            "matches_loaded": len(matches),
            "match_date_range": [str(min_date), str(max_date)],
            "train_n": len(train_rows),
            "validate_n": len(val_rows),
            "test_n": len(test_rows),
            "test_note": ("NO test rows exist in this run: matches loaded "
                          "to 2024 only (load_matches_with_serve default, "
                          "as in round-4). The locked test 2025-2026 was "
                          "never run and never read."),
            "row_counts_by_year": {str(k): v for k, v in sorted(by_year.items())},
            "tour_mean_minutes": tour_mean_min,
            "validation_n_note": ("selection validation n = 5464 scored "
                                  "matches (main-tour non-team). The 6144 in "
                                  "baseline-2026-12-30.md is the pooled Elo "
                                  "baseline count over ALL validation matches, "
                                  "not the scored set."),
        },
        "identity_check_vs_round4": {
            "method": ("fresh run_logreg_round4.build_rows on the same "
                       "matches/dob/tour_mean_min/rankings, compared on "
                       "shared row keys"),
            "shared_rows": len(shared),
            "max_abs_diff_old_columns_0_49": worst,
            "max_abs_diff_p_base_winner": max_pbase_diff,
        },
        "correlations_validation": corrs,
        "new_feature_coverage_by_split": new_cov,
        "d1d2": {
            "new_columns": NEW_D1D2_COLS,
            "replacement_pairs": REPLACEMENTS,
            "rule": ("new D1/D2 features enter only as replacements "
                     "for their old counterparts, never alongside "
                     "them (Worker 3 bug #7); enforced by the "
                     "swap/fresh tests, the run_batch guard, and "
                     "the final assertion"),
            "weekly_rankings": {
                "source": ATP_WEEKLY_GLOB,
                "coverage": [cov_w[0], cov_w[1], str(cov_w[2]), str(cov_w[3])],
                "dup_keys_dropped": weekly.n_dup_keys_dropped,
                "dup_rows_dropped": weekly.n_dup_rows_dropped,
            },
            "known_limitation": (
                "age_x_load7 is age_diff * games7_diff (the OLD games7 "
                "window). If the D1 swap replaces games7_diff with "
                "games7_clean_diff, age_x_load7 still references the old "
                "window. No age_x_load7_clean column was introduced: the "
                "improved pool is exactly the existing ATP features + "
                "the six D1/D2 columns."),
        },
        "d4": {
            "interpretation": (
                "Reading (b) of the review text: a SEPARATE parallel "
                "Elo updated only on Challenger/Qualifying matches, "
                "read as chall_elo_diff alongside elo_diff. Reading "
                "(a) -- feeding Chall/Qual matches into the main Elo "
                "update -- was NOT tested: it would move the frozen "
                "Elo baseline and every locked model built on it, and "
                "is a separate decision for Au."),
            "new_columns": NEW_D4_COLS,
            "definition": (
                "Challenger/Qualifying match = any row of Sackmann "
                "atp_matches_qual_chall_*.csv: level C (Challenger, "
                "main draw and its own Q rounds) or a Q1/Q2/Q3 round "
                "at a main-tour level (G/M/A). The DBs contain no "
                "such matches (main-draw only)."),
            "mechanics": (
                "ChallEloState wraps EloState (K=32, surface blend "
                "prior 100, 1500 start); walkovers do NOT update it "
                "(B10), retirements do; same-player rows skipped; "
                "fed through a pointer sorted before main-draw "
                "matches of the same (date, tourney_id), so a "
                "qualifier's main-draw match sees their qualifying "
                "wins and no lookahead is possible."),
            "source": ATP_QUAL_CHALL_GLOB,
            "end_date": str(D4_END_DATE),
            "loader_stats": {
                "n_files": qual_stats["n_files"],
                "n_rows_read": qual_stats["n_rows_read"],
                "n_rows_kept": qual_stats["n_rows_kept"],
                "n_dropped_after_end_date":
                    qual_stats["n_dropped_after_end_date"],
                "n_skipped_no_ids": qual_stats["n_skipped_no_ids"],
                "n_skipped_bad_date":
                    qual_stats["n_skipped_bad_date"],
                "levels": qual_stats["levels"],
                "rounds": qual_stats["rounds"],
                "date_range": qual_stats["date_range"],
            },
            "walk_stats": {
                "qual_rows": cov["d4_qual_rows"],
                "qual_fed": cov["d4_qual_fed"],
                "qual_skipped_walkover":
                    cov["d4_qual_skipped_walkover"],
                "qual_skipped_same_player":
                    cov["d4_qual_skipped_same_player"],
                "qual_players": cov["d4_qual_players"],
            },
            "coverage_validation": {
                "n": cov["d4_n"],
                "nonzero": cov["d4_nonzero"],
                "both_with_history": cov["d4_both_hist"],
            },
            "alternatives_considered_not_built": (
                "Challenger match-count/recency; blending ChallElo "
                "into main Elo with a weight (= reading (a)); "
                "overall-only ChallElo (no surface split); "
                "Challenger win% (VenueState-style excess). "
                "See features.py D4 header."),
        },
        "batches": results,
        "d1d2_rechecks": d1d2_rechecks,
        "independent_verification": {
            "method": ("final validation Brier, paired D/z vs the Elo "
                       "baseline, and every adopted batch's entry z "
                       "recomputed from the raw probability lists by "
                       "independent plain-arithmetic code "
                       "(_brier_independent / _paired_independent), "
                       "not metrics.paired_diff / score_outcome"),
            "selection_val_brier": sel_brier,
            "independent_val_brier": ind_brier,
            "abs_brier_diff": abs(sel_brier - ind_brier),
            "independent_paired_vs_baseline": ind_paired,
            "entry_z_reverified": True,
        },
        "refit_gate": {
            "frozen_C": FROZEN_C,
            "frozen_l1_ratio": FROZEN_L1,
            "refit_val_brier": gate_brier,
            "selection_val_brier": sel_brier,
            "abs_diff": gate_diff,
            "tolerance": REFIT_TOL,
            "passed": gate_diff <= REFIT_TOL,
            "coef": gate["coef"],
        },
        "final": final,
        "rows_pickle": str(rows_cache),
    }
    out_path = OUT_DIR / f"logreg_round4{args.out_tag}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
