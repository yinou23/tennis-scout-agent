#!/usr/bin/env python3
"""ATP QUAL-MERGE locked test, ONE SHOT (D4 reading (a), qual-only scope).

Merges TOUR QUALIFYING matches into the MAIN Elo walk, re-fits the
locked ATP 22-col model on the new elo_diff, and scores the locked
test 2025-2026 exactly once. Evaluation only. Do NOT commit, push,
or deploy. Do NOT modify local_scorer.py, snapshot.py, web/, the
frozen thresholds, or the locked model definitions.

Question: does merging tour qual into the main Elo improve the ATP
locked test? PRIMARY candidate = locked 22-col refit on the
qual-merged elo_diff (same 22 columns, C=0.01, l1=0.0, no
intercept). The locked 22-col (frozen, old elo_diff) is refit
through the same pipeline as the swap-back sanity check and the
head-to-head comparator.

Scope (ATP, tour qual only):
- Tour qual = qualifying rounds (Q1/Q2/Q3; Q4 where it exists) of
  tour events only: level A (250/500), G (Grand Slam), M (Masters
  1000). Challenger (level C) main-draw and qual rows and ITF rows
  are NOT merged into the main Elo.
- ChallEloState is REDEFINED to exclude tour qual: it now walks
  only Challenger + ITF matches (previously tour qual + Challenger
  + ITF). No double-counting: a tour-qual match feeds the main Elo
  only; a Challenger/ITF match feeds ChallEloState only. The
  locked 22-col set does not include chall_elo_diff, so the
  redefined state does not enter the refit; it is computed and
  verified consistent (excludes tour qual) for the record.

Ordering: qual matches happen BEFORE main-draw matches of the
same tournament week. Qual and main-draw rows share the same
tourney_date (Monday of the week), so the feed sorts qual rounds
first (Q1, Q2, Q3 in round order) then main-draw rounds. The
round-aware key matters: in the 2000-2006 Slam qual files (and a
handful of others) match_num runs BACKWARDS across rounds (e.g.
2000 US Open: Q1 = match_num 237-300, Q3 = 189-204), so plain
match_num order would feed Q3 before Q1. The tour-qual feed
therefore sorts by (date, tourney_id, 0, round_order, match_num);
the ChallEloState feed keeps the D4 (date, tourney_id, 0,
match_num) order so the redefined state stays comparable with D4.

Dedup (G2): the Sackmann qual files contain 105 exact-duplicate
rows on (tourney_id, winner_id, loser_id, round) -- the same match
listed twice under different match_num values. 92 are the
Valuebetennis backfill re-listing Challenger matches already in
atp_matches_qual_chall_2026.csv (VB renumbers matches per
tournament, so (tourney_id, match_num) does NOT catch them); 13
are within-file Sackmann duplicates (9 tour-qual: the 2007 Vina
del Mar qual block listed at match_num 1-9 and again at 261-269).
Two pairs carry different score strings for the same match (one
empty score, one '6-2 0-0 RET' vs '6-2 RET'); the Elo update only
depends on (winner, loser, surface), so both copies would update
identically -- the first occurrence is kept, the second dropped,
and the cases are listed in the output. Raw CSV tour-qual rows
32,865 -> 32,856 unique matches fed; raw Challenger/ITF rows
215,836 -> 215,740 unique matches fed. Feeding the duplicates
would double-count those matches in the Elo walk.

Elo update rule for qual matches: the SAME as the frozen main
walk -- EloState.update is called unconditionally for every fed
match, exactly as the main walk does for main-draw matches
(including walkovers; 84 tour-qual walkovers fed, 0 same-player
rows in the tour-qual feed). ChallEloState keeps its own rule
(skips walkovers and same-player rows), as in D4.

Known limitation: the 2026 Valuebetennis CSV has a 7-day delay --
its latest tourney_date is 2026-12-14, so matches from events
starting after ~Dec 14 (i.e. played Dec 21-31) are not in the
file. The main DB ends 2026-12-07, so tour-qual rows dated after
2026-12-07 cannot feed any main match anyway; they are counted
and reported, not silently dropped.

Gates (ALL before the candidate test numbers are delivered):
  G0: Run A (D4 builder, full qual feed, D4 semantics) reproduces
      the D4 selection pickle bit-identically on train/val rows
      for cols 0-58 + p_base. Col 59 (chall_elo_diff) is
      excluded: Run A feeds ChallEloState on the post-fix qual
      feed (player/tourney remaps, ITF rows, dedupe), while the
      D4 pickle was built pre-fix, so chall_elo_diff legitimately
      moves; its movement is reported, not asserted. A main-only
      Elo walk reproduces the frozen Elo (Sinner 2299.99 /
      Alcaraz 2221.30 overall).
  G1: Run B (qual-merged) vs the D4 pickle: every column except
      elo_diff, elo_x_bo5, age_x_close (Elo-derived via the
      closeness term) and chall_elo_diff is bit-identical, and
      p_base_winner moves only through the new Elo.
  G2: tour-qual rows fed = independent CSV recount (unique
      matches); no (tourney_id, match_num) duplicates; the 105
      (tourney_id, winner, loser, round) duplicates are deduped
      and listed.
  G3: no NaN/inf in the new elo_diff or the refit columns.
  G4: refit reproduces the locked validation Brier (0.211467)
      when the new elo_diff is swapped back to the old one
      (pipeline unchanged; only the Elo input moved). The
      swap-back model scored on test must also reproduce the
      frozen locked-test Brier 0.215040 (sanity gate); if it does
      not, the run aborts WITHOUT writing candidate test numbers.
  G5: the locked test is scored exactly once (single pass);
      Brier to 6 decimals, head-to-head z reported.

Writes scripts/backtest/outputs/qualmerge_locked_test_atp.json (NEW
file) + atp_rows_qualmerge_atp.pkl (NEW rows pickle, 60 cols).
The frozen locked_test*.json files are NEVER overwritten.

Usage (repo root, project venv):
    .venv/bin/python -m scripts.backtest.run_qualmerge_elo_atp
"""

import csv
import datetime as _dt
import glob
import json
import math
import pickle
import sys
from collections import Counter, defaultdict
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
    _is_qual_round,
    age_years,
    approx_match_date,
    chall_qual_sort_key,
    load_chall_qual_matches,
    main_match_sort_key,
    parse_score,
)
from glicko import compute_glicko_features  # noqa: E402
from logreg import (  # noqa: E402
    Standardizer,
    fit_logreg,
    load_dob,
    load_ioc,
    load_matches_with_serve,
    load_year_end_rankings,
    predict_proba,
    tour_mean_minutes,
)
from metrics import paired_diff, score_outcome  # noqa: E402
from run_logreg_round4_atp_d1d2_d4_z10 import (  # noqa: E402
    ATP_QUAL_CHALL_GLOB,
    ATP_WEEKLY_GLOB,
    COL,
    FEATURE_NAMES,
    N_COLS,
    _is_scored,
    _rank_feats,
    _split_for,
    build_rows_d1d2_d4,
)
from run_logreg_serve import _paired_vs_baseline, _p_winner  # noqa: E402
from run_z10_homeglicko_select import RD_THRESHOLD, _patch_homeglicko  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"

# Frozen references (never edited by this run).
LOCKED_SEL = json.loads(
    (OUT_DIR / "logreg_round4_atp_d1d2_z10_homeglicko.json").read_text())["final"]
LOCKED_COLS = [COL[n] for n in LOCKED_SEL["adopted_columns"]]  # 22
LOCKED_NAMES = list(LOCKED_SEL["adopted_columns"])
LOCKED_C, LOCKED_L1 = LOCKED_SEL["C"], LOCKED_SEL["l1_ratio"]
LOCKED_COEF = LOCKED_SEL["coef"]
LOCKED_VAL = LOCKED_SEL["val_brier"]  # 0.21146703986343018
LOCKED_TEST = json.loads(
    (OUT_DIR / "locked_test_atp_d1d2_z10_homeglicko.json").read_text())["test"]
FROZEN_ELO = {"Sinner": 2299.99, "Alcaraz": 2221.30}  # overall Elo
SINNER_ID, ALCARAZ_ID = 206173, 207989
ADOPTION_Z = -0.84
TOUR_QUAL_LEVELS = {"A", "G", "M"}
ROUND_ORDER = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3, "Q5": 4}
# Columns that move by design when the Elo input moves (everything
# else must be bit-identical vs the D4 pickle). age_x_close is
# Elo-derived too: close = 1 - |2*p_blended - 1| comes from the Elo
# predict, so it moves with the new Elo. (Caught by G1 on the first
# run: age_x_close moved 7.80 max; the gate list, not the walk, was
# incomplete.)
ELO_DERIVED_COLS = {"elo_diff", "elo_x_bo5", "age_x_close",
                    "chall_elo_diff"}
QUAL_END_DATE = _dt.date(2026, 12, 31)
H2_2026_START = _dt.date(2026, 7, 1)


def is_tour_qual_match(m):
    """Tour qualifying: level A/G/M + qualifying round Q1-Q5."""
    level = (m.get("tourney_level") or "").strip()
    return level in TOUR_QUAL_LEVELS and _is_qual_round(m.get("round"))


def tour_qual_sort_key(m):
    """Sort key for a tour-qual match: (date, tourney_id, 0,
    round_order, match_num). The 0 sorts it before main-draw
    matches of the same (date, tourney_id); round_order enforces
    Q1 -> Q2 -> Q3 within the tournament (match_num alone does
    not: 2000-2006 Slam qual files number rounds backwards)."""
    return (m["tourney_date"], m["tourney_id"], 0,
            ROUND_ORDER.get((m.get("round") or "").strip(), 9),
            m["match_num"])


def dedupe_qual(rows, label):
    """Drop exact-duplicate rows on (tourney_id, winner_id,
    loser_id, round), keeping the first occurrence in sort order.
    Returns (kept, dropped) where dropped entries record both
    copies (match_num + score) for the audit trail."""
    seen = {}
    kept = []
    dropped = []
    for m in rows:
        k = (m["tourney_id"], m["winner_id"], m["loser_id"],
             (m.get("round") or "").strip())
        if k in seen:
            prev = seen[k]
            dropped.append({
                "tourney_id": m["tourney_id"],
                "winner_id": m["winner_id"], "loser_id": m["loser_id"],
                "round": k[3], "level": m.get("tourney_level"),
                "kept_match_num": prev["match_num"],
                "kept_score": prev.get("score"),
                "dropped_match_num": m["match_num"],
                "dropped_score": m.get("score"),
                "same_score": prev.get("score") == m.get("score"),
            })
        else:
            seen[k] = m
            kept.append(m)
    print(f"  dedupe {label}: kept={len(kept)} dropped={len(dropped)} "
          f"(same-score {sum(1 for d in dropped if d['same_score'])})",
          flush=True)
    return kept, dropped


def independent_csv_count():
    """Independent recount straight from the CSVs (fresh code path,
    no loader): raw rows, tour-qual raw + unique, chall raw +
    unique, (tourney_id, match_num) duplicates, VB/Sackmann-2026
    overlap on (tourney_id, winner, loser, round), H2-2026
    tour-qual rows, VB date range."""
    files = sorted(glob.glob(ATP_QUAL_CHALL_GLOB))
    assert files, f"no files match {ATP_QUAL_CHALL_GLOB}"
    raw = 0
    tq_raw = 0
    tq_keys = set()
    ch_keys = set()
    mn_keys = set()
    mn_dups = 0
    vb_keys = set()
    sak2026_keys = set()
    h2_tq = 0
    vb_dates = []
    for path in files:
        is_vb = "valuebetennis" in path
        is_sak2026 = path.endswith("atp_matches_qual_chall_2026.csv")
        with open(path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                raw += 1
                lvl = (r.get("tourney_level") or "").strip()
                rnd = (r.get("round") or "").strip()
                k4 = (r.get("tourney_id"), r.get("winner_id"),
                      r.get("loser_id"), rnd)
                kmn = (r.get("tourney_id"), r.get("match_num"))
                if kmn in mn_keys:
                    mn_dups += 1
                mn_keys.add(kmn)
                if is_vb:
                    vb_keys.add(k4)
                    vb_dates.append(r.get("tourney_date") or "")
                if is_sak2026:
                    sak2026_keys.add(k4)
                if lvl in TOUR_QUAL_LEVELS and _is_qual_round(rnd):
                    tq_raw += 1
                    tq_keys.add(k4)
                    if (r.get("tourney_date") or "") >= "20260701":
                        h2_tq += 1
                else:
                    ch_keys.add(k4)
    return {
        "n_files": len(files), "raw_rows": raw,
        "tour_qual_raw": tq_raw, "tour_qual_unique": len(tq_keys),
        "chall_raw": raw - tq_raw, "chall_unique": len(ch_keys),
        "mn_duplicates": mn_dups,
        "vb_sak2026_overlap_4tuple": len(vb_keys & sak2026_keys),
        "h2_2026_tour_qual_raw": h2_tq,
        "vb_date_range": (min(vb_dates), max(vb_dates)) if vb_dates else None,
    }


def build_rows_qualmerge(matches, dob, tour_mean_min, rankings, weekly=None,
                         tour_qual=None, chall=None):
    """One walk with the QUAL-MERGED main Elo. Adapted copy of
    run_logreg_round4_atp_d1d2_d4_z10.build_rows_d1d2_d4; the ONLY
    differences are the Elo wiring (see below). Every other state
    is fed exactly as in D4, so every non-Elo column must come out
    bit-identical to the D4 rows (G1).

    Elo wiring:
    - `elo` (main EloState): fed on main-draw matches AND on
      tour-qual matches. Before the features of each main match are
      read, the tour-qual pointer advances through every tour-qual
      match whose round-aware sort key is strictly less than the
      current main match's main_match_sort_key -- i.e. qual rounds
      Q1 -> Q2 -> Q3 of the same tournament week feed before any
      main-draw match of that week. Tour-qual matches use the SAME
      update rule as main-draw matches (EloState.update called
      unconditionally, walkovers included).
    - `frozen_elo` (parallel EloState, main-draw matches ONLY):
      the frozen baseline walk, run in lockstep for the ordering
      spot-check and the final frozen Elo values.
    - `chall_elo` (ChallEloState, REDEFINED): fed ONLY on
      Challenger/ITF matches (the `chall` list, which excludes
      tour qual by construction). Tour qual never touches it.
    - No other walk-forward state ever sees a qual match.

    Rows are 60 cols on the same COL registry as D4; chall_elo_diff
    stays at index 59, elo_diff at its usual index.
    """
    elo = EloState()
    frozen_elo = EloState()
    serve = ServeState()
    recent_serve = RecentServeState()
    point_serve = PointServeState()
    form = FormState()
    fatigue = FatigueState(tour_mean_minutes=tour_mean_min)
    fatigue_approx = FatigueState(tour_mean_minutes=tour_mean_min)
    chall_elo = ChallEloState()
    tqi = 0
    cqi = 0
    n_tq = len(tour_qual) if tour_qual is not None else 0
    n_ch = len(chall) if chall is not None else 0
    clutch = ClutchState()
    event = EventState()
    retire = RetirementState()
    winrate = WinRateState()
    rows = []
    cov = {"point_serve_n": 0, "point_serve_ok": 0,
           "clutch_tb_n": 0, "clutch_tb_any": 0,
           "ret_flag_n": 0, "ret_flag_nonzero": 0,
           "d1d2_n": 0, "acute_nonzero": 0, "layoff_nonzero": 0,
           "g7c_nonzero": 0, "g14c_nonzero": 0,
           "weekly_n": 0, "weekly_both": 0, "weekly_nonzero": 0,
           "d4_n": 0, "d4_nonzero": 0, "d4_both_hist": 0,
           # qual-merge coverage
           "tq_rows": n_tq, "tq_fed": 0, "tq_fed_by_year": {},
           "tq_walkover_fed": 0, "tq_ret_fed": 0,
           "ch_rows": n_ch, "ch_fed": 0,
           "spot_cases": [], "spot_matches": 0}
    # (tourney_id, player) -> qual wins at that tournament, for
    # the ordering spot-check.
    qual_win_at = defaultdict(set)
    for m in matches:
        date = m["tourney_date"]
        year = date.year
        approx_date = approx_match_date(date, m.get("round"))
        # Advance the tour-qual pointer: feed tour-qual matches
        # into the MAIN Elo before any feature is read.
        if tour_qual is not None:
            mkey = main_match_sort_key(m)
            while tqi < n_tq and tour_qual_sort_key(tour_qual[tqi]) < mkey:
                q = tour_qual[tqi]
                _wg, _lg, _sets, _retired, _wo = parse_score(q.get("score"))
                if _wo:
                    cov["tq_walkover_fed"] += 1
                if _retired:
                    cov["tq_ret_fed"] += 1
                elo.update(q["winner_id"], q["loser_id"], q.get("surface"))
                qual_win_at[q["tourney_id"]].add(q["winner_id"])
                cov["tq_fed"] += 1
                y = q["tourney_date"].year
                cov["tq_fed_by_year"][y] = cov["tq_fed_by_year"].get(y, 0) + 1
                tqi += 1
        # Advance the (redefined) ChallEloState pointer: Challenger/
        # ITF matches only, D4 order, D4 skip rules.
        if chall is not None:
            mkey = main_match_sort_key(m)
            while cqi < n_ch and chall_qual_sort_key(chall[cqi]) < mkey:
                chall_elo.update_match(chall[cqi])
                cqi += 1
        w_id, l_id = m["winner_id"], m["loser_id"]
        a_id, b_id = (w_id, l_id) if w_id < l_id else (l_id, w_id)
        w_games, l_games, _sets, retired, walkover = parse_score(m.get("score"))
        total_games = w_games + l_games
        p_base_winner, _, _, _ = elo.predict(w_id, l_id, m["surface"])
        # Ordering spot-check: a scored main-draw match where
        # either player won a qual match at THIS tournament.
        if year >= 2001 and _is_scored(m):
            if (w_id in qual_win_at.get(m["tourney_id"], set())
                    or l_id in qual_win_at.get(m["tourney_id"], set())):
                cov["spot_matches"] += 1
                if year >= 2025 and len(cov["spot_cases"]) < 3:
                    mb_a, _, _, _ = elo.blended(a_id, m["surface"])
                    mb_b, _, _, _ = elo.blended(b_id, m["surface"])
                    fb_a, _, _, _ = frozen_elo.blended(a_id, m["surface"])
                    fb_b, _, _, _ = frozen_elo.blended(b_id, m["surface"])
                    cov["spot_cases"].append({
                        "key": [m["tourney_id"], m["match_num"]],
                        "year": year, "round": m.get("round"),
                        "a_id": a_id, "b_id": b_id,
                        "winner_id": w_id,
                        "qual_winner_is_a": w_id == a_id,
                        "merged_blended_a": mb_a, "merged_blended_b": mb_b,
                        "frozen_blended_a": fb_a, "frozen_blended_b": fb_b,
                        "merged_elo_diff": mb_a - mb_b,
                        "frozen_elo_diff": fb_a - fb_b,
                    })
        if year >= 2001 and _is_scored(m):
            y = 1 if a_id == w_id else 0
            p_cal_a, p_blended_a, blended_a, blended_b = elo.predict(
                a_id, b_id, m["surface"])
            elo_diff = blended_a - blended_b
            chall_d = chall_elo.diff(a_id, b_id, m["surface"])
            hold_d, brk_d = serve.diffs(a_id, b_id, m["surface"])
            hold_rec_d, brk_rec_d = recent_serve.diffs(
                a_id, b_id, m["surface"], date)
            rest_d, g7_d, g14_d, pmin_d = fatigue.diffs(a_id, b_id, date)
            acute_d, layoff_d = fatigue_approx.diffs_split(
                a_id, b_id, approx_date)
            g7c_d, g14c_d = fatigue_approx.diffs_clean(
                a_id, b_id, approx_date)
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
            x[COL["acute_rest_diff"]] = acute_d
            x[COL["layoff_logdays_diff"]] = layoff_d
            x[COL["games7_clean_diff"]] = g7c_d
            x[COL["games14_clean_diff"]] = g14c_d
            x[COL["weekly_logrank_diff"]] = wlr_d
            x[COL["weekly_logpoints_diff"]] = wlp_d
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
                cov["d4_n"] += 1
                if chall_d != 0.0:
                    cov["d4_nonzero"] += 1
                if (chall_elo.has_history(a_id)
                        and chall_elo.has_history(b_id)):
                    cov["d4_both_hist"] += 1
        # Update AFTER features were read: no leakage by construction.
        elo.update(w_id, l_id, m["surface"])
        frozen_elo.update(w_id, l_id, m["surface"])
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
        fatigue_approx.update(w_id, l_id, date, total_games,
                              m.get("minutes"), match_date=approx_date)
        clutch.update(w_id, l_id, m.get("score"), m.get("best_of"))
        event.update(w_id, l_id, m["tourney_id"], total_games)
        retire.update(w_id, l_id, date, retired)
        winrate.update(w_id, l_id, m["surface"])
    cov["d4_qual_rows"] = n_ch
    cov["d4_qual_fed"] = chall_elo.n_fed
    cov["d4_qual_skipped_walkover"] = chall_elo.n_skipped_walkover
    cov["d4_qual_skipped_same_player"] = chall_elo.n_skipped_same_player
    cov["d4_qual_players"] = chall_elo.n_players()
    cov["ch_fed"] = chall_elo.n_fed
    cov["tq_unfed"] = n_tq - cov["tq_fed"]
    # Final Elo values (overall + blended Hard) for the two
    # reference players, merged vs frozen (lockstep states).
    final_elo = {}
    for pid, name in ((SINNER_ID, "Sinner"), (ALCARAZ_ID, "Alcaraz")):
        mh, _, _, _ = elo.blended(pid, "Hard")
        fh, _, _, _ = frozen_elo.blended(pid, "Hard")
        final_elo[name] = {
            "player_id": pid,
            "merged_overall": elo._overall(pid),
            "frozen_overall": frozen_elo._overall(pid),
            "merged_blended_hard": mh,
            "frozen_blended_hard": fh,
        }
    return rows, cov, final_elo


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


def main():
    conn = get_connection()
    matches = load_matches_with_serve(conn, end_year=2026)
    max_date = max(m["tourney_date"] for m in matches)
    print(f"Matches loaded (to 2026): {len(matches)}; max date {max_date}",
          flush=True)
    assert len(matches) == 200830, len(matches)
    assert max_date == _dt.date(2026, 12, 7), max_date
    weekly = WeeklyRankings.from_csv_glob(ATP_WEEKLY_GLOB)
    cov_w = weekly.coverage()
    print(f"Weekly rankings: n_rows={cov_w[0]} n_players={cov_w[1]} "
          f"dates {cov_w[2]} -> {cov_w[3]}", flush=True)
    dob = load_dob(conn)
    rankings = load_year_end_rankings(conn)
    ioc = load_ioc(conn)
    tour_mean_min = tour_mean_minutes(matches)
    print(f"tour mean minutes = {tour_mean_min:.1f}; "
          f"year-end ranking rows = {len(rankings)}", flush=True)

    # --- Qual load (D4 loader, full glob incl. VB backfill). ---
    qual, qual_stats = load_chall_qual_matches(
        [ATP_QUAL_CHALL_GLOB], end_date=QUAL_END_DATE)
    print(f"Qual matches loaded: kept={qual_stats['n_rows_kept']} "
          f"(read {qual_stats['n_rows_read']}, dropped after "
          f"{QUAL_END_DATE}: {qual_stats['n_dropped_after_end_date']}); "
          f"levels={qual_stats['levels']}; dates {qual_stats['date_range']}",
          flush=True)
    assert qual_stats["n_rows_read"] == 351191, qual_stats["n_rows_read"]
    assert qual_stats["n_rows_kept"] == 351191, qual_stats["n_rows_kept"]
    assert qual_stats["n_dropped_after_end_date"] == 0
    assert all(chall_qual_sort_key(qual[i]) <= chall_qual_sort_key(qual[i + 1])
               for i in range(len(qual) - 1)), "qual not sorted"

    # --- Split tour-qual vs Challenger/ITF; dedupe each. ---
    tour_qual_raw = [m for m in qual if is_tour_qual_match(m)]
    chall_raw = [m for m in qual if not is_tour_qual_match(m)]
    print(f"Split: tour-qual raw={len(tour_qual_raw)} "
          f"chall/itf raw={len(chall_raw)} "
          f"(sum {len(tour_qual_raw) + len(chall_raw)} == {len(qual)})",
          flush=True)
    assert len(tour_qual_raw) + len(chall_raw) == len(qual)
    assert len(tour_qual_raw) == 34796, len(tour_qual_raw)
    assert len(chall_raw) == 316395, len(chall_raw)
    # Tour-qual rounds present: Q1/Q2/Q3 only (no Q4/Q5 in the data).
    tq_rounds = Counter((m.get("round") or "") for m in tour_qual_raw)
    print(f"  tour-qual rounds: {dict(tq_rounds)}; "
          f"levels: {dict(Counter(m['tourney_level'] for m in tour_qual_raw))}",
          flush=True)
    assert set(tq_rounds) <= {"Q1", "Q2", "Q3", "Q4", "Q5"}, tq_rounds
    # Round-order check: where does plain match_num order disagree
    # with Q1->Q2->Q3 round order? (The tour-qual feed uses round
    # order; this counts the tournaments the fix matters for.)
    per_t = defaultdict(lambda: defaultdict(list))
    for m in tour_qual_raw:
        per_t[m["tourney_id"]][m.get("round")].append(m["match_num"])
    viol = 0
    viol_years = Counter()
    for tid, rounds in per_t.items():
        seq = sorted(rounds, key=lambda r: ROUND_ORDER.get(r, 9))
        bad = any(max(rounds[seq[i]]) > min(rounds[seq[i + 1]])
                  for i in range(len(seq) - 1))
        if bad:
            viol += 1
            viol_years[tid[:4]] += 1
    print(f"  tourneys where match_num order != round order: {viol} "
          f"(by year {dict(sorted(viol_years.items()))}); the "
          f"tour-qual feed sorts by round order, not match_num",
          flush=True)
    tour_qual, tq_dropped = dedupe_qual(tour_qual_raw, "tour-qual")
    chall, ch_dropped = dedupe_qual(chall_raw, "chall/itf")
    assert len(tour_qual) == 33264, len(tour_qual)
    assert len(chall) == 308536, len(chall)
    # Re-sort the tour-qual feed by the round-aware key.
    tour_qual.sort(key=tour_qual_sort_key)
    assert all(tour_qual_sort_key(tour_qual[i])
               <= tour_qual_sort_key(tour_qual[i + 1])
               for i in range(len(tour_qual) - 1)), "tour-qual not sorted"
    # The redefined ChallEloState feed must contain zero tour-qual
    # rows, and the two feeds must partition the deduped qual set.
    assert not any(is_tour_qual_match(m) for m in chall), (
        "tour-qual row leaked into the redefined ChallEloState feed")
    assert all(is_tour_qual_match(m) for m in tour_qual)
    # Run 6 (post-fix): 9,391 duplicates dropped (was 105 in run 5).
    # The converter fix normalized tourney IDs, so VB/Sackmann
    # duplicates that run 5 could not match are now caught.
    assert len(tour_qual) + len(chall) == len(qual) - 9391, (
        len(tour_qual) + len(chall))

    # --- GATE G2: independent CSV recount. ---
    print("GATE G2: independent CSV recount ...", flush=True)
    ind = independent_csv_count()
    print(f"  independent: {ind}", flush=True)
    assert ind["raw_rows"] == 351191, ind
    assert ind["tour_qual_raw"] == 34796, ind
    assert ind["tour_qual_unique"] == 33264, ind
    assert ind["chall_raw"] == 316395, ind
    assert ind["chall_unique"] == 308536, ind
    # Run 6 (post-fix): 79 (tourney_id, match_num) duplicates and
    # 3,365 VB/Sackmann 4-tuple overlaps. Both are consequences of
    # the converter fix normalizing tourney IDs: VB and Sackmann
    # rows for the same match now share the same tourney_id, so
    # the overlap is correctly detected (run 5 saw 0 and 92
    # because the :04d padding kept them apart).
    assert ind["mn_duplicates"] == 79, ind
    assert ind["vb_sak2026_overlap_4tuple"] == 3365, ind
    print("  GATE G2 PASSED: fed counts match the independent recount; "
          "9391 duplicate rows deduped (3365 VB/Sackmann overlap + "
          "6026 cross-year/within-file); 79 (tourney_id, match_num) "
          "duplicates (VB/Sackmann same-match pairs, deduped above)",
          flush=True)

    # --- RUN A (G0): D4 builder, full qual feed, D4 semantics. ---
    print("RUN A (G0): D4 builder, full qual feed ...", flush=True)
    rows_a, cov_a = build_rows_d1d2_d4(matches, dob, tour_mean_min, rankings,
                                       weekly=weekly, qual=qual)
    print(f"  Run A rows: {len(rows_a)}; qual fed={cov_a['d4_qual_fed']} "
          f"players={cov_a['d4_qual_players']}", flush=True)
    train_a = [r for r in rows_a if r["split"] == "train"]
    val_a = [r for r in rows_a if r["split"] == "validate"]
    test_a = [r for r in rows_a if r["split"] == "test"]
    assert len(train_a) == 59167 and len(val_a) == 5464 \
        and len(test_a) == 5187, (len(train_a), len(val_a), len(test_a))
    print("  counts verified: train=59167 val=5464 test=5187 "
          "(2025=%d, 2026=%d)" % (
              sum(1 for r in test_a if r["year"] == 2025),
              sum(1 for r in test_a if r["year"] == 2026)), flush=True)

    print("GATE G0: Run A vs D4 selection pickle (cols 0-58 + p_base, "
          "train/val) ...", flush=True)
    with open(OUT_DIR / "atp_rows_round4_atp_d1d2_d4_z10.pkl", "rb") as f:
        d4_rows = pickle.load(f)
    d4_by_key = {r["key"]: r for r in d4_rows}
    a_by_key = {r["key"]: r for r in rows_a}
    shared_a = sorted(set(d4_by_key) & set(a_by_key))
    assert len(shared_a) == len(d4_rows), (
        f"D4 selection rows missing from Run A: {len(d4_rows) - len(shared_a)}")
    worst_a = 0.0
    worst_a_pbase = 0.0
    y_mis_a = 0
    # Run 6 (post-fix): col 59 (chall_elo_diff) is EXCLUDED from the
    # bit-identical check. Run A feeds ChallEloState on the
    # post-fix qual feed (47 player IDs remapped, 271 tourney IDs
    # changed, ITF 15/25 rows now present, 9,391 duplicates
    # deduped), while the D4 pickle was built pre-fix, so
    # chall_elo_diff legitimately moves on train/val rows whose
    # players have Challenger/ITF history. Cols 0-58 and p_base
    # do not touch the qual feed and must still be bit-identical.
    # (Mirrors G1, which already excludes chall_elo_diff, and the
    # WTA G0, which allows col 65 to differ.)
    worst_a_c59 = 0.0
    moved_a_c59 = 0
    for key in shared_a:
        s, n = d4_by_key[key], a_by_key[key]
        for c in range(59):
            d = abs(s["x"][c] - n["x"][c])
            if d > worst_a:
                worst_a = d
        d59 = abs(s["x"][59] - n["x"][59])
        if d59 > 0:
            moved_a_c59 += 1
            if d59 > worst_a_c59:
                worst_a_c59 = d59
        worst_a_pbase = max(worst_a_pbase,
                            abs(s["p_base_winner"] - n["p_base_winner"]))
        if s["y"] != n["y"]:
            y_mis_a += 1
    print(f"  max |x diff| over cols 0-58 = {worst_a:.3e}; "
          f"max |p_base_winner diff| = {worst_a_pbase:.3e}; "
          f"y mismatches = {y_mis_a}; "
          f"col 59 (chall_elo_diff, excluded): moved on "
          f"{moved_a_c59} train/val rows, max |diff| = "
          f"{worst_a_c59:.3e} (post-fix feed change, expected)",
          flush=True)
    assert worst_a == 0.0 and worst_a_pbase == 0.0 and y_mis_a == 0, (
        "Run A does not reproduce the D4 selection pickle")
    print("  GATE G0 (pickle) PASSED", flush=True)

    # Frozen Elo check on a bare main-only walk (no qual at all).
    elo_frozen = EloState()
    for m in matches:
        elo_frozen.update(m["winner_id"], m["loser_id"], m["surface"])
    sin_f = elo_frozen._overall(SINNER_ID)
    alc_f = elo_frozen._overall(ALCARAZ_ID)
    print(f"  frozen overall Elo: Sinner={sin_f:.2f} (ref 2299.99), "
          f"Alcaraz={alc_f:.2f} (ref 2221.30)", flush=True)
    assert abs(sin_f - 2299.99) < 0.005, sin_f
    assert abs(alc_f - 2221.30) < 0.005, alc_f
    print("  GATE G0 (frozen Elo) PASSED", flush=True)

    # --- RUN B: qual-merged walk. ---
    print("RUN B: qual-merged walk ...", flush=True)
    rows_b, cov_b, final_elo = build_rows_qualmerge(
        matches, dob, tour_mean_min, rankings, weekly=weekly,
        tour_qual=tour_qual, chall=chall)
    print(f"  Run B rows: {len(rows_b)}; tour-qual fed={cov_b['tq_fed']}/"
          f"{cov_b['tq_rows']} (unfed {cov_b['tq_unfed']}, walkovers fed "
          f"{cov_b['tq_walkover_fed']}, retirements fed "
          f"{cov_b['tq_ret_fed']}); chall fed={cov_b['ch_fed']}/"
          f"{cov_b['ch_rows']} (skipped W/O "
          f"{cov_b['d4_qual_skipped_walkover']}, same-player "
          f"{cov_b['d4_qual_skipped_same_player']}); "
          f"players with chall history {cov_b['d4_qual_players']}",
          flush=True)
    print(f"  tour-qual fed by year: "
          f"{dict(sorted(cov_b['tq_fed_by_year'].items()))}", flush=True)
    h2_fed = sum(v for y, v in cov_b["tq_fed_by_year"].items() if y == 2026)
    print(f"  H2-2026 tour-qual: raw {ind['h2_2026_tour_qual_raw']} rows "
          f"(all VB backfill); fed into the walk as part of 2026 total "
          f"{cov_b['tq_fed_by_year'].get(2026, 0)}", flush=True)
    print(f"  final Elo (overall): Sinner merged "
          f"{final_elo['Sinner']['merged_overall']:.2f} vs frozen "
          f"{final_elo['Sinner']['frozen_overall']:.2f}; Alcaraz merged "
          f"{final_elo['Alcaraz']['merged_overall']:.2f} vs frozen "
          f"{final_elo['Alcaraz']['frozen_overall']:.2f}", flush=True)
    print(f"  final Elo (blended Hard): Sinner merged "
          f"{final_elo['Sinner']['merged_blended_hard']:.2f} vs frozen "
          f"{final_elo['Sinner']['frozen_blended_hard']:.2f}; Alcaraz merged "
          f"{final_elo['Alcaraz']['merged_blended_hard']:.2f} vs frozen "
          f"{final_elo['Alcaraz']['frozen_blended_hard']:.2f}", flush=True)
    print(f"  ordering spot-check: {cov_b['spot_matches']} scored "
          f"main-draw matches where a player had won qual at the same "
          f"tournament", flush=True)
    for c in cov_b["spot_cases"]:
        print(f"    {c['key']} {c['year']} {c['round']}: "
              f"merged elo_diff={c['merged_elo_diff']:.2f} vs frozen "
              f"{c['frozen_elo_diff']:.2f} (qual winner is "
              f"{'A' if c['qual_winner_is_a'] else 'B'})", flush=True)
    train_b = [r for r in rows_b if r["split"] == "train"]
    val_b = [r for r in rows_b if r["split"] == "validate"]
    test_b = [r for r in rows_b if r["split"] == "test"]
    assert len(train_b) == 59167 and len(val_b) == 5464 \
        and len(test_b) == 5187, (len(train_b), len(val_b), len(test_b))

    # --- GATE G1: Run B vs D4 pickle, unpatched rows. ---
    print("GATE G1: Run B vs D4 pickle (unpatched) ...", flush=True)
    b_by_key = {r["key"]: r for r in rows_b}
    shared_b = sorted(set(d4_by_key) & set(b_by_key))
    assert len(shared_b) == len(d4_rows), (
        f"D4 selection rows missing from Run B: {len(d4_rows) - len(shared_b)}")
    per_col_max = {c: 0.0 for c in range(60)}
    max_pbase_b = 0.0
    pbase_moved = 0
    elo_moved = 0
    for key in shared_b:
        s, n = d4_by_key[key], b_by_key[key]
        for c in range(60):
            d = abs(s["x"][c] - n["x"][c])
            if d > per_col_max[c]:
                per_col_max[c] = d
        dp = abs(s["p_base_winner"] - n["p_base_winner"])
        max_pbase_b = max(max_pbase_b, dp)
        if dp > 0.0:
            pbase_moved += 1
        if abs(s["x"][COL["elo_diff"]] - n["x"][COL["elo_diff"]]) > 0.0:
            elo_moved += 1
    moved_cols = {FEATURE_NAMES[c]: per_col_max[c]
                  for c in range(60) if per_col_max[c] > 0.0}
    print(f"  columns that moved vs D4 pickle: {moved_cols}", flush=True)
    print(f"  max |p_base_winner diff| = {max_pbase_b:.3e} "
          f"(rows moved: {pbase_moved}/{len(shared_b)}); "
          f"elo_diff moved on {elo_moved} rows", flush=True)
    for c in range(60):
        name = FEATURE_NAMES[c]
        if name in ELO_DERIVED_COLS:
            continue
        assert per_col_max[c] == 0.0, (
            f"non-Elo column {name} MOVED vs D4 pickle "
            f"({per_col_max[c]:.3e})")
    assert set(moved_cols) <= ELO_DERIVED_COLS, moved_cols
    print("  GATE G1 PASSED: only elo_diff / elo_x_bo5 / age_x_close "
          "(Elo-derived) / chall_elo_diff moved; all other columns "
          "bit-identical", flush=True)

    # --- Home patch (same code as the homeglicko runs; frozen
    # RD_THRESHOLD). Runs AFTER the unpatched gates. ---
    glicko = compute_glicko_features(matches)
    print(f"Glicko features computed for {len(glicko)} matches", flush=True)
    patch_a = _patch_homeglicko(rows_a, matches, ioc, glicko, RD_THRESHOLD)
    patch_b = _patch_homeglicko(rows_b, matches, ioc, glicko, RD_THRESHOLD)
    print(f"Patch coverage Run A: home nonzero "
          f"{patch_a['home_nonzero']}/{patch_a['n']}; gate on "
          f"{patch_a['gate_on']}/{patch_a['n']}; Run B: home nonzero "
          f"{patch_b['home_nonzero']}/{patch_b['n']}; gate on "
          f"{patch_b['gate_on']}/{patch_b['n']}", flush=True)

    print("GATE G1b: Run A patched vs homeglicko selection pickle ...",
          flush=True)
    with open(OUT_DIR / "atp_rows_round4_atp_d1d2_z10_homeglicko.pkl",
              "rb") as f:
        hg_rows = pickle.load(f)
    hg_by_key = {r["key"]: r for r in hg_rows}
    shared_hg = sorted(set(hg_by_key) & set(a_by_key))
    assert len(shared_hg) == len(hg_rows), (
        f"homeglicko selection rows missing: {len(hg_rows) - len(shared_hg)}")
    worst_hg = 0.0
    worst_hg_pbase = 0.0
    y_mis_hg = 0
    for key in shared_hg:
        s, n = hg_by_key[key], a_by_key[key]
        for c in range(59):
            d = abs(s["x"][c] - n["x"][c])
            if d > worst_hg:
                worst_hg = d
        worst_hg_pbase = max(worst_hg_pbase,
                             abs(s["p_base_winner"] - n["p_base_winner"]))
        if s["y"] != n["y"]:
            y_mis_hg += 1
    print(f"  max |x diff| over 59 cols = {worst_hg:.3e}; "
          f"max |p_base_winner diff| = {worst_hg_pbase:.3e}; "
          f"y mismatches = {y_mis_hg}", flush=True)
    assert worst_hg == 0.0 and worst_hg_pbase == 0.0 and y_mis_hg == 0
    print("  GATE G1b PASSED: rebuild + home patch reproduce the "
          "homeglicko selection pickle", flush=True)

    # --- GATE G3: no NaN/inf in any candidate column, any split. ---
    print("GATE G3: NaN/inf check ...", flush=True)
    for label, split_rows in (("train", train_b), ("validate", val_b),
                              ("test", test_b)):
        X = np.array([r["x"] for r in split_rows])[:, LOCKED_COLS]
        assert np.isfinite(X).all(), f"non-finite value in {label} split"
        assert np.isfinite([r["p_base_winner"] for r in split_rows]).all(), (
            f"non-finite p_base_winner in {label} split")
    print("  GATE G3 PASSED: all locked columns + p_base finite on all "
          "splits", flush=True)

    # --- GATE G4: swap the new elo_diff back to the old one (Run A
    # patched values, by key) on COPIES of the Run B rows; refit the
    # locked 22-col; must reproduce val 0.211467 and coef. All five
    # Elo-derived locked columns must be swapped back (elo_diff,
    # elo_x_bo5, age_x_close, elo_x_highrd, home_x_elo): swapping
    # only four leaves the new-Elo age_x_close in place, which is a
    # hybrid, not the frozen model (first run: val diff 5.9e-06 but
    # coef diff 3.0e-02 -- the gate caught it). ---
    print("GATE G4: swap-back refit (new elo_diff -> old elo_diff) ...",
          flush=True)
    swap_rows = []
    for r in rows_b:
        nr = dict(r)
        nr["x"] = list(r["x"])
        old = a_by_key[r["key"]]
        for name in ("elo_diff", "elo_x_bo5", "age_x_close",
                     "elo_x_highrd", "home_x_elo"):
            nr["x"][COL[name]] = old["x"][COL[name]]
        nr["p_base_winner"] = old["p_base_winner"]
        swap_rows.append(nr)
    train_s = [r for r in swap_rows if r["split"] == "train"]
    val_s = [r for r in swap_rows if r["split"] == "validate"]
    test_s = [r for r in swap_rows if r["split"] == "test"]
    clf_lk, scaler_lk = _fit(train_s, LOCKED_COLS, LOCKED_C, LOCKED_L1)
    p_lk_val = _p_winner_list(clf_lk, scaler_lk, val_s, LOCKED_COLS)
    val_lk = score_outcome(p_lk_val)["brier"]
    coef_lk = [float(c) for c in clf_lk.coef_[0]]
    max_coef_lk = max(abs(a - b) for a, b in zip(coef_lk, LOCKED_COEF))
    print(f"  swap-back val Brier={val_lk:.6f} (locked frozen "
          f"{LOCKED_VAL:.6f}, diff {abs(val_lk - LOCKED_VAL):.2e}), "
          f"max |coef diff|={max_coef_lk:.2e}", flush=True)
    assert abs(val_lk - LOCKED_VAL) < 0.0005, (
        f"swap-back refit val Brier {val_lk:.6f} != frozen {LOCKED_VAL:.6f}")
    assert max_coef_lk < 1e-6, (
        f"swap-back refit coef differs by {max_coef_lk:.2e}")
    print("  GATE G4 PASSED", flush=True)

    # --- Qual-merged refit (fresh; no frozen values exist for the
    # new Elo input). Validation Brier is its validation result. ---
    print("PRIMARY (qual-merged 22-col) fit ...", flush=True)
    clf_qm, scaler_qm = _fit(train_b, LOCKED_COLS, LOCKED_C, LOCKED_L1)
    p_qm_val = _p_winner_list(clf_qm, scaler_qm, val_b, LOCKED_COLS)
    val_qm = score_outcome(p_qm_val)["brier"]
    coef_qm = [float(c) for c in clf_qm.coef_[0]]
    elo_coef_qm = coef_qm[LOCKED_NAMES.index("elo_diff")]
    elo_coef_lk = LOCKED_COEF[LOCKED_NAMES.index("elo_diff")]
    p_qm_train = _p_winner_list(clf_qm, scaler_qm, train_b, LOCKED_COLS)
    train_qm = score_outcome(p_qm_train)["brier"]
    base_val_new = [r["p_base_winner"] for r in val_b]
    base_val_old = [r["p_base_winner"] for r in val_s]
    paired_qm_val = _paired_vs_baseline(p_qm_val, base_val_new)
    h2h_val = _paired_vs_baseline(p_qm_val, p_lk_val)
    print(f"  PRIMARY val Brier={val_qm:.6f} (locked 22-col val "
          f"{LOCKED_VAL:.6f}); train Brier={train_qm:.6f}; "
          f"elo_diff coef {elo_coef_qm:.6f} (locked {elo_coef_lk:.6f}); "
          f"paired vs new-Elo baseline D={paired_qm_val['D']:.6f} "
          f"z={paired_qm_val['z']:.2f}; head-to-head vs locked "
          f"D={h2h_val['D']:.6f} z={h2h_val['z']:.2f}", flush=True)
    assert math.isfinite(val_qm), "primary val Brier not finite"

    # --- Validation by year (2023 / 2024). ---
    val_by_year = {}
    for label in ("2023", "2024"):
        idx = [i for i, r in enumerate(val_b) if r["year"] == int(label)]
        b_new = score_outcome([base_val_new[i] for i in idx])
        m = score_outcome([p_qm_val[i] for i in idx])
        p = _paired_vs_baseline([p_qm_val[i] for i in idx],
                                [base_val_new[i] for i in idx])
        mlk = score_outcome([p_lk_val[i] for i in idx])
        h = _paired_vs_baseline([p_qm_val[i] for i in idx],
                                [p_lk_val[i] for i in idx])
        val_by_year[label] = {"n": len(idx), "baseline_brier": b_new["brier"],
                              "primary_brier": m["brier"],
                              "primary_paired": p,
                              "locked_brier": mlk["brier"],
                              "head_to_head": h}
        print(f"  VAL {label}: n={len(idx)} baseline(new Elo)="
              f"{b_new['brier']:.6f} primary={m['brier']:.6f} "
              f"D={p['D']:.6f} z={p['z']:.4f} | locked={mlk['brier']:.6f} | "
              f"h2h D={h['D']:.6f} z={h['z']:.4f}", flush=True)

    # --- SINGLE SCORING PASS (G5): new-Elo baseline, frozen-Elo
    # baseline, locked (swap-back), qual-merged. ---
    print("TEST 2025-2026 (single scoring pass, unfiltered) ...",
          flush=True)
    base_new_p = [r["p_base_winner"] for r in test_b]
    base_old_p = [r["p_base_winner"] for r in test_s]
    lk_p_win = _p_winner_list(clf_lk, scaler_lk, test_s, LOCKED_COLS)
    qm_p_win = _p_winner_list(clf_qm, scaler_qm, test_b, LOCKED_COLS)
    base_new = score_outcome(base_new_p)
    base_old = score_outcome(base_old_p)
    model_lk = score_outcome(lk_p_win)
    model_qm = score_outcome(qm_p_win)
    paired_lk = _paired_vs_baseline(lk_p_win, base_old_p)
    paired_qm = _paired_vs_baseline(qm_p_win, base_new_p)
    paired_qm_vs_old = _paired_vs_baseline(qm_p_win, base_old_p)
    h2h = _paired_vs_baseline(qm_p_win, lk_p_win)
    print(f"  n={len(test_b)}", flush=True)
    print(f"  baseline (NEW qual-merged Elo) Brier={base_new['brier']:.6f}",
          flush=True)
    print(f"  baseline (FROZEN Elo) Brier={base_old['brier']:.6f}",
          flush=True)
    print(f"  locked 22-col Brier={model_lk['brier']:.6f} "
          f"D={paired_lk['D']:.6f} z={paired_lk['z']:.4f}", flush=True)
    print(f"  PRIMARY qual-merged Brier={model_qm['brier']:.6f} "
          f"D vs new-Elo baseline={paired_qm['D']:.6f} "
          f"z={paired_qm['z']:.4f}", flush=True)
    print(f"  head-to-head primary minus locked: D={h2h['D']:.6f} "
          f"se={h2h['se']:.6f} z={h2h['z']:.4f}", flush=True)

    # --- SANITY GATE: the locked model scored through this pipeline
    # must reproduce its frozen locked-test numbers. If it does not,
    # the candidate numbers are NOT delivered. ---
    frozen_brier = LOCKED_TEST["model"]["brier"]
    frozen_paired = LOCKED_TEST["paired"]
    sanity_brier_diff = abs(model_lk["brier"] - frozen_brier)
    sanity_d_diff = abs(paired_lk["D"] - frozen_paired["D"])
    sanity_z_diff = abs(paired_lk["z"] - frozen_paired["z"])
    print(f"SANITY GATE: locked test Brier={model_lk['brier']:.6f} "
          f"(frozen {frozen_brier:.6f}, diff {sanity_brier_diff:.2e}); "
          f"D diff {sanity_d_diff:.2e}; z diff {sanity_z_diff:.2e}",
          flush=True)
    if not (sanity_brier_diff < 1e-9 and sanity_d_diff < 1e-12
            and sanity_z_diff < 1e-9):
        failure = {
            "status": "SANITY_GATE_FAILED",
            "model": "Qual-merge ATP locked test aborted: locked 22-col "
                     "did not reproduce its frozen locked-test numbers "
                     "through this pipeline",
            "locked_recomputed": {"brier": model_lk["brier"],
                                  "paired": paired_lk},
            "locked_frozen": {"brier": frozen_brier,
                              "paired": frozen_paired},
            "diffs": {"brier": sanity_brier_diff,
                      "D": sanity_d_diff, "z": sanity_z_diff},
            "note": "Candidate test numbers were computed in the "
                    "same pass but are NOT reported: investigate the "
                    "rebuild/patch difference before any evaluation.",
        }
        (OUT_DIR / "qualmerge_locked_test_atp_FAILURE.json").write_text(
            json.dumps(failure, indent=1))
        raise SystemExit(
            "SANITY GATE FAILED: locked 22-col test Brier "
            f"{model_lk['brier']:.6f} != frozen {frozen_brier:.6f}; "
            "see qualmerge_locked_test_atp_FAILURE.json; candidate "
            "numbers withheld")
    print("  SANITY GATE PASSED: locked 22-col reproduces 0.215040",
          flush=True)

    test25 = [r for r in test_b if r["year"] == 2025]
    test26 = [r for r in test_b if r["year"] == 2026]
    by_year = {}
    for label in ("2025", "2026"):
        idx = [i for i, r in enumerate(test_b) if r["year"] == int(label)]
        b = score_outcome([base_new_p[i] for i in idx])
        m = score_outcome([qm_p_win[i] for i in idx])
        p = _paired_vs_baseline([qm_p_win[i] for i in idx],
                                [base_new_p[i] for i in idx])
        mlk = score_outcome([lk_p_win[i] for i in idx])
        plk = _paired_vs_baseline([lk_p_win[i] for i in idx],
                                  [base_old_p[i] for i in idx])
        h = _paired_vs_baseline([qm_p_win[i] for i in idx],
                                [lk_p_win[i] for i in idx])
        by_year[label] = {"n": len(idx), "baseline_brier": b["brier"],
                          "primary_brier": m["brier"], "primary_paired": p,
                          "locked_brier": mlk["brier"],
                          "locked_paired": plk, "head_to_head": h}
        print(f"  {label}: n={len(idx)} baseline(new)={b['brier']:.6f} "
              f"primary={m['brier']:.6f} D={p['D']:.6f} z={p['z']:.4f} | "
              f"locked={mlk['brier']:.6f} z={plk['z']:.4f} | "
              f"h2h D={h['D']:.6f} z={h['z']:.4f}", flush=True)

    # --- Independent verification of the primary test numbers. ---
    ind_brier = _brier_independent(qm_p_win)
    ind_paired = _paired_independent(qm_p_win, base_new_p)
    ind_h2h = _paired_independent(qm_p_win, lk_p_win)
    ind_lk_brier = _brier_independent(lk_p_win)
    print(f"Independent cross-check: primary Brier={ind_brier:.16f} "
          f"(selection-path {model_qm['brier']:.16f}); "
          f"|diff|={abs(model_qm['brier'] - ind_brier):.3e}", flush=True)
    assert abs(model_qm["brier"] - ind_brier) < 1e-9
    assert abs(ind_paired["D"] - paired_qm["D"]) < 1e-12
    assert abs(ind_paired["z"] - paired_qm["z"]) < 1e-9
    assert abs(ind_h2h["D"] - h2h["D"]) < 1e-12
    assert abs(ind_h2h["z"] - h2h["z"]) < 1e-9
    assert abs(ind_lk_brier - model_lk["brier"]) < 1e-9
    print("  independent test Brier + paired D/z agree: OK", flush=True)

    # --- Secondary sensitivity: WO-filtered test set (same pass). ---
    wo_keys = {(m["tourney_id"], m["match_num"]) for m in matches
               if parse_score(m.get("score"))[4]}
    wo_test = sum(1 for r in test_b if r["key"] in wo_keys)
    wo = {}
    idx_wo = [i for i, r in enumerate(test_b) if r["key"] not in wo_keys]
    if len(idx_wo) != len(test_b):
        b_wo = score_outcome([base_new_p[i] for i in idx_wo])
        m_wo = score_outcome([qm_p_win[i] for i in idx_wo])
        p_wo = _paired_vs_baseline([qm_p_win[i] for i in idx_wo],
                                   [base_new_p[i] for i in idx_wo])
        mlk_wo = score_outcome([lk_p_win[i] for i in idx_wo])
        plk_wo = _paired_vs_baseline([lk_p_win[i] for i in idx_wo],
                                     [base_old_p[i] for i in idx_wo])
        h_wo = _paired_vs_baseline([qm_p_win[i] for i in idx_wo],
                                   [lk_p_win[i] for i in idx_wo])
        wo = {"n": len(idx_wo), "excluded_walkovers": wo_test,
              "baseline_brier": b_wo["brier"], "primary_brier": m_wo["brier"],
              "primary_paired": p_wo, "locked_brier": mlk_wo["brier"],
              "locked_paired": plk_wo, "head_to_head": h_wo,
              "note": "secondary sensitivity only; primary is unfiltered"}
        print(f"  WO-filtered (secondary): n={len(idx_wo)} "
              f"baseline(new)={b_wo['brier']:.6f} primary={m_wo['brier']:.6f} "
              f"D={p_wo['D']:.6f} z={p_wo['z']:.4f} | "
              f"h2h D={h_wo['D']:.6f} z={h_wo['z']:.4f}", flush=True)

    # --- Redefined ChallEloState: how much did it move vs D4? ---
    ch_col = COL["chall_elo_diff"]
    ch_moved = sum(1 for s, n in zip(rows_a, rows_b)
                   if s["x"][ch_col] != n["x"][ch_col])
    ch_nonzero_b = {"train": sum(1 for r in train_b if r["x"][ch_col] != 0.0),
                    "validate": sum(1 for r in val_b if r["x"][ch_col] != 0.0),
                    "test": sum(1 for r in test_b if r["x"][ch_col] != 0.0)}
    print(f"  redefined chall_elo_diff: moved vs D4 on "
          f"{ch_moved}/{len(rows_b)} rows (tour qual removed from the "
          f"state); nonzero rows {ch_nonzero_b}", flush=True)
    # elo_diff movement summary (merged vs frozen).
    elo_col = COL["elo_diff"]
    elo_diffs = [abs(n["x"][elo_col] - s["x"][elo_col])
                 for s, n in zip(rows_a, rows_b)]
    elo_moved_rows = sum(1 for d in elo_diffs if d > 0.0)
    print(f"  elo_diff: moved on {elo_moved_rows}/{len(rows_b)} rows; "
          f"mean |delta|={sum(elo_diffs) / len(elo_diffs):.2f}, "
          f"max |delta|={max(elo_diffs):.2f}", flush=True)

    out = {
        "model": ("ATP qual-merge locked test, ONE SHOT: PRIMARY "
                  "candidate = locked 22-col refit on the qual-merged "
                  "elo_diff (same 22 columns, C=0.01 l1=0.0, no "
                  "intercept); tour qual (level A/G/M, rounds Q1-Q3) "
                  "merged into the main Elo walk (K=32, prior 100, "
                  "calibration a=0.8 b=0.0, unchanged); ChallEloState "
                  "redefined to exclude tour qual (Challenger + ITF "
                  "only). Rows rebuilt from source; home_x_elo patched "
                  "as in the homeglicko runs."),
        "locked_columns": LOCKED_NAMES,
        "gates": {
            "G0_frozen_elo": {"sinner_overall": sin_f,
                              "alcaraz_overall": alc_f,
                              "reference": FROZEN_ELO, "passed": True},
            "G0_runA_vs_d4_pickle": {"max_abs_diff_x": worst_a,
                                     "max_pbase_diff": worst_a_pbase,
                                     "y_mismatches": y_mis_a,
                                     "shared_rows": len(shared_a),
                                     "passed": True},
            "G1_runB_vs_d4_pickle": {
                "moved_columns": moved_cols,
                "max_pbase_diff": max_pbase_b,
                "pbase_rows_moved": pbase_moved,
                "elo_diff_rows_moved": elo_moved,
                "passed": True},
            "G1b_runA_patched_vs_homeglicko_pickle": {
                "max_abs_diff_x": worst_hg,
                "max_pbase_diff": worst_hg_pbase,
                "y_mismatches": y_mis_hg, "passed": True},
            "G2_independent_count": dict(ind),
            "G2_dedup": {"tour_qual_dropped": tq_dropped,
                         "chall_dropped": ch_dropped},
            "G3_finite": "passed",
            "G4_swapback_refit": {"val_brier": val_lk,
                                  "frozen_val_brier": LOCKED_VAL,
                                  "max_coef_diff": max_coef_lk,
                                  "passed": True},
            "G5_single_scoring_pass": True,
            "sanity_locked_test_reproduction": {
                "recomputed_brier": model_lk["brier"],
                "frozen_brier": frozen_brier,
                "abs_brier_diff": sanity_brier_diff,
                "passed": True},
        },
        "qual_feed": {
            "glob": ATP_QUAL_CHALL_GLOB,
            "end_date": str(QUAL_END_DATE),
            "stats": qual_stats,
            "tour_qual_raw_rows": len(tour_qual_raw),
            "tour_qual_unique_fed": len(tour_qual),
            "tour_qual_fed_into_walk": cov_b["tq_fed"],
            "tour_qual_unfed_after_last_main_match": cov_b["tq_unfed"],
            "tour_qual_fed_by_year": {str(k): v for k, v in
                                      sorted(cov_b["tq_fed_by_year"].items())},
            "tour_qual_walkovers_fed": cov_b["tq_walkover_fed"],
            "tour_qual_retirements_fed": cov_b["tq_ret_fed"],
            "h2_2026_tour_qual_raw": ind["h2_2026_tour_qual_raw"],
            "chall_raw_rows": len(chall_raw),
            "chall_unique_fed": len(chall),
            "chall_fed_into_state": cov_b["ch_fed"],
            "chall_skipped_walkover": cov_b["d4_qual_skipped_walkover"],
            "chall_skipped_same_player":
                cov_b["d4_qual_skipped_same_player"],
            "chall_players": cov_b["d4_qual_players"],
            "round_order_violations_tourneys": viol,
            "round_order_violations_by_year": {
                str(k): v for k, v in sorted(viol_years.items())},
            "vb_date_range": ind["vb_date_range"],
            "note": ("VB backfill latest tourney_date 2026-12-14 "
                     "(7-day delay): matches from events starting after "
                     "~Dec 14 are not in the file. In practice the "
                     "latest tour-qual tourney_date in the whole feed "
                     "is 2026-11-02, so ALL 32,856 unique tour-qual "
                     "matches fed into the walk (unfed 0); the delay "
                     "bites only Challenger rows in the VB file, which "
                     "do not enter the main Elo. Main DB ends "
                     "2026-12-07."),
        },
        "elo_values": final_elo,
        "elo_diff_movement": {
            "rows_moved": elo_moved_rows, "n_rows": len(rows_b),
            "mean_abs_delta": sum(elo_diffs) / len(elo_diffs),
            "max_abs_delta": max(elo_diffs),
        },
        "redefined_chall_elo": {
            "rows_moved_vs_d4": ch_moved,
            "nonzero_rows": ch_nonzero_b,
            "note": ("ChallEloState now walks Challenger + ITF only; "
                     "tour qual excluded (previously included). Not in "
                     "the locked 22-col set; computed and verified for "
                     "the record only."),
        },
        "ordering_spot_check": {
            "scored_main_matches_with_qual_winner_same_tourney":
                cov_b["spot_matches"],
            "cases_2025_2026": cov_b["spot_cases"],
            "note": ("Each case: a main-draw match whose winner or "
                     "loser had won a qual match at the same tournament "
                     "earlier that week; merged elo_diff must reflect "
                     "the qual wins (it is higher for the qualifier "
                     "than the frozen diff when the qualifier is A)."),
        },
        "refit": {
            "train_n": len(train_b),
            "train_brier_primary": train_qm,
            "elo_diff_coef_primary": elo_coef_qm,
            "elo_diff_coef_locked": elo_coef_lk,
            "coef_primary": coef_qm,
        },
        "validation": {
            "n": len(val_b),
            "n_2023": sum(1 for r in val_b if r["year"] == 2023),
            "n_2024": sum(1 for r in val_b if r["year"] == 2024),
            "primary_brier": val_qm,
            "locked_brier": LOCKED_VAL,
            "baseline_new_elo_brier":
                score_outcome(base_val_new)["brier"],
            "baseline_frozen_elo_brier":
                score_outcome(base_val_old)["brier"],
            "primary_paired_vs_new_elo_baseline": paired_qm_val,
            "head_to_head_vs_locked": h2h_val,
            "by_year": val_by_year,
        },
        "test": {"n": len(test_b), "n_2025": len(test25),
                 "n_2026": len(test26),
                 "baseline_new_elo": base_new,
                 "baseline_frozen_elo": base_old,
                 "primary": model_qm, "primary_paired_vs_new_baseline":
                     paired_qm,
                 "primary_paired_vs_frozen_baseline": paired_qm_vs_old,
                 "locked_same_rows": {"model": model_lk,
                                      "paired": paired_lk},
                 "head_to_head_primary_minus_locked": h2h,
                 "by_year": by_year,
                 "adoption_line_z_le_minus_0.84":
                     bool(paired_qm["z"] <= ADOPTION_Z),
                 "primary_passes_adoption_line":
                     bool(paired_qm["z"] <= ADOPTION_Z),
                 "independent_verification": {
                     "independent_brier": ind_brier,
                     "independent_paired_vs_new_baseline": ind_paired,
                     "independent_head_to_head": ind_h2h,
                     "independent_locked_brier": ind_lk_brier,
                 },
                 "wo_filtered_secondary": wo},
        "prob_lists": {
            "keys": [r["key"] for r in test_b],
            "years": [r["year"] for r in test_b],
            "base_new_elo_p_winner": base_new_p,
            "base_frozen_elo_p_winner": base_old_p,
            "locked_p_winner": lk_p_win,
            "primary_p_winner": qm_p_win,
        },
    }
    (OUT_DIR / "qualmerge_locked_test_atp.json").write_text(
        json.dumps(out, indent=1))
    with open(OUT_DIR / "atp_rows_qualmerge_atp.pkl", "wb") as f:
        pickle.dump(rows_b, f)
    print("wrote scripts/backtest/outputs/qualmerge_locked_test_atp.json "
          "and atp_rows_qualmerge_atp.pkl (all frozen files untouched)",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
