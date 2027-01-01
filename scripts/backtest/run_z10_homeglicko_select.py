#!/usr/bin/env python3
"""ATP forward-selection re-run at the 10% line with home_x_elo and
glicko_gate (elo_x_highrd) added to the candidate pool (Au, Dec 30
2026). Follow-up to the 10% re-run (coordinator ccdf23e5, finished
Dec 30 2026 ~21:32 EST).

Method (fast path -- rows are NOT rebuilt from source):
- Load the 10% run's ATP rows from
  outputs/atp_rows_round4_atp_d1d2_z10.pkl (64,631 rows, train
  59,167 + validate 5,464, loaded to 2024 only).
- Patch the two new columns into the loaded rows in place:
  home_x_elo (col 50) = home_diff * elo_diff, where home_diff is
  the A-minus-B home flag from player IOC vs tournament country
  (run_logreg_benchmark._home_diff); elo_x_highrd (col 27) =
  elo_diff when max(rd_a, rd_b) >= 84.52718750458531, else 0
  (features.elo_high_rd_interaction; RDs from
  glicko.compute_glicko_features). The home columns (35, 50-52)
  and elo_x_highrd (27) are 0.0 in every row of the round-4
  builder output; they were only ever built in one-off scripts.
- Verify the patch: coverage shares vs expectation, and every
  other column bit-identical to the unpatched rows.
- Replicate the 10% forward selection exactly (same batch order,
  same z-bar -1.282, same C/l1 grid search, same D1/D2 swaps and
  re-checks), then test glicko_gate and home_x_elo individually
  as final batches against the adopted set. Adopt iff paired z
  vs current best <= -1.282.
- Refit gate (mandatory) and independent verification, as in the
  10% run. Selection uses VALIDATION ONLY (2023-2024). No locked
  test is run here; no adoption, no deploy, no commit.

Outputs (new files only; nothing existing is overwritten):
  outputs/logreg_round4_atp_d1d2_z10_homeglicko.json
  outputs/atp_rows_round4_atp_d1d2_z10_homeglicko.pkl (patched rows)

Usage (repo root, project venv):
    .venv/bin/python -m scripts.backtest.run_z10_homeglicko_select
"""

import copy
import datetime as _dt
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import get_connection  # noqa: E402
from features import elo_high_rd_interaction, tournament_country  # noqa: E402
from glicko import compute_glicko_features  # noqa: E402
from logreg import load_ioc, load_matches_with_serve  # noqa: E402
from metrics import paired_diff  # noqa: E402
from run_logreg_benchmark import _home_diff  # noqa: E402
from run_logreg_alternatives import rd_median_threshold  # noqa: E402
from run_logreg_serve import (  # noqa: E402
    _fit_and_select,
    _matched_pinnacle_keys,
    _paired_vs_baseline,
    _p_winner,
)

import run_logreg_round4_atp_d1d2_z10 as z10  # noqa: E402
import run_logreg_serve as _rls  # noqa: E402

# The z10 module rebinds _rls.FEATURE_NAMES to the extended 59-col
# registry at import; make it explicit here too.
_rls.FEATURE_NAMES = z10.FEATURE_NAMES

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"

Z_BAR = -1.282  # 10% one-sided (Au, Dec 30 2026)
FROZEN_C = 0.01
FROZEN_L1 = 0.0
REFIT_TOL = 0.0005
RD_THRESHOLD = 84.52718750458531  # frozen median max-RD (train scored)
RD_TOL = 0.01

COL = z10.COL
FEATURE_NAMES = z10.FEATURE_NAMES
N_COLS = z10.N_COLS
BASE_NAMES = z10.BASE_NAMES
BASE_VAL_BRIER = z10.BASE_VAL_BRIER
NEW_D1D2_COLS = z10.NEW_D1D2_COLS
REPLACEMENTS = z10.REPLACEMENTS
REPLACED_BY = z10.REPLACED_BY

Z10_JSON = OUT_DIR / "logreg_round4_atp_d1d2_z10.json"
ROWS_PICKLE = OUT_DIR / "atp_rows_round4_atp_d1d2_z10.pkl"
OUT_TAG = "_atp_d1d2_z10_homeglicko"

# Columns patched in this run (all 0.0 in the round-4 builder output).
PATCH_COLS = ["home_diff", "elo_x_highrd", "home_x_elo",
              "home_x_underdog", "home_x_fav"]
# The two candidates under test (the other three home columns are
# patched for completeness/coverage but are NOT selection candidates
# in this run -- home_diff was z=+0.15 in round 3, the split pieces
# were tested in run_logreg_home_x.py; only home_x_elo and
# glicko_gate are near the line).
CANDIDATE_NEW = ["elo_x_highrd", "home_x_elo"]


def _patch_homeglicko(rows, matches, ioc, glicko, rd_threshold):
    """Set the home columns (35, 50-52) and elo_x_highrd (27) in
    place on loaded rows. Alignment is the same walk as
    _add_home_columns / _add_glicko_gate: scored matches
    (year >= 2001, main-tour non-team) in walk order, zipped with
    rows. Returns a coverage dict (validation rows only, plus test
    if present -- here there are no test rows)."""
    scored = [m for m in matches
              if m["tourney_date"].year >= 2001 and z10._is_scored(m)]
    assert len(scored) == len(rows), (len(scored), len(rows))
    cov = {"n": 0, "home_nonzero": 0, "home_ud_nonzero": 0,
           "gate_on": 0, "gate_on_val": 0, "home_nonzero_val": 0}
    for r, m in zip(rows, scored):
        w_id, l_id = m["winner_id"], m["loser_id"]
        a_id, b_id = (w_id, l_id) if w_id < l_id else (l_id, w_id)
        country = tournament_country(m["tourney_name"], m["tourney_date"])
        home_d = _home_diff(ioc, a_id, b_id, country)
        elo_d = r["x"][COL["elo_diff"]]
        r["x"][COL["home_diff"]] = home_d
        r["x"][COL["home_x_elo"]] = home_d * elo_d
        r["x"][COL["home_x_underdog"]] = max(0.0, -elo_d * home_d)
        r["x"][COL["home_x_fav"]] = max(0.0, elo_d * home_d)
        rd_a, rd_b = glicko.get((m["tourney_id"], m["match_num"]),
                                (350.0, 350.0))
        r["x"][COL["elo_x_highrd"]] = elo_high_rd_interaction(
            elo_d, rd_a, rd_b, rd_threshold)
        cov["n"] += 1
        if home_d != 0.0:
            cov["home_nonzero"] += 1
        if max(0.0, -elo_d * home_d) > 0.0:
            cov["home_ud_nonzero"] += 1
        if r["x"][COL["elo_x_highrd"]] != 0.0:
            cov["gate_on"] += 1
        if r["split"] == "validate":
            if home_d != 0.0:
                cov["home_nonzero_val"] += 1
            if r["x"][COL["elo_x_highrd"]] != 0.0:
                cov["gate_on_val"] += 1
    return cov


def main():
    print(f"z-bar = {Z_BAR}; out-tag = {OUT_TAG!r}")

    # --- Load the 10% rows (fast path; no rebuild) ---
    with open(ROWS_PICKLE, "rb") as f:
        rows = pickle.load(f)
    print(f"Loaded {len(rows)} rows from {ROWS_PICKLE.name}")
    # Snapshot the feature vectors BEFORE patching, for the
    # bit-identity check (patch must touch only the 5 patch cols).
    x_before = [list(r["x"]) for r in rows]
    assert all(len(x) == N_COLS for x in x_before), (
        "unexpected row width; expected the 59-col D1/D2 registry")

    # --- Load matches (to 2024, same as the selection run) + IOC +
    # Glicko, for the patch. ---
    conn = get_connection()
    matches = load_matches_with_serve(conn)  # defaults to end_year=2024
    max_date = max(m["tourney_date"] for m in matches)
    print(f"Matches loaded (to 2024): {len(matches)}; max date {max_date}")
    assert max_date.year <= 2024, (
        f"LEAKAGE GUARD: matches run to {max_date}, past 2024")
    ioc = load_ioc(conn)
    glicko = compute_glicko_features(matches)
    print(f"Glicko features computed for {len(glicko)} matches")
    rd_med = rd_median_threshold(matches, glicko)
    print(f"RD gate threshold recomputed = {rd_med:.4f} "
          f"(frozen {RD_THRESHOLD:.4f})")
    assert abs(rd_med - RD_THRESHOLD) < RD_TOL, (
        f"RD threshold {rd_med:.4f} does not reproduce frozen "
        f"{RD_THRESHOLD:.4f}; aborting")
    print("  RD threshold reproduces the frozen value: OK")

    # --- Patch the two candidates (+ the other home cols) ---
    cov = _patch_homeglicko(rows, matches, ioc, glicko, RD_THRESHOLD)
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "validate"]
    test_rows = [r for r in rows if r["split"] == "test"]
    print(f"Rows: train={len(train_rows)} validate={len(val_rows)} "
          f"test={len(test_rows)} (test must be 0)")
    assert len(train_rows) == 59167, len(train_rows)
    assert len(val_rows) == 5464, len(val_rows)
    assert len(test_rows) == 0, len(test_rows)

    # --- Patch verification: coverage + bit-identity ---
    n_val = len(val_rows)
    print(f"Patch coverage (all rows n={len(rows)}): "
          f"home_diff nonzero {cov['home_nonzero']} "
          f"({cov['home_nonzero'] / len(rows):.1%}); "
          f"home_x_elo nonzero {cov['home_nonzero']} "
          f"(same rows as home_diff); "
          f"glicko gate on {cov['gate_on']} "
          f"({cov['gate_on'] / len(rows):.1%})")
    print(f"  validation only (n={n_val}): home nonzero "
          f"{cov['home_nonzero_val']} "
          f"({cov['home_nonzero_val'] / n_val:.1%}); gate on "
          f"{cov['gate_on_val']} "
          f"({cov['gate_on_val'] / n_val:.1%})")
    # Expectation from the recheck (test set): home ~22% nonzero,
    # gate on ~44% of test rows. Validation should be in the same
    # ballpark; a wildly different share means the patch is wrong.
    assert 0.15 < cov["home_nonzero"] / len(rows) < 0.35, (
        "home coverage out of the expected ~22% band")
    assert 0.30 < cov["gate_on"] / len(rows) < 0.60, (
        "glicko-gate coverage out of the expected ~44% band")
    patch_idx = {COL[n] for n in PATCH_COLS}
    worst_other = 0.0
    worst_patch = {}
    for r, xb in zip(rows, x_before):
        for c in range(N_COLS):
            d = abs(r["x"][c] - xb[c])
            if c in patch_idx:
                if d > worst_patch.get(c, 0.0):
                    worst_patch[c] = d
            else:
                if d > worst_other:
                    worst_other = d
    print(f"  bit-identity: max |diff| on non-patch columns = "
          f"{worst_other:.3e} (must be 0.0)")
    assert worst_other == 0.0, (
        f"patch moved a non-patch column (max |diff| {worst_other:.3e})")
    for name in PATCH_COLS:
        c = COL[name]
        nz = sum(1 for r in rows if r["x"][c] != 0.0)
        print(f"    {name} (col {c}): nonzero {nz}/{len(rows)}, "
              f"max |patched value| {worst_patch.get(c, 0.0):.4g}")
    print("  patch verification PASSED")

    # --- Cache the patched rows (new file; the 10% pickle is untouched) ---
    rows_cache = OUT_DIR / f"atp_rows_round4{OUT_TAG}.pkl"
    OUT_DIR.mkdir(exist_ok=True)
    with open(rows_cache, "wb") as f:
        pickle.dump(rows, f)
    print(f"Cached {len(rows)} patched rows -> {rows_cache.name}")

    # --- Forward selection: replicate the 10% run exactly, then test
    # the two new candidates. ---
    matched_keys = _matched_pinnacle_keys(matches)
    base_p_win = [r["p_base_winner"] for r in val_rows]
    base_brier = z10._brier_independent(base_p_win)
    print(f"ATP Elo-baseline validation Brier (independent) = "
          f"{base_brier:.6f}")
    print(f"Pinnacle closing matched on validation: {len(matched_keys)}")

    base_cols = [COL[n] for n in BASE_NAMES]
    cur_best, _ = _fit_and_select(train_rows, val_rows, base_cols, "base")
    cur_p_win = cur_best["p_winner_val"]
    z10._summarize(cur_best, "base (benchmark final)", base_p_win,
                   cur_p_win, val_rows, matched_keys)
    assert abs(cur_best["val_brier"] - BASE_VAL_BRIER) < 0.0005, (
        f"base refit {cur_best['val_brier']:.4f} does not reproduce 0.2128")
    print("  base refit reproduces logreg_benchmark 0.2128: OK")

    results = {"base": cur_best}
    adopted_cols = list(base_cols)
    trace_p = {"base": (list(cur_p_win), None, None, None)}

    def run_batch(label, extra_cols, note=None):
        """Test one batch on top of the current best. Adopt iff
        paired z vs current best <= z_bar. Same replacement guard
        as the 10% run (D1/D2 new vs old counterparts)."""
        nonlocal adopted_cols, cur_best, cur_p_win
        for c in extra_cols:
            name = FEATURE_NAMES[c]
            for old in REPLACEMENTS.get(name, []):
                if COL[old] in adopted_cols:
                    print(f"  {label}: REFUSED by replacement rule "
                          f"({name} cannot coexist with adopted {old})")
                    return False
            for new in REPLACED_BY.get(name, []):
                if COL[new] in adopted_cols:
                    print(f"  {label}: REFUSED by replacement rule "
                          f"({name} cannot coexist with adopted {new})")
                    return False
        extra = [c for c in extra_cols if c not in adopted_cols]
        if not extra:
            print(f"  {label}: skipped (all columns already adopted)")
            return False
        cols = adopted_cols + extra
        prev_p = list(cur_p_win)
        best, _grid = _fit_and_select(train_rows, val_rows, cols, label)
        p_test = list(best["p_winner_val"])
        z10._summarize(best, label, base_p_win, cur_p_win, val_rows,
                       matched_keys)
        d = best["paired_vs_current_best"]
        adopted = d["z"] <= Z_BAR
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
        """D1/D2 replacement test (mirror of the 10% run)."""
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
        z10._summarize(best, label, base_p_win, cur_p_win, val_rows,
                       matched_keys)
        d = best["paired_vs_current_best"]
        adopted = d["z"] <= Z_BAR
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

    print("== D1/D2 swap round ==")
    run_swap_or_fresh(
        "fatigue-d1",
        ["acute_rest_diff", "layoff_logdays_diff",
         "games7_clean_diff", "games14_clean_diff"],
        ["rest_diff", "games7_diff", "games14_diff"],
        note="D1: acute_rest + layoff_logdays + games7/14 windows "
             "before the approx match date; replaces rest_diff/"
             "games7_diff/games14_diff, never alongside them")
    run_swap_or_fresh(
        "ranking-d2",
        ["weekly_logrank_diff", "weekly_logpoints_diff"],
        ["logrank_diff", "logpoints_diff"],
        note="D2: weekly ranking strictly before the approx match "
             "date; replaces the year-end logrank/logpoints diffs, "
             "never alongside them")

    print("== D1/D2 re-checks on validation ==")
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
        res = z10._fit_fixed(train_rows, val_rows, cols, recheck_C, recheck_l1)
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
        adopted = paired["z"] <= Z_BAR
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
            z10._summarize(refit, f"final ({label} adopted)",
                           base_p_win, recheck_base_p, val_rows, matched_keys)
            cur_best = refit
            cur_p_win = refit["p_winner_val"]
            recheck_base_p = list(cur_p_win)
            recheck_C, recheck_l1 = cur_best["C"], cur_best["l1_ratio"]

    # ---- The two new candidates, tested individually as final
    # batches against the adopted set (sequential forward
    # selection: glicko_gate first -- it has the stronger prior
    # evidence -- then home_x_elo). ----
    print("== new candidates (home_x_elo + glicko_gate) ==")
    run_batch("glicko-gate", [COL["elo_x_highrd"]],
              note="elo_diff when max(rd_a, rd_b) >= 84.5272 (median "
                   "max-RD, train scored), else 0 "
                   "(features.elo_high_rd_interaction); validation "
                   "z=-1.55 vs the all-batches adopted set; locked-test "
                   "z=-1.96 alone vs the frozen 20-col")
    run_batch("home-x-elo", [COL["home_x_elo"]],
              note="home_diff * elo_diff; home_diff is the A-minus-B "
                   "home flag (-1/0/1) from player IOC vs tournament "
                   "country; validation z=-1.57 vs the 20-col base; "
                   "locked-test z=-0.82 alone vs the frozen 20-col")

    # ---- Replacement-clean assertion ----
    for _new, _olds in REPLACEMENTS.items():
        if COL[_new] in adopted_cols:
            for _old in _olds:
                assert COL[_old] not in adopted_cols, (
                    f"replacement rule violated: {_new} and {_old} "
                    f"both in the final set")
    final_names = [FEATURE_NAMES[c] for c in adopted_cols]
    print(f"Replacement rule verified: final set is clean ({final_names})")
    print(f"Final adopted set: {final_names}")
    print(f"Final validation Brier={cur_best['val_brier']:.4f} "
          f"vs Pinnacle D={cur_best['vs_pinnacle']['D']:.4f}")

    # ---- Final fit + independent verification + refit gate ----
    final_refit, _ = _fit_and_select(train_rows, val_rows, adopted_cols,
                                     "final (record refit)")
    final_p = list(final_refit["p_winner_val"])
    sel_brier = final_refit["val_brier"]
    ind_brier = z10._brier_independent(final_p)
    ind_paired = z10._paired_independent(final_p, base_p_win)
    print(f"Independent cross-check: selection Brier={sel_brier:.16f}; "
          f"independent Brier={ind_brier:.16f}; "
          f"|diff|={abs(sel_brier - ind_brier):.3e}")
    assert abs(sel_brier - ind_brier) < 1e-9, (
        f"validation Brier disagrees between paths")
    print(f"  independent paired vs Elo baseline: D={ind_paired['D']:.16f} "
          f"se={ind_paired['se']:.6g} z={ind_paired['z']:.6f}")
    assert abs(ind_paired["D"] - final_refit["paired_vs_baseline"]["D"]) < 1e-12
    assert abs(ind_paired["z"] - final_refit["paired_vs_baseline"]["z"]) < 1e-9
    print("  independent Brier + paired D/z agree with the selection path: OK")
    print("Independent re-verification of entry z per adopted step:")
    for label, (p_test, p_prev, rec_D, rec_z) in trace_p.items():
        if label == "base" or p_prev is None:
            continue
        ind = z10._paired_independent(p_test, p_prev)
        adopted_rec = results.get(label, {}).get("adopted", None)
        if adopted_rec is None:
            adopted_rec = d1d2_rechecks.get(label, {}).get("adopted", None)
        ok = (abs(ind["D"] - rec_D) < 1e-12
              and abs(ind["z"] - rec_z) < 1e-9
              and ((ind["z"] <= Z_BAR) == bool(adopted_rec)))
        print(f"  {label}: recorded D={rec_D:.6f} z={rec_z:.4f}; "
              f"independent D={ind['D']:.6f} z={ind['z']:.4f}; "
              f"adopted={adopted_rec}; {'OK' if ok else 'MISMATCH'}")
        assert ok, f"entry-z re-verification failed for {label}"
    print("  all entry z re-verified independently: OK")

    gate = z10._fit_fixed(train_rows, val_rows, adopted_cols,
                          FROZEN_C, FROZEN_L1)
    gate_brier = gate["val_brier"]
    gate_diff = abs(gate_brier - sel_brier)
    print(f"Refit gate: frozen (C={FROZEN_C}, l1={FROZEN_L1}) refit "
          f"Brier={gate_brier:.6f} vs selection Brier={sel_brier:.6f}; "
          f"|diff|={gate_diff:.6f} (tol {REFIT_TOL})")
    assert gate_diff <= REFIT_TOL, (
        f"REFIT GATE FAILED: frozen refit {gate_brier:.6f} does not "
        f"reproduce selection Brier {sel_brier:.6f}")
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
    val_pos = {r["key"]: i for i, r in enumerate(val_rows)}
    keys = [k for k in matched_keys if k in val_pos]
    final["vs_pinnacle"] = paired_diff(
        [final_p[val_pos[k]] for k in keys],
        [matched_keys[k] for k in keys])
    print(f"Final validation Brier={final['val_brier']:.6f} "
          f"vs Pinnacle D={final['vs_pinnacle']['D']:.6f}")

    # --- Compare batch z values against the 10% run (the batches
    # that do not involve the two new columns must reproduce
    # exactly; the patch must not have moved anything else). ---
    z10_prev = json.loads(Z10_JSON.read_text())
    prev_batches = z10_prev.get("batches", {})
    print("Batch-z comparison vs the 10% run (same batches must match):")
    for label, res in results.items():
        if label == "base":
            continue
        prev = prev_batches.get(label)
        if prev is None:
            print(f"  {label}: NEW (not in the 10% run)")
            continue
        z_now = res["paired_vs_current_best"]["z"]
        z_prev = prev["paired_vs_current_best"]["z"]
        match = abs(z_now - z_prev) < 1e-9
        print(f"  {label}: z now {z_now:.4f} vs 10% run {z_prev:.4f} "
              f"-> {'MATCH' if match else 'DIFFERS'}")
        assert match, (
            f"batch {label} z changed vs the 10% run "
            f"({z_now:.4f} vs {z_prev:.4f}); patch moved something")

    out = {
        "model": ("logistic regression, no intercept, features as "
                  "A-minus-B diffs (ATP re-screen D1/D2 + home_x_elo "
                  "+ glicko_gate)"),
        "run_date": _dt.date.today().isoformat(),
        "scoring_set": "ATP main-tour non-team matches, validation 2023-2024",
        "baseline": {"val_brier": 0.21846441507745834,
                     "vs_pinnacle_D": 0.01626537711788756},
        "base": {"columns": BASE_NAMES, "val_brier": BASE_VAL_BRIER},
        "selection_rule": (f"adopt iff paired Brier z vs current best "
                           f"<= {Z_BAR} (Au Dec 30 2026, 10% one-sided)"),
        "selection_order": ("16-col base -> point-serve -> momentum -> "
                            "clutch -> event-games -> retirement -> "
                            "elo-x-bo5 -> fatigue-d1 swap/fresh -> "
                            "ranking-d2 swap/fresh -> D1/D2 re-checks at "
                            "final (C, l1_ratio) -> glicko-gate -> "
                            "home-x-elo"),
        "new_features": {
            "elo_x_highrd": {
                "definition": ("elo_diff when max(rd_a, rd_b) >= "
                               f"{RD_THRESHOLD} (median max-RD over "
                               "train scored matches), else 0 "
                               "(features.elo_high_rd_interaction)"),
                "rd_threshold": RD_THRESHOLD,
                "rd_threshold_recomputed": rd_med,
                "prior_validation_z": -1.55,
                "prior_locked_test_z_alone_vs_20col": -1.96,
            },
            "home_x_elo": {
                "definition": ("home_diff * elo_diff; home_diff is the "
                               "A-minus-B home flag (-1/0/1) from player "
                               "IOC vs tournament country"),
                "prior_validation_z": -1.57,
                "prior_locked_test_z_alone_vs_20col": -0.82,
            },
            "patched_columns": PATCH_COLS,
            "patch_coverage": cov,
        },
        "data": {
            "db": "data/tsa.db (atp_matches, loaded to 2024 only)",
            "matches_loaded": len(matches),
            "match_date_range": [str(min(m["tourney_date"] for m in matches)),
                                 str(max_date)],
            "train_n": len(train_rows),
            "validate_n": len(val_rows),
            "test_n": len(test_rows),
            "test_note": ("NO test rows exist in this run: matches loaded "
                          "to 2024 only. The locked test 2025-2026 is a "
                          "separate run (run_locked_test_homeglicko.py)."),
            "rows_pickle_in": str(ROWS_PICKLE),
            "rows_pickle_out": str(rows_cache),
            "patch_bit_identity_non_patch_cols": worst_other,
        },
        "batches": results,
        "d1d2_rechecks": d1d2_rechecks,
        "independent_verification": {
            "method": ("final validation Brier, paired D/z vs the Elo "
                       "baseline, and every adopted batch's entry z "
                       "recomputed from the raw probability lists by "
                       "independent plain-arithmetic code"),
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
    out_path = OUT_DIR / f"logreg_round4{OUT_TAG}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
