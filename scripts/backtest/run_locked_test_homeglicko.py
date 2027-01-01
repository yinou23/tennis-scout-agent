#!/usr/bin/env python3
"""Locked test: ATP D1/D2 + home_x_elo + glicko_gate model vs locked
baseline, test 2025-2026. Follow-up to run_z10_homeglicko_select.py.

One-shot protocol (same as run_locked_test_atp_d1d2_z10.py):
- The adopted columns, C, l1_ratio and coefficients are FROZEN from
  logreg_round4_atp_d1d2_z10_homeglicko.json 'final'. Nothing is
  tuned on the test set.
- Rows are rebuilt from source to 2026 (build_rows_d1d2) because
  the selection pickle has no test rows. The two new columns are
  patched into ALL rows (train/validate/test) with the same code
  as the selection run. The rebuilt train/validate rows must match
  the selection run's patched rows bit-identically, or the run
  aborts before touching the test set.
- The runner first REFITS the adopted columns on train (2001-2022)
  with the frozen hyperparameters and asserts it reproduces the
  selection validation Brier (+- 0.0005) and the frozen
  coefficients (max |diff| < 1e-6). That refit is the frozen model;
  the test predictions come from it.
- Test set: main-tour non-team matches, 2025-2026, walk-forward
  features. Scored once, never re-run for tuning.
- PRIMARY evaluation is UNFILTERED (n=5,187 expected). The B10
  walkover-filtered count (n=5,145 expected) is a secondary
  sensitivity from the same single pass.
- Market gap: Pinnacle closing odds from tennis-data 2025.xlsx
  (neighbouring-year pool 2024+2025), aligned by align_matches.
  No 2026 odds file exists, so the market gap is 2025-only. The
  same basis is used for the frozen 20-col (5% model) and the
  earlier 10% model, so the three gaps are directly comparable.
- Head-to-head vs the frozen 20-col and vs the earlier 10% model
  (21 cols) on the test set is reported as a diagnostic.
- Independent verification (Au: "二次核准"): the test Brier and
  the paired D/z vs the Elo baseline are recomputed from the raw
  probability lists by independent plain-arithmetic code.

Writes scripts/backtest/outputs/locked_test_atp_d1d2_z10_homeglicko.json.
The frozen scripts/backtest/outputs/locked_test.json and
locked_test_atp_d1d2_z10.json are NEVER overwritten. Does NOT adopt,
deploy, or commit anything.

Usage (repo root, project venv):
    .venv/bin/python -m scripts.backtest.run_locked_test_homeglicko
"""

import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import get_connection  # noqa: E402
from logreg import (  # noqa: E402
    COL as ORIG_COL,
    Standardizer,
    fit_logreg,
    load_dob,
    load_ioc,
    load_matches_with_serve,
    load_year_end_rankings,
    predict_proba,
    tour_mean_minutes,
)
from metrics import devig, paired_diff, score_outcome  # noqa: E402
from run_logreg_round4_atp_d1d2_z10 import (  # noqa: E402
    COL as COL_D1D2,
    FEATURE_NAMES as FEATURE_NAMES_D1D2,
    WeeklyRankings,
    build_rows_d1d2,
)
from run_logreg_serve import _paired_vs_baseline, _p_winner  # noqa: E402
from run_locked_test import _matched_pinnacle_2025  # noqa: E402
from run_z10_homeglicko_select import (  # noqa: E402
    RD_THRESHOLD,
    _patch_homeglicko,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"
DATA_DIR = Path(__file__).resolve().parent / "data"

SEL = json.loads(
    (OUT_DIR / "logreg_round4_atp_d1d2_z10_homeglicko.json").read_text()
)["final"]
SEL_COLS = [COL_D1D2[n] for n in SEL["adopted_columns"]]
SEL_NAMES = list(SEL["adopted_columns"])
SEL_C = SEL["C"]
SEL_L1 = SEL["l1_ratio"]
SEL_COEF = SEL["coef"]
SEL_VAL_BRIER = SEL["val_brier"]

# Earlier 10% model (21 cols) and frozen 20-col, for head-to-head
# and the market-gap comparison (deliverable 2).
Z10 = json.loads(
    (OUT_DIR / "logreg_round4_atp_d1d2_z10.json").read_text()
)["final"]
Z10_COLS = [COL_D1D2[n] for n in Z10["adopted_columns"]]
Z10_NAMES = list(Z10["adopted_columns"])
Z10_C = Z10["C"]
Z10_L1 = Z10["l1_ratio"]
Z10_COEF = Z10["coef"]
Z10_VAL_BRIER = Z10["val_brier"]

FROZEN20 = json.loads(
    (OUT_DIR / "logreg_round4.json").read_text()
)["final"]
FROZEN20_NAMES = list(FROZEN20["adopted_columns"])
FROZEN20_COEF = FROZEN20["coef"]
FROZEN20_VAL_BRIER = FROZEN20["val_brier"]
FROZEN20_TEST = json.loads(
    (OUT_DIR / "locked_test.json").read_text()
)["test"]
Z10_TEST = json.loads(
    (OUT_DIR / "locked_test_atp_d1d2_z10.json").read_text()
)["test"]

ATP_WEEKLY_GLOB = str(REPO_ROOT.parent / "data" / "tennis_atp"
                      / "atp_rankings_*.csv")
SEL_ROWS_PICKLE = OUT_DIR / "atp_rows_round4_atp_d1d2_z10_homeglicko.pkl"


def _fit_frozen(train_rows, cols, C, l1):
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
    print(f"Matches loaded (to 2026): {len(matches)}; max date {max_date}")
    assert max_date.year == 2026, f"expected matches to 2026, got {max_date}"
    weekly = WeeklyRankings.from_csv_glob(ATP_WEEKLY_GLOB)
    cov_w = weekly.coverage()
    print(f"Weekly rankings: n_rows={cov_w[0]} n_players={cov_w[1]} "
          f"dates {cov_w[2]} -> {cov_w[3]}")
    dob = load_dob(conn)
    rankings = load_year_end_rankings(conn)
    ioc = load_ioc(conn)
    tour_mean_min = tour_mean_minutes(matches)
    print(f"tour mean minutes (train 2001-2022) = {tour_mean_min:.1f}; "
          f"year-end ranking rows = {len(rankings)}")

    # --- Rebuild rows from source to 2026 (the selection pickle has
    # no test rows; this is the only rebuild in this run). ---
    rows, cov = build_rows_d1d2(matches, dob, tour_mean_min, rankings,
                                weekly=weekly)
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "validate"]
    test_rows_all = [r for r in rows if r["split"] == "test"]
    print(f"Rows rebuilt: train={len(train_rows)} "
          f"validate={len(val_rows)} test={len(test_rows_all)}")
    assert len(train_rows) == 59167, len(train_rows)
    assert len(val_rows) == 5464, len(val_rows)
    assert len(test_rows_all) == 5187, (
        f"test rows {len(test_rows_all)} != frozen locked_test 5187")
    test25_all = [r for r in test_rows_all if r["year"] == 2025]
    test26_all = [r for r in test_rows_all if r["year"] == 2026]
    assert len(test25_all) == 2586, len(test25_all)
    assert len(test26_all) == 2601, len(test26_all)
    print("  counts verified: train=59167 val=5464 test=5187 "
          "(2025=2586, 2026=2601)")

    # --- Patch the two new columns into ALL rows (same code as the
    # selection run). ---
    from glicko import compute_glicko_features  # noqa: E402
    glicko = compute_glicko_features(matches)
    print(f"Glicko features computed for {len(glicko)} matches")
    patch_cov = _patch_homeglicko(rows, matches, ioc, glicko, RD_THRESHOLD)
    print(f"Patch coverage (all rows): home nonzero "
          f"{patch_cov['home_nonzero']}/{patch_cov['n']}; gate on "
          f"{patch_cov['gate_on']}/{patch_cov['n']}")

    # --- Verify the rebuilt train/validate rows match the selection
    # run's patched rows bit-identically (validates the rebuild AND
    # the patch; aborts before the test set if it does not). ---
    with open(SEL_ROWS_PICKLE, "rb") as f:
        sel_rows = pickle.load(f)
    sel_by_key = {r["key"]: r for r in sel_rows}
    new_by_key = {r["key"]: r for r in rows}
    shared = sorted(set(sel_by_key) & set(new_by_key))
    print(f"Rebuild check vs selection pickle: shared keys={len(shared)} "
          f"(selection rows={len(sel_rows)})")
    assert len(shared) == len(sel_rows), (
        f"selection rows missing from rebuild: {len(sel_rows) - len(shared)}")
    worst_x = 0.0
    worst_pbase = 0.0
    worst_y = 0
    for key in shared:
        s, n = sel_by_key[key], new_by_key[key]
        for c in range(len(s["x"])):
            d = abs(s["x"][c] - n["x"][c])
            if d > worst_x:
                worst_x = d
        worst_pbase = max(worst_pbase,
                          abs(s["p_base_winner"] - n["p_base_winner"]))
        if s["y"] != n["y"]:
            worst_y += 1
    print(f"  max |x diff| = {worst_x:.3e}; max |p_base_winner diff| = "
          f"{worst_pbase:.3e}; y mismatches = {worst_y}")
    assert worst_x == 0.0, f"rebuilt rows differ from selection rows ({worst_x:.3e})"
    assert worst_pbase == 0.0, "Elo baseline moved vs selection rows"
    assert worst_y == 0, "labels differ vs selection rows"
    print("  rebuild check PASSED: train/validate rows bit-identical "
          "to the selection run")

    # --- Walkover split (B10): secondary sensitivity only. ---
    from features import parse_score  # noqa: E402
    wo_keys = {(m["tourney_id"], m["match_num"]) for m in matches
               if parse_score(m.get("score"))[4]}
    wo_test = sum(1 for r in test_rows_all if r["key"] in wo_keys)
    test_rows = list(test_rows_all)  # PRIMARY: unfiltered
    test_rows_wo = [r for r in test_rows_all if r["key"] not in wo_keys]
    print(f"Walkovers in test: {wo_test} of {len(test_rows_all)} "
          f"(WO-filtered n would be {len(test_rows_wo)})")

    # --- Refit gate: frozen hyperparameters must reproduce the
    # selection validation Brier and coefficients. ---
    clf, scaler = _fit_frozen(train_rows, SEL_COLS, SEL_C, SEL_L1)
    p_win_val = _p_winner_list(clf, scaler, val_rows, SEL_COLS)
    val_brier = score_outcome(p_win_val)["brier"]
    coef = [float(c) for c in clf.coef_[0]]
    max_coef_diff = max(abs(a - b) for a, b in zip(coef, SEL_COEF))
    print(f"Refit check: val Brier={val_brier:.6f} "
          f"(selection frozen {SEL_VAL_BRIER:.6f}), "
          f"max |coef diff|={max_coef_diff:.2e}")
    assert abs(val_brier - SEL_VAL_BRIER) < 0.0005, (
        f"refit val Brier {val_brier:.6f} does not reproduce selection "
        f"frozen {SEL_VAL_BRIER:.6f}; aborting before the test set")
    assert max_coef_diff < 1e-6, (
        f"refit coefficients differ from frozen by {max_coef_diff:.2e}")
    print("  refit gate PASSED")

    # --- Frozen 20-col refit (head-to-head reference). ---
    f20_cols = [COL_D1D2[n] for n in FROZEN20_NAMES]
    clf20, scaler20 = _fit_frozen(train_rows, f20_cols,
                                  FROZEN20["C"], FROZEN20["l1_ratio"])
    p20_val = _p_winner_list(clf20, scaler20, val_rows, f20_cols)
    val20 = score_outcome(p20_val)["brier"]
    coef20 = [float(c) for c in clf20.coef_[0]]
    max_coef20 = max(abs(a - b) for a, b in zip(coef20, FROZEN20_COEF))
    print(f"Frozen 20-col refit check: val Brier={val20:.6f} "
          f"(frozen {FROZEN20_VAL_BRIER:.6f}), "
          f"max |coef diff|={max_coef20:.2e}")
    assert abs(val20 - FROZEN20_VAL_BRIER) < 0.0005
    assert max_coef20 < 1e-6
    print("  frozen 20-col refit gate PASSED")

    # --- Earlier 10% model (21 cols) refit (head-to-head reference). ---
    clf10, scaler10 = _fit_frozen(train_rows, Z10_COLS, Z10_C, Z10_L1)
    p10_val = _p_winner_list(clf10, scaler10, val_rows, Z10_COLS)
    val10 = score_outcome(p10_val)["brier"]
    coef10 = [float(c) for c in clf10.coef_[0]]
    max_coef10 = max(abs(a - b) for a, b in zip(coef10, Z10_COEF))
    print(f"Earlier 10% (21-col) refit check: val Brier={val10:.6f} "
          f"(frozen {Z10_VAL_BRIER:.6f}), "
          f"max |coef diff|={max_coef10:.2e}")
    assert abs(val10 - Z10_VAL_BRIER) < 0.0005
    assert max_coef10 < 1e-6
    print("  earlier 10% refit gate PASSED")

    # --- PRIMARY: new model vs locked baseline on the test set ---
    base_p_win = [r["p_base_winner"] for r in test_rows]
    model_p_win = _p_winner_list(clf, scaler, test_rows, SEL_COLS)
    p20_test = _p_winner_list(clf20, scaler20, test_rows, f20_cols)
    p10_test = _p_winner_list(clf10, scaler10, test_rows, Z10_COLS)
    base = score_outcome(base_p_win)
    model = score_outcome(model_p_win)
    m20 = score_outcome(p20_test)
    m10 = score_outcome(p10_test)
    paired = _paired_vs_baseline(model_p_win, base_p_win)
    paired20 = _paired_vs_baseline(p20_test, base_p_win)
    paired10 = _paired_vs_baseline(p10_test, base_p_win)
    h2h20 = _paired_vs_baseline(model_p_win, p20_test)
    h2h10 = _paired_vs_baseline(model_p_win, p10_test)
    print(f"TEST 2025-2026 (unfiltered): n={len(test_rows)}")
    print(f"  baseline Brier={base['brier']:.4f}")
    print(f"  new model ({len(SEL_NAMES)} cols) Brier={model['brier']:.4f} "
          f"paired vs baseline D={paired['D']:.4f} z={paired['z']:.2f}")
    print(f"  frozen 20-col Brier={m20['brier']:.4f} "
          f"paired vs baseline D={paired20['D']:.4f} z={paired20['z']:.2f}")
    print(f"  earlier 10% (21 cols) Brier={m10['brier']:.4f} "
          f"paired vs baseline D={paired10['D']:.4f} z={paired10['z']:.2f}")
    print(f"  head-to-head new minus frozen-20: D={h2h20['D']:.4f} "
          f"z={h2h20['z']:.2f}")
    print(f"  head-to-head new minus earlier-10%: D={h2h10['D']:.4f} "
          f"z={h2h10['z']:.2f}")
    print(f"  adoption line (whole package, z <= -0.84): "
          f"{'PASS' if paired['z'] <= -0.84 else 'FAIL'} "
          f"(z={paired['z']:.2f})")
    by_year = {}
    for label in ("2025", "2026"):
        idx = [i for i, r in enumerate(test_rows)
               if r["year"] == int(label)]
        b = score_outcome([base_p_win[i] for i in idx])
        m = score_outcome([model_p_win[i] for i in idx])
        p = _paired_vs_baseline([model_p_win[i] for i in idx],
                                [base_p_win[i] for i in idx])
        m20y = score_outcome([p20_test[i] for i in idx])
        p20y = _paired_vs_baseline([p20_test[i] for i in idx],
                                   [base_p_win[i] for i in idx])
        m10y = score_outcome([p10_test[i] for i in idx])
        p10y = _paired_vs_baseline([p10_test[i] for i in idx],
                                   [base_p_win[i] for i in idx])
        by_year[label] = {"n": len(idx), "baseline_brier": b["brier"],
                          "model_brier": m["brier"],
                          "paired": p,
                          "frozen20_brier": m20y["brier"],
                          "frozen20_paired": p20y,
                          "earlier10_brier": m10y["brier"],
                          "earlier10_paired": p10y}
        print(f"  {label}: n={len(idx)} baseline={b['brier']:.4f} "
              f"new={m['brier']:.4f} D={p['D']:.4f} z={p['z']:.2f} "
              f"| frozen20={m20y['brier']:.4f} z={p20y['z']:.2f} "
              f"| earlier10={m10y['brier']:.4f} z={p10y['z']:.2f}")

    # --- Independent verification of the primary test numbers. ---
    ind_brier = _brier_independent(model_p_win)
    ind_paired = _paired_independent(model_p_win, base_p_win)
    ind_h2h20 = _paired_independent(model_p_win, p20_test)
    ind_h2h10 = _paired_independent(model_p_win, p10_test)
    print(f"Independent cross-check: selection-path Brier="
          f"{model['brier']:.16f}; independent Brier={ind_brier:.16f}; "
          f"|diff|={abs(model['brier'] - ind_brier):.3e}")
    assert abs(model["brier"] - ind_brier) < 1e-9
    assert abs(ind_paired["D"] - paired["D"]) < 1e-12
    assert abs(ind_paired["z"] - paired["z"]) < 1e-9
    assert abs(ind_h2h20["D"] - h2h20["D"]) < 1e-12
    assert abs(ind_h2h20["z"] - h2h20["z"]) < 1e-9
    assert abs(ind_h2h10["D"] - h2h10["D"]) < 1e-12
    assert abs(ind_h2h10["z"] - h2h10["z"]) < 1e-9
    print("  independent test Brier + paired D/z agree: OK")

    # --- Secondary sensitivity: WO-filtered test set (same pass). ---
    wo = {}
    if len(test_rows_wo) != len(test_rows):
        idx_wo = [i for i, r in enumerate(test_rows)
                  if r["key"] not in wo_keys]
        b_wo = score_outcome([base_p_win[i] for i in idx_wo])
        m_wo = score_outcome([model_p_win[i] for i in idx_wo])
        p_wo = _paired_vs_baseline([model_p_win[i] for i in idx_wo],
                                   [base_p_win[i] for i in idx_wo])
        wo = {"n": len(idx_wo), "excluded_walkovers": wo_test,
              "baseline_brier": b_wo["brier"], "model_brier": m_wo["brier"],
              "paired": p_wo,
              "note": "secondary sensitivity only; primary is unfiltered"}
        print(f"  WO-filtered (secondary): n={len(idx_wo)} "
              f"baseline={b_wo['brier']:.4f} new={m_wo['brier']:.4f} "
              f"D={p_wo['D']:.4f} z={p_wo['z']:.2f}")

    # --- Market gap (2025 only; no 2026 odds file). Same basis for
    # all three models, so the gaps are directly comparable. ---
    matched_keys, n2025_scored, unmatched_reasons = _matched_pinnacle_2025(
        matches)
    test_pos = {r["key"]: i for i, r in enumerate(test_rows)}
    keys = [k for k in matched_keys if k in test_pos]
    market = {"n_scored_2025": n2025_scored,
              "n_matched": len(keys),
              "coverage": len(keys) / n2025_scored if n2025_scored else 0.0,
              "unmatched_reasons": unmatched_reasons}
    if keys:
        p_win_m = [model_p_win[test_pos[k]] for k in keys]
        p_win_b = [base_p_win[test_pos[k]] for k in keys]
        p_win_20 = [p20_test[test_pos[k]] for k in keys]
        p_win_10 = [p10_test[test_pos[k]] for k in keys]
        mkt = [matched_keys[k] for k in keys]
        market["model_vs_pinnacle"] = paired_diff(p_win_m, mkt)
        market["baseline_vs_pinnacle"] = paired_diff(p_win_b, mkt)
        market["frozen20_vs_pinnacle"] = paired_diff(p_win_20, mkt)
        market["earlier10_vs_pinnacle"] = paired_diff(p_win_10, mkt)
        print(f"  market (2025): matched {len(keys)}/{n2025_scored} "
              f"({market['coverage']:.1%}); new vs Pinnacle "
              f"D={market['model_vs_pinnacle']['D']:.4f}; baseline vs "
              f"Pinnacle D={market['baseline_vs_pinnacle']['D']:.4f}; "
              f"frozen20 vs Pinnacle "
              f"D={market['frozen20_vs_pinnacle']['D']:.4f}; earlier10 "
              f"vs Pinnacle "
              f"D={market['earlier10_vs_pinnacle']['D']:.4f}")
    else:
        print("  market (2025): no matched Pinnacle rows")

    out = {
        "model": ("ATP D1/D2 + home_x_elo + glicko_gate model "
                  "(logreg_round4_atp_d1d2_z10_homeglicko.json final), "
                  "C=0.01 l1=0.0, no intercept"),
        "adopted_columns": SEL_NAMES,
        "frozen_val_brier": SEL_VAL_BRIER,
        "refit_val_brier": val_brier,
        "refit_max_coef_diff": max_coef_diff,
        "frozen20_refit": {"val_brier": val20,
                           "frozen_val_brier": FROZEN20_VAL_BRIER,
                           "max_coef_diff": max_coef20},
        "earlier10_refit": {"val_brier": val10,
                            "frozen_val_brier": Z10_VAL_BRIER,
                            "max_coef_diff": max_coef10},
        "rebuild_check_vs_selection_pickle": {
            "shared_rows": len(shared),
            "max_abs_diff_x": worst_x,
            "max_abs_diff_p_base_winner": worst_pbase,
            "y_mismatches": worst_y,
        },
        "walkover_filter": {
            "excluded_test_rows": wo_test,
            "test_rows_before_filter": len(test_rows_all),
            "note": "Walkovers excluded ONLY in the secondary "
                    "sensitivity below; the primary evaluation is "
                    "unfiltered, matching frozen locked_test.json.",
        },
        "test": {"n": len(test_rows), "n_2025": len(test25_all),
                 "n_2026": len(test26_all),
                 "baseline": base, "model": model, "paired": paired,
                 "by_year": by_year,
                 "frozen20_same_rows": {
                     "model": m20, "paired": paired20},
                 "earlier10_same_rows": {
                     "model": m10, "paired": paired10},
                 "head_to_head_new_minus_frozen20": h2h20,
                 "head_to_head_new_minus_earlier10": h2h10,
                 "adoption_line_z_le_minus_0.84":
                     bool(paired["z"] <= -0.84),
                 "independent_verification": {
                     "independent_brier": ind_brier,
                     "independent_paired_vs_baseline": ind_paired,
                     "independent_head_to_head_vs_frozen20": ind_h2h20,
                     "independent_head_to_head_vs_earlier10": ind_h2h10,
                 },
                 "wo_filtered_secondary": wo},
        "market_2025": market,
        "coverage": cov,
        "patch_coverage": patch_cov,
        "frozen20_locked_test_reference": {
            "test_n": FROZEN20_TEST["n"],
            "model_brier": FROZEN20_TEST["model"]["brier"],
            "paired": FROZEN20_TEST["paired"],
            "note": "from frozen locked_test.json (unfiltered)",
        },
        "earlier10_locked_test_reference": {
            "test_n": Z10_TEST["n"],
            "model_brier": Z10_TEST["model"]["brier"],
            "paired": Z10_TEST["paired"],
            "note": "from locked_test_atp_d1d2_z10.json (unfiltered); "
                    "the earlier-10 numbers above are recomputed on "
                    "the same rebuilt rows in this run",
        },
    }
    (OUT_DIR / "locked_test_atp_d1d2_z10_homeglicko.json").write_text(
        json.dumps(out, indent=1))
    print("wrote scripts/backtest/outputs/"
          "locked_test_atp_d1d2_z10_homeglicko.json "
          "(frozen locked_test.json and locked_test_atp_d1d2_z10.json "
          "untouched)")


if __name__ == "__main__":
    main()
