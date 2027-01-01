#!/usr/bin/env python3
"""D3d locked-test evaluation for the WTA 10% re-run (Phase D,
2026-12-30): the z=-1.282 forward-selection model vs the locked Elo
baseline, ONE SHOT on the frozen locked test (2025 + 2026H1, data
to 2026-05-25, n=3,675).

Same protocol as run_locked_test_wta_rescreen2016_d1d2.py (the 5%
run), except:
- Selection JSON is logreg_round4_wta_d1d2_z10.json (entry z <=
  -1.282); output is locked_test_wta_rescreen2016_z10.json. The 5%
  files are untouched.
- Rows are REBUILT FROM SOURCE (same preamble as the selection
  runner: DB matches to the frozen cutoff, weekly rankings, D1/D2
  builders) instead of loading any cached pickle. The refit gate
  (frozen hyperparameters reproduce the selection validation Brier
  +- 0.0005 and coefficients < 1e-6) verifies the rebuild matches
  the selection run's rows before the test set is touched.
- Adoption line (Au, Dec 30, 2026, two-tier rule, 20% one-sided):
  z <= -0.84. Entry line was -1.282 (10% one-sided).

Writes scripts/backtest/outputs/locked_test_wta_rescreen2016_z10.json.
Does NOT overwrite locked_test_wta_rescreen2016.json. Does not
commit. Does not touch the test set more than once.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from features import WeeklyRankings, parse_score  # noqa: E402
from glicko import compute_glicko_features  # noqa: E402
from logreg import (  # noqa: E402
    Standardizer,
    fit_logreg,
    predict_proba,
    tour_mean_minutes,
)
from metrics import paired_diff, score_outcome  # noqa: E402
from run_logreg_serve import _paired_vs_baseline, _p_winner  # noqa: E402
from run_logreg_wta_rescreen2016_d1d2 import (  # noqa: E402
    COL,
    FROZEN_TEST_CUTOFF,
    build_rows_wta,
    fit_elo_implied_rates_wta,
    rd_median_threshold,
)
from wta_acepace import load_acepace_wta  # noqa: E402
from wta_cpi import load_cpi_wta  # noqa: E402
from wta_load import (  # noqa: E402
    get_wta_connection,
    load_dob_wta,
    load_hand_wta,
    load_ioc_wta,
    load_matches_with_serve_wta,
    load_year_end_rankings_wta,
)
from wta_odds import matched_pinnacle_keys_wta, matched_pinnacle_test_wta  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"
SEL_JSON = OUT_DIR / "logreg_round4_wta_d1d2_z10.json"

SEL = json.loads(SEL_JSON.read_text())["final"]
FINAL_COLS = [COL[n] for n in SEL["adopted_columns"]]
FINAL_NAMES = list(SEL["adopted_columns"])
FROZEN_C = SEL["C"]
FROZEN_L1 = SEL["l1_ratio"]
FROZEN_COEF = SEL["coef"]
FROZEN_VAL_BRIER = SEL["val_brier"]
ADOPTION_Z = -0.84  # Au, Dec 30 2026: 20% one-sided, whole-package
ENTRY_Z = -1.282    # Au, Dec 30 2026: 10% one-sided, single-feature entry


def _fit(train_rows, cols, C, l1_ratio):
    Xtr = np.array([r["x"] for r in train_rows])[:, cols]
    ytr = np.array([r["y"] for r in train_rows])
    scaler = Standardizer().fit(Xtr)
    clf = fit_logreg(scaler.transform(Xtr), ytr, C, l1_ratio)
    return clf, scaler


def _p_winner_list(clf, scaler, rows, cols):
    X = np.array([r["x"] for r in rows])[:, cols]
    p_a = predict_proba(clf, scaler.transform(X))
    return [_p_winner(p, r["y"]) for p, r in zip(p_a, rows)]


def rebuild_rows():
    """Rebuild the WTA rows from source (same preamble as the
    selection runner). No pickle is loaded."""
    conn = get_wta_connection()
    matches = load_matches_with_serve_wta(conn, end_year=2026)
    n_loaded = len(matches)
    matches = [m for m in matches
               if m["tourney_date"] <= FROZEN_TEST_CUTOFF]
    print(f"Matches loaded (to 2026): {n_loaded}; after frozen "
          f"locked-test cutoff {FROZEN_TEST_CUTOFF}: {len(matches)} "
          f"(dropped {n_loaded - len(matches)} post-cutoff matches)")
    weekly = WeeklyRankings.from_csv_glob(
        str(REPO_ROOT / "data" / "raw" / "tennis_wta"
            / "wta_rankings_*.csv"))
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
    print(f"tour mean minutes = {tour_mean_min:.1f}; "
          f"RD threshold = {rd_threshold:.1f}; "
          f"rate fit on {n_snap} snapshots")
    rows, cov = build_rows_wta(matches, dob, tour_mean_min, rankings, ioc,
                               glicko, rd_threshold, rate_coefs,
                               hand=hand, cpi=cpi, acepace=acepace,
                               weekly=weekly)
    return rows


def main():
    rows = rebuild_rows()
    train_rows = [r for r in rows if r["split"] == "train"
                  and r["year"] >= 2016]
    val_rows = [r for r in rows if r["split"] == "validate"]
    test_rows_all = [r for r in rows if r["split"] == "test"]
    print(f"Rows: train_fit_2016_2022={len(train_rows)} "
          f"validate={len(val_rows)} test={len(test_rows_all)}")
    assert len(train_rows) == 16016, len(train_rows)
    assert len(val_rows) == 5089, len(val_rows)
    assert len(test_rows_all) == 3675, len(test_rows_all)
    test25 = [r for r in test_rows_all if r["year"] == 2025]
    test26 = [r for r in test_rows_all if r["year"] == 2026]
    assert (len(test25), len(test26)) == (2427, 1248)
    # (Max test tourney_date is enforced by the build: post-cutoff
    # matches are dropped before the walk, same as the selection
    # runner; rows carry no date field.)

    # --- refit gate: frozen hyperparameters must reproduce the
    # selection validation Brier and coefficients ---
    clf, scaler = _fit(train_rows, FINAL_COLS, FROZEN_C, FROZEN_L1)
    p_win_val = _p_winner_list(clf, scaler, val_rows, FINAL_COLS)
    val_brier = score_outcome(p_win_val)["brier"]
    coef = [float(c) for c in clf.coef_[0]]
    max_coef_diff = max(abs(a - b) for a, b in zip(coef, FROZEN_COEF))
    print(f"Refit gate (C={FROZEN_C}, l1={FROZEN_L1}): val Brier="
          f"{val_brier:.6f} (selection {FROZEN_VAL_BRIER:.6f}, "
          f"diff {abs(val_brier - FROZEN_VAL_BRIER):.2e}), "
          f"max |coef diff|={max_coef_diff:.2e}")
    assert abs(val_brier - FROZEN_VAL_BRIER) < 0.0005, (
        f"refit val Brier {val_brier:.6f} does not reproduce "
        f"selection {FROZEN_VAL_BRIER:.6f}; aborting before the test set")
    assert max_coef_diff < 1e-6, (
        f"refit coefficients differ from selection by {max_coef_diff:.2e}")

    # --- cross-check refit at C=0.01 / l1=0.0 (literal D3c reading) ---
    clf001, scaler001 = _fit(train_rows, FINAL_COLS, 0.01, 0.0)
    p_win_val001 = _p_winner_list(clf001, scaler001, val_rows, FINAL_COLS)
    val_brier001 = score_outcome(p_win_val001)["brier"]
    print(f"Cross-check refit (C=0.01, l1=0.0): val Brier="
          f"{val_brier001:.6f} (vs frozen-hyperparameter "
          f"{val_brier:.6f}, diff {val_brier001 - val_brier:+.6f})")

    # --- B10 walkover keys (secondary filtered evaluation only) ---
    conn = get_wta_connection()
    matches = load_matches_with_serve_wta(conn, end_year=2026)
    wo_keys = {(m["tourney_id"], m["match_num"]) for m in matches
               if parse_score(m.get("score"))[4]}
    wo_test = sum(1 for r in test_rows_all if r["key"] in wo_keys)
    test_rows = [r for r in test_rows_all if r["key"] not in wo_keys]
    print(f"Walkover filter (B10, secondary only): test rows excluded="
          f"{wo_test} of {len(test_rows_all)}")

    # --- primary: ONE-SHOT locked test, unfiltered n=3,675 ---
    base_p_win = [r["p_base_winner"] for r in test_rows_all]
    model_p_win = _p_winner_list(clf, scaler, test_rows_all, FINAL_COLS)
    base = score_outcome(base_p_win)
    model = score_outcome(model_p_win)
    paired = _paired_vs_baseline(model_p_win, base_p_win)
    print(f"TEST 2025-2026H1 (primary, unfiltered): n={len(test_rows_all)}")
    print(f"  baseline Brier={base['brier']:.6f} "
          f"logloss={base['log_loss']:.4f} acc={base['accuracy']:.4f}")
    print(f"  model    Brier={model['brier']:.6f} "
          f"logloss={model['log_loss']:.4f} acc={model['accuracy']:.4f}")
    print(f"  paired vs baseline: D={paired['D']:.6f} "
          f"se={paired['se']:.6f} z={paired['z']:.4f}")
    print(f"  adoption line z <= {ADOPTION_Z}: "
          f"{'ADOPT' if paired['z'] <= ADOPTION_Z else 'NOT ADOPTED'}")
    by_year = {}
    for label, subset in (("2025", test25), ("2026", test26)):
        idx = [i for i, r in enumerate(test_rows_all)
               if r["year"] == int(label)]
        b = score_outcome([base_p_win[i] for i in idx])
        m = score_outcome([model_p_win[i] for i in idx])
        p = _paired_vs_baseline([model_p_win[i] for i in idx],
                                [base_p_win[i] for i in idx])
        by_year[label] = {"n": len(idx), "baseline_brier": b["brier"],
                          "model_brier": m["brier"],
                          "paired": p}
        print(f"  {label}: n={len(idx)} baseline={b['brier']:.6f} "
              f"model={m['brier']:.6f} D={p['D']:.6f} z={p['z']:.4f}")

    # --- secondary: same predictions, walkover-filtered n=3,648 ---
    idx_nf = [i for i, r in enumerate(test_rows_all)
              if r["key"] not in wo_keys]
    base_nf = score_outcome([base_p_win[i] for i in idx_nf])
    model_nf = score_outcome([model_p_win[i] for i in idx_nf])
    paired_nf = _paired_vs_baseline([model_p_win[i] for i in idx_nf],
                                    [base_p_win[i] for i in idx_nf])
    print(f"TEST (secondary, WO-filtered): n={len(idx_nf)} "
          f"baseline={base_nf['brier']:.6f} model={model_nf['brier']:.6f} "
          f"D={paired_nf['D']:.6f} z={paired_nf['z']:.4f}")

    # --- market gap (2025 + 2026H1, closing and opening) ---
    test_pos = {r["key"]: i for i, r in enumerate(test_rows_all)}
    matched_keys, coverage = matched_pinnacle_test_wta(
        [m for m in matches if (m["tourney_id"], m["match_num"]) in test_pos],
        years=(2025, 2026))
    print(f"  market closing coverage: "
          f"2025 {coverage[2025]['n_matched']}/{coverage[2025]['n_scored']} "
          f"({coverage[2025]['coverage']:.1%}), "
          f"2026 {coverage[2026]['n_matched']}/{coverage[2026]['n_scored']} "
          f"({coverage[2026]['coverage']:.1%})")
    market = {"closing": coverage}
    keys = [k for k in matched_keys if k in test_pos]
    if keys:
        p_win_m = [model_p_win[test_pos[k]] for k in keys]
        p_win_b = [base_p_win[test_pos[k]] for k in keys]
        mkt = [matched_keys[k] for k in keys]
        market["model_vs_pinnacle_closing"] = paired_diff(p_win_m, mkt)
        market["baseline_vs_pinnacle_closing"] = paired_diff(p_win_b, mkt)
        print(f"  market closing (n={len(keys)}): model vs Pinnacle "
              f"D={market['model_vs_pinnacle_closing']['D']:.6f}; "
              f"baseline vs Pinnacle "
              f"D={market['baseline_vs_pinnacle_closing']['D']:.6f}")
    opening = matched_pinnacle_keys_wta(matches, (2025, 2026), which="opening")
    idx_both = [i for i, r in enumerate(test_rows_all)
                if r["key"] in opening and r["key"] in matched_keys]
    print(f"  test matches with both opening and closing: {len(idx_both)}")
    if idx_both:
        p_open = [opening[test_rows_all[i]["key"]] for i in idx_both]
        p_close = [matched_keys[test_rows_all[i]["key"]] for i in idx_both]
        p_model = [model_p_win[i] for i in idx_both]
        b_open = sum((1.0 - p) ** 2 for p in p_open) / len(p_open)
        b_close = sum((1.0 - p) ** 2 for p in p_close) / len(p_close)
        b_model = sum((1.0 - p) ** 2 for p in p_model) / len(p_model)
        print(f"  On the {len(idx_both)}-match test intersection:")
        print(f"    Pinnacle opening Brier = {b_open:.6f}")
        print(f"    Pinnacle closing Brier = {b_close:.6f}")
        print(f"    WTA model    Brier     = {b_model:.6f}")
        market["opening_vs_closing_test"] = {
            "n_both": len(idx_both),
            "brier_opening": b_open,
            "brier_closing": b_close,
            "brier_model": b_model,
            "paired_opening_vs_closing": _paired_vs_baseline(p_open, p_close),
            "paired_model_vs_opening": _paired_vs_baseline(p_model, p_open),
            "paired_model_vs_closing": _paired_vs_baseline(p_model, p_close),
        }

    out = {
        "model": ("D3b re-screened WTA logreg, 10% entry rule "
                  "(logreg_round4_wta_d1d2_z10.json final), "
                  f"C={FROZEN_C} l1={FROZEN_L1}, no intercept; "
                  f"entry z <= {ENTRY_Z}, adoption z <= {ADOPTION_Z} "
                  "(Au Dec 30 2026 two-tier rule); rows rebuilt from "
                  "source, no pickle loaded"),
        "adopted_columns": FINAL_NAMES,
        "frozen_val_brier": FROZEN_VAL_BRIER,
        "refit_val_brier": val_brier,
        "refit_max_coef_diff": max_coef_diff,
        "refit_gate": "PASS" if (abs(val_brier - FROZEN_VAL_BRIER) < 0.0005
                                 and max_coef_diff < 1e-6) else "FAIL",
        "cross_check_C001_l1_0_val_brier": val_brier001,
        "walkover_filter_secondary": {
            "excluded_test_rows": wo_test,
            "test_rows_before_filter": len(test_rows_all),
            "test": {"n": len(idx_nf), "baseline": base_nf,
                     "model": model_nf, "paired": paired_nf},
            "note": "Secondary only: same predictions as the primary "
                    "unfiltered evaluation, walkover rows removed.",
        },
        "test": {"n": len(test_rows_all), "n_2025": len(test25),
                 "n_2026": len(test26),
                 "baseline": base, "model": model, "paired": paired,
                 "by_year": by_year,
                 "adoption_line_z": ADOPTION_Z,
                 "adopted": bool(paired["z"] <= ADOPTION_Z)},
        "market": market,
    }
    out_path = OUT_DIR / "locked_test_wta_rescreen2016_z10.json"
    out_path.write_text(json.dumps(out, indent=1))
    print(f"Wrote {out_path} (frozen locked_test_wta.json and the 5% "
          f"locked_test_wta_rescreen2016.json untouched)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
