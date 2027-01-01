#!/usr/bin/env python3
"""D3d locked-test evaluation (Phase D, 2026-12-30): the D3b
re-screened WTA model vs the locked Elo baseline, ONE SHOT on the
frozen locked test (2025 + 2026H1, data to 2026-05-25, n=3,675).

Protocol (same as run_locked_test_wta.py, adapted for the re-screen):
- The chosen columns, C and l1_ratio are FROZEN from
  logreg_round4_wta_d1d2.json 'final' (the -1.645 entry-rule run).
  Nothing is tuned on the test set.
- The runner first REFITS the chosen columns on train (2016-2022)
  with the frozen hyperparameters and asserts it reproduces the
  selection validation Brier (+- 0.0005) and the frozen
  coefficients (< 1e-6). That refit is the frozen model; the test
  predictions come from it. If the refit does not reproduce, the
  run aborts before touching the test set.
- A second refit at C=0.01 / l1_ratio=0.0 is reported as a
  cross-check (the literal D3c reading, which assumed the grid
  pick would be C=0.01 as in the 13-col; the selection's actual
  grid pick is frozen instead, exactly as the 13-col protocol
  froze ITS grid pick). The locked-test model uses the frozen
  grid-pick hyperparameters.
- Test set: WTA main-tour non-team matches, 2025 + 2026H1, from
  the cached rows built by the D3b runner. Scored once, never
  re-run for tuning. NO candidate re-checks on the test set.
- Adoption line (Au, Dec 30, 2026, two-tier rule, 20% one-sided):
  z <= -0.84. Entry line was -1.645 (5% one-sided).
- Market gap: Pinnacle closing AND opening odds from
  Valuebetennis 2025 + 2026 files, as in run_locked_test_wta.py.
- B10 secondary: the same predictions scored on the
  walkover-filtered test set (n=3,648) are reported alongside the
  primary unfiltered n=3,675 result, for comparability with the
  frozen 13-col record (which is unfiltered).

Writes scripts/backtest/outputs/locked_test_wta_rescreen2016.json.
Does NOT overwrite locked_test_wta.json. Does not commit.
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from logreg import Standardizer, fit_logreg, predict_proba  # noqa: E402
from features import parse_score  # noqa: E402
from metrics import paired_diff, score_outcome  # noqa: E402
from run_logreg_serve import _paired_vs_baseline, _p_winner  # noqa: E402
from run_logreg_wta_rescreen2016_d1d2 import COL, FEATURE_NAMES  # noqa: E402
from wta_load import get_wta_connection, load_matches_with_serve_wta  # noqa: E402
from wta_odds import matched_pinnacle_keys_wta, matched_pinnacle_test_wta  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"
ROWS_CACHE = OUT_DIR / "wta_rows_d1d2.pkl"
SEL_JSON = OUT_DIR / "logreg_round4_wta_d1d2.json"

SEL = json.loads(SEL_JSON.read_text())["final"]
FINAL_COLS = [COL[n] for n in SEL["adopted_columns"]]
FINAL_NAMES = list(SEL["adopted_columns"])
FROZEN_C = SEL["C"]
FROZEN_L1 = SEL["l1_ratio"]
FROZEN_COEF = SEL["coef"]
FROZEN_VAL_BRIER = SEL["val_brier"]
ADOPTION_Z = -0.84  # Au, Dec 30 2026: 20% one-sided, whole-package
ENTRY_Z = -1.645    # Au, Dec 30 2026: 5% one-sided, single-feature entry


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


def main():
    rows = pickle.load(open(ROWS_CACHE, "rb"))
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
        "model": ("D3b re-screened WTA logreg "
                  "(logreg_round4_wta_d1d2.json final), "
                  f"C={FROZEN_C} l1={FROZEN_L1}, no intercept; "
                  f"entry z <= {ENTRY_Z}, adoption z <= {ADOPTION_Z} "
                  "(Au Dec 30 2026 two-tier rule)"),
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
    out_path = OUT_DIR / "locked_test_wta_rescreen2016.json"
    out_path.write_text(json.dumps(out, indent=1))
    print(f"Wrote {out_path} (frozen locked_test_wta.json untouched)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
