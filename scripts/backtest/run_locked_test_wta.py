#!/usr/bin/env python3
"""Locked test (WTA): frozen 13-column model vs locked baseline,
test 2025 + 2026H1. Mirror of run_locked_test.py +
run_candidate_recheck_home_glicko.py.

One-shot protocol (same as ATP, agreed 2026-11-19):
- The 13 columns, C=0.01, l1_ratio=0.0 and coefficients are FROZEN
  from logreg_round4_wta.json 'final' (validation Brier 0.2155,
  paired vs baseline D=-0.0025, z=-2.53). Nothing is tuned on the
  test set.
- The runner first REFITS the 13 columns on train (2001-2022) with
  the frozen hyperparameters and asserts it reproduces the
  validation Brier (0.2155 +- 0.0005) and the frozen coefficients.
  That refit is the frozen model; the test predictions come from
  it. If the refit does not reproduce, the run aborts before
  touching the test set.
- Test set: WTA main-tour non-team matches, 2025 + 2026H1
  (data ends 2026-05-25), from the cached rows built by
  run_logreg_wta.py. Scored once, never re-run for tuning.
- Market gap: Pinnacle closing AND opening odds from
  Valuebetennis 2025 + 2026 files (neighbouring-year pools),
  aligned by align_matches. Unlike ATP (2025-only, no 2026 file),
  the WTA test market gap covers both years.
- Near-line candidate re-checks (protocol: adopt only if paired z
  vs the 13-col model on the test set is <= -2.0): ret_self,
  event_games, serve_joint (point-serve 6 cols), home_x_elo.
  glicko_gate is already IN the final set, so it is not re-checked
  (same as the validation re-checks). Each is fit on TRAIN with
  the 13 cols + candidate (frozen hyperparameters), then scored on
  TEST. ret_self also gets the subgroup analysis (matches where
  the flag fires).

Writes scripts/backtest/outputs/locked_test_wta_wo_filtered.json (git-ignored).

B10 (2026-12-30): walkovers are excluded from the TEST evaluation
only; the validation refit gate stays unfiltered so it still
reproduces the frozen validation Brier. The walkover flag is
scripts/backtest/features.py parse_score (W/O / Walkover / bare
"RET" / empty = no games played). WTA 2023-2024: the flag fires
on 41 matches (40 explicit "W/O" plus 1 bare-"RET" no-games
score). The frozen locked_test_wta.json is NEVER overwritten;
the WO-filtered re-measurement goes to the new file
locked_test_wta_wo_filtered.json. Mid-match RET stays in.
Does not commit, does not push, does not touch ATP files, web/,
or api.py.

Usage (repo root, project venv):
    .venv/bin/python -m scripts.backtest.run_locked_test_wta
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from logreg import (  # noqa: E402
    COL,
    FEATURE_NAMES,
    Standardizer,
    fit_logreg,
    predict_proba,
)
from features import parse_score  # noqa: E402  (B10: walkover flag)
from metrics import paired_diff, score_outcome  # noqa: E402
from run_logreg_serve import _paired_vs_baseline, _p_winner  # noqa: E402
from wta_load import get_wta_connection, load_matches_with_serve_wta  # noqa: E402
from wta_odds import matched_pinnacle_keys_wta, matched_pinnacle_test_wta  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"
ROWS_CACHE = OUT_DIR / "wta_rows.pkl"

FROZEN = json.loads(
    (OUT_DIR / "logreg_round4_wta.json").read_text()
)["final"]
FINAL_COLS = [COL[n] for n in FROZEN["adopted_columns"]]
FINAL_NAMES = list(FROZEN["adopted_columns"])
FROZEN_C = FROZEN["C"]
FROZEN_L1 = FROZEN["l1_ratio"]
FROZEN_COEF = FROZEN["coef"]
FROZEN_VAL_BRIER = FROZEN["val_brier"]


def _fit_frozen(train_rows, cols):
    """Fit the frozen hyperparameters on train. Returns (clf, scaler)."""
    Xtr = np.array([r["x"] for r in train_rows])[:, cols]
    ytr = np.array([r["y"] for r in train_rows])
    scaler = Standardizer().fit(Xtr)
    clf = fit_logreg(scaler.transform(Xtr), ytr, FROZEN_C, FROZEN_L1)
    return clf, scaler


def _p_winner_list(clf, scaler, rows, cols):
    X = np.array([r["x"] for r in rows])[:, cols]
    p_a = predict_proba(clf, scaler.transform(X))
    return [_p_winner(p, r["y"]) for p, r in zip(p_a, rows)]


def _subgroup(p_var, p_base, mask):
    """Paired Brier diff (variant minus base) on the masked subset."""
    idx = [i for i, m in enumerate(mask) if m]
    if len(idx) < 2:
        return {"n": len(idx), "D": None, "se": None, "z": None}
    d = paired_diff([p_var[i] for i in idx], [p_base[i] for i in idx])
    return {"n": len(idx), "D": d["D"], "se": d["se"], "z": d["z"]}


def main():
    rows = pickle.load(open(ROWS_CACHE, "rb"))
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "validate"]
    # B10: exclude walkovers (0 points played) from the TEST
    # evaluation. Matches are loaded here (early) so the filter
    # can be built before scoring; the validation refit gate
    # below stays unfiltered. Mid-match RET stays in.
    conn = get_wta_connection()
    matches = load_matches_with_serve_wta(conn, end_year=2026)
    wo_keys = {(m["tourney_id"], m["match_num"]) for m in matches
               if parse_score(m.get("score"))[4]}
    wo_validate = sum(
        1 for m in matches
        if m["tourney_date"].year in (2023, 2024)
        and (m["tourney_id"], m["match_num"]) in wo_keys)
    test_rows_all = [r for r in rows if r["split"] == "test"]
    wo_test = sum(1 for r in test_rows_all if r["key"] in wo_keys)
    test_rows = [r for r in test_rows_all if r["key"] not in wo_keys]
    print(f"Walkover filter (B10): validation window 2023-2024 "
          f"walkovers={wo_validate}; test rows excluded={wo_test} "
          f"of {len(test_rows_all)}")
    test25 = [r for r in test_rows if r["year"] == 2025]
    test26 = [r for r in test_rows if r["year"] == 2026]
    print(f"Rows: train={len(train_rows)} validate={len(val_rows)} "
          f"test={len(test_rows)} (2025={len(test25)}, 2026={len(test26)})")
    assert test_rows, "no test rows: is wta_rows.pkl from run_logreg_wta?"

    # --- sanity: refit must reproduce the frozen validation result ---
    clf, scaler = _fit_frozen(train_rows, FINAL_COLS)
    p_win_val = _p_winner_list(clf, scaler, val_rows, FINAL_COLS)
    val_brier = score_outcome(p_win_val)["brier"]
    coef = [float(c) for c in clf.coef_[0]]
    max_coef_diff = max(abs(a - b) for a, b in zip(coef, FROZEN_COEF))
    print(f"Refit check: val Brier={val_brier:.4f} "
          f"(frozen {FROZEN_VAL_BRIER:.4f}), "
          f"max |coef diff|={max_coef_diff:.2e}")
    assert abs(val_brier - FROZEN_VAL_BRIER) < 0.0005, (
        f"refit val Brier {val_brier:.4f} does not reproduce "
        f"frozen {FROZEN_VAL_BRIER:.4f}; aborting before the test set")
    assert max_coef_diff < 1e-6, (
        f"refit coefficients differ from frozen by {max_coef_diff:.2e}")

    # --- primary: frozen 13-col vs locked baseline on the test set ---
    base_p_win = [r["p_base_winner"] for r in test_rows]
    model_p_win = _p_winner_list(clf, scaler, test_rows, FINAL_COLS)
    base = score_outcome(base_p_win)
    model = score_outcome(model_p_win)
    paired = _paired_vs_baseline(model_p_win, base_p_win)
    print(f"TEST 2025-2026H1: n={len(test_rows)}")
    print(f"  baseline Brier={base['brier']:.4f} "
          f"logloss={base['log_loss']:.4f} acc={base['accuracy']:.4f}")
    print(f"  13-col    Brier={model['brier']:.4f} "
          f"logloss={model['log_loss']:.4f} acc={model['accuracy']:.4f}")
    print(f"  paired vs baseline: D={paired['D']:.4f} "
          f"se={paired['se']:.4f} z={paired['z']:.2f}")
    by_year = {}
    for label, subset in (("2025", test25), ("2026", test26)):
        idx = [i for i, r in enumerate(test_rows) if r["year"] == int(label)]
        b = score_outcome([base_p_win[i] for i in idx])
        m = score_outcome([model_p_win[i] for i in idx])
        p = _paired_vs_baseline([model_p_win[i] for i in idx],
                                [base_p_win[i] for i in idx])
        by_year[label] = {"n": len(idx), "baseline_brier": b["brier"],
                          "model_brier": m["brier"],
                          "paired": p}
        print(f"  {label}: n={len(idx)} baseline={b['brier']:.4f} "
              f"model={m['brier']:.4f} D={p['D']:.4f} z={p['z']:.2f}")

    # --- market gap (2025 + 2026H1, closing and opening) ---
    # matches were already loaded above for the B10 walkover filter.
    # Restrict to scored matches (main-tour non-team) for coverage:
    # the row cache keys are the scored test matches.
    test_pos = {r["key"]: i for i, r in enumerate(test_rows)}
    matched_keys, coverage = matched_pinnacle_test_wta(
        [m for m in matches if (m["tourney_id"], m["match_num"]) in test_pos],
        years=(2025, 2026))
    print(f"  market closing coverage: "
          f"2025 {coverage[2025]['n_matched']}/{coverage[2025]['n_scored']} "
          f"({coverage[2025]['coverage']:.1%}), "
          f"2026 {coverage[2026]['n_matched']}/{coverage[2026]['n_scored']} "
          f"({coverage[2026]['coverage']:.1%})")
    print(f"  unmatched reasons 2025: {coverage[2025]['unmatched_reasons']}")
    print(f"  unmatched reasons 2026: {coverage[2026]['unmatched_reasons']}")
    market = {"closing": coverage}
    keys = [k for k in matched_keys if k in test_pos]
    if keys:
        p_win_m = [model_p_win[test_pos[k]] for k in keys]
        p_win_b = [base_p_win[test_pos[k]] for k in keys]
        mkt = [matched_keys[k] for k in keys]
        market["model_vs_pinnacle_closing"] = paired_diff(p_win_m, mkt)
        market["baseline_vs_pinnacle_closing"] = paired_diff(p_win_b, mkt)
        print(f"  market closing (n={len(keys)}): model vs Pinnacle "
              f"D={market['model_vs_pinnacle_closing']['D']:.4f}; "
              f"baseline vs Pinnacle "
              f"D={market['baseline_vs_pinnacle_closing']['D']:.4f}")
    # Opening vs closing on the test intersection.
    opening = matched_pinnacle_keys_wta(matches, (2025, 2026), which="opening")
    idx_both = [i for i, r in enumerate(test_rows)
                if r["key"] in opening and r["key"] in matched_keys]
    print(f"  test matches with both opening and closing: {len(idx_both)}")
    if idx_both:
        p_open = [opening[test_rows[i]["key"]] for i in idx_both]
        p_close = [matched_keys[test_rows[i]["key"]] for i in idx_both]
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

    # --- near-line candidate re-checks (fit on train, score on test) ---
    # glicko_gate is already in the final set: no re-check.
    candidates = {
        "ret_self": [COL["ret_self_diff"]],
        "event_games": [COL["event_games_diff"]],
        "serve_joint": [COL["first_win_diff"], COL["second_win_diff"],
                        COL["ace_rate_diff"], COL["df_rate_diff"],
                        COL["bp_conv_diff"], COL["bp_save_diff"]],
        "home_x_elo": [COL["home_x_elo"]],
    }
    cand_results = {}
    masks = {
        "ret_self": [r["x"][COL["ret_self_diff"]] != 0.0 for r in test_rows],
        "ret_opp": [r["x"][COL["ret_opp_diff"]] != 0.0 for r in test_rows],
    }
    for label, extra in candidates.items():
        cols = FINAL_COLS + extra
        c_clf, c_scaler = _fit_frozen(train_rows, cols)
        c_p_win = _p_winner_list(c_clf, c_scaler, test_rows, cols)
        c_score = score_outcome(c_p_win)
        c_paired = _paired_vs_baseline(c_p_win, model_p_win)
        entry = {
            "cols": [FEATURE_NAMES[c] for c in extra],
            "test_brier": c_score["brier"],
            "paired_vs_13col": c_paired,
            "adopt": bool(c_paired["z"] <= -2.0),
        }
        if label == "ret_self":
            entry["subgroups"] = {
                "ret_self": _subgroup(c_p_win, model_p_win, masks["ret_self"]),
                "ret_any": _subgroup(
                    c_p_win, model_p_win,
                    [a or b for a, b in zip(masks["ret_self"], masks["ret_opp"])]),
            }
            print(f"  candidate {label}: test Brier={c_score['brier']:.4f} "
                  f"vs 13-col D={c_paired['D']:.4f} z={c_paired['z']:.2f} "
                  f"-> {'ADOPT' if c_paired['z'] <= -2.0 else 'DROP'}; "
                  f"subgroup ret_self n={entry['subgroups']['ret_self']['n']} "
                  f"D={entry['subgroups']['ret_self']['D']} "
                  f"z={entry['subgroups']['ret_self']['z']}")
        else:
            print(f"  candidate {label}: test Brier={c_score['brier']:.4f} "
                  f"vs 13-col D={c_paired['D']:.4f} z={c_paired['z']:.2f} "
                  f"-> {'ADOPT' if c_paired['z'] <= -2.0 else 'DROP'}")
        cand_results[label] = entry

    out = {
        "model": "frozen 13-col logreg (logreg_round4_wta.json final), "
                 "C=0.01 l1=0.0, no intercept",
        "frozen_val_brier": FROZEN_VAL_BRIER,
        "refit_val_brier": val_brier,
        "refit_max_coef_diff": max_coef_diff,
        # B10: WO-filtered re-measurement. The frozen
        # locked_test_wta.json is NOT overwritten; this file is
        # the new, separate record of the filtered evaluation.
        "walkover_filter": {
            "excluded_test_rows": wo_test,
            "test_rows_before_filter": len(test_rows_all),
            "walkovers_validation_window_2023_2024": wo_validate,
            "note": "Walkovers (parse_score walkover flag: W/O / "
                    "Walkover / bare RET / empty score) excluded "
                    "from the TEST evaluation only; validation "
                    "refit gate unfiltered; mid-match RET stays in.",
        },
        "test": {"n": len(test_rows), "n_2025": len(test25),
                 "n_2026": len(test26),
                 "baseline": base, "model": model, "paired": paired,
                 "by_year": by_year},
        "market": market,
        "candidates": cand_results,
    }
    (OUT_DIR / "locked_test_wta_wo_filtered.json").write_text(json.dumps(out, indent=1))
    print("wrote scripts/backtest/outputs/locked_test_wta_wo_filtered.json "
          "(frozen locked_test_wta.json untouched)")


if __name__ == "__main__":
    main()
