#!/usr/bin/env python3
"""WTA full-2026 SUPPLEMENTARY evaluation (Phase D, 2026-12-30):
the selected 20-col (10%) model -- and, secondarily, the 14-col
(5%) model -- scored on the EXPANDED locked test (2025 + FULL
2026, to 2026-11-16), i.e. the frozen test (n=3,675) PLUS the
2026H2 matches the Dec 27 TML merge added after the freeze.

SUPPLEMENTARY ONLY. The adoption decision rests on the frozen
locked test (2025 + 2026H1, n=3,675, locked_test_wta_rescreen2016_
z10.json), which this script does NOT touch, does NOT modify, and
does NOT re-evaluate. No selection is re-run; no default changes;
no commit.

Protocol (mirrors run_locked_test_wta_rescreen2016_d1d2_z10.py):
- Rows are REBUILT FROM SOURCE with the same round-4 D1/D2
  builders, but WITHOUT the FROZEN_TEST_CUTOFF filter (all matches
  to 2026-11-16 walk). The preamble (tour mean minutes, RD
  threshold, Elo-implied rates) is train-only (<=2022), so it is
  identical to the frozen run; the walk is causal, so pre-cutoff
  rows must be BIT-IDENTICAL to the frozen pickle. That is checked
  first (max |x diff| = 0.0 over all 65 columns and
  p_base_winner, on every shared row key) and the script aborts
  before scoring if it is not.
- Refit gates (mandatory): each model refit on train 2016-2022
  with its frozen C/l1_ratio must reproduce its selection
  validation Brier (+- 0.0005) and coefficients (< 1e-6).
- Primary: expanded test, unfiltered, vs Elo baseline: Brier,
  paired D/SE/z, by-year split (2025, 2026H1, 2026H2). Adoption
  line (Au, Dec 30 2026, two-tier rule, 20% one-sided): z <= -0.84.
- Secondary: walkover-filtered evaluation; market gap vs Pinnacle
  closing on the expanded test; the 14-col model on the same
  expanded test.
- Raw probability lists (base, 20-col, 14-col) for the expanded
  test are saved in the output JSON so Brier and paired D/z can be
  re-derived independently (see verify_full2026_supplementary.py).

Data caveat (checked 2026-12-30): the Sackmann weekly ranking
files end 2026-06-08, so for 2026H2 matches the D2 weekly
features use the latest ranking strictly before the match date,
which is at most the 2026-06-08 ranking -- up to ~5 months stale
by November. The 20-col and 14-col models both use the weekly
columns, so both H2 evaluations carry this staleness. It is
reported in the output (weekly nonzero share on H2 rows).

Writes scripts/backtest/outputs/locked_test_wta_full2026_supplementary.json.
Does NOT overwrite any frozen file.
"""

import datetime as _dt
import json
import pickle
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
from wta_odds import matched_pinnacle_test_wta  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"
SEL20_JSON = OUT_DIR / "logreg_round4_wta_d1d2_z10.json"
SEL14_JSON = OUT_DIR / "logreg_round4_wta_d1d2_z1645.json"
FROZEN_PICKLE = OUT_DIR / "wta_rows_rescreen2016_d1d2.pkl"

ADOPTION_Z = -0.84  # Au, Dec 30 2026: 20% one-sided, whole-package


def _load_sel(path):
    sel = json.loads(Path(path).read_text())["final"]
    return {
        "names": list(sel["adopted_columns"]),
        "cols": [COL[n] for n in sel["adopted_columns"]],
        "C": sel["C"],
        "l1": sel["l1_ratio"],
        "coef": sel["coef"],
        "val_brier": sel["val_brier"],
    }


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


def _refit_gate(label, sel, train_rows, val_rows):
    clf, scaler = _fit(train_rows, sel["cols"], sel["C"], sel["l1"])
    p_win_val = _p_winner_list(clf, scaler, val_rows, sel["cols"])
    val_brier = score_outcome(p_win_val)["brier"]
    coef = [float(c) for c in clf.coef_[0]]
    max_coef_diff = max(abs(a - b) for a, b in zip(coef, sel["coef"]))
    print(f"Refit gate {label} (C={sel['C']}, l1={sel['l1']}): val "
          f"Brier={val_brier:.6f} (selection {sel['val_brier']:.6f}, "
          f"diff {abs(val_brier - sel['val_brier']):.2e}), "
          f"max |coef diff|={max_coef_diff:.2e}", flush=True)
    assert abs(val_brier - sel["val_brier"]) < 0.0005, (
        f"{label} refit val Brier {val_brier:.6f} does not reproduce "
        f"selection {sel['val_brier']:.6f}")
    assert max_coef_diff < 1e-6, (
        f"{label} refit coefficients differ by {max_coef_diff:.2e}")
    return clf, scaler


def main():
    sel20 = _load_sel(SEL20_JSON)
    sel14 = _load_sel(SEL14_JSON)
    print(f"20-col model: {len(sel20['names'])} cols, "
          f"selection val Brier={sel20['val_brier']:.6f}", flush=True)
    print(f"14-col model: {len(sel14['names'])} cols, "
          f"selection val Brier={sel14['val_brier']:.6f}", flush=True)

    # --- rebuild rows from source, NO frozen cutoff ---
    conn = get_wta_connection()
    matches = load_matches_with_serve_wta(conn, end_year=2026)
    n_loaded = len(matches)
    print(f"Matches loaded (to 2026, NO cutoff filter): {n_loaded}; "
          f"max tourney_date={max(m['tourney_date'] for m in matches)}",
          flush=True)
    weekly = WeeklyRankings.from_csv_glob(
        str(REPO_ROOT / "data" / "raw" / "tennis_wta"
            / "wta_rankings_*.csv"))
    print(f"Weekly rankings: {weekly.coverage()} "
          f"(files end {weekly.coverage()[3]}: H2 weekly features use "
          f"the latest ranking strictly before each match date, "
          f"up to ~5 months stale by November)", flush=True)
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
    rows, cov = build_rows_wta(matches, dob, tour_mean_min, rankings, ioc,
                               glicko, rd_threshold, rate_coefs,
                               hand=hand, cpi=cpi, acepace=acepace,
                               weekly=weekly)
    train_rows = [r for r in rows if r["split"] == "train"
                  and r["year"] >= 2016]
    val_rows = [r for r in rows if r["split"] == "validate"]
    test_rows_all = [r for r in rows if r["split"] == "test"]
    print(f"Rows: train_fit_2016_2022={len(train_rows)} "
          f"validate={len(val_rows)} test_expanded={len(test_rows_all)}",
          flush=True)
    assert len(train_rows) == 16016, len(train_rows)
    assert len(val_rows) == 5089, len(val_rows)

    # --- bit-identity check vs the frozen pickle ---
    old_rows = pickle.load(open(FROZEN_PICKLE, "rb"))
    old_by_key = {r["key"]: r for r in old_rows}
    new_by_key = {r["key"]: r for r in rows}
    shared = sorted(set(old_by_key) & set(new_by_key))
    dropped = sorted(set(old_by_key) - set(new_by_key))
    added = sorted(set(new_by_key) - set(old_by_key))
    print(f"Identity check vs frozen pickle: frozen rows={len(old_rows)}, "
          f"rebuilt rows={len(rows)}, shared={len(shared)}, "
          f"dropped={len(dropped)}, added (new H2 test rows)={len(added)}",
          flush=True)
    assert not dropped, f"frozen rows missing from rebuild: {dropped[:5]}"
    assert len(added) > 0, "no new H2 rows built; cutoff still applied?"
    max_diff = 0.0
    max_pbase_diff = 0.0
    for key in shared:
        o, n = old_by_key[key], new_by_key[key]
        assert len(o["x"]) == 65 and len(n["x"]) == 65, key
        for c in range(65):
            d = abs(o["x"][c] - n["x"][c])
            if d > max_diff:
                max_diff = d
        max_pbase_diff = max(max_pbase_diff,
                             abs(o["p_base_winner"] - n["p_base_winner"]))
    print(f"  shared rows: max |x diff| over 65 cols = {max_diff:.3e}; "
          f"max |p_base_winner diff| = {max_pbase_diff:.3e}", flush=True)
    assert max_diff == 0.0, (
        f"frozen rows MOVED in rebuild (max |diff| {max_diff:.3e})")
    assert max_pbase_diff == 0.0, (
        f"Elo baseline moved in rebuild ({max_pbase_diff:.3e})")

    # --- split the expanded test by year and half ---
    date_by_key = {}
    for m in matches:
        date_by_key[(m["tourney_id"], m["match_num"])] = m["tourney_date"]
    test25 = [r for r in test_rows_all if r["year"] == 2025]
    test26h1 = [r for r in test_rows_all
                if r["year"] == 2026
                and date_by_key[r["key"]] <= FROZEN_TEST_CUTOFF]
    test26h2 = [r for r in test_rows_all
                if r["year"] == 2026
                and date_by_key[r["key"]] > FROZEN_TEST_CUTOFF]
    print(f"Expanded test: 2025={len(test25)}, 2026H1={len(test26h1)}, "
          f"2026H2={len(test26h2)}, total={len(test_rows_all)}", flush=True)
    assert len(test25) == 2427 and len(test26h1) == 1248, (
        len(test25), len(test26h1))
    assert len(test_rows_all) == len(test25) + len(test26h1) + len(test26h2)

    # --- weekly-feature coverage on the new H2 rows (staleness check) ---
    for name in ("weekly_logrank_diff", "weekly_logpoints_diff"):
        c = COL[name]
        nz = sum(1 for r in test26h2 if r["x"][c] != 0.0)
        nz_h1 = sum(1 for r in test26h1 if r["x"][c] != 0.0)
        print(f"  {name}: nonzero H2 {nz}/{len(test26h2)} "
              f"({nz / len(test26h2):.1%}) vs H1 {nz_h1}/{len(test26h1)} "
              f"({nz_h1 / len(test26h1):.1%})", flush=True)

    # --- refit gates (both models) ---
    clf20, scaler20 = _refit_gate("20-col", sel20, train_rows, val_rows)
    clf14, scaler14 = _refit_gate("14-col", sel14, train_rows, val_rows)

    # --- B10 walkover keys (secondary filtered evaluation only) ---
    wo_keys = {(m["tourney_id"], m["match_num"]) for m in matches
               if parse_score(m.get("score"))[4]}
    wo_test = sum(1 for r in test_rows_all if r["key"] in wo_keys)
    print(f"Walkover filter (B10, secondary only): test rows excluded="
          f"{wo_test} of {len(test_rows_all)}", flush=True)

    # --- primary: expanded test, unfiltered, both models ---
    base_p_win = [r["p_base_winner"] for r in test_rows_all]
    p20 = _p_winner_list(clf20, scaler20, test_rows_all, sel20["cols"])
    p14 = _p_winner_list(clf14, scaler14, test_rows_all, sel14["cols"])
    base = score_outcome(base_p_win)
    m20 = score_outcome(p20)
    m14 = score_outcome(p14)
    paired20 = _paired_vs_baseline(p20, base_p_win)
    paired14 = _paired_vs_baseline(p14, base_p_win)
    print(f"EXPANDED TEST 2025+full-2026 (primary, unfiltered): "
          f"n={len(test_rows_all)}", flush=True)
    print(f"  baseline Brier={base['brier']:.6f}", flush=True)
    print(f"  20-col    Brier={m20['brier']:.6f} D={paired20['D']:.6f} "
          f"se={paired20['se']:.6f} z={paired20['z']:.4f} "
          f"-> {'PASS' if paired20['z'] <= ADOPTION_Z else 'FAIL'} "
          f"(adoption line z <= {ADOPTION_Z})", flush=True)
    print(f"  14-col    Brier={m14['brier']:.6f} D={paired14['D']:.6f} "
          f"se={paired14['se']:.6f} z={paired14['z']:.4f} "
          f"-> {'PASS' if paired14['z'] <= ADOPTION_Z else 'FAIL'}",
          flush=True)

    def _by_year(label, subset):
        keys = {r["key"] for r in subset}
        idx = [i for i, r in enumerate(test_rows_all)
               if r["key"] in keys]
        b = score_outcome([base_p_win[i] for i in idx])
        m = score_outcome([p20[i] for i in idx])
        p = _paired_vs_baseline([p20[i] for i in idx],
                                [base_p_win[i] for i in idx])
        m14s = score_outcome([p14[i] for i in idx])
        p14s = _paired_vs_baseline([p14[i] for i in idx],
                                   [base_p_win[i] for i in idx])
        print(f"  {label}: n={len(idx)} baseline={b['brier']:.6f} "
              f"20-col={m['brier']:.6f} D={p['D']:.6f} z={p['z']:.4f} | "
              f"14-col={m14s['brier']:.6f} D={p14s['D']:.6f} "
              f"z={p14s['z']:.4f}", flush=True)
        return {"n": len(idx), "baseline_brier": b["brier"],
                "model20_brier": m["brier"], "model20_paired": p,
                "model14_brier": m14s["brier"], "model14_paired": p14s}

    by_year = {
        "2025": _by_year("2025", test25),
        "2026H1": _by_year("2026H1", test26h1),
        "2026H2": _by_year("2026H2", test26h2),
    }

    # --- secondary: walkover-filtered ---
    idx_nf = [i for i, r in enumerate(test_rows_all)
              if r["key"] not in wo_keys]
    base_nf = score_outcome([base_p_win[i] for i in idx_nf])
    m20_nf = score_outcome([p20[i] for i in idx_nf])
    p20_nf = _paired_vs_baseline([p20[i] for i in idx_nf],
                                 [base_p_win[i] for i in idx_nf])
    m14_nf = score_outcome([p14[i] for i in idx_nf])
    p14_nf = _paired_vs_baseline([p14[i] for i in idx_nf],
                                 [base_p_win[i] for i in idx_nf])
    print(f"EXPANDED TEST (secondary, WO-filtered): n={len(idx_nf)} "
          f"baseline={base_nf['brier']:.6f} 20-col={m20_nf['brier']:.6f} "
          f"D={p20_nf['D']:.6f} z={p20_nf['z']:.4f} | "
          f"14-col={m14_nf['brier']:.6f} D={p14_nf['D']:.6f} "
          f"z={p14_nf['z']:.4f}", flush=True)

    # --- market gap (closing) on the expanded test ---
    test_pos = {r["key"]: i for i, r in enumerate(test_rows_all)}
    matched_keys, coverage = matched_pinnacle_test_wta(
        [m for m in matches if (m["tourney_id"], m["match_num"]) in test_pos],
        years=(2025, 2026))
    print(f"  market closing coverage: "
          f"2025 {coverage[2025]['n_matched']}/{coverage[2025]['n_scored']} "
          f"({coverage[2025]['coverage']:.1%}), "
          f"2026 {coverage[2026]['n_matched']}/{coverage[2026]['n_scored']} "
          f"({coverage[2026]['coverage']:.1%})", flush=True)
    market = {"closing": coverage}
    keys = [k for k in matched_keys if k in test_pos]
    if keys:
        p_win_m20 = [p20[test_pos[k]] for k in keys]
        p_win_m14 = [p14[test_pos[k]] for k in keys]
        p_win_b = [base_p_win[test_pos[k]] for k in keys]
        mkt = [matched_keys[k] for k in keys]
        market["model20_vs_pinnacle_closing"] = paired_diff(p_win_m20, mkt)
        market["model14_vs_pinnacle_closing"] = paired_diff(p_win_m14, mkt)
        market["baseline_vs_pinnacle_closing"] = paired_diff(p_win_b, mkt)
        print(f"  market closing (n={len(keys)}): 20-col vs Pinnacle "
              f"D={market['model20_vs_pinnacle_closing']['D']:.6f}; "
              f"14-col vs Pinnacle "
              f"D={market['model14_vs_pinnacle_closing']['D']:.6f}; "
              f"baseline vs Pinnacle "
              f"D={market['baseline_vs_pinnacle_closing']['D']:.6f}",
              flush=True)

    out = {
        "model": ("SUPPLEMENTARY evaluation only: selected WTA 20-col "
                  "(10% line, logreg_round4_wta_d1d2_z10.json final) "
                  "and 14-col (5% line) scored on the EXPANDED locked "
                  "test (2025 + FULL 2026, to 2026-11-16). The frozen "
                  "locked test (2025 + 2026H1, n=3,675) is NOT "
                  "re-evaluated here; the adoption decision rests on "
                  "it. Rows rebuilt from source with the round-4 D1/D2 "
                  "builders, NO frozen cutoff; frozen rows verified "
                  "bit-identical to wta_rows_rescreen2016_d1d2.pkl "
                  "before scoring."),
        "adopted_columns_20col": sel20["names"],
        "adopted_columns_14col": sel14["names"],
        "frozen_val_brier_20col": sel20["val_brier"],
        "frozen_val_brier_14col": sel14["val_brier"],
        "identity_check_vs_frozen_pickle": {
            "frozen_pickle": str(FROZEN_PICKLE),
            "frozen_rows": len(old_rows),
            "rebuilt_rows": len(rows),
            "shared_rows": len(shared),
            "dropped_rows": len(dropped),
            "added_rows": len(added),
            "max_abs_diff_x_65cols": max_diff,
            "max_abs_diff_p_base_winner": max_pbase_diff,
        },
        "weekly_rankings_note": (
            "Sackmann weekly ranking files end 2026-06-08, so 2026H2 "
            "weekly_logrank/logpoints diffs use the latest ranking "
            "strictly before each match date (up to ~5 months stale "
            "by November). Both models use the weekly columns."),
        "weekly_coverage_h2": {
            name: {
                "nonzero_h2": sum(1 for r in test26h2
                                  if r["x"][COL[name]] != 0.0),
                "n_h2": len(test26h2),
                "nonzero_h1": sum(1 for r in test26h1
                                  if r["x"][COL[name]] != 0.0),
                "n_h1": len(test26h1),
            } for name in ("weekly_logrank_diff", "weekly_logpoints_diff")
        },
        "walkover_filter_secondary": {
            "excluded_test_rows": wo_test,
            "test_rows_before_filter": len(test_rows_all),
            "test": {"n": len(idx_nf), "baseline": base_nf,
                     "model20": m20_nf, "model20_paired": p20_nf,
                     "model14": m14_nf, "model14_paired": p14_nf},
            "note": "Secondary only: same predictions as the primary "
                    "unfiltered evaluation, walkover rows removed.",
        },
        "test": {"n": len(test_rows_all), "n_2025": len(test25),
                 "n_2026H1": len(test26h1), "n_2026H2": len(test26h2),
                 "baseline": base, "model20": m20,
                 "model20_paired": paired20,
                 "model14": m14, "model14_paired": paired14,
                 "by_year": by_year,
                 "adoption_line_z": ADOPTION_Z,
                 "model20_passes_adoption_line":
                     bool(paired20["z"] <= ADOPTION_Z),
                 "model14_passes_adoption_line":
                     bool(paired14["z"] <= ADOPTION_Z)},
        "market": market,
        "prob_lists": {
            "keys": [r["key"] for r in test_rows_all],
            "years": [r["year"] for r in test_rows_all],
            "tourney_date": [str(date_by_key[r["key"]])
                             for r in test_rows_all],
            "base_p_winner": base_p_win,
            "model20_p_winner": p20,
            "model14_p_winner": p14,
        },
    }
    out_path = OUT_DIR / "locked_test_wta_full2026_supplementary.json"
    out_path.write_text(json.dumps(out, indent=1))
    print(f"Wrote {out_path} (frozen locked-test files untouched)",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
