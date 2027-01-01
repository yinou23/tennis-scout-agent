#!/usr/bin/env python3
"""Locked test: D4 Challenger-Elo candidate vs locked ATP model, ONE SHOT.

Au authorized Dec 31, 2026 ("run locked test"). This is the one-shot,
highest-stakes evaluation. Do NOT commit, push, or deploy anything.
Do NOT change the locked models or frozen thresholds. Do NOT tune on
the test set. If any verification gate fails, this script aborts
BEFORE the candidate's test numbers are written or reported.

Question: does ADDING chall_elo_diff to the LOCKED model improve it?
PRIMARY candidate = locked 22-col + chall_elo_diff = 23 cols
  (locked 22 = D1/D2 10% 21-col + home_x_elo; val 0.211467, C=0.01,
   locked-test Brier 0.215040, D=-0.004183, z=-3.95, n=5,187).
The D4-as-built ATP set (D3 21-col + chall = 22 cols, val 0.210679,
C=0.01) is validated on train/validate only, for the record; it is
NOT scored on the test set, so the one-shot principle stays clean:
the locked test runs on the primary candidate ONLY.

Protocol (mirrors run_locked_test_homeglicko.py + run_locked_test_
atp_d1d2_z10.py):
- Rows rebuilt from source to 2026 with the D4 builder
  (build_rows_d1d2_d4), qual fed with end_date 2026-12-31 (the D4
  selection run stopped at 2024-12-31; the 2025-2026 qual rows were
  already on disk, just not fed). home_x_elo patched with the SAME
  _patch_homeglicko code as the homeglicko selection/locked runs
  (frozen RD_THRESHOLD).
- Gates, ALL before the candidate test numbers are delivered:
  (1) identity vs run_logreg_round4.build_rows, cols 0-49 +
      p_base_winner, all rows incl. test: max |diff| 0.0.
  (2) identity vs the D4 selection pickle (60 cols, train/val):
      max |diff| 0.0 on every column + p_base + y.
  (3) identity vs the homeglicko selection pickle (59 cols,
      train/val), cols 0-58 + p_base + y: max |diff| 0.0
      (validates rebuild + home patch jointly).
  (4) chall_elo_diff independently recomputed on sampled rows
      (fresh walk, own pointer logic): max |diff| 0.0.
  (5) no NaN/inf in any candidate column on any split.
  (6) refit gates: D4-as-built 22-col refit reproduces val
      0.210679 +- 0.0005 and D4 coef < 1e-6; locked 22-col refit
      reproduces val 0.211467 +- 0.0005 and frozen coef < 1e-6.
      The primary 23-col has no frozen values (new combination);
      it is fit fresh on train with C=0.01 and its validation
      Brier is reported as its validation result.
- Test (single pass, unfiltered n=5,187 expected): primary 23-col
  vs Elo baseline (Brier, paired D/SE/z), by year, head-to-head
  primary-minus-locked, independent plain-arithmetic recomputation,
  walkover-filtered secondary (same pass), 2025 market gap.
  SANITY GATE: the locked 22-col scored through this same pipeline
  must reproduce its frozen locked-test Brier 0.215040 (within
  1e-9). If it does not, the run aborts without writing the
  candidate output (a failure report is written instead).
- Adoption line (whole package): z <= -0.84.

Writes scripts/backtest/outputs/locked_test_d4_atp.json (NEW file).
The frozen locked_test.json, locked_test_atp_d1d2_z10.json and
locked_test_atp_d1d2_z10_homeglicko.json are NEVER overwritten.

Usage (repo root, project venv):
    .venv/bin/python -m scripts.backtest.run_locked_test_d4_atp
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

from db import get_connection  # noqa: E402
from features import (  # noqa: E402
    ChallEloState,
    WeeklyRankings,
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
from run_logreg_round4 import build_rows as build_rows_orig  # noqa: E402
from run_logreg_round4_atp_d1d2_d4_z10 import (  # noqa: E402
    ATP_QUAL_CHALL_GLOB,
    COL,
    FEATURE_NAMES,
    build_rows_d1d2_d4,
)
from run_logreg_serve import _paired_vs_baseline, _p_winner  # noqa: E402
from run_locked_test import _matched_pinnacle_2025  # noqa: E402
from run_z10_homeglicko_select import RD_THRESHOLD, _patch_homeglicko  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"

# Frozen references (never edited by this run).
D4_SEL = json.loads(
    (OUT_DIR / "logreg_round4_atp_d1d2_d4_z10.json").read_text())["final"]
D4_COLS = [COL[n] for n in D4_SEL["adopted_columns"]]  # 22, no home_x_elo
D4_NAMES = list(D4_SEL["adopted_columns"])
D4_C, D4_L1 = D4_SEL["C"], D4_SEL["l1_ratio"]
D4_COEF = D4_SEL["coef"]
D4_VAL = D4_SEL["val_brier"]

LOCKED_SEL = json.loads(
    (OUT_DIR / "logreg_round4_atp_d1d2_z10_homeglicko.json").read_text())["final"]
LOCKED_COLS = [COL[n] for n in LOCKED_SEL["adopted_columns"]]  # 22, +home
LOCKED_NAMES = list(LOCKED_SEL["adopted_columns"])
LOCKED_C, LOCKED_L1 = LOCKED_SEL["C"], LOCKED_SEL["l1_ratio"]
LOCKED_COEF = LOCKED_SEL["coef"]
LOCKED_VAL = LOCKED_SEL["val_brier"]
LOCKED_TEST = json.loads(
    (OUT_DIR / "locked_test_atp_d1d2_z10_homeglicko.json").read_text())["test"]

# PRIMARY candidate: locked 22-col + chall_elo_diff = 23 cols.
PRIMARY_NAMES = LOCKED_NAMES + ["chall_elo_diff"]
PRIMARY_COLS = [COL[n] for n in PRIMARY_NAMES]
PRIMARY_C, PRIMARY_L1 = LOCKED_C, LOCKED_L1  # C=0.01, no intercept

ATP_WEEKLY_GLOB = str(REPO_ROOT.parent / "data" / "tennis_atp"
                      / "atp_rankings_*.csv")
# D4 selection stopped the qual feed at 2024-12-31; the locked test
# feeds every qual row on disk (files run to 2026-06-01).
D4_TEST_END_DATE = _dt.date(2026, 12, 31)
ADOPTION_Z = -0.84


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


def _chall_recompute(sample_keys, matches, qual):
    """Independently recompute chall_elo_diff for the sampled row
    keys: fresh ChallEloState, own pointer advance, same sort-key
    rule (qual strictly before the main match's key). Returns
    {key: chall_diff}."""
    chall_elo = ChallEloState()
    qi = 0
    n_qual = len(qual)
    want = set(sample_keys)
    out = {}
    for m in matches:
        mkey = main_match_sort_key(m)
        while qi < n_qual and chall_qual_sort_key(qual[qi]) < mkey:
            chall_elo.update_match(qual[qi])
            qi += 1
        key = (m["tourney_id"], m["match_num"])
        if key in want:
            w_id, l_id = m["winner_id"], m["loser_id"]
            a_id, b_id = (w_id, l_id) if w_id < l_id else (l_id, w_id)
            out[key] = chall_elo.diff(a_id, b_id, m["surface"])
    missing = want - set(out)
    assert not missing, f"sample keys not found in walk: {sorted(missing)[:5]}"
    return out


def main():
    conn = get_connection()
    matches = load_matches_with_serve(conn, end_year=2026)
    max_date = max(m["tourney_date"] for m in matches)
    print(f"Matches loaded (to 2026): {len(matches)}; max date {max_date}",
          flush=True)
    assert max_date.year == 2026, f"expected matches to 2026, got {max_date}"
    weekly = WeeklyRankings.from_csv_glob(ATP_WEEKLY_GLOB)
    cov_w = weekly.coverage()
    print(f"Weekly rankings: n_rows={cov_w[0]} n_players={cov_w[1]} "
          f"dates {cov_w[2]} -> {cov_w[3]}", flush=True)
    dob = load_dob(conn)
    rankings = load_year_end_rankings(conn)
    ioc = load_ioc(conn)
    tour_mean_min = tour_mean_minutes(matches)
    print(f"tour mean minutes (train 2001-2022) = {tour_mean_min:.1f}; "
          f"year-end ranking rows = {len(rankings)}", flush=True)

    qual, qual_stats = load_chall_qual_matches(
        [ATP_QUAL_CHALL_GLOB], end_date=D4_TEST_END_DATE)
    print(f"Chall/Qual matches loaded: kept={qual_stats['n_rows_kept']} "
          f"(read {qual_stats['n_rows_read']}, dropped after "
          f"{D4_TEST_END_DATE}: {qual_stats['n_dropped_after_end_date']}); "
          f"levels={qual_stats['levels']}; dates {qual_stats['date_range']}",
          flush=True)
    # D4 selection read the same 49 files and kept 223,264 to
    # 2024-12-31; this run must read the same total and keep all of
    # them (the last qual row is 2026-06-01, before the end date).
    assert qual_stats["n_rows_read"] == 240471, qual_stats["n_rows_read"]
    assert qual_stats["n_rows_kept"] == 240471, qual_stats["n_rows_kept"]
    assert qual_stats["n_dropped_after_end_date"] == 0
    assert all(chall_qual_sort_key(qual[i]) <= chall_qual_sort_key(qual[i + 1])
               for i in range(len(qual) - 1)), "qual not sorted"

    rows, cov = build_rows_d1d2_d4(matches, dob, tour_mean_min, rankings,
                                   weekly=weekly, qual=qual)
    print(f"Rows built: {len(rows)}; qual fed={cov['d4_qual_fed']} "
          f"players={cov['d4_qual_players']} "
          f"skipped_walkover={cov['d4_qual_skipped_walkover']} "
          f"skipped_same={cov['d4_qual_skipped_same_player']}", flush=True)
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "validate"]
    test_rows_all = [r for r in rows if r["split"] == "test"]
    print(f"Rows: train={len(train_rows)} validate={len(val_rows)} "
          f"test={len(test_rows_all)}", flush=True)
    assert len(train_rows) == 59167, len(train_rows)
    assert len(val_rows) == 5464, len(val_rows)
    assert len(test_rows_all) == 5187, (
        f"test rows {len(test_rows_all)} != frozen locked_test 5187")
    test25_all = [r for r in test_rows_all if r["year"] == 2025]
    test26_all = [r for r in test_rows_all if r["year"] == 2026]
    assert len(test25_all) == 2586, len(test25_all)
    assert len(test26_all) == 2601, len(test26_all)
    print("  counts verified: train=59167 val=5464 test=5187 "
          "(2025=2586, 2026=2601)", flush=True)

    # NOTE (ordering matters): the home patch below OVERWRITES cols
    # 27 (elo_x_highrd) and 35 (home_diff) inside 0-49, plus 50-52.
    # Gates 1-2 compare UNPATCHED rows, so they run BEFORE the patch;
    # Gate 3 compares PATCHED rows against the (patched) homeglicko
    # selection pickle, so it runs AFTER the patch. Patching first
    # and then running Gate 1 trips a false 897.6 diff on col 27.

    # --- GATE 1: identity vs the ORIGINAL round-4 builder, cols
    # 0-49 + Elo baseline, ALL rows incl. test. ---
    print("GATE 1: identity vs run_logreg_round4.build_rows (all rows) ...",
          flush=True)
    orig_rows, _ = build_rows_orig(matches, dob, tour_mean_min, rankings)
    orig_by_key = {r["key"]: r for r in orig_rows}
    new_by_key = {r["key"]: r for r in rows}
    shared = sorted(set(orig_by_key) & set(new_by_key))
    print(f"  shared rows={len(shared)}, orig-only="
          f"{len(set(orig_by_key) - set(new_by_key))}, new-only="
          f"{len(set(new_by_key) - set(orig_by_key))}", flush=True)
    assert len(shared) == len(rows) == len(orig_rows), (
        f"row-key mismatch: shared {len(shared)}, new {len(rows)}, "
        f"orig {len(orig_rows)}")
    worst = 0.0
    worst_pbase = 0.0
    for key in shared:
        o, n = orig_by_key[key], new_by_key[key]
        for c in range(50):
            d = abs(o["x"][c] - n["x"][c])
            if d > worst:
                worst = d
        worst_pbase = max(worst_pbase,
                          abs(o["p_base_winner"] - n["p_base_winner"]))
    print(f"  old columns 0-49: max |diff| = {worst:.3e}; "
          f"max |p_base_winner diff| = {worst_pbase:.3e}", flush=True)
    assert worst == 0.0, f"old columns MOVED vs round-4 ({worst:.3e})"
    assert worst_pbase == 0.0, "Elo baseline moved vs round-4"
    print("  GATE 1 PASSED", flush=True)

    # --- GATE 2: identity vs the D4 selection pickle (60 cols,
    # train/val). The extended qual feed must not move any
    # train/val row: qual rows dated 2025+ sort after every 2024
    # main match, so they can never feed a train/val row. ---
    print("GATE 2: identity vs D4 selection pickle ...", flush=True)
    with open(OUT_DIR / "atp_rows_round4_atp_d1d2_d4_z10.pkl", "rb") as f:
        d4_rows = pickle.load(f)
    d4_by_key = {r["key"]: r for r in d4_rows}
    shared2 = sorted(set(d4_by_key) & set(new_by_key))
    print(f"  D4 pickle rows={len(d4_rows)}, shared={len(shared2)}",
          flush=True)
    assert len(shared2) == len(d4_rows), (
        f"D4 selection rows missing from rebuild: "
        f"{len(d4_rows) - len(shared2)}")
    worst2 = 0.0
    worst2_pbase = 0.0
    y_mismatch2 = 0
    for key in shared2:
        s, n = d4_by_key[key], new_by_key[key]
        for c in range(60):
            d = abs(s["x"][c] - n["x"][c])
            if d > worst2:
                worst2 = d
        worst2_pbase = max(worst2_pbase,
                           abs(s["p_base_winner"] - n["p_base_winner"]))
        if s["y"] != n["y"]:
            y_mismatch2 += 1
    print(f"  max |x diff| over 60 cols = {worst2:.3e}; "
          f"max |p_base_winner diff| = {worst2_pbase:.3e}; "
          f"y mismatches = {y_mismatch2}", flush=True)
    assert worst2 == 0.0, f"rows MOVED vs D4 selection pickle ({worst2:.3e})"
    assert worst2_pbase == 0.0, "Elo baseline moved vs D4 pickle"
    assert y_mismatch2 == 0, "labels differ vs D4 pickle"
    print("  GATE 2 PASSED", flush=True)

    # --- Home patch (same code as the homeglicko selection/locked
    # runs; frozen RD_THRESHOLD). Runs AFTER Gates 1-2 (unpatched
    # comparisons) and BEFORE Gate 3 (patched comparison). ---
    glicko = compute_glicko_features(matches)
    print(f"Glicko features computed for {len(glicko)} matches", flush=True)
    patch_cov = _patch_homeglicko(rows, matches, ioc, glicko, RD_THRESHOLD)
    print(f"Patch coverage (all rows): home nonzero "
          f"{patch_cov['home_nonzero']}/{patch_cov['n']}; gate on "
          f"{patch_cov['gate_on']}/{patch_cov['n']}", flush=True)

    # --- GATE 3: identity vs the homeglicko selection pickle (59
    # cols, train/val), cols 0-58 + p_base + y. Validates the
    # rebuild AND the home patch jointly. ---
    print("GATE 3: identity vs homeglicko selection pickle ...",
          flush=True)
    with open(OUT_DIR / "atp_rows_round4_atp_d1d2_z10_homeglicko.pkl",
              "rb") as f:
        hg_rows = pickle.load(f)
    hg_by_key = {r["key"]: r for r in hg_rows}
    shared3 = sorted(set(hg_by_key) & set(new_by_key))
    print(f"  homeglicko pickle rows={len(hg_rows)}, shared={len(shared3)}",
          flush=True)
    assert len(shared3) == len(hg_rows), (
        f"homeglicko selection rows missing: {len(hg_rows) - len(shared3)}")
    worst3 = 0.0
    worst3_pbase = 0.0
    y_mismatch3 = 0
    for key in shared3:
        s, n = hg_by_key[key], new_by_key[key]
        for c in range(59):
            d = abs(s["x"][c] - n["x"][c])
            if d > worst3:
                worst3 = d
        worst3_pbase = max(worst3_pbase,
                           abs(s["p_base_winner"] - n["p_base_winner"]))
        if s["y"] != n["y"]:
            y_mismatch3 += 1
    print(f"  max |x diff| over 59 cols = {worst3:.3e}; "
          f"max |p_base_winner diff| = {worst3_pbase:.3e}; "
          f"y mismatches = {y_mismatch3}", flush=True)
    assert worst3 == 0.0, (
        f"rows MOVED vs homeglicko selection pickle ({worst3:.3e})")
    assert worst3_pbase == 0.0, "Elo baseline moved vs homeglicko pickle"
    assert y_mismatch3 == 0, "labels differ vs homeglicko pickle"
    print("  GATE 3 PASSED", flush=True)

    # --- GATE 4: chall_elo_diff independently recomputed on
    # sampled rows (deterministic sample across all splits). ---
    print("GATE 4: independent chall_elo_diff recompute ...", flush=True)
    by_key = {r["key"]: r for r in rows}
    rng = np.random.RandomState(0)
    idx = sorted(rng.choice(len(rows), size=60, replace=False).tolist())
    sample_rows = [rows[i] for i in idx]
    # Plus first/last row of each split (boundary coverage).
    for split_rows in (train_rows, val_rows, test_rows_all):
        sample_rows += [split_rows[0], split_rows[-1]]
    sample_keys = sorted({r["key"] for r in sample_rows})
    recomputed = _chall_recompute(sample_keys, matches, qual)
    worst4 = 0.0
    for key in sample_keys:
        d = abs(recomputed[key] - by_key[key]["x"][COL["chall_elo_diff"]])
        if d > worst4:
            worst4 = d
    print(f"  sampled rows={len(sample_keys)}, "
          f"max |chall recompute diff| = {worst4:.3e}", flush=True)
    assert worst4 == 0.0, f"chall_elo_diff mismatch ({worst4:.3e})"
    print("  GATE 4 PASSED", flush=True)

    # --- GATE 5: no NaN/inf in any candidate column, any split. ---
    print("GATE 5: NaN/inf check ...", flush=True)
    for label, cols in (("primary-23", PRIMARY_COLS),
                        ("d4-as-built-22", D4_COLS),
                        ("locked-22", LOCKED_COLS)):
        for split_name, split_rows in (("train", train_rows),
                                       ("validate", val_rows),
                                       ("test", test_rows_all)):
            X = np.array([r["x"] for r in split_rows])[:, cols]
            assert np.isfinite(X).all(), (
                f"non-finite value in {label} cols, {split_name} split")
    print("  GATE 5 PASSED: all candidate columns finite on all splits",
          flush=True)

    # --- GATE 6a: D4-as-built 22-col refit reproduces D4. ---
    print("GATE 6a: D4-as-built 22-col refit ...", flush=True)
    clf_d4, scaler_d4 = _fit(train_rows, D4_COLS, D4_C, D4_L1)
    p_d4_val = _p_winner_list(clf_d4, scaler_d4, val_rows, D4_COLS)
    val_d4 = score_outcome(p_d4_val)["brier"]
    coef_d4 = [float(c) for c in clf_d4.coef_[0]]
    max_coef_d4 = max(abs(a - b) for a, b in zip(coef_d4, D4_COEF))
    print(f"  val Brier={val_d4:.6f} (D4 frozen {D4_VAL:.6f}, "
          f"diff {abs(val_d4 - D4_VAL):.2e}), "
          f"max |coef diff|={max_coef_d4:.2e}", flush=True)
    assert abs(val_d4 - D4_VAL) < 0.0005, (
        f"D4-as-built refit val Brier {val_d4:.6f} != D4 {D4_VAL:.6f}")
    assert max_coef_d4 < 1e-6, (
        f"D4-as-built refit coef differs by {max_coef_d4:.2e}")
    print("  GATE 6a PASSED", flush=True)

    # --- GATE 6b: locked 22-col refit reproduces the frozen locked
    # model (validation). ---
    print("GATE 6b: locked 22-col refit ...", flush=True)
    clf_lk, scaler_lk = _fit(train_rows, LOCKED_COLS, LOCKED_C, LOCKED_L1)
    p_lk_val = _p_winner_list(clf_lk, scaler_lk, val_rows, LOCKED_COLS)
    val_lk = score_outcome(p_lk_val)["brier"]
    coef_lk = [float(c) for c in clf_lk.coef_[0]]
    max_coef_lk = max(abs(a - b) for a, b in zip(coef_lk, LOCKED_COEF))
    print(f"  val Brier={val_lk:.6f} (locked frozen {LOCKED_VAL:.6f}, "
          f"diff {abs(val_lk - LOCKED_VAL):.2e}), "
          f"max |coef diff|={max_coef_lk:.2e}", flush=True)
    assert abs(val_lk - LOCKED_VAL) < 0.0005, (
        f"locked refit val Brier {val_lk:.6f} != frozen {LOCKED_VAL:.6f}")
    assert max_coef_lk < 1e-6, (
        f"locked refit coef differs by {max_coef_lk:.2e}")
    print("  GATE 6b PASSED", flush=True)

    # --- Primary 23-col: fit fresh on train (no frozen values
    # exist for this new combination). Validation Brier is its
    # validation result, reported for the record. ---
    print("PRIMARY 23-col fit (fresh; no frozen values exist) ...",
          flush=True)
    clf_pr, scaler_pr = _fit(train_rows, PRIMARY_COLS, PRIMARY_C, PRIMARY_L1)
    p_pr_val = _p_winner_list(clf_pr, scaler_pr, val_rows, PRIMARY_COLS)
    val_pr = score_outcome(p_pr_val)["brier"]
    coef_pr = [float(c) for c in clf_pr.coef_[0]]
    paired_pr_val = _paired_vs_baseline(p_pr_val, [r["p_base_winner"]
                                                   for r in val_rows])
    print(f"  PRIMARY val Brier={val_pr:.6f} "
          f"(locked 22-col val {LOCKED_VAL:.6f}, "
          f"D4-as-built 22-col val {D4_VAL:.6f}); "
          f"paired vs baseline D={paired_pr_val['D']:.6f} "
          f"z={paired_pr_val['z']:.2f}", flush=True)
    assert math.isfinite(val_pr), "primary val Brier not finite"

    # --- Walkover split (B10): secondary sensitivity only. ---
    wo_keys = {(m["tourney_id"], m["match_num"]) for m in matches
               if parse_score(m.get("score"))[4]}
    wo_test = sum(1 for r in test_rows_all if r["key"] in wo_keys)
    test_rows = list(test_rows_all)  # PRIMARY: unfiltered
    print(f"Walkovers in test: {wo_test} of {len(test_rows_all)} "
          f"(WO-filtered n would be {len(test_rows_all) - wo_test})",
          flush=True)

    # --- SINGLE SCORING PASS: base, locked, primary. ---
    base_p_win = [r["p_base_winner"] for r in test_rows]
    lk_p_win = _p_winner_list(clf_lk, scaler_lk, test_rows, LOCKED_COLS)
    pr_p_win = _p_winner_list(clf_pr, scaler_pr, test_rows, PRIMARY_COLS)
    base = score_outcome(base_p_win)
    model_lk = score_outcome(lk_p_win)
    model_pr = score_outcome(pr_p_win)
    paired_lk = _paired_vs_baseline(lk_p_win, base_p_win)
    paired_pr = _paired_vs_baseline(pr_p_win, base_p_win)
    h2h = _paired_vs_baseline(pr_p_win, lk_p_win)
    print(f"TEST 2025-2026 (unfiltered): n={len(test_rows)}", flush=True)
    print(f"  baseline Brier={base['brier']:.6f}", flush=True)
    print(f"  locked 22-col Brier={model_lk['brier']:.6f} "
          f"D={paired_lk['D']:.6f} z={paired_lk['z']:.4f}", flush=True)
    print(f"  PRIMARY 23-col Brier={model_pr['brier']:.6f} "
          f"D={paired_pr['D']:.6f} z={paired_pr['z']:.4f}", flush=True)
    print(f"  head-to-head primary minus locked: D={h2h['D']:.6f} "
          f"se={h2h['se']:.6f} z={h2h['z']:.4f}", flush=True)

    # --- SANITY GATE (C5): the locked model scored through this
    # pipeline must reproduce its frozen locked-test numbers. If
    # it does not, the candidate numbers are NOT delivered: abort
    # without writing the candidate output. ---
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
            "model": "D4 ATP locked test aborted: locked 22-col did "
                     "not reproduce its frozen locked-test numbers "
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
        (OUT_DIR / "locked_test_d4_atp_FAILURE.json").write_text(
            json.dumps(failure, indent=1))
        raise SystemExit(
            "SANITY GATE FAILED: locked 22-col test Brier "
            f"{model_lk['brier']:.6f} != frozen {frozen_brier:.6f}; "
            "see locked_test_d4_atp_FAILURE.json; candidate numbers "
            "withheld")
    print("  SANITY GATE PASSED: locked 22-col reproduces 0.215040",
          flush=True)

    by_year = {}
    for label in ("2025", "2026"):
        idx = [i for i, r in enumerate(test_rows)
               if r["year"] == int(label)]
        b = score_outcome([base_p_win[i] for i in idx])
        m = score_outcome([pr_p_win[i] for i in idx])
        p = _paired_vs_baseline([pr_p_win[i] for i in idx],
                                [base_p_win[i] for i in idx])
        mlk = score_outcome([lk_p_win[i] for i in idx])
        plk = _paired_vs_baseline([lk_p_win[i] for i in idx],
                                  [base_p_win[i] for i in idx])
        h = _paired_vs_baseline([pr_p_win[i] for i in idx],
                                [lk_p_win[i] for i in idx])
        by_year[label] = {"n": len(idx), "baseline_brier": b["brier"],
                          "primary_brier": m["brier"], "primary_paired": p,
                          "locked_brier": mlk["brier"],
                          "locked_paired": plk, "head_to_head": h}
        print(f"  {label}: n={len(idx)} baseline={b['brier']:.6f} "
              f"primary={m['brier']:.6f} D={p['D']:.6f} z={p['z']:.4f} | "
              f"locked={mlk['brier']:.6f} z={plk['z']:.4f} | "
              f"h2h D={h['D']:.6f} z={h['z']:.4f}", flush=True)

    # --- Independent verification of the primary test numbers. ---
    ind_brier = _brier_independent(pr_p_win)
    ind_paired = _paired_independent(pr_p_win, base_p_win)
    ind_h2h = _paired_independent(pr_p_win, lk_p_win)
    ind_lk_brier = _brier_independent(lk_p_win)
    print(f"Independent cross-check: primary Brier={ind_brier:.16f} "
          f"(selection-path {model_pr['brier']:.16f}); "
          f"|diff|={abs(model_pr['brier'] - ind_brier):.3e}", flush=True)
    assert abs(model_pr["brier"] - ind_brier) < 1e-9
    assert abs(ind_paired["D"] - paired_pr["D"]) < 1e-12
    assert abs(ind_paired["z"] - paired_pr["z"]) < 1e-9
    assert abs(ind_h2h["D"] - h2h["D"]) < 1e-12
    assert abs(ind_h2h["z"] - h2h["z"]) < 1e-9
    assert abs(ind_lk_brier - model_lk["brier"]) < 1e-9
    print("  independent test Brier + paired D/z agree: OK", flush=True)

    # --- Secondary sensitivity: WO-filtered test set (same pass). ---
    wo = {}
    idx_wo = [i for i, r in enumerate(test_rows)
              if r["key"] not in wo_keys]
    if len(idx_wo) != len(test_rows):
        b_wo = score_outcome([base_p_win[i] for i in idx_wo])
        m_wo = score_outcome([pr_p_win[i] for i in idx_wo])
        p_wo = _paired_vs_baseline([pr_p_win[i] for i in idx_wo],
                                   [base_p_win[i] for i in idx_wo])
        mlk_wo = score_outcome([lk_p_win[i] for i in idx_wo])
        plk_wo = _paired_vs_baseline([lk_p_win[i] for i in idx_wo],
                                     [base_p_win[i] for i in idx_wo])
        wo = {"n": len(idx_wo), "excluded_walkovers": wo_test,
              "baseline_brier": b_wo["brier"], "primary_brier": m_wo["brier"],
              "primary_paired": p_wo, "locked_brier": mlk_wo["brier"],
              "locked_paired": plk_wo,
              "note": "secondary sensitivity only; primary is unfiltered"}
        print(f"  WO-filtered (secondary): n={len(idx_wo)} "
              f"baseline={b_wo['brier']:.6f} primary={m_wo['brier']:.6f} "
              f"D={p_wo['D']:.6f} z={p_wo['z']:.4f}", flush=True)

    # --- Market gap (2025 only; no 2026 odds file). ---
    matched_keys, n2025_scored, unmatched_reasons = _matched_pinnacle_2025(
        matches)
    test_pos = {r["key"]: i for i, r in enumerate(test_rows)}
    keys = [k for k in matched_keys if k in test_pos]
    market = {"n_scored_2025": n2025_scored,
              "n_matched": len(keys),
              "coverage": len(keys) / n2025_scored if n2025_scored else 0.0,
              "unmatched_reasons": unmatched_reasons}
    if keys:
        p_win_m = [pr_p_win[test_pos[k]] for k in keys]
        p_win_b = [base_p_win[test_pos[k]] for k in keys]
        p_win_lk = [lk_p_win[test_pos[k]] for k in keys]
        mkt = [matched_keys[k] for k in keys]
        market["primary_vs_pinnacle"] = paired_diff(p_win_m, mkt)
        market["baseline_vs_pinnacle"] = paired_diff(p_win_b, mkt)
        market["locked_vs_pinnacle"] = paired_diff(p_win_lk, mkt)
        print(f"  market (2025): matched {len(keys)}/{n2025_scored} "
              f"({market['coverage']:.1%}); primary vs Pinnacle "
              f"D={market['primary_vs_pinnacle']['D']:.4f}; baseline vs "
              f"Pinnacle D={market['baseline_vs_pinnacle']['D']:.4f}; "
              f"locked vs Pinnacle "
              f"D={market['locked_vs_pinnacle']['D']:.4f}", flush=True)

    # --- chall coverage on test rows (staleness note: qual files
    # end 2026-06-01, so H2-2026 chall values freeze at June). ---
    chall_c = COL["chall_elo_diff"]
    cov_test = {
        "nonzero_2025": sum(1 for r in test25_all
                            if r["x"][chall_c] != 0.0),
        "n_2025": len(test25_all),
        "nonzero_2026": sum(1 for r in test26_all
                            if r["x"][chall_c] != 0.0),
        "n_2026": len(test26_all),
    }
    print(f"  chall nonzero: 2025 {cov_test['nonzero_2025']}/"
          f"{cov_test['n_2025']}; 2026 {cov_test['nonzero_2026']}/"
          f"{cov_test['n_2026']}", flush=True)

    out = {
        "model": ("D4 ATP locked test, ONE SHOT (Au Dec 31 2026): "
                  "PRIMARY candidate = locked 22-col + chall_elo_diff "
                  "(23 cols), C=0.01 l1=0.0, no intercept; rows rebuilt "
                  "from source with the D4 builder, qual fed to "
                  "2026-12-31, home_x_elo patched as in the homeglicko "
                  "runs. D4-as-built 22-col validated only, NOT scored "
                  "on test."),
        "primary_columns": PRIMARY_NAMES,
        "locked_columns": LOCKED_NAMES,
        "d4_as_built_columns": D4_NAMES,
        "gates": {
            "identity_vs_round4_old_cols_0_49": {"max_abs_diff": worst,
                                                 "max_pbase_diff": worst_pbase,
                                                 "passed": True},
            "identity_vs_d4_pickle_60cols": {"max_abs_diff": worst2,
                                             "max_pbase_diff": worst2_pbase,
                                             "y_mismatches": y_mismatch2,
                                             "passed": True},
            "identity_vs_homeglicko_pickle_59cols": {
                "max_abs_diff": worst3, "max_pbase_diff": worst3_pbase,
                "y_mismatches": y_mismatch3, "passed": True},
            "chall_independent_recompute": {
                "sampled_rows": len(sample_keys),
                "max_abs_diff": worst4, "passed": True},
            "finite_check": "passed",
            "refit_d4_as_built_22col": {"val_brier": val_d4,
                                        "frozen_val_brier": D4_VAL,
                                        "max_coef_diff": max_coef_d4,
                                        "passed": True},
            "refit_locked_22col": {"val_brier": val_lk,
                                   "frozen_val_brier": LOCKED_VAL,
                                   "max_coef_diff": max_coef_lk,
                                   "passed": True},
            "sanity_locked_test_reproduction": {
                "recomputed_brier": model_lk["brier"],
                "frozen_brier": frozen_brier,
                "abs_brier_diff": sanity_brier_diff,
                "passed": True},
        },
        "validation": {
            "primary_23col": {"val_brier": val_pr, "coef": coef_pr,
                              "paired_vs_baseline": paired_pr_val,
                              "note": "fresh fit on train 2001-2022, "
                                      "C=0.01; no frozen values exist"},
            "d4_as_built_22col": {"val_brier": val_d4, "coef": coef_d4},
            "locked_22col": {"val_brier": val_lk, "coef": coef_lk},
            "baseline_val_brier": 0.21846441507745834,
        },
        "test": {"n": len(test_rows), "n_2025": len(test25_all),
                 "n_2026": len(test26_all),
                 "baseline": base,
                 "primary": model_pr, "primary_paired": paired_pr,
                 "locked_same_rows": {"model": model_lk,
                                      "paired": paired_lk},
                 "head_to_head_primary_minus_locked": h2h,
                 "by_year": by_year,
                 "adoption_line_z_le_minus_0.84":
                     bool(paired_pr["z"] <= ADOPTION_Z),
                 "primary_passes_adoption_line":
                     bool(paired_pr["z"] <= ADOPTION_Z),
                 "independent_verification": {
                     "independent_brier": ind_brier,
                     "independent_paired_vs_baseline": ind_paired,
                     "independent_head_to_head": ind_h2h,
                     "independent_locked_brier": ind_lk_brier,
                 },
                 "wo_filtered_secondary": wo},
        "market_2025": market,
        "chall_coverage_test": cov_test,
        "qual_feed": {"glob": ATP_QUAL_CHALL_GLOB,
                      "end_date": str(D4_TEST_END_DATE),
                      "stats": qual_stats,
                      "note": "Qual files end 2026-06-01 (latest "
                              "available); H2-2026 chall_elo_diff "
                              "freezes at the June state. Same class "
                              "of staleness as the weekly rankings "
                              "(end 2026-06-08) in the frozen runs."},
        "prob_lists": {
            "keys": [r["key"] for r in test_rows],
            "years": [r["year"] for r in test_rows],
            "base_p_winner": base_p_win,
            "locked_p_winner": lk_p_win,
            "primary_p_winner": pr_p_win,
        },
    }
    (OUT_DIR / "locked_test_d4_atp.json").write_text(
        json.dumps(out, indent=1))
    print("wrote scripts/backtest/outputs/locked_test_d4_atp.json "
          "(all frozen locked-test files untouched)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
