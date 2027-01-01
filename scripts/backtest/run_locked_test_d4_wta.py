#!/usr/bin/env python3
"""Locked test: D4 Challenger-Elo candidate vs locked WTA model, ONE SHOT.

Au authorized Dec 31, 2026 ("run locked test"). One-shot, highest
stakes. Do NOT commit, push, or deploy anything. Do NOT change the
locked models or frozen thresholds. Do NOT tune on the test set. If
any verification gate fails, this script aborts BEFORE the
candidate's test numbers are written or reported.

Question: does ADDING chall_elo_diff to the LOCKED model improve it?
PRIMARY candidate = locked 20-col + chall_elo_diff = 21 cols
  (locked 20 = D1/D2 10% set; val 0.211767, C=1.0; frozen test
   Brier 0.212093, D=-0.003789, z=-3.37, n=3,675; supplementary
   full-2026 Brier 0.212190, D=-0.004145, z=-4.27, n=4,960).
The WTA primary candidate is identical to the D4-as-built set, so
its validation Brier and coefficients ARE frozen (D4 val 0.210625,
C=1.0) and the refit gate applies directly.

One build, one fit, one scoring pass: rows are built ONCE from
source to 2026-11-16 with the D4 builder (build_rows_wta_d4), qual
fed with end_date 2026-12-31 (D4 selection stopped at the frozen
cutoff 2026-05-25 and its files ran only to 2024; the 2025/2026
qual_itf files were fetched from the HuggingFace mirror for this
run). BOTH windows are scored from the same single set of
predictions: the frozen window (2025 + 2026H1 to 2026-05-25,
n=3,675) and the supplementary expanded window (2025 + FULL 2026,
n=4,960). The test set is never scored twice.

Gates, ALL before the candidate test numbers are delivered:
 (1) identity vs the D1/D2 builder (build_rows_wta), cols 0-64 +
     p_base_winner, all rows: max |diff| 0.0.
 (2) comparison vs the D4 selection pickle (66 cols): cols 0-64 +
     p_base + y bit-identical on all shared rows; chall col
     bit-identical on TRAIN rows. On VALIDATION rows the chall col
     is REPORTED (not asserted 0.0): the 2025 qual file holds 176
     rows dated 2024-12-30 that D4's file set lacked, and 78 main
     matches fall on 2024-12-30, so a few validation rows may
     legitimately move; the refit gate's 0.0005 Brier tolerance
     arbitrates. On TEST rows the chall col is EXPECTED to differ
     (the new 2025/2026 qual feed is the point of this run);
     count/max are reported, never asserted.
 (3) chall_elo_diff independently recomputed on sampled rows
     (fresh walk, own pointer logic; sample includes all 78
     2024-12-30 validation rows): max |diff| 0.0.
 (4) no NaN/inf in any candidate column on any split.
 (5) refit gates: primary 21-col refit reproduces D4 val 0.210625
     +- 0.0005 and D4 coef < 1e-6; locked 20-col refit reproduces
     val 0.211767 +- 0.0005 and frozen coef < 1e-6.
SANITY GATES (after the single scoring pass, before delivery):
 the locked 20-col scored through this pipeline must reproduce
 its frozen locked-test Brier on BOTH windows (frozen 0.212093,
 supplementary 0.212190, within 1e-9). If either fails, the run
 aborts without writing the candidate output (a failure report is
 written instead).
- Adoption line (whole package): z <= -0.84.

Writes scripts/backtest/outputs/locked_test_d4_wta.json (NEW file).
The frozen locked_test_wta.json,
locked_test_wta_rescreen2016_z10.json and
locked_test_wta_full2026_supplementary.json are NEVER overwritten.

Usage (repo root, project venv):
    .venv/bin/python -m scripts.backtest.run_locked_test_d4_wta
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
    predict_proba,
    tour_mean_minutes,
)
from metrics import paired_diff, score_outcome  # noqa: E402
from run_logreg_serve import _paired_vs_baseline, _p_winner  # noqa: E402
from run_logreg_wta_rescreen2016_d1d2 import build_rows_wta as build_rows_wta_d1d2  # noqa: E402
from run_logreg_wta_rescreen2016_d1d2_d4 import (  # noqa: E402
    COL,
    FROZEN_TEST_CUTOFF,
    WTA_QUAL_ITF_GLOB,
    build_rows_wta_d4,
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

# Frozen references (never edited by this run).
D4_SEL = json.loads(
    (OUT_DIR / "logreg_round4_wta_d1d2_d4_z10.json").read_text())["final"]
PRIMARY_NAMES = list(D4_SEL["adopted_columns"])  # 21, locked 20 + chall
PRIMARY_COLS = [COL[n] for n in PRIMARY_NAMES]
PRIMARY_C, PRIMARY_L1 = D4_SEL["C"], D4_SEL["l1_ratio"]
PRIMARY_COEF = D4_SEL["coef"]
PRIMARY_VAL = D4_SEL["val_brier"]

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

# D4 selection stopped the qual feed at the frozen cutoff and its
# files ran only to 2024; the locked test feeds every qual row on
# disk (files now run to 2026-06-02).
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
    rule (qual strictly before the main match's key)."""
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


def _score_window(label, idx, base_p_win, lk_p_win, pr_p_win):
    b = score_outcome([base_p_win[i] for i in idx])
    m_pr = score_outcome([pr_p_win[i] for i in idx])
    p_pr = _paired_vs_baseline([pr_p_win[i] for i in idx],
                               [base_p_win[i] for i in idx])
    m_lk = score_outcome([lk_p_win[i] for i in idx])
    p_lk = _paired_vs_baseline([lk_p_win[i] for i in idx],
                               [base_p_win[i] for i in idx])
    h = _paired_vs_baseline([pr_p_win[i] for i in idx],
                            [lk_p_win[i] for i in idx])
    print(f"  {label}: n={len(idx)} baseline={b['brier']:.6f} "
          f"primary={m_pr['brier']:.6f} D={p_pr['D']:.6f} "
          f"z={p_pr['z']:.4f} | locked={m_lk['brier']:.6f} "
          f"z={p_lk['z']:.4f} | h2h D={h['D']:.6f} z={h['z']:.4f}",
          flush=True)
    return {"n": len(idx), "baseline": b, "primary": m_pr,
            "primary_paired": p_pr, "locked": m_lk,
            "locked_paired": p_lk, "head_to_head": h}


def main():
    conn = get_wta_connection()
    matches = load_matches_with_serve_wta(conn, end_year=2026)
    n_loaded = len(matches)
    max_date = max(m["tourney_date"] for m in matches)
    print(f"Matches loaded (to 2026, NO cutoff filter): {n_loaded}; "
          f"max tourney_date={max_date}", flush=True)
    assert max_date == _dt.date(2026, 11, 16), max_date
    weekly = WeeklyRankings.from_csv_glob(
        str(REPO_ROOT / "data" / "raw" / "tennis_wta"
            / "wta_rankings_*.csv"))
    print(f"Weekly rankings: {weekly.coverage()} "
          f"(files end {weekly.coverage()[3]}: H2 weekly features use "
          f"the latest ranking strictly before each match date)",
          flush=True)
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

    qual, qual_stats = load_chall_qual_matches(
        [WTA_QUAL_ITF_GLOB], end_date=D4_TEST_END_DATE)
    print(f"Chall/Qual matches loaded: kept={qual_stats['n_rows_kept']} "
          f"(read {qual_stats['n_rows_read']}, files "
          f"{qual_stats['n_files']}, dropped after {D4_TEST_END_DATE}: "
          f"{qual_stats['n_dropped_after_end_date']}); "
          f"levels={qual_stats['levels']}; dates {qual_stats['date_range']}",
          flush=True)
    # D4 selection read 57 files / 593,885 rows (through 2024); this
    # run must read 59 files / 624,475 rows (57 + the new 2025 file
    # 21,615 + the new 2026 file 8,975) and keep all of them.
    assert qual_stats["n_files"] == 59, qual_stats["n_files"]
    assert qual_stats["n_rows_read"] == 624475, qual_stats["n_rows_read"]
    assert qual_stats["n_rows_kept"] == 624475, qual_stats["n_rows_kept"]
    assert qual_stats["n_dropped_after_end_date"] == 0
    assert all(chall_qual_sort_key(qual[i]) <= chall_qual_sort_key(qual[i + 1])
               for i in range(len(qual) - 1)), "qual not sorted"

    rows, cov = build_rows_wta_d4(matches, dob, tour_mean_min, rankings, ioc,
                                  glicko, rd_threshold, rate_coefs,
                                  hand=hand, cpi=cpi, acepace=acepace,
                                  weekly=weekly, qual=qual)
    print(f"Rows built: {len(rows)}; qual fed={cov['d4_qual_fed']} "
          f"players={cov['d4_qual_players']} "
          f"skipped_walkover={cov['d4_qual_skipped_walkover']} "
          f"skipped_same={cov['d4_qual_skipped_same_player']}", flush=True)
    train_rows = [r for r in rows if r["split"] == "train"
                  and r["year"] >= 2016]
    train_rows_full = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "validate"]
    test_rows_all = [r for r in rows if r["split"] == "test"]
    print(f"Rows: train_fit_2016_2022={len(train_rows)} "
          f"(train full={len(train_rows_full)}) "
          f"validate={len(val_rows)} test_expanded={len(test_rows_all)}",
          flush=True)
    assert len(train_rows) == 16016, len(train_rows)
    assert len(val_rows) == 5089, len(val_rows)
    assert len(test_rows_all) == 4960, (
        f"expanded test rows {len(test_rows_all)} != 4960")

    # Split the expanded test by year/half via match dates.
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
    frozen_rows = [r for r in test_rows_all
                   if date_by_key[r["key"]] <= FROZEN_TEST_CUTOFF]
    print(f"Expanded test: 2025={len(test25)}, 2026H1={len(test26h1)}, "
          f"2026H2={len(test26h2)}, total={len(test_rows_all)}; "
          f"frozen window={len(frozen_rows)}", flush=True)
    assert len(test25) == 2427 and len(test26h1) == 1248, (
        len(test25), len(test26h1))
    assert len(test26h2) == 1285, len(test26h2)
    assert len(frozen_rows) == 3675, len(frozen_rows)
    assert len(test_rows_all) == len(test25) + len(test26h1) + len(test26h2)

    # --- GATE 1: identity vs the D1/D2 builder, cols 0-64 +
    # p_base, ALL rows. ---
    print("GATE 1: identity vs D1/D2 build_rows_wta (all rows) ...",
          flush=True)
    orig_rows, _orig_cov = build_rows_wta_d1d2(
        matches, dob, tour_mean_min, rankings, ioc,
        glicko, rd_threshold, rate_coefs,
        hand=hand, cpi=cpi, acepace=acepace, weekly=weekly)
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
        for c in range(65):
            d = abs(o["x"][c] - n["x"][c])
            if d > worst:
                worst = d
        worst_pbase = max(worst_pbase,
                          abs(o["p_base_winner"] - n["p_base_winner"]))
    print(f"  old columns 0-64: max |diff| = {worst:.3e}; "
          f"max |p_base_winner diff| = {worst_pbase:.3e}", flush=True)
    assert worst == 0.0, f"old columns MOVED vs D1/D2 ({worst:.3e})"
    assert worst_pbase == 0.0, "Elo baseline moved vs D1/D2"
    print("  GATE 1 PASSED", flush=True)

    # --- GATE 2: comparison vs the D4 selection pickle. Cols 0-64
    # + p_base + y must be bit-identical on all shared rows; the
    # chall col must be bit-identical on TRAIN rows. Validation /
    # test chall diffs are reported, not asserted (see header). ---
    print("GATE 2: comparison vs D4 selection pickle ...", flush=True)
    with open(OUT_DIR / "wta_rows_d1d2_d4_z10.pkl", "rb") as f:
        d4_rows = pickle.load(f)
    d4_by_key = {r["key"]: r for r in d4_rows}
    shared2 = sorted(set(d4_by_key) & set(new_by_key))
    print(f"  D4 pickle rows={len(d4_rows)}, shared={len(shared2)}",
          flush=True)
    assert len(shared2) == len(d4_rows), (
        f"D4 selection rows missing from rebuild: "
        f"{len(d4_rows) - len(shared2)}")
    chall_c = COL["chall_elo_diff"]
    worst2 = 0.0
    worst2_pbase = 0.0
    y_mismatch2 = 0
    chall_diff_by_split = {}
    for split_name, split_keys in (
            ("train", {r["key"] for r in train_rows_full}),
            ("validate", {r["key"] for r in val_rows}),
            ("test", {r["key"] for r in test_rows_all})):
        diffs = []
        for key in shared2:
            if key not in split_keys:
                continue
            d = abs(d4_by_key[key]["x"][chall_c]
                    - new_by_key[key]["x"][chall_c])
            if d > 0:
                diffs.append((d, key))
        chall_diff_by_split[split_name] = {
            "n_rows": sum(1 for k in shared2 if k in split_keys),
            "n_changed": len(diffs),
            "max_abs_diff": max((d for d, _ in diffs), default=0.0),
        }
    for key in shared2:
        s, n = d4_by_key[key], new_by_key[key]
        for c in range(65):
            d = abs(s["x"][c] - n["x"][c])
            if d > worst2:
                worst2 = d
        worst2_pbase = max(worst2_pbase,
                           abs(s["p_base_winner"] - n["p_base_winner"]))
        if s["y"] != n["y"]:
            y_mismatch2 += 1
    print(f"  old cols 0-64: max |diff| = {worst2:.3e}; "
          f"max |p_base diff| = {worst2_pbase:.3e}; "
          f"y mismatches = {y_mismatch2}", flush=True)
    print(f"  chall col vs D4 pickle by split: "
          f"{json.dumps(chall_diff_by_split)}", flush=True)
    assert worst2 == 0.0, f"old cols MOVED vs D4 pickle ({worst2:.3e})"
    assert worst2_pbase == 0.0, "Elo baseline moved vs D4 pickle"
    assert y_mismatch2 == 0, "labels differ vs D4 pickle"
    assert chall_diff_by_split["train"]["n_changed"] == 0, (
        "chall moved on TRAIN rows vs D4 pickle: "
        f"{chall_diff_by_split['train']}")
    print("  GATE 2 PASSED (old cols + train chall bit-identical; "
          "val/test chall diffs reported above)", flush=True)

    # --- GATE 3: chall_elo_diff independently recomputed on
    # sampled rows (random 60 across splits + split boundaries +
    # ALL 78 main matches dated 2024-12-30, the validation rows
    # whose qual feed changed). ---
    print("GATE 3: independent chall_elo_diff recompute ...", flush=True)
    by_key = {r["key"]: r for r in rows}
    rng = np.random.RandomState(0)
    idx = sorted(rng.choice(len(rows), size=60, replace=False).tolist())
    sample_rows = [rows[i] for i in idx]
    for split_rows in (train_rows_full, val_rows, test_rows_all):
        sample_rows += [split_rows[0], split_rows[-1]]
    dec30_keys = {(m["tourney_id"], m["match_num"]) for m in matches
                  if m["tourney_date"] == _dt.date(2024, 12, 30)}
    sample_keys = sorted({r["key"] for r in sample_rows} | dec30_keys)
    sample_keys = [k for k in sample_keys if k in by_key]
    recomputed = _chall_recompute(sample_keys, matches, qual)
    worst3 = 0.0
    for key in sample_keys:
        d = abs(recomputed[key] - by_key[key]["x"][chall_c])
        if d > worst3:
            worst3 = d
    print(f"  sampled rows={len(sample_keys)} (incl. "
          f"{len(dec30_keys)} Dec-30-2024 rows), "
          f"max |chall recompute diff| = {worst3:.3e}", flush=True)
    assert worst3 == 0.0, f"chall_elo_diff mismatch ({worst3:.3e})"
    print("  GATE 3 PASSED", flush=True)

    # --- GATE 4: no NaN/inf in any candidate column, any split. ---
    print("GATE 4: NaN/inf check ...", flush=True)
    for label, cols in (("primary-21", PRIMARY_COLS),
                        ("locked-20", LOCKED_COLS)):
        for split_name, split_rows in (("train_fit", train_rows),
                                       ("validate", val_rows),
                                       ("test_expanded", test_rows_all)):
            X = np.array([r["x"] for r in split_rows])[:, cols]
            assert np.isfinite(X).all(), (
                f"non-finite value in {label} cols, {split_name} split")
    print("  GATE 4 PASSED: all candidate columns finite on all splits",
          flush=True)

    # --- GATE 5a: primary 21-col refit reproduces D4. ---
    print("GATE 5a: primary 21-col refit ...", flush=True)
    clf_pr, scaler_pr = _fit(train_rows, PRIMARY_COLS, PRIMARY_C, PRIMARY_L1)
    p_pr_val = _p_winner_list(clf_pr, scaler_pr, val_rows, PRIMARY_COLS)
    val_pr = score_outcome(p_pr_val)["brier"]
    coef_pr = [float(c) for c in clf_pr.coef_[0]]
    max_coef_pr = max(abs(a - b) for a, b in zip(coef_pr, PRIMARY_COEF))
    print(f"  val Brier={val_pr:.6f} (D4 frozen {PRIMARY_VAL:.6f}, "
          f"diff {abs(val_pr - PRIMARY_VAL):.2e}), "
          f"max |coef diff|={max_coef_pr:.2e}", flush=True)
    assert abs(val_pr - PRIMARY_VAL) < 0.0005, (
        f"primary refit val Brier {val_pr:.6f} != D4 {PRIMARY_VAL:.6f}")
    assert max_coef_pr < 1e-6, (
        f"primary refit coef differs by {max_coef_pr:.2e}")
    print("  GATE 5a PASSED", flush=True)

    # --- GATE 5b: locked 20-col refit reproduces the frozen locked
    # model (validation). ---
    print("GATE 5b: locked 20-col refit ...", flush=True)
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
    print("  GATE 5b PASSED", flush=True)

    # --- Walkover split (B10): secondary sensitivity only. ---
    wo_keys = {(m["tourney_id"], m["match_num"]) for m in matches
               if parse_score(m.get("score"))[4]}
    wo_test = sum(1 for r in test_rows_all if r["key"] in wo_keys)
    wo_frozen = sum(1 for r in frozen_rows if r["key"] in wo_keys)
    print(f"Walkovers in expanded test: {wo_test} of "
          f"{len(test_rows_all)} (frozen window: {wo_frozen} of "
          f"{len(frozen_rows)})", flush=True)

    # --- SINGLE SCORING PASS: base, locked, primary on the
    # expanded test. Both windows are read off these lists. ---
    base_p_win = [r["p_base_winner"] for r in test_rows_all]
    lk_p_win = _p_winner_list(clf_lk, scaler_lk, test_rows_all, LOCKED_COLS)
    pr_p_win = _p_winner_list(clf_pr, scaler_pr, test_rows_all, PRIMARY_COLS)
    idx_all = list(range(len(test_rows_all)))
    idx_frozen = [i for i, r in enumerate(test_rows_all)
                  if date_by_key[r["key"]] <= FROZEN_TEST_CUTOFF]
    idx_25 = [i for i, r in enumerate(test_rows_all) if r["year"] == 2025]
    idx_h1 = [i for i, r in enumerate(test_rows_all)
              if r["year"] == 2026
              and date_by_key[r["key"]] <= FROZEN_TEST_CUTOFF]
    idx_h2 = [i for i, r in enumerate(test_rows_all)
              if r["year"] == 2026
              and date_by_key[r["key"]] > FROZEN_TEST_CUTOFF]
    assert len(idx_frozen) == 3675 and len(idx_all) == 4960
    assert len(idx_25) == 2427 and len(idx_h1) == 1248
    assert len(idx_h2) == 1285

    print("EXPANDED TEST (unfiltered, single pass):", flush=True)
    win_all = _score_window("supplementary 2025+full-2026", idx_all,
                            base_p_win, lk_p_win, pr_p_win)
    print("FROZEN TEST (unfiltered, same pass):", flush=True)
    win_frozen = _score_window("frozen 2025+2026H1", idx_frozen,
                               base_p_win, lk_p_win, pr_p_win)
    by_year = {
        "2025": _score_window("2025", idx_25, base_p_win, lk_p_win, pr_p_win),
        "2026H1": _score_window("2026H1", idx_h1, base_p_win, lk_p_win,
                                pr_p_win),
        "2026H2": _score_window("2026H2", idx_h2, base_p_win, lk_p_win,
                                pr_p_win),
    }

    # --- SANITY GATES: the locked model scored through this
    # pipeline must reproduce its frozen locked-test numbers on
    # BOTH windows. If either fails, the candidate numbers are NOT
    # delivered: abort without writing the candidate output. ---
    frozen_brier = LOCKED_FROZEN_TEST["model"]["brier"]
    frozen_paired = LOCKED_FROZEN_TEST["paired"]
    supp_brier = LOCKED_SUPP_TEST["model20"]["brier"]
    supp_paired = LOCKED_SUPP_TEST["model20_paired"]
    diffs = {
        "frozen_brier": abs(win_frozen["locked"]["brier"] - frozen_brier),
        "frozen_D": abs(win_frozen["locked_paired"]["D"]
                        - frozen_paired["D"]),
        "frozen_z": abs(win_frozen["locked_paired"]["z"]
                        - frozen_paired["z"]),
        "supp_brier": abs(win_all["locked"]["brier"] - supp_brier),
        "supp_D": abs(win_all["locked_paired"]["D"] - supp_paired["D"]),
        "supp_z": abs(win_all["locked_paired"]["z"] - supp_paired["z"]),
    }
    print(f"SANITY GATES: frozen locked Brier="
          f"{win_frozen['locked']['brier']:.6f} (frozen {frozen_brier:.6f}, "
          f"diff {diffs['frozen_brier']:.2e}); supplementary locked Brier="
          f"{win_all['locked']['brier']:.6f} (frozen {supp_brier:.6f}, "
          f"diff {diffs['supp_brier']:.2e})", flush=True)
    if not (diffs["frozen_brier"] < 1e-9 and diffs["frozen_D"] < 1e-12
            and diffs["frozen_z"] < 1e-9 and diffs["supp_brier"] < 1e-9
            and diffs["supp_D"] < 1e-12 and diffs["supp_z"] < 1e-9):
        failure = {
            "status": "SANITY_GATE_FAILED",
            "model": "D4 WTA locked test aborted: locked 20-col did "
                     "not reproduce its frozen locked-test numbers "
                     "through this pipeline",
            "locked_recomputed": {
                "frozen": {"brier": win_frozen["locked"]["brier"],
                           "paired": win_frozen["locked_paired"]},
                "supplementary": {"brier": win_all["locked"]["brier"],
                                  "paired": win_all["locked_paired"]}},
            "locked_frozen": {
                "frozen": {"brier": frozen_brier, "paired": frozen_paired},
                "supplementary": {"brier": supp_brier,
                                  "paired": supp_paired}},
            "diffs": diffs,
            "note": "Candidate test numbers were computed in the "
                    "same pass but are NOT reported: investigate the "
                    "rebuild difference before any evaluation.",
        }
        (OUT_DIR / "locked_test_d4_wta_FAILURE.json").write_text(
            json.dumps(failure, indent=1))
        raise SystemExit(
            "SANITY GATE FAILED: locked 20-col did not reproduce "
            "frozen locked-test numbers; see "
            "locked_test_d4_wta_FAILURE.json; candidate numbers withheld")
    print("  SANITY GATES PASSED: locked 20-col reproduces 0.212093 "
          "(frozen) and 0.212190 (supplementary)", flush=True)

    # --- Independent verification of the primary test numbers
    # (both windows). ---
    for label, idx in (("frozen", idx_frozen), ("supplementary", idx_all)):
        ind_brier = _brier_independent([pr_p_win[i] for i in idx])
        ind_paired = _paired_independent([pr_p_win[i] for i in idx],
                                         [base_p_win[i] for i in idx])
        win = win_frozen if label == "frozen" else win_all
        ind_h2h = _paired_independent([pr_p_win[i] for i in idx],
                                      [lk_p_win[i] for i in idx])
        print(f"Independent cross-check ({label}): primary Brier="
              f"{ind_brier:.16f} (selection-path "
              f"{win['primary']['brier']:.16f}); "
              f"|diff|={abs(win['primary']['brier'] - ind_brier):.3e}",
              flush=True)
        assert abs(win["primary"]["brier"] - ind_brier) < 1e-9
        assert abs(ind_paired["D"] - win["primary_paired"]["D"]) < 1e-12
        assert abs(ind_paired["z"] - win["primary_paired"]["z"]) < 1e-9
        assert abs(ind_h2h["D"] - win["head_to_head"]["D"]) < 1e-12
        assert abs(ind_h2h["z"] - win["head_to_head"]["z"]) < 1e-9
        win["independent_verification"] = {
            "independent_brier": ind_brier,
            "independent_paired_vs_baseline": ind_paired,
            "independent_head_to_head": ind_h2h,
        }
    print("  independent test Brier + paired D/z agree: OK", flush=True)

    # --- Secondary sensitivities: WO-filtered (same pass). ---
    def _wo_filtered(label, idx):
        idx_nf = [i for i in idx if test_rows_all[i]["key"] not in wo_keys]
        b = score_outcome([base_p_win[i] for i in idx_nf])
        m = score_outcome([pr_p_win[i] for i in idx_nf])
        p = _paired_vs_baseline([pr_p_win[i] for i in idx_nf],
                                [base_p_win[i] for i in idx_nf])
        mlk = score_outcome([lk_p_win[i] for i in idx_nf])
        plk = _paired_vs_baseline([lk_p_win[i] for i in idx_nf],
                                  [base_p_win[i] for i in idx_nf])
        print(f"  WO-filtered {label} (secondary): n={len(idx_nf)} "
              f"baseline={b['brier']:.6f} primary={m['brier']:.6f} "
              f"D={p['D']:.6f} z={p['z']:.4f}", flush=True)
        return {"n": len(idx_nf),
                "excluded_walkovers": len(idx) - len(idx_nf),
                "baseline_brier": b["brier"], "primary_brier": m["brier"],
                "primary_paired": p, "locked_brier": mlk["brier"],
                "locked_paired": plk,
                "note": "secondary sensitivity only; primary is "
                        "unfiltered"}
    wo_frozen_out = _wo_filtered("frozen", idx_frozen)
    wo_all_out = _wo_filtered("supplementary", idx_all)

    # --- Market gap (closing) on the expanded test. ---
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
        p_win_m = [pr_p_win[test_pos[k]] for k in keys]
        p_win_b = [base_p_win[test_pos[k]] for k in keys]
        p_win_lk = [lk_p_win[test_pos[k]] for k in keys]
        mkt = [matched_keys[k] for k in keys]
        market["primary_vs_pinnacle_closing"] = paired_diff(p_win_m, mkt)
        market["baseline_vs_pinnacle_closing"] = paired_diff(p_win_b, mkt)
        market["locked_vs_pinnacle_closing"] = paired_diff(p_win_lk, mkt)
        print(f"  market closing (n={len(keys)}): primary vs Pinnacle "
              f"D={market['primary_vs_pinnacle_closing']['D']:.6f}; "
              f"baseline vs Pinnacle "
              f"D={market['baseline_vs_pinnacle_closing']['D']:.6f}; "
              f"locked vs Pinnacle "
              f"D={market['locked_vs_pinnacle_closing']['D']:.6f}",
              flush=True)

    # --- Weekly + chall coverage on H2 rows (staleness reporting):
    # weekly files end 2026-06-08; qual files end 2026-06-02. ---
    h2_rows = [test_rows_all[i] for i in idx_h2]
    h1_rows = [test_rows_all[i] for i in idx_h1]
    cov_h = {}
    for name in ("weekly_logrank_diff", "weekly_logpoints_diff",
                 "chall_elo_diff"):
        c = COL[name]
        cov_h[name] = {
            "nonzero_h2": sum(1 for r in h2_rows if r["x"][c] != 0.0),
            "n_h2": len(h2_rows),
            "nonzero_h1": sum(1 for r in h1_rows if r["x"][c] != 0.0),
            "n_h1": len(h1_rows),
        }
    print(f"  H2 coverage: {json.dumps(cov_h)}", flush=True)

    out = {
        "model": ("D4 WTA locked test, ONE SHOT (Au Dec 31 2026): "
                  "PRIMARY candidate = locked 20-col + chall_elo_diff "
                  "(21 cols), C=1.0 l1=0.0, no intercept; rows built "
                  "ONCE from source with the D4 builder to 2026-11-16, "
                  "qual fed to 2026-12-31 (new 2025/2026 qual_itf "
                  "files from the HuggingFace mirror). Frozen window "
                  "(2025 + 2026H1, n=3,675) and supplementary expanded "
                  "window (2025 + full 2026, n=4,960) scored from the "
                  "same single set of predictions."),
        "primary_columns": PRIMARY_NAMES,
        "locked_columns": LOCKED_NAMES,
        "gates": {
            "identity_vs_d1d2_old_cols_0_64": {"max_abs_diff": worst,
                                               "max_pbase_diff": worst_pbase,
                                               "passed": True},
            "comparison_vs_d4_pickle": {
                "old_cols_0_64_max_abs_diff": worst2,
                "max_pbase_diff": worst2_pbase,
                "y_mismatches": y_mismatch2,
                "chall_by_split": chall_diff_by_split,
                "passed": True},
            "chall_independent_recompute": {
                "sampled_rows": len(sample_keys),
                "max_abs_diff": worst3, "passed": True},
            "finite_check": "passed",
            "refit_primary_21col": {"val_brier": val_pr,
                                    "frozen_val_brier": PRIMARY_VAL,
                                    "max_coef_diff": max_coef_pr,
                                    "passed": True},
            "refit_locked_20col": {"val_brier": val_lk,
                                   "frozen_val_brier": LOCKED_VAL,
                                   "max_coef_diff": max_coef_lk,
                                   "passed": True},
            "sanity_locked_test_reproduction": {
                "frozen_brier_diff": diffs["frozen_brier"],
                "supplementary_brier_diff": diffs["supp_brier"],
                "passed": True},
        },
        "validation": {
            "primary_21col": {"val_brier": val_pr, "coef": coef_pr,
                              "paired_vs_baseline":
                                  _paired_vs_baseline(
                                      p_pr_val,
                                      [r["p_base_winner"]
                                       for r in val_rows])},
            "locked_20col": {"val_brier": val_lk, "coef": coef_lk},
            "baseline_val_brier": 0.2180210612735569,
        },
        "test_frozen": {"n": len(idx_frozen), "n_2025": len(test25),
                        "n_2026H1": len(test26h1),
                        "baseline": win_frozen["baseline"],
                        "primary": win_frozen["primary"],
                        "primary_paired": win_frozen["primary_paired"],
                        "locked_same_rows": {
                            "model": win_frozen["locked"],
                            "paired": win_frozen["locked_paired"]},
                        "head_to_head_primary_minus_locked":
                            win_frozen["head_to_head"],
                        "adoption_line_z_le_minus_0.84":
                            bool(win_frozen["primary_paired"]["z"]
                                 <= ADOPTION_Z),
                        "primary_passes_adoption_line":
                            bool(win_frozen["primary_paired"]["z"]
                                 <= ADOPTION_Z),
                        "independent_verification":
                            win_frozen["independent_verification"],
                        "wo_filtered_secondary": wo_frozen_out},
        "test_supplementary": {"n": len(idx_all), "n_2025": len(test25),
                               "n_2026H1": len(test26h1),
                               "n_2026H2": len(test26h2),
                               "baseline": win_all["baseline"],
                               "primary": win_all["primary"],
                               "primary_paired": win_all["primary_paired"],
                               "locked_same_rows": {
                                   "model": win_all["locked"],
                                   "paired": win_all["locked_paired"]},
                               "head_to_head_primary_minus_locked":
                                   win_all["head_to_head"],
                               "adoption_line_z_le_minus_0.84":
                                   bool(win_all["primary_paired"]["z"]
                                        <= ADOPTION_Z),
                               "primary_passes_adoption_line":
                                   bool(win_all["primary_paired"]["z"]
                                        <= ADOPTION_Z),
                               "independent_verification":
                                   win_all["independent_verification"],
                               "wo_filtered_secondary": wo_all_out},
        "by_year": by_year,
        "market": market,
        "coverage_h2_vs_h1": cov_h,
        "qual_feed": {"glob": WTA_QUAL_ITF_GLOB,
                      "end_date": str(D4_TEST_END_DATE),
                      "stats": qual_stats,
                      "note": "Qual files end 2026-06-02 (latest "
                              "available from the mirror); H2-2026 "
                              "chall_elo_diff freezes at the June "
                              "state. Same class of staleness as the "
                              "weekly rankings (end 2026-06-08)."},
        "prob_lists": {
            "keys": [r["key"] for r in test_rows_all],
            "years": [r["year"] for r in test_rows_all],
            "tourney_date": [str(date_by_key[r["key"]])
                             for r in test_rows_all],
            "base_p_winner": base_p_win,
            "locked_p_winner": lk_p_win,
            "primary_p_winner": pr_p_win,
        },
    }
    (OUT_DIR / "locked_test_d4_wta.json").write_text(
        json.dumps(out, indent=1))
    print("wrote scripts/backtest/outputs/locked_test_d4_wta.json "
          "(all frozen locked-test files untouched)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
