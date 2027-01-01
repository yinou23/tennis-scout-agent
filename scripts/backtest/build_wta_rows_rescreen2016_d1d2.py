#!/usr/bin/env python3
"""D3b step 1 (Phase D, 2026-12-30): rebuild the WTA rows with the
D1/D2 features -- WITHOUT running forward selection (D3b) or any
validation/locked-test scoring.

- Walk-forward states (Elo, serve, fatigue, clutch, ...) are built
  from the FULL history (2001+) via build_rows_wta, exactly as in
  run_logreg_wta_rescreen2016_d1d2.py -- no cold-start.
- The fit set is restricted to train rows with year >= 2016; validation
  stays 2023-2024 (n=5,089). The TEST set is restricted to the FROZEN
  locked test: 2025 + 2026H1, matches to 2026-05-25 (n=3,675).
  Matches after the cutoff are dropped BEFORE the walk (the DB now
  runs to 2026-11-16; the 1,285 post-cutoff 2026 rows are NOT built).
- New D1/D2 columns (indices 59-64): acute_rest_diff,
  layoff_logdays_diff, games7_clean_diff, games14_clean_diff,
  weekly_logrank_diff, weekly_logpoints_diff. The old columns
  (0-58) must be BIT-IDENTICAL to the D3a pickle: this script
  checks that (max |diff| per old column over shared keys) and
  FAILS if any old column moved -- the two-FatigueState split is
  what guarantees it.
- Reports serve coverage before vs after the filter, raw-match level
  and row level, plus per-split coverage of the six new columns.

Writes:
  scripts/backtest/outputs/wta_rows_rescreen2016_d1d2.pkl
  scripts/backtest/outputs/d3b_rescreen2016_d1d2.json
Does NOT run selection, does NOT score validation, does NOT touch
the locked test, does NOT commit.
"""

import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from features import WeeklyRankings  # noqa: E402
from glicko import compute_glicko_features  # noqa: E402
from logreg import tour_mean_minutes  # noqa: E402
from run_logreg_wta_rescreen2016_d1d2 import (  # noqa: E402
    COL,
    FROZEN_TEST_CUTOFF,
    NEW_D1D2_COLS,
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

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"
MIN_TRAIN_YEAR = 2016
D3A_PICKLE = OUT_DIR / "wta_rows_rescreen2016.pkl"


def main():
    conn = get_wta_connection()
    matches = load_matches_with_serve_wta(conn, end_year=2026)
    n_loaded = len(matches)
    matches = [m for m in matches
               if m["tourney_date"] <= FROZEN_TEST_CUTOFF]
    print(f"Matches loaded (to 2026): {n_loaded}; after frozen "
          f"cutoff {FROZEN_TEST_CUTOFF}: {len(matches)} "
          f"(dropped {n_loaded - len(matches)} post-cutoff matches)",
          flush=True)
    weekly = WeeklyRankings.from_csv_glob(
        str(REPO_ROOT / "data" / "raw" / "tennis_wta"
            / "wta_rankings_*.csv"))
    print(f"Weekly rankings: {weekly.coverage()} "
          f"(dup keys dropped: {weekly.n_dup_keys_dropped}, "
          f"dup rows dropped: {weekly.n_dup_rows_dropped})", flush=True)
    dob = load_dob_wta(conn)
    rankings = load_year_end_rankings_wta(conn)
    ioc = load_ioc_wta(conn)
    hand = load_hand_wta(conn)
    cpi = load_cpi_wta()
    acepace = load_acepace_wta()
    tour_mean_min = tour_mean_minutes(matches)
    print(f"Matches kept: {len(matches)}; "
          f"tour mean minutes = {tour_mean_min:.1f}", flush=True)

    glicko = compute_glicko_features(matches)
    rd_threshold = rd_median_threshold(matches, glicko)
    print(f"RD gate threshold = {rd_threshold:.1f}", flush=True)

    rate_coefs, n_snap = fit_elo_implied_rates_wta(matches)
    print(f"Elo-implied rates fit on {n_snap} train player snapshots",
          flush=True)

    rows, cov = build_rows_wta(matches, dob, tour_mean_min, rankings, ioc,
                               glicko, rd_threshold, rate_coefs,
                               hand=hand, cpi=cpi, acepace=acepace,
                               weekly=weekly)
    train_full = [r for r in rows if r["split"] == "train"]
    train_2016 = [r for r in train_full if r["year"] >= MIN_TRAIN_YEAR]
    val_rows = [r for r in rows if r["split"] == "validate"]
    test_rows = [r for r in rows if r["split"] == "test"]
    print(f"Rows: train_2001_2022={len(train_full)} "
          f"train_2016_2022={len(train_2016)} "
          f"validate_2023_2024={len(val_rows)} "
          f"test_2025_2026H1_frozen={len(test_rows)} (built, never read here)",
          flush=True)
    assert len(train_2016) == 16016, len(train_2016)
    assert len(val_rows) == 5089, len(val_rows)
    assert len(test_rows) == 3675, (
        f"frozen test rows {len(test_rows)} != 3675")
    test25 = sum(1 for r in test_rows if r["year"] == 2025)
    test26 = sum(1 for r in test_rows if r["year"] == 2026)
    print(f"  frozen test split: 2025={test25}, 2026H1={test26}",
          flush=True)
    assert (test25, test26) == (2427, 1248), (test25, test26)

    # --- Identity check vs the D3a pickle: old columns (0-58) and
    # the Elo baseline probability must be bit-identical on every
    # shared row key. Any movement means the rebuild changed an old
    # builder (the two-FatigueState split is supposed to prevent
    # exactly that) -- fail loudly instead of selecting on moved
    # features.
    old_rows = pickle.load(open(D3A_PICKLE, "rb"))
    old_by_key = {r["key"]: r for r in old_rows}
    new_by_key = {r["key"]: r for r in rows}
    shared = sorted(set(old_by_key) & set(new_by_key),
                    key=lambda k: (old_by_key[k]["year"], k))
    dropped = sorted(set(old_by_key) - set(new_by_key))
    added = sorted(set(new_by_key) - set(old_by_key))
    print(f"Identity check vs D3a pickle: shared rows={len(shared)}, "
          f"dropped (post-cutoff)={len(dropped)}, added={len(added)}",
          flush=True)
    assert not added, f"unexpected new row keys: {added[:5]}"
    assert len(dropped) == 1285, (
        f"dropped rows {len(dropped)} != 1285 post-cutoff 2026 rows")
    max_diff = {c: 0.0 for c in range(59)}
    max_pbase_diff = 0.0
    for key in shared:
        o, n = old_by_key[key], new_by_key[key]
        assert len(o["x"]) == 59 and len(n["x"]) == 65, (
            key, len(o["x"]), len(n["x"]))
        for c in range(59):
            d = abs(o["x"][c] - n["x"][c])
            if d > max_diff.get(c, 0.0):
                max_diff[c] = d
        max_pbase_diff = max(max_pbase_diff,
                             abs(o["p_base_winner"] - n["p_base_winner"]))
    worst = max(max_diff.values())
    print(f"  old columns 0-58: max |diff| over {len(shared)} shared "
          f"rows = {worst:.3e} (worst column: "
          f"{max(max_diff, key=max_diff.get)}); "
          f"max |p_base_winner diff| = {max_pbase_diff:.3e}", flush=True)
    assert worst == 0.0, (
        f"old columns MOVED vs D3a (max |diff| {worst:.3e}); "
        f"rebuild is not a clean extension")
    assert max_pbase_diff == 0.0, (
        f"Elo baseline moved vs D3a ({max_pbase_diff:.3e})")

    # Raw-match serve coverage by year band.
    bands = [(2001, 2010), (2011, 2015), (2016, 2022), (2023, 2024)]
    raw_cov = {}
    for lo, hi in bands:
        bm = [m for m in matches if lo <= m["tourney_date"].year <= hi]
        n_sv = sum(1 for m in bm if m.get("w_sv_gms") is not None)
        n_bp = sum(1 for m in bm if m.get("w_bp_faced") is not None)
        raw_cov[f"{lo}-{hi}"] = {
            "n_matches": len(bm),
            "w_sv_gms_present": n_sv,
            "w_sv_gms_share": (n_sv / len(bm) if bm else None),
            "w_bp_faced_present": n_bp,
            "w_bp_faced_share": (n_bp / len(bm) if bm else None),
        }
        print(f"  raw serve coverage {lo}-{hi}: w_sv_gms "
              f"{n_sv}/{len(bm)} ({n_sv / len(bm):.1%}) w_bp_faced "
              f"{n_bp}/{len(bm)} ({n_bp / len(bm):.1%})", flush=True)

    # Row-level serve coverage in train rows, before vs after filter.
    def _row_serve_cov(rs):
        n = len(rs)
        h = sum(1 for r in rs if r["x"][COL["hold_diff"]] != 0.0)
        b = sum(1 for r in rs if r["x"][COL["break_diff"]] != 0.0)
        return {"n": n, "hold_diff_nonzero": h,
                "hold_diff_share": h / n if n else None,
                "break_diff_nonzero": b,
                "break_diff_share": b / n if n else None}

    row_cov_before = _row_serve_cov(train_full)
    row_cov_after = _row_serve_cov(train_2016)
    for label, c in (("2001-2022", row_cov_before),
                     ("2016-2022", row_cov_after)):
        print(f"  row serve coverage train {label}: hold_diff nonzero "
              f"{c['hold_diff_nonzero']}/{c['n']} ({c['hold_diff_share']:.1%}), "
              f"break_diff nonzero {c['break_diff_nonzero']}/{c['n']} "
              f"({c['break_diff_share']:.1%})", flush=True)

    # Per-split coverage of the six new D1/D2 columns (nonzero
    # share) + value ranges, so a dead or degenerate new column is
    # visible before selection.
    def _new_col_cov(rs):
        out = {}
        for name in NEW_D1D2_COLS:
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

    splits = {"train_2016_2022": train_2016,
              "validate_2023_2024": val_rows,
              "test_2025_2026H1_frozen": test_rows}
    new_cov = {}
    for label, rs in splits.items():
        new_cov[label] = _new_col_cov(rs)
        print(f"  new-feature coverage {label}: " + "; ".join(
            f"{name} {new_cov[label][name]['nonzero']}/{len(rs)} "
            f"({new_cov[label][name]['nonzero_share']:.1%}, "
            f"[{new_cov[label][name]['min']:.3g}, "
            f"{new_cov[label][name]['max']:.3g}])"
            for name in NEW_D1D2_COLS), flush=True)

    rows_cache = OUT_DIR / "wta_rows_rescreen2016_d1d2.pkl"
    OUT_DIR.mkdir(exist_ok=True)
    with open(rows_cache, "wb") as f:
        pickle.dump(rows, f)
    print(f"Cached {len(rows)} rows -> {rows_cache}", flush=True)

    out = {
        "step": "D3b-rebuild",
        "min_train_year": MIN_TRAIN_YEAR,
        "frozen_test_cutoff": str(FROZEN_TEST_CUTOFF),
        "note": ("Walk-forward states built from full history (2001+); "
                 "only the rows USED TO FIT are restricted to 2016+. "
                 "Test set restricted to the FROZEN locked test "
                 "(2025 + 2026H1, data to 2026-05-25, n=3,675): "
                 "post-cutoff matches dropped before the walk. "
                 "Old columns 0-58 verified bit-identical to the D3a "
                 "pickle on all shared rows. No selection, no "
                 "validation scoring, no locked test."),
        "row_counts": {
            "train_2001_2022": len(train_full),
            "train_2016_2022": len(train_2016),
            "validate_2023_2024": len(val_rows),
            "test_2025_2026H1_frozen": len(test_rows),
            "test_2025": test25,
            "test_2026H1": test26,
            "total_rows": len(rows),
        },
        "identity_check_vs_d3a": {
            "d3a_pickle": str(D3A_PICKLE),
            "shared_rows": len(shared),
            "dropped_post_cutoff_rows": len(dropped),
            "added_rows": len(added),
            "max_abs_diff_old_columns_0_58": worst,
            "max_abs_diff_p_base_winner": max_pbase_diff,
        },
        "serve_coverage_raw_matches_by_band": raw_cov,
        "serve_coverage_train_rows_before_filter_2001_2022": row_cov_before,
        "serve_coverage_train_rows_after_filter_2016_2022": row_cov_after,
        "new_feature_coverage_by_split": new_cov,
        "validation_coverage": cov,
        "weekly_rankings": {
            "source": "data/raw/tennis_wta/wta_rankings_*.csv",
            "coverage": [str(v) if v is not None else None
                         for v in weekly.coverage()],
            "dup_keys_dropped": weekly.n_dup_keys_dropped,
            "dup_rows_dropped": weekly.n_dup_rows_dropped,
        },
        "rd_threshold": rd_threshold,
        "rate_coefs": {k: [float(a), float(b)]
                       for k, (a, b) in rate_coefs.items()},
        "rate_fit_n_players": n_snap,
        "rows_pickle": str(rows_cache),
    }
    out_path = OUT_DIR / "d3b_rescreen2016_d1d2.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
