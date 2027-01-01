#!/usr/bin/env python3
"""D3a ONLY (Phase D, 2026-12-30): rebuild the WTA training data with the
serve-complete filter -- WITHOUT running forward selection (D3b) or any
validation/locked-test scoring.

- Walk-forward states (Elo, serve, fatigue, clutch, ...) are built from
  the FULL history (2001+) via build_rows_wta, exactly as in
  run_logreg_wta.py -- no cold-start.
- The fit set is restricted to train rows with year >= 2016; validation
  stays 2023-2024 (n=5,089). The restriction is recorded here, not
  applied to the cached rows: the pickle holds ALL rows (train /
  validate / test, all splits) exactly as the full runner would write
  it, so a later D3b run can reuse it.
- Reports serve coverage before vs after the filter, raw-match level
  (w_sv_gms / w_bp_faced present, by year band -- checks Carbon's
  claim: 0.0% 2001-2010, 11.9% 2011-2015, 94.4-97.6% 2016-2024) and
  row level (hold_diff / break_diff non-zero share in train rows).

Writes:
  scripts/backtest/outputs/wta_rows_rescreen2016.pkl
  scripts/backtest/outputs/d3a_rescreen2016.json
Does NOT run selection, does NOT score validation, does NOT touch
the locked test, does NOT commit.
"""

import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from glicko import compute_glicko_features  # noqa: E402
from logreg import tour_mean_minutes  # noqa: E402
from run_logreg_wta_rescreen2016 import (  # noqa: E402
    COL,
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


def main():
    conn = get_wta_connection()
    matches = load_matches_with_serve_wta(conn, end_year=2026)
    dob = load_dob_wta(conn)
    rankings = load_year_end_rankings_wta(conn)
    ioc = load_ioc_wta(conn)
    hand = load_hand_wta(conn)
    cpi = load_cpi_wta()
    acepace = load_acepace_wta()
    tour_mean_min = tour_mean_minutes(matches)
    print(f"Matches loaded (to 2026): {len(matches)}; "
          f"tour mean minutes = {tour_mean_min:.1f}", flush=True)

    glicko = compute_glicko_features(matches)
    rd_threshold = rd_median_threshold(matches, glicko)
    print(f"RD gate threshold = {rd_threshold:.1f}", flush=True)

    rate_coefs, n_snap = fit_elo_implied_rates_wta(matches)
    print(f"Elo-implied rates fit on {n_snap} train player snapshots",
          flush=True)

    rows, cov = build_rows_wta(matches, dob, tour_mean_min, rankings, ioc,
                               glicko, rd_threshold, rate_coefs,
                               hand=hand, cpi=cpi, acepace=acepace)
    train_full = [r for r in rows if r["split"] == "train"]
    train_2016 = [r for r in train_full if r["year"] >= MIN_TRAIN_YEAR]
    val_rows = [r for r in rows if r["split"] == "validate"]
    test_rows = [r for r in rows if r["split"] == "test"]
    print(f"Rows: train_2001_2022={len(train_full)} "
          f"train_2016_2022={len(train_2016)} "
          f"validate_2023_2024={len(val_rows)} "
          f"test_2025_2026={len(test_rows)} (built, never read here)",
          flush=True)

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

    rows_cache = OUT_DIR / "wta_rows_rescreen2016.pkl"
    OUT_DIR.mkdir(exist_ok=True)
    with open(rows_cache, "wb") as f:
        pickle.dump(rows, f)
    print(f"Cached {len(rows)} rows -> {rows_cache}", flush=True)

    out = {
        "step": "D3a",
        "min_train_year": MIN_TRAIN_YEAR,
        "note": ("Walk-forward states built from full history (2001+); "
                 "only the rows USED TO FIT are restricted to 2016+. "
                 "No selection, no validation scoring, no locked test."),
        "row_counts": {
            "train_2001_2022": len(train_full),
            "train_2016_2022": len(train_2016),
            "validate_2023_2024": len(val_rows),
            "test_2025_2026": len(test_rows),
            "total_rows": len(rows),
        },
        "serve_coverage_raw_matches_by_band": raw_cov,
        "serve_coverage_train_rows_before_filter_2001_2022": row_cov_before,
        "serve_coverage_train_rows_after_filter_2016_2022": row_cov_after,
        "validation_coverage": cov,
        "rd_threshold": rd_threshold,
        "rate_coefs": {k: [float(a), float(b)]
                       for k, (a, b) in rate_coefs.items()},
        "rate_fit_n_players": n_snap,
        "rows_pickle": str(rows_cache),
    }
    out_path = OUT_DIR / "d3a_rescreen2016.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
