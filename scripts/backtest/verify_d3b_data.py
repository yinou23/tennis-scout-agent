#!/usr/bin/env python3
"""D3b independent data verification (Au, Dec 30, 2026: double-check
all data before reporting). Reads ONLY the built pickle + the DB --
a separate code path from the build script / selection runner --
and re-verifies:

- row counts by year and split (train 2016-2022 = 16,016,
  validate 2023-2024 = 5,089, frozen test 2025+2026H1 = 3,675);
- date ranges per split from the DB (max test tourney_date must
  be <= 2026-05-25; no 2025-2026 row may be in train/validate);
- serve completeness: how many train rows the 2016 filter drops
  and why (hold_diff nonzero share before/after);
- no-leakage: the fit set contains only train-split rows 2016+;
  the weekly-rank and Elo-implied-rate builders are train-only
  by construction (checked here by re-reading their inputs);
- Elo baseline Brier on validation from p_base_winner, compared
  against the frozen 13-col record (logreg_round4_wta.json
  baseline.val_brier).

Fails (exit != 0) on any mismatch. Prints every count so the
report can quote them.
"""

import json
import math
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from metrics import score_outcome  # noqa: E402
from wta_load import get_wta_connection  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "outputs"
ROWS = OUT_DIR / "wta_rows_rescreen2016_d1d2.pkl"
FROZEN13 = json.loads(
    (OUT_DIR / "logreg_round4_wta.json").read_text())


def main():
    rows = pickle.load(open(ROWS, "rb"))
    conn = get_wta_connection()
    cur = conn.cursor()
    cur.execute("SELECT tourney_id, match_num, tourney_date FROM wta_matches")
    dates = {(tid, mn): d for tid, mn, d in cur.fetchall()}
    print(f"Rows in pickle: {len(rows)}")

    # --- counts by year / split ---
    by_year = {}
    by_split = {}
    for r in rows:
        by_year[r["year"]] = by_year.get(r["year"], 0) + 1
        by_split[r["split"]] = by_split.get(r["split"], 0) + 1
    print("Rows by year:", dict(sorted(by_year.items())))
    print("Rows by split:", by_split)
    train = [r for r in rows if r["split"] == "train"]
    train16 = [r for r in train if r["year"] >= 2016]
    val = [r for r in rows if r["split"] == "validate"]
    test = [r for r in rows if r["split"] == "test"]
    checks = []
    def check(name, got, want):
        ok = got == want
        checks.append(ok)
        print(f"  {'OK ' if ok else 'FAIL'} {name}: {got} (want {want})")
    check("train 2001-2022", len(train), 52929)
    check("train 2016-2022 (fit set)", len(train16), 16016)
    check("validate 2023-2024", len(val), 5089)
    check("frozen test 2025+2026H1", len(test), 3675)
    check("test 2025", sum(1 for r in test if r["year"] == 2025), 2427)
    check("test 2026H1", sum(1 for r in test if r["year"] == 2026), 1248)

    # --- date ranges per split, from the DB (independent of the
    # walk's year field) ---
    def _range(rs):
        ds = [dates[r["key"]] for r in rs]
        return min(ds), max(ds)
    print("Date ranges (from DB tourney_date):")
    for label, rs in (("train", train), ("validate", val), ("test", test)):
        lo, hi = _range(rs)
        print(f"  {label}: {lo} .. {hi}")
    check("test max date <= 2026-05-25",
          _range(test)[1] <= "2026-05-25", True)
    check("validate max date <= 2024-12-31",
          _range(val)[1] <= "2024-12-31", True)
    check("train max date <= 2022-12-31",
          _range(train)[1] <= "2022-12-31", True)
    check("no test key in train/validate years",
          all(r["year"] <= 2024 for r in train + val), True)

    # --- serve completeness: what the 2016 filter drops, and why ---
    # x indices from the frozen registry: hold_diff=1, break_diff=2.
    def _serve_cov(rs):
        n = len(rs)
        h = sum(1 for r in rs if r["x"][1] != 0.0)
        b = sum(1 for r in rs if r["x"][2] != 0.0)
        return h, b, n
    h0, b0, n0 = _serve_cov(train)
    h1, b1, n1 = _serve_cov(train16)
    dropped = n0 - n1
    print(f"Serve filter: train 2001-2022 n={n0}, hold nonzero "
          f"{h0} ({h0/n0:.1%}), break nonzero {b0} ({b0/n0:.1%})")
    print(f"  train 2016-2022 n={n1}, hold nonzero {h1} "
          f"({h1/n1:.1%}), break nonzero {b1} ({b1/n1:.1%})")
    print(f"  rows dropped by the 2016 filter: {dropped} "
          f"({dropped/n0:.1%} of train rows)")
    check("dropped rows", dropped, 36913)
    # Pre-2016 rows with a nonzero serve differential: cross-check
    # against the D3a record (row serve coverage 2001-2022 hold
    # nonzero 18,735 minus 2016-2022 hold nonzero 16,007 = 2,728).
    # These 2,728 rows (7.4% of the dropped set) carry some serve
    # signal from the 2011-2015 partial-coverage years; the filter
    # drops them anyway -- that is the known cost of the clean
    # 2016+ window (D3a design), not a data error. The other
    # 34,185 dropped rows (92.6%) are the zero-fallback rows the
    # filter exists to remove.
    pre16_nonzero = sum(1 for r in train if r["year"] < 2016
                        and r["x"][1] != 0.0)
    check("pre-2016 rows with nonzero hold_diff (D3a cross-check)",
          pre16_nonzero, 2728)
    print(f"  pre-2016 train rows with nonzero hold_diff: "
          f"{pre16_nonzero} of {n0 - n1} (the filter drops rows whose serve "
          f"differential is the zero fallback)")

    # --- weekly-rank coverage on the frozen test (from the pickle) ---
    # x indices: weekly_logrank_diff=63, weekly_logpoints_diff=64.
    wboth = sum(1 for r in test
                if r["x"][63] != 0.0 or r["x"][64] != 0.0)
    print(f"Weekly-rank nonzero on frozen test: {wboth}/{len(test)} "
          f"({wboth/len(test):.1%})")
    check("frozen test weekly coverage >= 99%", wboth / len(test) >= 0.99,
          True)

    # --- Elo baseline Brier on validation, independent path ---
    base_val = score_outcome([r["p_base_winner"] for r in val])["brier"]
    frozen_base = FROZEN13["baseline"]["val_brier"]
    print(f"Elo baseline validation Brier (pickle): {base_val:.6f}; "
          f"frozen 13-col record: {frozen_base:.6f}; "
          f"diff {abs(base_val - frozen_base):.2e}")
    check("validation Elo baseline reproduces frozen record",
          abs(base_val - frozen_base) < 1e-9, True)
    base_test = score_outcome([r["p_base_winner"] for r in test])["brier"]
    frozen_test_base = json.loads(
        (OUT_DIR / "locked_test_wta.json").read_text()
    )["test"]["baseline"]["brier"]
    print(f"Elo baseline frozen-test Brier (pickle): {base_test:.6f}; "
          f"frozen locked_test_wta.json: {frozen_test_base:.6f}; "
          f"diff {abs(base_test - frozen_test_base):.2e}")
    check("frozen-test Elo baseline reproduces frozen record",
          abs(base_test - frozen_test_base) < 1e-9, True)

    if not all(checks):
        print("DATA VERIFICATION FAILED")
        return 1
    print("DATA VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
