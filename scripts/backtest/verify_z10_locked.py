#!/usr/bin/env python3
"""Independent recomputation (二次核准) for the WTA 10% model.

Rebuilds rows from source (no pickle), refits the 20-col model, and
recomputes the locked-test paired Brier D/SE/z from FIRST PRINCIPLES
(per-match Brier diffs, mean, sample std / sqrt(n)) -- NOT via
metrics.paired_diff -- plus the by-year splits and the validation
Brier. Also asserts the split hygiene (no 2025-2026 data in fit or
validation). Compares against locked_test_wta_rescreen2016_z10.json.
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from run_locked_test_wta_rescreen2016_d1d2_z10 import (
    FINAL_COLS,
    FINAL_NAMES,
    FROZEN_C,
    FROZEN_L1,
    FROZEN_VAL_BRIER,
    rebuild_rows,
)
from run_logreg_wta_rescreen2016_d1d2 import COL  # noqa: F401
from logreg import Standardizer, fit_logreg, predict_proba
from run_logreg_serve import _p_winner


def paired_from_scratch(p_var, p_base):
    """D = mean(Brier_var - Brier_base) per match; SE from the sample
    std of the per-match diffs; z = D / SE. Brier for the winner prob
    p is (1-p)^2 (p is P(winner))."""
    d = [(1.0 - pv) ** 2 - (1.0 - pb) ** 2
         for pv, pb in zip(p_var, p_base)]
    n = len(d)
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / (n - 1)
    se = math.sqrt(var / n)
    return {"n": n, "D": mean, "se": se, "z": mean / se}


def brier(p_win):
    return sum((1.0 - p) ** 2 for p in p_win) / len(p_win)


def main():
    rows = rebuild_rows()
    train = [r for r in rows if r["split"] == "train" and r["year"] >= 2016]
    val = [r for r in rows if r["split"] == "validate"]
    test = [r for r in rows if r["split"] == "test"]
    # --- split hygiene: no leakage ---
    assert all(r["year"] <= 2022 for r in train), "train leaks post-2022"
    assert all(r["year"] in (2023, 2024) for r in val), "val leaks"
    assert all(r["year"] in (2025, 2026) for r in test), "test leaks"
    assert (len(train), len(val), len(test)) == (16016, 5089, 3675)
    print("split hygiene OK: train 16016 (<=2022), val 5089 (2023-24), "
          "test 3675 (2025-26)")

    Xtr = np.array([r["x"] for r in train])[:, FINAL_COLS]
    ytr = np.array([r["y"] for r in train])
    scaler = Standardizer().fit(Xtr)
    clf = fit_logreg(scaler.transform(Xtr), ytr, FROZEN_C, FROZEN_L1)

    def p_win_list(rs):
        X = np.array([r["x"] for r in rs])[:, FINAL_COLS]
        p_a = predict_proba(clf, scaler.transform(X))
        return [_p_winner(p, r["y"]) for p, r in zip(p_a, rs)]

    p_val = p_win_list(val)
    vb = brier(p_val)
    print(f"validation Brier recomputed = {vb:.6f} "
          f"(selection {FROZEN_VAL_BRIER:.6f}, "
          f"diff {abs(vb - FROZEN_VAL_BRIER):.2e})")
    assert abs(vb - FROZEN_VAL_BRIER) < 1e-9, "validation Brier mismatch"

    p_test = p_win_list(test)
    p_base = [r["p_base_winner"] for r in test]
    got = paired_from_scratch(p_test, p_base)
    saved = json.loads(Path(
        __file__).resolve().parent.joinpath(
            "outputs", "locked_test_wta_rescreen2016_z10.json"
        ).read_text())
    want = saved["test"]["paired"]
    print(f"locked test recomputed: n={got['n']} D={got['D']:.6f} "
          f"se={got['se']:.6f} z={got['z']:.4f}")
    print(f"locked test saved:       n={want['n']} D={want['D']:.6f} "
          f"se={want['se']:.6f} z={want['z']:.4f}")
    assert got["n"] == want["n"]
    assert abs(got["D"] - want["D"]) < 1e-9, "D mismatch"
    assert abs(got["se"] - want["se"]) < 1e-9, "SE mismatch"
    assert abs(got["z"] - want["z"]) < 1e-6, "z mismatch"

    for label, year in (("2025", 2025), ("2026", 2026)):
        idx = [i for i, r in enumerate(test) if r["year"] == year]
        g = paired_from_scratch([p_test[i] for i in idx],
                                [p_base[i] for i in idx])
        w = saved["test"]["by_year"][label]["paired"]
        print(f"{label} recomputed: n={g['n']} D={g['D']:.6f} "
              f"z={g['z']:.4f} | saved: n={w['n']} D={w['D']:.6f} "
              f"z={w['z']:.4f}")
        assert g["n"] == w["n"] and abs(g["D"] - w["D"]) < 1e-9
        assert abs(g["z"] - w["z"]) < 1e-6

    print("model Brier test recomputed = "
          f"{brier(p_test):.6f} (saved "
          f"{saved['test']['model']['brier']:.6f})")
    print("INDEPENDENT RECOMPUTATION: ALL CHECKS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
