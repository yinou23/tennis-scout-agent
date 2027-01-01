#!/usr/bin/env python3
"""D3d independent locked-test verification (Au, Dec 30, 2026:
recompute the locked-test z from the predictions, do not copy a
number from stdout). Separate code path from
run_locked_test_wta_rescreen2016_d1d2.py:

- refits the frozen columns on train (2016-2022) at the frozen
  (C, l1), re-scores the frozen test (n=3,675);
- recomputes the paired D, SE and z with INLINE arithmetic (not
  metrics._paired_vs_baseline / _paired_vs_baseline);
- compares Brier / D / SE / z and the by-year splits against
  locked_test_wta_rescreen2016.json.

Fails (exit != 0) on any disagreement beyond tolerance.
"""

import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from logreg import Standardizer, fit_logreg, predict_proba  # noqa: E402
from run_logreg_serve import _p_winner  # noqa: E402
from run_logreg_wta_rescreen2016_d1d2 import COL  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "outputs"


def paired_stats(p_model, p_base):
    """Paired Brier D / SE / z, inline arithmetic."""
    ds = [(1.0 - pm) ** 2 - (1.0 - pb) ** 2
          for pm, pb in zip(p_model, p_base)]
    n = len(ds)
    mean_d = sum(ds) / n
    var = sum((d - mean_d) ** 2 for d in ds) / (n - 1)
    se = math.sqrt(var / n)
    z = mean_d / se if se > 0 else 0.0
    return {"n": n, "D": mean_d, "se": se, "z": z}


def brier(p_winner):
    ps = [min(max(p, 1e-15), 1 - 1e-15) for p in p_winner]
    return sum((1.0 - p) ** 2 for p in ps) / len(ps)


def main():
    locked = json.loads(
        (OUT_DIR / "locked_test_wta_rescreen2016.json").read_text())
    sel = json.loads((OUT_DIR / "logreg_round4_wta_d1d2.json").read_text())
    final_names = locked["adopted_columns"]
    assert final_names == sel["final"]["adopted_columns"], (
        "locked-test columns != selection final columns")
    C, l1 = sel["final"]["C"], sel["final"]["l1_ratio"]
    cols = [COL[n] for n in final_names]
    rows = pickle.load(open(OUT_DIR / "wta_rows_d1d2.pkl", "rb"))
    train = [r for r in rows if r["split"] == "train" and r["year"] >= 2016]
    test = [r for r in rows if r["split"] == "test"]
    assert len(train) == 16016 and len(test) == 3675

    Xtr = np.array([r["x"] for r in train])[:, cols]
    ytr = np.array([r["y"] for r in train])
    Xte = np.array([r["x"] for r in test])[:, cols]
    yte = np.array([r["y"] for r in test])
    scaler = Standardizer().fit(Xtr)
    clf = fit_logreg(scaler.transform(Xtr), ytr, C, l1)
    p_a = predict_proba(clf, scaler.transform(Xte))
    p_model = [_p_winner(p, y) for p, y in zip(p_a, yte)]
    p_base = [r["p_base_winner"] for r in test]

    ok = True
    def check(name, got, want, tol):
        nonlocal ok
        good = abs(got - want) <= tol
        ok = ok and good
        print(f"  {'OK ' if good else 'FAIL'} {name}: recomputed "
              f"{got:.9f} vs JSON {want:.9f} (tol {tol:g})")

    print(f"Independent recomputation ({len(final_names)} cols, "
          f"C={C}, l1={l1}, n={len(test)}):")
    check("model Brier", brier(p_model),
          locked["test"]["model"]["brier"], 1e-9)
    check("baseline Brier", brier(p_base),
          locked["test"]["baseline"]["brier"], 1e-9)
    ps = paired_stats(p_model, p_base)
    check("paired D", ps["D"], locked["test"]["paired"]["D"], 1e-9)
    check("paired SE", ps["se"], locked["test"]["paired"]["se"], 1e-9)
    check("paired z", ps["z"], locked["test"]["paired"]["z"], 1e-6)
    for year in ("2025", "2026"):
        idx = [i for i, r in enumerate(test) if r["year"] == int(year)]
        psy = paired_stats([p_model[i] for i in idx],
                           [p_base[i] for i in idx])
        by = locked["test"]["by_year"][year]
        check(f"{year} model Brier", brier([p_model[i] for i in idx]),
              by["model_brier"], 1e-9)
        check(f"{year} paired D", psy["D"], by["paired"]["D"], 1e-9)
        check(f"{year} paired z", psy["z"], by["paired"]["z"], 1e-6)
    print(f"  locked-test z = {ps['z']:.4f}; adoption line "
          f"z <= {locked['test']['adoption_line_z']}: "
          f"{'ADOPT' if ps['z'] <= locked['test']['adoption_line_z'] else 'NOT ADOPTED'} "
          f"(JSON says adopted={locked['test']['adopted']})")
    ok = ok and (ps["z"] <= locked["test"]["adoption_line_z"]) == locked["test"]["adopted"]
    print(f"LOCKED-TEST VERIFICATION: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
