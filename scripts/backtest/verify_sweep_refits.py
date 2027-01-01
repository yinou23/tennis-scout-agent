#!/usr/bin/env python3
"""Refit gate for every sweep threshold model (validation only).

Rebuilds rows from source ONCE (no pickle), then for each sweep JSON
refits its adopted columns on train 2016-2022 at its frozen (C, l1)
and checks the refit reproduces the selection validation Brier and
coefficients. Also checks every adopted batch/re-check entry z meets
its own threshold, and that no relaxed-rule adoption fired.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from run_locked_test_wta_rescreen2016_d1d2_z10 import rebuild_rows
from run_logreg_wta_rescreen2016_d1d2 import COL
from logreg import Standardizer, fit_logreg, predict_proba
from metrics import score_outcome
from run_logreg_serve import _p_winner

OUT = Path(__file__).resolve().parent / "outputs"
THRESHOLDS = {
    "z20": ("logreg_round4_wta_d1d2_z20.json", -2.0),
    "z1645": ("logreg_round4_wta_d1d2_z1645.json", -1.645),
    "z10": ("logreg_round4_wta_d1d2_z10.json", -1.282),
    "z100": ("logreg_round4_wta_d1d2_z100.json", -1.0),
    "z084": ("logreg_round4_wta_d1d2_z084.json", -0.84),
    "z050": ("logreg_round4_wta_d1d2_z050.json", -0.5),
}


def main():
    rows = rebuild_rows()
    train = [r for r in rows if r["split"] == "train" and r["year"] >= 2016]
    val = [r for r in rows if r["split"] == "validate"]
    assert (len(train), len(val)) == (16016, 5089)
    print("rows rebuilt: train 16016, val 5089")
    for tag, (fname, zbar) in THRESHOLDS.items():
        d = json.loads((OUT / fname).read_text())
        f = d["final"]
        cols = [COL[n] for n in f["adopted_columns"]]
        Xtr = np.array([r["x"] for r in train])[:, cols]
        ytr = np.array([r["y"] for r in train])
        scaler = Standardizer().fit(Xtr)
        clf = fit_logreg(scaler.transform(Xtr), ytr, f["C"], f["l1_ratio"])
        Xv = np.array([r["x"] for r in val])[:, cols]
        p_a = predict_proba(clf, scaler.transform(Xv))
        p_win = [_p_winner(p, r["y"]) for p, r in zip(p_a, val)]
        vb = score_outcome(p_win)["brier"]
        coef = [float(c) for c in clf.coef_[0]]
        max_cd = max(abs(a - b) for a, b in zip(coef, f["coef"]))
        # Entry-z audit: every adopted batch/alt/re-check z <= threshold.
        worst = None
        bad = []
        def _check(label, z):
            nonlocal worst
            if z is None:
                return
            if worst is None or z > worst:
                worst = z
            if z > zbar + 1e-9:
                bad.append((label, z))
        for k, v in d["batches"].items():
            if isinstance(v, dict) and v.get("adopted") and \
                    "paired_vs_current_best" in v:
                _check(f"batch:{k}", v["paired_vs_current_best"]["z"])
            if k == "alternatives" and isinstance(v, dict):
                for k2, v2 in v.items():
                    if isinstance(v2, dict) and v2.get("adopted") and \
                            "paired_vs_current_best" in v2:
                        _check(f"alt:{k2}",
                               v2["paired_vs_current_best"]["z"])
        cv = d.get("candidates_validation", {})
        for k, v in cv.items():
            if k == "d1d2_rechecks":
                for k2, v2 in v.items():
                    if v2.get("adopted"):
                        _check(f"recheck:{k2}",
                               v2.get("paired_vs_final", {}).get("z"))
            elif isinstance(v, dict) and v.get("adopted") and \
                    not v.get("adopted_relaxed"):
                _check(f"cand:{k}", v.get("paired_vs_final", {}).get("z"))
        relaxed = [k for k, v in cv.items()
                   if isinstance(v, dict) and v.get("adopted_relaxed")]
        status = ("PASS" if abs(vb - f["val_brier"]) < 0.0005
                  and max_cd < 1e-6 and not bad and not relaxed else "FAIL")
        print(f"{tag} (z<={zbar}): n_cols={len(cols)} "
              f"val_brier sel={f['val_brier']:.6f} refit={vb:.6f} "
              f"diff={abs(vb - f['val_brier']):.2e} max|coef diff|={max_cd:.2e} "
              f"worst adopted entry z={worst} violations={bad} "
              f"relaxed={relaxed} column_scales={f['column_scales']} "
              f"-> {status}")
        assert status == "PASS", f"{tag} refit/entry audit FAILED"
    print("ALL SWEEP REFIT GATES PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
