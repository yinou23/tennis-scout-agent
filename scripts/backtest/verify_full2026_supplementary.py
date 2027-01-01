#!/usr/bin/env python3
"""Independent verification for
locked_test_wta_full2026_supplementary.json.

Re-derives Brier and paired D/SE/z from the saved raw probability
lists using plain arithmetic (no import from metrics.py), and
re-checks the frozen-test subset against the frozen locked-test
numbers. Fails loudly on any mismatch.
"""

import json
import math
import sys
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT = OUT_DIR / "locked_test_wta_full2026_supplementary.json"
FROZEN = OUT_DIR / "locked_test_wta_rescreen2016_z10.json"


def _clip(p):
    return min(max(p, 1e-9), 1 - 1e-9)


def _brier(ps):
    ps = [_clip(p) for p in ps]
    return sum((1.0 - p) ** 2 for p in ps) / len(ps)


def _paired(pm, pb):
    ds = [(1.0 - _clip(a)) ** 2 - (1.0 - _clip(b)) ** 2
          for a, b in zip(pm, pb)]
    n = len(ds)
    mean_d = sum(ds) / n
    var = sum((d - mean_d) ** 2 for d in ds) / (n - 1)
    se = math.sqrt(var / n)
    return {"n": n, "D": mean_d, "se": se, "z": mean_d / se}


def _close(a, b, tol, label):
    d = abs(a - b)
    status = "OK" if d <= tol else "MISMATCH"
    print(f"  {label}: recomputed={a:.6f} reported={b:.6f} "
          f"|diff|={d:.2e} [{status}]")
    return d <= tol


def main():
    out = json.loads(OUT.read_text())
    pl = out["prob_lists"]
    base, p20, p14 = (pl["base_p_winner"], pl["model20_p_winner"],
                      pl["model14_p_winner"])
    years = pl["years"]
    dates = pl["tourney_date"]
    assert len(base) == len(p20) == len(p14) == len(years) == len(dates)
    print(f"prob lists: n={len(base)}")
    ok = True
    t = out["test"]
    ok &= _close(_brier(base), t["baseline"]["brier"], 1e-9,
                 "expanded baseline Brier")
    ok &= _close(_brier(p20), t["model20"]["brier"], 1e-9,
                 "expanded 20-col Brier")
    ok &= _close(_brier(p14), t["model14"]["brier"], 1e-9,
                 "expanded 14-col Brier")
    r20 = _paired(p20, base)
    r14 = _paired(p14, base)
    for k in ("D", "se", "z"):
        ok &= _close(r20[k], t["model20_paired"][k], 1e-6,
                     f"expanded 20-col paired {k}")
        ok &= _close(r14[k], t["model14_paired"][k], 1e-6,
                     f"expanded 14-col paired {k}")
    # by-year re-derivation (dates pin the H1/H2 split)
    subsets = {
        "2025": [i for i, y in enumerate(years) if y == 2025],
        "2026H1": [i for i, (y, d) in enumerate(zip(years, dates))
                   if y == 2026 and d <= "2026-05-25"],
        "2026H2": [i for i, (y, d) in enumerate(zip(years, dates))
                   if y == 2026 and d > "2026-05-25"],
    }
    for label, idx in subsets.items():
        b = _brier([base[i] for i in idx])
        p = _paired([p20[i] for i in idx], [base[i] for i in idx])
        ok &= _close(b, t["by_year"][label]["baseline_brier"], 1e-9,
                     f"{label} baseline Brier")
        ok &= _close(p["D"], t["by_year"][label]["model20_paired"]["D"],
                     1e-6, f"{label} 20-col D")
        ok &= _close(p["z"], t["by_year"][label]["model20_paired"]["z"],
                     1e-4, f"{label} 20-col z")
    # frozen-test subset cross-check: the 2025 + 2026H1 rows of the
    # expanded test must reproduce the frozen locked-test numbers
    # (Brier 0.212093, D=-0.003789, z=-3.37) -- the frozen rows were
    # verified bit-identical, so the frozen subset scores must match.
    frozen = json.loads(FROZEN.read_text())
    ft = frozen["test"]
    fidx = subsets["2025"] + subsets["2026H1"]
    fb, f20 = [base[i] for i in fidx], [p20[i] for i in fidx]
    assert len(fidx) == 3675, len(fidx)
    ok &= _close(_brier(fb), ft["baseline"]["brier"], 1e-9,
                 "frozen-subset baseline Brier")
    ok &= _close(_brier(f20), ft["model"]["brier"], 1e-9,
                 "frozen-subset 20-col Brier")
    pf = _paired(f20, fb)
    ok &= _close(pf["D"], ft["paired"]["D"], 1e-6,
                 "frozen-subset 20-col D")
    ok &= _close(pf["z"], ft["paired"]["z"], 1e-4,
                 "frozen-subset 20-col z")
    print("INDEPENDENT VERIFICATION:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
