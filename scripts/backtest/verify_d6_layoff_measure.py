#!/usr/bin/env python3
"""D6 cross-check: the arm's layoff measurement vs D1's rows pickle.

Joins the rows collected by verify_d6_layoff_offset.py
(outputs/d6_rows_<tour>.json) to the D1 row-builder pickle
(wta_rows_d1d2.pkl / atp_rows_round4_atp_d1d2_z10_homeglicko.pkl)
on (tourney_id, match_num), restricted to train+validation years
2016-2024 (never test rows), and compares:
  * my layoff_logdays diff g(A)-g(B) vs the pickle's
    layoff_logdays_diff column (WTA idx 60, ATP idx 54)
  * my Elo-baseline p (winner side) vs the pickle's p_base_winner
Both must agree to <1e-9 on every joined row. Any mismatch is a
measurement bug in the arm (state feeding, approx dates, or
orientation), not a modelling disagreement.

Usage:
  python3 scripts/backtest/verify_d6_layoff_measure.py [--tour wta|atp|both]
"""

import json
import math
import pickle
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "scripts" / "paper_trading"))
import layoff_offset as lo  # noqa: E402

PICKLE = {
    "wta": ("outputs/wta_rows_d1d2.pkl", 60),
    "atp": ("outputs/atp_rows_round4_atp_d1d2_z10_homeglicko.pkl", 54),
}


def check(tour):
    pkl_name, layoff_idx = PICKLE[tour]
    rows = json.loads(
        (REPO / "scripts" / "backtest" / "outputs"
         / f"d6_rows_{tour}.json").read_text())
    mine = {}
    for r in rows:
        if 2016 <= r["year"] <= 2024:
            mine[(r["tourney_id"], r["key"][1])] = r
    ref = pickle.load(open(REPO / "scripts" / "backtest" / pkl_name, "rb"))
    joined = 0
    missed = 0
    worst_layoff = 0.0
    worst_p = 0.0
    worst_key = None
    for rr in ref:
        if rr["split"] not in ("train", "validate"):
            continue
        if not (2016 <= rr["year"] <= 2024):
            continue
        key = (rr["key"][0], rr["key"][1])
        m = mine.get(key)
        if m is None:
            missed += 1
            continue
        joined += 1
        g = lo.layoff_logdays(m["days_a"]) - lo.layoff_logdays(m["days_b"])
        d_lay = abs(g - rr["x"][layoff_idx])
        p_win_mine = m["p_elo"] if m["y"] == 1 else 1.0 - m["p_elo"]
        d_p = abs(p_win_mine - rr["p_base_winner"])
        if d_lay > worst_layoff:
            worst_layoff = d_lay
            worst_key = key
        worst_p = max(worst_p, d_p)
    print(f"{tour.upper()}: joined {joined} rows, missed {missed} "
          f"(pickle rows with no D6 row)")
    print(f"  max |layoff_logdays diff| = {worst_layoff:.3e} "
          f"(worst key {worst_key})")
    print(f"  max |p_base_winner diff| = {worst_p:.3e}")
    assert joined > 0, "no rows joined -- key mismatch"
    assert worst_layoff < 1e-9, \
        f"layoff measurement mismatch: {worst_layoff:.3e}"
    assert worst_p < 1e-9, f"Elo p mismatch: {worst_p:.3e}"
    print(f"  {tour.upper()} MEASUREMENT CHECK PASS", flush=True)
    return {"tour": tour, "joined": joined, "missed": missed,
            "max_layoff_diff": worst_layoff, "max_p_diff": worst_p}


def main():
    tours = sys.argv[sys.argv.index("--tour") + 1] if "--tour" in sys.argv \
        else "both"
    todo = ["wta", "atp"] if tours == "both" else [tours]
    out = {t: check(t) for t in todo}
    print("ALL MEASUREMENT CHECKS PASS", flush=True)
    return out


if __name__ == "__main__":
    main()
