#!/usr/bin/env python3
"""D6 wiring test: local_scorer.get_locked_probability_with_layoff.

Checks (live state, repo DBs -- scores upcoming matches only,
never historical ones, because the state is as of the DB end):
  T1  A genuine returnee pair: delta is nonzero, has the right
      sign, and matches a hand recomputation from the returned
      layoff days and the frozen beta; p_layoff matches
      sigmoid(logit(p_locked) + delta) by hand.
  T2  Swapped names give complementary probabilities for both
      the locked and the layoff arm, and the delta flips sign.
  T3  Two active players (no layoff either side): delta == 0.0
      and prob_layoff == prob_locked exactly.
  T4  ATP smoke test: swapped complementarity holds.

Usage:
  python3 scripts/backtest/verify_d6_local_scorer.py
"""

import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO / "scripts" / "paper_trading"))

import layoff_offset as lo  # noqa: E402
import local_scorer as ls  # noqa: E402


def _logit(p):
    p = min(max(float(p), 1e-9), 1.0 - 1e-9)
    return math.log(p / (1.0 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def main():
    conn = ls.open_db("wta")
    try:
        # T1: Gracheva last played 2026-03-17 (DB ends 2026-11-16);
        # Pegula active. Match date after the DB end.
        r = ls.get_locked_probability_with_layoff(
            conn, "Varvara Gracheva", "Jessica Pegula", surface="Hard",
            match_date="2026-11-20", tour="wta")
        assert isinstance(r, dict) and "prob_a_layoff" in r, r
        print("Varvara Gracheva vs Jessica Pegula:", {k: r[k] for k in (
            "prob_a_locked", "prob_a_layoff", "layoff_days_a",
            "layoff_days_b", "layoff_delta_logit", "layoff_beta")})
        assert r["layoff_days_a"] is not None and r["layoff_days_a"] > 240, r
        assert r["layoff_days_b"] is not None and r["layoff_days_b"] <= 60, r
        # Hand recomputation from the returned days and frozen beta.
        d_hand = -lo.BETA_WTA * (
            lo.layoff_logdays(r["layoff_days_a"])
            - lo.layoff_logdays(r["layoff_days_b"]))
        assert abs(d_hand - r["layoff_delta_logit"]) < 1e-12, \
            (d_hand, r["layoff_delta_logit"])
        p_hand = _sigmoid(_logit(r["prob_a_locked"]) + d_hand)
        assert abs(p_hand - r["prob_a_layoff"]) < 1e-12, \
            (p_hand, r["prob_a_layoff"])
        assert r["layoff_delta_logit"] < 0, \
            "returnee A must be penalised (delta < 0)"
        print("T1 PASS: delta and p_layoff match hand recomputation; "
              "returnee penalised", flush=True)

        # T2: swapped names.
        rs = ls.get_locked_probability_with_layoff(
            conn, "Jessica Pegula", "Varvara Gracheva", surface="Hard",
            match_date="2026-11-20", tour="wta")
        assert abs(rs["prob_a_locked"] + r["prob_a_locked"] - 1.0) < 1e-12
        assert abs(rs["prob_a_layoff"] + r["prob_a_layoff"] - 1.0) < 1e-12
        assert abs(rs["layoff_delta_logit"]
                   + r["layoff_delta_logit"]) < 1e-12
        assert rs["layoff_days_a"] == r["layoff_days_b"]
        assert rs["layoff_days_b"] == r["layoff_days_a"]
        print("T2 PASS: swapped names give complementary probabilities "
              "and flipped delta", flush=True)

        # T3: two active players -- no layoff, delta exactly 0.
        r2 = ls.get_locked_probability_with_layoff(
            conn, "Jessica Pegula", "Elina Svitolina", surface="Hard",
            match_date="2026-11-20", tour="wta")
        assert r2["layoff_delta_logit"] == 0.0, r2
        assert r2["prob_a_layoff"] == r2["prob_a_locked"], r2
        print("T3 PASS: active pair, delta 0, layoff == locked", flush=True)
    finally:
        conn.close()

    conn = ls.open_db("atp")
    try:
        # T4: ATP smoke -- complementarity only (both active).
        ra = ls.get_locked_probability_with_layoff(
            conn, "Jannik Sinner", "Carlos Alcaraz", surface="Hard",
            match_date="2026-12-10", tour="atp")
        rb = ls.get_locked_probability_with_layoff(
            conn, "Carlos Alcaraz", "Jannik Sinner", surface="Hard",
            match_date="2026-12-10", tour="atp")
        assert abs(ra["prob_a_locked"] + rb["prob_a_locked"] - 1.0) < 1e-12
        assert abs(ra["prob_a_layoff"] + rb["prob_a_layoff"] - 1.0) < 1e-12
        print("T4 PASS: ATP swapped complementarity; "
              f"Jannik Sinner/Carlos Alcaraz locked {ra['prob_a_locked']:.4f} "
              f"layoff {ra['prob_a_layoff']:.4f} "
              f"(delta {ra['layoff_delta_logit']:+.4f})", flush=True)
    finally:
        conn.close()
    print("ALL D6 LOCAL-SCORER WIRING TESTS PASS", flush=True)


if __name__ == "__main__":
    main()
