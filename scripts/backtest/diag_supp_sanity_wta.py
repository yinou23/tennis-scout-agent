#!/usr/bin/env python3
"""Diagnose the supplementary sanity-gate failure (qual-merge run 4).

READ-ONLY diagnostic. Rebuilds the FROZEN rows with the UNMODIFIED
D4 builder from the current wta.db and compares per-key against the
D4 locked-test artifact (locked_test_d4_wta.json prob_lists:
base_p_winner and locked_p_winner for the 4,960 supplementary
keys). Does NOT score the candidate, does NOT re-run the D4
(chall-feature) locked test, and does NOT modify any existing file.

Question: the locked 20-col model reproduced its frozen-window
numbers EXACTLY through this pipeline (Brier diff 0.0) but its
supplementary Brier on the D4 4,960 keys came out 0.212168 vs the
frozen 0.212190 (diff 2.22e-05). Is the gap (a) feature changes on
specific keys, (b) outcome (y) changes from the Dec 31 wta.db
refresh, or (c) a pipeline discrepancy?

Method: for each of the 4,960 keys, compare my locked p and base p
against D4's. (All probabilities here are P(the eventual winner
wins), so the per-key squared error is (1 - p_winner)^2.) Keys
with |dp| ~ 0 have identical features. The gap is attributed by
comparing my SSE against D4's implied SSE and checking how much
of it the changed-p keys explain; a winner flip would show up as
|d_locked| ~= |2p-1| (near-complementary p_winner), so the
maximum |d_locked| bounds that possibility.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from run_qualmerge_elo_wta import (  # noqa: E402
    COL,
    LOCKED_COEF,
    LOCKED_COLS,
    OUT_DIR,
    QM_TEST_END_DATE,
    REPO_ROOT,
    WTA_QUAL_ITF_GLOB,
    WeeklyRankings,
    _locked_p_winner,
    build_rows_wta_d4,
    compute_glicko_features,
    fit_elo_implied_rates_wta,
    get_wta_connection,
    load_acepace_wta,
    load_chall_qual_matches,
    load_cpi_wta,
    load_dob_wta,
    load_hand_wta,
    load_ioc_wta,
    load_matches_with_serve_wta,
    load_year_end_rankings_wta,
    rd_median_threshold,
    tour_mean_minutes,
)


def main():
    conn = get_wta_connection()
    matches = load_matches_with_serve_wta(conn, end_year=2026)
    weekly = WeeklyRankings.from_csv_glob(
        str(REPO_ROOT / "data" / "raw" / "tennis_wta"
            / "wta_rankings_*.csv"))
    dob = load_dob_wta(conn)
    rankings = load_year_end_rankings_wta(conn)
    ioc = load_ioc_wta(conn)
    hand = load_hand_wta(conn)
    cpi = load_cpi_wta()
    acepace = load_acepace_wta()
    tour_mean_min = tour_mean_minutes(matches)
    glicko = compute_glicko_features(matches)
    rd_threshold = rd_median_threshold(matches, glicko)
    rate_coefs, _ = fit_elo_implied_rates_wta(matches)
    qual, _ = load_chall_qual_matches(
        [WTA_QUAL_ITF_GLOB], end_date=QM_TEST_END_DATE)

    print("Building FROZEN rows (unmodified D4 builder) ...", flush=True)
    fz_rows, _ = build_rows_wta_d4(
        matches, dob, tour_mean_min, rankings, ioc,
        glicko, rd_threshold, rate_coefs,
        hand=hand, cpi=cpi, acepace=acepace, weekly=weekly, qual=qual)
    fz_tr = [r for r in fz_rows if r["split"] == "train"
             and r["year"] >= 2016]
    fz_te = [r for r in fz_rows if r["split"] == "test"]
    print(f"frozen rows={len(fz_rows)} test={len(fz_te)}", flush=True)

    lk = _locked_p_winner(fz_tr, fz_te, LOCKED_COLS, LOCKED_COEF)
    my = {r["key"]: {"base": r["p_base_winner"], "locked": p,
                     "y": r["y"], "year": r["year"],
                     "x": r["x"]}
         for r, p in zip(fz_te, lk)}

    d4 = json.loads((OUT_DIR / "locked_test_d4_wta.json").read_text())
    pl = d4["prob_lists"]
    d4_by_key = {}
    for k, b, l, y, dt in zip(pl["keys"], pl["base_p_winner"],
                             pl["locked_p_winner"], pl["years"],
                             pl["tourney_date"]):
        d4_by_key[tuple(k)] = {"base": b, "locked": l, "year": y,
                               "date": dt}
    assert len(d4_by_key) == 4960
    assert set(d4_by_key) <= set(my), "D4 key missing from my test rows"

    d4_frozen_supp = d4["test_supplementary"]["locked_same_rows"][
        "model"]["brier"]
    d4_frozen_frozen = d4["test_frozen"]["locked_same_rows"][
        "model"]["brier"]
    print(f"D4 frozen numbers: supplementary={d4_frozen_supp:.16f} "
          f"frozen-window={d4_frozen_frozen:.16f}", flush=True)

    # Per-key comparison.
    rows = []
    for key, d in d4_by_key.items():
        m = my[key]
        rows.append({
            "key": [key[0], key[1]],
            "year": d["year"], "date": d["date"],
            "d_base": m["base"] - d["base"],
            "d_locked": m["locked"] - d["locked"],
            "my_base": m["base"], "d4_base": d["base"],
            "my_locked": m["locked"], "d4_locked": d["locked"],
            "y": m["y"],
        })
    tol = 1e-9
    changed_locked = [r for r in rows if abs(r["d_locked"]) > tol]
    changed_base = [r for r in rows if abs(r["d_base"]) > tol]
    print(f"keys with |d_locked| > 1e-9: {len(changed_locked)} of 4960",
          flush=True)
    print(f"keys with |d_base| > 1e-9: {len(changed_base)} of 4960",
          flush=True)
    # Frozen window vs H2 split of the changes.
    for label, pred in (("frozen window (<=2026-05-25)",
                         lambda r: r["date"] <= "2026-05-25"),
                        ("2026H2", lambda r: r["date"] > "2026-05-25")):
        sub = [r for r in changed_locked if pred(r)]
        print(f"  {label}: {len(sub)} changed-locked keys", flush=True)
    changed_locked.sort(key=lambda r: -abs(r["d_locked"]))
    print("top changed-locked keys:", flush=True)
    for r in changed_locked[:20]:
        print(f"  {r['key']} {r['date']} y={r['y']} "
              f"d_locked={r['d_locked']:+.6f} "
              f"my_locked={r['my_locked']:.6f} "
              f"d4_locked={r['d4_locked']:.6f} "
              f"d_base={r['d_base']:+.6f}", flush=True)

    # SSE attribution. NOTE: locked_p_winner / base_p_winner are
    # P(the eventual winner wins) -- the outcome is already folded
    # in -- so the per-key squared error is (1 - p_winner)^2, NOT
    # (y - p)^2. (The first version of this script used (y - p)^2
    # and produced a nonsense Brier of 0.303; the dp comparison
    # above was unaffected.)
    my_sse = sum((1.0 - r["my_locked"]) ** 2 for r in rows)
    d4_sse = 4960 * d4_frozen_supp
    gap = my_sse - d4_sse
    print(f"my SSE={my_sse:.6f} D4 SSE={d4_sse:.6f} gap={gap:+.6f} "
          f"(my Brier={my_sse / 4960:.16f})", flush=True)
    # Gap explained by feature changes alone (same winner both
    # sides: per-key error (1-p)^2 with each side's own p).
    gap_dp = sum((1.0 - r["my_locked"]) ** 2
                 - (1.0 - r["d4_locked"]) ** 2
                 for r in changed_locked)
    print(f"gap explained by changed-p keys: {gap_dp:+.6f}", flush=True)
    resid = gap - gap_dp
    print(f"residual gap (would need winner flips): {resid:+.6f}",
          flush=True)
    # A winner flip would show up as |d_locked| ~= |2p-1| (the two
    # sides' p_winner would be near-complementary). The largest
    # observed |d_locked| bounds this: if it is small, no winner
    # flipped.
    max_d = max(abs(r["d_locked"]) for r in rows)
    print(f"max |d_locked| over all 4,960 keys: {max_d:.6f} "
          f"(a winner flip needs |d_locked| ~= |2p-1|, up to ~1.0)",
          flush=True)

    # Per-year locked Brier, mine vs D4 (from its by_year).
    print("per-year locked Brier (mine on D4 keys vs D4):", flush=True)
    d4_by_year = d4.get("by_year", {})
    for yr in ("2025", "2026H1", "2026H2"):
        if yr == "2025":
            sub = [r for r in rows if r["year"] == 2025]
        elif yr == "2026H1":
            sub = [r for r in rows if r["year"] == 2026
                   and r["date"] <= "2026-05-25"]
        else:
            sub = [r for r in rows if r["year"] == 2026
                   and r["date"] > "2026-05-25"]
        brier_mine = (sum((1.0 - r["my_locked"]) ** 2 for r in sub)
                      / len(sub)) if sub else float("nan")
        d4_brier = d4_by_year.get(yr, {}).get("locked", {}).get("brier")
        print(f"  {yr}: n={len(sub)} mine={brier_mine:.16f} "
              f"D4={d4_brier} diff={brier_mine - d4_brier:+.2e}",
              flush=True)

    # Current wta.db match details for the changed keys (score /
    # winner / loser) -- helps see what the refresh changed.
    m_by_key = {(m["tourney_id"], m["match_num"]): m for m in matches}
    print("current wta.db rows for changed-locked keys:", flush=True)
    for r in changed_locked[:20]:
        m = m_by_key.get(tuple(r["key"]))
        if m is None:
            print(f"  {r['key']}: NOT IN wta.db", flush=True)
            continue
        print(f"  {r['key']} {r['date']} winner={m['winner_id']} "
              f"loser={m['loser_id']} score={m.get('score')!r} "
              f"round={m.get('round')} level={m.get('series') or m.get('tourney_level')}",
              flush=True)

    out = {
        "n_d4_keys": 4960,
        "n_changed_locked_p": len(changed_locked),
        "n_changed_base_p": len(changed_base),
        "my_sse": my_sse,
        "d4_sse": d4_sse,
        "sse_gap": gap,
        "gap_explained_by_changed_p_keys": gap_dp,
        "residual_gap": resid,
        "max_abs_d_locked": max_d,
        "changed_locked_keys": [
            {**r, "d_locked": r["d_locked"], "d_base": r["d_base"]}
            for r in changed_locked],
    }
    (OUT_DIR / "diag_supp_sanity_wta.json").write_text(
        json.dumps(out, indent=1))
    print("wrote scripts/backtest/outputs/diag_supp_sanity_wta.json",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
