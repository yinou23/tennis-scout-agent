#!/usr/bin/env python3
"""Market gap for the NEW adopted D4 models with the NEW ITF-backfill
re-baseline Elo, on the exact locked-test sets.

Answers: how far the new models' Brier scores are from the market's
best indicator (Valuebetennis Pinnacle closing odds).

Method (same basis as the existing market gaps):
- Model probabilities re-scored with the NEW baselines via the wired
  module walks (twentytwo_col_qualmerge / wta_twenty_col_qm), NOT the
  saved prob_lists (those are from the old baselines). The re-scored
  full-test Brier MUST reproduce the new V1 values before any gap is
  computed; otherwise the run aborts.
- Market: Valuebetennis Pinnacle closing odds (cote*_cloture),
  neighbouring-year pools, align_matches + devig, winner-side
  probability. ATP matching is copied verbatim from
  run_market_gap_atp_2026._matched_vb_keys_atp; WTA matching is
  wta_odds.matched_pinnacle_test_wta (same as the D4 locked-test run).
- Old locked model reference on the SAME matched subset: ATP 22-col
  frozen from qualmerge_locked_test_atp.json prob_lists locked_p_winner
  (frozen Elo unchanged by the re-baseline, so not stale); WTA 20-col
  frozen from d4combo_locked_test_wta.json prob_lists locked_p_winner.
  Both are verified to reproduce their known full-test Brier first.

Report only. Does NOT adopt, deploy, commit, or change any model,
default, or existing file. Writes a NEW output file only.

Usage (repo root, project venv):
    .venv/bin/python -m scripts.backtest.run_market_gap_d4_rebaseline
"""

import json
import math
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "paper_trading"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "backtest"))

from align import align_matches  # noqa: E402
from db import get_connection  # noqa: E402
from logreg import load_matches_with_serve  # noqa: E402
from metrics import devig, paired_diff, score_outcome  # noqa: E402
from names import name_key  # noqa: E402
from odds import read_valuebetennis_csv  # noqa: E402
from wta_odds import matched_pinnacle_test_wta  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "outputs"
DATA_DIR = Path(__file__).resolve().parent / "data"

# New V1 values (re-baseline verification, Dec 31 2026). The re-scored
# full-test Brier must reproduce these before any gap is computed.
EXPECT = {
    "atp_23col_test": 0.213987681537,
    "atp_22col_base_test": 0.214184,       # 6dp (no full precision on record)
    "atp_22col_locked_test": 0.21503961439296687,
    "wta_21col_frozen": 0.210968439159,
    "wta_21col_supp": 0.211242039505,
    "wta_20col_base_frozen": 0.211545,     # 6dp
    "wta_20col_base_supp": 0.211444,       # 6dp
    "wta_20col_locked_frozen": 0.21209342223196181,
    "wta_20col_locked_supp": 0.21222431609422573,
}
TOL_FULL = 1e-9
TOL_6DP = 1e-6


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def brier(p_winner):
    return sum((1.0 - p) ** 2 for p in p_winner) / len(p_winner)


def p_from(x, coef, mean, scale):
    z = sum(c * (v - m) / s for c, v, m, s in zip(coef, x, mean, scale))
    return sigmoid(z)


def _check(label, got, expect, tol):
    ok = abs(got - expect) <= tol
    print(f"  GATE {label}: reproduced={got:.12f} expect={expect:.12f} "
          f"diff={got - expect:+.2e} {'OK' if ok else 'FAIL'}", flush=True)
    if not ok:
        raise AssertionError(f"{label} Brier did not reproduce: "
                             f"got {got:.12f} expect {expect:.12f}")


def _matched_vb_keys_atp(matches, years):
    """Copied verbatim from run_market_gap_atp_2026._matched_vb_keys_atp.

    (tourney_id, match_num) -> Pinnacle prob of the winner, per year.
    Neighbouring-year Valuebetennis files (year-1, year, year+1);
    only files that exist are used. `matches` are the scored test
    matches (dicts with tourney_date, winner_name, tourney_id,
    match_num). Returns (matched_keys, {year: report}).
    """
    matched_keys = {}
    report = {}
    for year in years:
        rows = []
        for fy in (year - 1, year, year + 1):
            p = DATA_DIR / f"valuebetennis-matchs-{fy}.csv"
            if p.exists():
                rows += read_valuebetennis_csv(str(p), fy, which="closing")
        year_matches = [m for m in matches if m["tourney_date"].year == year]
        matched, unmatched = align_matches(year_matches, rows)
        n_matched = 0
        for m, o in matched:
            if "pinnacle" not in o.odds:
                continue
            oa, ob = o.odds["pinnacle"]
            try:
                pa, pb = devig(oa, ob)
            except ValueError:
                continue
            if name_key(o.player_a) == name_key(m["winner_name"]):
                matched_keys[(m["tourney_id"], m["match_num"])] = pa
                n_matched += 1
            elif name_key(o.player_b) == name_key(m["winner_name"]):
                matched_keys[(m["tourney_id"], m["match_num"])] = pb
                n_matched += 1
        report[year] = {
            "n_scored": len(year_matches),
            "n_matched": n_matched,
            "coverage": n_matched / len(year_matches) if year_matches else 0.0,
            "unmatched_reasons": dict(Counter(r for _, r in unmatched)),
            "odds_rows_in_pool": len(rows),
        }
    return matched_keys, report


def _gap_block(p_model, p_locked, mkt):
    """Market-gap block for one model on one matched subset."""
    return {
        "n": len(mkt),
        "model_brier": score_outcome(p_model)["brier"],
        "pinnacle_brier": score_outcome(mkt)["brier"],
        "model_vs_pinnacle": paired_diff(p_model, mkt),
        "locked_model_brier": score_outcome(p_locked)["brier"],
        "locked_vs_pinnacle": paired_diff(p_locked, mkt),
    }


def _points(d):
    return d * 100.0


def run_atp():
    """ATP 23-col (new baselines) vs Pinnacle on the locked test set."""
    import twentytwo_col_qualmerge as qm
    from twentytwo_col import (
        WeeklyRankings,
        _default_weekly_glob,
        approx_match_date,
        load_history,
    )

    print("=== ATP 23-col (new baselines) ===", flush=True)
    d4 = json.loads((OUT_DIR / "d4combo_locked_test_atp.json").read_text())
    test_keys = [tuple(k) for k in d4["prob_lists"]["keys"]]
    print(f"test keys from d4combo JSON: {len(test_keys)}", flush=True)
    assert len(test_keys) == 5187

    ql = json.loads((OUT_DIR / "qualmerge_locked_test_atp.json").read_text())
    ql_keys = [tuple(k) for k in ql["prob_lists"]["keys"]]
    assert set(ql_keys) == set(test_keys), "locked-test keys differ from D4 keys"
    locked_by_key = dict(zip(ql_keys, ql["prob_lists"]["locked_p_winner"]))

    conn = get_connection()
    matches = load_matches_with_serve(conn, end_year=2026)
    print(f"matches: {len(matches)} max date "
          f"{max(m['tourney_date'] for m in matches)}", flush=True)

    weekly2 = WeeklyRankings.from_csv_glob(_default_weekly_glob(None))
    tq2, ch2, qs2 = qm.load_qual_feeds()
    print(f"module qual feeds: tour_qual_unique={qs2['tour_qual_unique']} "
          f"chall_unique={qs2['chall_unique']} "
          f"read={qs2['n_rows_read']}", flush=True)
    matches2, dob2, ioc2, tmm2 = load_history(conn)
    state = qm.QualMergeTwentyTwoColState(
        dob2, ioc2, tmm2, weekly2, tq2, ch2)
    captured = {}
    y_by_key = {}

    def on_scored(m, st):
        w_id, l_id = m["winner_id"], m["loser_id"]
        a_id, b_id = (w_id, l_id) if w_id < l_id else (l_id, w_id)
        x = st.features(
            a_id, b_id, m["surface"], m["tourney_date"],
            best_of=m.get("best_of"), tourney_id=m["tourney_id"],
            tourney_name=m.get("tourney_name"),
            weekly_date=approx_match_date(m["tourney_date"],
                                          m.get("round")))
        key = (m["tourney_id"], m["match_num"])
        captured[key] = x
        y_by_key[key] = 1 if a_id == w_id else 0

    state.walk(matches2, on_scored=on_scored)
    print(f"module walk captured: {len(captured)}; "
          f"module Elo overall: Sinner={state.elo._overall(206173):.4f} "
          f"Alcaraz={state.elo._overall(207989):.4f} "
          f"(accepted baseline 2409.81 / 2332.38)", flush=True)
    assert set(test_keys) <= set(captured), "test keys missing from walk"

    def pwinners(keys, coef, mean, scale):
        ps = []
        for key in keys:
            x23 = captured[key]
            use = x23 if len(coef) == 23 else x23[:22]
            pa = p_from(use, coef, mean, scale)
            ps.append(pa if y_by_key[key] == 1 else 1.0 - pa)
        return ps

    # --- Verification gates: re-scored full-test Brier must reproduce. ---
    p23 = pwinners(test_keys, qm.D4COMBO_COEF,
                   qm.D4COMBO_SCALER_MEAN, qm.D4COMBO_SCALER_SCALE)
    _check("ATP 23-col test", brier(p23),
           EXPECT["atp_23col_test"], TOL_FULL)
    p22base = pwinners(test_keys, qm.QUALMERGE_COEF,
                       qm.QUALMERGE_SCALER_MEAN, qm.QUALMERGE_SCALER_SCALE)
    _check("ATP 22-col base test", brier(p22base),
           EXPECT["atp_22col_base_test"], TOL_6DP)
    p_locked = [locked_by_key[k] for k in test_keys]
    _check("ATP 22-col locked test", brier(p_locked),
           EXPECT["atp_22col_locked_test"], TOL_FULL)

    # --- Market matching (same basis as the existing ATP gap). ---
    match_by_key = {(m["tourney_id"], m["match_num"]): m for m in matches}
    test_matches = [match_by_key[k] for k in test_keys]
    matched_keys, report = _matched_vb_keys_atp(test_matches, (2025, 2026))
    for year in (2025, 2026):
        r = report[year]
        print(f"Valuebetennis {year}: scored={r['n_scored']} "
              f"matched={r['n_matched']} coverage={r['coverage']:.1%} "
              f"pool_rows={r['odds_rows_in_pool']} "
              f"unmatched={r['unmatched_reasons']}", flush=True)
    test_pos = {k: i for i, k in enumerate(test_keys)}
    pooled_keys = [k for k in matched_keys if k in test_pos]
    print(f"ATP matched on test set: {len(pooled_keys)}/{len(test_keys)} "
          f"coverage={len(pooled_keys) / len(test_keys):.1%} "
          f"(existing gap: 4705/5187 = 90.7%, Pinnacle 0.206566)",
          flush=True)

    def block(keys, label):
        p_m = [p23[test_pos[k]] for k in keys]
        p_l = [p_locked[test_pos[k]] for k in keys]
        p_b = [p22base[test_pos[k]] for k in keys]
        mkt = [matched_keys[k] for k in keys]
        g = _gap_block(p_m, p_l, mkt)
        g["base_22col_brier"] = score_outcome(p_b)["brier"]
        g["base_vs_pinnacle"] = paired_diff(p_b, mkt)
        print(f"  {label} (n={len(keys)}): model={g['model_brier']:.6f} "
              f"pinnacle={g['pinnacle_brier']:.6f} "
              f"D={g['model_vs_pinnacle']['D']:.6f} "
              f"({_points(g['model_vs_pinnacle']['D']):+.3f} pts) "
              f"z={g['model_vs_pinnacle']['z']:+.2f}; "
              f"locked={g['locked_model_brier']:.6f} "
              f"D={g['locked_vs_pinnacle']['D']:.6f} "
              f"({_points(g['locked_vs_pinnacle']['D']):+.3f} pts)",
              flush=True)
        return g

    out = {"test_set": "ATP locked test, unfiltered, n=5,187 "
                       "(2025=2,586, 2026=2,601)",
           "model": "ATP 23-col D4 (qual-merged 22 + chall), NEW re-baseline "
                    "Elo (Sinner 2409.81, Alcaraz 2332.38)",
           "locked_reference": "ATP 22-col frozen (qualmerge_locked_test_atp.json "
                               "locked_p_winner; frozen Elo unchanged)",
           "coverage_by_year": report,
           "per_year": {},
           "pooled": None}
    for year in (2025, 2026):
        keys = [k for k in pooled_keys
                if match_by_key[k]["tourney_date"].year == year]
        out["per_year"][str(year)] = block(keys, f"ATP {year}")
        out["per_year"][str(year)]["n_scored_test"] = report[year]["n_scored"]
        out["per_year"][str(year)]["coverage"] = (
            len(keys) / report[year]["n_scored"])
    out["pooled"] = block(pooled_keys, "ATP pooled 2025-2026")
    out["pooled"]["n_scored_test"] = len(test_keys)
    out["pooled"]["coverage"] = len(pooled_keys) / len(test_keys)
    return out


def run_wta():
    """WTA 21-col (new baselines, post-dedupe) vs Pinnacle on the frozen
    and supplementary test sets."""
    import sqlite3

    import wta_twenty_col_qm as qm
    from wta_twenty_col import (
        WeeklyRankings,
        _default_weekly_glob,
        approx_match_date,
        load_history,
    )
    from wta_load import load_matches_with_serve_wta

    print("=== WTA 21-col (new baselines, post-dedupe) ===", flush=True)
    d4 = json.loads((OUT_DIR / "d4combo_locked_test_wta.json").read_text())
    test_keys = [tuple(k) for k in d4["prob_lists"]["keys"]]
    print(f"test keys from d4combo JSON (supplementary): {len(test_keys)}",
          flush=True)
    assert len(test_keys) == 4961
    locked_by_key = dict(zip(test_keys,
                             d4["prob_lists"]["locked_p_winner"]))

    WTA_DB = REPO_ROOT / "data" / "wta.db"
    conn = sqlite3.connect(f"file:{WTA_DB}?mode=ro", uri=True)
    matches = load_matches_with_serve_wta(conn, end_year=2026)
    print(f"matches: {len(matches)} max date "
          f"{max(m['tourney_date'] for m in matches)}", flush=True)
    date_by_key = {(m["tourney_id"], m["match_num"]): m["tourney_date"]
                   for m in matches}
    frozen_keys = [k for k in test_keys
                   if date_by_key[k] <= qm.FROZEN_TEST_CUTOFF]
    print(f"frozen keys (date <= {qm.FROZEN_TEST_CUTOFF}): {len(frozen_keys)}",
          flush=True)
    assert len(frozen_keys) == 3675

    weekly2 = WeeklyRankings.from_csv_glob(_default_weekly_glob(None))
    tq2, sub2, qs2 = qm.load_qual_feeds()
    print(f"module qual feeds: tour_raw={qs2['tour_qual_raw']} "
          f"tour={qs2['n_tour_qual']} "
          f"tour_dropped={len(qs2['tour_qual_deduped'])} "
          f"sub_raw={qs2['sub_tour_raw']} sub={qs2['n_sub_tour']} "
          f"sub_dropped={len(qs2['sub_tour_deduped'])} "
          f"read={qs2['n_rows_read']} files={qs2['n_files']}", flush=True)
    matches2, dob2, tmm2 = load_history(conn)
    state = qm.WtaTwentyColQmState(dob2, tmm2, weekly2,
                                   tour_qual=tq2, sub_tour=sub2)
    captured = {}
    y_by_key = {}

    def on_scored(m, st):
        w_id, l_id = m["winner_id"], m["loser_id"]
        a_id, b_id = (w_id, l_id) if w_id < l_id else (l_id, w_id)
        x = st.features(
            a_id, b_id, m["surface"], m["tourney_date"],
            tourney_id=m["tourney_id"],
            weekly_date=approx_match_date(m["tourney_date"],
                                          m.get("round")))
        key = (m["tourney_id"], m["match_num"])
        captured[key] = x
        y_by_key[key] = 1 if a_id == w_id else 0

    state.walk(matches2, on_scored=on_scored)
    print(f"module walk captured: {len(captured)}; "
          f"module Elo overall (POST-DEDUPE): "
          f"Sabalenka={state.elo_overall(214544):.4f} "
          f"Swiatek={state.elo_overall(216347):.4f} "
          f"(accepted baseline 2132.28 / 2116.78)", flush=True)
    assert set(test_keys) <= set(captured), "test keys missing from walk"

    def pwinners(keys, coef, mean, scale):
        ps = []
        for key in keys:
            x21 = captured[key]
            use = x21 if len(coef) == 21 else x21[:20]
            pa = p_from(use, coef, mean, scale)
            ps.append(pa if y_by_key[key] == 1 else 1.0 - pa)
        return ps

    # --- Verification gates: re-scored full-test Brier must reproduce. ---
    p21_supp = pwinners(test_keys, qm.D4_COEF,
                        qm.D4_SCALER_MEAN, qm.D4_SCALER_SCALE)
    _check("WTA 21-col supplementary", brier(p21_supp),
           EXPECT["wta_21col_supp"], TOL_FULL)
    p21_frozen = pwinners(frozen_keys, qm.D4_COEF,
                          qm.D4_SCALER_MEAN, qm.D4_SCALER_SCALE)
    _check("WTA 21-col frozen", brier(p21_frozen),
           EXPECT["wta_21col_frozen"], TOL_FULL)
    p20base_supp = pwinners(test_keys, qm.QM_COEF,
                            qm.QM_SCALER_MEAN, qm.QM_SCALER_SCALE)
    _check("WTA 20-col base supplementary", brier(p20base_supp),
           EXPECT["wta_20col_base_supp"], TOL_6DP)
    p20base_frozen = pwinners(frozen_keys, qm.QM_COEF,
                              qm.QM_SCALER_MEAN, qm.QM_SCALER_SCALE)
    _check("WTA 20-col base frozen", brier(p20base_frozen),
           EXPECT["wta_20col_base_frozen"], TOL_6DP)
    p_locked_supp = [locked_by_key[k] for k in test_keys]
    _check("WTA 20-col locked supplementary", brier(p_locked_supp),
           EXPECT["wta_20col_locked_supp"], TOL_FULL)
    p_locked_frozen = [locked_by_key[k] for k in frozen_keys]
    _check("WTA 20-col locked frozen", brier(p_locked_frozen),
           EXPECT["wta_20col_locked_frozen"], TOL_FULL)

    # --- Market matching (same basis as the D4 locked-test run). ---
    match_by_key = {(m["tourney_id"], m["match_num"]): m for m in matches}
    test_matches = [match_by_key[k] for k in test_keys]
    matched_keys, report = matched_pinnacle_test_wta(
        test_matches, years=(2025, 2026))
    for year in (2025, 2026):
        r = report[year]
        print(f"Valuebetennis {year}: scored={r['n_scored']} "
              f"matched={r['n_matched']} coverage={r['coverage']:.1%} "
              f"unmatched={r['unmatched_reasons']}", flush=True)
    test_pos = {k: i for i, k in enumerate(test_keys)}
    frozen_pos = {k: i for i, k in enumerate(frozen_keys)}
    supp_matched = [k for k in matched_keys if k in test_pos]
    frozen_matched = [k for k in matched_keys if k in frozen_pos]
    print(f"WTA matched on supplementary set: {len(supp_matched)}/"
          f"{len(test_keys)} coverage={len(supp_matched) / len(test_keys):.1%} "
          f"(D4 run: 4498/4960 = 90.7%, Pinnacle ~0.206)", flush=True)
    print(f"WTA matched on frozen set: {len(frozen_matched)}/"
          f"{len(frozen_keys)} coverage={len(frozen_matched) / len(frozen_keys):.1%}",
          flush=True)

    # Build per-key probability dicts (test_keys order for supp lists,
    # frozen_keys order for frozen lists) so both sets share one path.
    p21_by_key = dict(zip(test_keys, p21_supp))
    p20base_by_key = dict(zip(test_keys, p20base_supp))
    p_locked_by_key = dict(zip(test_keys, p_locked_supp))

    def gap(keys, label):
        p_m = [p21_by_key[k] for k in keys]
        p_l = [p_locked_by_key[k] for k in keys]
        p_b = [p20base_by_key[k] for k in keys]
        mkt = [matched_keys[k] for k in keys]
        g = _gap_block(p_m, p_l, mkt)
        g["base_20col_brier"] = score_outcome(p_b)["brier"]
        g["base_vs_pinnacle"] = paired_diff(p_b, mkt)
        print(f"  {label} (n={len(keys)}): model={g['model_brier']:.6f} "
              f"pinnacle={g['pinnacle_brier']:.6f} "
              f"D={g['model_vs_pinnacle']['D']:.6f} "
              f"({_points(g['model_vs_pinnacle']['D']):+.3f} pts) "
              f"z={g['model_vs_pinnacle']['z']:+.2f}; "
              f"locked={g['locked_model_brier']:.6f} "
              f"D={g['locked_vs_pinnacle']['D']:.6f} "
              f"({_points(g['locked_vs_pinnacle']['D']):+.3f} pts)",
              flush=True)
        return g

    out = {"test_sets": {
               "frozen": "WTA frozen primary, 2025 + 2026H1, n=3,675",
               "supplementary": "WTA supplementary, 2025 + full 2026, n=4,961"},
           "model": "WTA 21-col D4 (qual-merged 20 + chall), NEW re-baseline "
                    "Elo post-dedupe (Sabalenka 2132.28, Swiatek 2116.78)",
           "locked_reference": "WTA 20-col frozen (d4combo_locked_test_wta.json "
                               "locked_p_winner; frozen Elo unchanged)",
           "coverage_by_year": {
               str(y): {"n_scored": report[y]["n_scored"],
                        "n_matched": report[y]["n_matched"],
                        "coverage": report[y]["coverage"],
                        "unmatched_reasons": report[y]["unmatched_reasons"]}
               for y in (2025, 2026)},
           "frozen": None, "supplementary": None}
    out["frozen"] = gap(frozen_matched, "WTA frozen")
    out["frozen"]["n_scored_test"] = len(frozen_keys)
    out["frozen"]["coverage"] = len(frozen_matched) / len(frozen_keys)
    out["supplementary"] = gap(supp_matched, "WTA supplementary")
    out["supplementary"]["n_scored_test"] = len(test_keys)
    out["supplementary"]["coverage"] = len(supp_matched) / len(test_keys)
    # Per-year breakdown on the supplementary matched subset.
    out["supplementary_by_year"] = {}
    for year in (2025, 2026):
        keys = [k for k in supp_matched
                if match_by_key[k]["tourney_date"].year == year]
        g = gap(keys, f"WTA supplementary {year}")
        g["n_scored_test"] = report[year]["n_scored"]
        g["coverage"] = len(keys) / report[year]["n_scored"]
        out["supplementary_by_year"][str(year)] = g
    conn.close()
    return out


def main():
    atp = run_atp()
    wta = run_wta()
    out = {
        "source": "Valuebetennis Pinnacle closing odds (cote*_cloture), "
                  "neighbouring-year pools, align_matches + devig, "
                  "winner-side probability. Same basis as the existing "
                  "market gaps (market_gap_atp_2025_2026.json, "
                  "locked_test_d4_wta.json market block).",
        "models": "NEW adopted D4 models with the NEW ITF-backfill "
                  "re-baseline Elo (ATP Sinner 2409.81 / Alcaraz 2332.38; "
                  "WTA Sabalenka 2132.28 / Swiatek 2116.78 post-dedupe). "
                  "Probabilities re-scored via the wired module walks; "
                  "full-test Brier verified to reproduce the new V1 values "
                  "before any gap was computed.",
        "points": "1 point = 0.01 Brier. Gap D = model Brier minus "
                  "Pinnacle Brier (positive = model worse than market).",
        "atp": atp,
        "wta": wta,
    }
    (OUT_DIR / "market_gap_d4_rebaseline_20261231.json").write_text(
        json.dumps(out, indent=1))
    print("wrote scripts/backtest/outputs/"
          "market_gap_d4_rebaseline_20261231.json", flush=True)


if __name__ == "__main__":
    main()
