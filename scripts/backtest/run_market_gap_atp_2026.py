#!/usr/bin/env python3
"""ATP market gap 2026 + unified 2025-2026, Valuebetennis Pinnacle closing.

Follows the WTA precedent (wta_odds.matched_pinnacle_test_wta) for the
Valuebetennis-based market gap, and mirrors run_locked_test_homeglicko
for the row rebuild + refit gates.

Method:
- Rows rebuilt from source to 2026 (build_rows_d1d2) because the
  selection pickle has no test rows. Homeglicko columns patched in.
  Rebuilt train/validate rows must match the selection pickle
  bit-identically, or the run aborts before touching the test set.
- The three models (frozen 20-col, 10% 21-col, 10% new 22-col) are
  refit on train with frozen C/l1_ratio; each must reproduce its
  frozen validation Brier (+- 0.0005) and coefficients (max |diff| <
  1e-6). Test predictions come from the refits.
- Market matching: Valuebetennis CSVs, ATP main-tour categories,
  Pinnacle closing odds, neighbouring-year pools (2025 -> 2024/25/26;
  2026 -> 2025/26), aligned by align_matches, de-vigged by
  metrics.devig, winner-side probability. PRIMARY: unfiltered test
  rows (n=5,187), matching the locked-test primary.
- Consistency check: the 2025 Valuebetennis matched n and D values
  are compared against the tennis-data 2025 numbers in the frozen
  locked-test files (n_matched=2,364; Elo D=0.013133; 20-col
  D=0.011260; 21-col D=0.011700; 22-col D=0.011652). The 2025
  tennis-data numbers came from tennis-data.co.uk xlsx, a different
  source with different coverage, so a discrepancy is expected and
  is reported, not hidden. The pooled 2025-2026 gap is computed on
  the Valuebetennis basis for both years (internally consistent).
- Report only. Does NOT adopt, deploy, commit, or change any model,
  default, or existing file.

Writes scripts/backtest/outputs/market_gap_atp_2025_2026.json.

Usage (repo root, project venv):
    .venv/bin/python -m scripts.backtest.run_market_gap_atp_2026
"""

import json
import math
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from align import align_matches  # noqa: E402
from db import get_connection  # noqa: E402
from logreg import (  # noqa: E402
    Standardizer,
    fit_logreg,
    load_dob,
    load_ioc,
    load_matches_with_serve,
    load_year_end_rankings,
    predict_proba,
    tour_mean_minutes,
)
from metrics import devig, paired_diff, score_outcome  # noqa: E402
from names import name_key  # noqa: E402
from odds import read_valuebetennis_csv  # noqa: E402
from run_logreg_round4_atp_d1d2_z10 import (  # noqa: E402
    COL as COL_D1D2,
    WeeklyRankings,
    build_rows_d1d2,
)
from run_logreg_serve import _p_winner  # noqa: E402
from run_z10_homeglicko_select import (  # noqa: E402
    RD_THRESHOLD,
    _patch_homeglicko,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"
DATA_DIR = Path(__file__).resolve().parent / "data"

# Frozen models (selection JSONs, 'final').
SEL22 = json.loads(
    (OUT_DIR / "logreg_round4_atp_d1d2_z10_homeglicko.json").read_text()
)["final"]
Z10 = json.loads(
    (OUT_DIR / "logreg_round4_atp_d1d2_z10.json").read_text()
)["final"]
FROZEN20 = json.loads(
    (OUT_DIR / "logreg_round4.json").read_text()
)["final"]

# Tennis-data 2025 reference (frozen locked-test files).
TD_2025 = {
    "n_scored_2025": 2862,
    "n_matched": 2364,
    "coverage": 2364 / 2862,
    "baseline_vs_pinnacle_D": 0.01313329497170672,
    "frozen20_vs_pinnacle_D": 0.011260051514108,
    "earlier10_vs_pinnacle_D": 0.011700,
    "model22_vs_pinnacle_D": 0.011652,
    "source": "tennis-data.co.uk xlsx 2024+2025 pool",
}

ATP_WEEKLY_GLOB = str(REPO_ROOT.parent / "data" / "tennis_atp"
                      / "atp_rankings_*.csv")
SEL_ROWS_PICKLE = OUT_DIR / "atp_rows_round4_atp_d1d2_z10_homeglicko.pkl"


def _fit_frozen(train_rows, cols, C, l1):
    Xtr = np.array([r["x"] for r in train_rows])[:, cols]
    ytr = np.array([r["y"] for r in train_rows])
    scaler = Standardizer().fit(Xtr)
    clf = fit_logreg(scaler.transform(Xtr), ytr, C, l1)
    return clf, scaler


def _p_winner_list(clf, scaler, rows, cols):
    X = np.array([r["x"] for r in rows])[:, cols]
    p_a = predict_proba(clf, scaler.transform(X))
    return [_p_winner(p, r["y"]) for p, r in zip(p_a, rows)]


def _matched_vb_keys_atp(matches, years):
    """(tourney_id, match_num) -> Pinnacle prob of the winner, per year.

    Mirrors wta_odds.matched_pinnacle_test_wta, but for ATP using
    odds.read_valuebetennis_csv. For each year, the odds pool is the
    neighbouring-year Valuebetennis files (year-1, year, year+1);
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


def _gap_block(p_model, p_base, mkt, label):
    """Market-gap block for one model on one matched subset."""
    return {
        "n": len(mkt),
        "model_brier": score_outcome(p_model)["brier"],
        "baseline_brier": score_outcome(p_base)["brier"],
        "pinnacle_brier": score_outcome(mkt)["brier"],
        "model_vs_pinnacle": paired_diff(p_model, mkt),
        "baseline_vs_pinnacle": paired_diff(p_base, mkt),
    }


def main():
    conn = get_connection()
    matches = load_matches_with_serve(conn, end_year=2026)
    max_date = max(m["tourney_date"] for m in matches)
    print(f"Matches loaded (to 2026): {len(matches)}; max date {max_date}")
    assert max_date.year == 2026
    weekly = WeeklyRankings.from_csv_glob(ATP_WEEKLY_GLOB)
    dob = load_dob(conn)
    rankings = load_year_end_rankings(conn)
    ioc = load_ioc(conn)
    tour_mean_min = tour_mean_minutes(matches)

    # --- Rebuild rows from source to 2026. ---
    rows, cov = build_rows_d1d2(matches, dob, tour_mean_min, rankings,
                                weekly=weekly)
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "validate"]
    test_rows_all = [r for r in rows if r["split"] == "test"]
    print(f"Rows rebuilt: train={len(train_rows)} "
          f"validate={len(val_rows)} test={len(test_rows_all)}")
    assert len(train_rows) == 59167, len(train_rows)
    assert len(val_rows) == 5464, len(val_rows)
    assert len(test_rows_all) == 5187, len(test_rows_all)
    test25 = [r for r in test_rows_all if r["year"] == 2025]
    test26 = [r for r in test_rows_all if r["year"] == 2026]
    assert len(test25) == 2586 and len(test26) == 2601
    print("  counts verified: train=59167 val=5464 test=5187 "
          "(2025=2586, 2026=2601)")

    # --- Patch homeglicko columns (22-col model needs them). ---
    from glicko import compute_glicko_features  # noqa: E402
    glicko = compute_glicko_features(matches)
    patch_cov = _patch_homeglicko(rows, matches, ioc, glicko, RD_THRESHOLD)
    print(f"Patch coverage: home nonzero {patch_cov['home_nonzero']}/"
          f"{patch_cov['n']}; gate on {patch_cov['gate_on']}/"
          f"{patch_cov['n']}")

    # --- Verify rebuilt train/validate rows vs selection pickle. ---
    with open(SEL_ROWS_PICKLE, "rb") as f:
        sel_rows = pickle.load(f)
    sel_by_key = {r["key"]: r for r in sel_rows}
    new_by_key = {r["key"]: r for r in rows}
    shared = sorted(set(sel_by_key) & set(new_by_key))
    assert len(shared) == len(sel_rows)
    worst_x = 0.0
    worst_pbase = 0.0
    worst_y = 0
    for key in shared:
        s, n = sel_by_key[key], new_by_key[key]
        for c in range(len(s["x"])):
            d = abs(s["x"][c] - n["x"][c])
            if d > worst_x:
                worst_x = d
        worst_pbase = max(worst_pbase,
                          abs(s["p_base_winner"] - n["p_base_winner"]))
        if s["y"] != n["y"]:
            worst_y += 1
    print(f"Rebuild check: shared={len(shared)} max |x diff|={worst_x:.3e} "
          f"max |p_base diff|={worst_pbase:.3e} y mismatches={worst_y}")
    assert worst_x == 0.0 and worst_pbase == 0.0 and worst_y == 0
    print("  rebuild check PASSED")

    # --- Refit gates for all three models. ---
    models = {}
    for label, sel in (("frozen20", FROZEN20), ("earlier10", Z10),
                       ("new22", SEL22)):
        cols = [COL_D1D2[n] for n in sel["adopted_columns"]]
        clf, scaler = _fit_frozen(train_rows, cols, sel["C"],
                                  sel["l1_ratio"])
        p_val = _p_winner_list(clf, scaler, val_rows, cols)
        vb = score_outcome(p_val)["brier"]
        coef = [float(c) for c in clf.coef_[0]]
        mc = max(abs(a - b) for a, b in zip(coef, sel["coef"]))
        print(f"Refit {label} ({len(cols)} cols): val Brier={vb:.6f} "
              f"(frozen {sel['val_brier']:.6f}), max |coef diff|={mc:.2e}")
        assert abs(vb - sel["val_brier"]) < 0.0005
        assert mc < 1e-6
        models[label] = (clf, scaler, cols)
    print("  all refit gates PASSED")

    # --- Test predictions (PRIMARY: unfiltered, n=5,187). ---
    test_rows = list(test_rows_all)
    base_p = [r["p_base_winner"] for r in test_rows]
    p20 = _p_winner_list(*models["frozen20"][:2], test_rows,
                         models["frozen20"][2])
    p10 = _p_winner_list(*models["earlier10"][:2], test_rows,
                         models["earlier10"][2])
    p22 = _p_winner_list(*models["new22"][:2], test_rows,
                         models["new22"][2])
    # Sanity: recomputed full-test Briers must match the locked-test JSONs.
    for label, p, expect in (
            ("baseline", base_p, 0.2192221805410748),
            ("frozen20", p20, 0.2156862885972359),
            ("earlier10", p10, 0.21506083629101902),
            ("new22", p22, 0.21503961439296687)):
        b = score_outcome(p)["brier"]
        print(f"  test Brier {label}: recomputed={b:.6f} locked-test={expect:.6f}")
        assert abs(b - expect) < 1e-9, f"{label} test Brier moved!"
    print("  test Brier reproduction PASSED (all four match locked-test JSONs)")

    # --- Valuebetennis matching (ATP, closing odds). ---
    # Map test-row keys to the underlying match dicts for alignment.
    match_by_key = {(m["tourney_id"], m["match_num"]): m for m in matches}
    test_matches = [match_by_key[r["key"]] for r in test_rows]
    matched_keys, report = _matched_vb_keys_atp(test_matches, (2025, 2026))
    for year in (2025, 2026):
        r = report[year]
        print(f"Valuebetennis {year}: scored={r['n_scored']} "
              f"matched={r['n_matched']} coverage={r['coverage']:.1%} "
              f"pool_rows={r['odds_rows_in_pool']} "
              f"unmatched={r['unmatched_reasons']}")

    # --- Consistency check: 2025 Valuebetennis vs tennis-data. ---
    td = TD_2025
    print(f"Consistency check (2025): Valuebetennis matched="
          f"{report[2025]['n_matched']} vs tennis-data "
          f"{td['n_matched']} (diff "
          f"{report[2025]['n_matched'] - td['n_matched']:+d})")

    # --- Market gaps per year + pooled. ---
    test_pos = {r["key"]: i for i, r in enumerate(test_rows)}
    out_years = {}
    pooled_keys = []
    for year in (2025, 2026):
        keys = [k for k in matched_keys
                if match_by_key[k]["tourney_date"].year == year
                and k in test_pos]
        pooled_keys.extend(keys)
        p_b = [base_p[test_pos[k]] for k in keys]
        p_20 = [p20[test_pos[k]] for k in keys]
        p_10 = [p10[test_pos[k]] for k in keys]
        p_22 = [p22[test_pos[k]] for k in keys]
        mkt = [matched_keys[k] for k in keys]
        out_years[str(year)] = {
            "n_scored_test": report[year]["n_scored"],
            "n_matched": len(keys),
            "coverage": len(keys) / report[year]["n_scored"],
            "unmatched_reasons": report[year]["unmatched_reasons"],
            "odds_rows_in_pool": report[year]["odds_rows_in_pool"],
            "baseline": _gap_block(p_b, p_b, mkt, "baseline"),
            "frozen20_5pct": _gap_block(p_20, p_b, mkt, "frozen20"),
            "earlier10_21col": _gap_block(p_10, p_b, mkt, "earlier10"),
            "new22_10pct": _gap_block(p_22, p_b, mkt, "new22"),
        }
        # The baseline block's model_vs_pinnacle IS baseline_vs_pinnacle;
        # keep the explicit key for clarity.
        out_years[str(year)]["baseline"]["baseline_vs_pinnacle"] = \
            out_years[str(year)]["baseline"]["model_vs_pinnacle"]
        print(f"Market gap {year} (Valuebetennis, n={len(keys)}): "
              f"Elo D={out_years[str(year)]['baseline']['model_vs_pinnacle']['D']:.6f}; "
              f"20-col D={out_years[str(year)]['frozen20_5pct']['model_vs_pinnacle']['D']:.6f}; "
              f"21-col D={out_years[str(year)]['earlier10_21col']['model_vs_pinnacle']['D']:.6f}; "
              f"22-col D={out_years[str(year)]['new22_10pct']['model_vs_pinnacle']['D']:.6f}")

    # Pooled 2025-2026 (simple pool of the two years' matched matches).
    p_b = [base_p[test_pos[k]] for k in pooled_keys]
    p_20 = [p20[test_pos[k]] for k in pooled_keys]
    p_10 = [p10[test_pos[k]] for k in pooled_keys]
    p_22 = [p22[test_pos[k]] for k in pooled_keys]
    mkt = [matched_keys[k] for k in pooled_keys]
    pooled = {
        "n_matched": len(pooled_keys),
        "n_scored_test": report[2025]["n_scored"] + report[2026]["n_scored"],
        "coverage": len(pooled_keys) / (report[2025]["n_scored"] + report[2026]["n_scored"]),
        "method": "simple pool of the 2025 and 2026 Valuebetennis matched subsets (same matches as the per-year blocks)",
        "baseline": _gap_block(p_b, p_b, mkt, "baseline"),
        "frozen20_5pct": _gap_block(p_20, p_b, mkt, "frozen20"),
        "earlier10_21col": _gap_block(p_10, p_b, mkt, "earlier10"),
        "new22_10pct": _gap_block(p_22, p_b, mkt, "new22"),
    }
    pooled["baseline"]["baseline_vs_pinnacle"] = \
        pooled["baseline"]["model_vs_pinnacle"]
    print(f"Market gap POOLED 2025-2026 (Valuebetennis, n={len(pooled_keys)}): "
          f"Elo D={pooled['baseline']['model_vs_pinnacle']['D']:.6f}; "
          f"20-col D={pooled['frozen20_5pct']['model_vs_pinnacle']['D']:.6f}; "
          f"21-col D={pooled['earlier10_21col']['model_vs_pinnacle']['D']:.6f}; "
          f"22-col D={pooled['new22_10pct']['model_vs_pinnacle']['D']:.6f}")

    # 10% vs 5% on the pooled basis (the user's question).
    d20 = pooled["frozen20_5pct"]["model_vs_pinnacle"]["D"]
    d10_21 = pooled["earlier10_21col"]["model_vs_pinnacle"]["D"]
    d10_22 = pooled["new22_10pct"]["model_vs_pinnacle"]["D"]
    print(f"10% vs 5% on pooled basis: 21-col minus 20-col = {d10_21 - d20:+.6f}; "
          f"22-col minus 20-col = {d10_22 - d20:+.6f} "
          f"(positive = 10% widens the gap)")

    out = {
        "source": "Valuebetennis Pinnacle closing odds (cote*_cloture), "
                  "ATP main-tour categories, neighbouring-year pools, "
                  "align_matches + devig, winner-side probability",
        "models": {
            "baseline": "Elo baseline (p_base_winner)",
            "frozen20_5pct": "frozen 20-col (5% line model), "
                             "logreg_round4.json final",
            "earlier10_21col": "10% line model, 21 cols, "
                               "logreg_round4_atp_d1d2_z10.json final",
            "new22_10pct": "10% line model, 22 cols (+home_x_elo), "
                           "logreg_round4_atp_d1d2_z10_homeglicko.json final",
        },
        "test_set": "ATP locked test, unfiltered, n=5,187 "
                    "(2025=2,586, 2026=2,601)",
        "per_year": out_years,
        "pooled_2025_2026": pooled,
        "comparison_10pct_vs_5pct_pooled": {
            "21col_minus_20col_D": d10_21 - d20,
            "22col_minus_20col_D": d10_22 - d20,
            "note": "positive = the 10% model widens the market gap "
                    "vs the 5% model on the unified Valuebetennis basis",
        },
        "consistency_check_2025_vs_tennis_data": {
            "tennis_data_reference": td,
            "valuebetennis_2025": {
                "n_matched": report[2025]["n_matched"],
                "n_scored_test": report[2025]["n_scored"],
                "coverage": report[2025]["coverage"],
                "baseline_D": out_years["2025"]["baseline"]["model_vs_pinnacle"]["D"],
                "frozen20_D": out_years["2025"]["frozen20_5pct"]["model_vs_pinnacle"]["D"],
                "earlier10_D": out_years["2025"]["earlier10_21col"]["model_vs_pinnacle"]["D"],
                "new22_D": out_years["2025"]["new22_10pct"]["model_vs_pinnacle"]["D"],
            },
            "note": "2025 tennis-data numbers used tennis-data.co.uk "
                    "xlsx (2024+2025 pool); Valuebetennis is a different "
                    "source with different coverage, so n_matched and D "
                    "need not reproduce exactly. The pooled 2025-2026 "
                    "gap uses the Valuebetennis basis for both years.",
        },
        "rebuild_check": {
            "train": len(train_rows), "validate": len(val_rows),
            "test": len(test_rows_all),
        },
    }
    (OUT_DIR / "market_gap_atp_2025_2026.json").write_text(
        json.dumps(out, indent=1))
    print("wrote scripts/backtest/outputs/market_gap_atp_2025_2026.json")


if __name__ == "__main__":
    main()
