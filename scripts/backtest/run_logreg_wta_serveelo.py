#!/usr/bin/env python3
"""Resume-style WTA screening: serve Elo / return Elo, z=-1.5.

The z=-1.5 run (logreg_round4_wta_z15.json) finished with 17 columns,
validation Brier 0.2151270181442264 (C=1.0, l1=1.0). The ace-pace
round (logreg_round4_wta_z15_acepace.json) left the final set
unchanged: both ace-pace batches dropped (hold +0.72, elo -1.20).
This driver tests paired serve/return Elo ratings
(wta_serveelo.py): two 1500-start, K=32 ratings per player, updated
on service games held, expected hold centered on the WTA tour hold
prior (offset +106.1). It is tested on top of the 17-col set that
already contains raw hold_diff/break_diff (joint-serve adopted at
-1.5), so this is a test of the dynamic, opponent-adjusted encoding
against the raw rates -- not a from-scratch serve test. Note the
caution: serve-resid (hold rate relative to Elo) already dropped on
WTA (z=+0.48), so the serve-vs-overall split has failed once.

It does NOT redo the ~2.5h full screening. The early batches cannot
change: the rows are rebuilt with the same walk plus two appended
serve-elo columns, and no batch before the new-features round ever
reads them. Instead:
  - rows are rebuilt fresh (pre-passes + walk) and verified identical
    to wta_rows_z15_acepace.pkl on all 57 shared columns (exact float
    equality), same row count / y / key / split / p_base_winner;
  - pre-pass values (rd_threshold, rate_coefs, n_snap,
    tour_mean_minutes) are verified against the z15 JSON;
  - a gate refits the z15 final 17 columns and REQUIRES exact
    reproduction (C=1.0, l1=1.0, val Brier 0.2151270) before any new
    phase runs;
  - the acepace batch table (all batches except handedness and the
    two ace-pace batches) is carried over verbatim; only the
    new-features round is run fresh (handedness, ace-pace-hold,
    ace-pace-elo, serve-elo), then the candidate re-checks and
    opening-vs-closing sections run with the identical code paths as
    the acepace resume driver.
  - an interim JSON is written after the new-features round.

Outputs: scripts/backtest/outputs/logreg_round4_wta_z15_serveelo.json
and wta_rows_z15_serveelo.pkl. The z15, acepace and -2.0 outputs are
never touched. The locked test is never run here; test rows are in
the cache but never read. No commit, no push, WTA only.
"""

import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import run_logreg_wta as _wta  # noqa: E402  (triggers FEATURE_NAMES rebind)
from glicko import compute_glicko_features  # noqa: E402
from logreg import tour_mean_minutes  # noqa: E402
from metrics import score_outcome  # noqa: E402
from run_logreg_wta import (  # noqa: E402
    COL,
    FEATURE_NAMES,
    OUT_DIR,
    WTA_LEVEL_TO_A,
    _fit_and_select,
    _fit_fixed,
    _paired_vs_baseline,
    _subgroup,
    _summarize,
    build_rows_wta,
    fit_elo_implied_rates_wta,
    get_wta_connection,
    load_acepace_wta,
    load_cpi_wta,
    load_dob_wta,
    load_hand_wta,
    load_ioc_wta,
    load_matches_with_serve_wta,
    load_year_end_rankings_wta,
    rd_median_threshold,
)
from wta_odds import matched_pinnacle_keys_wta  # noqa: E402

Z_BAR = -1.5
OUT_TAG = "_z15_serveelo"

Z15_FINAL_COLS = [
    "elo_diff", "rest_diff", "games7_diff", "games14_diff",
    "prevmin_diff", "welo_diff", "rd_diff", "elo_x_rdshrink",
    "age_diff", "age_x_bo5", "age_x_close", "age_x_load7",
    "hold_diff", "break_diff", "venue_winpct_diff",
    "ret_self_diff", "ret_opp_diff",
]
Z15_FINAL_VAL_BRIER = 0.2151270181442264
Z15_FINAL_C = 1.0
Z15_FINAL_L1 = 1.0


def main():
    print(f"z-bar = {Z_BAR}; out-tag = {OUT_TAG!r} "
          f"(serve-elo resume from z15 final set)")
    z15 = json.load(open(OUT_DIR / "logreg_round4_wta_z15.json"))
    acepace_prev = json.load(
        open(OUT_DIR / "logreg_round4_wta_z15_acepace.json"))
    z15_final = z15["final"]

    # --- pre-passes + walk (same code as run_logreg_wta.main) ---
    conn = get_wta_connection()
    matches = load_matches_with_serve_wta(conn, end_year=2026)
    dob = load_dob_wta(conn)
    rankings = load_year_end_rankings_wta(conn)
    ioc = load_ioc_wta(conn)
    hand = load_hand_wta(conn)
    cpi = load_cpi_wta()
    acepace = load_acepace_wta()
    tour_mean_min = tour_mean_minutes(matches)
    print(f"Matches loaded: {len(matches)}; ace-pace entries = {len(acepace)}")
    glicko = compute_glicko_features(matches)
    rd_threshold = rd_median_threshold(matches, glicko)
    rate_coefs, n_snap = fit_elo_implied_rates_wta(matches)
    print(f"Pre-passes: rd_threshold={rd_threshold:.4f}, "
          f"rate_fit_n={n_snap}, tour_mean_min={tour_mean_min:.4f}")

    # --- pre-pass values must match the z15 JSON exactly ---
    pre_ok = (
        abs(rd_threshold - z15_final["rd_threshold"]) < 1e-9
        and abs(rate_coefs["hold"][0] - z15_final["rate_coefs"]["hold"][0]) < 1e-9
        and abs(rate_coefs["hold"][1] - z15_final["rate_coefs"]["hold"][1]) < 1e-12
        and abs(rate_coefs["break"][0] - z15_final["rate_coefs"]["break"][0]) < 1e-9
        and abs(rate_coefs["break"][1] - z15_final["rate_coefs"]["break"][1]) < 1e-12
        and n_snap == z15_final["rate_fit_n_players"]
        and abs(tour_mean_min - z15["data"]["tour_mean_minutes"]) < 1e-9
    )
    print(f"PRE-PASS CHECK vs z15 JSON: {'PASS' if pre_ok else 'FAIL'}")
    if not pre_ok:
        print("Pre-pass values differ from the z15 run; refusing to continue.")
        return 1

    rows, cov = build_rows_wta(matches, dob, tour_mean_min, rankings, ioc,
                               glicko, rd_threshold, rate_coefs,
                               hand=hand, cpi=cpi, acepace=acepace)
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "validate"]
    test_rows = [r for r in rows if r["split"] == "test"]
    print(f"Rows rebuilt: train={len(train_rows)} validate={len(val_rows)} "
          f"test={len(test_rows)} (test NEVER read here)")
    print(f"Coverage: ace-pace present {cov['acepace_known']}/{cov['acepace_n']} "
          f"({cov['acepace_known'] / cov['acepace_n']:.1%}), "
          f"ace-pace-x-hold nonzero {cov['acepace_nonzero']}/{cov['acepace_n']}, "
          f"ace-pace-x-elo nonzero {cov['acepace_elo_nonzero']}/{cov['acepace_n']}; "
          f"serve-elo both-history {cov['serveelo_both_hist']}/{cov['serveelo_n']} "
          f"({cov['serveelo_both_hist'] / cov['serveelo_n']:.1%}), "
          f"serve-elo nonzero {cov['serveelo_nonzero']}/{cov['serveelo_n']}, "
          f"players with serve history {cov['serveelo_players_with_hist']}")
    # Serve-elo diff distribution on validation (sanity + report).
    import statistics as _st
    _se = [r["x"][COL["serve_elo_diff"]] for r in val_rows]
    _re = [r["x"][COL["return_elo_diff"]] for r in val_rows]
    serveelo_dist = {
        "serve_elo_diff": {"mean": _st.mean(_se), "stdev": _st.stdev(_se),
                           "min": min(_se), "max": max(_se),
                           "nonzero": sum(1 for v in _se if v != 0.0)},
        "return_elo_diff": {"mean": _st.mean(_re), "stdev": _st.stdev(_re),
                            "min": min(_re), "max": max(_re),
                            "nonzero": sum(1 for v in _re if v != 0.0)},
    }
    print(f"Serve-elo diffs on validation: serve mean={serveelo_dist['serve_elo_diff']['mean']:.1f} "
          f"sd={serveelo_dist['serve_elo_diff']['stdev']:.1f} "
          f"range=[{serveelo_dist['serve_elo_diff']['min']:.1f}, {serveelo_dist['serve_elo_diff']['max']:.1f}]; "
          f"return mean={serveelo_dist['return_elo_diff']['mean']:.1f} "
          f"sd={serveelo_dist['return_elo_diff']['stdev']:.1f} "
          f"range=[{serveelo_dist['return_elo_diff']['min']:.1f}, {serveelo_dist['return_elo_diff']['max']:.1f}]")

    # --- row identity vs the acepace cache (57 shared columns, exact) ---
    old_rows = pickle.load(open(OUT_DIR / "wta_rows_z15_acepace.pkl", "rb"))
    ident_ok = len(rows) == len(old_rows)
    n_checked = 0
    if ident_ok:
        for r_new, r_old in zip(rows, old_rows):
            if (r_new["year"] != r_old["year"]
                    or r_new["split"] != r_old["split"]
                    or r_new["y"] != r_old["y"]
                    or r_new["key"] != r_old["key"]
                    or r_new["p_base_winner"] != r_old["p_base_winner"]
                    or r_new["x"][:57] != r_old["x"]):
                ident_ok = False
                print(f"ROW MISMATCH at key {r_new['key']}")
                break
            n_checked += 1
    print(f"ROW IDENTITY vs wta_rows_z15_acepace.pkl (57 shared cols, exact): "
          f"{'PASS' if ident_ok else 'FAIL'} ({n_checked} rows checked)")
    if not ident_ok:
        print("Rows differ from the z15 run; refusing to continue.")
        return 1

    matched_keys = matched_pinnacle_keys_wta(matches, (2023, 2024),
                                             which="closing")
    base_p_win = [r["p_base_winner"] for r in val_rows]
    base_brier = score_outcome(base_p_win)["brier"]
    print(f"WTA locked-baseline validation Brier = {base_brier:.4f}")
    print(f"Pinnacle closing matched on validation: {len(matched_keys)}")

    # --- gate: refit the z15 final 17 columns, verify exact ---
    adopted_cols = [COL[n] for n in Z15_FINAL_COLS]
    best, _grid = _fit_and_select(train_rows, val_rows, adopted_cols,
                                  "serveelo resume gate (z15 final 17 cols)")
    best_p_win = best["p_winner_val"]
    _summarize(best, "serveelo resume gate", base_p_win,
               best_p_win, val_rows, matched_keys)
    ok = (best["C"] == Z15_FINAL_C
          and best["l1_ratio"] == Z15_FINAL_L1
          and abs(best["val_brier"] - Z15_FINAL_VAL_BRIER) < 0.00005)
    print(f"GATE: C={best['C']} l1={best['l1_ratio']} "
          f"val Brier={best['val_brier']:.7f} "
          f"(z15: {Z15_FINAL_VAL_BRIER:.7f}) -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        print("GATE MISMATCH: refit does not reproduce the z15 final set; "
              "refusing to continue.")
        return 1
    cur_best = best
    cur_p_win = best_p_win

    # --- carry over the z15 batch table (all but the new-features round) ---
    results = {
        "serveelo_resume": {
            "adopted": True,
            "note": ("resumed from the z15 final 17-col set "
                     "(logreg_round4_wta_z15.json), via the acepace round "
                     "(logreg_round4_wta_z15_acepace.json, final set "
                     "unchanged); rows rebuilt with two appended serve-elo "
                     "columns and verified identical to "
                     "wta_rows_z15_acepace.pkl on all 57 shared columns; "
                     "gate refit reproduced the z15 final exactly (C=1.0 "
                     "l1=1.0 val Brier 0.2151270); batches before the "
                     "new-features round are carried over verbatim from "
                     "the acepace JSON (they cannot change: no earlier "
                     "batch reads the new columns); only the new-features "
                     "round is run fresh (handedness, ace-pace-hold, "
                     "ace-pace-elo, serve-elo)"),
            "z15_final_columns": Z15_FINAL_COLS,
            "z15_final_val_brier": best["val_brier"],
        },
    }
    for label, entry in acepace_prev["batches"].items():
        if label in ("acepace_resume", "handedness",
                     "ace-pace-hold", "ace-pace-elo"):
            continue
        results[label] = entry
    print(f"Carried over {len(results) - 1} batch entries from the acepace JSON")

    def run_batch(label, extra_cols, note=None, store=None):
        """Test one batch on top of the adopted set (same as the
        original runner)."""
        nonlocal adopted_cols, cur_best, cur_p_win
        extra = [c for c in extra_cols if c not in adopted_cols]
        if not extra:
            print(f"  {label}: skipped (all columns already adopted)")
            return False
        cols = adopted_cols + extra
        best, _grid = _fit_and_select(train_rows, val_rows, cols, label)
        _summarize(best, label, base_p_win, cur_p_win, val_rows, matched_keys)
        d = best["paired_vs_current_best"]
        adopted = d["z"] <= Z_BAR
        best["adopted"] = adopted
        best["note"] = note
        (store if store is not None else results)[label] = best
        print(f"    -> {'ADOPT' if adopted else 'DROP'} "
              f"(paired z vs current best = {d['z']:.2f})")
        if adopted:
            adopted_cols = list(cols)
            refit, _ = _fit_and_select(train_rows, val_rows, cols,
                                       label + " (adopted refit)")
            cur_p_win = refit["p_winner_val"]
            cur_best = best
        return adopted

    # ---- new-features round (fresh): handedness + ace-pace + serve-elo ----
    print("== new-features round (serve-elo appended last) ==")
    run_batch("handedness", [COL["hand_lr_diff"]],
              note="left-vs-right pairing: +1 A left/B right, "
                   "-1 A right/B left, 0 otherwise (same hand or unknown); "
                   "re-run for a complete table (z15: z=-0.51, DROP)")
    run_batch("ace-pace-hold", [COL["acepace_x_hold_diff"]],
              note="ace-based tournament pace (wta_acepace.py, prior-3-year "
                   "mean rating, centered 1.0/0.15) x career surface hold "
                   "diff; missing pace -> 0 (neutral); validation coverage "
                   "86.6% (CPI was 19.3%); replaces the CPI court-pace batch")
    run_batch("ace-pace-elo", [COL["acepace_x_elo_diff"]],
              note="same ace pace x elo_diff: does pace moderate the Elo "
                   "slope (fast courts reward the favourite's edge)?")
    run_batch("serve-elo", [COL["serve_elo_diff"], COL["return_elo_diff"]],
              note="paired serve/return Elo (wta_serveelo.py): 1500 start, "
                   "K=32, 400-scale logistic, expected hold centered on the "
                   "WTA tour hold prior 0.6481 (offset +106.1); updated on "
                   "service games held vs the opponent's return rating; no "
                   "surface split; matches without serve stats skipped; "
                   "tested on top of the 17-col set that already contains "
                   "raw hold_diff/break_diff, so this is the incremental "
                   "value of the dynamic opponent-adjusted encoding")

    final_cols = list(adopted_cols)
    final_names = [FEATURE_NAMES[c] for c in final_cols]
    print(f"Final adopted set (before candidate re-checks): {final_names}")
    print(f"Final validation Brier={cur_best['val_brier']:.4f} "
          f"vs Pinnacle D={cur_best['vs_pinnacle']['D']:.4f}")

    # ---- interim checkpoint (insurance against another restart) ----
    interim = {
        "resume_note": "interim dump after the new-features round; "
                       "candidate re-checks + opening vs closing not yet run",
        "adopted_columns_before_rechecks": final_names,
        "val_brier_before_rechecks": cur_best["val_brier"],
        "batches": results,
    }
    with open(OUT_DIR / f"logreg_round4_wta{OUT_TAG}_interim.json", "w") as f:
        json.dump(interim, f, indent=2)
    print(f"Wrote interim checkpoint logreg_round4_wta{OUT_TAG}_interim.json")

    # ---- near-line candidate re-checks on validation ----
    # Identical code path to the z15 resume driver: each candidate
    # alone on top of the final set, fit at the final model's
    # (C, l1_ratio). ret_self gets the subgroup analysis and the
    # relaxed rule.
    print("== candidate re-checks on validation ==")
    cand_results = {}
    final_C, final_l1 = cur_best["C"], cur_best["l1_ratio"]
    final_p_win = cur_p_win
    masks = {
        "ret_self": [r["x"][COL["ret_self_diff"]] != 0.0 for r in val_rows],
        "ret_opp": [r["x"][COL["ret_opp_diff"]] != 0.0 for r in val_rows],
        "event_games": [r["x"][COL["event_games_diff"]] != 0.0 for r in val_rows],
        "glicko_gate": [r["x"][COL["elo_x_highrd"]] != 0.0 for r in val_rows],
        "home_x_elo": [r["x"][COL["home_x_elo"]] != 0.0 for r in val_rows],
    }
    candidates = {
        "ret_self": [COL["ret_self_diff"]],
        "event_games": [COL["event_games_diff"]],
        "serve_joint": [COL["first_win_diff"], COL["second_win_diff"],
                        COL["ace_rate_diff"], COL["df_rate_diff"],
                        COL["bp_conv_diff"], COL["bp_save_diff"]],
        "home_x_elo": [COL["home_x_elo"]],
        "glicko_gate": [COL["elo_x_highrd"]],
    }
    column_scales = {}
    for label, extra in candidates.items():
        extra_new = [c for c in extra if c not in final_cols]
        if not extra_new:
            cand_results[label] = {
                "adopted": False,
                "note": "already in the final set; no re-check needed",
            }
            print(f"  candidate {label}: already in final set, no re-check")
            continue
        cols = final_cols + extra_new
        res = _fit_fixed(train_rows, val_rows, cols, final_C, final_l1)
        p_win = res["p_winner_val"]
        paired = _paired_vs_baseline(p_win, final_p_win)
        entry = {
            "cols": [FEATURE_NAMES[c] for c in extra_new],
            "C": final_C, "l1_ratio": final_l1,
            "val_brier": res["val_brier"],
            "paired_vs_final": {k: (float(v) if isinstance(v, float) else v)
                                for k, v in paired.items()},
            "trigger_rate": (sum(masks[label]) / len(val_rows)
                             if label in masks else None),
        }
        if label == "ret_self":
            entry["subgroups"] = {
                "ret_self": _subgroup(p_win, final_p_win, masks["ret_self"]),
                "ret_any": _subgroup(
                    p_win, final_p_win,
                    [a or b for a, b in zip(masks["ret_self"], masks["ret_opp"])]),
            }
            print(f"  candidate ret_self: val Brier={res['val_brier']:.4f} "
                  f"vs final D={paired['D']:.4f} z={paired['z']:.2f}; "
                  f"subgroup ret_self n={entry['subgroups']['ret_self']['n']} "
                  f"D={entry['subgroups']['ret_self']['D']} "
                  f"z={entry['subgroups']['ret_self']['z']}")
        else:
            print(f"  candidate {label}: val Brier={res['val_brier']:.4f} "
                  f"vs final D={paired['D']:.4f} z={paired['z']:.2f}")
        adopted = paired["z"] <= Z_BAR
        relaxed = False
        if label == "ret_self" and not adopted:
            sg = entry["subgroups"]["ret_self"]
            if (-1.5 <= paired["z"] <= -1.0 and sg["z"] is not None
                    and sg["z"] <= -1.5 and sg["D"] is not None and sg["D"] < 0):
                adopted = True
                relaxed = True
                column_scales["ret_self_diff"] = 0.5
                print("    -> ADOPT (relaxed rare-feature rule: overall z in "
                      "[-1.5,-1.0], subgroup z <= -1.5; coefficient shrunk 0.5)")
        entry["adopted"] = bool(adopted)
        entry["adopted_relaxed"] = relaxed
        cand_results[label] = entry
        if adopted and not relaxed:
            print(f"    -> ADOPT (z <= {Z_BAR})")
        elif not adopted:
            print(f"    -> DROP (z > {Z_BAR}; relaxed rule not met)")
    if column_scales:
        for r in rows:
            for name, scale in column_scales.items():
                r["x"][COL[name]] *= scale
        refit, _ = _fit_and_select(train_rows, val_rows,
                                   final_cols + [COL["ret_self_diff"]],
                                   "final (relaxed ret_self, scaled 0.5)")
        refit_p_win = refit["p_winner_val"]
        _summarize(refit, "final (relaxed ret_self, scaled 0.5)",
                   base_p_win, final_p_win, val_rows, matched_keys)
        final_cols = final_cols + [COL["ret_self_diff"]]
        final_names = [FEATURE_NAMES[c] for c in final_cols]
        cur_best = refit
        cur_p_win = refit_p_win
    elif any(cand_results[l].get("adopted") for l in cand_results
             if l != "ret_self"):
        for label, entry in cand_results.items():
            if entry.get("adopted") and label != "ret_self":
                final_cols = final_cols + [COL[n] for n in entry["cols"]]
        final_names = [FEATURE_NAMES[c] for c in final_cols]
        refit, _ = _fit_and_select(train_rows, val_rows, final_cols,
                                   "final (candidates added)")
        refit_p_win = refit["p_winner_val"]
        _summarize(refit, "final (candidates added)",
                   base_p_win, final_p_win, val_rows, matched_keys)
        cur_best = refit
        cur_p_win = refit_p_win

    # ---- Pinnacle opening vs closing on validation ----
    print("== Pinnacle opening vs closing (validation) ==")
    opening = matched_pinnacle_keys_wta(matches, (2023, 2024), which="opening")
    closing = matched_keys
    idx_both = [i for i, r in enumerate(val_rows)
                if r["key"] in opening and r["key"] in closing]
    idx_open_only = [i for i, r in enumerate(val_rows) if r["key"] in opening]
    idx_close_only = [i for i, r in enumerate(val_rows) if r["key"] in closing]
    print(f"Validation matches with opening odds: {len(idx_open_only)}; "
          f"with closing odds: {len(idx_close_only)}; with both: {len(idx_both)}")
    final_model_p = cur_p_win
    opening_vs_closing = None
    if idx_both:
        p_open = [opening[val_rows[i]["key"]] for i in idx_both]
        p_close = [closing[val_rows[i]["key"]] for i in idx_both]
        p_model = [final_model_p[i] for i in idx_both]
        b_open = sum((1.0 - p) ** 2 for p in p_open) / len(p_open)
        b_close = sum((1.0 - p) ** 2 for p in p_close) / len(p_close)
        b_model = sum((1.0 - p) ** 2 for p in p_model) / len(p_model)
        print(f"On the {len(idx_both)}-match intersection:")
        print(f"  Pinnacle opening Brier = {b_open:.6f}")
        print(f"  Pinnacle closing Brier = {b_close:.6f}")
        print(f"  WTA model    Brier     = {b_model:.6f}")
        opening_vs_closing = {
            "n_both": len(idx_both),
            "n_opening": len(idx_open_only),
            "n_closing": len(idx_close_only),
            "brier_opening": b_open,
            "brier_closing": b_close,
            "brier_model": b_model,
            "paired_opening_vs_closing": _paired_vs_baseline(p_open, p_close),
            "paired_model_vs_opening": _paired_vs_baseline(p_model, p_open),
            "paired_model_vs_closing": _paired_vs_baseline(p_model, p_close),
        }

    final = {
        "adopted_columns": final_names,
        "val_brier": cur_best["val_brier"],
        "paired_vs_baseline": cur_best["paired_vs_baseline"],
        "vs_pinnacle": cur_best["vs_pinnacle"],
        "C": cur_best["C"],
        "l1_ratio": cur_best["l1_ratio"],
        "coef": cur_best["coef"],
        "coverage": cov,
        "rd_threshold": rd_threshold,
        "rate_coefs": {k: [float(a), float(b)] for k, (a, b) in rate_coefs.items()},
        "rate_fit_n_players": n_snap,
        "column_scales": column_scales,
        "baseline_val_brier": base_brier,
    }
    print(f"Final adopted set: {final_names}")
    print(f"Final validation Brier={final['val_brier']:.4f} "
          f"vs Pinnacle D={final['vs_pinnacle']['D']:.4f}")

    rows_cache = OUT_DIR / f"wta_rows{OUT_TAG}.pkl"
    OUT_DIR.mkdir(exist_ok=True)
    with open(rows_cache, "wb") as f:
        pickle.dump(rows, f)
    print(f"Cached {len(rows)} rows -> {rows_cache}")

    out = {
        "model": "logistic regression, no intercept, features as A-minus-B diffs (WTA)",
        "run_date": __import__("datetime").date.today().isoformat(),
        "scoring_set": "WTA main-tour non-team matches, validation 2023-2024",
        "baseline": {"val_brier": base_brier,
                     "vs_pinnacle_D": cur_best["vs_pinnacle"]["D"]},
        "selection_rule": ("adopt iff paired Brier z vs current best <= -1.5; "
                          "rare high-prior ret_self: relaxed to [-1.5,-1.0] "
                          "with subgroup z <= -1.5 and coefficient shrinkage 0.5"),
        "level_mapping": WTA_LEVEL_TO_A,
        "data": {"db": "data/wta.db", "data_as_of": "2026-05-25",
                 "train_n": len(train_rows), "validate_n": len(val_rows),
                 "test_n": len(test_rows),
                 "tour_mean_minutes": tour_mean_min},
        "resumed_from": {
            "z15_json": "logreg_round4_wta_z15.json (17 cols, "
                        "val Brier 0.2151270181442264, C=1.0 l1=1.0)",
            "rows_rebuilt_with": "two appended serve-elo columns; "
                                "verified identical to "
                                "wta_rows_z15_acepace.pkl on all 57 shared "
                                "columns (exact float equality); pre-pass "
                                "values verified against the z15 JSON; gate "
                                "refit reproduced the z15 final exactly",
            "batches_carried_over": [k for k in results
                                     if k not in ("serveelo_resume",)],
            "note": ("batches before the new-features round cannot change: "
                     "no earlier batch reads the new columns; only the "
                     "new-features round (handedness, ace-pace-hold, "
                     "ace-pace-elo, serve-elo) was run fresh"),
        },
        "batches": results,
        "candidates_validation": cand_results,
        "new_features": {
            "hand_lr_diff": {
                "definition": "+1 when A left-handed and B right-handed, "
                              "-1 when A right-handed and B left-handed, "
                              "0 otherwise (same hand or either hand unknown).",
                "source": "wta_players.hand (R/L/U) in data/wta.db",
                "coverage_validation": {
                    "both_known": f"{cov['hand_both_known']}/{cov['hand_n']}",
                    "left_vs_right_nonzero": f"{cov['hand_lr_nonzero']}/{cov['hand_n']}",
                },
                "note": "re-run in this round for a complete table "
                        "(z15: z=-0.51, DROP; acepace round: z=-0.51, DROP).",
            },
            "pace_x_hold_diff (CPI, superseded)": {
                "definition": "pace_c x career surface hold diff, "
                              "pace_c = (CPI - 35.0) / 10.0; missing CPI -> 0.",
                "source": "courtspeed.com CPI Database 2012-2026 "
                          "(see wta_cpi.py)",
                "coverage_validation": {
                    "cpi_present": f"{cov['pace_known']}/{cov['pace_n']}",
                    "nonzero": f"{cov['pace_nonzero']}/{cov['pace_n']}",
                },
                "note": "NOT tested in this round: replaced by the "
                        "ace-pace batches (z15: z=+0.20, DROP).",
            },
            "acepace_x_hold_diff": {
                "definition": "acepace_c x career surface hold diff, "
                              "acepace_c = (prior-3-year mean ace-rate rating "
                              "- 1.0) / 0.15; missing pace -> 0.",
                "source": "own match data, see wta_acepace.py "
                          "(Tennis Abstract style: event ace rate vs the "
                          "same players' baselines, surface-specific)",
                "coverage_validation": {
                    "pace_present": f"{cov['acepace_known']}/{cov['acepace_n']}",
                    "nonzero": f"{cov['acepace_nonzero']}/{cov['acepace_n']}",
                },
            },
            "acepace_x_elo_diff": {
                "definition": "acepace_c x elo_diff.",
                "source": "same ace pace as above (wta_acepace.py).",
                "coverage_validation": {
                    "pace_present": f"{cov['acepace_known']}/{cov['acepace_n']}",
                    "nonzero": f"{cov['acepace_elo_nonzero']}/{cov['acepace_n']}",
                },
            },
            "serve_elo_diff": {
                "definition": "serve Elo diff (A-B, raw Elo points): "
                              "per-player serve rating, 1500 start, K=32, "
                              "expected hold = win_prob(serve_P + 106.1, "
                              "return_O), updated on service games held; no "
                              "surface split; matches without serve stats "
                              "skipped (ratings stay at prior).",
                "source": "own match data, see wta_serveelo.py.",
                "coverage_validation": {
                    "both_have_history":
                        f"{cov['serveelo_both_hist']}/{cov['serveelo_n']}",
                    "nonzero":
                        f"{cov['serveelo_nonzero']}/{cov['serveelo_n']}",
                    "players_with_history":
                        cov.get("serveelo_players_with_hist", "?"),
                },
            },
            "return_elo_diff": {
                "definition": "return Elo diff (A-B, raw Elo points): "
                              "paired with serve Elo; the same match "
                              "observation moves the returner's rating in "
                              "the opposite direction.",
                "source": "same as serve_elo_diff (wta_serveelo.py).",
                "coverage_validation": {
                    "both_have_history":
                        f"{cov['serveelo_both_hist']}/{cov['serveelo_n']}",
                    "nonzero":
                        f"{cov['serveelo_nonzero']}/{cov['serveelo_n']}",
                },
            },
        },
        "serveelo": {
            "formula": ("serve_P += 32*(frac - E); return_O += 32*(E - frac); "
                        "frac = service games held / played; "
                        "E = win_prob(serve_P + 106.1, return_O); "
                        "106.1 = 400*log10(0.6481/0.3519), the WTA tour hold "
                        "prior, so equal ratings imply the tour hold rate"),
            "k": 32.0,
            "start": 1500,
            "surface_split": False,
            "skip_rule": ("matches with any of w/l_sv_gms, w/l_bp_faced, "
                          "w/l_bp_saved missing (or zero service games) are "
                          "skipped; retirements NOT skipped (games actually "
                          "played are genuine observations); walkovers have "
                          "NULL stats and are skipped automatically"),
            "serve_stat_coverage_by_period": {
                "2001-2005": "0.0%", "2006-2010": "0.0%",
                "2011-2015": "11.9%", "2016-2020": "98.2%",
                "2021-2022": "96.1%", "2023-2024": "94.4%",
                "2025-2026": "93.3%",
            },
            "validation_diffs": serveelo_dist,
        },
        "opening_vs_closing_validation": opening_vs_closing,
        "final": final,
    }
    out_path = OUT_DIR / f"logreg_round4_wta{OUT_TAG}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
