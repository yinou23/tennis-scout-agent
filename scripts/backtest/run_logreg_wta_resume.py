#!/usr/bin/env python3
"""Resume the WTA z=-1.5 screening from the venue checkpoint.

The full --z-bar -1.5 run (PID 2160, session proc_4807fd9d6327, log
~/workspace/goals/tennis-scout-agent/hidden_files/wta_z15.log) was
killed by a runtime restart at ~100 min, after completing the
benchmark round through venue. Its log (8,195 bytes, flushed once)
records every batch through venue and the adopted set at that point
(15 columns, val Brier 0.2153, best C=1.0 l1=1.0).

This driver resumes from that exact checkpoint instead of redoing
~100 min of grid fits:
  - rows are loaded from wta_rows_repro.pkl (verified identical to
    what the killed run built: same row counts, same coverage
    numbers in the log). The Glicko/walk pre-passes are skipped.
  - cov / rd_threshold / rate_coefs are taken from
    logreg_round4_wta_repro.json (bar-independent pre-pass values).
  - matched_keys (Pinnacle closing) are recomputed from the DB +
    Valuebetennis files (same call as the original).
  - the checkpoint is re-established by refitting the 15 adopted
    columns; a verification gate REQUIRES the fit to reproduce the
    killed run exactly (C=1.0, l1=1.0, val Brier 0.2153,
    train Brier 0.2098 to 4 decimals) before any new phase runs.
  - the remaining phases (home, round-4, home-x, new-features,
    candidate re-checks, opening vs closing) run with the identical
    code paths, copied verbatim from run_logreg_wta.main().
  - an interim JSON is written after the new-features round, so a
    second restart can only lose the candidate re-checks + opening
    section, not the hand/pace results.

Outputs: scripts/backtest/outputs/logreg_round4_wta_z15.json and
wta_rows_z15.pkl (the standard -2.0 outputs are never touched).
The locked test is never run here; test rows are in the cache but
never read. No commit, no push, WTA only.
"""

import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import run_logreg_wta as _wta  # noqa: E402  (triggers FEATURE_NAMES rebind)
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
    get_wta_connection,
    load_matches_with_serve_wta,
)
from wta_odds import matched_pinnacle_keys_wta  # noqa: E402

Z_BAR = -1.5

# Adopted set at the venue checkpoint, in adoption order, from the
# killed run's log (wta_z15.log): alternatives-final 14 columns +
# venue_winpct_diff. val Brier 0.2153, best C=1.0 l1=1.0.
CHECKPOINT_COLS = [
    "elo_diff", "rest_diff", "games7_diff", "games14_diff",
    "prevmin_diff", "welo_diff", "rd_diff", "elo_x_rdshrink",
    "age_diff", "age_x_bo5", "age_x_close", "age_x_load7",
    "hold_diff", "break_diff", "venue_winpct_diff",
]
CHECKPOINT_VAL_BRIER = 0.2153
CHECKPOINT_TRAIN_BRIER = 0.2098
CHECKPOINT_C = 1.0
CHECKPOINT_L1 = 1.0


def main():
    print("z-bar = -1.5; out-tag = '_z15' (RESUME from venue checkpoint)")
    print(f"checkpoint adopted set ({len(CHECKPOINT_COLS)} cols): "
          f"{CHECKPOINT_COLS}")

    # --- rows: exact reuse of the verified repro pickle ---
    rows = pickle.load(open(OUT_DIR / "wta_rows_repro.pkl", "rb"))
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "validate"]
    test_rows = [r for r in rows if r["split"] == "test"]
    print(f"Rows (from wta_rows_repro.pkl): train={len(train_rows)} "
          f"validate={len(val_rows)} test={len(test_rows)} "
          f"(test NEVER read here)")

    # --- bar-independent pre-pass values from the repro JSON ---
    repro = json.load(open(OUT_DIR / "logreg_round4_wta_repro.json"))
    repro_final = repro["final"]
    cov = repro_final["coverage"]
    rd_threshold = repro_final["rd_threshold"]
    rate_coefs = {k: tuple(v) for k, v in repro_final["rate_coefs"].items()}
    n_snap = repro_final["rate_fit_n_players"]
    print(f"cov/rd_threshold/rate_coefs from repro JSON: "
          f"rd_threshold={rd_threshold:.1f}, rate_fit_n={n_snap}")
    tour_mean_min = repro["data"]["tour_mean_minutes"]
    print(f"tour_mean_minutes (from repro JSON): {tour_mean_min}")

    # --- matches + Pinnacle closing (same call as the original) ---
    conn = get_wta_connection()
    matches = load_matches_with_serve_wta(conn, end_year=2026)
    matched_keys = matched_pinnacle_keys_wta(matches, (2023, 2024),
                                             which="closing")
    base_p_win = [r["p_base_winner"] for r in val_rows]
    base_brier = score_outcome(base_p_win)["brier"]
    print(f"WTA locked-baseline validation Brier = {base_brier:.4f} "
          f"(ATP was 0.2185)")
    print(f"Pinnacle closing matched on validation: {len(matched_keys)}")

    # --- checkpoint: refit the 15 adopted columns, verify exact ---
    adopted_cols = [COL[n] for n in CHECKPOINT_COLS]
    best, _grid = _fit_and_select(train_rows, val_rows, adopted_cols,
                                  "resume checkpoint (venue adopted set)")
    # _summarize deletes result["p_winner_val"] (strips the prob list),
    # so capture it BEFORE the call (same pattern as the original).
    best_p_win = best["p_winner_val"]
    _summarize(best, "resume checkpoint", base_p_win,
               best_p_win, val_rows, matched_keys)
    ok = (best["C"] == CHECKPOINT_C
          and best["l1_ratio"] == CHECKPOINT_L1
          and abs(best["val_brier"] - CHECKPOINT_VAL_BRIER) < 0.00005
          and abs(best["train_brier"] - CHECKPOINT_TRAIN_BRIER) < 0.00005)
    print(f"CHECKPOINT GATE: C={best['C']} l1={best['l1_ratio']} "
          f"val Brier={best['val_brier']:.4f} "
          f"train Brier={best['train_brier']:.4f} -> "
          f"{'PASS' if ok else 'FAIL'}")
    if not ok:
        print("CHECKPOINT MISMATCH: rows/adopted set do not reproduce "
              "the killed run; refusing to continue.")
        return 1
    cur_best = best
    cur_p_win = best_p_win

    results = {
        "resume": {
            "adopted": True,
            "note": ("resumed from the venue checkpoint of the killed "
                     "z=-1.5 run (PID 2160, log wta_z15.log); early "
                     "batches form-raw..venue are in that log, not "
                     "re-run; checkpoint fit reproduced exactly "
                     "(C=1.0 l1=1.0 val Brier 0.2153)"),
            "checkpoint_columns": CHECKPOINT_COLS,
            "checkpoint_val_brier": best["val_brier"],
        },
    }

    def run_batch(label, extra_cols, note=None, store=None):
        """Test one batch on top of the adopted set. Adopt iff
        paired z vs current best <= -2. Columns already adopted
        are skipped (no duplicate columns)."""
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

    # ---- benchmark round, remainder (venue done in the killed run) ----
    print("== benchmark round (resumed: home only; venue done) ==")
    run_batch("home", [COL["home_diff"]],
              note=f"tournament country known for "
                   f"{cov['home_known']}/{cov['home_n']} validation matches")

    # ---- round-4 batches (sequential) ----
    print("== round-4 round ==")
    run_batch("point-serve", [
        COL["first_win_diff"], COL["second_win_diff"],
        COL["ace_rate_diff"], COL["df_rate_diff"],
        COL["bp_conv_diff"], COL["bp_save_diff"],
    ], note="tour priors from train 2001-2022 (WTA); NULL serve columns "
            "do not update the state")
    run_batch("momentum", [COL["momentum_diff"]],
              note="trajectory, not level; form level/residual dropped in ATP")
    run_batch("clutch", [
        COL["tb_winpct_diff"], COL["decset_winpct_diff"],
        COL["comeback_diff"],
    ], note="shrunk toward 0.5 / 0.5 / 0.1691 (WTA comeback prior)")
    run_batch("event-games", [COL["event_games_diff"]],
              note="in-tournament progression, distinct from games7/14")
    run_batch("retirement", [
        COL["ret_self_diff"], COL["ret_opp_diff"],
    ], note="60-day window; RET marks the loser as the retiree")
    run_batch("elo-x-bo5", [COL["elo_x_bo5"]],
              note="one column; WTA best_of is 3 almost everywhere, "
                   "so this column is near-zero by construction")

    # ---- home-x round (sequential) ----
    print("== home-x round ==")
    run_batch("home-replication", [COL["home_diff"]],
              note="replication control; skipped if home already adopted")
    run_batch("home-x-elo", [COL["home_x_elo"]])
    run_batch("home-x-split", [COL["home_x_underdog"], COL["home_x_fav"]])
    run_batch("home-plus-ud", [COL["home_diff"], COL["home_x_underdog"]],
              note="main effect plus the underdog piece -- the natural crowd model")

    # ---- new-features round (2026-12-08 rescreen) ----
    # Tested last, on top of the accumulated adopted set: the hardest
    # bar, and the established batch order is undisturbed.
    print("== new-features round ==")
    run_batch("handedness", [COL["hand_lr_diff"]],
              note="left-vs-right pairing: +1 A left/B right, "
                   "-1 A right/B left, 0 otherwise (same hand or unknown)")
    run_batch("court-pace", [COL["pace_x_hold_diff"]],
              note="CPI (courtspeed.com 2012-2026, centered 35/10) x "
                   "career surface hold diff; missing CPI -> 0 (neutral); "
                   "Slams nearly all missing, validation coverage 18.9%")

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
    with open(OUT_DIR / "logreg_round4_wta_z15_interim.json", "w") as f:
        json.dump(interim, f, indent=2)
    print("Wrote interim checkpoint "
          "logreg_round4_wta_z15_interim.json")

    # ---- near-line candidate re-checks on validation ----
    # Each candidate alone on top of the final set, fit at the final
    # model's (C, l1_ratio) -- the same fixed-hyperparameter protocol
    # the locked test uses, so validation and test re-checks are
    # comparable. ret_self gets the subgroup analysis and the relaxed
    # rule for rare high-prior features.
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
    # Apply relaxed-rule shrinkage to the cached rows, if triggered.
    if column_scales:
        for r in rows:
            for name, scale in column_scales.items():
                r["x"][COL[name]] *= scale
        # Refit the final set (with the scaled column) for the record.
        refit, _ = _fit_and_select(train_rows, val_rows,
                                   final_cols + [COL["ret_self_diff"]],
                                   "final (relaxed ret_self, scaled 0.5)")
        # _summarize deletes refit["p_winner_val"]; capture first.
        # (The original reads it after _summarize -- a latent bug
        # that only fires when a candidate is adopted.)
        refit_p_win = refit["p_winner_val"]
        _summarize(refit, "final (relaxed ret_self, scaled 0.5)",
                   base_p_win, final_p_win, val_rows, matched_keys)
        final_cols = final_cols + [COL["ret_self_diff"]]
        final_names = [FEATURE_NAMES[c] for c in final_cols]
        cur_best = refit
        cur_p_win = refit_p_win
    elif any(cand_results[l].get("adopted") for l in cand_results
             if l != "ret_self"):
        # A non-relaxed candidate passed on validation: add it to the
        # final set and refit for the record (same rule as ATP rounds).
        for label, entry in cand_results.items():
            if entry.get("adopted") and label != "ret_self":
                final_cols = final_cols + [COL[n] for n in entry["cols"]]
        final_names = [FEATURE_NAMES[c] for c in final_cols]
        refit, _ = _fit_and_select(train_rows, val_rows, final_cols,
                                   "final (candidates added)")
        # _summarize deletes refit["p_winner_val"]; capture first
        # (same latent-bug fix as the relaxed branch above).
        refit_p_win = refit["p_winner_val"]
        _summarize(refit, "final (candidates added)",
                   base_p_win, final_p_win, val_rows, matched_keys)
        cur_best = refit
        cur_p_win = refit_p_win

    # ---- Pinnacle opening vs closing on validation ----
    print("== Pinnacle opening vs closing (validation) ==")
    opening = matched_pinnacle_keys_wta(matches, (2023, 2024), which="opening")
    closing = matched_keys
    val_pos = {r["key"]: i for i, r in enumerate(val_rows)}
    idx_both = [i for i, r in enumerate(val_rows)
                if r["key"] in opening and r["key"] in closing]
    idx_open_only = [i for i, r in enumerate(val_rows) if r["key"] in opening]
    idx_close_only = [i for i, r in enumerate(val_rows) if r["key"] in closing]
    print(f"Validation matches with opening odds: {len(idx_open_only)}; "
          f"with closing odds: {len(idx_close_only)}; with both: {len(idx_both)}")
    # Model probs on validation from the final refit.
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

    # Cache the rows for the locked test runner (test rows included
    # in the cache but never scored here). With --out-tag the cache
    # goes to a separate file so the standard wta_rows.pkl is untouched.
    rows_cache = OUT_DIR / "wta_rows_z15.pkl"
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
            "killed_run": "PID 2160, session proc_4807fd9d6327, "
                          "log wta_z15.log (venue checkpoint, 8,195 bytes)",
            "killed_by": "runtime restart at ~100 min elapsed",
            "checkpoint_columns": CHECKPOINT_COLS,
            "checkpoint_val_brier": best["val_brier"],
            "note": ("early batches form-raw..venue were completed by the "
                     "killed run and are recorded in its log, not re-run; "
                     "this driver re-verified the checkpoint by refit "
                     "before running the remaining phases"),
        },
        "batches": results,
        "candidates_validation": cand_results,
        "new_features": {
            "hand_lr_diff": {
                "definition": "+1 when A left-handed and B right-handed, "
                              "-1 when A right-handed and B left-handed, "
                              "0 otherwise (same hand or either hand unknown). "
                              "A plain left-share diff is algebraically "
                              "identical on known R/L hands, so no second column.",
                "source": "wta_players.hand (R/L/U) in data/wta.db",
                "coverage_validation": {
                    "both_known": f"{cov['hand_both_known']}/{cov['hand_n']}",
                    "left_vs_right_nonzero": f"{cov['hand_lr_nonzero']}/{cov['hand_n']}",
                },
            },
            "pace_x_hold_diff": {
                "definition": "pace_c x career surface hold diff, "
                              "pace_c = (CPI - 35.0) / 10.0; missing CPI -> 0.",
                "source": "courtspeed.com CPI Database 2012-2026, "
                          "fetched 2026-12-08 (see wta_cpi.py); 10 WTA-shared "
                          "events mapped, Slams nearly all missing",
                "coverage_validation": {
                    "cpi_present": f"{cov['pace_known']}/{cov['pace_n']}",
                    "nonzero": f"{cov['pace_nonzero']}/{cov['pace_n']}",
                },
            },
        },
        "opening_vs_closing_validation": opening_vs_closing,
        "final": final,
    }
    out_path = OUT_DIR / "logreg_round4_wta_z15.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
