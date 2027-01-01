#!/usr/bin/env python3
"""D3b trace verification (Au, Dec 30, 2026: double-check the steps
before reporting). Independent of the selection runner's in-memory
state -- it re-derives everything from the saved log + JSON + rows:

1. Log-vs-JSON: parse the selection log's ADOPT/DROP lines in
   order, accumulate the adopted set step by step (handling the
   swap adoptions, which REMOVE the old columns, and the re-check
   adoptions), and compare the accumulated set to the JSON's
   adopted_columns. Any mismatch = the runner wrote something
   different from what it printed.
2. Leave-one-group-out: for each adopted group, refit the final
   set MINUS that group on train (2016-2022) at the final (C, l1)
   and score validation; report the paired z of the full final
   model vs the model without the group. A group that earned its
   place under the -1.645 bar should still show z <= -1.645
   (the check is reported, not asserted, because a group adopted
   early can be partially redundant late -- but any z > -1.645 is
   flagged for the report).
3. Refit check: refit the final set at the final (C, l1) and
   confirm the validation Brier reproduces the JSON's final
   val_brier within 1e-9 (same fit, same data -- a determinism
   check on the saved coefficients, not the +-0.0005 gate).

Usage: verify_d3b_trace.py <selection-log> <selection-json>
Defaults: /tmp/d3b_selection_z1645.log and
outputs/logreg_round4_wta_d1d2.json.
"""

import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from logreg import Standardizer, fit_logreg, predict_proba  # noqa: E402
from metrics import score_outcome  # noqa: E402
from run_logreg_serve import _p_winner  # noqa: E402
from run_logreg_wta_rescreen2016_d1d2 import COL, FEATURE_NAMES  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "outputs"
ROWS_CACHE = OUT_DIR / "wta_rows_d1d2.pkl"

# label -> columns the batch adds (for the leave-one-out groups).
# Swap batches are listed with the NEW columns they added; the
# leave-out removes those and does NOT restore the old ones.
BATCH_COLS = {
    "fatigue": ["rest_diff", "games7_diff", "games14_diff", "prevmin_diff"],
    "fatigue-d1": ["acute_rest_diff", "layoff_logdays_diff",
                   "games7_clean_diff", "games14_clean_diff"],
    "glicko-A": ["rd_diff"],
    "glicko-B": ["elo_x_rdshrink"],
    "age": ["age_diff", "age_x_close", "age_x_load7"],
    "h2h": ["h2h_k3", "h2h_k5", "h2h_k10"],  # only the picked k is added
    "joint-serve": ["hold_diff", "break_diff"],
    "ranking": ["logrank_diff", "logpoints_diff"],
    "ranking-d2": ["weekly_logrank_diff", "weekly_logpoints_diff"],
    "serve-elo": ["serve_elo_diff", "return_elo_diff"],
    "welo": ["welo_diff"],
    "welo-swap": ["welo_diff"],  # replaces elo_diff
    "serve-recent": ["hold_rec_diff", "break_rec_diff"],
    "serve-resid": ["hold_resid_diff", "break_resid_diff"],
    "age-x-serve": ["age_x_hold_diff"],
    "dominance": ["dominance_diff"],
    "glicko-gate": ["elo_x_highrd"],
    "ret_self": ["ret_self_diff"],
    "event_games": ["event_games_diff"],
    "serve_joint": ["first_win_diff", "second_win_diff", "ace_rate_diff",
                    "df_rate_diff", "bp_conv_diff", "bp_save_diff"],
    "home_x_elo": ["home_x_elo"],
}


def _paired_z(p_var, p_base):
    """Paired Brier z, computed inline (not via _paired_vs_baseline)."""
    import math
    ds = [(1.0 - p) ** 2 - (1.0 - pb) ** 2
          for p, pb in zip(p_var, p_base)]
    n = len(ds)
    mean_d = sum(ds) / n
    var = sum((d - mean_d) ** 2 for d in ds) / (n - 1)
    se = math.sqrt(var / n)
    return mean_d, se, mean_d / se if se > 0 else 0.0


def _fit_score(train_rows, val_rows, cols, C, l1_ratio):
    Xtr = np.array([r["x"] for r in train_rows])[:, cols]
    ytr = np.array([r["y"] for r in train_rows])
    Xva = np.array([r["x"] for r in val_rows])[:, cols]
    yva = np.array([r["y"] for r in val_rows])
    scaler = Standardizer().fit(Xtr)
    clf = fit_logreg(scaler.transform(Xtr), ytr, C, l1_ratio)
    p_a = predict_proba(clf, scaler.transform(Xva))
    p_win = [_p_winner(p, y) for p, y in zip(p_a, yva)]
    return score_outcome(p_win)["brier"], p_win, [float(c) for c in clf.coef_[0]]


def main():
    log_path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/d3b_selection_z1645.log"
    json_path = (sys.argv[2] if len(sys.argv) > 2
                 else str(OUT_DIR / "logreg_round4_wta_d1d2.json"))
    sel = json.loads(Path(json_path).read_text())
    final_names = sel["final"]["adopted_columns"]
    final_C, final_l1 = sel["final"]["C"], sel["final"]["l1_ratio"]
    final_brier = sel["final"]["val_brier"]
    print(f"Selection JSON: {json_path}")
    print(f"  final: {final_names}")
    print(f"  C={final_C} l1={final_l1} val_brier={final_brier:.6f}")

    # --- 1. Log-vs-JSON ---
    log = Path(log_path).read_text().splitlines()
    adopted = ["elo_diff"]
    adopted_by = {"elo-only": ["elo_diff"]}
    trace = []
    for idx, line in enumerate(log):
        m = re.match(r"\s+-> (ADOPT|DROP)(?: \((swap|fresh)\))?",
                     line)
        if not m:
            # h2h has its own line format; re-checks too.
            m2 = re.match(r"\s+-> (ADOPT|DROP) \(h2h best k = (h2h_k\d+),",
                          line)
            if m2:
                verdict, k = m2.group(1), m2.group(2)
                trace.append(("h2h", verdict, k))
                if verdict == "ADOPT":
                    adopted.append(k)
                    adopted_by["h2h"] = [k]
                continue
            m3 = re.match(r"\s+re-check (\S+) \((\w+)\): .* -> (ADOPT|DROP)",
                          line)
            if m3:
                label, mode, verdict = m3.groups()
                trace.append((label, verdict, mode))
                if verdict == "ADOPT":
                    new = BATCH_COLS[label.replace("-recheck", "")]
                    old = {"fatigue-d1-recheck": ["rest_diff", "games7_diff",
                                                  "games14_diff"],
                           "ranking-d2-recheck": ["logrank_diff",
                                                  "logpoints_diff"]}[label]
                    adopted = [c for c in adopted if c not in old] + new
                    adopted_by[label] = new
                continue
            continue
        verdict, mode = m.group(1), m.group(2)
        # The label is on the preceding summary line ("  <label>: C=")
        # or, for the candidate re-checks, on the preceding
        # "  candidate <label>:" line; take whichever is nearer.
        label = None
        for prev in reversed(log[:idx]):
            m5 = re.match(r"\s+candidate (\S+): val Brier=", prev)
            if m5:
                label = m5.group(1)
                break
            m4 = re.match(r"\s+(\S[\w\-() ]*?): C=", prev)
            if m4:
                label = m4.group(1).strip()
                break
        if label is None:
            continue
        # Normalise label to a batch key.
        key = label.split(" (")[0]
        trace.append((key, verdict, mode or ""))
        if verdict != "ADOPT":
            continue
        if mode == "swap":
            if key == "ranking-d2":
                new = ["weekly_logrank_diff", "weekly_logpoints_diff"]
                old = ["logrank_diff", "logpoints_diff"]
            elif key == "fatigue-d1":
                new = ["acute_rest_diff", "layoff_logdays_diff",
                       "games7_clean_diff", "games14_clean_diff"]
                old = ["rest_diff", "games7_diff", "games14_diff"]
            elif key == "welo-swap":
                new, old = ["welo_diff"], ["elo_diff"]
            else:
                raise ValueError(f"unknown swap {key}")
            adopted = [c for c in adopted if c not in old] + new
            adopted_by[key] = new
        else:
            # Fresh/standard batch: the columns come from BATCH_COLS;
            # for the alternatives round the key is the alt label.
            alt_key = {"serve-recent": "serve-recent",
                       "serve-resid": "serve-resid",
                       "age-x-serve": "age-x-serve",
                       "dominance": "dominance",
                       "glicko-gate": "glicko-gate"}.get(key, key)
            new = BATCH_COLS.get(alt_key)
            if new is None:
                print(f"  WARNING: no column map for adopted batch {key!r}; "
                      f"skipping in trace accumulation")
                continue
            adopted.extend(c for c in new if c not in adopted)
            adopted_by[key] = new
    print("Trace (in order):")
    for key, verdict, extra in trace:
        print(f"  {key}: {verdict} {extra}")
    print(f"Accumulated adopted set from log: {adopted}")
    print(f"JSON final set:                    {final_names}")
    match = adopted == final_names
    print(f"LOG-vs-JSON MATCH: {match}")
    if not match:
        print(f"  only-in-log: {sorted(set(adopted) - set(final_names))}")
        print(f"  only-in-json: {sorted(set(final_names) - set(adopted))}")

    # --- 2/3. Refit + leave-one-group-out ---
    rows = pickle.load(open(ROWS_CACHE, "rb"))
    train_rows = [r for r in rows if r["split"] == "train"
                  and r["year"] >= 2016]
    val_rows = [r for r in rows if r["split"] == "validate"]
    final_cols = [COL[n] for n in final_names]
    brier, p_full, coef = _fit_score(train_rows, val_rows, final_cols,
                                     final_C, final_l1)
    print(f"Refit final set at C={final_C}, l1={final_l1}: val Brier="
          f"{brier:.6f} (JSON {final_brier:.6f}, "
          f"diff {abs(brier - final_brier):.2e})")
    max_coef_diff = max(abs(a - b) for a, b in
                        zip(coef, sel["final"]["coef"]))
    print(f"  max |coef diff| vs JSON: {max_coef_diff:.2e}")
    print("Leave-one-group-out (final vs without-group, at final C/l1):")
    for key, cols in adopted_by.items():
        if key == "elo-only":
            continue
        drop = [COL[c] for c in cols if c in final_names]
        if not drop:
            continue
        rest = [c for c in final_cols if c not in drop]
        b2, p2, _ = _fit_score(train_rows, val_rows, rest,
                               final_C, final_l1)
        d, se, z = _paired_z(p_full, p2)
        flag = "OK" if z <= -1.645 else "FLAG (z > -1.645)"
        print(f"  without {key} {cols}: val Brier={b2:.6f} "
              f"D={d:.6f} z={z:.2f} {flag}")
    ok = match and abs(brier - final_brier) < 1e-9 and max_coef_diff < 1e-6
    print(f"TRACE VERIFICATION: {'PASS' if ok else 'FAIL (see above)'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
