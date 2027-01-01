#!/usr/bin/env python3
"""Screen one candidate: recent margin residual vs Elo expectation.

Question (2026-12-11): would modelling expected games margin help
win-probability prediction? The cheap test is a single feature:
each player's recent actual games margin minus the margin their
pre-match Elo diff predicts, averaged over their last 10 completed
matches. If recent margin outperformance carries signal beyond the
frozen 20 columns, it should show here; if not, a full margin model
is unlikely to move win prob either (WElo already DROPped on ATP
validation at z=-0.82; hold/break already sit in the 20).

Feature definition (pre-registered, one variant only):
  - Walk all matches in build_rows order with a private EloState
    (identical state evolution; asserted against row elo_diff).
  - Pre-match blended Elo diff d (winner perspective). Expected
    margin E = c_fmt * (2*sigmoid(d*ln10/400) - 1), fmt in
    {bo3, bo5}. c_fmt fit by OLS through origin on train scored
    completed matches (2001-2022) only. The regressor is
    antisymmetric in d, so winner-perspective fit equals the
    player-perspective fit.
  - Residual r = (winner_games - loser_games) - E; loser gets -r.
    History updates only from completed matches (not retired, not
    walkover, games parsed), all matches in the walk, matching the
    house style of the other states in build_rows.
  - Player state: mean of last 10 residuals, shrunk by n/(n+5).
    Feature = shrunk_A - shrunk_B, read pre-match, appended to each
    row's x as column index 50.

Protocol: refit frozen 20-col on train and assert the validation
Brier reproduces FROZEN_VAL_BRIER; fit 20+1 on train with the frozen
hyperparameters; paired Brier z vs the 20-col on VALIDATION
(2023-2024) only. Adopt bar z <= -2.0 (dense feature). The locked
test set is not scored. Read-only analysis: writes only
scripts/backtest/outputs/margin_resid_screen.json.

Usage (repo root, project venv):
    .venv/bin/python -m scripts.backtest.run_margin_resid_screen
"""

import json
import math
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import get_connection  # noqa: E402
from elo_state import EloState  # noqa: E402
from features import parse_score  # noqa: E402
from logreg import (  # noqa: E402
    COL,
    load_dob,
    load_matches_with_serve,
    load_year_end_rankings,
    tour_mean_minutes,
)
from metrics import score_outcome  # noqa: E402
from run_locked_test import (  # noqa: E402
    FINAL_COLS,
    FROZEN_VAL_BRIER,
    _fit_frozen,
    _p_winner_list,
)
from run_logreg_round4 import _is_scored, build_rows  # noqa: E402
from run_logreg_serve import _paired_vs_baseline  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "outputs"
NEW_COL = 50
WINDOW = 10
SHRINK = 5.0
K_ELO = math.log(10.0) / 400.0


def _expected_shape(d):
    """Antisymmetric saturating shape: 2*sigmoid(d*k) - 1."""
    return 2.0 / (1.0 + math.exp(-d * K_ELO)) - 1.0


def main():
    conn = get_connection()
    matches = load_matches_with_serve(conn, end_year=2026)
    dob = load_dob(conn)
    rankings = load_year_end_rankings(conn)
    tour_mean_min = tour_mean_minutes(matches)
    print(f"Matches loaded (to 2026): {len(matches)}", flush=True)

    rows, _cov = build_rows(matches, dob, tour_mean_min, rankings)
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "validate"]
    print(f"Rows: train={len(train_rows)} validate={len(val_rows)} "
          f"test={len(rows) - len(train_rows) - len(val_rows)}",
          flush=True)

    # --- pass 1: walk with private EloState, record per-match facts ---
    elo = EloState()
    recs = []
    for m in matches:
        w_id, l_id = m["winner_id"], m["loser_id"]
        _p_cal, _p_bl, blended_w, blended_l = elo.predict(
            w_id, l_id, m["surface"])
        w_games, l_games, _sets, retired, walkover = parse_score(
            m.get("score"))
        completed = (not retired and not walkover
                     and (w_games + l_games) > 0)
        recs.append({
            "key": (m["tourney_id"], m["match_num"]),
            "year": m["tourney_date"].year,
            "scored": _is_scored(m),
            "w_id": w_id,
            "l_id": l_id,
            "d_w": blended_w - blended_l,
            "margin_w": (w_games - l_games) if completed else None,
            "bo5": m.get("best_of") == 5,
        })
        elo.update(w_id, l_id, m["surface"])

    # --- fit c_bo3 / c_bo5 on train scored completed matches ---
    c = {}
    for bo5 in (False, True):
        num = den = 0.0
        n = 0
        for r in recs:
            if (r["scored"] and r["year"] <= 2022
                    and r["margin_w"] is not None and r["bo5"] == bo5):
                f = _expected_shape(r["d_w"])
                num += f * r["margin_w"]
                den += f * f
                n += 1
        c[bo5] = num / den
        print(f"c_{'bo5' if bo5 else 'bo3'} = {c[bo5]:.4f} "
              f"(fit n={n})", flush=True)

    # --- pass 2: residual histories, feature for scored rows ---
    hist = defaultdict(lambda: deque(maxlen=WINDOW))

    def shrunk(pid):
        h = hist[pid]
        n = len(h)
        if n == 0:
            return 0.0
        return (sum(h) / n) * (n / (n + SHRINK))

    feat_by_key = {}
    for r in recs:
        if r["scored"] and r["year"] >= 2001:
            a_id = min(r["w_id"], r["l_id"])
            b_id = max(r["w_id"], r["l_id"])
            feat_by_key[r["key"]] = (shrunk(a_id) - shrunk(b_id),
                                     r["d_w"], a_id == r["w_id"])
        if r["margin_w"] is not None:
            resid_w = r["margin_w"] - c[r["bo5"]] * _expected_shape(
                r["d_w"])
            hist[r["w_id"]].append(resid_w)
            hist[r["l_id"]].append(-resid_w)

    # --- attach as column 50, asserting alignment with rows ---
    assert len(feat_by_key) == len(rows), (len(feat_by_key), len(rows))
    for row in rows:
        feat, d_w, a_is_winner = feat_by_key[row["key"]]
        elo_d_row = row["x"][COL["elo_diff"]]
        expect = d_w if a_is_winner else -d_w
        assert abs(elo_d_row - expect) < 1e-9, (
            row["key"], elo_d_row, expect)
        row["x"].append(feat)
        assert len(row["x"]) == NEW_COL + 1

    val_feat = np.array([r["x"][NEW_COL] for r in val_rows])
    val_elo = np.array([r["x"][COL["elo_diff"]] for r in val_rows])
    corr = float(np.corrcoef(val_feat, val_elo)[0, 1])
    print(f"Feature on validation: nonzero "
          f"{int((val_feat != 0).sum())}/{len(val_rows)}, "
          f"mean {val_feat.mean():.4f}, std {val_feat.std():.4f}, "
          f"corr with elo_diff {corr:.3f}", flush=True)

    # --- sanity: refit must reproduce the frozen validation result ---
    clf, scaler = _fit_frozen(train_rows, FINAL_COLS)
    p_win_val = _p_winner_list(clf, scaler, val_rows, FINAL_COLS)
    val_brier = score_outcome(p_win_val)["brier"]
    print(f"Refit check: val Brier={val_brier:.6f} "
          f"(frozen {FROZEN_VAL_BRIER:.6f})", flush=True)
    assert abs(val_brier - FROZEN_VAL_BRIER) < 0.0005, (
        f"refit val Brier {val_brier:.6f} does not reproduce "
        f"frozen {FROZEN_VAL_BRIER:.6f}; aborting")

    # --- candidate: 20 + margin_resid_diff, validation only ---
    cols = FINAL_COLS + [NEW_COL]
    c_clf, c_scaler = _fit_frozen(train_rows, cols)
    c_p_win = _p_winner_list(c_clf, c_scaler, val_rows, cols)
    c_score = score_outcome(c_p_win)
    paired = _paired_vs_baseline(c_p_win, p_win_val)
    coef = None
    try:
        coef = float(c_clf.coef_[0][-1])
    except Exception:
        pass
    adopt = bool(paired["z"] <= -2.0)
    print(f"candidate margin_resid_diff: val Brier="
          f"{c_score['brier']:.6f} vs 20-col D={paired['D']:.6f} "
          f"se={paired['se']:.6f} z={paired['z']:.2f} "
          f"coef(std)={coef} -> {'ADOPT' if adopt else 'DROP'}",
          flush=True)

    out = {
        "candidate": "margin_resid_diff",
        "definition": (
            "shrunk mean of last-10 completed-match games-margin "
            "residuals (actual margin minus c_fmt*(2*sigmoid("
            "elo_diff*ln10/400)-1), blended Elo, c fit on train "
            "scored 2001-2022), shrink n/(n+5), A-minus-B, "
            "pre-match"),
        "c_bo3": c[False],
        "c_bo5": c[True],
        "window": WINDOW,
        "shrink": SHRINK,
        "frozen_val_brier": FROZEN_VAL_BRIER,
        "refit_val_brier": val_brier,
        "validation": {
            "n": len(val_rows),
            "feature_nonzero": int((val_feat != 0).sum()),
            "feature_mean": float(val_feat.mean()),
            "feature_std": float(val_feat.std()),
            "corr_with_elo_diff": corr,
            "candidate_brier": c_score["brier"],
            "candidate_log_loss": c_score["log_loss"],
            "candidate_accuracy": c_score["accuracy"],
            "paired_vs_20col": paired,
            "coef_standardized": coef,
            "adopt": adopt,
        },
        "note": "Validation only; locked test not scored. One "
                "pre-registered variant (window 10, shrink 5).",
    }
    (OUT_DIR / "margin_resid_screen.json").write_text(
        json.dumps(out, indent=1))
    print("wrote scripts/backtest/outputs/margin_resid_screen.json")


if __name__ == "__main__":
    main()
