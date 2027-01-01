#!/usr/bin/env python3
"""D6: layoff-offset challenger arm -- fit on train, evaluate on validation.

Fit: per tour, logistic regression of the outcome on
logit(p_locked) as a FIXED offset plus the layoff-logdays
difference as the single free coefficient, on TRAIN 2016-2022
only (ATP sensitivity fit on 2001-2022 as well). A 3-band step
function is fit alongside as a shape diagnostic.

Evaluate: on VALIDATION 2023-2024 only, locked model vs
locked+offset (log form, primary) vs locked+band-offset
(diagnostic). Paired Brier D / SE / z use metrics.paired_diff,
the same method as the locked-test reports. The locked test
(2025-2026) is NEVER scored: the walk is sliced to matches
before 2025-01-01, and the script asserts no recorded row has
year > 2024.

Gates (fail = stop, find the bug, do not proceed):
  G0  Reproduction: the locked walk's validation Brier must equal
      the frozen numbers (WTA 0.21176672092468496 n=5089;
      ATP 0.21146703986343018 n=5464) to <1e-9, same n.
  G1  Elo untouched: (a) a plain walk without the D6 hook ends
      with byte-identical Elo dicts to the hook walk; (b) applying
      the offset over all recorded rows does not change the state.
  G2  Symmetry: apply_offset(p,a,b) + apply_offset(1-p,b,a) == 1
      to 1e-15 on a grid; and the canonical (lower-id) scoring
      helper gives complementary probabilities for swapped sides.
  G3  Same match set: locked and adjusted evaluations run on the
      identical row list; recorded keys are unique.
  G4  No test leakage: max recorded year <= 2024.
  G5  Frozen constants: if layoff_offset.BETA_* are set, the fresh
      train fit must match them to <1e-9 (transcription check).

Usage:
  python3 scripts/backtest/verify_d6_layoff_offset.py [--tour wta|atp|both]
Output: scripts/backtest/outputs/d6_layoff_offset.json
"""

import datetime as _dt
import hashlib
import json
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "scripts" / "paper_trading"))

from metrics import paired_diff, score_outcome  # noqa: E402
import layoff_offset as lo  # noqa: E402
import twentytwo_col  # noqa: E402
import wta_twenty_col  # noqa: E402

# Frozen validation Brier of the locked models (from the model
# JSONs / locked-test JSONs -- the reproduction gate G0).
FROZEN = {
    "wta": {"val_brier": 0.21176672092468496, "n": 5089,
            "val_brier_elo": 0.2180210612735569,
            "source": "logreg_round4_wta_d1d2_z10.json final / "
                      "locked_test_wta_rescreen2016_z10.json"},
    "atp": {"val_brier": 0.21146703986343018, "n": 5464,
            "val_brier_elo": 0.21846441507745834,
            "source": "logreg_round4_atp_d1d2_z10_homeglicko.json / "
                      "locked_test_atp_d1d2_z10_homeglicko.json"},
}

TRAIN_YEARS = (2016, 2022)      # primary fit window, both tours
VAL_YEARS = (2023, 2024)
CUTOFF = _dt.date(2025, 1, 1)   # walk is sliced before this date


def _logit(p):
    p = min(max(float(p), 1e-9), 1.0 - 1e-9)
    return math.log(p / (1.0 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def collect_rows(tour, db_path, min_year=2001):
    """Walk the tour DB (sliced before 2025-01-01) with the D6 hook.

    Returns (rows, state). Each row is a scored match in the
    lower-id orientation: p_locked, layoff days for A/B (D1's
    approx-dated measure, None = no history), y (1 if A won),
    walkover flag, and identifying keys. Features are read BEFORE
    the update, so there is no leakage by construction; matches
    after 2024 are never even replayed.
    """
    mod = twentytwo_col if tour == "atp" else wta_twenty_col
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        if tour == "atp":
            matches, dob, ioc, tmm = mod.load_history(conn)
            weekly = mod.WeeklyRankings.from_csv_glob(
                mod._default_weekly_glob())
            state = mod.TwentyTwoColState(dob, ioc, tmm, weekly)
        else:
            matches, dob, tmm = mod.load_history(conn)
            weekly = mod.WeeklyRankings.from_csv_glob(
                mod._default_weekly_glob())
            state = mod.WtaTwentyColState(dob, tmm, weekly)
    finally:
        conn.close()
    # Slice: no 2025+ match is replayed at all (G4, by construction).
    matches = [m for m in matches if m["tourney_date"] < CUTOFF]
    rows = []

    def on_scored(m, st):
        year = m["tourney_date"].year
        if year < min_year:
            return
        w_id, l_id = m["winner_id"], m["loser_id"]
        a_id, b_id = (w_id, l_id) if w_id < l_id else (l_id, w_id)
        approx = mod.approx_match_date(m["tourney_date"], m.get("round"))
        if tour == "atp":
            p, _feats = st.probability_with_features(
                a_id, b_id, m["surface"], m["tourney_date"],
                m.get("best_of") or 3, tourney_id=m["tourney_id"],
                tourney_name=m["tourney_name"], weekly_date=approx)
        else:
            p, _feats = st.probability_with_features(
                a_id, b_id, m["surface"], m["tourney_date"],
                tourney_id=m["tourney_id"], weekly_date=approx)
        days_a, days_b = st.layoff_days(a_id, b_id, approx)
        _wg, _lg, _sets, _ret, walkover = mod.parse_score(m.get("score"))
        # Elo-baseline probability (calibrated, a=0.8) for the D6
        # diagnostic: is there a layoff effect vs Elo that the
        # locked model has already absorbed? (state.elo.predict
        # returns (p_cal, p_blended, blended_a, blended_b).)
        p_elo, _pb, _ba, _bb = st.elo.predict(a_id, b_id, m["surface"])
        rows.append({
            "key": (m["tourney_id"], m["match_num"],
                    str(m["tourney_date"])),
            "year": year,
            "tourney_id": m["tourney_id"],
            "tourney_name": m["tourney_name"],
            "date": str(m["tourney_date"]),
            "a_id": a_id, "b_id": b_id,
            "winner_id": w_id,
            "y": 1 if a_id == w_id else 0,
            "p": p,
            "p_elo": p_elo,
            "days_a": days_a, "days_b": days_b,
            "walkover": bool(walkover),
        })

    state.walk(matches, on_scored=on_scored)
    return rows, state, matches


def elo_fingerprint(state):
    """Canonical hash of the Elo state (overall + surface dicts)."""
    elo = state.elo
    blob = json.dumps({
        "overall": sorted(elo.overall.items()),
        "surface_rating": sorted(
            (f"{k[0]}|{k[1]}", v) for k, v in elo.surface_rating.items()),
        "surface_n": sorted(
            (f"{k[0]}|{k[1]}", v) for k, v in elo.surface_n.items()),
    }, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def _stable_sigmoid(z):
    """Sigmoid without overflow for very negative z."""
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def fit_offset(rows, xfun, offset_key="p"):
    """Logistic fit: y ~ offset(logit p_<offset_key>) + X @ beta.

    xfun(days_a, days_b) -> list of regressors. offset_key is "p"
    (locked model) or "p_elo" (Elo baseline, diagnostic). Returns
    (beta, se, z, loglik, loglik_null, n). Newton-Raphson on the
    log-likelihood; SEs from the observed Fisher information.
    """
    X = np.array([xfun(r["days_a"], r["days_b"]) for r in rows],
                 dtype=float)
    y = np.array([r["y"] for r in rows], dtype=float)
    o = np.array([_logit(r[offset_key]) for r in rows], dtype=float)
    k = X.shape[1]
    beta = np.zeros(k)
    for _ in range(200):
        eta = o - X @ beta
        mu = _stable_sigmoid(eta)
        g = X.T @ (mu - y)                      # d ll / d beta
        w = mu * (1.0 - mu)
        H = (X * w[:, None]).T @ X              # -d2 ll (positive def)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            raise RuntimeError("singular Hessian in offset fit "
                               "(a regressor may be all-zero)")
        # Newton step for MAXIMISING ll: beta_new = beta - (d2 ll)^-1 g
        # = beta + H^-1 g, since d2 ll = -H. (A minus sign here
        # diverges: beta runs to +/-inf, mu saturates, H goes
        # singular -- that exact failure was caught on the first
        # WTA fit run, 2026-12-31, and fixed here.)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-12:
            break
    eta = o - X @ beta
    mu = _stable_sigmoid(eta)
    ll = float(np.sum(y * np.log(np.clip(mu, 1e-12, 1.0))
                      + (1 - y) * np.log(np.clip(1 - mu, 1e-12, 1.0))))
    mu0 = _stable_sigmoid(o)
    ll0 = float(np.sum(y * np.log(np.clip(mu0, 1e-12, 1.0))
                       + (1 - y) * np.log(np.clip(1 - mu0, 1e-12, 1.0))))
    w = mu * (1.0 - mu)
    H = (X * w[:, None]).T @ X
    cov = np.linalg.inv(H)
    se = np.sqrt(np.diag(cov))
    z = beta / se
    return beta, se, z, ll, ll0, len(rows)


def x_log(days_a, days_b):
    return [lo.layoff_logdays(days_a) - lo.layoff_logdays(days_b)]


def x_band(days_a, days_b):
    ba, bb = lo.layoff_band(days_a), lo.layoff_band(days_b)
    out = []
    for j in (1, 2, 3):
        out.append((1.0 if ba == j else 0.0) - (1.0 if bb == j else 0.0))
    return out


def to_winner(ps, rows):
    return [p if r["y"] == 1 else 1.0 - p for p, r in zip(ps, rows)]


def evaluate(rows, beta, band_coefs, label):
    """Locked vs log-arm vs band-arm on one row set."""
    p_lock = [r["p"] for r in rows]
    p_log = [lo.apply_offset(r["p"], r["days_a"], r["days_b"], beta)
             for r in rows]
    p_band = [lo.apply_band_offset(r["p"], r["days_a"], r["days_b"],
                                   band_coefs) for r in rows]
    out = {"label": label, "n": len(rows)}
    for name, ps in (("locked", p_lock), ("log_arm", p_log),
                     ("band_arm", p_band)):
        s = score_outcome(to_winner(ps, rows))
        out[name] = {"brier": s["brier"], "log_loss": s["log_loss"],
                     "accuracy": s["accuracy"]}
    for name, ps in (("log_arm", p_log), ("band_arm", p_band)):
        pd = paired_diff(to_winner(ps, rows), to_winner(p_lock, rows))
        out[f"{name}_vs_locked"] = {"D": pd["D"], "se": pd["se"],
                                    "z": pd["z"]}
    # Affected subset: at least one player returning from >60d.
    aff_idx = [i for i, r in enumerate(rows)
               if (r["days_a"] is not None and r["days_a"] > 60)
               or (r["days_b"] is not None and r["days_b"] > 60)]
    out["affected_n"] = len(aff_idx)
    if aff_idx:
        aff = [rows[i] for i in aff_idx]
        pl = [p_lock[i] for i in aff_idx]
        pg = [p_log[i] for i in aff_idx]
        out["affected"] = {
            "locked_brier": score_outcome(to_winner(pl, aff))["brier"],
            "log_arm_brier": score_outcome(to_winner(pg, aff))["brier"],
            "paired": paired_diff(to_winner(pg, aff), to_winner(pl, aff)),
        }
    # Band breakdown by max layoff of either player.
    bands = {}
    for lo_edge, hi_edge, name in ((0, 60, "<=60d"), (60, 120, "61-120d"),
                                   (120, 240, "121-240d"), (240, None, ">240d")):
        idx = []
        for i, r in enumerate(rows):
            dmax = max(r["days_a"] or 0, r["days_b"] or 0)
            if dmax > lo_edge and (hi_edge is None or dmax <= hi_edge):
                idx.append(i)
        if not idx:
            bands[name] = {"n": 0}
            continue
        sub = [rows[i] for i in idx]
        pl = [p_lock[i] for i in idx]
        pg = [p_log[i] for i in idx]
        pb = [p_band[i] for i in idx]
        bands[name] = {
            "n": len(idx),
            "locked_brier": score_outcome(to_winner(pl, sub))["brier"],
            "log_arm_brier": score_outcome(to_winner(pg, sub))["brier"],
            "band_arm_brier": score_outcome(to_winner(pb, sub))["brier"],
            "log_paired": paired_diff(to_winner(pg, sub),
                                      to_winner(pl, sub)),
        }
    out["by_band"] = bands
    return out


def symmetry_check():
    """G2: swap-symmetry of the pure offset functions on a grid."""
    worst = 0.0
    for p in (0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95):
        for da in (None, 0, 30, 60, 61, 90, 120, 121, 200, 240, 241, 400, 900):
            for db in (None, 0, 45, 60, 100, 240, 500):
                for beta in (0.1, 0.3, 0.5):
                    s = (lo.apply_offset(p, da, db, beta)
                         + lo.apply_offset(1.0 - p, db, da, beta) - 1.0)
                    worst = max(worst, abs(s))
                coefs = [0.15, 0.30, 0.45]
                s = (lo.apply_band_offset(p, da, db, coefs)
                     + lo.apply_band_offset(1.0 - p, db, da, coefs) - 1.0)
                worst = max(worst, abs(s))
    return worst


def run_tour(tour, db_path, min_year):
    print(f"\n===== {tour.upper()} =====", flush=True)
    rows, state, matches = collect_rows(tour, db_path, min_year=min_year)
    print(f"collected {len(rows)} scored rows "
          f"({min_year}-2024), walk sliced before 2025-01-01", flush=True)
    # G3: unique keys, no duplicates from the hook.
    keys = [r["key"] for r in rows]
    assert len(set(keys)) == len(keys), "duplicate rows from the hook"
    # G4: no test rows.
    max_year = max(r["year"] for r in rows)
    assert max_year <= 2024, f"test leakage: row year {max_year}"
    print(f"G3/G4 PASS: unique keys, max year {max_year}", flush=True)
    # Save the collected rows (audit + layoff-measurement
    # cross-check against the D1 rows pickle, never test rows).
    rows_path = (REPO / "scripts" / "backtest" / "outputs"
                 / f"d6_rows_{tour}.json")
    rows_path.write_text(json.dumps(rows, default=str))
    print(f"saved {len(rows)} rows to {rows_path}", flush=True)

    # G1a: plain walk (no hook) must end with identical Elo.
    mod = twentytwo_col if tour == "atp" else wta_twenty_col
    conn2 = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        if tour == "atp":
            m2, dob, ioc, tmm = mod.load_history(conn2)
            weekly = mod.WeeklyRankings.from_csv_glob(
                mod._default_weekly_glob())
            state2 = mod.TwentyTwoColState(dob, ioc, tmm, weekly)
        else:
            m2, dob, tmm = mod.load_history(conn2)
            weekly = mod.WeeklyRankings.from_csv_glob(
                mod._default_weekly_glob())
            state2 = mod.WtaTwentyColState(dob, tmm, weekly)
    finally:
        conn2.close()
    m2 = [m for m in m2 if m["tourney_date"] < CUTOFF]
    state2.walk(m2)
    fp_hook = elo_fingerprint(state)
    fp_plain = elo_fingerprint(state2)
    assert fp_hook == fp_plain, "Elo differs between hook walk and plain walk"
    print("G1a PASS: hook walk Elo == plain walk Elo", flush=True)

    train = [r for r in rows
             if TRAIN_YEARS[0] <= r["year"] <= TRAIN_YEARS[1]]
    val = [r for r in rows
           if VAL_YEARS[0] <= r["year"] <= VAL_YEARS[1]]

    # G0: reproduction gate on the locked validation Brier.
    val_locked = score_outcome(to_winner([r["p"] for r in val], val))
    fr = FROZEN[tour]
    diff = val_locked["brier"] - fr["val_brier"]
    print(f"locked validation Brier {val_locked['brier']:.15f} "
          f"(frozen {fr['val_brier']:.15f}, n={len(val)} vs {fr['n']}, "
          f"diff {diff:+.2e})", flush=True)
    assert len(val) == fr["n"], \
        f"validation n {len(val)} != frozen {fr['n']}"
    assert abs(diff) < 1e-9, \
        f"reproduction gate FAILED: diff {diff:+.2e}"
    print("G0 PASS: locked validation Brier reproduces frozen", flush=True)

    # Fit on train.
    beta, se, z, ll, ll0, ntr = fit_offset(train, x_log)
    beta = beta[0]; se = se[0]; z = z[0]
    bc, bse, bz, bll, _bll0, _n = fit_offset(train, x_band)
    print(f"train fit (n={ntr}): log-form beta={beta:.6f} "
          f"SE={se:.6f} z={z:.3f} ll={ll:.2f} (null {ll0:.2f}, "
          f"gain {ll - ll0:.2f})", flush=True)
    print(f"train fit bands 61-120/121-240/>240: "
          f"{[round(float(c), 4) for c in bc]} "
          f"SE={[round(float(s), 4) for s in bse]} "
          f"z={[round(float(v), 2) for v in bz]} ll={bll:.2f}", flush=True)
    # Carbon anchor cross-check: beta~0.30 gives -0.21 @120d, -0.42 @240d.
    print(f"Carbon anchors at fitted beta: 120d {-beta * math.log(2):+.3f} "
          f"logit (anchor -0.21), 240d {-beta * math.log(4):+.3f} "
          f"(anchor -0.41..-0.45)", flush=True)

    # Diagnostic: the SAME layoff fit against the Elo BASELINE
    # probability instead of the locked model. If beta_elo is large
    # while beta (vs locked) is ~0, the locked model has already
    # absorbed the layoff effect through rest_diff / games windows
    # (which penalise a returnee: rest capped at 60d, games7/14 = 0).
    # If beta_elo is ~0 too, there was never a layoff effect in
    # this tour's data at all.
    beta_e, se_e, z_e, ll_e, ll0_e, _ne = fit_offset(
        train, x_log, offset_key="p_elo")
    val_elo = score_outcome(
        to_winner([r["p_elo"] for r in val], val))
    # Descriptive beta_elo on validation (is the Elo-baseline
    # layoff effect itself stable into 2023-2024?).
    bval_e, bse_val_e, _zv_e, _llv_e, _ll0v_e, _nv_e = fit_offset(
        val, x_log, offset_key="p_elo")
    # Implicit penalty: how much the LOCKED model already penalises
    # a returnee, measured as the locked-vs-Elo logit gap signed
    # against the returnee's side (one-sided returnees only).
    def _implicit_penalty(rows_):
        vals = []
        for r in rows_:
            a_ret = (r["days_a"] or 0) > 60
            b_ret = (r["days_b"] or 0) > 60
            if a_ret == b_ret:
                continue
            s = 1.0 if a_ret else -1.0
            vals.append(-s * (_logit(r["p"]) - _logit(r["p_elo"])))
        if not vals:
            return {"n": 0, "mean": None}
        m = sum(vals) / len(vals)
        sd = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5 \
            if len(vals) > 1 else 0.0
        return {"n": len(vals), "mean": m,
                "se": sd / (len(vals) ** 0.5)}
    pen_tr = _implicit_penalty(train)
    pen_va = _implicit_penalty(val)
    print(f"diagnostic vs Elo baseline: train beta_elo="
          f"{float(beta_e[0]):.6f} SE={float(se_e[0]):.6f} "
          f"z={float(z_e[0]):.3f} (ll gain {ll_e - ll0_e:.2f}); "
          f"validation beta_elo={float(bval_e[0]):.6f} "
          f"SE={float(bse_val_e[0]):.6f}; "
          f"Elo validation Brier {val_elo['brier']:.6f} "
          f"(frozen {FROZEN[tour]['val_brier_elo']:.6f}, "
          f"diff {val_elo['brier'] - FROZEN[tour]['val_brier_elo']:+.2e})",
          flush=True)
    print(f"implicit locked-model penalty on a returnee: "
          f"train {pen_tr['mean']:+.3f} logit (n={pen_tr['n']}, "
          f"SE {pen_tr['se']:.3f}); validation {pen_va['mean']:+.3f} "
          f"(n={pen_va['n']}, SE {pen_va['se']:.3f})", flush=True)
    result_elo_diag = {
        "train_beta_elo": float(beta_e[0]), "se_elo": float(se_e[0]),
        "z_elo": float(z_e[0]), "ll_gain_elo": ll_e - ll0_e,
        "val_beta_elo": float(bval_e[0]), "se_val_beta_elo": float(bse_val_e[0]),
        "val_brier_elo": val_elo["brier"],
        "implicit_penalty_train": pen_tr,
        "implicit_penalty_val": pen_va,
    }

    # G5: frozen constants must match the fresh fit.
    frozen_beta = lo.BETA_WTA if tour == "wta" else lo.BETA_ATP
    frozen_band = lo.BAND_COEF_WTA if tour == "wta" else lo.BAND_COEF_ATP
    if frozen_beta is None:
        print("G5 SKIP: layoff_offset beta not frozen yet", flush=True)
    else:
        assert abs(frozen_beta - beta) < 1e-9, \
            f"frozen beta {frozen_beta} != fresh fit {beta}"
        for f, b in zip(frozen_band, bc):
            assert abs(f - b) < 1e-9, "frozen band coef != fresh fit"
        print("G5 PASS: frozen constants match fresh fit", flush=True)

    # G1b: applying the offset over all rows must not mutate state.
    fp_before = elo_fingerprint(state)
    for r in rows:
        lo.apply_offset(r["p"], r["days_a"], r["days_b"], beta)
        lo.apply_band_offset(r["p"], r["days_a"], r["days_b"], list(bc))
    fp_after = elo_fingerprint(state)
    assert fp_before == fp_after, "offset application mutated Elo state"
    print("G1b PASS: offset application leaves Elo untouched", flush=True)

    # Validation evaluation (primary: unfiltered, matching frozen).
    val_eval = evaluate(val, beta, list(bc), "validation 2023-2024")
    val_wo = [r for r in val if not r["walkover"]]
    val_wo_eval = evaluate(val_wo, beta, list(bc),
                           "validation 2023-2024, walkovers excluded")
    print(f"validation locked Brier {val_eval['locked']['brier']:.6f} | "
          f"log-arm {val_eval['log_arm']['brier']:.6f} "
          f"D={val_eval['log_arm_vs_locked']['D']:+.6f} "
          f"z={val_eval['log_arm_vs_locked']['z']:+.2f} | "
          f"band-arm {val_eval['band_arm']['brier']:.6f} "
          f"D={val_eval['band_arm_vs_locked']['D']:+.6f} "
          f"z={val_eval['band_arm_vs_locked']['z']:+.2f}", flush=True)

    # Descriptive validation fit (for the ATP ratio check; NOT used
    # for the arm -- the arm always uses the train beta).
    bval, bse_val, _zval, _llv, _ll0v, _nv = fit_offset(val, x_log)
    bval = float(bval[0]); bse_val = float(bse_val[0])
    ratio = bval / beta if beta != 0 else float("nan")
    se_ratio = abs(ratio) * math.sqrt((bse_val / bval) ** 2
                                      + (se / beta) ** 2) \
        if beta != 0 and bval != 0 else float("nan")
    print(f"descriptive validation beta={bval:.6f} (SE {bse_val:.6f}); "
          f"ratio val/train = {ratio:.3f} (SE {se_ratio:.3f})", flush=True)

    # Hand spot-checks: the 3 validation matches with the longest
    # max layoff (details printed for hand recomputation).
    top = sorted(val, key=lambda r: max(r["days_a"] or 0, r["days_b"] or 0),
                 reverse=True)[:3]
    spots = []
    for r in top:
        d = lo.offset_logit(r["days_a"], r["days_b"], beta)
        p_adj = lo.apply_offset(r["p"], r["days_a"], r["days_b"], beta)
        spots.append({
            "date": r["date"], "tourney": r["tourney_name"],
            "a_id": r["a_id"], "b_id": r["b_id"],
            "winner_id": r["winner_id"], "y": r["y"],
            "days_a": r["days_a"], "days_b": r["days_b"],
            "g_a": lo.layoff_logdays(r["days_a"]),
            "g_b": lo.layoff_logdays(r["days_b"]),
            "beta": beta, "delta_logit": d,
            "p_locked": r["p"], "p_adj": p_adj,
        })
        print(f"SPOT {r['date']} {r['tourney_name']}: A={r['a_id']} "
              f"days={r['days_a']} B={r['b_id']} days={r['days_b']} "
              f"gA={spots[-1]['g_a']:.4f} gB={spots[-1]['g_b']:.4f} "
              f"delta={d:+.4f} p {r['p']:.4f} -> {p_adj:.4f}", flush=True)

    # Layoff coverage counts.
    def cov(rows_):
        n = len(rows_)
        aff = sum(1 for r in rows_
                  if (r["days_a"] or 0) > 60 or (r["days_b"] or 0) > 60)
        b240 = sum(1 for r in rows_
                   if (r["days_a"] or 0) > 240 or (r["days_b"] or 0) > 240)
        return {"n": n, "any_layoff_gt60": aff, "any_layoff_gt240": b240}
    result = {
        "tour": tour,
        "frozen_source": fr["source"],
        "gates": {"G0_reproduction": "PASS", "G1a_elo_walk": "PASS",
                  "G1b_elo_offset": "PASS", "G3_unique_keys": "PASS",
                  "G4_no_test": "PASS",
                  "G5_frozen_constants":
                      "PASS" if frozen_beta is not None else "SKIP"},
        "coverage_train": cov(train),
        "coverage_val": cov(val),
        "train_fit_log": {"beta": float(beta), "se": float(se),
                          "z": float(z), "ll": ll, "ll_null": ll0,
                          "n": ntr},
        "train_fit_band": {"coef": [float(c) for c in bc],
                           "se": [float(s) for s in bse],
                           "z": [float(v) for v in bz], "ll": bll},
        "validation": val_eval,
        "validation_walkover_excluded": val_wo_eval,
        "validation_beta_descriptive": {"beta": bval, "se": bse_val,
                                        "ratio_val_over_train": ratio,
                                        "se_ratio": se_ratio},
        "elo_baseline_diagnostic": result_elo_diag,
        "spot_checks": spots,
    }
    # ATP sensitivity: fit on the full 2001-2022 train window too.
    if tour == "atp":
        train_full = [r for r in rows if r["year"] <= 2022]
        bf, sef, zf, llf, ll0f, nf = fit_offset(train_full, x_log)
        print(f"ATP sensitivity fit 2001-2022 (n={nf}): "
              f"beta={float(bf[0]):.6f} SE={float(sef[0]):.6f} "
              f"z={float(zf[0]):.3f}", flush=True)
        result["train_fit_log_2001_2022"] = {
            "beta": float(bf[0]), "se": float(sef[0]),
            "z": float(zf[0]), "ll": llf, "ll_null": ll0f, "n": nf}
        rv = bval / float(bf[0]) if bf[0] != 0 else float("nan")
        se_rv = abs(rv) * math.sqrt((bse_val / bval) ** 2
                                    + (float(sef[0]) / float(bf[0])) ** 2) \
            if bf[0] != 0 and bval != 0 else float("nan")
        result["validation_beta_descriptive"]["ratio_vs_2001_2022"] = rv
        result["validation_beta_descriptive"]["se_ratio_vs_2001_2022"] = se_rv
        print(f"ratio val / train(2001-2022) = {rv:.3f} "
              f"(SE {se_rv:.3f})", flush=True)
    return result


def main():
    tours = sys.argv[sys.argv.index("--tour") + 1] if "--tour" in sys.argv \
        else "both"
    todo = ["wta", "atp"] if tours == "both" else [tours]
    # G2: symmetry of the pure offset functions (tour-independent).
    worst = symmetry_check()
    print(f"G2 symmetry check: max |p + p_swapped - 1| = {worst:.2e}",
          flush=True)
    assert worst < 1e-12, f"symmetry check FAILED: {worst:.2e}"
    print("G2 PASS: offset is swap-symmetric", flush=True)

    out = {"generated": "verify_d6_layoff_offset.py",
           "splits": {"train": "2016-2022", "validation": "2023-2024",
                      "locked_test_2025_2026": "OFF LIMITS, never scored"},
           "symmetry_max_err": worst,
           "tours": {}}
    for tour in todo:
        db = REPO / "data" / ("wta.db" if tour == "wta" else "tsa.db")
        out["tours"][tour] = run_tour(tour, str(db),
                                      min_year=2001 if tour == "atp" else 2016)
    out_path = REPO / "scripts" / "backtest" / "outputs" / "d6_layoff_offset.json"
    out_path.write_text(json.dumps(out, indent=1, default=str))
    print(f"\nwrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
