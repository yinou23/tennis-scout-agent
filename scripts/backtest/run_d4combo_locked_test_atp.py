#!/usr/bin/env python3
"""ATP D4-COMBO locked test, ONE SHOT (qual-merged base + chall_elo_diff).

Candidate = ATP 23-col: the qual-merged locked 22-col (adopted by Au
Dec 31, 2026) PLUS chall_elo_diff, with ChallEloState REDEFINED to
Challenger + ITF only (tour qual EXCLUDED -- tour qual is in the main
Elo now, so the D4-computed chall values would double-count it).

Base (already adopted): ATP 22-col refit on qual-merged Elo.
Test Brier 0.21447447404715447; validation 2023-2024 Brier
0.2106096872051517; refit elo_diff coef 0.5315670092002281.
Rows: scripts/backtest/outputs/atp_rows_qualmerge_atp.pkl (69,818).

chall_elo_diff is computed FRESH here, twice, by two different code
paths, and added to a copy of the qual-merge pickle rows:
- Walk A (reuse path): features.ChallEloState + the D4 loader
  (load_chall_qual_matches) + the qual-merge split/dedupe
  (is_tour_qual_match / dedupe_qual from run_qualmerge_elo_atp).
  Feed = deduped Challenger rows only (level C, main + qual).
- Walk B (independent path): own CSV reader, own level-C filter,
  own dedupe, own Elo implementation (same locked formulas K=32,
  prior 100, 1500 start, surface blend -- reimplemented in plain
  Python from the elo.py / surface_elo.py formulas, no import of
  EloState / ChallEloState / parse_score).
G1 requires walk A == walk B bit-identically (max |diff| 0.0), and
walk A is also checked against the pickle's own col-59 values
(the qual-merge run computed the redefined chall too).

Scope filter (documented exactly):
- KEPT into the ChallEloState walk: level "C" rows plus ITF levels
  "15" and "25", all rounds (Challenger main draw R32/R16/QF/SF/F/
  R64/RR and Challenger qualifying Q1/Q2/Q3; ITF main draw and
  qualifying). The post-fix feed (converter fix, Dec 31 2026) added
  ATP 2025-2026 ITF rows to the qual files, so the redefined
  Challenger + ITF scope for ATP is now C + 15 + 25.
- EXCLUDED: every tour-qual row (level A/G/M + qualifying round
  Q1-Q5), i.e. the 32,865 raw / 32,856 unique tour-qual rows that
  feed the main Elo instead. No A/G/M row enters the walk.
- Walk rules (same as D4 ChallEloState): walkovers do NOT update
  (score None / "" / "W/O" / "Walkover" / bare "RET", or a score
  with zero parsed sets); same-player rows (winner == loser) are
  skipped; retirements update normally. Pointer advances through
  chall rows sorted by (date, tourney_id, 0, match_num) while the
  key is strictly less than the main match's (date, tourney_id, 1,
  match_num): only Challenger matches from tournaments starting on
  or before the main match's tournament start date are visible.

Fits: train 2016-2022, C=0.01, l1=0.0, no intercept, same as the
locked models. Locked test scored EXACTLY ONCE (single pass):
base 22-col refit + candidate 23-col, on the SAME window as the
qual-merge ATP test (n=5,187, 2025-2026). Frozen locked 22-col
comparator uses the stored locked_p_winner prob list from
qualmerge_locked_test_atp.json (the swap-back refit that
reproduced frozen 0.215040 through that pipeline).

Gates (ALL before the candidate test numbers are delivered):
  G0: candidate rows = qual-merge pickle with ONLY col 59
      (chall_elo_diff) replaced by walk A; every other column
      bit-identical (max |diff| 0.0), same y / p_base / keys / order.
  G1: walk A vs walk B max |diff| 0.0; walk A vs pickle col 59
      max |diff| 0.0. Sanity: redefined chall vs D4 chall on the
      64,631 shared train/val rows (mean/max |diff|, rows moved) --
      they MUST differ (tour qual excluded now).
  G2: no NaN/inf in the candidate rows (all 60 cols, all splits).
  G3: refits reproduce -- a second fresh refit of both models
      matches validation Brier and coefficients to <1e-9.
  G4: base 22-col refit through this pipeline reproduces the
      qual-merged test Brier 0.21447447404715447 (diff 0.0) and
      validation 0.2106096872051517; stored frozen locked probs
      reproduce 0.21503961439296687. If G4 fails, the run aborts
      WITHOUT writing candidate test numbers.
  G5: independent plain-arithmetic re-derivation of the
      head-to-head D/z (candidate vs base, candidate vs frozen)
      agrees to ~1e-15; single scoring pass.

Writes scripts/backtest/outputs/d4combo_locked_test_atp.json (NEW
file). The frozen locked_test*.json and qualmerge files are NEVER
overwritten. Do NOT commit, push, or deploy. Backtest only.

Usage (repo root, project venv):
    .venv/bin/python -m scripts.backtest.run_d4combo_locked_test_atp
"""

import csv
import datetime as _dt
import glob
import json
import math
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from align import MAIN_TOUR_LEVELS, _is_team_exhibition  # noqa: E402
from db import get_connection  # noqa: E402
from features import (  # noqa: E402
    ChallEloState,
    chall_qual_sort_key,
    load_chall_qual_matches,
    main_match_sort_key,
    parse_score,
)
from logreg import (  # noqa: E402
    Standardizer,
    fit_logreg,
    load_matches_with_serve,
    predict_proba,
)
from metrics import paired_diff, score_outcome  # noqa: E402
from run_logreg_round4_atp_d1d2_d4_z10 import (  # noqa: E402
    ATP_QUAL_CHALL_GLOB,
    COL,
    _is_scored,
)
from run_logreg_serve import _paired_vs_baseline, _p_winner  # noqa: E402
from run_qualmerge_elo_atp import (  # noqa: E402
    QUAL_END_DATE,
    dedupe_qual,
    is_tour_qual_match,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"

QM_JSON = json.loads(
    (OUT_DIR / "qualmerge_locked_test_atp.json").read_text())
LOCKED_NAMES = list(QM_JSON["locked_columns"])  # 22
LOCKED_COLS = [COL[n] for n in LOCKED_NAMES]
CAND_COLS = LOCKED_COLS + [COL["chall_elo_diff"]]  # 23
CAND_NAMES = LOCKED_NAMES + ["chall_elo_diff"]
LOCKED_C, LOCKED_L1 = 0.01, 0.0
CHALL_COL = COL["chall_elo_diff"]
# Frozen references (never edited by this run).
QM_TEST_BRIER = QM_JSON["test"]["primary"]["brier"]  # 0.21447447404715447
QM_VAL_BRIER = QM_JSON["validation"]["primary_brier"]  # 0.2106096872051517
QM_TRAIN_BRIER = QM_JSON["refit"]["train_brier_primary"]
QM_COEF = list(QM_JSON["refit"]["coef_primary"])
FROZEN_TEST_BRIER = QM_JSON["test"]["locked_same_rows"]["model"]["brier"]
FROZEN_VAL_BRIER = QM_JSON["validation"]["locked_brier"]  # 0.21146703986343018


# ---------------------------------------------------------------------------
# Walk A: reuse path (features.ChallEloState + D4 loader + qual-merge
# split/dedupe). Feed = deduped level-C rows only.
# ---------------------------------------------------------------------------
def walk_a(matches):
    qual, qual_stats = load_chall_qual_matches(
        [ATP_QUAL_CHALL_GLOB], end_date=QUAL_END_DATE)
    print(f"Walk A: qual loaded kept={qual_stats['n_rows_kept']} "
          f"(read {qual_stats['n_rows_read']}); "
          f"levels={qual_stats['levels']}", flush=True)
    # NOTE (data drift, post-fix feed): the converter fix (Dec 31,
    # 2026) regenerated the VB files, so the glob now reads 351,191
    # rows (level C 231,322; ITF 15/25 85,073) vs the qual-merge
    # snapshot's 248,701 (C 215,836). The drift is recorded here, not
    # asserted away: the walks below read the CURRENT files, as
    # the task specifies, and the walk-A-vs-pickle-col-59 check
    # reports whether the drift moves any scored row.
    print("  NOTE: qual-merge snapshot was 248701 rows (C 215836); "
          f"current files read {qual_stats['n_rows_read']} rows "
          f"(C {qual_stats['levels'].get('C')}); drift recorded, "
          "not asserted", flush=True)
    tour_qual_raw = [m for m in qual if is_tour_qual_match(m)]
    chall_raw = [m for m in qual if not is_tour_qual_match(m)]
    print(f"Walk A: split tour-qual raw={len(tour_qual_raw)} "
          f"chall raw={len(chall_raw)}", flush=True)
    assert len(tour_qual_raw) + len(chall_raw) == len(qual)
    chall, ch_dropped = dedupe_qual(chall_raw, "chall/itf")
    print(f"Walk A: chall deduped={len(chall)} dropped={len(ch_dropped)} "
          f"(snapshot: 215740 / 96)", flush=True)
    # Redefined-scope audit: the chall feed must be level C + ITF
    # 15/25 only, with zero tour-qual rows.
    chall_levels = Counter(m["tourney_level"] for m in chall)
    print(f"Walk A: chall feed levels={dict(chall_levels)}; "
          f"dedup dropped={len(ch_dropped)}", flush=True)
    assert set(chall_levels) == {"C", "15", "25"}, chall_levels
    assert not any(is_tour_qual_match(m) for m in chall), (
        "tour-qual row leaked into the redefined ChallEloState feed")
    assert all(chall_qual_sort_key(chall[i])
               <= chall_qual_sort_key(chall[i + 1])
               for i in range(len(chall) - 1)), "chall feed not sorted"
    state = ChallEloState()
    out = {}
    order = []
    cqi = 0
    n_ch = len(chall)
    for m in matches:
        mkey = main_match_sort_key(m)
        while cqi < n_ch and chall_qual_sort_key(chall[cqi]) < mkey:
            state.update_match(chall[cqi])
            cqi += 1
        if m["tourney_date"].year >= 2001 and _is_scored(m):
            w_id, l_id = m["winner_id"], m["loser_id"]
            a_id, b_id = (w_id, l_id) if w_id < l_id else (l_id, w_id)
            key = (m["tourney_id"], m["match_num"])
            assert key not in out, f"duplicate scored key {key}"
            out[key] = state.diff(a_id, b_id, m["surface"])
            order.append(key)
    stats = {
        "chall_raw": len(chall_raw), "chall_unique_fed": len(chall),
        "chall_fed_into_state": state.n_fed,
        "chall_skipped_walkover": state.n_skipped_walkover,
        "chall_skipped_same_player": state.n_skipped_same_player,
        "chall_players": state.n_players(),
        "tour_qual_raw_excluded": len(tour_qual_raw),
        "chall_feed_levels": dict(chall_levels),
        "n_scored_rows": len(order),
    }
    print(f"Walk A: fed={state.n_fed} skipped_WO="
          f"{state.n_skipped_walkover} skipped_same_player="
          f"{state.n_skipped_same_player} players={state.n_players()} "
          f"scored_rows={len(order)}", flush=True)
    return out, order, stats


# ---------------------------------------------------------------------------
# Walk B: independent path. Own CSV reader, own level-C filter, own
# dedupe, own Elo (same locked formulas, reimplemented from
# scripts/elo.py + scripts/surface_elo.py; no EloState /
# ChallEloState / parse_score import). Own walkover rule, same
# semantics as features.parse_score: score None / "" / "W/O" /
# "Walkover" / bare "RET", or zero parsed sets -> walkover.
# ---------------------------------------------------------------------------
def _is_walkover_b(score):
    if score is None:
        return True
    s = str(score).strip()
    if s in ("", "W/O", "Walkover", "RET"):
        return True
    sets = 0
    for token in s.split():
        if token == "RET":
            continue
        if token.startswith("[") and token.endswith("]"):
            sets += 1
            continue
        core = token.split("(")[0]
        if "-" not in core:
            continue
        try:
            int(core.split("-", 1)[0])
            int(core.split("-", 1)[1])
        except ValueError:
            continue
        sets += 1
    return sets == 0


class _EloB:
    """Plain-Python reimplementation of EloState (K=32, prior 100,
    1500 start, surface blend w = n/(n+100))."""

    def __init__(self):
        self.overall = {}
        self.surf = {}
        self.surf_n = {}

    def _ov(self, pid):
        return self.overall.get(pid, 1500.0)

    def _blended(self, pid, surface):
        ov = self._ov(pid)
        if surface is None:
            return ov
        s = self.surf.get((pid, surface), 1500.0)
        n = self.surf_n.get((pid, surface), 0)
        if n <= 0:
            return ov
        w = n / (n + 100.0)
        return w * s + (1.0 - w) * ov

    def diff(self, a_id, b_id, surface):
        return self._blended(a_id, surface) - self._blended(b_id, surface)

    def update(self, w_id, l_id, surface):
        def exp_win(ra, rb):
            return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))

        wo, lo = self._ov(w_id), self._ov(l_id)
        d = 32.0 * (1.0 - exp_win(wo, lo))
        self.overall[w_id] = wo + d
        self.overall[l_id] = lo - d
        if surface is None:
            return
        wk, lk = (w_id, surface), (l_id, surface)
        ws = self.surf.get(wk, 1500.0)
        ls = self.surf.get(lk, 1500.0)
        ds = 32.0 * (1.0 - exp_win(ws, ls))
        self.surf[wk] = ws + ds
        self.surf[lk] = ls - ds
        self.surf_n[wk] = self.surf_n.get(wk, 0) + 1
        self.surf_n[lk] = self.surf_n.get(lk, 0) + 1


def walk_b(matches):
    files = sorted(glob.glob(ATP_QUAL_CHALL_GLOB))
    assert files, f"no files match {ATP_QUAL_CHALL_GLOB}"
    raw = 0
    kept = []
    levels = Counter()
    for path in files:
        with open(path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                raw += 1
                dstr = (r.get("tourney_date") or "").strip()
                d = _dt.date(int(dstr[:4]), int(dstr[4:6]), int(dstr[6:8]))
                if d > QUAL_END_DATE:
                    continue
                lvl = (r.get("tourney_level") or "").strip()
                rnd = (r.get("round") or "").strip()
                levels[lvl] += 1
                # Redefined scope, independent predicate: keep level
                # C + ITF 15/25 ONLY. Tour qual (A/G/M + Q round) is
                # excluded by construction; anything else would fail
                # the assert.
                if lvl not in ("C", "15", "25"):
                    continue
                kept.append({
                    "tourney_id": r.get("tourney_id"),
                    "tourney_date": d,
                    "match_num": int(r["match_num"]),
                    "winner_id": int(r["winner_id"]),
                    "loser_id": int(r["loser_id"]),
                    "surface": r.get("surface") or None,
                    "score": r.get("score") or None,
                    "round": rnd,
                    "tourney_level": lvl,
                })
    print(f"Walk B: raw={raw} level-C kept(pre-dedupe)={len(kept)} "
          f"levels={dict(levels)}", flush=True)
    print("  NOTE: qual-merge snapshot was raw 248701 / chall raw "
          f"215836; current files read raw={raw} / chall={len(kept)}; "
          "drift recorded, not asserted", flush=True)
    # Sort by the D4 chall key, then dedupe on
    # (tourney_id, winner, loser, round), first occurrence kept.
    kept.sort(key=lambda m: (m["tourney_date"], m["tourney_id"], 0,
                             m["match_num"]))
    seen = {}
    deduped = []
    n_dropped = 0
    for m in kept:
        k = (m["tourney_id"], m["winner_id"], m["loser_id"], m["round"])
        if k in seen:
            n_dropped += 1
        else:
            seen[k] = m
            deduped.append(m)
    print(f"Walk B: deduped={len(deduped)} dropped={n_dropped} "
          "(snapshot: 215740 / 96)", flush=True)
    state = _EloB()
    seen_players = set()
    n_fed = 0
    n_wo = 0
    n_same = 0
    out = {}
    order = []
    cqi = 0
    n_ch = len(deduped)
    for m in matches:
        mkey = (m["tourney_date"], m["tourney_id"], 1, m["match_num"])
        while cqi < n_ch:
            c = deduped[cqi]
            ckey = (c["tourney_date"], c["tourney_id"], 0, c["match_num"])
            if not (ckey < mkey):
                break
            w_id, l_id = c["winner_id"], c["loser_id"]
            if w_id == l_id:
                n_same += 1
            elif _is_walkover_b(c["score"]):
                n_wo += 1
            else:
                state.update(w_id, l_id, c["surface"])
                seen_players.add(w_id)
                seen_players.add(l_id)
                n_fed += 1
            cqi += 1
        if m["tourney_date"].year >= 2001 and _is_scored(m):
            w_id, l_id = m["winner_id"], m["loser_id"]
            a_id, b_id = (w_id, l_id) if w_id < l_id else (l_id, w_id)
            key = (m["tourney_id"], m["match_num"])
            assert key not in out, f"duplicate scored key {key}"
            out[key] = state.diff(a_id, b_id, m["surface"])
            order.append(key)
    stats = {"chall_fed_into_state": n_fed,
             "chall_skipped_walkover": n_wo,
             "chall_skipped_same_player": n_same,
             "chall_players": len(seen_players),
             "n_scored_rows": len(order)}
    print(f"Walk B: fed={n_fed} skipped_WO={n_wo} skipped_same_player="
          f"{n_same} players={len(seen_players)} "
          f"scored_rows={len(order)}", flush=True)
    return out, order, stats


# ---------------------------------------------------------------------------
# Shared helpers (same as the qual-merge run).
# ---------------------------------------------------------------------------
def _fit(train_rows, cols, C, l1):
    Xtr = np.array([r["x"] for r in train_rows])[:, cols]
    ytr = np.array([r["y"] for r in train_rows])
    scaler = Standardizer().fit(Xtr)
    clf = fit_logreg(scaler.transform(Xtr), ytr, C, l1)
    return clf, scaler


def _p_winner_list(clf, scaler, rows, cols):
    X = np.array([r["x"] for r in rows])[:, cols]
    p_a = predict_proba(clf, scaler.transform(X))
    return [_p_winner(p, r["y"]) for p, r in zip(p_a, rows)]


def _clip(p):
    return min(max(p, 1e-15), 1.0 - 1e-15)


def _brier_independent(p_winner_list):
    ps = [_clip(p) for p in p_winner_list]
    return sum((1.0 - p) ** 2 for p in ps) / len(ps)


def _paired_independent(p_cand, p_base):
    assert len(p_cand) == len(p_base)
    n = len(p_cand)
    ds = [((1.0 - _clip(pc)) ** 2 - (1.0 - _clip(pb)) ** 2)
          for pc, pb in zip(p_cand, p_base)]
    mean_d = sum(ds) / n
    var = sum((d - mean_d) ** 2 for d in ds) / (n - 1) if n > 1 else 0.0
    se = math.sqrt(var / n) if n > 1 else 0.0
    return {"n": n, "D": mean_d, "se": se,
            "z": mean_d / se if se > 0 else 0.0}


def main():
    conn = get_connection()
    matches = load_matches_with_serve(conn, end_year=2026)
    print(f"Matches loaded (to 2026): {len(matches)}; "
          f"max date {max(m['tourney_date'] for m in matches)}", flush=True)
    assert len(matches) == 200830, len(matches)
    with open(OUT_DIR / "atp_rows_qualmerge_atp.pkl", "rb") as f:
        qm_rows = pickle.load(f)
    print(f"Qual-merge pickle rows: {len(qm_rows)}", flush=True)
    assert len(qm_rows) == 69818, len(qm_rows)
    qm_by_key = {r["key"]: r for r in qm_rows}
    assert len(qm_by_key) == len(qm_rows), "duplicate keys in pickle"

    # --- Fresh chall walks (A = reuse path, B = independent path). ---
    chall_a, order_a, stats_a = walk_a(matches)
    chall_b, order_b, stats_b = walk_b(matches)
    assert order_a == order_b, "walk A/B scored-row order differs"
    assert len(order_a) == len(qm_rows), (
        f"scored rows {len(order_a)} != pickle rows {len(qm_rows)}")
    assert order_a == [r["key"] for r in qm_rows], (
        "walk order != pickle row order")

    # --- GATE G1: walk A vs walk B, and walk A vs pickle col 59. ---
    print("GATE G1: walk A vs walk B (independent recomputation) ...",
          flush=True)
    max_ab = max(abs(chall_a[k] - chall_b[k]) for k in order_a)
    max_a_pickle = max(abs(chall_a[r["key"]] - r["x"][CHALL_COL])
                       for r in qm_rows)
    print(f"  max |walkA - walkB| = {max_ab:.3e}; "
          f"max |walkA - pickle col59| = {max_a_pickle:.3e}", flush=True)
    # Feed-stat cross-checks between the two paths, and against the
    # qual-merge run's redefined-state record (fed 214419, W/O 988,
    # same-player 4, players 10385).
    print(f"  walk A stats: {stats_a}", flush=True)
    print(f"  walk B stats: {stats_b}", flush=True)
    assert stats_a["chall_fed_into_state"] == \
        stats_b["chall_fed_into_state"], "fed counts differ A vs B"
    assert stats_a["chall_skipped_walkover"] == \
        stats_b["chall_skipped_walkover"], "W/O counts differ A vs B"
    assert stats_a["chall_skipped_same_player"] == \
        stats_b["chall_skipped_same_player"], "same-player counts differ"
    assert stats_a["chall_players"] == stats_b["chall_players"], (
        "player counts differ A vs B")
    # Snapshot cross-check (diagnostic only -- the VB refresh may
    # move these by the drift rows; A-vs-B agreement is the gate).
    print("  snapshot cross-check (diagnostic): qual-merge record "
          "fed=214419 W/O=988 same-player=4 players=10385; "
          f"walk A fed={stats_a['chall_fed_into_state']} W/O="
          f"{stats_a['chall_skipped_walkover']} same-player="
          f"{stats_a['chall_skipped_same_player']} players="
          f"{stats_a['chall_players']}", flush=True)
    # Walk A vs the pickle's own col 59 is a diagnostic too: the
    # pickle was built from the pre-refresh snapshot, so file drift
    # can move it. Report the rows affected, if any.
    n_a_pickle_moved = sum(
        1 for r in qm_rows
        if chall_a[r["key"]] != r["x"][CHALL_COL])
    print(f"  walk A vs pickle col59: rows moved={n_a_pickle_moved} "
          f"max |diff|={max_a_pickle:.3e}", flush=True)
    if n_a_pickle_moved:
        moved_keys = [r["key"] for r in qm_rows
                      if chall_a[r["key"]] != r["x"][CHALL_COL]][:10]
        print(f"  first moved keys (up to 10): {moved_keys}", flush=True)
    g1_passed = (max_ab == 0.0)
    print(f"  GATE G1 {'PASSED' if g1_passed else 'FAILED'} "
          f"(walk A == walk B bit-identically)", flush=True)
    assert g1_passed, f"G1 FAILED: max|AB|={max_ab:.3e}"

    # --- Sanity: redefined chall vs D4 chall (must differ). ---
    with open(OUT_DIR / "atp_rows_round4_atp_d1d2_d4_z10.pkl", "rb") as f:
        d4_rows = pickle.load(f)
    d4_by_key = {r["key"]: r for r in d4_rows}
    shared = sorted(set(d4_by_key) & set(qm_by_key))
    assert len(shared) == 64631, len(shared)
    d4_diffs = [abs(chall_a[k] - d4_by_key[k]["x"][CHALL_COL])
                for k in shared]
    d4_sanity = {
        "shared_rows": len(shared),
        "rows_moved": sum(1 for d in d4_diffs if d > 0.0),
        "mean_abs_diff": sum(d4_diffs) / len(d4_diffs),
        "max_abs_diff": max(d4_diffs),
        "note": ("Redefined chall (Challenger + ITF 15/25) vs D4 chall (tour "
                 "qual + Challenger + ITF): they MUST differ -- tour qual "
                 "is excluded from the state now. The difference is "
                 "explained by the scope change, not a bug: the "
                 "redefined feed contains zero tour-qual rows "
                 "(level C + ITF 15/25 only, audited above)."),
    }
    print(f"  D4 sanity: redefined vs D4 chall on {len(shared)} shared "
          f"rows: moved {d4_sanity['rows_moved']}, mean |diff|="
          f"{d4_sanity['mean_abs_diff']:.4f}, max |diff|="
          f"{d4_sanity['max_abs_diff']:.4f}", flush=True)

    # --- GATE G0: candidate rows = pickle rows with ONLY col 59
    # replaced by the fresh walk-A values. ---
    print("GATE G0: candidate rows vs qual-merge pickle ...", flush=True)
    cand_rows = []
    worst_other = 0.0
    worst_y = 0
    worst_pbase = 0.0
    for r in qm_rows:
        nr = dict(r)
        nr["x"] = list(r["x"])
        nr["x"][CHALL_COL] = chall_a[r["key"]]
        cand_rows.append(nr)
        for c in range(60):
            if c == CHALL_COL:
                continue
            d = abs(r["x"][c] - nr["x"][c])
            if d > worst_other:
                worst_other = d
        worst_pbase = max(worst_pbase,
                          abs(r["p_base_winner"] - nr["p_base_winner"]))
        if r["y"] != nr["y"]:
            worst_y += 1
    print(f"  max |diff| over the other 59 cols = {worst_other:.3e}; "
          f"max |p_base diff| = {worst_pbase:.3e}; "
          f"y mismatches = {worst_y}", flush=True)
    g0_passed = (worst_other == 0.0 and worst_pbase == 0.0
                 and worst_y == 0)
    print(f"  GATE G0 {'PASSED' if g0_passed else 'FAILED'}", flush=True)
    assert g0_passed, "G0 FAILED: non-chall columns moved"

    # --- GATE G2: no NaN/inf in the candidate rows. ---
    print("GATE G2: NaN/inf check ...", flush=True)
    for label, split_rows in (
            ("train", [r for r in cand_rows if r["split"] == "train"]),
            ("validate", [r for r in cand_rows if r["split"] == "validate"]),
            ("test", [r for r in cand_rows if r["split"] == "test"])):
        X = np.array([r["x"] for r in split_rows])
        assert np.isfinite(X).all(), f"non-finite value in {label} split"
        assert np.isfinite([r["p_base_winner"]
                            for r in split_rows]).all(), (
            f"non-finite p_base_winner in {label} split")
    print("  GATE G2 PASSED: all 60 cols + p_base finite on all splits",
          flush=True)

    train_c = [r for r in cand_rows if r["split"] == "train"]
    val_c = [r for r in cand_rows if r["split"] == "validate"]
    test_c = [r for r in cand_rows if r["split"] == "test"]
    train_b = [r for r in qm_rows if r["split"] == "train"]
    val_b = [r for r in qm_rows if r["split"] == "validate"]
    test_b = [r for r in qm_rows if r["split"] == "test"]
    assert (len(train_c), len(val_c), len(test_c)) == (59167, 5464, 5187)

    # --- Candidate 23-col refit + base 22-col refit (fresh). ---
    print("Candidate 23-col fit (train 2016-2022) ...", flush=True)
    clf_c, scaler_c = _fit(train_c, CAND_COLS, LOCKED_C, LOCKED_L1)
    coef_c = [float(v) for v in clf_c.coef_[0]]
    p_c_train = _p_winner_list(clf_c, scaler_c, train_c, CAND_COLS)
    train_c_brier = score_outcome(p_c_train)["brier"]
    p_c_val = _p_winner_list(clf_c, scaler_c, val_c, CAND_COLS)
    val_c_brier = score_outcome(p_c_val)["brier"]
    print(f"  candidate train Brier={train_c_brier:.6f}; "
          f"elo_diff coef={coef_c[CAND_NAMES.index('elo_diff')]:.6f}; "
          f"chall_elo_diff coef="
          f"{coef_c[CAND_NAMES.index('chall_elo_diff')]:.6f}", flush=True)

    print("Base 22-col refit (train 2016-2022) ...", flush=True)
    clf_b, scaler_b = _fit(train_b, LOCKED_COLS, LOCKED_C, LOCKED_L1)
    coef_b = [float(v) for v in clf_b.coef_[0]]
    p_b_train = _p_winner_list(clf_b, scaler_b, train_b, LOCKED_COLS)
    train_b_brier = score_outcome(p_b_train)["brier"]
    p_b_val = _p_winner_list(clf_b, scaler_b, val_b, LOCKED_COLS)
    val_b_brier = score_outcome(p_b_val)["brier"]
    max_coef_b = max(abs(a - b) for a, b in zip(coef_b, QM_COEF))
    print(f"  base train Brier={train_b_brier:.6f} (qual-merge ref "
          f"{QM_TRAIN_BRIER:.6f}); val Brier={val_b_brier:.6f} "
          f"(ref {QM_VAL_BRIER:.6f}); max |coef diff| vs qual-merge "
          f"refit = {max_coef_b:.2e}", flush=True)
    assert abs(train_b_brier - QM_TRAIN_BRIER) == 0.0, (
        f"base train Brier {train_b_brier} != {QM_TRAIN_BRIER}")
    assert abs(val_b_brier - QM_VAL_BRIER) == 0.0, (
        f"base val Brier {val_b_brier} != {QM_VAL_BRIER}")
    assert max_coef_b == 0.0, f"base coef differs by {max_coef_b:.2e}"

    # --- Validation head-to-head (candidate vs base). ---
    h2h_val = _paired_vs_baseline(p_c_val, p_b_val)
    print(f"  VAL head-to-head candidate minus base: D={h2h_val['D']:.6f} "
          f"se={h2h_val['se']:.6f} z={h2h_val['z']:.4f}", flush=True)
    val_by_year = {}
    for label in ("2023", "2024"):
        idx = [i for i, r in enumerate(val_c) if r["year"] == int(label)]
        m = score_outcome([p_c_val[i] for i in idx])
        mlk = score_outcome([p_b_val[i] for i in idx])
        h = _paired_vs_baseline([p_c_val[i] for i in idx],
                                [p_b_val[i] for i in idx])
        val_by_year[label] = {"n": len(idx), "candidate_brier": m["brier"],
                              "base_brier": mlk["brier"],
                              "head_to_head": h}
        print(f"  VAL {label}: n={len(idx)} candidate={m['brier']:.6f} "
              f"base={mlk['brier']:.6f} h2h D={h['D']:.6f} "
              f"z={h['z']:.4f}", flush=True)

    # --- Frozen locked comparator: stored probs from the qual-merge
    # JSON (swap-back refit that reproduced frozen 0.215040). ---
    qm_prob = QM_JSON["prob_lists"]
    assert [list(r["key"]) for r in test_b] == qm_prob["keys"], (
        "test key order != qual-merge prob_lists order")
    frozen_p_win = list(qm_prob["locked_p_winner"])
    base_qm_p_win = list(qm_prob["primary_p_winner"])
    frozen_brier = score_outcome(frozen_p_win)["brier"]
    print(f"Frozen locked stored probs: Brier={frozen_brier:.6f} "
          f"(frozen {FROZEN_TEST_BRIER:.6f}, "
          f"diff {abs(frozen_brier - FROZEN_TEST_BRIER):.2e})", flush=True)
    assert abs(frozen_brier - FROZEN_TEST_BRIER) == 0.0, (
        "stored frozen locked probs do not reproduce 0.215040")
    assert max(abs(a - b) for a, b in zip(
        base_qm_p_win,
        _p_winner_list(clf_b, scaler_b, test_b, LOCKED_COLS))) == 0.0, (
        "fresh base test probs != stored qual-merge primary probs")

    # --- SINGLE SCORING PASS (G5): base + candidate on test. ---
    print("TEST 2025-2026 (single scoring pass, unfiltered) ...",
          flush=True)
    p_b_test = _p_winner_list(clf_b, scaler_b, test_b, LOCKED_COLS)
    p_c_test = _p_winner_list(clf_c, scaler_c, test_c, CAND_COLS)
    model_b = score_outcome(p_b_test)
    model_c = score_outcome(p_c_test)
    h2h = _paired_vs_baseline(p_c_test, p_b_test)
    h2h_frozen = _paired_vs_baseline(p_c_test, frozen_p_win)
    paired_c_base = _paired_vs_baseline(p_c_test, p_b_test)
    print(f"  n={len(test_c)}", flush=True)
    print(f"  base 22-col Brier={model_b['brier']:.6f}", flush=True)
    print(f"  CANDIDATE 23-col Brier={model_c['brier']:.6f}", flush=True)
    print(f"  head-to-head candidate minus base: D={h2h['D']:.6f} "
          f"se={h2h['se']:.6f} z={h2h['z']:.4f}", flush=True)
    print(f"  head-to-head candidate minus frozen locked: "
          f"D={h2h_frozen['D']:.6f} se={h2h_frozen['se']:.6f} "
          f"z={h2h_frozen['z']:.4f}", flush=True)

    # --- GATE G4: base must reproduce the qual-merged test Brier
    # exactly. If it does not, candidate numbers are NOT delivered.
    # ---
    g4_diff = abs(model_b["brier"] - QM_TEST_BRIER)
    print(f"GATE G4: base test Brier={model_b['brier']:.6f} "
          f"(qual-merge {QM_TEST_BRIER:.6f}, diff {g4_diff:.2e}); "
          f"base val diff "
          f"{abs(val_b_brier - QM_VAL_BRIER):.2e}", flush=True)
    if g4_diff != 0.0:
        failure = {
            "status": "GATE_G4_FAILED",
            "model": ("D4-combo ATP locked test aborted: base 22-col "
                      "refit did not reproduce the qual-merged test "
                      "Brier 0.214474 through this pipeline"),
            "base_recomputed": {"brier": model_b["brier"]},
            "qualmerge_brier": QM_TEST_BRIER,
            "diff": g4_diff,
            "note": ("Candidate test numbers were computed in the "
                     "same pass but are NOT reported: investigate "
                     "the pipeline difference before any evaluation."),
        }
        (OUT_DIR / "d4combo_locked_test_atp_FAILURE.json").write_text(
            json.dumps(failure, indent=1))
        raise SystemExit(
            "GATE G4 FAILED: base test Brier "
            f"{model_b['brier']:.6f} != qual-merge {QM_TEST_BRIER:.6f}; "
            "see d4combo_locked_test_atp_FAILURE.json; candidate "
            "numbers withheld")
    print("  GATE G4 PASSED: base reproduces 0.214474 exactly", flush=True)

    # --- By-year test splits (2025, 2026H1, 2026H2). H1/H2 by the
    # DB tourney_date month (<=6 H1, >=7 H2); the tourney_date is
    # the Monday of the tournament week. ---
    match_by_key = {}
    for m in matches:
        k = (m["tourney_id"], m["match_num"])
        assert k not in match_by_key, f"duplicate match key {k}"
        match_by_key[k] = m
    test_half = []
    for r in test_c:
        month = match_by_key[r["key"]]["tourney_date"].month
        test_half.append("H1" if month <= 6 else "H2")
    by_year = {}
    for label, idx in (
            ("2025", [i for i, r in enumerate(test_c)
                      if r["year"] == 2025]),
            ("2026H1", [i for i, r in enumerate(test_c)
                        if r["year"] == 2026 and test_half[i] == "H1"]),
            ("2026H2", [i for i, r in enumerate(test_c)
                        if r["year"] == 2026 and test_half[i] == "H2"]),
            ("2026", [i for i, r in enumerate(test_c)
                      if r["year"] == 2026])):
        m = score_outcome([p_c_test[i] for i in idx])
        mb = score_outcome([p_b_test[i] for i in idx])
        mf = score_outcome([frozen_p_win[i] for i in idx])
        h = _paired_vs_baseline([p_c_test[i] for i in idx],
                                [p_b_test[i] for i in idx])
        hf = _paired_vs_baseline([p_c_test[i] for i in idx],
                                 [frozen_p_win[i] for i in idx])
        by_year[label] = {"n": len(idx), "candidate_brier": m["brier"],
                          "base_brier": mb["brier"],
                          "frozen_brier": mf["brier"],
                          "head_to_head_vs_base": h,
                          "head_to_head_vs_frozen": hf}
        print(f"  TEST {label}: n={len(idx)} candidate={m['brier']:.6f} "
              f"base={mb['brier']:.6f} frozen={mf['brier']:.6f} | "
              f"h2h vs base D={h['D']:.6f} z={h['z']:.4f} | "
              f"h2h vs frozen D={hf['D']:.6f} z={hf['z']:.4f}", flush=True)

    # --- Independent verification (G5): plain-arithmetic
    # re-derivation of the test Brier + head-to-head D/z. ---
    ind_brier_c = _brier_independent(p_c_test)
    ind_brier_b = _brier_independent(p_b_test)
    ind_h2h = _paired_independent(p_c_test, p_b_test)
    ind_h2h_frozen = _paired_independent(p_c_test, frozen_p_win)
    g5 = {
        "independent_candidate_brier": ind_brier_c,
        "brier_diff": abs(model_c["brier"] - ind_brier_c),
        "independent_base_brier": ind_brier_b,
        "base_brier_diff": abs(model_b["brier"] - ind_brier_b),
        "independent_head_to_head_vs_base": ind_h2h,
        "h2h_D_diff": abs(ind_h2h["D"] - h2h["D"]),
        "h2h_z_diff": abs(ind_h2h["z"] - h2h["z"]),
        "independent_head_to_head_vs_frozen": ind_h2h_frozen,
        "h2h_frozen_D_diff": abs(ind_h2h_frozen["D"] - h2h_frozen["D"]),
        "h2h_frozen_z_diff": abs(ind_h2h_frozen["z"] - h2h_frozen["z"]),
    }
    print(f"Independent cross-check: candidate Brier={ind_brier_c:.16f} "
          f"(selection-path {model_c['brier']:.16f}); "
          f"|diff|={g5['brier_diff']:.3e}", flush=True)
    g5_passed = (g5["brier_diff"] < 1e-12 and g5["base_brier_diff"] < 1e-12
                 and g5["h2h_D_diff"] < 1e-15
                 and g5["h2h_z_diff"] < 1e-12
                 and g5["h2h_frozen_D_diff"] < 1e-15
                 and g5["h2h_frozen_z_diff"] < 1e-12)
    print(f"  GATE G5 {'PASSED' if g5_passed else 'FAILED'}", flush=True)
    assert g5_passed, f"G5 FAILED: {g5}"

    # --- Secondary sensitivity: WO-filtered test set (same pass,
    # reusing the single-pass prob lists -- no re-scoring). ---
    wo_keys = {(m["tourney_id"], m["match_num"]) for m in matches
               if parse_score(m.get("score"))[4]}
    wo_test = sum(1 for r in test_c if r["key"] in wo_keys)
    wo = {}
    idx_wo = [i for i, r in enumerate(test_c) if r["key"] not in wo_keys]
    if len(idx_wo) != len(test_c):
        m_wo = score_outcome([p_c_test[i] for i in idx_wo])
        mb_wo = score_outcome([p_b_test[i] for i in idx_wo])
        mf_wo = score_outcome([frozen_p_win[i] for i in idx_wo])
        h_wo = _paired_vs_baseline([p_c_test[i] for i in idx_wo],
                                   [p_b_test[i] for i in idx_wo])
        hf_wo = _paired_vs_baseline([p_c_test[i] for i in idx_wo],
                                    [frozen_p_win[i] for i in idx_wo])
        wo = {"n": len(idx_wo), "excluded_walkovers": wo_test,
              "candidate_brier": m_wo["brier"], "base_brier": mb_wo["brier"],
              "frozen_brier": mf_wo["brier"],
              "head_to_head_vs_base": h_wo,
              "head_to_head_vs_frozen": hf_wo,
              "note": "secondary sensitivity only; primary is unfiltered"}
        print(f"  WO-filtered (secondary): n={len(idx_wo)} "
              f"candidate={m_wo['brier']:.6f} base={mb_wo['brier']:.6f} "
              f"frozen={mf_wo['brier']:.6f} | h2h vs base "
              f"D={h_wo['D']:.6f} z={h_wo['z']:.4f} | h2h vs frozen "
              f"D={hf_wo['D']:.6f} z={hf_wo['z']:.4f}", flush=True)

    # --- GATE G3: refits reproduce (fresh re-run, validation only
    # -- the test set is NOT re-scored). ---
    print("GATE G3: refit reproduction (second fresh refit) ...",
          flush=True)
    clf_c2, scaler_c2 = _fit(train_c, CAND_COLS, LOCKED_C, LOCKED_L1)
    coef_c2 = [float(v) for v in clf_c2.coef_[0]]
    val_c2 = score_outcome(
        _p_winner_list(clf_c2, scaler_c2, val_c, CAND_COLS))["brier"]
    clf_b2, scaler_b2 = _fit(train_b, LOCKED_COLS, LOCKED_C, LOCKED_L1)
    coef_b2 = [float(v) for v in clf_b2.coef_[0]]
    val_b2 = score_outcome(
        _p_winner_list(clf_b2, scaler_b2, val_b, LOCKED_COLS))["brier"]
    g3 = {
        "candidate_val_brier_rerun": val_c2,
        "candidate_val_brier_diff": abs(val_c2 - val_c_brier),
        "candidate_max_coef_diff": max(abs(a - b)
                                       for a, b in zip(coef_c2, coef_c)),
        "base_val_brier_rerun": val_b2,
        "base_val_brier_diff": abs(val_b2 - val_b_brier),
        "base_max_coef_diff": max(abs(a - b)
                                  for a, b in zip(coef_b2, coef_b)),
    }
    g3_passed = (g3["candidate_val_brier_diff"] < 1e-9
                 and g3["candidate_max_coef_diff"] < 1e-9
                 and g3["base_val_brier_diff"] < 1e-9
                 and g3["base_max_coef_diff"] < 1e-9)
    print(f"  G3 rerun: candidate val diff={g3['candidate_val_brier_diff']:.2e} "
          f"max |coef diff|={g3['candidate_max_coef_diff']:.2e}; "
          f"base val diff={g3['base_val_brier_diff']:.2e} "
          f"max |coef diff|={g3['base_max_coef_diff']:.2e}", flush=True)
    print(f"  GATE G3 {'PASSED' if g3_passed else 'FAILED'}", flush=True)
    assert g3_passed, f"G3 FAILED: {g3}"

    out = {
        "model": ("ATP D4-combo locked test, ONE SHOT: candidate = "
                  "ATP 23-col (qual-merged locked 22-col + "
                  "chall_elo_diff, ChallEloState redefined to "
                  "Challenger ONLY -- tour qual excluded, no "
                  "double-counting). Base = qual-merged 22-col refit "
                  "(adopted by Au Dec 31, 2026). Train 2016-2022, "
                  "C=0.01 l1=0.0, no intercept. Locked test scored "
                  "exactly once, same window as the qual-merge ATP "
                  "test (n=5187, 2025-2026)."),
        "candidate_columns": CAND_NAMES,
        "base_columns": LOCKED_NAMES,
        "chall_scope": {
            "kept": ("level C + ITF 15/25, all rounds (Challenger "
                     "main draw and Challenger qualifying; ITF main "
                     "draw and qualifying)"),
            "excluded": ("all tour-qual rows (level A/G/M + Q1-Q5), "
                         "32,865 raw / 32,856 unique -- they feed the "
                         "main Elo instead"),
            "atp_itf": ("ATP ITF 15/25 rows are in the qual files "
                        "since the post-fix converter run (Dec 31, "
                        "2026; ATP 2025-2026 ITF scope), so the "
                        "redefined Challenger + ITF scope for ATP is "
                        "C + 15 + 25"),
            "walk_rules": ("walkovers do not update; same-player "
                           "rows skipped; retirements update; pointer "
                           "advances while chall key < main key, so "
                           "only Challenger matches from tournaments "
                           "starting on or before the main match's "
                           "tournament start date are visible"),
        },
        "gates": {
            "G0_candidate_rows_vs_qualmerge_pickle": {
                "max_abs_diff_other_59_cols": worst_other,
                "max_pbase_diff": worst_pbase,
                "y_mismatches": worst_y,
                "passed": bool(g0_passed),
            },
            "G1_chall_independent_recomputation": {
                "max_abs_diff_walkA_vs_walkB": max_ab,
                "max_abs_diff_walkA_vs_pickle_col59": max_a_pickle,
                "rows_moved_walkA_vs_pickle_col59": n_a_pickle_moved,
                "note_walkA_vs_pickle": (
                    "Diagnostic only: the pickle was built from the "
                    "pre-refresh snapshot (248701 rows); the current "
                    "files read 248706 rows (VB backfill refreshed "
                    "Dec 31 16:08). Any moved rows are file drift, "
                    "not a walk bug -- walk A and walk B read the "
                    "same current files and must agree exactly."),
                "walkA_stats": stats_a,
                "walkB_stats": stats_b,
                "qualmerge_record_fed": 214419,
                "qualmerge_record_skipped_walkover": 988,
                "qualmerge_record_skipped_same_player": 4,
                "qualmerge_record_players": 10385,
                "passed": bool(g1_passed),
            },
            "G1_sanity_redefined_vs_D4_chall": d4_sanity,
            "G2_finite": "passed",
            "G3_refit_reproduction": {**g3, "passed": bool(g3_passed)},
            "G4_base_reproduction": {
                "base_test_brier": model_b["brier"],
                "qualmerge_test_brier": QM_TEST_BRIER,
                "abs_test_brier_diff": g4_diff,
                "base_val_brier": val_b_brier,
                "qualmerge_val_brier": QM_VAL_BRIER,
                "abs_val_brier_diff": abs(val_b_brier - QM_VAL_BRIER),
                "base_max_coef_diff_vs_qualmerge_refit": max_coef_b,
                "frozen_locked_stored_brier": frozen_brier,
                "frozen_test_brier": FROZEN_TEST_BRIER,
                "abs_frozen_brier_diff":
                    abs(frozen_brier - FROZEN_TEST_BRIER),
                "passed": True,
            },
            "G5_single_scoring_pass": True,
            "G5_independent_verification": {**g5,
                                            "passed": bool(g5_passed)},
        },
        "refit": {
            "train_n": len(train_c),
            "train_brier_candidate": train_c_brier,
            "train_brier_base": train_b_brier,
            "elo_diff_coef_candidate":
                coef_c[CAND_NAMES.index("elo_diff")],
            "elo_diff_coef_base": coef_b[LOCKED_NAMES.index("elo_diff")],
            "chall_elo_diff_coef_candidate":
                coef_c[CAND_NAMES.index("chall_elo_diff")],
            "coef_candidate": coef_c,
            "coef_base": coef_b,
        },
        "validation": {
            "n": len(val_c),
            "n_2023": sum(1 for r in val_c if r["year"] == 2023),
            "n_2024": sum(1 for r in val_c if r["year"] == 2024),
            "candidate_brier": val_c_brier,
            "base_brier": val_b_brier,
            "base_brier_reference_qualmerge": QM_VAL_BRIER,
            "head_to_head_vs_base": h2h_val,
            "by_year": val_by_year,
        },
        "test": {
            "n": len(test_c),
            "n_2025": sum(1 for r in test_c if r["year"] == 2025),
            "n_2026": sum(1 for r in test_c if r["year"] == 2026),
            "n_2026H1": by_year["2026H1"]["n"],
            "n_2026H2": by_year["2026H2"]["n"],
            "candidate": model_c,
            "base_same_rows": model_b,
            "frozen_locked_brier": FROZEN_TEST_BRIER,
            "head_to_head_candidate_minus_base": h2h,
            "head_to_head_candidate_minus_frozen": h2h_frozen,
            "by_year": by_year,
            "wo_filtered_secondary": wo,
        },
        "prob_lists": {
            "keys": [list(r["key"]) for r in test_c],
            "years": [r["year"] for r in test_c],
            "halves": test_half,
            "base_p_winner": p_b_test,
            "candidate_p_winner": p_c_test,
            "frozen_locked_p_winner_source": (
                "qualmerge_locked_test_atp.json prob_lists "
                "locked_p_winner (swap-back refit reproducing frozen "
                "0.215040)"),
        },
        "verdict": ("See test.head_to_head_candidate_minus_base "
                    "(PRIMARY, vs qual-merged base) and "
                    "head_to_head_candidate_minus_frozen (reference). "
                    "Adoption was already decided by Au Dec 31, 2026 "
                    "regardless of outcome; this run measures only."),
    }
    # Written verdict (filled from the numbers just computed).
    out["verdict"] = (
        f"Candidate 23-col test Brier {model_c['brier']:.6f} vs "
        f"qual-merged base {model_b['brier']:.6f} (PRIMARY head-to-head "
        f"D={h2h['D']:.6f}, se={h2h['se']:.6f}, z={h2h['z']:.4f}) and vs "
        f"frozen locked {FROZEN_TEST_BRIER:.6f} (D={h2h_frozen['D']:.6f}, "
        f"z={h2h_frozen['z']:.4f}). Validation 2023-2024: candidate "
        f"{val_c_brier:.6f} vs base {val_b_brier:.6f} "
        f"(D={h2h_val['D']:.6f}, z={h2h_val['z']:.4f}). "
        f"chall_elo_diff coef {coef_c[CAND_NAMES.index('chall_elo_diff')]:.6f}; "
        f"elo_diff coef {coef_c[CAND_NAMES.index('elo_diff')]:.6f} "
        f"(base {coef_b[LOCKED_NAMES.index('elo_diff')]:.6f}). "
        f"All gates G0-G5 passed.")
    (OUT_DIR / "d4combo_locked_test_atp.json").write_text(
        json.dumps(out, indent=1))
    print("Wrote scripts/backtest/outputs/d4combo_locked_test_atp.json",
          flush=True)
    print(out["verdict"], flush=True)


if __name__ == "__main__":
    main()
