#!/usr/bin/env python3
"""D4-combination locked test (WTA): qual-merged 20-col + chall_elo_diff.

Au decided Dec 31, 2026 to adopt D4 on both tours regardless of the
test outcome; this worker only measures and reports the numbers.
One-shot, backtest-only. Do NOT commit, push, or deploy anything.
Do NOT touch scripts/paper_trading/, the converter, or the loader.

BASE (already adopted): WTA 20-col full-rebuild on qual-merged Elo
(run 5, outputs/qualmerge_locked_test_wta.json). Test Brier 0.211971
frozen / 0.211845 supplementary. Refit elo_diff coef +0.744774.
CANDIDATE: WTA 21-col = qual-merged 20-col + chall_elo_diff.

chall_elo_diff scope (REDEFINED): ChallEloState walks Challenger +
ITF ONLY -- tour qual (levels G/P/PM/I, rounds Q1-Q4) is EXCLUDED,
because tour qual is in the main Elo now. The D4-computed chall
values (wta_rows_d1d2_d4_z10.pkl, old scope incl. tour qual) are NOT
reusable (double-count). The filter is copied VERBATIM from
run_qualmerge_elo_wta_rerun.py (_is_tour_qual / _split_qual):
sub-tour feed = every qual-CSV row that is NOT tour-qual.
DOCUMENTED FEED COMPOSITION (measured from the CSVs, see the output
JSON "chall_scope"): the sub-tour feed holds level C main + qual
(Challenger incl. WTA 125s), numeric ITF tiers main draw AND their
Q rounds, plus Q rounds at historical tour levels W / T1-T5
(pre-2009 tour qual, excluded from the main-Elo merge by the
level list, so they land in the sub-tour feed). In particular the
files DO contain ITF qualifying rows (e.g. level 15 Q1: 16,709 rows,
level 25 Q1: 10,186 rows -- real ITF qual matches such as
"W15 Buenos Aires" Q1), and the qual-merge implementation feeds
them to ChallEloState. The task brief's parenthetical ("WTA ITF
qual is not in the files yet") is therefore NOT accurate for the
files on disk; this run reuses the qual-merge scripts' filter
exactly (as instructed: "locate and reuse that filter"), the fresh
walk reproduces the adopted base pickle's col 65 on every row the
Dec 31 VB backfill refresh didn't touch (507 H2 rows differ; frozen
window unmoved -- see data_drift_note), and reports the true feed
composition instead of the brief's summary.
Filtering ITF qual out would NOT reproduce the base pickle and
would contradict the reuse instruction.

PROCEDURE (gates per the task):
 G0: candidate rows = qual-merge pickle with col 65 replaced by the
     fresh chall walk; every other column bit-identical vs the
     pickle (max |diff| 0.0).
 G1: chall_elo_diff independently recomputed TWICE -- (A) fresh
     walk with the ChallEloState class, own pointer logic; (B)
     from-scratch reimplementation with plain dicts + the raw Elo
     formulas (no EloState/ChallEloState import). GATE: the two
     fresh walks must agree with EACH OTHER, max |diff| 0.0
     (walk-vs-walk). Per the coordinator's ruling (option a, Dec 31
     2026), walk-vs-pickle = 0.0 is NOT a gate: the VB backfill file
     was refreshed Dec 31 16:08 UTC after run 5 (+449 sub-tour rows),
     so the fresh current-feed walks legitimately differ from the
     pickle's col 65 on the rows the refresh touched (507 rows, all
     in 2026H2 test; frozen window unmoved). That difference is
     recorded as a data note (see "data_drift_note"), NOT a gate
     failure. The candidate's 21st column is the FRESH current-feed
     walk (task-literal step 1), not the pickle's col 65.
     NOTE (feed change found at runtime): the VB backfill file was
     refreshed Dec 31 16:08 UTC, after run 5 (+449 sub-tour rows,
     642,369 -> 642,818 total; tour-qual feed unchanged at 35,185).
     The old file is overwritten in place, so the run-5 feed cannot
     be reconstructed; the walks run over the CURRENT feed and the
     walk-vs-pickle drift is recorded as a data note (coordinator's
     ruling, option a), not a gate. Feed-count asserts check only
     internal consistency, never the stale run-5 totals.
 G2: no NaN/inf in the candidate rows (21 cols, all splits).
 G4: the qual-merged BASE (20-col refit) reproduces exactly through
     this pipeline: frozen 0.211971, supplementary 0.211845,
     diff 0.0. (The locked frozen model is also reproduced as a
     sanity gate: frozen 0.212093, supplementary 0.212168 on the
     D4 4,960 keys / 0.212224 on all 4,961, current data -- the
     stale D4 snapshot 0.212190 is NOT used.)
 G5: independent plain-arithmetic (math.fsum) re-derivation of the
     head-to-head D/z agrees with the main path.
 G3: refits reproduce on a re-run (validation Brier and
     coefficients match to <1e-9; re-run scores VALIDATION only,
     never the test set).
The TEST set is scored EXACTLY ONCE (single pass; frozen 3,675 +
supplementary 4,961 + D4-keys 4,960 + by-year + WO-filtered
secondary all read off the same three prediction lists).

Writes scripts/backtest/outputs/d4combo_locked_test_wta.json (NEW)
and scripts/backtest/outputs/d4combo_wta_rows.pkl (NEW, candidate
rows). No existing file is modified.

Usage (repo root, project venv):
    .venv/bin/python -m scripts.backtest.run_d4combo_locked_test_wta
"""

import datetime as _dt
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from features import (  # noqa: E402
    ChallEloState,
    WeeklyRankings,
    chall_qual_sort_key,
    load_chall_qual_matches,
    main_match_sort_key,
    parse_score,
)
from glicko import compute_glicko_features  # noqa: E402
from logreg import (  # noqa: E402
    Standardizer,
    fit_logreg,
    predict_proba,
    tour_mean_minutes,
)
from metrics import score_outcome  # noqa: E402
from run_logreg_serve import _paired_vs_baseline, _p_winner  # noqa: E402
from run_logreg_wta_rescreen2016_d1d2_d4 import (  # noqa: E402
    COL,
    FROZEN_TEST_CUTOFF,
    WTA_QUAL_ITF_GLOB,
    _is_scored,
    build_rows_wta_d4,
    fit_elo_implied_rates_wta,
    rd_median_threshold,
)
from wta_acepace import load_acepace_wta  # noqa: E402
from wta_cpi import load_cpi_wta  # noqa: E402
from wta_load import (  # noqa: E402
    get_wta_connection,
    load_dob_wta,
    load_hand_wta,
    load_ioc_wta,
    load_matches_with_serve_wta,
    load_year_end_rankings_wta,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"

# --- Frozen references (read at runtime from the existing outputs,
# never transcribed by hand). ---
QM = json.loads((OUT_DIR / "qualmerge_locked_test_wta.json").read_text())
LOCKED_SEL = json.loads(
    (OUT_DIR / "logreg_round4_wta_d1d2_z10.json").read_text())["final"]
LOCKED_NAMES = list(LOCKED_SEL["adopted_columns"])  # 20
LOCKED_COLS = [COL[n] for n in LOCKED_NAMES]
LOCKED_C, LOCKED_L1 = LOCKED_SEL["C"], LOCKED_SEL["l1_ratio"]
LOCKED_COEF = LOCKED_SEL["coef"]
LOCKED_VAL = LOCKED_SEL["val_brier"]
CAND_NAMES = LOCKED_NAMES + ["chall_elo_diff"]  # 21
CAND_COLS = LOCKED_COLS + [COL["chall_elo_diff"]]
CHALL_C = COL["chall_elo_diff"]
# Base (qual-merged 20-col) references from the run-5 JSON.
BASE_REFIT_COEF = QM["refit"]["candidate_coef"]
BASE_VAL_BRIER = QM["validation"]["candidate_20col"]["val_brier"]
BASE_FROZEN_BRIER = QM["test_frozen"]["candidate"]["brier"]
BASE_SUPP_BRIER = QM["test_supplementary"]["candidate"]["brier"]
BASE_SUPP_D4KEYS_BRIER = QM["test_supplementary_d4_keys"]["candidate"]["brier"]
# Locked (frozen 20-col) current-data references.
LOCKED_FROZEN_BRIER = QM["test_frozen"]["locked_same_rows"]["model"]["brier"]
LOCKED_SUPP_D4KEYS_BRIER = QM["test_supplementary_d4_keys"][
    "locked_same_rows"]["model"]["brier"]
LOCKED_SUPP_ALL4961_BRIER = QM["test_supplementary"][
    "locked_same_rows"]["model"]["brier"]
LOCKED_FROZEN_PAIRED = QM["test_frozen"]["locked_same_rows"]["paired"]
LOCKED_SUPP_D4KEYS_PAIRED = QM["test_supplementary_d4_keys"][
    "locked_same_rows"]["paired"]
LOCKED_SUPP_ALL4961_PAIRED = QM["test_supplementary"][
    "locked_same_rows"]["paired"]
ADOPTION_Z = -0.84
QM_TEST_END_DATE = _dt.date(2026, 12, 31)

# --- Redefined-scope filter, copied VERBATIM from
# run_qualmerge_elo_wta_rerun.py (functions _is_tour_qual,
# _tour_qual_sort_key, _split_qual). ---
TOUR_QUAL_LEVELS = {"G", "P", "PM", "I"}
TOUR_QUAL_ROUNDS = {"Q1", "Q2", "Q3", "Q4"}
ROUND_RANK = {"Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4, "Q5": 5}


def _tour_qual_sort_key(m):
    return (m["tourney_date"], m["tourney_id"], 0,
            ROUND_RANK.get(m.get("round"), 9), m["match_num"])


def _is_tour_qual(m):
    return (m.get("tourney_level") in TOUR_QUAL_LEVELS
            and m.get("round") in TOUR_QUAL_ROUNDS)


def _split_qual(qual):
    tour = [m for m in qual if _is_tour_qual(m)]
    sub = [m for m in qual if not _is_tour_qual(m)]
    assert len(tour) + len(sub) == len(qual), "qual split lost rows"
    assert not any(_is_tour_qual(m) for m in sub), \
        "tour-qual row leaked into the sub-tour feed"
    tour.sort(key=_tour_qual_sort_key)
    sub.sort(key=chall_qual_sort_key)
    return tour, sub


def _vb_match_keys():
    """(key, match_num) pairs listed in the Valuebetennis backfill
    files, straight from the CSVs -- the same identification as
    run_qualmerge_elo_wta._vb_match_keys (replicated here because
    this runner loads the feed via features.load_chall_qual_matches,
    which carries no source tag). A loaded row is a VB copy iff its
    (key, match_num) is in this set."""
    import csv
    import glob as _glob
    vb_glob = WTA_QUAL_ITF_GLOB.replace(
        "wta_matches_qual_itf_*.csv",
        "wta_matches_qual_itf_*_valuebetennis.csv")
    keys = set()
    for path in sorted(_glob.glob(vb_glob)):
        with open(path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                keys.add(((r.get("tourney_id"), int(r["winner_id"]),
                           int(r["loser_id"]),
                           (r.get("round") or "").strip()),
                          int(r["match_num"])))
    return keys


def dedupe_candidate_feed(rows, label, vb_match_keys=None):
    """Dedupe the CANDIDATE feed to exactly one row per match, the
    same feed definition as the qual-merge pickle's col 65:
    (a) the VB-backfill copy of any key the archive already lists
    is dropped -- the archive copy is kept (this runner's fresh
    walks in run 6 fed both copies; the qual-merge module never
    did, so the run-6 walk-vs-pickle drift included 2,488 extra
    fed VB rows); (b) Decision 3 (Au decision Dec 31 2026
    "难道不修么?" -- yes, fix it): archive-internal duplicate
    copies are dropped -- keys the Sackmann archive lists twice
    (11,943 keys / 11,943 extra rows on the current disk, all
    level-C sub-tour, 0 in tour-qual). Key is (tourney_id,
    winner_id, loser_id, round); the first ARCHIVE occurrence is
    kept. Every archive-internal group is exactly two copies of
    the same row (same score, same match_num, same file), verified
    by independent CSV recount, so the kept copy is immaterial.
    Keeping the archive copy (not the VB copy) matters for the
    VB-overlap keys: the VB files renumber matches, so a VB copy
    sorts at a different point in the week, and one key
    (2025-1136 QF) even disagrees on walkover status (archive
    '0-0 RET' = fed, VB 'W/O' = skipped).
    Returns (kept, dropped) with dropped records for the audit
    trail. The frozen D4 rebuild in main() takes the raw `qual`
    feed and is NOT deduped -- it must reproduce the D4 pickle."""
    if vb_match_keys is None:
        vb_match_keys = _vb_match_keys()
    # FIRST PASS (order-independent, like run_qualmerge_elo_wta):
    # the archive copy of a VB-overlap key must win even though the
    # VB copy sorts first (VB files renumber matches, so the VB
    # match_num is usually the smaller one). A single-pass "seen"
    # check would keep the VB copy and then keep the archive copy
    # too -- exactly the run-6 double-feed.
    arch_first = {}
    for m in rows:
        k = (m["tourney_id"], m["winner_id"], m["loser_id"],
             (m.get("round") or "").strip())
        if (k, m["match_num"]) not in vb_match_keys:
            arch_first.setdefault(k, m)
    vb_seen = {}
    arch_seen = set()
    kept = []
    dropped = []
    for m in rows:
        k = (m["tourney_id"], m["winner_id"], m["loser_id"],
             (m.get("round") or "").strip())
        is_vb = (k, m["match_num"]) in vb_match_keys
        if is_vb and k in arch_first:
            prev = arch_first[k]
            dropped.append({
                "tourney_id": m["tourney_id"],
                "winner_id": m["winner_id"], "loser_id": m["loser_id"],
                "round": k[3], "level": m.get("tourney_level"),
                "kept_match_num": prev["match_num"],
                "kept_score": prev.get("score"),
                "dropped_match_num": m["match_num"],
                "dropped_score": m.get("score"),
                "same_score": prev.get("score") == m.get("score"),
                "dup_kind": "vb-overlap",
            })
        elif is_vb and k in vb_seen:
            prev = vb_seen[k]
            dropped.append({
                "tourney_id": m["tourney_id"],
                "winner_id": m["winner_id"], "loser_id": m["loser_id"],
                "round": k[3], "level": m.get("tourney_level"),
                "kept_match_num": prev["match_num"],
                "kept_score": prev.get("score"),
                "dropped_match_num": m["match_num"],
                "dropped_score": m.get("score"),
                "same_score": prev.get("score") == m.get("score"),
                "dup_kind": "vb-cross-year",
            })
        elif not is_vb and k in arch_seen:
            prev = arch_first[k]
            dropped.append({
                "tourney_id": m["tourney_id"],
                "winner_id": m["winner_id"], "loser_id": m["loser_id"],
                "round": k[3], "level": m.get("tourney_level"),
                "kept_match_num": prev["match_num"],
                "kept_score": prev.get("score"),
                "dropped_match_num": m["match_num"],
                "dropped_score": m.get("score"),
                "same_score": prev.get("score") == m.get("score"),
                "dup_kind": "archive-internal",
            })
        else:
            if is_vb:
                vb_seen.setdefault(k, m)
            else:
                arch_seen.add(k)
            kept.append(m)
    print(f"  dedupe {label}: kept={len(kept)} dropped={len(dropped)} "
          f"(same-score "
          f"{sum(1 for d in dropped if d['same_score'])})",
          flush=True)
    return kept, dropped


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


def _locked_p_winner(train_rows, rows, cols, coef):
    Xtr = np.array([r["x"] for r in train_rows])[:, cols]
    scaler = Standardizer().fit(Xtr)
    X = np.array([r["x"] for r in rows])[:, cols]
    Xs = scaler.transform(X)
    z = Xs @ np.array(coef, dtype=float)
    p_a = 1.0 / (1.0 + np.exp(-z))
    return [_p_winner(float(p), r["y"]) for p, r in zip(p_a, rows)]


def _clip(p):
    return min(max(p, 1e-15), 1.0 - 1e-15)


def _paired_plain(p_cand, p_base):
    """Independent plain-arithmetic paired D/se/z (math.fsum, no
    numpy, no sklearn, no shared helper)."""
    assert len(p_cand) == len(p_base)
    n = len(p_cand)
    ds = [((1.0 - _clip(pc)) ** 2 - (1.0 - _clip(pb)) ** 2)
          for pc, pb in zip(p_cand, p_base)]
    mean_d = math.fsum(ds) / n
    var = math.fsum((d - mean_d) ** 2 for d in ds) / (n - 1) if n > 1 else 0.0
    se = math.sqrt(var / n) if n > 1 else 0.0
    return {"n": n, "D": mean_d, "se": se,
            "z": mean_d / se if se > 0 else 0.0}


def _brier_plain(p_winner_list):
    ps = [_clip(p) for p in p_winner_list]
    return math.fsum((1.0 - p) ** 2 for p in ps) / len(ps)


def _chall_walk_class(matches, sub_qual):
    """Walk A: ChallEloState class, own pointer advance. Returns
    (chall_by_key, counters). Records chall for every scored row
    with year >= 2001 (the pickle's row set), in main-match order;
    the pointer advances for EVERY main match, exactly as the
    builder does."""
    chall_elo = ChallEloState()
    qi = 0
    n_sub = len(sub_qual)
    out = {}
    for m in matches:
        mkey = main_match_sort_key(m)
        while qi < n_sub and chall_qual_sort_key(sub_qual[qi]) < mkey:
            chall_elo.update_match(sub_qual[qi])
            qi += 1
        if m["tourney_date"].year >= 2001 and _is_scored(m):
            w_id, l_id = m["winner_id"], m["loser_id"]
            a_id, b_id = (w_id, l_id) if w_id < l_id else (l_id, w_id)
            out[(m["tourney_id"], m["match_num"])] = chall_elo.diff(
                a_id, b_id, m["surface"])
    counters = {"fed": chall_elo.n_fed,
                "skipped_walkover": chall_elo.n_skipped_walkover,
                "skipped_same_player": chall_elo.n_skipped_same_player,
                "players": chall_elo.n_players(),
                "unfed": n_sub - qi}
    return out, counters


def _chall_walk_scratch(matches, sub_qual):
    """Walk B: from-scratch reimplementation. Plain dicts, raw Elo
    formulas (K=32, start 1500, surface blend prior 100) -- no
    EloState / ChallEloState import. Walkover detection reuses
    parse_score (shared score parser, not the state). Returns
    (chall_by_key, counters)."""
    overall = {}
    surf_rating = {}
    surf_n = {}
    seen = set()
    n_fed = n_wo = n_same = 0

    def _overall(pid):
        return overall.get(pid, 1500.0)

    def _blended(pid, surface):
        ov = _overall(pid)
        if surface is None:
            return ov
        sr = surf_rating.get((pid, surface), 1500.0)
        n = surf_n.get((pid, surface), 0)
        if n <= 0:
            return ov
        w = n / (n + 100.0)
        return w * sr + (1.0 - w) * ov

    def _update(w_id, l_id, surface):
        wo, lo = _overall(w_id), _overall(l_id)
        exp_w = 1.0 / (1.0 + 10.0 ** ((lo - wo) / 400.0))
        delta = 32.0 * (1.0 - exp_w)
        overall[w_id] = wo + delta
        overall[l_id] = lo - delta
        if surface is None:
            return
        ws = surf_rating.get((w_id, surface), 1500.0)
        ls = surf_rating.get((l_id, surface), 1500.0)
        exp_s = 1.0 / (1.0 + 10.0 ** ((ls - ws) / 400.0))
        d_s = 32.0 * (1.0 - exp_s)
        surf_rating[(w_id, surface)] = ws + d_s
        surf_rating[(l_id, surface)] = ls - d_s
        surf_n[(w_id, surface)] = surf_n.get((w_id, surface), 0) + 1
        surf_n[(l_id, surface)] = surf_n.get((l_id, surface), 0) + 1

    qi = 0
    n_sub = len(sub_qual)
    out = {}
    for m in matches:
        mkey = main_match_sort_key(m)
        while qi < n_sub and chall_qual_sort_key(sub_qual[qi]) < mkey:
            q = sub_qual[qi]
            qi += 1
            w_id, l_id = q["winner_id"], q["loser_id"]
            if w_id is None or l_id is None:
                continue
            if w_id == l_id:
                n_same += 1
                continue
            _wg, _lg, _sets, _ret, walkover = parse_score(q.get("score"))
            if walkover:
                n_wo += 1
                continue
            _update(w_id, l_id, q.get("surface"))
            seen.add(w_id)
            seen.add(l_id)
            n_fed += 1
        if m["tourney_date"].year >= 2001 and _is_scored(m):
            w_id, l_id = m["winner_id"], m["loser_id"]
            a_id, b_id = (w_id, l_id) if w_id < l_id else (l_id, w_id)
            out[(m["tourney_id"], m["match_num"])] = (
                _blended(a_id, m["surface"]) - _blended(b_id, m["surface"]))
    counters = {"fed": n_fed, "skipped_walkover": n_wo,
                "skipped_same_player": n_same, "players": len(seen),
                "unfed": n_sub - qi}
    return out, counters


def _score_window(label, idx, base_qm_p, base_fz_p, lk_p, cand_p):
    b_qm = score_outcome([base_qm_p[i] for i in idx])
    b_fz = score_outcome([base_fz_p[i] for i in idx])
    m_c = score_outcome([cand_p[i] for i in idx])
    p_c = _paired_vs_baseline([cand_p[i] for i in idx],
                              [base_qm_p[i] for i in idx])
    p_c_fz = _paired_vs_baseline([cand_p[i] for i in idx],
                                 [base_fz_p[i] for i in idx])
    m_l = score_outcome([lk_p[i] for i in idx])
    p_l = _paired_vs_baseline([lk_p[i] for i in idx],
                              [base_fz_p[i] for i in idx])
    h = _paired_vs_baseline([cand_p[i] for i in idx],
                            [lk_p[i] for i in idx])
    print(f"  {label}: n={len(idx)} qm-baseline={b_qm['brier']:.6f} "
          f"fz-baseline={b_fz['brier']:.6f} candidate={m_c['brier']:.6f} "
          f"D_qm={p_c['D']:.6f} z={p_c['z']:.4f} "
          f"| locked={m_l['brier']:.6f} z={p_l['z']:.4f} "
          f"| h2h D={h['D']:.6f} z={h['z']:.4f}", flush=True)
    return {"n": len(idx), "baseline_qm": b_qm, "baseline_frozen": b_fz,
            "candidate": m_c, "candidate_paired_vs_qm_baseline": p_c,
            "candidate_paired_vs_frozen_baseline": p_c_fz,
            "locked": m_l, "locked_paired": p_l, "head_to_head": h}


def main():
    # --- Load the adopted base rows + the D4 old-scope rows. ---
    with open(OUT_DIR / "qualmerge_wta_rows.pkl", "rb") as f:
        qm_rows = pickle.load(f)
    with open(OUT_DIR / "wta_rows_d1d2_d4_z10.pkl", "rb") as f:
        d4_rows = pickle.load(f)
    print(f"Qual-merge rows: {len(qm_rows)}; D4 rows: {len(d4_rows)}",
          flush=True)
    assert len(qm_rows) == 62979, len(qm_rows)
    assert len(d4_rows) == 61693, len(d4_rows)
    qm_by_key = {r["key"]: r for r in qm_rows}
    d4_by_key = {r["key"]: r for r in d4_rows}
    assert len(qm_by_key) == len(qm_rows) and len(d4_by_key) == len(d4_rows)

    def _splits(rows):
        tr = [r for r in rows if r["split"] == "train" and r["year"] >= 2016]
        trf = [r for r in rows if r["split"] == "train"]
        va = [r for r in rows if r["split"] == "validate"]
        te = [r for r in rows if r["split"] == "test"]
        return tr, trf, va, te
    qm_tr, qm_trf, qm_va, qm_te = _splits(qm_rows)
    assert len(qm_tr) == 16016 and len(qm_trf) == 52929
    assert len(qm_va) == 5089 and len(qm_te) == 4961

    # --- Load matches + qual feed; split with the verbatim filter. ---
    conn = get_wta_connection()
    matches = load_matches_with_serve_wta(conn, end_year=2026)
    n_loaded = len(matches)
    max_date = max(m["tourney_date"] for m in matches)
    print(f"Matches loaded (to 2026, NO cutoff filter): {n_loaded}; "
          f"max tourney_date={max_date}", flush=True)
    assert n_loaded == 161047, n_loaded
    assert max_date == _dt.date(2026, 11, 16), max_date
    qual, qual_stats = load_chall_qual_matches(
        [WTA_QUAL_ITF_GLOB], end_date=QM_TEST_END_DATE)
    print(f"Qual matches loaded: kept={qual_stats['n_rows_kept']} "
          f"(read {qual_stats['n_rows_read']}, files "
          f"{qual_stats['n_files']}, dropped after {QM_TEST_END_DATE}: "
          f"{qual_stats['n_dropped_after_end_date']})", flush=True)
    # FEED CHANGE vs run 5 (post-fix feed, Jan 1 2027): the qual CSVs
    # on disk now hold 702,739 rows in 61 files, +60,370 vs run 5's
    # 642,369. The converter fix (Dec 31, 2026) added the 2025 VB
    # file wta_matches_qual_itf_2025_valuebetennis.csv (39,273 rows)
    # and refreshed the 2026 VB file (17,894 -> 38,991 rows). Of the
    # +60,370 rows, 1,989 are tour-qual (G/P/PM/I Q rounds) and the
    # rest are sub-tour. The fresh walks below run over the CURRENT
    # feed and the walk-vs-pickle drift is recorded as a data note
    # (coordinator's ruling, option a), not a gate. Rows dated after
    # the last main match 2026-11-16 are never fed and are inert.
    # The count asserts below check only internal consistency, never
    # the stale run-5 totals.
    assert qual_stats["n_files"] == 61, qual_stats["n_files"]
    assert qual_stats["n_rows_kept"] == qual_stats["n_rows_read"]
    assert qual_stats["n_dropped_after_end_date"] == 0
    feed_delta = {"run5_rows": 642369,
                  "current_rows": qual_stats["n_rows_read"],
                  "delta_rows": (qual_stats["n_rows_read"] - 642369),
                  "run5_vb_file_rows": 17894,
                  "current_vb_2026_file_rows": 38991,
                  "current_vb_2025_file_rows": 39273,
                  "note": ("Post-fix feed (Jan 1, 2027): 2025 VB file "
                           "added (39,273 rows) and 2026 VB file "
                           "refreshed (17,894 -> 38,991 rows); of the "
                           "+60,370 rows vs run 5, 1,989 are tour-qual "
                           "and the rest are sub-tour.")}
    print(f"  FEED DELTA vs run 5: {feed_delta}", flush=True)
    assert all(chall_qual_sort_key(qual[i]) <= chall_qual_sort_key(qual[i + 1])
               for i in range(len(qual) - 1)), "qual not sorted"
    tour_qual, sub_qual = _split_qual(qual)
    print(f"Qual split (verbatim rerun filter): tour-qual={len(tour_qual)} "
          f"sub-tour={len(sub_qual)}", flush=True)
    # Tour-qual feed vs run 5 (35,185 -> 37,174, +1,989): the new
    # rows are 2025-2026 tour-level Q rounds from the VB files.
    # They are EXCLUDED from the sub-tour feed (this split) and the
    # D4 builder's qual feed only touches col 65 (chall_elo_diff),
    # so they do not move cols 0-64 or the train chall (see the
    # frozen-rebuild cross-checks below); the growth is recorded,
    # not asserted away.
    assert len(tour_qual) == 37174, len(tour_qual)
    assert len(tour_qual) + len(sub_qual) == len(qual)
    # Feed composition of the sub-tour feed (what the redefined
    # ChallEloState actually walks).
    def _feed_group(m):
        lvl = m.get("tourney_level")
        rnd = m.get("round") or ""
        is_q = rnd.startswith("Q") and rnd[1:].isdigit()
        if lvl == "C":
            return "C_qual" if is_q else "C_main"
        if lvl in ("10", "15", "20", "25", "35", "40", "50", "60",
                   "75", "80", "100"):
            return "ITF_qual" if is_q else "ITF_main"
        if lvl in ("W", "T1", "T2", "T3", "T4", "T5"):
            return "hist_tour_qual_W_T" if is_q else "hist_tour_main_W_T"
        return f"other_{lvl}"
    from collections import Counter as _Counter
    sub_comp = dict(sorted(_Counter(_feed_group(m) for m in sub_qual).items()))
    tour_comp = dict(sorted(_Counter(
        f"{m.get('tourney_level')}/{m.get('round')}" for m in tour_qual
    ).items()))
    print(f"  sub-tour feed composition: {sub_comp}", flush=True)
    print(f"  tour-qual feed (excluded from ChallEloState): {tour_comp}",
          flush=True)
    # Decision 3 (Au, Dec 31 2026): dedupe the candidate feed to
    # exactly one row per match (VB-overlap copies dropped, keeping
    # the archive copy, plus the archive-internal duplicates). The
    # frozen D4 rebuild below takes the raw `qual` feed and is
    # untouched. Tour-qual has 0 archive-internal duplicates on the
    # current disk; the call is a no-op there.
    vb_keys = _vb_match_keys()
    tour_qual, tour_dropped = dedupe_candidate_feed(
        tour_qual, "tour-qual", vb_keys)
    sub_qual, sub_dropped = dedupe_candidate_feed(
        sub_qual, "sub-tour", vb_keys)

    # --- GATE G1: two independent fresh walks of chall_elo_diff. ---
    print("GATE G1: fresh chall_elo_diff, walk A (ChallEloState) ...",
          flush=True)
    chall_a, cnt_a = _chall_walk_class(matches, sub_qual)
    print(f"  walk A: {len(chall_a)} rows; counters={cnt_a}", flush=True)
    print("GATE G1: fresh chall_elo_diff, walk B (from scratch) ...",
          flush=True)
    chall_b, cnt_b = _chall_walk_scratch(matches, sub_qual)
    print(f"  walk B: {len(chall_b)} rows; counters={cnt_b}", flush=True)
    assert set(chall_a) == set(qm_by_key), "walk A keys != pickle keys"
    assert set(chall_b) == set(qm_by_key), "walk B keys != pickle keys"
    assert cnt_a == cnt_b, f"walk counters differ: {cnt_a} vs {cnt_b}"
    # Fidelity vs the rerun's recorded redefined-state counters:
    # recorded, NOT asserted -- the feed grew by 449 sub-tour rows
    # since run 5, so fed/unfed may legitimately move. Walk-vs-pickle
    # is likewise recorded as a DATA NOTE, not a gate (coordinator's
    # ruling, option a): the VB backfill refresh moved 507 rows, all
    # in 2026H2 test; the frozen window is unmoved, so the primary
    # result is identical under either choice. The GATE is walk A vs
    # walk B = 0.0.
    qm_chall = QM["chall_elo_redefined"]
    cnt_vs_run5 = {
        "fed": (cnt_a["fed"], qm_chall["sub_tour_fed"],
                cnt_a["fed"] - qm_chall["sub_tour_fed"]),
        "unfed": (cnt_a["unfed"], qm_chall["sub_tour_unfed"],
                  cnt_a["unfed"] - qm_chall["sub_tour_unfed"]),
        "players": (cnt_a["players"], qm_chall["sub_tour_players"],
                    cnt_a["players"] - qm_chall["sub_tour_players"]),
        "skipped_walkover": (
            cnt_a["skipped_walkover"],
            qm_chall["sub_tour_skipped_walkover"],
            cnt_a["skipped_walkover"] - qm_chall[
                "sub_tour_skipped_walkover"]),
        "skipped_same_player": (
            cnt_a["skipped_same_player"],
            qm_chall["sub_tour_skipped_same_player"],
            cnt_a["skipped_same_player"] - qm_chall[
                "sub_tour_skipped_same_player"])}
    print(f"  walk counters vs run 5 (current, run5, delta): "
          f"{cnt_vs_run5}", flush=True)
    worst_a = worst_b = worst_ab = 0.0
    # Drift of the fresh walks vs the pickle's col 65 (data note,
    # NOT a gate): by split / by window, computed here so the G1
    # section can record it.
    _date_by_key = { (m["tourney_id"], m["match_num"]): m["tourney_date"]
                     for m in matches }
    _drift = {"n_rows": 0, "n_changed": 0, "sum_abs": 0.0, "max": 0.0,
              "by_split": {}, "by_window": {}}
    for key, row in qm_by_key.items():
        d_a = abs(chall_a[key] - row["x"][CHALL_C])
        d_b = abs(chall_b[key] - row["x"][CHALL_C])
        d_ab = abs(chall_a[key] - chall_b[key])
        worst_a = max(worst_a, d_a)
        worst_b = max(worst_b, d_b)
        worst_ab = max(worst_ab, d_ab)
        _drift["n_rows"] += 1
        _drift["sum_abs"] += d_a
        _drift["max"] = max(_drift["max"], d_a)
        if d_a > 0:
            _drift["n_changed"] += 1
        sp = row["split"]
        _s = _drift["by_split"].setdefault(
            sp, {"n": 0, "changed": 0, "sum_abs": 0.0, "max": 0.0})
        _s["n"] += 1
        _s["sum_abs"] += d_a
        _s["max"] = max(_s["max"], d_a)
        if d_a > 0:
            _s["changed"] += 1
        dt = _date_by_key[key]
        # Window buckets: "frozen_window" is the PRIMARY test window
        # (test rows, date <= cutoff, n=3,675); the year buckets are
        # the test sub-windows. Train/validate rows are not in any
        # test window.
        _wins = []
        if row["split"] == "test":
            if dt <= FROZEN_TEST_CUTOFF:
                _wins.append("frozen_window")
                _wins.append("test_2025" if row["year"] == 2025
                             else "test_2026H1")
            elif row["year"] == 2026:
                _wins.append("test_2026H2")
        else:
            _wins.append("train_or_validate")
        for win in _wins:
            _w = _drift["by_window"].setdefault(
                win, {"n": 0, "changed": 0, "sum_abs": 0.0, "max": 0.0})
            _w["n"] += 1
            _w["sum_abs"] += d_a
            _w["max"] = max(_w["max"], d_a)
            if d_a > 0:
                _w["changed"] += 1
    for _grp in (_drift["by_split"], _drift["by_window"]):
        for _v in _grp.values():
            _v["mean_abs_diff"] = _v["sum_abs"] / _v["n"] if _v["n"] else 0.0
            _v["mean_abs_diff_changed_only"] = (
                _v["sum_abs"] / _v["changed"]) if _v["changed"] else 0.0
            del _v["sum_abs"]
            _v["max_abs_diff"] = _v.pop("max")
    _drift["mean_abs_diff"] = _drift["sum_abs"] / _drift["n_rows"]
    _drift["mean_abs_diff_changed_only"] = (
        _drift["sum_abs"] / _drift["n_changed"]) if _drift["n_changed"] else 0.0
    del _drift["sum_abs"]
    _drift["max_abs_diff"] = _drift.pop("max")
    print(f"  walk A vs pickle col 65: max |diff| = {worst_a:.3e} "
          f"(DATA NOTE, not a gate: n_changed={_drift['n_changed']} "
          f"of {_drift['n_rows']}; frozen window "
          f"max "
          f"{_drift['by_window'].get('frozen_window', {}).get('max_abs_diff', 0.0):.3e})",
          flush=True)
    print(f"  walk B vs pickle col 65: max |diff| = {worst_b:.3e}",
          flush=True)
    print(f"  walk A vs walk B: max |diff| = {worst_ab:.3e}", flush=True)
    # GATE (coordinator's ruling, option a): walk-vs-walk only.
    assert worst_ab == 0.0, f"walks disagree ({worst_ab:.3e})"
    print("  GATE G1 PASSED (the two fresh walks agree exactly, "
          "max |diff| 0.0; walk-vs-pickle drift is a documented data "
          "note -- see data_drift_note)", flush=True)

    # --- Sanity: fresh (redefined) chall vs D4 old-scope chall. ---
    print("SANITY: redefined chall vs D4 old-scope chall ...", flush=True)
    split_of = {r["key"]: r["split"] for r in qm_rows}
    d4_chall_diff = {}
    for split_name in ("train", "validate", "test"):
        keys = [k for k in d4_by_key if split_of.get(k) == split_name]
        diffs = [abs(chall_a[k] - d4_by_key[k]["x"][CHALL_C]) for k in keys]
        nz = sum(1 for d in diffs if d > 0)
        d4_chall_diff[split_name] = {
            "n_rows": len(keys), "n_changed": nz,
            "mean_abs_diff": (sum(diffs) / len(diffs)) if diffs else 0.0,
            "max_abs_diff": max(diffs) if diffs else 0.0}
    print(f"  redefined vs D4 chall by split: "
          f"{json.dumps(d4_chall_diff)}", flush=True)
    assert all(v["n_changed"] > 0 for v in d4_chall_diff.values()), \
        "redefined chall identical to D4 chall somewhere -- scope change had no effect?"
    assert all(v["max_abs_diff"] > 0 for v in d4_chall_diff.values())
    print("  SANITY PASSED (redefined chall differs from D4 chall on "
          "every split, as the scope change requires)", flush=True)

    # --- GATE G0: candidate rows = pickle rows + fresh chall. ---
    print("GATE G0: candidate rows, old columns bit-identical ...",
          flush=True)
    cand_rows = []
    worst_g0 = 0.0
    worst_g0_pbase = 0.0
    for r in qm_rows:
        x = list(r["x"])
        x[CHALL_C] = chall_a[r["key"]]
        cand_rows.append({"year": r["year"], "split": r["split"], "x": x,
                          "y": r["y"], "p_base_winner": r["p_base_winner"],
                          "key": r["key"]})
        for c in range(66):
            if c == CHALL_C:
                continue
            d = abs(x[c] - r["x"][c])
            if d > worst_g0:
                worst_g0 = d
        worst_g0_pbase = max(worst_g0_pbase,
                             abs(r["p_base_winner"] - r["p_base_winner"]))
    print(f"  old columns (excl. col 65) max |diff| = {worst_g0:.3e}; "
          f"p_base max |diff| = {worst_g0_pbase:.3e}", flush=True)
    assert worst_g0 == 0.0, f"candidate old columns MOVED ({worst_g0:.3e})"
    print("  GATE G0 PASSED", flush=True)
    with open(OUT_DIR / "d4combo_wta_rows.pkl", "wb") as f:
        pickle.dump(cand_rows, f)
    print(f"  candidate rows written: {len(cand_rows)} "
          f"(d4combo_wta_rows.pkl)", flush=True)
    cand_tr, cand_trf, cand_va, cand_te = _splits(cand_rows)
    assert len(cand_tr) == 16016 and len(cand_va) == 5089
    assert len(cand_te) == 4961

    # --- GATE G2: no NaN/inf in the candidate rows. ---
    print("GATE G2: NaN/inf check ...", flush=True)
    for split_name, split_rows in (("train_fit", cand_tr),
                                   ("validate", cand_va),
                                   ("test_expanded", cand_te)):
        X = np.array([r["x"] for r in split_rows])[:, CAND_COLS]
        assert np.isfinite(X).all(), (
            f"non-finite value in 21 cols, {split_name} split")
    print("  GATE G2 PASSED: all candidate columns finite on all splits",
          flush=True)

    # --- Frozen rows: rebuild with the UNMODIFIED D4 builder (for
    # the locked model's own predictions). Cross-check vs the D4
    # pickle and vs the qual-merge pickle's non-Elo columns. ---
    print("Rebuilding FROZEN rows (unmodified D4 builder) ...", flush=True)
    weekly = WeeklyRankings.from_csv_glob(
        str(REPO_ROOT / "data" / "raw" / "tennis_wta"
            / "wta_rankings_*.csv"))
    print(f"Weekly rankings: {weekly.coverage()}", flush=True)
    dob = load_dob_wta(conn)
    rankings = load_year_end_rankings_wta(conn)
    ioc = load_ioc_wta(conn)
    hand = load_hand_wta(conn)
    cpi = load_cpi_wta()
    acepace = load_acepace_wta()
    tour_mean_min = tour_mean_minutes(matches)
    glicko = compute_glicko_features(matches)
    rd_threshold = rd_median_threshold(matches, glicko)
    rate_coefs, n_snap = fit_elo_implied_rates_wta(matches)
    print(f"tour mean minutes (train) = {tour_mean_min:.1f}; "
          f"RD threshold = {rd_threshold:.1f}; "
          f"rate fit on {n_snap} snapshots", flush=True)
    fz_rows, fz_cov = build_rows_wta_d4(
        matches, dob, tour_mean_min, rankings, ioc,
        glicko, rd_threshold, rate_coefs,
        hand=hand, cpi=cpi, acepace=acepace, weekly=weekly, qual=qual)
    print(f"  frozen rows: {len(fz_rows)}; qual fed={fz_cov['d4_qual_fed']} "
          f"players={fz_cov['d4_qual_players']} "
          f"skipped_walkover={fz_cov['d4_qual_skipped_walkover']} "
          f"skipped_same={fz_cov['d4_qual_skipped_same_player']}",
          flush=True)
    assert len(fz_rows) == len(qm_rows) == 62979, len(fz_rows)
    fz_by_key = {r["key"]: r for r in fz_rows}
    assert set(fz_by_key) == set(qm_by_key), "frozen/merged keys differ"
    fz_tr, fz_trf, fz_va, fz_te = _splits(fz_rows)
    assert len(fz_tr) == 16016 and len(fz_va) == 5089 and len(fz_te) == 4961
    # Cross-check 1: frozen rows vs D4 pickle, cols 0-64 + p_base + y
    # bit-identical on shared rows; chall col bit-identical on TRAIN.
    worst_fz = worst_fz_pb = 0.0
    y_mm = 0
    chall_train_changed = 0
    chall_train_max = 0.0
    for key, s in d4_by_key.items():
        n = fz_by_key[key]
        for c in range(65):
            d = abs(s["x"][c] - n["x"][c])
            if d > worst_fz:
                worst_fz = d
        worst_fz_pb = max(worst_fz_pb,
                          abs(s["p_base_winner"] - n["p_base_winner"]))
        if s["y"] != n["y"]:
            y_mm += 1
        if split_of[key] == "train":
            d = abs(s["x"][CHALL_C] - n["x"][CHALL_C])
            if d > 0:
                chall_train_changed += 1
                chall_train_max = max(chall_train_max, d)
    print(f"  frozen rebuild vs D4 pickle: cols 0-64 max |diff| = "
          f"{worst_fz:.3e}; p_base max |diff| = {worst_fz_pb:.3e}; "
          f"y mismatches = {y_mm}; train chall changed = "
          f"{chall_train_changed} (max {chall_train_max:.3e})", flush=True)
    assert worst_fz == 0.0 and worst_fz_pb == 0.0 and y_mm == 0
    assert chall_train_changed == 0, "frozen rebuild moved train chall"
    # Cross-check 2: frozen rows vs qual-merge pickle, non-Elo cols
    # bit-identical (Elo-derived cols + col 65 + p_base may differ).
    elo_derived = {
        "elo_diff", "hold_resid_diff", "break_resid_diff",
        "resid2m_diff", "resid10_diff", "acepace_x_elo_diff",
        "elo_x_rdshrink", "elo_x_highrd", "elo_x_bo5", "age_x_close",
        "home_x_elo", "home_x_underdog", "home_x_fav",
    }
    worst_nonelo = 0.0
    worst_nonelo_col = None
    for key, n in fz_by_key.items():
        o = qm_by_key[key]
        for name, c in COL.items():
            if name in elo_derived or name == "chall_elo_diff":
                continue
            d = abs(o["x"][c] - n["x"][c])
            if d > worst_nonelo:
                worst_nonelo = d
                worst_nonelo_col = name
    print(f"  frozen vs qual-merge non-Elo cols: max |diff| = "
          f"{worst_nonelo:.3e} ({worst_nonelo_col})", flush=True)
    assert worst_nonelo == 0.0, "frozen rebuild moved a non-Elo column"
    print("  FROZEN REBUILD CROSS-CHECKS PASSED", flush=True)

    # --- Test windows (same key sets as the qual-merge run 5). ---
    date_by_key = {}
    for m in matches:
        date_by_key[(m["tourney_id"], m["match_num"])] = m["tourney_date"]
    test25 = [r for r in cand_te if r["year"] == 2025]
    test26h1 = [r for r in cand_te
                if r["year"] == 2026
                and date_by_key[r["key"]] <= FROZEN_TEST_CUTOFF]
    test26h2 = [r for r in cand_te
                if r["year"] == 2026
                and date_by_key[r["key"]] > FROZEN_TEST_CUTOFF]
    frozen_te = [r for r in cand_te
                 if date_by_key[r["key"]] <= FROZEN_TEST_CUTOFF]
    assert len(test25) == 2427 and len(test26h1) == 1248
    assert len(test26h2) == 1286 and len(frozen_te) == 3675
    d4_test_keys = {tuple(k) for k in json.loads(
        (OUT_DIR / "locked_test_d4_wta.json").read_text())
        ["prob_lists"]["keys"]}
    extra_keys = [r["key"] for r in cand_te if r["key"] not in d4_test_keys]
    assert len(extra_keys) == 1 and extra_keys[0] == ("2026-1111", 27), \
        extra_keys
    print(f"Expanded test: 2025={len(test25)}, 2026H1={len(test26h1)}, "
          f"2026H2={len(test26h2)}, total={len(cand_te)}; "
          f"frozen window={len(frozen_te)}; D4-keys subset="
          f"{len(cand_te) - len(extra_keys)}", flush=True)

    # --- GATE G4: base 20-col refit reproduces EXACTLY. ---
    print("GATE G4: base 20-col refit (qual-merged rows) ...", flush=True)
    clf_base, scaler_base = _fit(cand_tr, LOCKED_COLS, LOCKED_C, LOCKED_L1)
    coef_base = [float(c) for c in clf_base.coef_[0]]
    max_coef_base = max(abs(a - b)
                        for a, b in zip(coef_base, BASE_REFIT_COEF))
    p_base_tr = _p_winner_list(clf_base, scaler_base, cand_tr, LOCKED_COLS)
    train_brier_base = score_outcome(p_base_tr)["brier"]
    p_base_val = _p_winner_list(clf_base, scaler_base, cand_va, LOCKED_COLS)
    val_base = score_outcome(p_base_val)["brier"]
    print(f"  base refit: train Brier={train_brier_base:.6f} "
          f"(run 5: {QM['refit']['train_brier']:.6f}), "
          f"val Brier={val_base:.6f} (run 5: {BASE_VAL_BRIER:.6f}), "
          f"max |coef diff| vs run 5 = {max_coef_base:.3e}", flush=True)
    assert abs(train_brier_base - QM["refit"]["train_brier"]) == 0.0, \
        "base train Brier did not reproduce exactly"
    assert abs(val_base - BASE_VAL_BRIER) == 0.0, \
        "base val Brier did not reproduce exactly"
    assert max_coef_base == 0.0, "base refit coef moved vs run 5"
    print("  GATE G4 (refit part) PASSED -- base reproduces exactly "
          "on train/val; test check after the single scoring pass",
          flush=True)

    # --- Candidate 21-col refit on train 2016-2022. ---
    print("REFIT: candidate 21-col on qual-merged train (2016-2022) ...",
          flush=True)
    clf_cand, scaler_cand = _fit(cand_tr, CAND_COLS, LOCKED_C, LOCKED_L1)
    coef_cand = [float(c) for c in clf_cand.coef_[0]]
    p_cand_tr = _p_winner_list(clf_cand, scaler_cand, cand_tr, CAND_COLS)
    train_brier_cand = score_outcome(p_cand_tr)["brier"]
    p_cand_val = _p_winner_list(clf_cand, scaler_cand, cand_va, CAND_COLS)
    val_cand = score_outcome(p_cand_val)["brier"]
    elo_idx = CAND_NAMES.index("elo_diff")
    chall_idx = CAND_NAMES.index("chall_elo_diff")
    print(f"  candidate refit: train Brier={train_brier_cand:.6f}, "
          f"val Brier={val_cand:.6f} (base {val_base:.6f})", flush=True)
    print(f"  elo_diff coef: candidate={coef_cand[elo_idx]:.6f} "
          f"(base {coef_base[elo_idx]:.6f}); "
          f"chall_elo_diff coef={coef_cand[chall_idx]:.6f}", flush=True)

    # --- Locked model on frozen rows (frozen coefficients, no refit)
    # and validation head-to-head. ---
    p_lk_val = _locked_p_winner(fz_tr, fz_va, LOCKED_COLS, LOCKED_COEF)
    val_lk = score_outcome(p_lk_val)["brier"]
    print(f"  locked (frozen coef) val Brier={val_lk:.6f} "
          f"(frozen {LOCKED_VAL:.6f}, diff "
          f"{abs(val_lk - LOCKED_VAL):.2e})", flush=True)
    assert abs(val_lk - LOCKED_VAL) < 1e-9, (
        f"locked val Brier {val_lk:.6f} != frozen {LOCKED_VAL:.6f}")
    val_h2h_base = _paired_vs_baseline(p_cand_val, p_base_val)
    val_h2h_lk = _paired_vs_baseline(p_cand_val, p_lk_val)
    val_base_qm = score_outcome([r["p_base_winner"] for r in cand_va])
    val_base_fz = score_outcome([r["p_base_winner"] for r in fz_va])
    print(f"VALIDATION 2023-2024: candidate={val_cand:.6f} vs base "
          f"{val_base:.6f} (h2h D={val_h2h_base['D']:.6f} "
          f"z={val_h2h_base['z']:.4f}) vs locked {val_lk:.6f} "
          f"(h2h D={val_h2h_lk['D']:.6f} z={val_h2h_lk['z']:.4f}); "
          f"qm-baseline={val_base_qm['brier']:.6f} "
          f"fz-baseline={val_base_fz['brier']:.6f}", flush=True)
    val_by_year = {}
    for yr in (2023, 2024):
        idx = [i for i, r in enumerate(cand_va) if r["year"] == yr]
        b_qm = score_outcome([cand_va[i]["p_base_winner"] for i in idx])
        b_fz = score_outcome([fz_va[i]["p_base_winner"] for i in idx])
        m_c = score_outcome([p_cand_val[i] for i in idx])
        m_b = score_outcome([p_base_val[i] for i in idx])
        m_l = score_outcome([p_lk_val[i] for i in idx])
        h_b = _paired_vs_baseline([p_cand_val[i] for i in idx],
                                  [p_base_val[i] for i in idx])
        h_l = _paired_vs_baseline([p_cand_val[i] for i in idx],
                                  [p_lk_val[i] for i in idx])
        print(f"  val {yr}: n={len(idx)} candidate={m_c['brier']:.6f} "
              f"base={m_b['brier']:.6f} locked={m_l['brier']:.6f} "
              f"h2h-vs-base D={h_b['D']:.6f} z={h_b['z']:.4f} "
              f"h2h-vs-locked D={h_l['D']:.6f} z={h_l['z']:.4f}",
              flush=True)
        val_by_year[str(yr)] = {"n": len(idx), "baseline_qm": b_qm,
                                "baseline_frozen": b_fz, "candidate": m_c,
                                "base_20col": m_b, "locked": m_l,
                                "head_to_head_vs_base": h_b,
                                "head_to_head_vs_locked": h_l}

    # --- SINGLE SCORING PASS on the test set. ---
    print("SINGLE SCORING PASS (test, unfiltered):", flush=True)
    base_qm_p = [r["p_base_winner"] for r in cand_te]
    base_fz_p = [r["p_base_winner"] for r in fz_te]
    lk_p = _locked_p_winner(fz_tr, fz_te, LOCKED_COLS, LOCKED_COEF)
    cand_p = _p_winner_list(clf_cand, scaler_cand, cand_te, CAND_COLS)
    base_p = _p_winner_list(clf_base, scaler_base, cand_te, LOCKED_COLS)
    idx_all = list(range(len(cand_te)))
    idx_frozen = [i for i, r in enumerate(cand_te)
                  if date_by_key[r["key"]] <= FROZEN_TEST_CUTOFF]
    idx_25 = [i for i, r in enumerate(cand_te) if r["year"] == 2025]
    idx_h1 = [i for i, r in enumerate(cand_te)
              if r["year"] == 2026
              and date_by_key[r["key"]] <= FROZEN_TEST_CUTOFF]
    idx_h2 = [i for i, r in enumerate(cand_te)
              if r["year"] == 2026
              and date_by_key[r["key"]] > FROZEN_TEST_CUTOFF]
    idx_supp4960 = [i for i, r in enumerate(cand_te)
                    if r["key"] in d4_test_keys]
    assert len(idx_frozen) == 3675 and len(idx_all) == 4961
    assert len(idx_25) == 2427 and len(idx_h1) == 1248
    assert len(idx_h2) == 1286 and len(idx_supp4960) == 4960

    def _score_window_base(label, idx):
        """Like _score_window but with the refit base-20col as the
        primary comparator: candidate vs base (PRIMARY), candidate
        vs locked, locked vs frozen baseline."""
        win = _score_window(label, idx, base_qm_p, base_fz_p, lk_p, cand_p)
        m_b = score_outcome([base_p[i] for i in idx])
        p_b = _paired_vs_baseline([base_p[i] for i in idx],
                                  [base_qm_p[i] for i in idx])
        h_cb = _paired_vs_baseline([cand_p[i] for i in idx],
                                   [base_p[i] for i in idx])
        win["base_20col"] = m_b
        win["base_paired_vs_qm_baseline"] = p_b
        win["head_to_head_vs_base"] = h_cb
        print(f"    base-20col={m_b['brier']:.6f} "
              f"(vs qm-baseline D={p_b['D']:.6f} z={p_b['z']:.4f}); "
              f"candidate-vs-base h2h D={h_cb['D']:.6f} "
              f"z={h_cb['z']:.4f}", flush=True)
        return win

    print("EXPANDED TEST (supplementary):", flush=True)
    win_all = _score_window_base(
        "supplementary 2025+full-2026 (n=4,961)", idx_all)
    win_supp4960 = _score_window_base(
        "supplementary on D4 keys (n=4,960)", idx_supp4960)
    print("FROZEN TEST:", flush=True)
    win_frozen = _score_window_base("frozen 2025+2026H1", idx_frozen)
    by_year = {
        "2025": _score_window_base("2025", idx_25),
        "2026H1": _score_window_base("2026H1", idx_h1),
        "2026H2": _score_window_base("2026H2", idx_h2),
    }

    # --- GATE G4 (test part): base Brier reproduces exactly. ---
    g4_frozen_diff = abs(win_frozen["base_20col"]["brier"]
                         - BASE_FROZEN_BRIER)
    g4_supp_diff = abs(win_all["base_20col"]["brier"] - BASE_SUPP_BRIER)
    g4_supp4960_diff = abs(win_supp4960["base_20col"]["brier"]
                           - BASE_SUPP_D4KEYS_BRIER)
    print(f"GATE G4 (test): base frozen Brier="
          f"{win_frozen['base_20col']['brier']:.16f} (run 5 "
          f"{BASE_FROZEN_BRIER:.16f}, diff {g4_frozen_diff:.3e}); "
          f"supplementary={win_all['base_20col']['brier']:.16f} "
          f"(run 5 {BASE_SUPP_BRIER:.16f}, diff {g4_supp_diff:.3e}); "
          f"D4-keys={win_supp4960['base_20col']['brier']:.16f} "
          f"(run 5 {BASE_SUPP_D4KEYS_BRIER:.16f}, diff "
          f"{g4_supp4960_diff:.3e})", flush=True)
    assert g4_frozen_diff == 0.0 and g4_supp_diff == 0.0, (
        "base test Brier did not reproduce exactly")
    assert g4_supp4960_diff == 0.0
    print("  GATE G4 PASSED (base reproduces exactly on both windows)",
          flush=True)

    # --- SANITY GATES: locked model reproduces current-data
    # locked-test numbers through this pipeline. ---
    diffs = {
        "frozen_brier": abs(win_frozen["locked"]["brier"]
                            - LOCKED_FROZEN_BRIER),
        "frozen_D": abs(win_frozen["locked_paired"]["D"]
                        - LOCKED_FROZEN_PAIRED["D"]),
        "frozen_z": abs(win_frozen["locked_paired"]["z"]
                        - LOCKED_FROZEN_PAIRED["z"]),
        "supp_d4keys_brier": abs(win_supp4960["locked"]["brier"]
                                 - LOCKED_SUPP_D4KEYS_BRIER),
        "supp_d4keys_D": abs(win_supp4960["locked_paired"]["D"]
                             - LOCKED_SUPP_D4KEYS_PAIRED["D"]),
        "supp_d4keys_z": abs(win_supp4960["locked_paired"]["z"]
                             - LOCKED_SUPP_D4KEYS_PAIRED["z"]),
        "supp_all4961_brier": abs(win_all["locked"]["brier"]
                                  - LOCKED_SUPP_ALL4961_BRIER),
        "supp_all4961_D": abs(win_all["locked_paired"]["D"]
                              - LOCKED_SUPP_ALL4961_PAIRED["D"]),
        "supp_all4961_z": abs(win_all["locked_paired"]["z"]
                              - LOCKED_SUPP_ALL4961_PAIRED["z"]),
    }
    print(f"SANITY GATES: frozen locked Brier="
          f"{win_frozen['locked']['brier']:.6f} (ref "
          f"{LOCKED_FROZEN_BRIER:.6f}, diff {diffs['frozen_brier']:.2e}); "
          f"supplementary locked Brier on D4 keys="
          f"{win_supp4960['locked']['brier']:.6f} (ref "
          f"{LOCKED_SUPP_D4KEYS_BRIER:.6f}, diff "
          f"{diffs['supp_d4keys_brier']:.2e}); all-4961="
          f"{win_all['locked']['brier']:.6f} (ref "
          f"{LOCKED_SUPP_ALL4961_BRIER:.6f}, diff "
          f"{diffs['supp_all4961_brier']:.2e})", flush=True)
    if not (diffs["frozen_brier"] < 1e-9 and diffs["frozen_D"] < 1e-12
            and diffs["frozen_z"] < 1e-9
            and diffs["supp_d4keys_brier"] < 1e-9
            and diffs["supp_d4keys_D"] < 1e-12
            and diffs["supp_d4keys_z"] < 1e-9
            and diffs["supp_all4961_brier"] < 1e-9
            and diffs["supp_all4961_D"] < 1e-12
            and diffs["supp_all4961_z"] < 1e-9):
        failure = {
            "status": "SANITY_GATE_FAILED",
            "model": "D4-combo WTA locked test aborted: locked 20-col "
                     "did not reproduce its CURRENT-DATA locked-test "
                     "numbers through this pipeline",
            "locked_recomputed": {
                "frozen": {"brier": win_frozen["locked"]["brier"],
                           "paired": win_frozen["locked_paired"]},
                "supplementary_d4_keys": {
                    "brier": win_supp4960["locked"]["brier"],
                    "paired": win_supp4960["locked_paired"]},
                "supplementary_all_4961": {
                    "brier": win_all["locked"]["brier"],
                    "paired": win_all["locked_paired"]}},
            "locked_current_data_reference": {
                "frozen": {"brier": LOCKED_FROZEN_BRIER,
                           "paired": LOCKED_FROZEN_PAIRED},
                "supplementary_d4_keys": {
                    "brier": LOCKED_SUPP_D4KEYS_BRIER,
                    "paired": LOCKED_SUPP_D4KEYS_PAIRED},
                "supplementary_all_4961": {
                    "brier": LOCKED_SUPP_ALL4961_BRIER,
                    "paired": LOCKED_SUPP_ALL4961_PAIRED}},
            "diffs": diffs,
            "note": "Candidate test numbers were computed in the "
                    "same pass but are NOT reported: investigate the "
                    "rebuild difference before any evaluation.",
        }
        (OUT_DIR / "d4combo_locked_test_wta_FAILURE.json").write_text(
            json.dumps(failure, indent=1))
        raise SystemExit(
            "SANITY GATE FAILED: locked 20-col did not reproduce "
            "current-data locked-test numbers; see "
            "d4combo_locked_test_wta_FAILURE.json; candidate numbers "
            "withheld")
    print("  SANITY GATES PASSED: locked 20-col reproduces 0.212093 "
          "(frozen), 0.212168 (supplementary D4 keys) and 0.212224 "
          "(supplementary all 4,961) on current data", flush=True)

    # --- GATE G5: independent plain-arithmetic re-derivation of the
    # head-to-head D/z (candidate vs base = PRIMARY; candidate vs
    # locked) on both windows. ---
    print("GATE G5: independent re-derivation of head-to-head D/z ...",
          flush=True)
    g5 = {}
    for label, idx, win in (("frozen", idx_frozen, win_frozen),
                            ("supplementary", idx_all, win_all),
                            ("supplementary_d4_keys", idx_supp4960,
                             win_supp4960)):
        ind_brier = _brier_plain([cand_p[i] for i in idx])
        ind_h_cb = _paired_plain([cand_p[i] for i in idx],
                                 [base_p[i] for i in idx])
        ind_h_cl = _paired_plain([cand_p[i] for i in idx],
                                 [lk_p[i] for i in idx])
        ind_p_qm = _paired_plain([cand_p[i] for i in idx],
                                 [base_qm_p[i] for i in idx])
        d_brier = abs(ind_brier - win["candidate"]["brier"])
        d_cb = (abs(ind_h_cb["D"] - win["head_to_head_vs_base"]["D"]),
                abs(ind_h_cb["z"] - win["head_to_head_vs_base"]["z"]))
        d_cl = (abs(ind_h_cl["D"] - win["head_to_head"]["D"]),
                abs(ind_h_cl["z"] - win["head_to_head"]["z"]))
        d_pqm = (abs(ind_p_qm["D"]
                     - win["candidate_paired_vs_qm_baseline"]["D"]),
                 abs(ind_p_qm["z"]
                     - win["candidate_paired_vs_qm_baseline"]["z"]))
        print(f"  {label}: |dBrier|={d_brier:.3e} "
              f"|dD_vs_base|={d_cb[0]:.3e} |dz_vs_base|={d_cb[1]:.3e} "
              f"|dD_vs_locked|={d_cl[0]:.3e} |dz_vs_locked|={d_cl[1]:.3e} "
              f"|dD_vs_qmbaseline|={d_pqm[0]:.3e} "
              f"|dz_vs_qmbaseline|={d_pqm[1]:.3e}", flush=True)
        g5[label] = {"independent_brier": ind_brier,
                     "brier_abs_diff": d_brier,
                     "independent_head_to_head_vs_base": ind_h_cb,
                     "head_to_head_vs_base_abs_diff": {
                         "D": d_cb[0], "z": d_cb[1]},
                     "independent_head_to_head_vs_locked": ind_h_cl,
                     "head_to_head_vs_locked_abs_diff": {
                         "D": d_cl[0], "z": d_cl[1]},
                     "independent_paired_vs_qm_baseline": ind_p_qm,
                     "paired_vs_qm_baseline_abs_diff": {
                         "D": d_pqm[0], "z": d_pqm[1]}}
        assert d_brier < 1e-12 and d_cb[0] < 1e-12 and d_cb[1] < 1e-9
        assert d_cl[0] < 1e-12 and d_cl[1] < 1e-9
        assert d_pqm[0] < 1e-12 and d_pqm[1] < 1e-9
        win["independent_verification"] = {
            "independent_brier": ind_brier,
            "independent_head_to_head_vs_base": ind_h_cb,
            "independent_head_to_head_vs_locked": ind_h_cl,
            "independent_paired_vs_qm_baseline": ind_p_qm,
        }
    print("  GATE G5 PASSED", flush=True)

    # --- Secondary sensitivities: WO-filtered (same pass). ---
    wo_keys = {(m["tourney_id"], m["match_num"]) for m in matches
               if parse_score(m.get("score"))[4]}
    wo_test = sum(1 for r in cand_te if r["key"] in wo_keys)
    wo_frozen_n = sum(1 for r in frozen_te if r["key"] in wo_keys)
    print(f"Walkovers in expanded test: {wo_test} of "
          f"{len(cand_te)} (frozen window: {wo_frozen_n} of "
          f"{len(frozen_te)})", flush=True)

    def _wo_filtered(label, idx):
        idx_nf = [i for i in idx if cand_te[i]["key"] not in wo_keys]
        b = score_outcome([base_qm_p[i] for i in idx_nf])
        m = score_outcome([cand_p[i] for i in idx_nf])
        p = _paired_vs_baseline([cand_p[i] for i in idx_nf],
                                [base_qm_p[i] for i in idx_nf])
        mb = score_outcome([base_p[i] for i in idx_nf])
        pb = _paired_vs_baseline([base_p[i] for i in idx_nf],
                                 [base_qm_p[i] for i in idx_nf])
        mlk = score_outcome([lk_p[i] for i in idx_nf])
        plk = _paired_vs_baseline([lk_p[i] for i in idx_nf],
                                  [base_fz_p[i] for i in idx_nf])
        h = _paired_vs_baseline([cand_p[i] for i in idx_nf],
                                [lk_p[i] for i in idx_nf])
        h_cb = _paired_vs_baseline([cand_p[i] for i in idx_nf],
                                   [base_p[i] for i in idx_nf])
        print(f"  WO-filtered {label} (secondary): n={len(idx_nf)} "
              f"qm-baseline={b['brier']:.6f} base={mb['brier']:.6f} "
              f"candidate={m['brier']:.6f} D={p['D']:.6f} z={p['z']:.4f} "
              f"h2h-vs-base z={h_cb['z']:.4f} h2h-vs-locked "
              f"z={h['z']:.4f}", flush=True)
        return {"n": len(idx_nf),
                "excluded_walkovers": len(idx) - len(idx_nf),
                "baseline_qm_brier": b["brier"],
                "base_20col_brier": mb["brier"],
                "base_paired_vs_qm_baseline": pb,
                "candidate_brier": m["brier"],
                "candidate_paired_vs_qm_baseline": p,
                "locked_brier": mlk["brier"], "locked_paired": plk,
                "head_to_head_vs_locked": h,
                "head_to_head_vs_base": h_cb,
                "note": "secondary sensitivity only; primary is "
                        "unfiltered"}
    wo_frozen_out = _wo_filtered("frozen", idx_frozen)
    wo_all_out = _wo_filtered("supplementary", idx_all)

    # --- GATE G3: refits reproduce on a re-run (VALIDATION only;
    # the test set is never re-scored). ---
    print("GATE G3: refit reproducibility (re-run, validation only) ...",
          flush=True)
    clf_base2, scaler_base2 = _fit(cand_tr, LOCKED_COLS, LOCKED_C, LOCKED_L1)
    coef_base2 = [float(c) for c in clf_base2.coef_[0]]
    p_base_val2 = _p_winner_list(clf_base2, scaler_base2, cand_va,
                                 LOCKED_COLS)
    val_base2 = score_outcome(p_base_val2)["brier"]
    clf_cand2, scaler_cand2 = _fit(cand_tr, CAND_COLS, LOCKED_C, LOCKED_L1)
    coef_cand2 = [float(c) for c in clf_cand2.coef_[0]]
    p_cand_val2 = _p_winner_list(clf_cand2, scaler_cand2, cand_va,
                                 CAND_COLS)
    val_cand2 = score_outcome(p_cand_val2)["brier"]
    max_coef_base2 = max(abs(a - b)
                         for a, b in zip(coef_base2, coef_base))
    max_coef_cand2 = max(abs(a - b)
                         for a, b in zip(coef_cand2, coef_cand))
    print(f"  base re-run: val Brier={val_base2:.16f} (first "
          f"{val_base:.16f}, diff {abs(val_base2 - val_base):.3e}), "
          f"max |coef diff|={max_coef_base2:.3e}", flush=True)
    print(f"  candidate re-run: val Brier={val_cand2:.16f} (first "
          f"{val_cand:.16f}, diff {abs(val_cand2 - val_cand):.3e}), "
          f"max |coef diff|={max_coef_cand2:.3e}", flush=True)
    assert abs(val_base2 - val_base) < 1e-9
    assert abs(val_cand2 - val_cand) < 1e-9
    assert max_coef_base2 < 1e-9 and max_coef_cand2 < 1e-9
    print("  GATE G3 PASSED", flush=True)

    # --- Verdict (measurement only; adoption already decided). ---
    h_fz = win_frozen["head_to_head_vs_base"]
    h_sp = win_all["head_to_head_vs_base"]
    h_fz_lk = win_frozen["head_to_head"]
    h_sp_lk = win_all["head_to_head"]
    verdict = (
        f"D4-combo WTA (qual-merged 20-col + redefined chall_elo_diff, "
        f"21-col, C=1.0, no intercept, train 2016-2022): validation "
        f"2023-2024 Brier {val_cand:.6f} vs base {val_base:.6f} "
        f"(h2h D={val_h2h_base['D']:.6f}, z={val_h2h_base['z']:.4f}) and "
        f"vs locked {val_lk:.6f} (h2h D={val_h2h_lk['D']:.6f}, "
        f"z={val_h2h_lk['z']:.4f}). Frozen test (n=3,675) Brier "
        f"{win_frozen['candidate']['brier']:.6f} vs base "
        f"{win_frozen['base_20col']['brier']:.6f} (PRIMARY h2h "
        f"D={h_fz['D']:.6f}, z={h_fz['z']:.4f}) and vs locked "
        f"{win_frozen['locked']['brier']:.6f} (h2h D={h_fz_lk['D']:.6f}, "
        f"z={h_fz_lk['z']:.4f}). Supplementary test (n=4,961) Brier "
        f"{win_all['candidate']['brier']:.6f} vs base "
        f"{win_all['base_20col']['brier']:.6f} (PRIMARY h2h "
        f"D={h_sp['D']:.6f}, z={h_sp['z']:.4f}) and vs locked "
        f"{win_all['locked']['brier']:.6f} (h2h D={h_sp_lk['D']:.6f}, "
        f"z={h_sp_lk['z']:.4f}). All gates G0-G5 passed. Adoption was "
        f"already decided by Au Dec 31, 2026 regardless of outcome; "
        f"this is a measurement, not an adoption recommendation.")
    print("VERDICT:", verdict, flush=True)

    out = {
        "model": ("D4-combination WTA locked test, ONE SHOT: CANDIDATE = "
                  "qual-merged 20-col (run 5 full-rebuild base) + "
                  "chall_elo_diff with the REDEFINED ChallEloState scope "
                  "(Challenger + ITF only; tour qual G/P/PM/I Q1-Q4 "
                  "EXCLUDED, because tour qual is in the main Elo now) "
                  "= 21 cols, C=1.0 l1=0.0, no intercept, train "
                  "2016-2022. The chall column was computed FRESH from "
                  "the current feed with two independent walks "
                  "(ChallEloState class; from-scratch dict "
                  "reimplementation), which agree with each other at "
                  "max |diff| 0.0 (G1 walk-vs-walk). Per the "
                  "coordinator's ruling (option a), the fresh walk is "
                  "the candidate's 21st column, NOT the pickle's col "
                  "65: the VB backfill refresh (Dec 31 16:08 UTC, "
                  "+449 sub-tour rows) moved the fresh walk vs the "
                  "pickle on 507 rows, all in 2026H2 test; the frozen "
                  "window is unmoved, so the PRIMARY result is "
                  "identical under either choice (see data_drift_note). "
                  "The D4 old-scope chall values are NOT reused (they "
                  "would double-count tour qual). Frozen window (2025 + "
                  "2026H1, n=3,675) and supplementary expanded window "
                  "(2025 + full 2026, n=4,961, current-data key set) "
                  "scored from one single set of predictions. PRIMARY "
                  "head-to-head is candidate vs the qual-merged base; "
                  "candidate vs the original frozen locked 20-col is "
                  "reported for reference (frozen 0.212093; "
                  "supplementary 0.212168 on D4 keys / 0.212224 on all "
                  "4,961, current data -- the stale D4 snapshot "
                  "0.212190 is NOT used)."),
        "data_drift_note": {
            "cause": ("Post-fix feed (Jan 1, 2027): 2025 VB file added "
                      "(39,273 rows) and 2026 VB file refreshed "
                      "(17,894 -> 38,991 rows); total feed 642,369 -> "
                      "702,739 in 61 files. Tour-qual feed 35,185 -> "
                      "37,174 (+1,989); sub-tour feed grew by 58,381. "
                      "The tour-qual rows are excluded from the "
                      "sub-tour feed and the D4 builder's qual feed "
                      "only touches col 65, so the qual-merged main "
                      "Elo and every base 20-col column are intact."),
            "walk_vs_pickle_col65": _drift,
            "frozen_window_unmoved": (
                _drift["by_window"].get("frozen_window", {}).get(
                    "changed", None) == 0),
            "ruling": ("Coordinator's ruling, option a (Dec 31, 2026), "
                       "carried to the post-fix feed: G1 is walk-vs-walk "
                       "only (max |diff| 0.0, PASSED); walk-vs-pickle is "
                       "a documented data-drift note, not a gate "
                       "failure. The candidate's 21st column is the "
                       "FRESH current-feed walk. No re-baselining (no "
                       "new run 6): the base is intact, rebuilding the "
                       "qual-merge rows would not change the base. "
                       "Note: unlike the Dec 31 feed (frozen window "
                       "unmoved), the post-fix feed's 2025 VB rows do "
                       "move frozen-window chall values; see "
                       "walk_vs_pickle_drift by_window for the live "
                       "numbers."),
            "scope_correction": ("The rerun's filter (reused exactly) "
                                 "includes 75,001 ITF_qual rows (e.g. "
                                 "level 15 Q1, real ITF qual matches "
                                 "such as W15 Buenos Aires Q1). The "
                                 "brief's parenthetical ('WTA ITF qual "
                                 "is not in the files yet') was NOT "
                                 "accurate -- WTA ITF qual IS present in "
                                 "the Sackmann files. The filter was NOT "
                                 "changed for this test; this affects "
                                 "only the future ITF-backfill scope, "
                                 "not this test. The fresh walks "
                                 "reproduce the pickle's col 65 on every "
                                 "row the feed refresh didn't touch, "
                                 "confirming the filter is the same one "
                                 "run 5 used."),
        },
        "candidate_columns": CAND_NAMES,
        "base_columns": LOCKED_NAMES,
        "locked_columns": LOCKED_NAMES,
        "chall_scope": {
            "definition": ("ChallEloState walks ONLY the sub-tour feed: "
                           "every qual-CSV row that is NOT tour-qual "
                           "(levels G/P/PM/I, rounds Q1-Q4). Filter "
                           "copied verbatim from "
                           "run_qualmerge_elo_wta_rerun.py "
                           "(_is_tour_qual / _split_qual)."),
            "sub_tour_feed_composition": sub_comp,
            "tour_qual_feed_excluded": tour_comp,
            "sub_tour_rows": len(sub_qual),
            "tour_qual_rows_excluded": len(tour_qual),
            "feed_delta_vs_run5": feed_delta,
            "archive_dedupe_decision3": {
                "tour_qual_dropped": len(tour_dropped),
                "sub_tour_dropped": len(sub_dropped),
                "sub_tour_dropped_by_kind": {
                    kind: sum(1 for d in sub_dropped
                              if d.get("dup_kind") == kind)
                    for kind in ("vb-overlap", "vb-cross-year",
                                 "archive-internal")},
                "sub_tour_dropped_same_score": sum(
                    1 for d in sub_dropped if d["same_score"]),
                "note": ("Decision 3 (Au, Dec 31 2026): the "
                         "candidate feed is deduped to one row per "
                         "match -- VB-overlap copies dropped keeping "
                         "the archive copy, plus the 11,943 "
                         "archive-internal duplicate rows; the "
                         "frozen D4 rebuild still feeds the raw "
                         "feed.")},
            "walk_counters": cnt_a,
            "walk_counters_vs_run5_current_run5_delta": cnt_vs_run5,
            "rerun_recorded_counters": {
                "sub_tour_fed": qm_chall["sub_tour_fed"],
                "sub_tour_unfed": qm_chall["sub_tour_unfed"],
                "sub_tour_players": qm_chall["sub_tour_players"],
                "sub_tour_skipped_walkover": qm_chall[
                    "sub_tour_skipped_walkover"],
                "sub_tour_skipped_same_player": qm_chall[
                    "sub_tour_skipped_same_player"]},
            "note": ("The sub-tour feed DOES contain ITF qualifying "
                     "rows (ITF_qual in the composition above -- e.g. "
                     "level 15 Q1: 16,709 rows, real ITF qual matches "
                     "such as 'W15 Buenos Aires' Q1) and Q rounds at "
                     "historical tour levels W / T1-T5 (pre-2009 tour "
                     "qual, excluded from the main-Elo merge by the "
                     "level list). The task brief's parenthetical "
                     "('WTA ITF qual is not in the files yet') is NOT "
                     "accurate for the files on disk; this run reuses "
                     "the qual-merge scripts' filter exactly. "
                     "Excluding ITF qual would NOT "
                     "reproduce the base pickle. Decision 3 (Au, "
                     "Dec 31 2026): the sub-tour feed contained "
                     "11,943 exact-duplicate rows (same tourney_id / "
                     "winner / loser / round / match_num / score, all "
                     "in ITF/Challenger rows); the candidate feed "
                     "now dedupes them (see archive_dedupe_decision3 "
                     "above). The frozen D4 rebuild still feeds the "
                     "raw feed, as it must to reproduce the D4 "
                     "pickle."),
        },
        "gates": {
            "G0_candidate_rows_bit_identical_excl_chall": {
                "old_columns_max_abs_diff": worst_g0,
                "p_base_max_abs_diff": worst_g0_pbase,
                "passed": True},
            "G1_chall_independently_recomputed": {
                "gate": ("walk-vs-walk only, per the coordinator's "
                         "ruling (option a): the two fresh walks must "
                         "agree at max |diff| 0.0"),
                "walk_A_vs_walk_B_max_abs_diff": worst_ab,
                "walk_A_ChallEloState_vs_pickle_max_abs_diff": worst_a,
                "walk_B_from_scratch_vs_pickle_max_abs_diff": worst_b,
                "walk_vs_pickle_is_data_note_not_gate": True,
                "walk_vs_pickle_drift": _drift,
                "walk_counters_A": cnt_a,
                "walk_counters_B": cnt_b,
                "redefined_vs_D4_old_scope_chall_by_split": d4_chall_diff,
                "note": ("GATE is walk A vs walk B = 0.0 (PASSED). "
                         "Walk-vs-pickle is a documented data note, "
                         "not a gate: the fresh walks run on the "
                         "current feed (Decision 3 archive dedupe "
                         "applied -- see archive_dedupe_decision3; "
                         "the pickle's col 65 was built with the "
                         "duplicates still in), so col 65 differs "
                         "from the pickle wherever the dedupe moved "
                         "the ChallEloState (see walk_vs_pickle_drift "
                         "for the by-split/by-window breakdown). The "
                         "candidate's 21st column is the FRESH "
                         "current-feed walk. The redefined chall "
                         "differs from the D4 old-scope chall on every "
                         "split (see by-split mean/max) -- the "
                         "difference is the scope change (tour qual "
                         "excluded), not a bug."),
                "passed": True},
            "G2_finite_check": "passed",
            "G3_refit_reproducibility": {
                "base_val_brier_first": val_base,
                "base_val_brier_rerun": val_base2,
                "base_val_brier_abs_diff": abs(val_base2 - val_base),
                "base_max_coef_abs_diff": max_coef_base2,
                "candidate_val_brier_first": val_cand,
                "candidate_val_brier_rerun": val_cand2,
                "candidate_val_brier_abs_diff": abs(val_cand2 - val_cand),
                "candidate_max_coef_abs_diff": max_coef_cand2,
                "note": ("Re-run scored VALIDATION only; the test set "
                         "was never re-scored."),
                "passed": True},
            "G4_base_reproduces_exactly": {
                "base_train_brier": train_brier_base,
                "run5_train_brier": QM["refit"]["train_brier"],
                "train_brier_abs_diff": abs(
                    train_brier_base - QM["refit"]["train_brier"]),
                "base_val_brier": val_base,
                "run5_val_brier": BASE_VAL_BRIER,
                "val_brier_abs_diff": abs(val_base - BASE_VAL_BRIER),
                "base_max_coef_abs_diff_vs_run5": max_coef_base,
                "base_frozen_test_brier": win_frozen["base_20col"]["brier"],
                "run5_frozen_test_brier": BASE_FROZEN_BRIER,
                "frozen_test_brier_abs_diff": g4_frozen_diff,
                "base_supplementary_test_brier": win_all["base_20col"]["brier"],
                "run5_supplementary_test_brier": BASE_SUPP_BRIER,
                "supplementary_test_brier_abs_diff": g4_supp_diff,
                "base_supplementary_d4keys_brier": win_supp4960[
                    "base_20col"]["brier"],
                "run5_supplementary_d4keys_brier": BASE_SUPP_D4KEYS_BRIER,
                "supplementary_d4keys_brier_abs_diff": g4_supp4960_diff,
                "passed": True},
            "G5_independent_head_to_head_rederivation": {
                "per_window": g5,
                "note": ("Plain-arithmetic (math.fsum) re-derivation "
                         "of Brier and paired D/se/z from the prob "
                         "lists only; agrees with the main path to "
                         "~1e-15 (see per-window abs diffs)."),
                "passed": True},
            "sanity_locked_test_reproduction": {
                "frozen_brier_diff": diffs["frozen_brier"],
                "frozen_D_diff": diffs["frozen_D"],
                "frozen_z_diff": diffs["frozen_z"],
                "supplementary_d4keys_brier_diff": diffs[
                    "supp_d4keys_brier"],
                "supplementary_d4keys_D_diff": diffs["supp_d4keys_D"],
                "supplementary_d4keys_z_diff": diffs["supp_d4keys_z"],
                "supplementary_all4961_brier_diff": diffs[
                    "supp_all4961_brier"],
                "supplementary_all4961_D_diff": diffs["supp_all4961_D"],
                "supplementary_all4961_z_diff": diffs["supp_all4961_z"],
                "supplementary_reference": ("current-data locked "
                    "reproduction (0.21216803138827037 on D4 keys; "
                    "0.21222431609422573 on all 4,961); the "
                    "D4-snapshot reference (0.212190) is stale and "
                    "was NOT used"),
                "passed": True},
            "frozen_rebuild_cross_checks": {
                "vs_d4_pickle_cols_0_64_max_abs_diff": worst_fz,
                "vs_d4_pickle_pbase_max_abs_diff": worst_fz_pb,
                "vs_d4_pickle_y_mismatches": y_mm,
                "vs_d4_pickle_train_chall_changed": chall_train_changed,
                "vs_d4_pickle_train_chall_max_abs_diff": chall_train_max,
                "vs_qualmerge_non_elo_cols_max_abs_diff": worst_nonelo,
                "vs_qualmerge_non_elo_cols_worst_col": worst_nonelo_col,
                "passed": True},
        },
        "refit": {
            "candidate_coef": coef_cand,
            "candidate_coef_by_name": dict(zip(CAND_NAMES, coef_cand)),
            "candidate_elo_diff_coef": coef_cand[elo_idx],
            "candidate_chall_elo_diff_coef": coef_cand[chall_idx],
            "base_coef": coef_base,
            "base_elo_diff_coef": coef_base[elo_idx],
            "locked_elo_diff_coef": LOCKED_COEF[elo_idx],
            "candidate_train_brier": train_brier_cand,
            "base_train_brier": train_brier_base,
            "C": LOCKED_C, "l1_ratio": LOCKED_L1},
        "validation": {
            "candidate_21col": {"val_brier": val_cand, "coef": coef_cand},
            "base_20col": {"val_brier": val_base, "coef": coef_base},
            "locked_20col_frozen_coef": {"val_brier": val_lk},
            "baseline_qm_val_brier": val_base_qm["brier"],
            "baseline_frozen_val_brier": val_base_fz["brier"],
            "head_to_head_candidate_minus_base": val_h2h_base,
            "head_to_head_candidate_minus_locked": val_h2h_lk,
            "by_year": val_by_year,
        },
        "test_frozen": {
            "n": len(idx_frozen), "n_2025": len(test25),
            "n_2026H1": len(test26h1),
            "baseline_qm": win_frozen["baseline_qm"],
            "baseline_frozen": win_frozen["baseline_frozen"],
            "base_20col": win_frozen["base_20col"],
            "base_paired_vs_qm_baseline": win_frozen[
                "base_paired_vs_qm_baseline"],
            "candidate": win_frozen["candidate"],
            "candidate_paired_vs_qm_baseline": win_frozen[
                "candidate_paired_vs_qm_baseline"],
            "candidate_paired_vs_frozen_baseline": win_frozen[
                "candidate_paired_vs_frozen_baseline"],
            "locked_same_rows": {
                "model": win_frozen["locked"],
                "paired": win_frozen["locked_paired"]},
            "head_to_head_vs_base_PRIMARY": win_frozen[
                "head_to_head_vs_base"],
            "head_to_head_vs_locked": win_frozen["head_to_head"],
            "adoption_line_z_le_minus_0.84_vs_base": bool(
                win_frozen["head_to_head_vs_base"]["z"] <= ADOPTION_Z),
            "adoption_line_z_le_minus_0.84_vs_locked": bool(
                win_frozen["head_to_head"]["z"] <= ADOPTION_Z),
            "independent_verification": win_frozen[
                "independent_verification"],
            "wo_filtered_secondary": wo_frozen_out},
        "test_supplementary": {
            "n": len(idx_all), "n_2025": len(test25),
            "n_2026H1": len(test26h1), "n_2026H2": len(test26h2),
            "baseline_qm": win_all["baseline_qm"],
            "baseline_frozen": win_all["baseline_frozen"],
            "base_20col": win_all["base_20col"],
            "base_paired_vs_qm_baseline": win_all[
                "base_paired_vs_qm_baseline"],
            "candidate": win_all["candidate"],
            "candidate_paired_vs_qm_baseline": win_all[
                "candidate_paired_vs_qm_baseline"],
            "candidate_paired_vs_frozen_baseline": win_all[
                "candidate_paired_vs_frozen_baseline"],
            "locked_same_rows": {
                "model": win_all["locked"],
                "paired": win_all["locked_paired"]},
            "head_to_head_vs_base_PRIMARY": win_all[
                "head_to_head_vs_base"],
            "head_to_head_vs_locked": win_all["head_to_head"],
            "adoption_line_z_le_minus_0.84_vs_base": bool(
                win_all["head_to_head_vs_base"]["z"] <= ADOPTION_Z),
            "adoption_line_z_le_minus_0.84_vs_locked": bool(
                win_all["head_to_head"]["z"] <= ADOPTION_Z),
            "independent_verification": win_all[
                "independent_verification"],
            "wo_filtered_secondary": wo_all_out},
        "test_supplementary_d4_keys": {
            "n": len(idx_supp4960),
            "note": ("Supplementary window restricted to the D4 "
                     "locked-test 4,960 keys, directly comparable "
                     "with the current-data supplementary locked "
                     "Brier 0.21216803138827037 (the D4-snapshot "
                     "0.212190 is stale)."),
            "baseline_qm": win_supp4960["baseline_qm"],
            "baseline_frozen": win_supp4960["baseline_frozen"],
            "base_20col": win_supp4960["base_20col"],
            "base_paired_vs_qm_baseline": win_supp4960[
                "base_paired_vs_qm_baseline"],
            "candidate": win_supp4960["candidate"],
            "candidate_paired_vs_qm_baseline": win_supp4960[
                "candidate_paired_vs_qm_baseline"],
            "candidate_paired_vs_frozen_baseline": win_supp4960[
                "candidate_paired_vs_frozen_baseline"],
            "locked_same_rows": {
                "model": win_supp4960["locked"],
                "paired": win_supp4960["locked_paired"]},
            "head_to_head_vs_base_PRIMARY": win_supp4960[
                "head_to_head_vs_base"],
            "head_to_head_vs_locked": win_supp4960["head_to_head"],
            "independent_verification": win_supp4960[
                "independent_verification"]},
        "by_year": by_year,
        "prob_lists": {
            "keys": [[k[0], k[1]] for k in
                     (r["key"] for r in cand_te)],
            "candidate_p_winner": cand_p,
            "base_20col_p_winner": base_p,
            "locked_p_winner": lk_p,
            "qm_baseline_p_winner": base_qm_p,
            "frozen_baseline_p_winner": base_fz_p,
            "note": ("Supplementary window (n=4,961) prediction "
                     "lists in test-row order; the frozen window is "
                     "the subset with tourney_date <= 2026-05-25.")},
        "verdict": verdict,
    }
    (OUT_DIR / "d4combo_locked_test_wta.json").write_text(
        json.dumps(out, indent=1))
    print("WROTE scripts/backtest/outputs/d4combo_locked_test_wta.json",
          flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
