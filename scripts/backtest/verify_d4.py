#!/usr/bin/env python3
"""D4 independent verification (Phase D, 2026-12-31).

Two phases; run phase 1 BEFORE the selection runs, phase 2 AFTER
(the row pickles exist).

Phase 1 --coverage (no row pickle needed):
  1. DB facts: tourney_level / round counts in data/tsa.db and
     data/wta.db, confirming the DBs hold main-draw matches only
     (no Challenger level, no Q rounds).
  2. Loader stats per tour (rows kept/read/dropped, level/round
     composition, date range).
  3. ChallEloState vs EloState cross-check: the same qual sequence
     fed to both states must give bit-identical blended ratings
     for every player/surface afterwards (same formulas, same
     order; the W/O skip is the only behavioural difference, and
     it is verified separately by counting fed vs skipped).
  4. Overlap check: no (tourney_id, match_num) is shared between
     the qual rows and the main DB matches of the same tour (a
     shared key would mean a match counted in both states).

Phase 2 --rows (needs the D4 row pickles):
  5. No NaN/inf in chall_elo_diff across all rows, both tours.
  6. Independent recomputation: for sampled validation rows
     (seeded random sample + hand-picked qualifier matches),
     recompute chall_elo_diff from the raw CSVs + DB rows with
     INDEPENDENT code (own sort, own Elo loop built directly on
     update_elo/blended_elo -- not EloState, not ChallEloState,
     not the runner's builder) and compare to the pickle value
     (tolerance 1e-9). This catches pointer-ordering bugs and any
     lookahead (the independent loop feeds only qual matches with
     sort key strictly less than the row's main key).
  7. Hand spot-checks (printed, not asserted beyond the
     recomputation): a qualifier's main-draw match shows the
     qualifier's Q wins already in their ChallElo; a player with
     no Chall/Qual history scores exactly 0.0.

Writes scripts/backtest/outputs/d4_verify.json. Exits non-zero
on any failed check. Does NOT run selection, does NOT touch the
locked test, does NOT commit.
"""

import argparse
import datetime as _dt
import json
import pickle
import random
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from elo import INITIAL_ELO, update_elo  # noqa: E402
from elo_state import EloState  # noqa: E402
from features import (  # noqa: E402
    ChallEloState,
    chall_qual_sort_key,
    load_chall_qual_matches,
    main_match_sort_key,
    parse_score,
)
from surface_elo import blended_elo  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"
ATP_QUAL_GLOB = str(REPO_ROOT.parent / "data" / "tennis_atp"
                    / "atp_matches_qual_chall_*.csv")
WTA_QUAL_GLOB = str(REPO_ROOT / "data" / "raw" / "tennis_wta"
                    / "wta_matches_qual_itf_*.csv")
SURFACES = ["Hard", "Clay", "Grass", "Carpet"]


def _db_facts(db_path, table):
    con = sqlite3.connect(db_path)
    n, mn, mx = con.execute(
        f"SELECT COUNT(*), MIN(tourney_date), MAX(tourney_date) "
        f"FROM {table}").fetchone()
    levels = dict(con.execute(
        f"SELECT tourney_level, COUNT(*) FROM {table} GROUP BY 1").fetchall())
    rounds = dict(con.execute(
        f"SELECT round, COUNT(*) FROM {table} GROUP BY 1").fetchall())
    keys = {(t, m) for t, m in con.execute(
        f"SELECT tourney_id, match_num FROM {table}").fetchall()}
    con.close()
    return {"n": n, "min_date": mn, "max_date": mx,
            "levels": levels, "rounds": rounds, "keys": keys}


def _independent_diff(state, a_id, b_id, surface):
    overall, surf, surf_n = state
    if surface is None:
        return overall.get(a_id, INITIAL_ELO) - overall.get(b_id, INITIAL_ELO)
    ba = blended_elo(surf.get((a_id, surface), INITIAL_ELO),
                     overall.get(a_id, INITIAL_ELO),
                     surf_n.get((a_id, surface), 0), 100)
    bb = blended_elo(surf.get((b_id, surface), INITIAL_ELO),
                     overall.get(b_id, INITIAL_ELO),
                     surf_n.get((b_id, surface), 0), 100)
    return ba - bb


def phase_coverage():
    out = {}
    # 1. DB facts.
    atp_db = _db_facts(REPO_ROOT / "data" / "tsa.db", "atp_matches")
    wta_db = _db_facts(REPO_ROOT / "data" / "wta.db", "wta_matches")
    for label, db in (("ATP", atp_db), ("WTA", wta_db)):
        assert "C" not in db["levels"], f"{label} DB has level C"
        assert not any(r.startswith("Q") and r != "QF"
                       for r in db["rounds"]), f"{label} DB has Q rounds"
        print(f"{label} DB: n={db['n']} {db['min_date']}->{db['max_date']}; "
              f"levels={db['levels']}")
    out["db_facts"] = {
        "atp": {k: v for k, v in atp_db.items() if k != "keys"},
        "wta": {k: v for k, v in wta_db.items() if k != "keys"},
    }
    # 2. Loader stats.
    atp_qual, atp_st = load_chall_qual_matches(
        [ATP_QUAL_GLOB], end_date=_dt.date(2024, 12, 31))
    wta_qual, wta_st = load_chall_qual_matches(
        [WTA_QUAL_GLOB], end_date=_dt.date(2026, 5, 25))
    for label, rows, st in (("ATP", atp_qual, atp_st),
                            ("WTA", wta_qual, wta_st)):
        print(f"{label} qual: kept={st['n_rows_kept']} "
              f"read={st['n_rows_read']} "
              f"dropped={st['n_dropped_after_end_date']} "
              f"skipped={st['n_skipped_no_ids'] + st['n_skipped_bad_date']} "
              f"dates={st['date_range']}")
        print(f"  levels={st['levels']}")
        print(f"  rounds={st['rounds']}")
    out["loader_stats"] = {"atp": atp_st, "wta": wta_st}
    # 3. ChallEloState vs EloState cross-check (same sequence).
    for label, rows in (("ATP", atp_qual), ("WTA", wta_qual)):
        ce = ChallEloState()
        es = EloState()
        n_wo = 0
        for m in rows:
            _wg, _lg, _s, _r, wo = parse_score(m.get("score"))
            if wo:
                n_wo += 1
            ce.update_match(m)
            if not wo and m["winner_id"] != m["loser_id"]:
                es.update(m["winner_id"], m["loser_id"], m.get("surface"))
        assert ce.n_fed == sum(1 for m in rows
                               if not parse_score(m.get("score"))[4]
                               and m["winner_id"] != m["loser_id"])
        assert ce.n_skipped_walkover == n_wo, (label, ce.n_skipped_walkover, n_wo)
        max_diff = 0.0
        players = sorted(ce._seen)
        for pid in players:
            for s in SURFACES + [None]:
                ba = ce._elo.blended(pid, s)[0]
                bb = es.blended(pid, s)[0]
                max_diff = max(max_diff, abs(ba - bb))
        print(f"{label} cross-check ChallEloState vs EloState: "
              f"max |blended diff| over {len(players)} players x 5 "
              f"surfaces = {max_diff:.3e} (fed={ce.n_fed}, "
              f"W/O skipped={ce.n_skipped_walkover})")
        assert max_diff == 0.0, f"{label} ChallEloState != EloState"
        out[f"cross_check_{label.lower()}"] = {
            "max_blended_diff": max_diff, "players": len(players),
            "fed": ce.n_fed, "skipped_walkover": ce.n_skipped_walkover,
            "skipped_same_player": ce.n_skipped_same_player}
    # 4. Overlap check: (tourney_id, match_num) keys shared between
    # the qual rows and the main DB matches. A shared key with the
    # SAME players would be a true duplicate (one match counted in
    # both states) and must be 0. A shared key with DIFFERENT
    # players is the known numbering quirk: the qual files number
    # qualifying matches from 1 within the tournament (WTA
    # 1970-2010), colliding with main-draw numbering. It is
    # harmless here -- nothing in this pipeline joins qual rows
    # to main rows on (tourney_id, match_num); the pointer merge
    # orders by (date, tid, qual-flag, match_num) and the
    # ChallElo state is keyed by player -- but the count is
    # recorded so the quirk is visible, not silently assumed away.
    for label, rows, db, db_path, table in (
            ("ATP", atp_qual, atp_db, REPO_ROOT / "data" / "tsa.db",
             "atp_matches"),
            ("WTA", wta_qual, wta_db, REPO_ROOT / "data" / "wta.db",
             "wta_matches")):
        con = sqlite3.connect(db_path)
        main_players = {}
        for tid, mnum, w, l in con.execute(
                f"SELECT tourney_id, match_num, winner_id, loser_id "
                f"FROM {table}"):
            main_players[(tid, mnum)] = (w, l)
        con.close()
        qual_keys = {(m["tourney_id"], m["match_num"]) for m in rows}
        overlap = qual_keys & set(main_players)
        true_dup = 0
        # Build a qual-side map once for the player comparison.
        qual_players = {}
        for m in rows:
            qual_players.setdefault((m["tourney_id"], m["match_num"]),
                                    []).append((m["winner_id"], m["loser_id"]))
        for k in overlap:
            mw, ml = main_players[k]
            for qw, ql in qual_players[k]:
                if {mw, ml} == {qw, ql}:
                    true_dup += 1
        print(f"{label} key overlap qual vs main DB: {len(overlap)} keys, "
              f"of which true duplicates (same players): {true_dup}")
        assert true_dup == 0, f"{label} true duplicates: {true_dup}"
        out[f"overlap_{label.lower()}"] = {
            "shared_keys": len(overlap), "true_duplicates": true_dup}
    return out, atp_qual, wta_qual


def phase_rows(atp_pkl, wta_pkl, out):
    """NaN/range checks + independent recomputation of
    chall_elo_diff for sampled rows (seeded random validation rows
    + hand-picked qualifier matches), with an independent Elo loop
    (own dicts, update_elo/blended_elo directly -- not EloState,
    not ChallEloState, not the runner's builder). Either pkl may
    be None to check one tour only."""
    import math
    checks = {}
    tours = []
    if atp_pkl:
        tours.append(("ATP", atp_pkl, 59, REPO_ROOT / "data" / "tsa.db",
                      "atp_matches", ATP_QUAL_GLOB, _dt.date(2024, 12, 31)))
    if wta_pkl:
        tours.append(("WTA", wta_pkl, 65, REPO_ROOT / "data" / "wta.db",
                      "wta_matches", WTA_QUAL_GLOB, _dt.date(2026, 5, 25)))
    for label, pkl, chall_col, db_path, table, qual_glob, end_date in tours:
        with open(pkl, "rb") as f:
            rows = pickle.load(f)
        xs = [r["x"][chall_col] for r in rows]
        assert all(math.isfinite(v) for v in xs), f"{label} non-finite chall values"
        val = [r for r in rows if r["split"] == "validate"]
        nz = sum(1 for r in val if r["x"][chall_col] != 0.0)
        print(f"{label} rows: n={len(rows)} validate={len(val)} "
              f"chall_elo nonzero on validation: {nz}/{len(val)} "
              f"({nz / len(val):.1%}); range "
              f"[{min(xs):.1f}, {max(xs):.1f}]")
        # Main-match lookup for sampled rows.
        con = sqlite3.connect(db_path)
        by_key = {}
        for (tid, mnum, tdate, surf, w_id, l_id, w_ent, l_ent) in con.execute(
                f"SELECT tourney_id, match_num, tourney_date, surface, "
                f"winner_id, loser_id, winner_entry, loser_entry "
                f"FROM {table}"):
            by_key[(tid, mnum)] = (
                _dt.date.fromisoformat(str(tdate)), surf, w_id, l_id,
                w_ent, l_ent)
        con.close()
        row_by_key = {r["key"]: r for r in rows}
        rng = random.Random(20261231)
        sampled_keys = rng.sample([r["key"] for r in val], 20)
        # Hand-picked: main-draw matches in 2023-2024 where one side
        # entered as a qualifier (their Q wins must already be in
        # the ChallElo at that point).
        qual_entries = sorted(
            k for k, v in by_key.items()
            if v[0].year in (2023, 2024) and k in row_by_key
            and row_by_key[k]["split"] == "validate"
            and (v[4] == "Q" or v[5] == "Q"))
        picked = qual_entries[:5]
        sample = [(k, "random") for k in sampled_keys] + \
                 [(k, "qualifier") for k in picked]
        # One walk per tour, in sample-key order, with the
        # independent Elo loop.
        qual_rows, _st = load_chall_qual_matches(
            [qual_glob], end_date=end_date)
        sample.sort(key=lambda ks: main_match_sort_key(
            {"tourney_date": by_key[ks[0]][0], "tourney_id": ks[0][0],
             "match_num": ks[0][1]}))
        overall, surf, surf_n = {}, {}, {}
        qi = 0
        worst = 0.0
        details = []
        for key, kind in sample:
            tdate, surface, w_id, l_id, _we, _le = by_key[key]
            mkey = (tdate, key[0], 1, key[1])
            while qi < len(qual_rows) and \
                    chall_qual_sort_key(qual_rows[qi]) < mkey:
                m = qual_rows[qi]
                qi += 1
                if m["winner_id"] == m["loser_id"]:
                    continue
                _wg, _lg, _s, _r, wo = parse_score(m.get("score"))
                if wo:
                    continue
                w_over = overall.get(m["winner_id"], INITIAL_ELO)
                l_over = overall.get(m["loser_id"], INITIAL_ELO)
                w_new, l_new, _ = update_elo(w_over, l_over, k=32)
                overall[m["winner_id"]] = w_new
                overall[m["loser_id"]] = l_new
                s = m.get("surface")
                if s is not None:
                    wk, lk = (m["winner_id"], s), (m["loser_id"], s)
                    w_sn, l_sn, _ = update_elo(
                        surf.get(wk, INITIAL_ELO), surf.get(lk, INITIAL_ELO),
                        k=32)
                    surf[wk], surf[lk] = w_sn, l_sn
                    surf_n[wk] = surf_n.get(wk, 0) + 1
                    surf_n[lk] = surf_n.get(lk, 0) + 1
            a_id, b_id = (w_id, l_id) if w_id < l_id else (l_id, w_id)
            state = (overall, surf, surf_n)
            indep = _independent_diff(state, a_id, b_id, surface)
            built = row_by_key[key]["x"][chall_col]
            d = abs(indep - built)
            worst = max(worst, d)
            details.append({"key": [str(key[0]), key[1]], "kind": kind,
                            "independent": indep, "built": built,
                            "abs_diff": d,
                            "a_has_hist": a_id in overall,
                            "b_has_hist": b_id in overall})
            if kind == "qualifier":
                # Hand spot-check printout: the qualifier's Q wins
                # at this event, and their ChallElo going in.
                q_wins = [qm for qm in qual_rows
                          if qm["tourney_id"] == key[0]
                          and qm["round"].startswith("Q")
                          and qm["winner_id"] in (w_id, l_id)]
                q_pid = w_id if by_key[key][4] == "Q" else l_id
                print(f"  {label} qualifier spot-check {key}: "
                      f"player {q_pid} won {len(q_wins)} qual match(es) "
                      f"at this event; ChallElo diff (indep)={indep:.1f} "
                      f"vs built={built:.1f}")
        print(f"{label} independent recomputation: {len(sample)} sampled "
              f"rows (20 random + {len(picked)} qualifier), "
              f"max |diff| = {worst:.3e}")
        assert worst <= 1e-9, f"{label} recomputation mismatch {worst:.3e}"
        checks[label] = {
            "n_rows": len(rows), "n_validate": len(val),
            "validate_nonzero": nz,
            "min": min(xs), "max": max(xs),
            "recomputed_n": len(sample),
            "recomputed_max_abs_diff": worst,
            "recomputed_details": details}
    out["row_checks"] = checks
    return out


def main():
    ap = argparse.ArgumentParser(description="D4 independent verification")
    ap.add_argument("--phase", choices=["coverage", "rows", "all"],
                    default="all")
    ap.add_argument("--atp-pkl", default=None)
    ap.add_argument("--wta-pkl", default=None)
    args = ap.parse_args()
    out = {}
    atp_qual = wta_qual = None
    if args.phase in ("coverage", "all"):
        out, atp_qual, wta_qual = phase_coverage()
    if args.phase in ("rows", "all"):
        if not args.atp_pkl and not args.wta_pkl:
            print("rows phase needs --atp-pkl and/or --wta-pkl",
                  file=sys.stderr)
            return 2
        out = phase_rows(args.atp_pkl, args.wta_pkl, out)
    OUT_DIR.mkdir(exist_ok=True)
    with open(OUT_DIR / "d4_verify.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"Wrote {OUT_DIR / 'd4_verify.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
