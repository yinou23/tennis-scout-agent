#!/usr/bin/env python3
"""Merge TennisMyLife 2026_wta.csv into data/wta.db (one-off, 2026-12-27).

WTA mirror of scripts/merge_tml_2026.py (ATP). Same structure and
conventions: tourney_monday date normalization, name mapping with
NAME_OVERRIDES, dedup never uses match_num, TML player ids discarded.

Verified facts about the WTA DB and the TML file (checked before writing):
- DB 2026 coverage: mirror file, 1,295 rows, 2026-01-04 to 2026-05-25
  (AO, RG complete; 159,724 matches total). Missing: everything from
  June on (Wimbledon, US Open, summer/fall, WTA Finals, BJK Cup
  Finals/play-offs). Only RG straddles the boundary and it is already
  complete in the DB, so no split-tournament renumbering.
- TML file: 2,592 rows, 2026-01-04 to 2026-11-22, standard Sackmann
  49 columns plus one extra column `indoor` (values '' / 'O' / '0' /
  'I'; dropped on import -- see report note, possible future
  indoor/outdoor feature). TML tourney_date is YYYYMMDD (not ISO).
- Level mapping is systematic, TML number -> mirror letter:
  1000->PM, 500->P, 250->I, G->G, D->D, F->F.
- Slam tourney_ids differ: TML uses 901/903/904/905 (AO/RG/Wimbledon/
  US Open); the DB uses 580/520/540/560 (same scheme as 2025).
  SLAM_TID_MAP below translates; without it all 254 AO+RG rows would
  re-insert as duplicates.
- TML has no United Cup rows (DB has 25); TML has no 125 rows (main
  tour only, per the Dec 27 scope decision).
- tourney_name: DB uses 'Us Open' (not 'US Open') and 'Riyadh Finals'
  (2025-808; the 2026 Finals were also in Riyadh) for the Finals.
  Those two are normalized on insert. BJK Cup play-off rows carry
  per-tie names ('Billie Jean King Cup play-offs: Canada vs. Brazil');
  they are normalized to the DB's event-level style 'BJK Cup Play-offs'.
- D (BJK Cup) dedup cannot use tourney_id: the DB lumps all 2026
  qualifier ties under '2026-W-FC-2026-QUA', while TML uses per-tie
  ids ('W-FC-2026-QLS-M-AUS-GBR-01'). D rows dedup on (winner_id,
  loser_id) with the DB row's tourney_date within 21 days of the TML
  match date. The 22 qualifier rows overlap exactly; Finals (Sept)
  and play-offs (Nov) are all new.
- Non-D dedup key is (stripped tourney_id, winner_id, loser_id,
  round). Round is included because a pair CAN meet twice at one
  event in different rounds (WTA Finals RR then F; United Cup RR
  then knockout). The ATP script's key omits round; for WTA that
  would wrongly drop a Finals rematch.
- Score notation differs for retirements: TML '6-3 0-0 RET', DB
  '6-3 RET'. Same match; dedupe does not use score. Conflicts on
  duplicate rows (score / serve stats) are counted and reported;
  the DB row is always kept, never overwritten.
- TML seed column sometimes holds 'Q' (qualifier); DB puts that in
  the entry column and leaves seed NULL. Handled on insert.
- TML player ids are numeric but deprecated, ignored. Players are
  resolved by name (normalization + prefix/subsequence + reversed-name
  rules), disambiguated by id already used in wta_matches 2025+, then
  IOC, then age vs dob, then hand != 'U', then lowest id. Truly new
  players are inserted into wta_players with new ids (max+1), dob NULL.

Usage:
  python3 scripts/merge_tml_wta_2026.py --csv /tmp/2026_wta_now.csv [--dry-run]
  Default DB: data/wta.db. On write, backs up to data/wta.db.bak-20261227.
"""
import argparse
import csv
import shutil
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from datetime import date, timedelta

LEVEL_MAP = {"1000": "PM", "500": "P", "250": "I",
             "G": "G", "D": "D", "F": "F"}

# TML slam ids -> DB (Sackmann) slam ids, 2026.
SLAM_TID_MAP = {
    "2026-901": "2026-580",  # Australian Open
    "2026-903": "2026-520",  # Roland Garros
    "2026-904": "2026-540",  # Wimbledon
    "2026-905": "2026-560",  # US Open
}

COL_MAP = {
    "w_1stIn": "w_1st_in", "w_1stWon": "w_1st_won", "w_2ndWon": "w_2nd_won",
    "w_SvGms": "w_sv_gms", "w_bpSaved": "w_bp_saved", "w_bpFaced": "w_bp_faced",
    "l_1stIn": "l_1st_in", "l_1stWon": "l_1st_won", "l_2ndWon": "l_2nd_won",
    "l_SvGms": "l_sv_gms", "l_bpSaved": "l_bp_saved", "l_bpFaced": "l_bp_faced",
}

# TML spelling -> DB spelling. Populated from the dry run; each entry
# verified against IOC + age + hand/height before adding (an unresolved
# name becomes a NEW player row, which splits that player's history).
NAME_OVERRIDES = {
    # TML 'Xinyu Wang' (CHN, 25.08y Oct 2026, R, 182cm) is the DB's
    # 'Xin Yu Wang' (216133, dob 2001-09-26, R, 182cm, 227 matches).
    "Xinyu Wang": "Xin Yu Wang",
    # TML 'Ilinca Amariei' (ROU, 23.96y Jul 2026) is the DB's 'Ilinca
    # Dalina Amariei' (221168, dob 2002-07-30, ROU, 0 matches yet).
    "Ilinca Amariei": "Ilinca Dalina Amariei",
}

# DB's existing names for these events (TML -> DB)
TOURNEY_NAME_MAP = {"US Open": "Us Open", "WTA Finals": "Riyadh Finals"}

MATCH_COLS = [
    "tourney_id", "tourney_name", "surface", "draw_size", "tourney_level",
    "tourney_date", "match_num", "winner_id", "winner_seed", "winner_entry",
    "winner_name", "winner_hand", "winner_ht", "winner_ioc", "winner_age",
    "loser_id", "loser_seed", "loser_entry", "loser_name", "loser_hand",
    "loser_ht", "loser_ioc", "loser_age", "score", "best_of", "round",
    "minutes", "w_ace", "w_df", "w_svpt", "w_1st_in", "w_1st_won",
    "w_2nd_won", "w_sv_gms", "w_bp_saved", "w_bp_faced", "l_ace", "l_df",
    "l_svpt", "l_1st_in", "l_1st_won", "l_2nd_won", "l_sv_gms",
    "l_bp_saved", "l_bp_faced", "winner_rank", "winner_rank_points",
    "loser_rank", "loser_rank_points",
]

SERVE_COMPARE = ("w_ace", "w_df", "w_svpt", "l_ace", "l_df", "l_svpt")


def norm_name(n):
    # lowercase, hyphens/dots -> space, drop apostrophes, strip accents
    # (Nuñez -> Nunez), collapse whitespace.
    n = unicodedata.normalize("NFKD", n)
    n = "".join(c for c in n if not unicodedata.combining(c))
    return " ".join(
        n.lower().replace("-", " ").replace("'", "").replace(".", " ").split()
    )


def strip_tid(t):
    """Normalize a tourney id for comparison: strip leading zeros."""
    parts = t.split("-")
    if len(parts) == 2 and parts[1].isdigit():
        return f"{parts[0]}-{int(parts[1])}"
    return t


def map_tid(t):
    """Translate a TML tourney id to the DB's id for the same event."""
    return SLAM_TID_MAP.get(t, t)


def parse_yyyymmdd(s):
    """TML WTA dates are YYYYMMDD strings, not ISO."""
    s = (s or "").strip()
    return date(int(s[0:4]), int(s[4:6]), int(s[6:8]))


def tourney_monday(d):
    """Monday of the week of d; a Sunday belongs to the following week."""
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d - timedelta(days=d.weekday())


def norm_score(s):
    """Score for comparison only: strip whitespace, collapse the
    '0-0 RET' set the DB drops ('6-3 0-0 RET' == '6-3 RET'). Tiebreak
    point differences ('7-6(2)' vs '7-6(5)') are NOT normalized away;
    those count as real conflicts."""
    return " ".join((s or "").split()).replace(" 0-0 RET", " RET")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="/tmp/2026_wta_now.csv")
    ap.add_argument("--db", default="data/wta.db")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with open(args.csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"TML rows: {len(rows)}")

    min_date = {}
    for r in rows:
        d = parse_yyyymmdd(r["tourney_date"])
        tid = r["tourney_id"]
        if tid not in min_date or d < min_date[tid]:
            min_date[tid] = d
    monday = {tid: tourney_monday(d) for tid, d in min_date.items()}

    con = sqlite3.connect(args.db)
    cur = con.cursor()

    # existing DB dedupe keys, by resolved player id (not by name: the two
    # sources spell several names differently, e.g. Mcnally / McNally).
    # Non-D key includes round: a pair can meet twice at one event in
    # different rounds (Finals RR then F).
    cur.execute(
        "SELECT tourney_id, tourney_level, winner_id, loser_id, round, "
        "tourney_date, score, w_ace, w_df, w_svpt, l_ace, l_df, l_svpt "
        "FROM wta_matches"
    )
    db_keys = {}
    db_d_pairs = defaultdict(list)  # (wid, lid) -> [(date, row) ...]
    for (tid, level, wid, lid, rnd, tdate, score,
         w_ace, w_df, w_svpt, l_ace, l_df, l_svpt) in cur.fetchall():
        row = (score, w_ace, w_df, w_svpt, l_ace, l_df, l_svpt)
        if level == "D":
            db_d_pairs[(wid, lid)].append((tdate, row))
        else:
            db_keys[(strip_tid(tid), wid, lid, rnd)] = row
    # existing tourney_id per stripped tid (to reuse the DB's exact id)
    cur.execute("SELECT DISTINCT tourney_id FROM wta_matches")
    db_tid_by_stripped = {}
    for (tid,) in cur.fetchall():
        db_tid_by_stripped.setdefault(strip_tid(tid), tid)

    cur.execute(
        "SELECT player_id, first_name, last_name, hand, dob, ioc FROM wta_players"
    )
    players = cur.fetchall()
    by_exact = defaultdict(list)
    by_norm = defaultdict(list)
    for pid, fn, ln, hand, dob, ioc in players:
        full = f"{fn} {ln}"
        by_exact[full].append((pid, hand, dob, ioc))
        by_norm[norm_name(full)].append((pid, hand, dob, ioc))
    cur.execute(
        "SELECT DISTINCT winner_id FROM wta_matches WHERE tourney_date >= '2025-01-01'"
    )
    used_ids = {r[0] for r in cur.fetchall()}
    cur.execute(
        "SELECT DISTINCT loser_id FROM wta_matches WHERE tourney_date >= '2025-01-01'"
    )
    used_ids |= {r[0] for r in cur.fetchall()}
    max_pid = max(p[0] for p in players)

    def disambiguate(cands, ioc, age, match_date):
        if len(cands) == 1:
            return cands[0][0]
        used = [c for c in cands if c[0] in used_ids]
        if len(used) == 1:
            return used[0][0]
        pool = used if used else cands
        if ioc:
            by_ioc = [c for c in pool if c[3] == ioc]
            if len(by_ioc) == 1:
                return by_ioc[0][0]
            if by_ioc:
                pool = by_ioc
        if age and match_date:
            best = None
            for c in pool:
                if c[2]:
                    dob = date.fromisoformat(c[2])
                    exp_age = (match_date - dob).days / 365.25
                    err = abs(exp_age - float(age))
                    if best is None or err < best[0]:
                        best = (err, c)
            if best and best[0] < 1.0:
                return best[1][0]
        with_hand = [c for c in pool if c[1] != "U"]
        if len(with_hand) == 1:
            return with_hand[0][0]
        if with_hand:
            pool = with_hand
        return sorted(pool, key=lambda c: c[0])[0][0]

    def resolve(name, ioc, age, match_date):
        db_name = NAME_OVERRIDES.get(name, name)
        cands = by_exact.get(db_name)
        if cands:
            return disambiguate(cands, ioc, age, match_date), "exact"
        cands = by_norm.get(norm_name(db_name))
        if cands:
            return disambiguate(cands, ioc, age, match_date), "norm"
        nn = norm_name(db_name)
        ntok = nn.split()
        # prefix (either direction) or consecutive-token subsequence
        pref = []
        for key, c in by_norm.items():
            ktok = key.split()
            if key.startswith(nn + " ") or nn.startswith(key + " "):
                pref.extend(c)
                continue
            for i in range(len(ktok) - len(ntok) + 1):
                if ktok[i:i + len(ntok)] == ntok:
                    pref.extend(c)
                    break
            else:
                for i in range(len(ntok) - len(ktok) + 1):
                    if ntok[i:i + len(ktok)] == ktok:
                        pref.extend(c)
                        break
        if pref:
            seen = {}
            for c in pref:
                seen[c[0]] = c
            return disambiguate(list(seen.values()), ioc, age, match_date), "subseq"
        toks = db_name.split()
        if len(toks) >= 2:
            rev = " ".join([toks[-1]] + toks[:-1])
            cands = by_exact.get(rev) or by_norm.get(norm_name(rev))
            if cands:
                return disambiguate(cands, ioc, age, match_date), "reversed"
        return None, "unresolved"

    new_players = {}
    resolve_report = Counter()
    unresolved_names = Counter()
    resolved_ids = {}
    for r in rows:
        md = parse_yyyymmdd(r["tourney_date"])
        for who, ioc_k, age_k, hand_k, ht_k in (
            ("winner_name", "winner_ioc", "winner_age", "winner_hand", "winner_ht"),
            ("loser_name", "loser_ioc", "loser_age", "loser_hand", "loser_ht"),
        ):
            name = r[who]
            if name in resolved_ids or name in new_players:
                continue
            pid, method = resolve(name, r[ioc_k], r[age_k], md)
            if pid is None:
                unresolved_names[name] += 1
                toks = name.split()
                new_players[name] = (
                    " ".join(toks[:-1]), toks[-1], r[hand_k], r[ioc_k], r[ht_k],
                )
            else:
                resolved_ids[name] = pid
                resolve_report[method] += 1
    print(f"names resolved: {len(resolved_ids)} by {dict(resolve_report)}")
    print(f"unresolved (new players): {len(new_players)}")
    for n, c in sorted(unresolved_names.items()):
        print(f"  NEW {n} x{c}")

    def parse_seed(seed_val, entry_val):
        """TML sometimes puts 'Q' in seed; DB wants it in entry."""
        if not seed_val:
            return None, entry_val if entry_val else None
        if seed_val.isdigit():
            return int(seed_val), entry_val if entry_val else None
        return None, entry_val if entry_val else seed_val

    def serve_vals(r):
        out = {}
        for col in SERVE_COMPARE:
            src = r.get(col, "")
            out[col] = int(src) if src else None
        return out

    to_insert = []
    dup = 0
    score_conflicts = []
    serve_conflicts = []
    for r in rows:
        tid_mapped = map_tid(r["tourney_id"])
        tid_stripped = strip_tid(tid_mapped)
        level = LEVEL_MAP[r["tourney_level"]]
        wid = resolved_ids.get(r["winner_name"])
        lid = resolved_ids.get(r["loser_name"])
        md = parse_yyyymmdd(r["tourney_date"])
        db_row = None
        if wid is not None and lid is not None:
            if level == "D":
                # per-tie ids differ between sources; match on the pair
                # with a DB row dated within 21 days of this match.
                for tdate, prow in db_d_pairs.get((wid, lid), []):
                    if abs((date.fromisoformat(tdate) - md).days) <= 21:
                        db_row = prow
                        break
            else:
                db_row = db_keys.get(
                    (tid_stripped, wid, lid, r["round"]))
        if db_row is not None:
            dup += 1
            db_score, *db_serve = db_row
            if norm_score(r["score"]) != norm_score(db_score):
                score_conflicts.append(
                    (r["tourney_id"], r["tourney_name"], r["round"],
                     r["winner_name"], r["loser_name"],
                     db_score, r["score"]))
            tml_serve = serve_vals(r)
            diffs = {c: (d, tml_serve[c]) for c, d in
                     zip(SERVE_COMPARE, db_serve) if d != tml_serve[c]}
            if diffs:
                # distinguish a real value disagreement from a coverage
                # gap (one side has no serve stats at all, e.g. all 127
                # RG 2026 rows are missing serve stats in the mirror).
                if all(d is not None and tml_serve[c] is not None
                       for c, (d, _) in
                       ((c, diffs[c]) for c in diffs)):
                    serve_conflict_kind = "value"
                else:
                    serve_conflict_kind = "missing"
                serve_conflicts.append(
                    (serve_conflict_kind, r["tourney_id"], r["tourney_name"],
                     r["round"], r["winner_name"], r["loser_name"], diffs))
            continue
        # rows involving a brand-new player cannot duplicate a DB row
        # (the player has no DB record at all)
        vals = {}
        vals["tourney_id"] = db_tid_by_stripped.get(
            tid_stripped, tid_mapped)
        name = r["tourney_name"]
        if r["tourney_id"].startswith("W-FC-2026-POS-"):
            name = "BJK Cup Play-offs"
        vals["tourney_name"] = TOURNEY_NAME_MAP.get(name, name)
        vals["surface"] = r["surface"]
        vals["draw_size"] = int(r["draw_size"]) if r["draw_size"] else None
        vals["tourney_level"] = level
        vals["tourney_date"] = monday[r["tourney_id"]].isoformat()
        vals["match_num"] = int(r["match_num"])
        for who in ("winner", "loser"):
            name = r[f"{who}_name"]
            vals[f"{who}_id"] = resolved_ids.get(name)  # None -> new player
            seed, entry = parse_seed(r.get(f"{who}_seed", ""),
                                     r.get(f"{who}_entry", ""))
            vals[f"{who}_seed"] = seed
            vals[f"{who}_entry"] = entry
            vals[f"{who}_name"] = name
            vals[f"{who}_hand"] = r[f"{who}_hand"] or None
            ht = r.get(f"{who}_ht", "")
            vals[f"{who}_ht"] = int(ht) if ht else None
            vals[f"{who}_ioc"] = r[f"{who}_ioc"] or None
            age = r.get(f"{who}_age", "")
            vals[f"{who}_age"] = float(age) if age else None
            rk = r.get(f"{who}_rank", "")
            vals[f"{who}_rank"] = int(rk) if rk else None
            rp = r.get(f"{who}_rank_points", "")
            vals[f"{who}_rank_points"] = int(rp) if rp else None
        vals["score"] = r["score"]
        vals["best_of"] = int(r["best_of"]) if r["best_of"] else None
        vals["round"] = r["round"]
        vals["minutes"] = int(r["minutes"]) if r["minutes"] else None
        for tml_col, db_col in COL_MAP.items():
            src = r.get(tml_col, "")
            vals[db_col] = int(src) if src else None
        vals.update(serve_vals(r))
        to_insert.append((r, vals))
    print(f"rows to insert: {len(to_insert)} | duplicates skipped: {dup}")
    print("  by level:", dict(Counter(v["tourney_level"] for _, v in to_insert)))
    print("  by month:", dict(sorted(Counter(
        v["tourney_date"][:7] for _, v in to_insert).items())))
    print(f"  score conflicts on dup rows (DB kept): {len(score_conflicts)}")
    for c in score_conflicts[:15]:
        print("   SCORE", c)
    print(f"  serve-stat conflicts on dup rows (DB kept): {len(serve_conflicts)}")
    print("   of which real value-vs-value:",
          sum(1 for c in serve_conflicts if c[0] == "value"),
          "| one side missing serve stats:",
          sum(1 for c in serve_conflicts if c[0] == "missing"))
    for c in serve_conflicts[:15]:
        print("   SERVE", c)
    keys = Counter((v["tourney_id"], v["match_num"]) for _, v in to_insert)
    collisions = {k: c for k, c in keys.items() if c > 1}
    print(f"  internal (tid, match_num) collisions: {len(collisions)}")
    for k, c in list(collisions.items())[:10]:
        print("   ", k, c)
    # wta_matches has PRIMARY KEY (tourney_id, match_num), and the DB
    # numbers some tournaments differently from TML. For any tournament
    # that already has DB rows, renumber inserted rows from max+1,
    # preserving TML order, so they neither collide nor reorder.
    cur.execute("SELECT tourney_id, match_num FROM wta_matches")
    existing_mn = defaultdict(list)
    for tid, mn in cur.fetchall():
        existing_mn[tid].append(mn)
    renumbered = 0
    by_tid = defaultdict(list)
    for r, v in to_insert:
        by_tid[v["tourney_id"]].append((r, v))
    for tid, items in by_tid.items():
        if tid in existing_mn:
            nxt = max(existing_mn[tid]) + 1
            for r, v in sorted(items, key=lambda x: x[1]["match_num"]):
                old = v["match_num"]
                v["match_num"] = nxt
                nxt += 1
                renumbered += 1
                print(f"  renumber {tid}: {old} -> {v['match_num']} "
                      f"({v['winner_name']} d. {v['loser_name']})")
    print(f"  renumbered rows (existing tournament): {renumbered}")
    # any inserted row whose tournament already exists in DB?
    existing_tids = {strip_tid(t) for t in db_tid_by_stripped}
    overlap = Counter(v["tourney_name"] for _, v in to_insert
                      if strip_tid(v["tourney_id"]) in existing_tids)
    print("  inserted rows in tournaments already in DB:", dict(overlap))

    if args.dry_run:
        print("DRY RUN: nothing written.")
        return

    shutil.copyfile(args.db, args.db + ".bak-20261227")
    print(f"backup written: {args.db}.bak-20261227")

    new_id_map = {}
    for name, (fn, ln, hand, ioc, ht) in sorted(new_players.items()):
        if not any(r["winner_name"] == name or r["loser_name"] == name
                   for r, _ in to_insert):
            continue
        max_pid += 1
        cur.execute(
            "INSERT INTO wta_players (player_id, first_name, last_name, hand, "
            "dob, ioc, height_cm, wikidata_id) VALUES (?, ?, ?, ?, NULL, ?, ?, NULL)",
            (max_pid, fn, ln, hand if hand else "U", ioc if ioc else None,
             int(ht) if ht else None),
        )
        new_id_map[name] = max_pid
    print(f"new players inserted: {len(new_id_map)}")

    inserted = 0
    for r, vals in to_insert:
        for who in ("winner", "loser"):
            if vals[f"{who}_id"] is None:
                vals[f"{who}_id"] = new_id_map[r[f"{who}_name"]]
        cols = ", ".join(MATCH_COLS)
        ph = ", ".join(["?"] * len(MATCH_COLS))
        cur.execute(
            f"INSERT INTO wta_matches ({cols}) VALUES ({ph})",
            [vals[c] for c in MATCH_COLS],
        )
        inserted += 1
    con.commit()
    cur.execute(
        "SELECT COUNT(*), MIN(tourney_date), MAX(tourney_date) FROM wta_matches"
    )
    print(f"inserted {inserted} rows. DB now: {cur.fetchone()}")
    cur.execute(
        "SELECT COUNT(*) FROM wta_matches WHERE tourney_date >= '2026-06-01'"
    )
    print(f"2026 H2 rows in DB: {cur.fetchone()[0]}")
    con.close()


if __name__ == "__main__":
    main()
