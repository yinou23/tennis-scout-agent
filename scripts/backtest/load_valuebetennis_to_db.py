#!/usr/bin/env python3
"""Load converted Valuebetennis main-draw CSVs into data/tsa.db / data/wta.db.

This is the DB-load step for the Valuebetennis daily feed. The feed's
converter (scripts/backtest/convert_valuebetennis.py) writes Sackmann-schema
CSVs; this loader inserts the MAIN-DRAW rows into the live DBs so live Elo
becomes timely. The QUAL CSVs are NOT loaded here -- the DBs are main-draw
only; qual rows feed ChallEloState from the CSV glob (see
scripts/backtest/features.py load_chall_qual_matches).

Reuses the TML merge logic (scripts/merge_tml_2026.py,
scripts/merge_tml_wta_2026.py) rather than reinventing it:
- Dedupe key is (stripped tourney_id, winner_id, loser_id, round), built
  from RESOLVED player ids. NOTE: this deliberately includes round,
  unlike the ATP TML merge's key. The WTA merge script documents why:
  a pair CAN meet twice at one event in different rounds (Finals RR
  then F). Verified in the 2026 VB files: ATP Next Gen Finals
  ('2026-7696') and WTA Finals ('2026-8155') each have a pair meeting
  in RR and again in F. Without round, the F rematch would be wrongly
  dropped as a duplicate of the RR meeting. The DB already holds both
  meetings for the ATP Finals, confirming the pair-meets-twice case
  is real, not hypothetical.
- Reversed-key guard: a CSV row matching a DB row with winner/loser
  SWAPPED is the same match with a flipped winner in the source
  (verified: VB Next Gen RR 'Kouame d. Sakamoto 3-4(4) 2-4 1-4' vs
  DB 'Sakamoto d. Kouame 4-3(4) 4-2 4-1'). Skipped and logged, never
  loaded.
- Score guard: a row whose score is a complete match the named winner
  lost (same rule as the converter's score_winner_verdict) is skipped
  and logged, never loaded.
- tourney_id: reuse the DB's exact id when the tournament exists
  (db_tid_by_stripped); else the CSV's id as-is. Comparison strips
  leading zeros (strip_tid): the CSV writes '2026-0520', the DB uses
  '2026-520'.
- tourney_date: for tournaments already in the DB, reuse the DB's
  tourney_date. The CSV's date is the Monday of the week of the first
  match IN THE CSV, which is wrong for tournaments straddling the
  converter's --after cutoff (e.g. RG 2026: CSV says 20260601, DB
  says 2026-05-25). For new tournaments, use the CSV's date.
- match_num: for tournaments already in the DB, renumber inserted
  rows from max+1 (preserving CSV order), because the DB numbers some
  tournaments differently (DB RG match_nums are 100-226; the CSV's
  are 1-11). For new tournaments, keep the CSV's match_num as-is.
  NOTE: the CSV's match_num counts ALL rows in the event (qual +
  main) in chronological order, so main-draw rows need not start at 1
  (e.g. Wimbledon main rows are 113-239). match_num only needs to be
  unique within a tournament and ordered, which renumbering preserves.
- Score/serve columns: the CSVs are Sackmann 49-column format
  (w_1stIn etc.); COL_MAP translates to the DB's lowercase columns.
  VB carries no serve stats and no rankings, so those are NULL.
  Minutes come from VB duree_min where present.
- Players: the CSVs carry Sackmann ids resolved by the converter. New
  (900xxx minted) players are inserted into *_players ONLY if they
  appear in a row being inserted. BUT the converter can resolve a VB
  full name to a STALE DUPLICATE Sackmann id, so the loader re-resolves
  EVERY CSV player name against the DB players table (not just minted
  ones) using the TML merge resolution (exact / norm / subsequence /
  reversed + NAME_OVERRIDES) PLUS three conservative additions below.
  Candidates are collected across all rules and disambiguated by
  current usage (matches since 2025, then most matches, then lowest
  id). First-rule-wins was wrong: 'Taylor Harry Fritz' subseq-matched
  1951-born 'Harry Fritz' (109871) while the real player ('Taylor
  Fritz', 126203) only matches by first+last. Verified bad converter
  resolutions, all corrected in the player map 2026-12-31 AND remapped
  here as defense in depth:
    * Taylor Harry Fritz -> Taylor Fritz (126203), NOT Harry Fritz
      (109871, b.1951 CAN -- a different person; the CSV even carried
      his age 75.5 and IOC CAN).
    * Jaume Antoni Munar Clar -> Jaume Munar (144719); duplicate row
      132769 (same dob 1997-05-05) has 0 matches.
    * Chak Lam Coleman Wong -> Coleman Wong (209409); duplicate row
      208597 (same dob 2004-06-06) has 1 match in 2024.
    * Jeff Wolf -> J J Wolf (200670); the 1965-born Jeff Wolf 109404
      is a different person (VB's age 60.9 for the 2026 rows is VB's
      own error; the matches are J.J. Wolf's).
    * Juan Alejandro Hernandez -> Alex Hernandez (214631); Wikipedia
      confirms the same person (b.1999-06-23).
    * Jodie Anna Burrage -> Jodie Burrage (214839); cached 260416 is
      literally 'DUPE Jodie Anna Burrage' (0 matches).
    * Yexin Ma -> Ye Xin Ma (215946) via the concat rule below -- NOT
      a new player: the 5 CSV matches are score-identical to DB
      Ye Xin Ma matches. (An earlier version of this docstring
      wrongly called Yexin Ma genuinely new.)
  The three additions to the TML resolution, all requiring the
  disambiguation above (never a bare first hit):
    * first+last token match (middle-name rule): the VB name's first
      and last tokens equal a DB name's first and last tokens.
      Catches Schunk / Andreescu / Fernandez / Alves, and Fritz.
    * token-set match (reordered tokens): the VB name's normalized
      token multiset equals a DB name's token multiset. Catches
      Noma Akugue Noha -> Noma Noha Akugue.
    * concatenated first name: one side's first token is the other's
      first two tokens joined ('Yexin Ma' -> 'Ye Xin Ma').
  The nickname/diminutive cases (Greetje Minnen, Cori Gauff, Jeff
  Wolf, Juan Alejandro Hernandez, Jaume Antoni Munar Clar) are
  explicit NAME_OVERRIDES entries below, documented like the TML
  merge's own overrides. Every remap is printed and counted; nothing
  is silently remapped. The converter's mapping JSON is NOT modified
  (the loader remaps deterministically at load time, so re-runs are
  still idempotent).
- Match rows keep the CSV's winner_name/loser_name spelling (the
  source spelling, as the TML merge does); winner_id/loser_id are the
  resolved/remapped DB ids.
- Idempotent: re-running inserts zero new rows and zero new players
  (dedupe keys are built from the remapped ids, and minted players
  are skipped if their id already exists in the players table).

Usage:
  python3 scripts/backtest/load_valuebetennis_to_db.py [--dry-run] [--apply]
      [--atp-csv PATH ...] [--wta-csv PATH ...]
  Default CSVs: the 2026 converted main-draw files. Dry run by default;
  --apply writes (backs up both DBs first).
"""
import argparse
import csv
import shutil
import sqlite3
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_valuebetennis import score_winner_verdict

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_ATP_CSV = [
    Path("/home/hatch/workspace/tsa-vm/data/tennis_atp")
    / "atp_matches_2026_valuebetennis.csv",
]
DEFAULT_WTA_CSV = [
    REPO_ROOT / "data" / "raw" / "tennis_wta"
    / "wta_matches_2026_valuebetennis.csv",
]
DEFAULT_ATP_DB = REPO_ROOT / "data" / "tsa.db"
DEFAULT_WTA_DB = REPO_ROOT / "data" / "wta.db"
PLAYER_MAP_FILE = REPO_ROOT / "data" / "raw" / "valuebetennis_player_map.json"

COL_MAP = {
    "w_1stIn": "w_1st_in", "w_1stWon": "w_1st_won", "w_2ndWon": "w_2nd_won",
    "w_SvGms": "w_sv_gms", "w_bpSaved": "w_bp_saved", "w_bpFaced": "w_bp_faced",
    "l_1stIn": "l_1st_in", "l_1stWon": "l_1st_won", "l_2ndWon": "l_2nd_won",
    "l_SvGms": "l_sv_gms", "l_bpSaved": "l_bp_saved", "l_bpFaced": "l_bp_faced",
}

# TML merge spelling overrides (from scripts/merge_tml_wta_2026.py), plus
# cases verified against the DB during the 2026-12-31 loader audit
# (see module docstring). Each entry was verified: the DB holds exactly
# one player with that surname, and the VB spelling is that player's
# full / real-first-name spelling.
NAME_OVERRIDES = {
    "Xinyu Wang": "Xin Yu Wang",
    "Ilinca Amariei": "Ilinca Dalina Amariei",
    "Greetje Minnen": "Greet Minnen",
    "Cori Gauff": "Coco Gauff",
    # "Jeff Wolf" is J.J. Wolf (Jeffrey John Wolf, b.1998; DB 'J J Wolf',
    # id 200670, used by the DB's 2026 rows), NOT the 1965-born Jeff
    # Wolf 109404 the exact rule matched.
    "Jeff Wolf": "J J Wolf",
    # "Juan Alejandro Hernandez" IS Alex Hernandez (Wikipedia: full
    # name Juan Alejandro Hernandez Serrano, b.1999-06-23, MEX, 175cm,
    # right-handed); the DB's 2026 rows use the short-name id 214631.
    "Juan Alejandro Hernandez": "Alex Hernandez",
    # "Jaume Antoni Munar Clar" IS Jaume Munar: DB rows 132769 and
    # 144719 share dob 1997-05-05 / ESP; 132769 has 0 matches, the
    # DB's matches use 144719.
    "Jaume Antoni Munar Clar": "Jaume Munar",
}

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

MINT_BASE = 900001


def norm_name(n):
    # Same as the TML merge: lowercase, hyphens/dots -> space, drop
    # apostrophes, strip accents, collapse whitespace.
    n = unicodedata.normalize("NFKD", n or "")
    n = "".join(c for c in n if not unicodedata.combining(c))
    return " ".join(
        n.lower().replace("-", " ").replace("'", "").replace(".", " ").split()
    )


def strip_tid(t):
    """Normalize a tourney id for comparison: strip leading zeros."""
    parts = (t or "").split("-")
    if len(parts) == 2 and parts[1].isdigit():
        return f"{parts[0]}-{int(parts[1])}"
    return t


def parse_yyyymmdd(s):
    s = (s or "").strip()
    if "-" in s:
        return date.fromisoformat(s)
    return date(int(s[0:4]), int(s[4:6]), int(s[6:8]))


def parse_seed(seed_val, entry_val):
    """VB does not carry seeds; keep the TML rule for safety."""
    if not seed_val:
        return None, entry_val if entry_val else None
    if seed_val.isdigit():
        return int(seed_val), entry_val if entry_val else None
    return None, entry_val if entry_val else seed_val


class PlayerResolver:
    """Resolve a name against a DB players table (TML merge logic +
    the additions documented in the module docstring).

    Candidates are collected across ALL rules (exact, norm,
    subsequence, reversed, first+last, token-set, concatenated first
    name) and disambiguated by current usage (matches since 2025,
    then most matches, then lowest id). First-rule-wins was WRONG:
    a long VB name ('Taylor Harry Fritz') subseq-matched a different
    person ('Harry Fritz', b.1951) while the real player ('Taylor
    Fritz') only matches by first+last -- and subseq fired first.
    Likewise an exact hit can be a stale duplicate row: 'Chak Lam
    Coleman Wong' exactly matches a 1-match 2024 row while the DB's
    live id is 'Coleman Wong' (51 matches).

    Returns a DB player_id, or None if unresolved / ambiguous.
    """

    def __init__(self, cur, players_table, matches_table):
        self.players_table = players_table
        cur.execute(
            f"SELECT player_id, first_name, last_name FROM {players_table} "
            "WHERE first_name IS NOT NULL AND last_name IS NOT NULL"
        )
        self.by_exact = defaultdict(list)
        self.by_norm = defaultdict(list)
        self.by_token = defaultdict(set)
        self.by_firstlast = defaultdict(list)
        self.by_tokenset = defaultdict(list)
        self.by_first2joined = defaultdict(list)
        for pid, fn, ln in cur.fetchall():
            full = f"{fn} {ln}"
            self.by_exact[full].append(pid)
            nn = norm_name(full)
            self.by_norm[nn].append(pid)
            for tok in nn.split():
                self.by_token[tok].add(nn)
            ntok = nn.split()
            if len(ntok) >= 2:
                self.by_firstlast[(ntok[0], ntok[-1])].append(pid)
            self.by_tokenset[tuple(sorted(ntok))].append(pid)
            if len(ntok) >= 3:
                self.by_first2joined[(ntok[0] + ntok[1],
                                      ntok[-1])].append(pid)
        self.used_ids = set()
        self.match_count = Counter()
        for col in ("winner_id", "loser_id"):
            for (pid,) in cur.execute(
                f"SELECT DISTINCT {col} FROM {matches_table} "
                "WHERE tourney_date >= '2025-01-01'"
            ):
                self.used_ids.add(pid)
            for pid, n in cur.execute(
                f"SELECT {col}, COUNT(*) FROM {matches_table} "
                f"GROUP BY {col}"
            ):
                self.match_count[pid] += n

    def resolve(self, name):
        """(player_id or None, method). Method is '' when unresolved."""
        db_name = NAME_OVERRIDES.get(name, name)
        cands = {}  # pid -> first rule that found it
        def add(ids, method):
            for pid in (ids or []):
                cands.setdefault(pid, method)
        add(self.by_exact.get(db_name), "exact")
        add(self.by_norm.get(norm_name(db_name)), "norm")
        nn = norm_name(db_name)
        ntok = nn.split()
        if len(ntok) >= 2:
            pref = set()
            cand_keys = set()
            for tok in ntok:
                cand_keys |= self.by_token.get(tok, set())
            for key in cand_keys:
                ktok = key.split()
                if key.startswith(nn + " ") or nn.startswith(key + " "):
                    pref.update(self.by_norm[key])
                    continue
                for i in range(len(ktok) - len(ntok) + 1):
                    if ktok[i:i + len(ntok)] == ntok:
                        pref.update(self.by_norm[key])
                        break
                else:
                    for i in range(len(ntok) - len(ktok) + 1):
                        if ntok[i:i + len(ktok)] == ktok:
                            pref.update(self.by_norm[key])
                            break
            add(pref, "subseq")
            toks = db_name.split()
            rev = " ".join([toks[-1]] + toks[:-1])
            add(self.by_exact.get(rev)
                or self.by_norm.get(norm_name(rev)), "reversed")
            # Addition 1: first+last token match (middle-name rule).
            add(self.by_firstlast.get((ntok[0], ntok[-1])), "firstlast")
            # Addition 2: token-set match (reordered tokens).
            add(self.by_tokenset.get(tuple(sorted(ntok))), "tokenset")
            # Addition 3: concatenated first name ('Yexin Ma' ->
            # 'Ye Xin Ma'): a 2-token query whose first token is a DB
            # name's first two tokens joined, or the reverse.
            if len(ntok) == 2:
                add(self.by_first2joined.get((ntok[0], ntok[1])),
                    "concat")
            elif len(ntok) >= 3:
                add(self.by_firstlast.get((ntok[0] + ntok[1], ntok[-1])),
                    "concat")
        if not cands:
            return None, ""
        # Prefer ids used in matches since 2025 (the DB's live id for
        # the person); among those, the most matches; then lowest id.
        used = [p for p in cands if p in self.used_ids]
        pool = used if used else list(cands)
        picked = sorted(pool, key=lambda p: (-self.match_count.get(p, 0),
                                             p))[0]
        return picked, cands[picked]


def load_tour(db_path, matches_table, players_table, csv_paths, label):
    """Dry-run or apply the load for one tour. Returns a report dict."""
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    report = {"tour": label, "csv_rows": 0, "to_insert": 0, "dups": 0,
              "new_players": 0, "remaps": [], "renumbered": 0,
              "inserted_players": [], "inserted_rows": 0}

    # Existing DB dedupe keys: (stripped tourney_id, winner, loser, round).
    cur.execute(
        f"SELECT tourney_id, winner_id, loser_id, round FROM {matches_table}"
    )
    db_keys = {(strip_tid(t), w, l, r) for t, w, l, r in cur.fetchall()}
    # Existing tourney_id per stripped tid (reuse the DB's exact id),
    # and the DB's tourney_date(s) per stripped tid. A tournament
    # normally has exactly one date; a few legacy ties (e.g. Davis Cup)
    # have two. That only matters if we insert into that tournament,
    # so the single-date check happens per row below, not here.
    cur.execute(f"SELECT DISTINCT tourney_id, tourney_date FROM {matches_table}")
    db_tid_by_stripped = {}
    db_dates_by_stripped = defaultdict(set)
    for tid, tdate in cur.fetchall():
        st = strip_tid(tid)
        db_tid_by_stripped.setdefault(st, tid)
        db_dates_by_stripped[st].add(tdate)
    cur.execute(f"SELECT MAX(match_num) FROM {matches_table} WHERE tourney_id=?",
                ("__none__",))
    # max match_num per tourney (for renumbering).
    cur.execute(f"SELECT tourney_id, MAX(match_num) FROM {matches_table} "
                "GROUP BY tourney_id")
    max_mn_by_tid = {tid: mn for tid, mn in cur.fetchall()}

    resolver = PlayerResolver(cur, players_table, matches_table)
    cur.execute(f"SELECT player_id FROM {players_table}")
    existing_pids = {r[0] for r in cur.fetchall()}

    rows = []
    for p in csv_paths:
        with open(p, newline="", encoding="utf-8") as f:
            rows.extend(csv.DictReader(f))
    report["csv_rows"] = len(rows)
    print(f"[{label}] CSV rows: {len(rows)} from {len(csv_paths)} file(s)")

    # Resolve EVERY CSV player id against the DB, not just minted
    # ones. The converter can resolve a VB full name to a stale
    # duplicate Sackmann id (verified 2026-12-31: 'Taylor Harry
    # Fritz' -> 1951-born 'Harry Fritz' 109871 instead of Taylor
    # Fritz 126203; 'Chak Lam Coleman Wong' -> 1-match duplicate
    # 208597 instead of 'Coleman Wong' 209409). Trusting those ids
    # makes the dedupe key miss and loads duplicates. The resolver
    # returns the DB's live id; a remap is logged (minted or not).
    # Unresolved names keep the CSV id (minted ones are inserted as
    # new players below; non-minted ones are trusted as the
    # converter resolved them).
    remap = {}  # csv pid -> db pid
    remap_report = Counter()
    for r in rows:
        for who in ("winner", "loser"):
            pid = int(r[f"{who}_id"])
            if pid in remap:
                continue
            name = r[f"{who}_name"]
            real, method = resolver.resolve(name)
            if real is not None and real != pid:
                remap[pid] = real
                remap_report[method] += 1
                report["remaps"].append((pid, name, real, method))
                kind = "minted" if pid >= MINT_BASE else "nonminted"
                print(f"[{label}] REMAP {kind} {pid} {name!r} -> {real} "
                      f"({method})")
            elif real is not None:
                remap[pid] = pid  # resolved to itself: no remap
    print(f"[{label}] remaps: {len([p for p in remap if remap[p] != p])} "
          f"by {dict(remap_report)}")

    def eff_pid(r, who):
        pid = int(r[f"{who}_id"])
        return remap.get(pid, pid)

    to_insert = []
    dup = 0
    skipped_flip = []
    skipped_score = []
    for r in rows:
        key = (strip_tid(r["tourney_id"]), eff_pid(r, "winner"),
               eff_pid(r, "loser"), r["round"])
        if key in db_keys:
            dup += 1
            continue
        # Reversed-key check: a CSV row matching a DB row with
        # winner/loser SWAPPED is the same match with a flipped
        # winner in the source (verified 2026-12-31: VB Next Gen RR
        # 'Kouame d. Sakamoto 3-4(4) 2-4 1-4' vs DB 'Sakamoto d.
        # Kouame 4-3(4) 4-2 4-1'). Same pair, same round, twice is
        # impossible in one event (RR pairs meet once; single
        # elimination pairs meet once), so a reversed-key hit is
        # never a legitimate second match -- skip it, log loudly.
        rev_key = (strip_tid(r["tourney_id"]), eff_pid(r, "loser"),
                   eff_pid(r, "winner"), r["round"])
        if rev_key in db_keys:
            skipped_flip.append(r)
            continue
        # Score sanity (defense in depth; the converter drops these
        # too): a complete match the named winner lost is a flipped
        # winner in the source. Never load it.
        set_target = 4 if "next gen" in (r["tourney_name"] or "").lower() \
            else 6
        verdict = score_winner_verdict(
            r["score"], r["best_of"], set_target)
        if verdict == "drop":
            skipped_score.append(r)
            continue
        to_insert.append(r)
    report["dups"] = dup
    report["to_insert"] = len(to_insert)
    report["skipped_flipped"] = len(skipped_flip)
    report["skipped_score"] = len(skipped_score)
    print(f"[{label}] rows to insert: {len(to_insert)} | duplicates skipped: {dup}")
    for r in skipped_flip:
        print(f"[{label}] SKIP flipped-winner suspect: "
              f"{r['tourney_id']} {r['tourney_name']} {r['round']} "
              f"{r['winner_name']} d. {r['loser_name']} {r['score']!r}")
    for r in skipped_score:
        print(f"[{label}] SKIP score-contradiction: "
              f"{r['tourney_id']} {r['tourney_name']} {r['round']} "
              f"{r['winner_name']} d. {r['loser_name']} {r['score']!r}")
    print("  by level:", dict(Counter(r["tourney_level"] for r in to_insert)))
    print("  by month:", dict(sorted(Counter(
        parse_yyyymmdd(r["tourney_date"]).strftime("%Y-%m")
        for r in to_insert).items())))

    # Build the DB row dicts.
    vals_list = []
    for r in to_insert:
        tid_stripped = strip_tid(r["tourney_id"])
        vals = {}
        vals["tourney_id"] = db_tid_by_stripped.get(tid_stripped,
                                                    r["tourney_id"])
        vals["tourney_name"] = r["tourney_name"]
        vals["surface"] = r["surface"] or None
        vals["draw_size"] = int(r["draw_size"]) if r["draw_size"] else None
        vals["tourney_level"] = r["tourney_level"]
        # Reuse the DB's tourney_date when the tournament exists.
        # (A tournament with two DB dates is a legacy inconsistency;
        # abort rather than guess which one a new row belongs to.)
        if tid_stripped in db_dates_by_stripped:
            dates = db_dates_by_stripped[tid_stripped]
            if len(dates) != 1:
                raise SystemExit(
                    f"ABORT {label}: tourney {r['tourney_id']} has "
                    f"{len(dates)} tourney_dates in the DB ({sorted(dates)}); "
                    f"refusing to guess.")
            vals["tourney_date"] = next(iter(dates))
        else:
            vals["tourney_date"] = parse_yyyymmdd(r["tourney_date"]).isoformat()
        vals["match_num"] = int(r["match_num"])
        for who in ("winner", "loser"):
            vals[f"{who}_id"] = eff_pid(r, who)
            seed, entry = parse_seed(r.get(f"{who}_seed", ""),
                                     r.get(f"{who}_entry", ""))
            vals[f"{who}_seed"] = seed
            vals[f"{who}_entry"] = entry
            vals[f"{who}_name"] = r[f"{who}_name"]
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
        for csv_col, db_col in COL_MAP.items():
            src = r.get(csv_col, "")
            vals[db_col] = int(src) if src else None
        for col in ("w_ace", "w_df", "w_svpt", "l_ace", "l_df", "l_svpt"):
            src = r.get(col, "")
            vals[col] = int(src) if src else None
        vals_list.append(vals)

    # Internal (tid, match_num) collisions among rows to insert.
    keys = Counter((v["tourney_id"], v["match_num"]) for v in vals_list)
    collisions = {k: c for k, c in keys.items() if c > 1}
    print(f"[{label}] internal (tid, match_num) collisions: {len(collisions)}")
    for k, c in list(collisions.items())[:10]:
        print("   ", k, c)
    if collisions:
        raise SystemExit(
            f"ABORT {label}: internal match_num collisions in rows to "
            f"insert; refusing to guess.")

    # Renumber rows for tournaments already in the DB (TML merge rule).
    by_tid = defaultdict(list)
    for v in vals_list:
        by_tid[v["tourney_id"]].append(v)
    renumbered = 0
    for tid, items in by_tid.items():
        if tid in max_mn_by_tid:
            nxt = max_mn_by_tid[tid] + 1
            for v in sorted(items, key=lambda x: x["match_num"]):
                old = v["match_num"]
                v["match_num"] = nxt
                nxt += 1
                renumbered += 1
                print(f"[{label}]   renumber {tid}: {old} -> {v['match_num']} "
                      f"({v['winner_name']} d. {v['loser_name']})")
    report["renumbered"] = renumbered
    print(f"[{label}] renumbered rows (existing tournament): {renumbered}")

    # Minted players appearing in rows to insert, that did not remap
    # and are not already in the players table.
    new_players = {}
    for v in vals_list:
        for who in ("winner", "loser"):
            pid = v[f"{who}_id"]
            if pid >= MINT_BASE and pid not in existing_pids \
                    and pid not in new_players:
                name = v[f"{who}_name"]
                toks = name.split()
                new_players[pid] = (" ".join(toks[:-1]), toks[-1])
    report["new_players"] = len(new_players)
    for pid, (fn, ln) in sorted(new_players.items()):
        print(f"[{label}] NEW PLAYER {pid}: {fn} {ln}")
        report["inserted_players"].append((pid, f"{fn} {ln}"))

    report["vals_list"] = vals_list
    report["new_players_map"] = new_players
    report["con"] = con
    report["cur"] = cur
    report["matches_table"] = matches_table
    report["players_table"] = players_table
    return report


def apply_tour(report, db_path, label):
    con = report["con"]
    cur = report["cur"]
    matches_table = report["matches_table"]
    players_table = report["players_table"]
    # Nothing to write: do NOT copy a ~100-180MB backup and do NOT
    # touch the DB. A daily cron run is usually a no-op; copying the
    # DB every day would waste disk and churn the backup for nothing.
    if not report["vals_list"] and not report["new_players_map"]:
        print(f"[{label}] nothing to insert; DB untouched, no backup taken.")
        report["backup"] = None
        report["inserted_rows"] = 0
        con.close()
        return
    stamp = date.today().strftime("%Y%m%d")
    bak = str(db_path) + f".bak-vbload-{stamp}"
    shutil.copyfile(db_path, bak)
    print(f"[{label}] backup written: {bak}")
    report["backup"] = bak
    for pid, (fn, ln) in sorted(report["new_players_map"].items()):
        cur.execute(
            f"INSERT INTO {players_table} (player_id, first_name, last_name, "
            "hand, dob, ioc, height_cm, wikidata_id) "
            "VALUES (?, ?, ?, 'U', NULL, NULL, NULL, NULL)",
            (pid, fn, ln),
        )
    print(f"[{label}] new players inserted: {len(report['new_players_map'])}")
    cols = ", ".join(MATCH_COLS)
    ph = ", ".join(["?"] * len(MATCH_COLS))
    for v in report["vals_list"]:
        cur.execute(
            f"INSERT INTO {matches_table} ({cols}) VALUES ({ph})",
            [v[c] for c in MATCH_COLS],
        )
    con.commit()
    cur.execute(
        f"SELECT COUNT(*), MIN(tourney_date), MAX(tourney_date) "
        f"FROM {matches_table}"
    )
    print(f"[{label}] inserted {len(report['vals_list'])} rows. "
          f"DB now: {cur.fetchone()}")
    cur.execute(
        f"SELECT COUNT(*) FROM {matches_table} "
        "WHERE tourney_date >= '2026-06-01'"
    )
    print(f"[{label}] 2026 H2 rows in DB: {cur.fetchone()[0]}")
    report["inserted_rows"] = len(report["vals_list"])
    con.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--atp-csv", nargs="+", default=[str(p) for p in DEFAULT_ATP_CSV])
    ap.add_argument("--wta-csv", nargs="+", default=[str(p) for p in DEFAULT_WTA_CSV])
    ap.add_argument("--atp-db", default=str(DEFAULT_ATP_DB))
    ap.add_argument("--wta-db", default=str(DEFAULT_WTA_DB))
    ap.add_argument("--apply", action="store_true",
                    help="Write to the DBs (default: dry run).")
    args = ap.parse_args()

    for p in list(args.atp_csv) + list(args.wta_csv):
        if not Path(p).exists():
            print(f"ABORT: CSV not found: {p}")
            return 1

    atp = load_tour(args.atp_db, "atp_matches", "atp_players",
                    args.atp_csv, "ATP")
    wta = load_tour(args.wta_db, "wta_matches", "wta_players",
                    args.wta_csv, "WTA")

    if not args.apply:
        print("\nDRY RUN: nothing written.")
        atp["con"].close()
        wta["con"].close()
        return 0

    print("\nAPPLYING...")
    apply_tour(atp, args.atp_db, "ATP")
    apply_tour(wta, args.wta_db, "WTA")
    print("\nDONE.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
