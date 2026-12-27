#!/usr/bin/env python3
"""Import Sackmann WTA data (players + main tour matches) into SQLite.

WTA mirror of scripts/import_atp.py, but writes SQLite directly
(import_atp.py is Postgres-era; only its column mapping and cleaning
logic are reused here).

Source: HuggingFace mirror Aneeshers/tennis-sackmann-archive, wta/
(Sackmann's own GitHub repos tennis_atp / tennis_wta stopped being
public around 2026-06: GitHub API returns 404 for both, and
JeffSackmann's account lists only tennis_MatchChartingProject.)
Raw files live in data/raw/tennis_wta/ (wta_players.csv,
wta_matches_1968.csv .. wta_matches_2026.csv).

Scope (mirrors ATP v1):
- players: wta_players.csv, all rows.
- matches: wta_matches_19*.csv and wta_matches_20*.csv only (main tour).
  Futures / qual_itf files are NOT in this directory and are NOT imported.
- Non-tour rows inside the main-tour files are SKIPPED (they do not exist
  in the ATP main-tour files, so importing them would break the v1
  scope): tourney_level CC (challenger circuit, 1996-2003),
  E (exhibition, 1970-1987), J (juniors, 6 rows),
  '50+H' / '35+H' (ITF $50k/$35k events leaked into the 2025 file).
  Team events (D = Fed/BJK Cup, Wightman Cup) and Olympics (O) ARE
  imported, exactly as in the ATP db (D 15,270 rows, O 64 rows).
- PK collisions: some (tourney_id, match_num) pairs in the source are
  shared by two DIFFERENT matches (e.g. 1973 US Open R128 and R64 both
  numbered 1-8; 2009 Tournament of Champions RR vs SF/F numbered 1-3).
  The second occurrence is renumbered to above the tournament's maximum
  source match_num (pre-pass max + 1, + 2, ...), so a renumbered row can
  never collide with a later original row. Renumbered matches are listed
  in stdout. (A running-max renumbering was tried first and cascaded:
  it bumped ~30 extra rows in 1990 Taranto alone. Do not use it.)
- Same-match duplicates: some tournaments are in the source twice with
  different match_nums (1990 Taranto is listed twice, numbered ~1-31 and
  ~32-59, with slightly different score notation, e.g. '7-6' vs
  '7-6(7)'). Rows are deduplicated on (tourney_id, winner_id, loser_id,
  round) -- a pair cannot meet twice in the same round of one event --
  keeping the first occurrence. 42 rows are dropped this way. Pairs
  meeting twice in DIFFERENT rounds of one event (20 groups, e.g. RR
  then final) are kept: those are real rematches.

Output: data/wta.db with tables wta_matches / wta_players, same columns,
types, PK and indexes as atp_matches / atp_players in data/tsa.db.

Usage (from the repo root, with the repo venv):
    .venv/bin/python scripts/import_wta.py [--data-dir data/raw/tennis_wta] [--out data/wta.db]
"""

import argparse
import csv
import sqlite3
import sys
from datetime import date
from pathlib import Path

# Levels present in the WTA main-tour files that are NOT main tour.
SKIP_LEVELS = {"CC", "E", "J", "50+H", "35+H"}

MATCH_COLUMNS = [
    ("tourney_id", "TEXT"),
    ("tourney_name", "TEXT"),
    ("surface", "TEXT"),
    ("draw_size", "INTEGER"),
    ("tourney_level", "TEXT"),
    ("tourney_date", "DATE"),
    ("match_num", "INTEGER"),
    ("winner_id", "INTEGER"),
    ("winner_seed", "INTEGER"),
    ("winner_entry", "TEXT"),
    ("winner_name", "TEXT"),
    ("winner_hand", "TEXT"),
    ("winner_ht", "INTEGER"),
    ("winner_ioc", "TEXT"),
    ("winner_age", "REAL"),
    ("loser_id", "INTEGER"),
    ("loser_seed", "INTEGER"),
    ("loser_entry", "TEXT"),
    ("loser_name", "TEXT"),
    ("loser_hand", "TEXT"),
    ("loser_ht", "INTEGER"),
    ("loser_ioc", "TEXT"),
    ("loser_age", "REAL"),
    ("score", "TEXT"),
    ("best_of", "INTEGER"),
    ("round", "TEXT"),
    ("minutes", "INTEGER"),
    ("w_ace", "INTEGER"),
    ("w_df", "INTEGER"),
    ("w_svpt", "INTEGER"),
    ("w_1st_in", "INTEGER"),
    ("w_1st_won", "INTEGER"),
    ("w_2nd_won", "INTEGER"),
    ("w_sv_gms", "INTEGER"),
    ("w_bp_saved", "INTEGER"),
    ("w_bp_faced", "INTEGER"),
    ("l_ace", "INTEGER"),
    ("l_df", "INTEGER"),
    ("l_svpt", "INTEGER"),
    ("l_1st_in", "INTEGER"),
    ("l_1st_won", "INTEGER"),
    ("l_2nd_won", "INTEGER"),
    ("l_sv_gms", "INTEGER"),
    ("l_bp_saved", "INTEGER"),
    ("l_bp_faced", "INTEGER"),
    ("winner_rank", "INTEGER"),
    ("winner_rank_points", "INTEGER"),
    ("loser_rank", "INTEGER"),
    ("loser_rank_points", "INTEGER"),
]

PLAYER_COLUMNS = [
    ("player_id", "INTEGER"),
    ("first_name", "TEXT"),
    ("last_name", "TEXT"),
    ("hand", "TEXT"),
    ("dob", "DATE"),
    ("ioc", "TEXT"),
    ("height_cm", "INTEGER"),
    ("wikidata_id", "TEXT"),
]

# CSV header -> DB column, for the camelCase serve-stat columns.
# The import loop looks up by DB column, so it uses the inverse map.
SERVE_MAP = {
    "w_1stIn": "w_1st_in",
    "w_1stWon": "w_1st_won",
    "w_2ndWon": "w_2nd_won",
    "w_SvGms": "w_sv_gms",
    "w_bpSaved": "w_bp_saved",
    "w_bpFaced": "w_bp_faced",
    "l_1stIn": "l_1st_in",
    "l_1stWon": "l_1st_won",
    "l_2ndWon": "l_2nd_won",
    "l_SvGms": "l_sv_gms",
    "l_bpSaved": "l_bp_saved",
    "l_bpFaced": "l_bp_faced",
}
# DB column -> CSV header (used by the import loop below).
SERVE_MAP_REV = {db: csv for csv, db in SERVE_MAP.items()}


def to_int(value):
    if value is None:
        return None
    value = str(value).strip()
    if value == "":
        return None
    try:
        return int(value)
    except ValueError:
        return int(float(value))


def to_float(value):
    if value is None:
        return None
    value = str(value).strip()
    if value == "":
        return None
    return float(value)


def to_date(value):
    """Convert YYYYMMDD (int or string) to ISO 'YYYY-MM-DD', or None."""
    if value is None:
        return None
    value = str(value).strip()
    if value == "" or len(value) != 8:
        return None
    try:
        return date(int(value[0:4]), int(value[4:6]), int(value[6:8])).isoformat()
    except ValueError:
        return None


def to_seed(value):
    """Seed column quirk: early files (1968-1971) record seeds as '1F'..'8F'
    (numeric seed + 'F' suffix, meaning not documented in the data
    dictionary); later files sometimes put an entry status ('Q'/'WC'/'LL'/
    'ALT') in the seed column instead of a number. Leading digits are the
    seed; anything else is not a seed -> None."""
    if value is None:
        return None
    value = str(value).strip()
    if value == "":
        return None
    digits = ""
    for ch in value:
        if ch.isdigit():
            digits += ch
        else:
            break
    return int(digits) if digits else None


def main():
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(repo_root / "data" / "raw" / "tennis_wta"))
    parser.add_argument("--out", default=str(repo_root / "data" / "wta.db"))
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    out_path = Path(args.out)

    players_file = data_dir / "wta_players.csv"
    match_files = sorted(data_dir.glob("wta_matches_19*.csv")) + sorted(data_dir.glob("wta_matches_20*.csv"))
    if not players_file.exists():
        print(f"ERROR: players file not found: {players_file}", file=sys.stderr)
        return 1
    if not match_files:
        print(f"ERROR: no main tour match files found in {data_dir}", file=sys.stderr)
        return 1
    print(f"Data dir: {data_dir}")
    print(f"Match files: {len(match_files)} (first {match_files[0].name}, last {match_files[-1].name})")

    if out_path.exists():
        out_path.unlink()
    conn = sqlite3.connect(out_path)
    try:
        conn.execute("PRAGMA journal_mode = DELETE")
        conn.execute("PRAGMA synchronous = NORMAL")
        cur = conn.cursor()

        cols_sql = ", ".join(f'"{n}" {t}' for n, t in MATCH_COLUMNS)
        cur.execute(f'DROP TABLE IF EXISTS "wta_matches"')
        cur.execute(f'CREATE TABLE "wta_matches" ({cols_sql}, PRIMARY KEY ("tourney_id", "match_num"))')
        cur.execute('CREATE INDEX "idx_matches_date" ON "wta_matches" ("tourney_date")')
        cur.execute('CREATE INDEX "idx_matches_winner" ON "wta_matches" ("winner_id")')
        cur.execute('CREATE INDEX "idx_matches_loser" ON "wta_matches" ("loser_id")')
        cur.execute('CREATE INDEX "idx_matches_surface" ON "wta_matches" ("surface")')

        pcols_sql = ", ".join(f'"{n}" {t}' for n, t in PLAYER_COLUMNS)
        cur.execute(f'DROP TABLE IF EXISTS "wta_players"')
        cur.execute(f'CREATE TABLE "wta_players" ({pcols_sql}, PRIMARY KEY ("player_id"))')

        # Players
        with open(players_file, newline="", encoding="utf-8") as f:
            rows = [
                (
                    to_int(r["player_id"]),
                    r.get("name_first") or None,
                    r.get("name_last") or None,
                    r.get("hand") or None,
                    to_date(r.get("dob")),
                    r.get("ioc") or None,
                    to_int(r.get("height")),
                    r.get("wikidata_id") or None,
                )
                for r in csv.DictReader(f)
            ]
        cur.executemany('INSERT INTO "wta_players" VALUES (?,?,?,?,?,?,?,?)', rows)
        print(f"Players inserted: {len(rows)}")

        # Matches. 49 columns, same order as MATCH_COLUMNS.
        db_cols = [name for name, _ in MATCH_COLUMNS]
        match_sql = (
            'INSERT INTO "wta_matches" (' + ", ".join(f'"{c}"' for c in db_cols) + ") "
            "VALUES (" + ", ".join("?" * len(db_cols)) + ")"
        )
        # Pass 1: read all rows, skip non-tour levels, dedupe same-match
        # duplicates on (tourney_id, winner_id, loser_id, round).
        rows = []
        skipped_levels = {}
        skipped_no_key = 0
        deduped = []
        seen_pairs = set()
        for path in match_files:
            with open(path, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    lv = r.get("tourney_level")
                    if lv in SKIP_LEVELS:
                        skipped_levels[lv] = skipped_levels.get(lv, 0) + 1
                        continue
                    tid = r.get("tourney_id")
                    mn = to_int(r.get("match_num"))
                    if not tid or mn is None:
                        skipped_no_key += 1
                        continue
                    pair = None
                    wid = (r.get("winner_id") or "").strip()
                    lid = (r.get("loser_id") or "").strip()
                    if wid and lid:
                        pair = (tid, wid, lid, r.get("round"))
                    if pair is not None and pair in seen_pairs:
                        deduped.append((tid, r.get("tourney_name"), r.get("round"),
                                        r.get("winner_name"), r.get("loser_name"), r.get("score")))
                        continue
                    seen_pairs.add(pair)
                    rows.append((path.name, r))
            print(f"Read {path.name}")
        # Pre-pass max match_num per tournament, so renumbered rows land
        # above every original number and can never cascade.
        tid_max = {}
        for _, r in rows:
            tid = r["tourney_id"]
            tid_max[tid] = max(tid_max.get(tid, 0), to_int(r["match_num"]))
        seen_keys = set()
        renumbered = []
        total = 0
        for fname, r in rows:
            tid = r["tourney_id"]
            mn = to_int(r["match_num"])
            key = (tid, mn)
            if key in seen_keys:
                nxt = tid_max[tid] + 1
                tid_max[tid] = nxt
                renumbered.append(
                    (tid, mn, nxt, r.get("tourney_name"), r.get("round"),
                     r.get("winner_name"), r.get("loser_name"))
                )
                mn = nxt
                key = (tid, mn)
            seen_keys.add(key)
            vals = {"tourney_id": tid, "match_num": mn}
            for c in db_cols:
                if c in ("tourney_id", "match_num"):
                    continue
                src = SERVE_MAP_REV.get(c, c)
                raw = r.get(src)
                if c in ("tourney_date",):
                    vals[c] = to_date(raw)
                elif c in ("winner_age", "loser_age"):
                    vals[c] = to_float(raw)
                elif c in ("winner_seed", "loser_seed"):
                    vals[c] = to_seed(raw)
                elif c == "draw_size":
                    # One 1970 row has draw_size 'exho'.
                    try:
                        vals[c] = to_int(raw)
                    except ValueError:
                        vals[c] = None
                elif c in ("tourney_name", "surface", "tourney_level",
                           "winner_entry", "winner_name", "winner_hand",
                           "winner_ioc", "loser_entry", "loser_name",
                           "loser_hand", "loser_ioc", "score", "round"):
                    vals[c] = raw or None
                else:
                    vals[c] = to_int(raw)
            cur.execute(match_sql, [vals[c] for c in db_cols])
            total += 1
        conn.commit()
        print(f"Matches inserted: {total}")
        print(f"Skipped non-tour levels: {skipped_levels} (total {sum(skipped_levels.values())})")
        print(f"Skipped rows with no (tourney_id, match_num): {skipped_no_key}")
        print(f"Deduped same-match duplicates: {len(deduped)}")
        for tid, name, rnd, w, l, sc in deduped:
            print(f"  dedupe {tid} {name} {rnd}: {w} d. {l} {sc}")
        print(f"Renumbered PK collisions: {len(renumbered)}")
        for tid, old, new, name, rnd, w, l in renumbered:
            print(f"  renumber {tid} {name} {rnd}: {old} -> {new} ({w} d. {l})")

        print("DB players:", cur.execute('SELECT COUNT(*) FROM "wta_players"').fetchone()[0])
        print("DB matches:", cur.execute('SELECT COUNT(*) FROM "wta_matches"').fetchone()[0])
        print("Match date range:", cur.execute('SELECT MIN(tourney_date), MAX(tourney_date) FROM "wta_matches"').fetchone())
        print("Matches by surface:", cur.execute('SELECT surface, COUNT(*) FROM "wta_matches" GROUP BY surface ORDER BY COUNT(*) DESC').fetchall())
        print("Matches by level:", cur.execute('SELECT tourney_level, COUNT(*) FROM "wta_matches" GROUP BY tourney_level ORDER BY COUNT(*) DESC').fetchall())
        conn.execute("ANALYZE")
        conn.commit()
    finally:
        conn.close()
    print(f"Wrote {out_path} ({out_path.stat().st_size / 1_048_576:.1f} MB)")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
