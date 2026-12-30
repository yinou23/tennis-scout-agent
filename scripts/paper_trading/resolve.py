"""Results filler for the 2027 paper-trading log.

Fills results.winner for matches whose snapshots exist (or
that are named explicitly). Primary source is Kalshi
settlement; Polymarket settlement cross-checks it.

  Kalshi (primary): GET /markets?status=settled&
  series_ticker=KXATPMATCH returns settled markets with an
  explicit `result` field ("yes"/"no") per "<Name> wins"
  market. Markets are grouped by event_ticker, which carries
  both players as 3-letter surname codes (for example
  KXATPMATCH-26NOV17ALCMED). The player whose market says
  "yes" won. A result of "scalar" means the market did not
  settle on a winner (voided); that event is recorded
  explicitly as outcome_status='VOID' (B10), never silently
  skipped and never guessed. Only the first 100 settled markets
  come back per page, so the fetcher follows the cursor (up to
  3 pages); run daily and the previous day's matches sit near
  the top. The WTA series KXWTAMATCH is fetched the same way
  (B10); the pair-matching logic is tour-agnostic (3-letter
  surname codes + both "<Name> wins" markets).

  Polymarket (cross-check): public-search for the pair,
  find the closed event whose match-winner market (outcomes
  are exactly the two player names, no prop marker) has
  outcomePrices ["1","0"] or ["0","1"]. The player priced
  1 won. A disagreement with Kalshi is flagged in notes;
  the Kalshi winner is still recorded (Kalshi is primary)
  and the disagreement is never silently resolved.

  No result is ever invented: if neither source settles
  the match, nothing is written and the run logs why.

Storage note: results are winners only (a name and a
source), not market prices. The price log itself is
private by the user's 2026-11-19 decision; nothing from
this recorder goes on the public site or in a public page.

Usage:
  python3 scripts/paper_trading/resolve.py [--db PATH]
      Resolve every snapshot match that has started and
      has no results row yet.
  python3 scripts/paper_trading/resolve.py --match "Carlos Alcaraz vs Daniil Medvedev" [--match ...]
      Resolve explicit matches (for example decided matches
      that were never snapshot-recorded). Tournament and
      start_time are taken from the Polymarket event when
      not given with --tournament / --start-time, and the
      source is noted in the results row.
  Exit 0 even when a match cannot be resolved.
"""

import argparse
import gzip
import json
import sqlite3
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parent / "paper_2027.db"
KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2"
POLYMARKET_GAMMA = "https://gamma-api.polymarket.com"

# Prop markers in a Polymarket title: never the match winner,
# even when its outcomes are the two player names.
_PROP_MARKERS = (
    "set winner", "set 1", "set 2", "set 3", "handicap", "spread",
    "completed match", "total sets", "o/u", "win 3:", "win 3-",
)


def _now_iso():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _surname(name):
    parts = (name or "").strip().split()
    return parts[-1].lower() if parts else ""


def _as_float(value):
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _http_json(url, timeout=25):
    """GET JSON, return (parsed dict or None, error str or None)."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "TSA-paper-trading/1.0 (read-only)",
            "Accept-Encoding": "gzip",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            if resp.headers.get("Content-Encoding") == "gzip":
                raw = gzip.decompress(raw)
            return json.loads(raw.decode("utf-8")), None
    except urllib.error.HTTPError as exc:
        return None, f"http_{exc.code}"
    except Exception as exc:  # noqa: BLE001 - a failed fetch is a skip, not a crash
        return None, f"{type(exc).__name__}:{exc}"


def _parse_outcomes(market):
    outcomes = market.get("outcomes")
    if isinstance(outcomes, str):
        try:
            outcomes = json.loads(outcomes)
        except ValueError:
            return []
    if isinstance(outcomes, list):
        return [str(o).strip() for o in outcomes if isinstance(o, (str, int, float))]
    return []


def _parse_prices(market):
    prices = market.get("outcomePrices")
    if isinstance(prices, str):
        try:
            prices = json.loads(prices)
        except ValueError:
            return []
    if isinstance(prices, list):
        return [_as_float(p) for p in prices]
    return []


# ---------------------------------------------------------------- Kalshi

# Kalshi match-winner series, ATP and WTA (B10: KXWTAMATCH added;
# the pair-matching below is tour-agnostic).
KALSHI_SERIES_TICKERS = ("KXATPMATCH", "KXWTAMATCH")


def fetch_kalshi_settled(max_pages=3):
    """Return {event_ticker: [market, ...]} for settled Kalshi
    match-winner markets (ATP KXATPMATCH + WTA KXWTAMATCH)."""
    events = {}
    for series_ticker in KALSHI_SERIES_TICKERS:
        cursor = None
        for _ in range(max_pages):
            url = (
                f"{KALSHI_API}/markets?status=settled&series_ticker={series_ticker}"
                f"&limit=100" + (f"&cursor={urllib.parse.quote(cursor)}" if cursor else "")
            )
            payload, err = _http_json(url)
            if err is not None or not isinstance(payload, dict):
                print(f"  Kalshi settled fetch failed ({series_ticker}): {err}", flush=True)
                break
            for market in payload.get("markets") or []:
                if not isinstance(market, dict):
                    continue
                ticker = market.get("event_ticker")
                if ticker:
                    events.setdefault(ticker, []).append(market)
            cursor = payload.get("cursor")
            if not cursor:
                break
    return events


def _market_player_name(title):
    """Player named by a "<Name> wins" title, or None."""
    if not isinstance(title, str):
        return None
    text = title.strip()
    if text.lower().endswith(" wins"):
        return text[: -len(" wins")].strip()
    return None


def _names_player(name, player_a, player_b):
    """Return "a"/"b" if name is player A/B (full name or surname), else None."""
    if not name:
        return None
    lowered = name.strip().lower()
    for side, player in (("a", player_a), ("b", player_b)):
        if lowered == player.strip().lower() or lowered == _surname(player):
            return side
    return None


def kalshi_winner(events, player_a, player_b):
    """Return (winner_name, note, status) from settled Kalshi markets.

    status is 'SETTLED' (a winner was found), 'VOID' (the pair's
    own event settled scalar: the market was voided, no winner),
    or 'NOT_FOUND' (no settled event for this pair). A VOID is
    an explicit outcome, not a miss: the caller records it as
    outcome_status='VOID' (B10) instead of retrying forever.

    The event must be the pair's own: both 3-letter surname
    codes in the event ticker AND the two "<Name> wins"
    markets naming exactly these two players. The codes alone
    are not enough: "SHE" is both Shelton and Shevchenko.
    """
    code_a = _surname(player_a)[:3].upper()
    code_b = _surname(player_b)[:3].upper()
    if not code_a or not code_b:
        return None, "kalshi: missing player name", "NOT_FOUND"
    for event_ticker, markets in events.items():
        ticker = (event_ticker or "").upper()
        if code_a not in ticker or code_b not in ticker:
            continue
        named = {}
        for market in markets:
            name = _market_player_name(market.get("title") or market.get("event_title") or "")
            side = _names_player(name, player_a, player_b)
            if side is not None:
                named[side] = market
        if set(named) != {"a", "b"}:
            continue  # not this pair's event (e.g. a same-code namesake)
        results = {side: (m.get("result") or "").strip().lower() for side, m in named.items()}
        if any(r == "scalar" for r in results.values()):
            return None, f"kalshi: result scalar (VOID) in {event_ticker}", "VOID"
        yes = [side for side, r in results.items() if r == "yes"]
        no = [side for side, r in results.items() if r == "no"]
        if len(yes) == 1 and len(no) == 1:
            winner = player_a if yes[0] == "a" else player_b
            return winner, f"kalshi: {event_ticker} result yes/no", "SETTLED"
        return None, f"kalshi: ambiguous results {results} in {event_ticker}", "NOT_FOUND"
    return None, "kalshi: no settled event found for this pair", "NOT_FOUND"


# ---------------------------------------------------------------- Polymarket

def polymarket_settlement(player_a, player_b, want_tournament=None):
    """Cross-check a match against Polymarket settlement.

    Returns (winner_name or None, tournament, start_time, note).
    tournament/start_time come from the matched closed event
    (used by --match mode when the caller did not supply them).
    The event picked is the closed one whose title names both
    players and whose match-winner market settled to 1/0;
    when several closed events match (an old meeting of the
    same pair), the one whose startTime is nearest to
    want_tournament's match is not knowable here, so the
    caller should pass the target start time to disambiguate;
    without one, the most recent closed event wins.
    """
    surname_a = _surname(player_a)
    surname_b = _surname(player_b)
    if not surname_a or not surname_b:
        return None, None, None, "polymarket: missing player name"
    query = urllib.parse.quote(f"{player_a} {player_b}")
    payload, err = _http_json(f"{POLYMARKET_GAMMA}/public-search?q={query}")
    if err is not None or not isinstance(payload, dict):
        return None, None, None, f"polymarket: search failed ({err})"
    events = payload.get("events") or []
    candidates = []
    for event in events:
        if not isinstance(event, dict) or event.get("closed") is not True:
            continue
        title = event.get("title") or ""
        lowered = title.lower()
        if surname_a not in lowered or surname_b not in lowered:
            continue
        for market in event.get("markets") or []:
            if not isinstance(market, dict) or market.get("closed") is not True:
                continue
            question = market.get("question") or market.get("title") or ""
            if any(marker in question.lower() for marker in _PROP_MARKERS):
                continue
            outcomes = _parse_outcomes(market)
            if len(outcomes) != 2:
                continue
            names = {player_a.strip().lower(), player_b.strip().lower()}
            surnames = {surname_a, surname_b}
            covered = set()
            ok = True
            for outcome in outcomes:
                ol = outcome.lower()
                if ol in names or ol in surnames:
                    covered.add(ol)
                else:
                    ok = False
                    break
            if not ok or len(covered) != 2:
                continue
            prices = _parse_prices(market)
            if len(prices) != 2 or any(p is None for p in prices):
                continue
            if prices == [1.0, 0.0] or prices == [0.0, 1.0]:
                win_idx = 0 if prices[0] == 1.0 else 1
                win_outcome = outcomes[win_idx].lower()
                if win_outcome in (player_a.strip().lower(), surname_a):
                    winner = player_a
                elif win_outcome in (player_b.strip().lower(), surname_b):
                    winner = player_b
                else:
                    continue  # cannot happen: outcomes were validated above
                tournament = title.split(":")[0].strip() if ":" in title else title.strip()
                candidates.append((event.get("startTime"), winner, tournament, event.get("slug")))
    if not candidates:
        return None, None, None, "polymarket: no settled match-winner found"
    # Most recent closed event first (an old meeting of the
    # same pair must not win over the recent one).
    candidates.sort(key=lambda item: item[0] or "", reverse=True)
    start_time, winner, tournament, slug = candidates[0]
    return winner, tournament, start_time, f"polymarket: {slug} settled 1/0"


# ---------------------------------------------------------------- driver

def _ensure_results_columns(conn):
    """B10: add outcome_status / score_raw / market_settlement to
    the results table when missing (older paper_2027.db files
    were created without them). outcome_status is one of
    'COMPLETED' (a winner settled), 'RET' (mid-match retirement
    -- recorded when the settlement source says so; Kalshi /
    Polymarket settlement alone cannot distinguish RET from a
    completed match, so this stays NULL unless a score source
    fills it), 'WO' (pre-match walkover), 'VOID' (market voided,
    no winner), 'CANCELLED'. score_raw is the scoreline when a
    score source provides one (NULL from settlement sources).
    market_settlement names the settling venue(s)."""
    cols = {row[1] for row in conn.execute("PRAGMA table_info(results)")}
    for col, ddl in (
        ("outcome_status", "ALTER TABLE results ADD COLUMN outcome_status TEXT"),
        ("score_raw", "ALTER TABLE results ADD COLUMN score_raw TEXT"),
        ("market_settlement", "ALTER TABLE results ADD COLUMN market_settlement TEXT"),
    ):
        if col not in cols:
            conn.execute(ddl)
    conn.commit()


def resolve_one(conn, events, tournament, player_a, player_b, start_time, now):
    """Resolve one match. Returns (outcome, note) with outcome in
    'filled' (winner recorded), 'void' (market voided, VOID row
    recorded), or 'skipped' (no settlement yet, or already
    recorded)."""
    existing = conn.execute(
        "SELECT winner, outcome_status FROM results "
        "WHERE tournament=? AND player_a=? AND player_b=?",
        (tournament, player_a, player_b),
    ).fetchone()
    if existing:
        if existing[1] == "VOID":
            return "skipped", f"already recorded VOID (winner {existing[0]})"
        return "skipped", f"already resolved: winner {existing[0]}"
    kalshi_w, kalshi_note, kalshi_status = kalshi_winner(events, player_a, player_b)
    if kalshi_status == "VOID":
        # B10: explicit VOID logging. A voided market is a final
        # outcome, not a miss: record it so the run stops
        # retrying it and the void is visible in the log.
        if tournament is None:
            tournament = "ATP"
        conn.execute(
            """INSERT OR IGNORE INTO results
               (tournament, player_a, player_b, start_time, winner,
                winner_source, resolved_at, notes,
                outcome_status, score_raw, market_settlement)
               VALUES (?,?,?,?,?,?,?,?,'VOID',NULL,'kalshi:scalar')""",
            (tournament, player_a, player_b, start_time, None,
             "kalshi_settlement_void", now, kalshi_note),
        )
        conn.commit()
        print(f"  VOID: {player_a} vs {player_b}: {kalshi_note}", flush=True)
        return "void", f"VOID recorded: {kalshi_note}"
    if kalshi_w is None:
        return "skipped", kalshi_note
    poly_w, poly_tournament, poly_start, poly_note = polymarket_settlement(
        player_a, player_b
    )
    notes = [kalshi_note, poly_note]
    source = "kalshi_settlement"
    market_settlement = "kalshi"
    if poly_w is not None:
        if poly_w == kalshi_w:
            source = "kalshi_settlement+polymarket_agree"
            market_settlement = "kalshi+polymarket"
        else:
            notes.append(
                f"DISAGREEMENT: kalshi says {kalshi_w}, polymarket says {poly_w}"
            )
    if tournament is None and poly_tournament:
        tournament = poly_tournament
        notes.append("tournament from polymarket event")
    if start_time is None and poly_start:
        start_time = poly_start
        notes.append("start_time from polymarket event")
    if tournament is None:
        tournament = "ATP"
    conn.execute(
        """INSERT OR IGNORE INTO results
           (tournament, player_a, player_b, start_time, winner,
            winner_source, resolved_at, notes,
            outcome_status, score_raw, market_settlement)
           VALUES (?,?,?,?,?,?,?,?,'COMPLETED',NULL,?)""",
        (tournament, player_a, player_b, start_time, kalshi_w, source,
         now, "; ".join(notes), market_settlement),
    )
    conn.commit()
    return "filled", f"winner {kalshi_w} ({source})"


def _parse_match_arg(text):
    for sep in (" vs ", " VS ", " v ", "|"):
        if sep in text:
            a, b = text.split(sep, 1)
            return a.strip(), b.strip()
    return None, None


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fill results.winner from settlements.")
    parser.add_argument("--db", default=None, help="SQLite DB path (default: paper_2027.db next to this script)")
    parser.add_argument("--match", action="append", default=[], help='Explicit match, e.g. "Carlos Alcaraz vs Daniil Medvedev". Repeatable.')
    parser.add_argument("--tournament", default=None, help="Tournament for a single --match (else taken from Polymarket).")
    parser.add_argument("--start-time", default=None, help="Start time ISO for a single --match (else taken from Polymarket).")
    args = parser.parse_args(argv)
    db_path = Path(args.db) if args.db else DEFAULT_DB
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """CREATE TABLE IF NOT EXISTS results (
                tournament TEXT, player_a TEXT NOT NULL, player_b TEXT NOT NULL,
                start_time TEXT, winner TEXT, winner_source TEXT,
                resolved_at TEXT, notes TEXT,
                outcome_status TEXT, score_raw TEXT, market_settlement TEXT,
                PRIMARY KEY (tournament, player_a, player_b, start_time)
            );"""
        )
        conn.commit()
        # B10: migrate older DBs that lack the new columns.
        _ensure_results_columns(conn)
        now = _now_iso()
        pairs = []
        if args.match:
            for text in args.match:
                a, b = _parse_match_arg(text)
                if not a or not b:
                    print(f"[{now}] bad --match value: {text!r} (want 'A vs B')", flush=True)
                    continue
                pairs.append((args.tournament, a, b, args.start_time))
        else:
            rows = conn.execute(
                """SELECT tournament, player_a, player_b, MAX(start_time)
                   FROM snapshots WHERE start_time IS NOT NULL AND start_time < ?
                   GROUP BY tournament, player_a, player_b""",
                (now,),
            ).fetchall()
            for tournament, a, b, start_time in rows:
                pairs.append((tournament, a, b, start_time))
        if not pairs:
            print(f"[{now}] no matches to resolve", flush=True)
            return 0
        print(f"[{now}] resolving {len(pairs)} matches", flush=True)
        events = fetch_kalshi_settled()
        print(f"[{now}] Kalshi settled events fetched: {len(events)} "
              f"(KXATPMATCH + KXWTAMATCH)", flush=True)
        filled = void = skipped = 0
        for tournament, a, b, start_time in pairs:
            outcome, note = resolve_one(conn, events, tournament, a, b, start_time, now)
            print(f"[{now}] {a} vs {b}: {note}", flush=True)
            if outcome == "filled":
                filled += 1
            elif outcome == "void":
                void += 1
            else:
                skipped += 1
        print(f"[{now}] done: {filled} filled, {void} void, {skipped} skipped", flush=True)
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
