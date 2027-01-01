# Paper-trading recorder (2027 season)

Model version: 1.1 (2027-01-01). ATP 23-col (locked 22 + chall_elo_diff), WTA 21-col (locked 20 + chall_elo_diff), qual-merged Elo. Baselines: Sinner 2406.47, Alcaraz 2327.39, Sabalenka 2125.45, Swiatek 2109.31. Brier: ATP 0.214205, WTA supplementary 0.211313.

Record everything raw; no betting rule lives here. Any rule
(edge threshold, stake, platform) is a filter applied later,
over `snapshots` joined to `results`.

## Privacy: this log stays off the public site

The paper-trading log, its profit comparisons, and any
charts built from it are private only (user, 2026-11-19).
They are for his own reference and for improving the
model. Nothing from this recorder goes on the public TSA
site, in the repo's public pages, or to any third party.

## Storage decision (user, 2026-11-19)

Storing market prices in this private log falls under
Kalshi Developer Agreement section 3.1's exception
("except for purposes of facilitating your own trading on
Kalshi"), with no sharing with third parties, no
redistribution, and no commercial use. The exception is
documented in scripts/market_odds.py. That module itself
still stores nothing; only this recorder stores, and only
for the user's own trading research.

## Files

- `snapshot.py` — one snapshot run (stdlib only, no venv).
  Two-stage anchor design, see below.
- `resolve.py` — results filler (stdlib only, no venv).
  Kalshi settlement primary, Polymarket cross-check.
- `paper_2027.db` — SQLite store (created by the first run).

## Anchor design (user, 2026-11-19)

A single job, intended to run every 10 minutes, does two
things on each run:

(a) Discover upcoming matches from the live backend and
    record any newly seen match (anchor `first_seen`).
    First sight is the practical meaning of "market open":
    a market opens when the matchup is set, and this is
    the first run that sees it.
(b) For each known upcoming match, record a snapshot when
    the current time reaches an anchor: start_time minus
    1 hour (`1h_before`) and start_time minus 5 minutes
    (`5min_before`). The 5-minute anchor is effectively
    the closing price; the 1-hour anchor is the price at a
    time a bet would actually be placed.

Anchors are recomputed from the latest known start_time on
every run, so a moved start time moves its anchors. A run
may land up to ~10 minutes after an anchor (the 10-minute
cadence), so an anchor is recorded if the run lands within
a 15-minute grace window after it, capped at start + 5
minutes so a snapshot never reaches into live play. An
anchor missed by more than that is logged as missed, not
backfilled: the label must stay honest about when the
snapshot was taken.

One row per match per anchor. Dedup is per (anchor,
tournament, player_a, player_b, start_time). `first_seen`
is once per pairing per tournament, even if the start time
later moves; the time-based anchors are per start_time, so
a moved start legitimately creates a new anchor time. A
match whose start time moved is logged with the old and
new times.

## Schema

`snapshots`: one row per match per anchor.

| column | meaning |
|---|---|
| snapshot_time | UTC ISO, when this snapshot was taken |
| snapshot_hour | UTC hour bucket (kept for logging; no longer the dedupe key) |
| anchor | `first_seen` / `1h_before` / `5min_before` |
| match_date, tournament, player_a, player_b, start_time | match identity, from GET /matches |
| surface | surface requested (Hard/Clay/Grass/Carpet/NULL) |
| surface_applied | 1 = model used the surface, 0 = overall-Elo-only, NULL = unknown |
| model_version | constant, from tennis_tools.py: "K32 overall Elo + surface blend prior100 + calibration a=0.8, b=0.0" |
| locked_model_version | locked logreg arm for the tour (D4-combo chall wiring 2026-12-31): "23-col qual-merged+chall (d4combo_locked_test_atp.json refit, C=0.01, no intercept, Elo incl. tour qual, ChallEloState C+ITF)" (ATP) or "21-col qual-merged+chall full-rebuild run5 (d4combo_locked_test_wta.json candidate refit, C=1.0, no intercept, Elo incl. tour qual, ChallEloState C+ITF)" (WTA); NULL when the locked arm failed (see report_error). Elo includes tour qualifying in both models; chall_elo_diff is the adopted 23rd (ATP) / 21st (WTA) column (chall coef ATP +0.074022, WTA +0.110258). The qual-merged-without-chall models (ATP 22-col / WTA 20-col) and the pre-adoption frozen models (ATP 22-col / WTA 20-col, d071241) remain reachable in local_scorer only (get_qm_nochall_probability / get_frozen_probability, reference and regression checks). |
| model_data_as_of | from the /report summary (2026-05-25 at last check) |
| model_prob_a/b, model_prob_a/b_blended | summary prob_a/b_calibrated and prob_a/b_blended (0-1) |
| prob_20col_a/b | locked logreg arm (D3e/D3f; qual-merged adoption 2026-12-31; D4-combo chall wiring 2026-12-31): ATP 23-col qual-merged+chall (`twentytwo_col_qualmerge.py`, locked-test Brier 0.214389 vs qual-merged base 0.214474, head-to-head D=−0.000085, z=−0.51; validation 0.210105, z=−3.28) / WTA 21-col qual-merged+chall full-rebuild run5 (`wta_twenty_col_qm.py`, frozen 0.211451, z=−1.36; supplementary 0.211624, z=−0.68; validation 0.211036, z=−1.29). Elo in both models includes tour qualifying (fed into the main Elo walk; Challenger + ITF live only in the redefined ChallEloState, and chall_elo_diff IS the adopted 23rd / 21st column). Column name retained from the C0 20-col arm because the frozen evidence gate is judged from these columns; locked_model_version names the exact model. Rows before 2026-12-30 hold the old frozen ATP 20-col (WTA NULL); rows 2026-12-30–31 hold the pre-adoption frozen 22-col/20-col (d071241) or the qual-merged-without-chall 22-col/20-col, depending on when they were recorded; rows from the D4-combo wiring (2026-12-31) hold the 23-col / 21-col values. The qual-merged-without-chall values remain reproducible via local_scorer.get_qm_nochall_probability. |
| prob_elo_news_a/b, prob_20col_news_a/b | news-adjusted arms (C4b, route-1 event-route1-20261230): sigmoid(logit(base) + delta_match); prob_20col_news_* now carry the news-adjusted locked-arm probs (both tours) |
| prob_elo_news_sub_a/b, prob_20col_news_sub_a/b | conservative sub-arms (C4b): same with delta_match clipped to ±0.20067 logit |
| news_delta_logit | per-match contribution delta_match (A−B, clipped ±0.50 logit), as of snapshot_time; S_flag is \|delta\| ≥ 0.02 (evidence gate) |
| news_delta_pp | 100·(sigmoid(delta_match) − 0.5): the pp shift at a 50% baseline |
| news_event_ids | JSON list of contributing event_ids, e.g. ["sinner-injury-2026-11-24"]; "[]" when no news signal (adjusted probs NULL then) |
| elo_data_lag_hours | hours from the local DB's latest match date to now (A3) |
| poly_prob_a/b, poly_volume, poly_slug, poly_fetched_at | from GET /market polymarket, or NULL |
| kalshi_prob_a/b, kalshi_price_cents, kalshi_volume, kalshi_ticker, kalshi_fetched_at | from GET /market kalshi, or NULL |
| report_error | non-NULL when /report failed; model probs are NULL then |
| UNIQUE (anchor, tournament, player_a, player_b, start_time) | repeat runs insert nothing |

v1 rows (hour-bucket design) migrate automatically on
first run of the new script: the 3 rows recorded
2026-11-20 00:47 UTC became anchor `first_seen` (they
were recorded at first sight).

`results`: one row per match, filled after it finishes.

| column | meaning |
|---|---|
| tournament, player_a, player_b, start_time | same identity as snapshots |
| winner | full name of the winner |
| winner_source | `kalshi_settlement` or `kalshi_settlement+polymarket_agree` |
| resolved_at | UTC ISO, when the result was recorded |
| notes | e.g. source disagreement, or where tournament/start_time came from |

## Verified API shapes (code + live calls, 2026-11-20)

- GET /matches returns `{"matches": [...], "fetched_at": ...}`.
  Each match: tournament, player_a, player_b, start_time
  (ISO), polymarket {prob_a, prob_b, volume} or null. At
  most 4 matches, soonest first. NO surface field.
- POST /report, body `{"question": "A vs B Hard",
  "player_a", "player_b", "surface", "llm": false}`,
  returns kind "match", text_source "template", and
  summary with prob_a_calibrated / prob_b_calibrated
  (0-1), prob_a_blended / prob_b_blended, surface,
  surface_applied, data_as_of.
- GET /market?player_a=..&player_b=.. returns
  `{"polymarket": {...} or null, "kalshi": {...} or null}`,
  each with prob_a / prob_b (0-1), volume, fetched_at.
- IMPORTANT: /matches' polymarket field is unfiltered. An
  untraded market shows 0.5/0.5 with volume null (verified
  live 2026-11-19/20: Alcaraz vs Shelton semifinal). That
  0.5 is NOT a price. The recorder always re-reads prices
  from /market, which returns null for both venues there.
- Kalshi settled: GET /markets?status=settled&
  series_ticker=KXATPMATCH returns settled markets with an
  explicit `result` field ("yes"/"no") per "<Name> wins"
  market, grouped by event_ticker (both players as
  3-letter surname codes). First page is 100 markets with
  a cursor; resolve.py follows it (up to 3 pages).
  A result of "scalar" means the market did not settle on
  a winner (voided); resolve.py skips it, never guesses.
  Note: the date in the event ticker is NOT the match
  date (e.g. KXATPMATCH-26NOV17ALCMED is a match played
  Nov 18 by Polymarket's startTime). Never use the ticker
  date as the match date.
- Polymarket settled: public-search returns closed events;
  the match-winner market's outcomePrices resolve to
  ["1","0"] or ["0","1"] in outcome order. The event
  startTime is the recorded start_time for --match mode.
  The second Finals group is the "John McEnroe Group"
  (not Jimmy Connors, as first assumed); tournament names
  are always taken from the Polymarket event title, never
  assumed.

## Live tests (2026-11-20 01:02-01:04 UTC, ATP Finals)

Snapshot, real DB: migration ran (3 rows now
anchor `first_seen`); the run inserted 0 (first_seen
already exists, 1h/5min anchors hours away) and logged
the next anchors: Alcaraz vs Cobolli 1h_before Nov 20
12:00Z / 5min_before 12:55Z; Medvedev vs Tiafoe 18:30Z /
19:25Z; Alcaraz vs Shelton Nov 21 12:00Z / 12:55Z.

Snapshot, anchor logic on a throwaway DB with --now
(prices are live current prices, timestamps simulated):
12:00Z inserted 4 (Alcaraz vs Cobolli first_seen +
1h_before, Medvedev vs Tiafoe first_seen, Alcaraz vs
Shelton first_seen); same --now again inserted 0
(dedup); 12:55Z inserted 1 (Alcaraz vs Cobolli
5min_before); 18:45Z inserted 1 (Medvedev vs Tiafoe
1h_before, at the 15-minute grace boundary); 19:31Z
inserted 1 (Medvedev vs Tiafoe 5min_before, 1 minute
after the scheduled start, inside the start + 5 min
cap). All model probabilities matched independent
/report calls exactly (0.8475, 0.6678, 0.7968); market
prices matched independent /market calls (Poly 0.775,
Kalshi 0.805 for Alcaraz vs Cobolli); the untraded
Alcaraz vs Shelton semifinal recorded NULL, not 0.5.

Resolve, live: 10 decided Finals matches filled, all
with Kalshi and Polymarket agreeing
(winner_source `kalshi_settlement+polymarket_agree`),
zero disagreements: Alcaraz beat Medvedev, Tiafoe beat
Cobolli, Zverev beat Fils, Fils beat Jodar, Zverev beat
Shelton, Shelton beat Jodar, Medvedev beat Cobolli,
Alcaraz beat Tiafoe, Shelton beat Fils, Zverev beat
Jodar. Tournament and start_time for these rows came
from the Polymarket events (noted in each row).

## Known gaps

1. Surface: /matches carries none. TOURNAMENT_SURFACES in
   snapshot.py maps only the ATP Finals to Hard. Extend it
   from the ATP calendar before the 2027 season, or rows
   will be overall-Elo-only (surface_applied = 0).
2. Window: /matches returns at most 4 matches. The
   10-minute cadence keeps the window turning over fast;
   during Slam weeks the window is the main residual risk.
3. Kalshi settled pagination: only the first 100 settled
   markets come back per page; resolve.py follows the
   cursor up to 3 pages (300 markets). Run daily and the
   previous day's matches sit near the top. If a run is
   missed for several days, older matches may fall off
   the pages; backfill with explicit --match calls.
4. TML daily CSV is NOT viable for timely results: as of
   2026-11-20 the 2026 file ends Nov 14 (Stockholm final)
   and contains no ATP Finals rows. It lags about a week.
   Usable only as a late backfill, not for filling results
   the next day.

## Proposed crons (NOT created, needs approval)

Snapshot job, every 10 minutes during the 2027 season
(stdlib only, no venv). Log under ~/workspace/tsa-paper-trading/:

```
*/10 * * * * cd ~/workspace/tsa-vm/tennis-scout-agent && mkdir -p ~/workspace/tsa-paper-trading && python3 scripts/paper_trading/snapshot.py >> ~/workspace/tsa-paper-trading/snapshot.log 2>&1
```

Resolve job, once daily after the day's matches (02:00 UTC):

```
0 2 * * * cd ~/workspace/tsa-vm/tennis-scout-agent && mkdir -p ~/workspace/tsa-paper-trading && python3 scripts/paper_trading/resolve.py >> ~/workspace/tsa-paper-trading/resolve.log 2>&1
```

Start the snapshot cron when the 2027 season begins
(early Jan 2027); the Finals end Nov 22, 2026 and there
is nothing to record until then. The resolve cron can
start with it. Both logs live outside the repo so the
log never lands in a commit.
