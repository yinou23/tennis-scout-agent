# TSA Phase A3 + A4 — nd-local ingestion, decoupled scorer, eval DB

Date: 2026-12-30. No git commit, no deploy, no Drip/lamq touch.
VM dev copies live in `scripts/paper_trading/`; live copies on nd in
`/Users/claw/tsa/paper_trading/` (snapshot.py md5 must match the VM copy).

## The trap (why A3 exists)

Cloud Run bakes `tsa.db`/`wta.db` into the image at build time (frozen
Dec 2026) while nd's `snapshot.py` called Cloud Run `POST /report` to
record probabilities. Every 2027 snapshot would silently record frozen
Dec 2026 Elo. Fixed by computing probabilities locally on nd.

## A3 — what was done

### 1. Local DB copies (decision: bulk-sync once, then incremental)

`/Users/claw/tsa/data/tsa.db` (180 MB) + `wta.db` (106 MB), scp'd from
the VM on 2026-12-30, md5-verified identical. No `data/` dir existed
on nd before; the sync created it. The DBs are then kept current by
`espn_ingest.py` (below), NOT by re-syncing. A later full re-sync
from the VM would overwrite ingested 2027 matches — do not do it
without merging first.

### 2. ESPN probe (verified 2026-12-30 from nd, unauthenticated)

- `https://site.api.espn.com/apis/site/v2/sports/tennis/atp/scoreboard?dates=20261122`
  → HTTP 200, 94,315 bytes, 1 tournament, 30 competitions
  (15 singles + 15 doubles), all `STATUS_FINAL`.
- `.../wta/scoreboard?dates=20261122` → HTTP 200, 212,232 bytes,
  84 competitions: `STATUS_FINAL` 79, `STATUS_RETIRED` 4,
  `STATUS_WALKOVER` 1.
- `.../atp/scoreboard?dates=20261230` → HTTP 200, 7,393 bytes,
  0 events (off-season, expected).
- Payload shape: `events[]` (tournaments) → `groupings[]` (slug
  `mens-singles` / `womens-singles`; doubles skipped) →
  `competitions[]` (matches) with `date`, `round{id,displayName}`,
  `status.type.name`, `competitors[]` (`athlete.displayName`,
  `winner`, `linescores[{value,tiebreak}]`, `curatedRank.current`),
  `notes[]` (e.g. `... 1-6 7-6 (7-1) 2-0 ret`).
- RET example (verified): IEB+ Argentina Open R1, 2026-11-24,
  Solana Sierra bt Victoria Jimenez Kasintseva `1-6 7-6(1) 2-0 RET`,
  status `STATUS_RETIRED`.

### 3. `espn_ingest.py` (stdlib only, light)

- Every 4h: ESPN ATP+WTA scoreboard for the last 7 days.
- Daily `--tml` (03:00 UTC intent; see cron note): TML 2027 CSVs from
  GitHub Sackmann first, then `stats.tennismylife.org/data/2027_*.csv`.
  As of 2026-12-30 all four 2027 files are 404 ("not yet published",
  logged, not an error); ESPN is the primary source until they appear.
  When a file exists, `tml_lag_hours` is recorded and an `ALERT` line
  is logged if it exceeds 168h.
- Writes to the local DB copies: new singles matches into
  `<tour>_matches` (tourney_id `ESPN-<event id>` or the TML id),
  one `espn_ingest_log` row per competition keyed by
  (tourney_year, normalized_tourney, canonical_player_pair, round)
  with `outcome_status` (COMPLETED/RET/WO/CANCELLED) and `score_raw`.
- Dedupe (cross-source, the subtle part): NEVER on tourney_id or
  match_num (ESPN/TML number differently; the DB stamps the
  tournament START date, ESPN the match date). A match is a duplicate
  if an existing row has the same winner/loser, the same canonical
  stage (ESPN `Group Stage` = Sackmann `RR`; `Round 1..4` and
  R128..R16 all collapse to `R`), a tourney_date within 14 days, and
  overlapping tournament-name tokens (`Nitto ATP Finals` vs DB
  `Tour Finals` share `finals`; identical names always match — this
  matters because short names like `LP Open by IND` have no word
  longer than 3 letters outside the generic set). The stage check
  keeps legitimate RR-then-F rematches as two rows. Two real bugs
  were caught in testing: (a) naive (date, round) dedupe double-
  counted all 15 ATP Finals matches; (b) the word-intersection test
  alone re-inserted every LP Open match (empty word set).
- Elo, incremental: only newly inserted matches are replayed in
  chronological order with the repo's K=32 update, appending to
  `<tour>_elo_history` / `<tour>_surface_elo_history` /
  `<tour>_match_games` and updating `<tour>_elo_current`. RET/WO
  count for Elo exactly as TML rows do; `outcome_status` is what
  lets evaluation filter them later.
- Surface: ESPN carries none. Lookup: most common surface for the
  same tournament name in DB history, then a small known map
  (Finals→Hard, Argentina/LP Open→Clay), else NULL (overall Elo
  only, same as the repo rebuild script).
- State: `/Users/claw/tsa/data/ingest_state.json`.
- Backfill run 2026-12-30: ATP seen 90, inserted 0 (all 15 Finals
  matches correctly deduped against TML data); WTA seen 315,
  inserted 70, elo_updated 70 (LP Open + Argentina Open, max date
  2026-11-16 → 2026-11-29); log outcomes COMPLETED 66, RET 3,
  WO 1. Re-run inserted 0 (idempotent). New players created with
  fresh ids (e.g. Guadalupe Rondinoni → 270583).
- `news-events.json` (2026-12-30) synced to `/Users/claw/tsa/data/`
  for the future news arm.

### 4. `local_scorer.py` (stdlib replica of `tennis_tools.get_match_probability`)

K32 overall Elo + surface blend prior=100 + calibration a=0.8, b=0.0.
`data_as_of` is the LIVE `MAX(tourney_date)` from the local DB, never
the repo's hardcoded date. Verified to reproduce the frozen Cloud Run
numbers exactly from the pre-ingest DBs: Sinner vs Alcaraz Hard
0.5819/0.4181 calibrated, 0.6018/0.3982 blended; Sabalenka vs Swiatek
0.5585/0.4415 (matches the Phase 4 default report).

### 5. `snapshot.py` decoupled (B10c preserved)

- Backup of the pre-A3 nd file:
  `/Users/claw/tsa/paper_trading/snapshot.py.bak-20261230-preA3`.
- The VM copies had B10c changes (results-table `outcome_status` /
  `score_raw` / `market_settlement` columns + migration); the nd
  file was the pre-B10c version. The A3 edit was applied ON TOP of
  the current VM file (B10c intact) and then synced to nd; md5
  VM == nd. `resolve.py` on nd was NOT touched (B10c resolve sync is
  the coordinator's/other workstream's job).
- What changed: `POST /report` is gone from the snapshot path
  (only 3 remaining mentions, all comments explaining the removal).
  Model probs now come from `local_scorer.py` against nd's local
  DBs; `/matches` and `/market` still come from Cloud Run (live
  data, not frozen). New: `--data-dir` flag, `elo_data_lag_hours`
  column on `snapshots` (added by migration for old DBs), tour
  taken from the `/matches` payload.
- Verification (nd, 2026-12-30): stubbed `/matches` (Sierra vs
  Jimenez Kasintseva, WTA) + `/market`; the test snapshot recorded
  model 0.6657/0.3343, `model_data_as_of` 2026-11-29,
  `elo_data_lag_hours` 763.4, with HTTP calls only to `/matches`
  and `/market` — no `/report`. Currency proof vs frozen Cloud Run:
  frozen `/report` (tour=wta) says Sierra 1600.7 / Jimenez 1464.4,
  cal 0.6520/0.3480, as of 2026-11-16; nd local says 1588.8 /
  1439.3, cal 0.6657/0.3343, as of 2026-11-29 — the Elo MOVED with
  the ingested Nov 17–29 matches the frozen DBs never saw.
- Live run 2026-12-30 19:24 UTC: `/matches` returned 0 (off-season),
  nothing recorded; migration applied to live `paper_2027.db`
  (237 rows; `elo_data_lag_hours` + B10c results columns present).

### 6. Cron (nd, installed 2026-12-30; existing entries untouched)

```
7 */4 * * *  /usr/bin/python3 /Users/claw/tsa/paper_trading/espn_ingest.py >> /Users/claw/tsa/espn_ingest.log 2>&1
0 22 * * *   /usr/bin/python3 /Users/claw/tsa/paper_trading/espn_ingest.py --tml >> /Users/claw/tsa/espn_ingest.log 2>&1
```
TML note: nd cron runs in local time; 22:00 local is 03:00 UTC in
EST and 02:00 UTC in EDT. A 1h DST shift is immaterial for a
once-daily lag check; exact-UTC scheduling would need launchd or a
TZ-aware scheduler — coordinator decision if it matters.

## A4 — eval DB

`/Users/claw/tsa/tsa_eval.db` (WAL mode). Tables: `news_items`,
`news_events`, `event_revisions`, `prediction_snapshots`,
`market_snapshots`, `match_results` — 1 test row each (real values
from the 2026-12-30 nd verification run; the `match_results` row is
the Sierra RET match). `outcome_status` CHECK
(COMPLETED/RET/WO/CANCELLED) and `market_settlement` CHECK
(SETTLED/VOID/UNMATCHED) verified to reject bad values.
`is_focus_match` formula (stored 0/1 at insert):
`min(rank_A,rank_B)<=20 OR (tourney_level IN (G,M,PM,F) AND
max(rank_A,rank_B)<=50)`. `elo_data_lag_hours` on snapshots.
Schema SQL: `/tmp/create_eval_db.sql` (nd; also keep a copy with the
VM dev files if needed).

## Arms implemented (stretch — honest status)

> Update (D3e/D3f, 2026-12-30; qual-merged adoption, 2026-12-31;
> D4-combo chall wiring, 2026-12-31): this section predates C0/C4b
> and is stale as written. Current state: the 20-col arm WAS
> implemented (C0, `twenty_col.py` +
> `local_scorer.get_20col_probability`), the news arms WERE
> implemented (C4b, `news_adjust.py`, route-1
> event-route1-20261230), and both are now superseded by the locked
> arm -- ATP 23-col qual-merged+chall
> (`twentytwo_col_qualmerge.py`, chall_elo_diff as the 23rd column,
> coef +0.074022; locked-test Brier 0.214389 vs qual-merged base
> 0.214474, head-to-head D=−0.000085, z=−0.51; validation 0.210105,
> z=−3.28) + WTA 21-col qual-merged+chall full-rebuild run5
> (`wta_twenty_col_qm.py`, chall_elo_diff as the 21st column, coef
> +0.110258; frozen 0.211451, z=−1.36; supplementary 0.211624,
> z=−0.68; validation 0.211036, z=−1.29) via
> `local_scorer.get_locked_probability`, recorded as prob_20col_a/b
> (column name retained for the frozen evidence gate) with
> `locked_model_version` naming the exact qual-merged+chall model.
> Elo in both adopted models INCLUDES tour qualifying (fed into the
> main Elo walk); the qual-merged-WITHOUT-chall models (ATP 22-col
> / WTA 20-col) remain reachable in local_scorer only
> (`get_qm_nochall_probability`, reference checks) and the
> pre-adoption frozen models (`twentytwo_col.py` /
> `wta_twenty_col.py`, d071241) remain reachable in local_scorer
> only (`get_frozen_probability`, regression checks). The bullets
> below are the pre-C0 status, kept for history.

- IMPLEMENTED: baseline arm only (Elo blend + calibration) in
  `snapshot.py` + `local_scorer.py`, and as `model_prob_a/b` in
  `tsa_eval.db prediction_snapshots`.
- SCHEMA-ONLY (NULL columns, ready): `prob_a/b_elo_news`,
  `prob_a/b_20col`, `prob_a/b_20col_news` in `prediction_snapshots`.
- NOT implemented, and why:
  - 20-col logreg: coefficients exist
    (`scripts/backtest/outputs/logreg_round4.json`, base batch, 16
    cols, C=0.01, no intercept) but the 16 features (rest/games/
    hold/break/experience/rank diffs) need feature builders over
    form/games/rankings tables that do not exist as a scorer yet.
  - Elo+News / 20-col+News: no locked combination rule exists in
    the repo — news is display-only (`web/app/news/page.js`);
    inventing a pp-to-probability shift would be fabrication.
  - Both need a coordinator decision (feature-builder work + a
    locked news-combination rule) before implementation.

## Open questions / follow-ups (for the coordinator)

1. TML 03:00 UTC exactness (DST note above) — accept 22:00 local
   or switch to a UTC-aware scheduler?
2. News-arm combination rule + 20-col feature builders (see above).
3. `resolve.py` B10c sync to nd (deliberately left untouched here).
4. When TML 2027 files appear, the first `--tml` run should be
   watched: the TML dedupe path is tested only on 404s so far.
5. Pre-ingest DB backups: `/tmp/tsa.db.pre-espn.bak`,
   `/tmp/wta.db.pre-espn.bak` (nd, /tmp — ephemeral; copy to
   durable storage if a rollback may be needed later).
