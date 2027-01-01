#!/usr/bin/env python3
"""WTA RE-SCREEN, D3b + D4 (Phase D, 2026-12-31). COPY of
run_logreg_wta_rescreen2016_d1d2.py with the D4 Challenger/
Qualifying Elo feature wired in (the D1/D2 file and its default
behavior are untouched; the frozen 20-col 10% pipeline stays
reproducible). Does NOT run the locked test, does NOT adopt a
model, does NOT commit, does NOT deploy.

D4 (see features.py, "D4" section, for the full design note):
interpretation (b) -- a SEPARATE parallel Elo (ChallEloState),
updated only on Challenger/Qualifying matches from Sackmann
wta_matches_qual_itf_*.csv (ITF tiers, WTA 125s at level C, and
main-tour qualifying rounds), read as one extra A-minus-B column
chall_elo_diff (index 65) alongside the existing elo_diff. The
main Elo is untouched (reading (a) -- feeding Chall/Qual matches
into the main Elo update -- would move the frozen Elo baseline
and every locked model built on it, and is a separate decision
for Au). The D4 column is tested as a fresh batch on top of the
accumulated adopted set ("chall-elo-d4", z <= -1.282) in the
new-features round, plus a re-check at the final (C, l1_ratio).
It has no old counterpart, so no replacement rule applies to it.
The WTA qual_itf files (1968-2024) were downloaded for this run
from the HuggingFace mirror Aneeshers/tennis-sackmann-archive
(Sackmann's GitHub repos return 404 since ~2026-06; see
scripts/import_wta.py) into data/raw/tennis_wta/.

Changes vs run_logreg_wta_rescreen2016_d1d2.py:
1. One new column (index 65, appended so 0-64 are unchanged):
   chall_elo_diff.
2. build_rows_wta_d4 takes qual=Chall/Qual rows and feeds a
   ChallEloState through a pointer that advances through the qual
   matches sorted by chall_qual_sort_key, strictly before the
   current main match's main_match_sort_key (see features.py).
   No other walk-forward state ever sees a qual match.
3. Identity check vs the D1/D2 builder (new in this copy):
   columns 0-64 and p_base_winner must be bit-identical on every
   shared row key (mirrors the ATP runner's check vs round-4).
4. --out-tag defaults to "_d1d2_d4_z10" (a bare run can no longer
   overwrite logreg_round4_wta_d1d2_z10.json or any WTA rows pickle).

Outputs (with the default --out-tag _d1d2_d4_z10):
logreg_round4_wta_d1d2_d4_z10.json + wta_rows_d1d2_d4_z10.pkl.
The locked test is never run here; test rows are built but never
read (run with --z-bar -1.282 --min-train-year 2016, as the 10%
D1/D2 run was).

WTA RE-SCREEN, D3b (Phase D, 2026-12-30). COPY of
run_logreg_wta_rescreen2016.py with the D1/D2 features wired in
(the D3a file and its default behavior are untouched; the frozen
13-col pipeline stays reproducible).

Changes vs the D3a rescreen runner:
1. Six new columns (indices 59-64, appended so 0-58 are unchanged):
   acute_rest_diff, layoff_logdays_diff, games7_clean_diff,
   games14_clean_diff (D1: rest split + approx-match-date games
   windows), weekly_logrank_diff, weekly_logpoints_diff (D2:
   weekly pre-match rankings instead of year-end).
2. build_rows_wta takes weekly=WeeklyRankings and feeds a SECOND
   FatigueState (fatigue_approx) with match_date=approx_match_date
   for the new D1 features. The original FatigueState keeps being
   fed plain tourney_dates, so rest_diff / games7_diff /
   games14_diff are BIT-IDENTICAL to the D3a rows (verified by the
   build script's identity check). Feeding approx dates into the
   shared state would have distorted the old features (rest measured
   from a later last_date goes negative and clamps to 0).
3. Frozen locked-test cutoff: matches after 2026-05-25 are dropped
   BEFORE the walk, so the test split is exactly the frozen locked
   test (2025 + 2026H1, n=3,675). The DB now runs to 2026-11-16
   (4,960 test rows unfiltered); the extra 1,285 H2-2026 rows are
   NOT built. The run asserts test_n == 3,675.
4. Replacement rule (Worker 3 bug #7): the new features correlate
   strongly with the old ones (games7_clean vs games7 0.86,
   games14_clean vs games14 0.91), so they enter only as
   REPLACEMENTS. The D1 batch is tested as a swap against the
   adopted old fatigue columns (or fresh if the old batch was
   dropped); the D2 batch likewise against the year-end ranking
   columns. run_batch refuses any adoption that would put a new
   feature and its old counterpart in the same set, and the final
   set is asserted replacement-clean before output.
5. --out-tag defaults to "_d1d2" (a bare run can no longer
   overwrite logreg_round4_wta.json / wta_rows.pkl).
6. Thresholds (Au, Dec 30, 2026 -- two-tier rule, replaces the
   old z <= -2.0 entry rule for both tours): single-feature
   forward-selection entry z <= -1.645 (5% one-sided); whole-package
   locked-test adoption z <= -0.84 (20% one-sided, moved from
   -1.036/15% the same day). The entry bar is --z-bar (default
   -1.645 in code; the first D3b run used the old -2.0 and its
   output is kept as
   logreg_round4_wta_rescreen2016_d1d2_z20.json for comparison).
   The adoption bar is NOT in this runner: it governs the
   locked-test decision in D3d, not selection. Note: at -0.84 the
   old 13-col (z=-0.97) passes the adoption line; Au decides
   separately whether to adopt it as an interim step.

Candidate-pool exclusions carried over from D3a: `age_x_bo5`
(dead, coef 0.0 in the frozen 13-col) and `venue_winpct_diff`
(10.9% coverage, reversed in 2026H1) are EXCLUDED up front and
never tested. The 17-col set is NOT adopted as a block.

Outputs (with the default --out-tag _d1d2):
logreg_round4_wta_d1d2.json + wta_rows_d1d2.pkl. The locked test
is never run here; test rows are built but never read. (The
filenames do NOT carry the "rescreen2016" infix: --out-tag
replaces the suffix after "logreg_round4_wta" / "wta_rows".)

Original docstring follows (procedure unchanged):

  run_logreg_all.py (batches 1-9: form, fatigue, welo, glicko,
    age, h2h, joint-serve)
  run_logreg_alternatives.py (serve-recent, serve-resid, age-x-serve,
    dominance, glicko-gate, glicko-shrink)
  run_logreg_benchmark.py (winpct, experience, ranking, welo-swap,
    venue, home)
  run_logreg_round4.py (point-serve, momentum, clutch, event-games,
    retirement, elo-x-bo5)
  run_logreg_home_x.py (home, home-x-elo, home-x-split, home-plus-ud)

One walk builds ALL 53 columns in the global COL registry (the ATP
runners each built a subset; here the union is built once, so every
batch reads the same rows). Selection is sequential forward
selection, exactly as in the ATP rounds: each batch is tested on
top of the current adopted set and adopted only if paired Brier
z vs current best <= Z_BAR on validation (WTA main-tour non-team
matches, 2023-2024, n = 5,089). Z_BAR defaults to -2.0 (the
ATP/WTA rule) and is settable with --z-bar (2026-12-08 rescreen:
-1.5). The alternatives round tests each alternative
independently on top of the adopted set and accumulates every
passer (ATP rule). The welo-swap / glicko-shrink tests replace
elo_diff head-to-head (ATP rule).

WTA differences from ATP (all documented in wta_const.py):
- Level mapping W/P/PM/I/T1-T5 -> A; scored set {A,F,G,M} after
  mapping; BJK Cup (D) and Olympics (O) excluded.
- Serve / point-serve / clutch states use WTA tour priors
  (wta_features.py); all other states are reused unchanged.
- Tour mean minutes, year-end rankings, IOC from wta_* tables.
- Pinnacle odds from Valuebetennis WTA files (tennis-data.co.uk
  is Cloudflare 403 from this VM).
- Test split is 2025 + 2026H1 (data ends 2026-05-25). The test set
  is built by the same walk but NEVER read here; the locked test
  runner (run_locked_test_wta.py) scores it once.

Near-line candidates (ret_self, event_games, serve_joint,
home_x_elo, glicko_gate) are re-checked on validation at the end,
each alone on top of the final set, with subgroup analysis for
ret_self. The relaxed rule for the rare high-prior ret_self
(2026-11-19 user rule): if overall validation z is in [-1.5, -1.0]
AND the subgroup (ret_self != 0) z <= -1.5, adopt with the
coefficient shrunk by 0.5 (column pre-scaled in the cached rows)
and confirm on the test set. The other four candidates are dense
and keep the z <= -2 bar.

Writes scripts/backtest/outputs/logreg_round4_wta.json (mirrors the
ATP logreg_round4.json structure) and caches the rows in
scripts/backtest/outputs/wta_rows.pkl for the locked test runner.
Does not commit, does not push, does not touch ATP files, web/,
or api.py.

Usage (repo root, project venv):
    .venv/bin/python -m scripts.backtest.run_logreg_wta [--z-bar -1.5] [--out-tag _z15]

Outputs go to scripts/backtest/outputs/logreg_round4_wta{tag}.json
(tag "" = the standard -2.0 output) and wta_rows{tag}.pkl. The
locked test is never run here; test rows are built but never read.
"""

import argparse
import datetime as _dt
import json
import math
import pickle
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from align import _is_team_exhibition  # noqa: E402
from elo_state import EloState  # noqa: E402
from features import (  # noqa: E402
    ChallEloState,
    DominanceState,
    EventState,
    FatigueState,
    FormState,
    H2HState,
    RetirementState,
    VenueState,
    WEloState,
    WeeklyRankings,
    WinRateState,
    age_years,
    approx_match_date,
    chall_qual_sort_key,
    elo_high_rd_interaction,
    fit_rate_vs_elo,
    load_chall_qual_matches,
    main_match_sort_key,
    parse_score,
    serve_residual,
)
from glicko import compute_glicko_features  # noqa: E402
from logreg import (  # noqa: E402
    COL,
    FEATURE_NAMES,
    Standardizer,
    fit_logreg,
    predict_proba,
    tour_mean_minutes,
)
from metrics import paired_diff, score_outcome  # noqa: E402
from run_logreg_serve import (  # noqa: E402
    _fit_and_select,
    _paired_vs_baseline,
    _p_winner,
)
from wta_const import (  # noqa: E402
    WTA_LEVEL_TO_A,
    WTA_MAIN_TOUR_LEVELS,
    wta_mapped_level,
    wta_tournament_country,
)
from wta_features import (  # noqa: E402
    WTAClutchState,
    WTAPointServeState,
    WTARecentServeState,
    WTAServeState,
)
from wta_cpi import CPI_CENTER, CPI_SCALE, load_cpi_wta  # noqa: E402
from wta_acepace import SCALE as ACEPACE_SCALE, load_acepace_wta  # noqa: E402
from wta_serveelo import ServeEloState  # noqa: E402
from wta_load import (  # noqa: E402
    get_wta_connection,
    load_dob_wta,
    load_hand_wta,
    load_ioc_wta,
    load_matches_with_serve_wta,
    load_year_end_rankings_wta,
)
from wta_odds import matched_pinnacle_keys_wta  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent / "outputs"
ROWS_CACHE = OUT_DIR / "wta_rows.pkl"

# WTA-only extra columns (2026-12-08 rescreen): handedness pairing +
# court-pace x hold. Appended to a LOCAL copy of the registry so the
# shared ATP registry in logreg.py (and every ATP runner) is untouched.
# Earlier indices 0-52 are unchanged.
# (2026-12-09 ace-pace round): ace-pace x hold + ace-pace x elo,
# replacing the CPI pace source (coverage 19.3% -> 86.6% validation).
# (2026-12-09 serve-elo round): paired serve/return Elo diffs
# (wta_serveelo.py); indices 0-56 unchanged.
FEATURE_NAMES = list(FEATURE_NAMES) + [
    "hand_lr_diff", "pace_x_hold_diff",
    "acepace_x_hold_diff", "acepace_x_elo_diff",
    "serve_elo_diff", "return_elo_diff",
    # D3b (Phase D): D1 rest split + approx-date games windows, D2
    # weekly pre-match rankings. Appended last (indices 59-64) so
    # 0-58 are unchanged and old pickles stay comparable.
    "acute_rest_diff", "layoff_logdays_diff",
    "games7_clean_diff", "games14_clean_diff",
    "weekly_logrank_diff", "weekly_logpoints_diff",
    # D4 (Phase D): separate Challenger/Qualifying Elo diff.
    # Appended last (index 65) so 0-64 are unchanged.
    "chall_elo_diff",
]
COL = {name: i for i, name in enumerate(FEATURE_NAMES)}
N_COLS = len(FEATURE_NAMES)  # 66: ATP registry + 3 home-x + 6 WTA-new + 6 D1/D2 + 1 D4

# D3b: frozen locked-test cutoff. The DB now runs to 2026-11-16,
# but the frozen locked test is 2025 + 2026H1, data to 2026-05-25
# (n=3,675: 2025 2,427 + 2026H1 1,248, verified by count before
# the rebuild). Matches after the cutoff are dropped before the
# walk so the test split is exactly the frozen set.
FROZEN_TEST_CUTOFF = _dt.date(2026, 5, 25)

# D3b replacement rule (Worker 3 bug #7): the new D1/D2 features
# correlate strongly with the old ones (games7_clean vs games7
# 0.86, games14_clean vs games14 0.91; acute_rest vs rest_diff
# 0.45, layoff_logdays vs rest_diff 0.51), so a new feature may
# enter ONLY as a replacement for its old counterpart, never
# alongside it. Map: new column -> old column(s) it replaces.
# acute_rest + layoff_logdays jointly split rest_diff; the two
# clean games windows replace games7/games14; the weekly-rank
# diffs replace the year-end ranking diffs (D2's purpose).
NEW_D1D2_COLS = ["acute_rest_diff", "layoff_logdays_diff",
                 "games7_clean_diff", "games14_clean_diff",
                 "weekly_logrank_diff", "weekly_logpoints_diff"]
REPLACEMENTS = {
    "acute_rest_diff": ["rest_diff"],
    "layoff_logdays_diff": ["rest_diff"],
    "games7_clean_diff": ["games7_diff"],
    "games14_clean_diff": ["games14_diff"],
    "weekly_logrank_diff": ["logrank_diff"],
    "weekly_logpoints_diff": ["logpoints_diff"],
}
# The reverse map, for the run_batch guard: an old column may not
# be adopted while its new replacement is already in the set.
REPLACED_BY = {}
for _new, _olds in REPLACEMENTS.items():
    for _old in _olds:
        REPLACED_BY.setdefault(_old, []).append(_new)

# D4: WTA Challenger/Qualifying files (Sackmann qual_itf).
# Downloaded 2026-12-31 from the HuggingFace mirror
# Aneeshers/tennis-sackmann-archive into data/raw/tennis_wta/
# (the repo's WTA raw dir; 57 files, 1968-2024). The runner
# loads to the frozen locked-test cutoff (FROZEN_TEST_CUTOFF),
# not to 2026, so no post-cutoff qual match can feed a test row.
WTA_QUAL_ITF_GLOB = str(REPO_ROOT / "data" / "raw" / "tennis_wta"
                        / "wta_matches_qual_itf_*.csv")
# D4: chall_elo_diff has NO old counterpart (it is a new signal
# alongside elo_diff, not a replacement), so it appears in
# neither REPLACEMENTS map; the run_batch guard lets it through
# as a fresh add.
NEW_D4_COLS = ["chall_elo_diff"]

import run_logreg_wta_rescreen2016_d1d2 as wta_d1d2_orig  # noqa: E402
# ^ imported BEFORE the _rls.FEATURE_NAMES rebind below: the
# original module rebinds it to its own 65-col list on import,
# and this module's own rebind (66-col) must come after, so
# _fit_and_select sees the D4-extended registry at call time.
# The original module's build_rows_wta keeps its own 65-col
# globals and is used only for the identity check.
import run_logreg_serve as _rls  # noqa: E402
# _fit_and_select resolves FEATURE_NAMES in its own module namespace;
# point it at the WTA-extended list (indices 0-52 unchanged). This
# rebinds only the imported reference inside this process; the shared
# ATP files on disk are untouched.
_rls.FEATURE_NAMES = FEATURE_NAMES

# Adoption bar for the sequential screening (paired Brier z vs
# current best). Default -1.645 (Au, Dec 30, 2026: two-tier rule,
# 5% one-sided single-feature entry; the old -2.0 is kept only via
# an explicit --z-bar for comparison runs); --z-bar overrides.
Z_BAR = -1.645

# Minimum career service games for a player snapshot to enter the
# Elo-implied hold mapping fit (same as ATP alternatives round).
RATE_FIT_MIN_GAMES = 50


def _is_scored(m):
    return (wta_mapped_level(m["tourney_level"]) in WTA_MAIN_TOUR_LEVELS
            and not _is_team_exhibition(m["tourney_name"]))


def _split_for(year):
    if year <= 2022:
        return "train"
    if year <= 2024:
        return "validate"
    return "test"


def _rank_feats(rankings, a_id, b_id, year):
    """(logrank_diff, logpoints_diff) from the previous year's
    year-end ranking. Positive means A is better ranked / has more
    points. Either side missing -> 0 for that component."""
    ra = rankings.get((a_id, year - 1))
    rb = rankings.get((b_id, year - 1))
    if ra is None or rb is None or ra[0] is None or rb[0] is None:
        logrank_d = 0.0
    else:
        logrank_d = math.log(rb[0]) - math.log(ra[0])
    if ra is None or rb is None or ra[1] is None or rb[1] is None:
        logpoints_d = 0.0
    else:
        logpoints_d = math.log(ra[1] + 1) - math.log(rb[1] + 1)
    return logrank_d, logpoints_d


def _home_diff(ioc, a_id, b_id, country):
    """A-minus-B home flag (-1/0/1); unknown country -> 0."""
    if country is None:
        return 0.0
    ha = 1.0 if ioc.get(a_id) == country else 0.0
    hb = 1.0 if ioc.get(b_id) == country else 0.0
    return ha - hb


def fit_elo_implied_rates_wta(matches):
    """OLS mapping of hold/break on overall Elo, train data only.

    Mirror of run_logreg_alternatives.fit_elo_implied_rates, with
    the WTA ServeState (WTA priors). Walks matches to 2022-12-31,
    snapshots every player with >= 50 career service games
    (overall Elo, shrunk overall hold, shrunk overall break).
    """
    elo = EloState()
    serve = WTAServeState()
    for m in matches:
        if m["tourney_date"].year > 2022:
            break
        elo.update(m["winner_id"], m["loser_id"], m["surface"])
        serve.update(
            m["winner_id"], m["loser_id"], m["surface"],
            m["w_sv_gms"], m["w_bp_faced"], m["w_bp_saved"],
            m["l_sv_gms"], m["l_bp_faced"], m["l_bp_saved"],
        )
    snapshots = []
    for pid, entry in serve._players.items():
        svc_played = entry["overall"][1]
        if svc_played < RATE_FIT_MIN_GAMES:
            continue
        hold, brk = serve.rates(pid, None)
        snapshots.append((elo.blended(pid, None)[0], hold, brk))
    coefs = fit_rate_vs_elo(snapshots)
    return coefs, len(snapshots)


def rd_median_threshold(matches, glicko):
    """Median max-RD over train scored matches (train only)."""
    maxs = []
    for m in matches:
        if m["tourney_date"].year > 2022:
            continue
        if not _is_scored(m):
            continue
        rd_a, rd_b = glicko.get((m["tourney_id"], m["match_num"]),
                                (350.0, 350.0))
        maxs.append(max(rd_a, rd_b))
    return statistics.median(maxs)


def build_rows_wta_d4(matches, dob, tour_mean_min, rankings, ioc,
                     glicko, rd_threshold, rate_coefs, hand=None, cpi=None,
                     acepace=None, weekly=None, qual=None):
    """One walk. Returns rows for scored WTA matches, year >= 2001,
    plus a coverage dict.

    Row x is indexed by the local COL registry (N_COLS = 66
    entries): the ATP registry (53) plus the WTA-only hand_lr_diff,
    pace_x_hold_diff, acepace_x_hold_diff, acepace_x_elo_diff,
    serve_elo_diff and return_elo_diff, plus the six D3b D1/D2
    columns (indices 59-64), plus the D4 column (index 65).

    D3b fatigue: TWO FatigueState instances. `fatigue` is fed plain
    tourney_dates exactly as before, so rest_diff / games7_diff /
    games14_diff / prevmin_diff are bit-identical to the D3a rows.
    `fatigue_approx` is fed match_date=approx_match_date(...) and
    serves only the new D1 columns (diffs_split + diffs_clean).
    A single shared state fed with approx dates would distort the
    old columns (rest measured from a later last_date goes
    negative and clamps to 0), so the split state is load-bearing,
    not cosmetic. `weekly` is a WeeklyRankings (D2); the weekly
    diffs are read against the approx match date (the day the match
    was played), strictly-before, same convention as rank_before.

    D4: ONE ChallEloState, fed ONLY on Challenger/Qualifying
    matches (qual= rows from load_chall_qual_matches, pre-sorted
    by chall_qual_sort_key). Before the features of each main
    match are read, the pointer advances through every qual match
    whose sort key is strictly less than the current main match's
    main_match_sort_key (see features.py D4 header). No other
    state ever sees a qual match, so columns 0-64 are
    bit-identical to the D1/D2 rows (verified by the identity
    check in main()). qual=None -> chall_elo_diff stays 0.0
    (defensive; main() always passes one).

    Handedness: hand_lr_diff is +1 when A is left-handed and B
    right-handed, -1 for the reverse, 0 otherwise (same hand, or
    either hand unknown). A plain left-share diff is algebraically
    identical on known R/L hands, so no second column. Court pace
    (CPI): pace_c = (CPI - 35.0) / 10.0 for the (tournament, year),
    missing CPI -> 0 (neutral); the column is pace_c x career
    surface hold diff. Ace pace: acepace_c = (prior-3-year mean
    ace-rate rating - 1.0) / 0.15 for the (tournament, year), see
    wta_acepace.py (walk-forward: only prior years of the same
    event); missing -> 0 (neutral). acepace_x_hold_diff =
    acepace_c x career surface hold diff; acepace_x_elo_diff =
    acepace_c x elo_diff. `hand` maps player_id -> 'R'/'L'/'U'/None;
    `cpi` maps (tourney_name, year) -> CPI; `acepace` maps
    (tourney_name stripped, year) -> pace_c. Serve Elo / return Elo
    (wta_serveelo.py): paired 1500-start, K=32 ratings updated on
    service games held, expected hold centered on the WTA tour hold
    prior (offset +106.1); serve_elo_diff / return_elo_diff are the
    A-minus-B diffs, 0.0 when both players are still at prior.
    """
    elo = EloState()
    serve = WTAServeState()
    recent_serve = WTARecentServeState()
    point_serve = WTAPointServeState()
    form = FormState()
    fatigue = FatigueState(tour_mean_minutes=tour_mean_min)
    # D3b: second fatigue state, fed with approx match dates, for
    # the D1 columns only (see build_rows_wta_d4 docstring).
    fatigue_approx = FatigueState(tour_mean_minutes=tour_mean_min)
    # D4: parallel Challenger/Qualifying Elo (see docstring).
    chall_elo = ChallEloState()
    qi = 0
    n_qual = len(qual) if qual is not None else 0
    welo = WEloState()
    h2h = H2HState()
    dominance = DominanceState()
    clutch = WTAClutchState()
    event = EventState()
    retire = RetirementState()
    winrate = WinRateState()
    venue = VenueState()
    serveelo = ServeEloState()
    rows = []
    cov = {"point_serve_n": 0, "point_serve_ok": 0,
           "clutch_tb_n": 0, "clutch_tb_any": 0,
           "ret_flag_n": 0, "ret_flag_nonzero": 0,
           "rank_both": 0, "rank_n": 0,
           "venue_prior3": 0, "venue_n": 0,
           "home_known": 0, "home_n": 0, "home_nonzero": 0,
           "home_ud_n": 0, "home_ud_nonzero": 0,
           "hand_n": 0, "hand_both_known": 0, "hand_lr_nonzero": 0,
           "pace_n": 0, "pace_known": 0, "pace_nonzero": 0,
           "acepace_n": 0, "acepace_known": 0, "acepace_nonzero": 0,
           "acepace_elo_nonzero": 0,
           "serveelo_n": 0, "serveelo_both_hist": 0,
           "serveelo_nonzero": 0,
           # D3b: new-feature coverage (year >= 2023 rows only, as
           # above -- validate + frozen test combined).
           "d1d2_n": 0,
           "acute_nonzero": 0, "layoff_nonzero": 0,
           "g7c_nonzero": 0, "g14c_nonzero": 0,
           "weekly_n": 0, "weekly_both": 0, "weekly_nonzero": 0,
           # D4: new-feature coverage (same rows).
           "d4_n": 0, "d4_nonzero": 0, "d4_both_hist": 0}
    for m in matches:
        date = m["tourney_date"]
        year = date.year
        # D3b: reconstructed match date (tourney start + round
        # offset), computed for EVERY match (scored or not) because
        # the fatigue_approx state update below needs it too.
        approx_date = approx_match_date(date, m.get("round"))
        # D4: advance the Challenger/Qualifying pointer before any
        # feature is read for this match (see function docstring).
        if qual is not None:
            mkey = main_match_sort_key(m)
            while qi < n_qual and chall_qual_sort_key(qual[qi]) < mkey:
                chall_elo.update_match(qual[qi])
                qi += 1
        w_id, l_id = m["winner_id"], m["loser_id"]
        a_id, b_id = (w_id, l_id) if w_id < l_id else (l_id, w_id)
        w_games, l_games, _sets, retired, walkover = parse_score(m.get("score"))
        total_games = w_games + l_games
        p_base_winner, _, _, _ = elo.predict(w_id, l_id, m["surface"])
        if year >= 2001 and _is_scored(m):
            y = 1 if a_id == w_id else 0
            p_cal_a, p_blended_a, blended_a, blended_b = elo.predict(
                a_id, b_id, m["surface"])
            elo_diff = blended_a - blended_b
            # D4: Challenger/Qualifying Elo diff, pre-match state.
            chall_d = chall_elo.diff(a_id, b_id, m["surface"])
            hold_d, brk_d = serve.diffs(a_id, b_id, m["surface"])
            ha, hb = (hand or {}).get(a_id), (hand or {}).get(b_id)
            hand_lr = 1.0 if ha == "L" and hb == "R" else (
                -1.0 if ha == "R" and hb == "L" else 0.0)
            cpi_v = (cpi or {}).get((m["tourney_name"], year))
            pace_c = 0.0 if cpi_v is None else (cpi_v - CPI_CENTER) / CPI_SCALE
            pace_x_hold = pace_c * hold_d
            acepace_c = (acepace or {}).get(
                (m["tourney_name"].strip(), year), 0.0)
            acepace_x_hold = acepace_c * hold_d
            acepace_x_elo = acepace_c * elo_diff
            serve_elo_d, ret_elo_d, both_hist = serveelo.diffs(a_id, b_id)
            f2m, f10, r2m, r10 = form.diffs(a_id, b_id, date)
            rest_d, g7_d, g14_d, pmin_d = fatigue.diffs(a_id, b_id, date)
            # D3b (D1): split rest + clean games windows, read from
            # the approx-dated state against the approx match date.
            acute_d, layoff_d = fatigue_approx.diffs_split(
                a_id, b_id, approx_date)
            g7c_d, g14c_d = fatigue_approx.diffs_clean(
                a_id, b_id, approx_date)
            # D3b (D2): weekly pre-match ranking diffs, strictly
            # before the approx match date. weekly=None -> neutral
            # 0.0 (defensive; the runner always passes one).
            if weekly is not None:
                wlr_d, wlp_d = weekly.weekly_rank_diff(
                    a_id, b_id, approx_date)
            else:
                wlr_d, wlp_d = 0.0, 0.0
            welo_d = welo.diff(a_id, b_id, m["surface"])
            rd_a, rd_b = glicko.get(
                (m["tourney_id"], m["match_num"]), (350.0, 350.0))
            rd_d = rd_a - rd_b
            mean_rd = 0.5 * (rd_a + rd_b)
            elo_x_rd = elo_diff / (1.0 + mean_rd / 350.0)
            age_a = age_years(dob.get(a_id), date)
            age_b = age_years(dob.get(b_id), date)
            age_d = 0.0 if age_a is None or age_b is None else age_a - age_b
            bo5 = 1.0 if m.get("best_of") == 5 else 0.0
            close = 1.0 - abs(2.0 * p_blended_a - 1.0)
            h_k3, h_k5, h_k10 = h2h.diffs(a_id, b_id)
            hold_rec_d, brk_rec_d = recent_serve.diffs(
                a_id, b_id, m["surface"], date)
            elo_ov_a = elo.blended(a_id, None)[0]
            elo_ov_b = elo.blended(b_id, None)[0]
            hold_ov_a, brk_ov_a = serve.rates(a_id, None)
            hold_ov_b, brk_ov_b = serve.rates(b_id, None)
            hold_resid_d = (
                serve_residual(hold_ov_a, elo_ov_a, rate_coefs["hold"])
                - serve_residual(hold_ov_b, elo_ov_b, rate_coefs["hold"]))
            brk_resid_d = (
                serve_residual(brk_ov_a, elo_ov_a, rate_coefs["break"])
                - serve_residual(brk_ov_b, elo_ov_b, rate_coefs["break"]))
            age_x_hold_d = age_d * hold_d
            dominance_d = dominance.diff(a_id, b_id)
            elo_x_highrd = elo_high_rd_interaction(
                elo_diff, rd_a, rd_b, rd_threshold)
            wp_d, swp_d, exp_d, sexp_d = winrate.diffs(
                a_id, b_id, m["surface"])
            logrank_d, logpoints_d = _rank_feats(rankings, a_id, b_id, year)
            venue_d = venue.diff(a_id, b_id, m["tourney_id"])
            country = wta_tournament_country(m["tourney_name"], date)
            home_d = _home_diff(ioc, a_id, b_id, country)
            home_x_elo = home_d * elo_diff
            home_x_ud = max(0.0, -elo_diff * home_d)
            home_x_fav = max(0.0, elo_diff * home_d)
            (first_d, second_d, ace_d, df_d,
             bpc_d, bps_d) = point_serve.diffs(a_id, b_id, m["surface"])
            mom_d = form.momentum_diff(a_id, b_id, date)
            tb_d, dec_d, come_d = clutch.diffs(a_id, b_id)
            ev_d = event.diff(a_id, b_id, m["tourney_id"])
            ret_s_d, ret_o_d = retire.diffs(a_id, b_id, date)
            x = [0.0] * N_COLS
            x[COL["elo_diff"]] = elo_diff
            x[COL["hold_diff"]] = hold_d
            x[COL["break_diff"]] = brk_d
            x[COL["form2m_diff"]] = f2m
            x[COL["form10_diff"]] = f10
            x[COL["resid2m_diff"]] = r2m
            x[COL["resid10_diff"]] = r10
            x[COL["rest_diff"]] = rest_d
            x[COL["games7_diff"]] = g7_d
            x[COL["games14_diff"]] = g14_d
            x[COL["prevmin_diff"]] = pmin_d
            x[COL["welo_diff"]] = welo_d
            x[COL["rd_diff"]] = rd_d
            x[COL["elo_x_rdshrink"]] = elo_x_rd
            x[COL["age_diff"]] = age_d
            x[COL["age_x_bo5"]] = age_d * bo5
            x[COL["age_x_close"]] = age_d * close
            x[COL["age_x_load7"]] = age_d * g7_d
            x[COL["h2h_k3"]] = h_k3
            x[COL["h2h_k5"]] = h_k5
            x[COL["h2h_k10"]] = h_k10
            x[COL["hold_rec_diff"]] = hold_rec_d
            x[COL["break_rec_diff"]] = brk_rec_d
            x[COL["hold_resid_diff"]] = hold_resid_d
            x[COL["break_resid_diff"]] = brk_resid_d
            x[COL["age_x_hold_diff"]] = age_x_hold_d
            x[COL["dominance_diff"]] = dominance_d
            x[COL["elo_x_highrd"]] = elo_x_highrd
            x[COL["winpct_diff"]] = wp_d
            x[COL["surf_winpct_diff"]] = swp_d
            x[COL["exp_diff"]] = exp_d
            x[COL["surf_exp_diff"]] = sexp_d
            x[COL["logrank_diff"]] = logrank_d
            x[COL["logpoints_diff"]] = logpoints_d
            x[COL["venue_winpct_diff"]] = venue_d
            x[COL["home_diff"]] = home_d
            x[COL["first_win_diff"]] = first_d
            x[COL["second_win_diff"]] = second_d
            x[COL["ace_rate_diff"]] = ace_d
            x[COL["df_rate_diff"]] = df_d
            x[COL["bp_conv_diff"]] = bpc_d
            x[COL["bp_save_diff"]] = bps_d
            x[COL["momentum_diff"]] = mom_d
            x[COL["tb_winpct_diff"]] = tb_d
            x[COL["decset_winpct_diff"]] = dec_d
            x[COL["comeback_diff"]] = come_d
            x[COL["event_games_diff"]] = ev_d
            x[COL["ret_self_diff"]] = ret_s_d
            x[COL["ret_opp_diff"]] = ret_o_d
            x[COL["elo_x_bo5"]] = elo_diff * bo5
            x[COL["home_x_elo"]] = home_x_elo
            x[COL["home_x_underdog"]] = home_x_ud
            x[COL["home_x_fav"]] = home_x_fav
            x[COL["hand_lr_diff"]] = hand_lr
            x[COL["pace_x_hold_diff"]] = pace_x_hold
            x[COL["acepace_x_hold_diff"]] = acepace_x_hold
            x[COL["acepace_x_elo_diff"]] = acepace_x_elo
            x[COL["serve_elo_diff"]] = serve_elo_d
            x[COL["return_elo_diff"]] = ret_elo_d
            # D3b (D1/D2 new columns, indices 59-64).
            x[COL["acute_rest_diff"]] = acute_d
            x[COL["layoff_logdays_diff"]] = layoff_d
            x[COL["games7_clean_diff"]] = g7c_d
            x[COL["games14_clean_diff"]] = g14c_d
            x[COL["weekly_logrank_diff"]] = wlr_d
            x[COL["weekly_logpoints_diff"]] = wlp_d
            # D4 new column (index 65).
            x[COL["chall_elo_diff"]] = chall_d
            assert len(x) == N_COLS, (len(x), N_COLS)
            rows.append({
                "year": year,
                "split": _split_for(year),
                "x": x,
                "y": y,
                "p_base_winner": p_base_winner,
                "key": (m["tourney_id"], m["match_num"]),
            })
            if year >= 2023:
                cov["point_serve_n"] += 1
                if (m["w_svpt"] is not None and m["l_svpt"] is not None
                        and m["w_1st_in"] is not None
                        and m["l_1st_in"] is not None):
                    cov["point_serve_ok"] += 1
                cov["clutch_tb_n"] += 1
                if tb_d != 0.0 or dec_d != 0.0 or come_d != 0.0:
                    cov["clutch_tb_any"] += 1
                cov["ret_flag_n"] += 1
                if ret_s_d != 0.0 or ret_o_d != 0.0:
                    cov["ret_flag_nonzero"] += 1
                cov["rank_n"] += 1
                if (rankings.get((a_id, year - 1)) is not None
                        and rankings.get((b_id, year - 1)) is not None):
                    cov["rank_both"] += 1
                cov["venue_n"] += 1
                if (venue.n_prior(a_id, m["tourney_id"]) >= 3
                        or venue.n_prior(b_id, m["tourney_id"]) >= 3):
                    cov["venue_prior3"] += 1
                cov["home_n"] += 1
                if country is not None:
                    cov["home_known"] += 1
                if home_d != 0.0:
                    cov["home_nonzero"] += 1
                    cov["home_ud_n"] += 1
                    if home_x_ud > 0.0:
                        cov["home_ud_nonzero"] += 1
                cov["hand_n"] += 1
                if ha in ("R", "L") and hb in ("R", "L"):
                    cov["hand_both_known"] += 1
                if hand_lr != 0.0:
                    cov["hand_lr_nonzero"] += 1
                cov["pace_n"] += 1
                if cpi_v is not None:
                    cov["pace_known"] += 1
                if pace_x_hold != 0.0:
                    cov["pace_nonzero"] += 1
                cov["acepace_n"] += 1
                if (m["tourney_name"].strip(), year) in (acepace or {}):
                    cov["acepace_known"] += 1
                if acepace_x_hold != 0.0:
                    cov["acepace_nonzero"] += 1
                if acepace_x_elo != 0.0:
                    cov["acepace_elo_nonzero"] += 1
                cov["serveelo_n"] += 1
                if both_hist:
                    cov["serveelo_both_hist"] += 1
                if serve_elo_d != 0.0 or ret_elo_d != 0.0:
                    cov["serveelo_nonzero"] += 1
                # D3b: new-feature coverage.
                cov["d1d2_n"] += 1
                if acute_d != 0.0:
                    cov["acute_nonzero"] += 1
                if layoff_d != 0.0:
                    cov["layoff_nonzero"] += 1
                if g7c_d != 0.0:
                    cov["g7c_nonzero"] += 1
                if g14c_d != 0.0:
                    cov["g14c_nonzero"] += 1
                cov["weekly_n"] += 1
                if weekly is not None:
                    if (weekly.rank_before(a_id, approx_date) is not None
                            and weekly.rank_before(b_id, approx_date)
                            is not None):
                        cov["weekly_both"] += 1
                if wlr_d != 0.0 or wlp_d != 0.0:
                    cov["weekly_nonzero"] += 1
                # D4: new-feature coverage.
                cov["d4_n"] += 1
                if chall_d != 0.0:
                    cov["d4_nonzero"] += 1
                if (chall_elo.has_history(a_id)
                        and chall_elo.has_history(b_id)):
                    cov["d4_both_hist"] += 1
        # Update AFTER features were read: no leakage by construction.
        elo.update(w_id, l_id, m["surface"])
        serve.update(
            w_id, l_id, m["surface"],
            m["w_sv_gms"], m["w_bp_faced"], m["w_bp_saved"],
            m["l_sv_gms"], m["l_bp_faced"], m["l_bp_saved"],
        )
        recent_serve.update(
            w_id, l_id, m["surface"], date,
            m["w_sv_gms"], m["w_bp_faced"], m["w_bp_saved"],
            m["l_sv_gms"], m["l_bp_faced"], m["l_bp_saved"],
        )
        point_serve.update(
            w_id, l_id, m["surface"],
            m["w_svpt"], m["w_1st_in"], m["w_1st_won"], m["w_2nd_won"],
            m["w_ace"], m["w_df"], m["w_bp_faced"], m["w_bp_saved"],
            m["l_svpt"], m["l_1st_in"], m["l_1st_won"], m["l_2nd_won"],
            m["l_ace"], m["l_df"], m["l_bp_faced"], m["l_bp_saved"],
        )
        form.update(w_id, l_id, date, p_base_winner)
        fatigue.update(w_id, l_id, date, total_games, m.get("minutes"))
        # D3b: the approx-dated state is fed the SAME match with
        # match_date=approx_match_date (its last_date / games entries
        # are keyed by the reconstructed played date).
        fatigue_approx.update(w_id, l_id, date, total_games,
                              m.get("minutes"), match_date=approx_date)
        welo.update(w_id, l_id, m["surface"], w_games, total_games,
                    retired=retired, walkover=walkover)
        h2h.update(w_id, l_id)
        dominance.update(w_id, l_id, w_games, total_games,
                         retired=retired, walkover=walkover)
        clutch.update(w_id, l_id, m.get("score"), m.get("best_of"))
        event.update(w_id, l_id, m["tourney_id"], total_games)
        retire.update(w_id, l_id, date, retired)
        winrate.update(w_id, l_id, m["surface"])
        venue.update(w_id, l_id, m["tourney_id"])
        serveelo.update(
            w_id, l_id,
            m["w_sv_gms"], m["w_bp_faced"], m["w_bp_saved"],
            m["l_sv_gms"], m["l_bp_faced"], m["l_bp_saved"],
        )
    cov["serveelo_players_with_hist"] = len(serveelo.n_serve_games)
    # D4: how much of the qual file the walk actually consumed
    # (rows dated after the last main match stay unfed; they
    # affect no row and are reported, not silently dropped).
    cov["d4_qual_rows"] = n_qual
    cov["d4_qual_fed"] = chall_elo.n_fed
    cov["d4_qual_skipped_walkover"] = chall_elo.n_skipped_walkover
    cov["d4_qual_skipped_same_player"] = chall_elo.n_skipped_same_player
    cov["d4_qual_players"] = chall_elo.n_players()
    return rows, cov


def _summarize(result, label, base_p_win, cur_p_win, val_rows, matched_keys):
    """Attach paired diffs + vs-Pinnacle D; strip the prob list."""
    p_win = result["p_winner_val"]
    result["paired_vs_baseline"] = _paired_vs_baseline(p_win, base_p_win)
    result["paired_vs_current_best"] = _paired_vs_baseline(p_win, cur_p_win)
    for key in ("paired_vs_baseline", "paired_vs_current_best"):
        result[key] = {k: (float(v) if isinstance(v, float) else v)
                       for k, v in result[key].items()}
    val_pos = {r["key"]: i for i, r in enumerate(val_rows)}
    keys = [k for k in matched_keys if k in val_pos]
    result["vs_pinnacle"] = paired_diff(
        [p_win[val_pos[k]] for k in keys],
        [matched_keys[k] for k in keys])
    del result["p_winner_val"]
    d = result["paired_vs_current_best"]
    print(f"  {label}: C={result['C']} l1={result['l1_ratio']} "
          f"val Brier={result['val_brier']:.4f} "
          f"vs current-best D={d['D']:.4f} z={d['z']:.2f} "
          f"vs baseline D={result['paired_vs_baseline']['D']:.4f} "
          f"z={result['paired_vs_baseline']['z']:.2f} "
          f"vs Pinnacle D={result['vs_pinnacle']['D']:.4f}")
    return result


def _fit_fixed(train_rows, rows, cols, C, l1_ratio):
    """One fit at a fixed (C, l1_ratio); returns probs + metrics."""
    Xtr = np.array([r["x"] for r in train_rows])[:, cols]
    ytr = np.array([r["y"] for r in train_rows])
    X = np.array([r["x"] for r in rows])[:, cols]
    y = np.array([r["y"] for r in rows])
    scaler = Standardizer().fit(Xtr)
    clf = fit_logreg(scaler.transform(Xtr), ytr, C, l1_ratio)
    p_a = predict_proba(clf, scaler.transform(X))
    p_win = [_p_winner(p, yy) for p, yy in zip(p_a, y)]
    m = score_outcome(p_win)
    return {
        "C": C, "l1_ratio": l1_ratio, "val_brier": m["brier"],
        "val_log_loss": m["log_loss"], "val_accuracy": m["accuracy"],
        "coef": [float(c) for c in clf.coef_[0]],
        "feature_names": [FEATURE_NAMES[c] for c in cols],
        "p_winner_val": p_win,
    }


def _subgroup(p_var, p_base, mask):
    """Paired Brier diff (variant minus base) on the masked subset."""
    idx = [i for i, m in enumerate(mask) if m]
    if len(idx) < 2:
        return {"n": len(idx), "D": None, "se": None, "z": None}
    d = paired_diff([p_var[i] for i in idx], [p_base[i] for i in idx])
    return {"n": len(idx), "D": d["D"], "se": d["se"], "z": d["z"]}


def main():
    ap = argparse.ArgumentParser(description="WTA model selection (validation only)")
    ap.add_argument("--z-bar", type=float, default=-1.645,
                    help="adoption bar: paired Brier z vs current best "
                         "(default -1.645, Au Dec 30 2026 two-tier rule; "
                         "old -2.0 only via an explicit --z-bar -2.0)")
    ap.add_argument("--out-tag", type=str, default="_d1d2_d4_z10",
                    help="suffix for output files (default _d1d2_d4_z10; "
                         "D4 safety: a bare run must NOT overwrite "
                         "logreg_round4_wta.json / wta_rows.pkl or the "
                         "D1/D2 z10 files)")
    ap.add_argument("--min-train-year", type=int, default=None,
                    help="D3a: restrict rows USED TO FIT to year >= N "
                         "(walk-forward states still built from 2001+; "
                         "default None = original 2001-2022 train)")
    args = ap.parse_args()
    global Z_BAR
    Z_BAR = args.z_bar
    print(f"z-bar = {Z_BAR}; out-tag = {args.out_tag!r}; "
          f"min-train-year = {args.min_train_year!r}")

    conn = get_wta_connection()
    matches = load_matches_with_serve_wta(conn, end_year=2026)
    # D3b: frozen locked-test cutoff. The DB now runs to 2026-11-16,
    # but the frozen locked test is 2025 + 2026H1, data to
    # 2026-05-25. Drop later matches BEFORE the walk so the test
    # split is exactly the frozen set (n=3,675) and no later match
    # can leak into any walk-forward state.
    n_loaded = len(matches)
    matches = [m for m in matches
               if m["tourney_date"] <= FROZEN_TEST_CUTOFF]
    print(f"Matches loaded (to 2026): {n_loaded}; after frozen "
          f"locked-test cutoff {FROZEN_TEST_CUTOFF}: {len(matches)} "
          f"(dropped {n_loaded - len(matches)} post-cutoff matches)")
    # D2: weekly pre-match rankings (Sackmann weekly files, loaded
    # once; they end 2026-06-08, which covers the frozen test
    # window to 2026-05-25).
    weekly = WeeklyRankings.from_csv_glob(
        str(REPO_ROOT / "data" / "raw" / "tennis_wta"
            / "wta_rankings_*.csv"))
    print(f"Weekly rankings loaded: {weekly.coverage()} "
          f"(dup keys dropped: {weekly.n_dup_keys_dropped}, "
          f"dup rows dropped: {weekly.n_dup_rows_dropped})")
    dob = load_dob_wta(conn)
    rankings = load_year_end_rankings_wta(conn)
    ioc = load_ioc_wta(conn)
    hand = load_hand_wta(conn)
    cpi = load_cpi_wta()
    acepace = load_acepace_wta()
    tour_mean_min = tour_mean_minutes(matches)
    print(f"Matches loaded (to 2026): {len(matches)}; "
          f"tour mean minutes (train) = {tour_mean_min:.1f}; "
          f"year-end ranking rows = {len(rankings)}; "
          f"players with IOC = {len(ioc)}; "
          f"players with known hand (R/L) = "
          f"{sum(1 for h in hand.values() if h in ('R', 'L'))}/{len(hand)}; "
          f"CPI entries = {len(cpi)}; ace-pace entries = {len(acepace)}")
    # D4: Challenger/Qualifying matches (Sackmann qual_itf files,
    # to the frozen locked-test cutoff -- same window as the
    # main-tour load after the cutoff filter above).
    qual, qual_stats = load_chall_qual_matches(
        [WTA_QUAL_ITF_GLOB], end_date=FROZEN_TEST_CUTOFF)
    print(f"Chall/Qual matches loaded: kept={qual_stats['n_rows_kept']} "
          f"(read {qual_stats['n_rows_read']}, "
          f"dropped after {FROZEN_TEST_CUTOFF}: "
          f"{qual_stats['n_dropped_after_end_date']}, skipped: "
          f"{qual_stats['n_skipped_no_ids'] + qual_stats['n_skipped_bad_date']}); "
          f"levels={qual_stats['levels']}; dates {qual_stats['date_range']}")
    assert all(chall_qual_sort_key(qual[i]) <= chall_qual_sort_key(qual[i + 1])
               for i in range(len(qual) - 1)), (
        "qual matches are not sorted by chall_qual_sort_key; "
        "the pointer advance in build_rows_wta_d4 requires it")

    # Pre-pass 1: Glicko RDs, then the train-median max-RD threshold.
    glicko = compute_glicko_features(matches)
    rd_threshold = rd_median_threshold(matches, glicko)
    print(f"RD gate threshold (median max-RD, train scored) = {rd_threshold:.1f}")

    # Pre-pass 2: Elo-implied hold/break mapping, train data only.
    rate_coefs, n_snap = fit_elo_implied_rates_wta(matches)
    print(f"Elo-implied rates fit on {n_snap} train player snapshots: "
          f"hold = {rate_coefs['hold'][0]:.4f} + {rate_coefs['hold'][1]:.6f}*Elo, "
          f"break = {rate_coefs['break'][0]:.4f} + {rate_coefs['break'][1]:.6f}*Elo")

    rows, cov = build_rows_wta_d4(matches, dob, tour_mean_min, rankings, ioc,
                                  glicko, rd_threshold, rate_coefs,
                                  hand=hand, cpi=cpi, acepace=acepace,
                                  weekly=weekly, qual=qual)
    train_rows_full = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "validate"]
    test_rows = [r for r in rows if r["split"] == "test"]
    print(f"Rows: train={len(train_rows_full)} validate={len(val_rows)} "
          f"test={len(test_rows)} (test built but NEVER read here)")
    # D3b: hard asserts on the frozen split counts. The fit set is
    # 2016-2022 (16,016, D3a-verified), validation 2023-2024
    # (5,089), and the test set must be EXACTLY the frozen locked
    # test (3,675). A mismatch here means the cutoff or the walk
    # changed, and selection must not proceed on a wrong test set.
    assert len(val_rows) == 5089, (
        f"validation rows {len(val_rows)} != 5089")
    assert len(test_rows) == 3675, (
        f"test rows {len(test_rows)} != frozen locked test 3675; "
        f"check FROZEN_TEST_CUTOFF / the match filter")
    print("  split counts verified: validate=5089, test=3675 (frozen)")
    # ---- D4: identity check vs the D1/D2 builder (new in this
    # copy; mirrors the ATP runner's check vs round-4). Old
    # columns (0-64) and the Elo baseline probability must be
    # bit-identical on every shared row key: the D4 wiring must
    # not move any existing feature. ----
    print("Identity check vs run_logreg_wta_rescreen2016_d1d2.build_rows_wta ...",
          flush=True)
    orig_rows, _orig_cov = wta_d1d2_orig.build_rows_wta(
        matches, dob, tour_mean_min, rankings, ioc,
        glicko, rd_threshold, rate_coefs,
        hand=hand, cpi=cpi, acepace=acepace, weekly=weekly)
    orig_by_key = {r["key"]: r for r in orig_rows}
    new_by_key = {r["key"]: r for r in rows}
    shared = sorted(set(orig_by_key) & set(new_by_key))
    print(f"  shared rows={len(shared)}, "
          f"orig-only={len(set(orig_by_key) - set(new_by_key))}, "
          f"new-only={len(set(new_by_key) - set(orig_by_key))}",
          flush=True)
    assert len(shared) == len(rows) == len(orig_rows), (
        f"row-key mismatch: shared {len(shared)}, new {len(rows)}, "
        f"orig {len(orig_rows)}")
    max_diff = {c: 0.0 for c in range(65)}
    max_pbase_diff = 0.0
    for key in shared:
        o, n = orig_by_key[key], new_by_key[key]
        assert len(o["x"]) == 65 and len(n["x"]) == N_COLS, (
            key, len(o["x"]), len(n["x"]))
        for c in range(65):
            d = abs(o["x"][c] - n["x"][c])
            if d > max_diff[c]:
                max_diff[c] = d
        max_pbase_diff = max(max_pbase_diff,
                             abs(o["p_base_winner"] - n["p_base_winner"]))
    worst = max(max_diff.values())
    print(f"  old columns 0-64: max |diff| over {len(shared)} shared "
          f"rows = {worst:.3e} (worst column: "
          f"{max(max_diff, key=max_diff.get)}); "
          f"max |p_base_winner diff| = {max_pbase_diff:.3e}", flush=True)
    assert worst == 0.0, (
        f"old columns MOVED vs D1/D2 (max |diff| {worst:.3e}); "
        f"rebuild is not a clean extension")
    assert max_pbase_diff == 0.0, (
        f"Elo baseline moved vs D1/D2 ({max_pbase_diff:.3e})")
    print("  identity check PASSED: old columns bit-identical", flush=True)
    # ---- D3a serve coverage (before vs after the min-train-year filter) ----
    # Raw-match level: share of loaded matches with serve stats present,
    # by year band (checks Carbon's claim: 0.0% 2001-2010, 11.9%
    # 2011-2015, 94.4-97.6% 2016-2024).
    bands = [(2001, 2010), (2011, 2015), (2016, 2022), (2023, 2024)]
    raw_cov = {}
    for lo, hi in bands:
        bm = [m for m in matches if lo <= m["tourney_date"].year <= hi]
        n_sv = sum(1 for m in bm if m.get("w_sv_gms") is not None)
        n_bp = sum(1 for m in bm if m.get("w_bp_faced") is not None)
        raw_cov[f"{lo}-{hi}"] = {
            "n_matches": len(bm),
            "w_sv_gms_present": n_sv,
            "w_sv_gms_share": (n_sv / len(bm) if bm else None),
            "w_bp_faced_present": n_bp,
            "w_bp_faced_share": (n_bp / len(bm) if bm else None),
        }
        print(f"  raw serve coverage {lo}-{hi}: w_sv_gms "
              f"{n_sv}/{len(bm)} "
              f"({n_sv / len(bm):.1%}) w_bp_faced {n_bp}/{len(bm)} "
              f"({n_bp / len(bm):.1%})")
    # Row level: share of TRAIN rows whose serve differentials are
    # non-zero (i.e. the row actually carries serve signal, not the
    # zero fallback), before (2001-2022) vs after (2016-2022) filter.
    def _row_serve_cov(rs):
        n = len(rs)
        h = sum(1 for r in rs if r["x"][COL["hold_diff"]] != 0.0)
        b = sum(1 for r in rs if r["x"][COL["break_diff"]] != 0.0)
        return {"n": n, "hold_diff_nonzero": h,
                "hold_diff_share": h / n if n else None,
                "break_diff_nonzero": b,
                "break_diff_share": b / n if n else None}
    row_cov_before = _row_serve_cov(train_rows_full)
    train_rows_2016 = [r for r in train_rows_full if r["year"] >= 2016]
    row_cov_after = _row_serve_cov(train_rows_2016)
    print(f"  row serve coverage train 2001-2022: hold_diff nonzero "
          f"{row_cov_before['hold_diff_nonzero']}/{row_cov_before['n']} "
          f"({row_cov_before['hold_diff_share']:.1%}), break_diff nonzero "
          f"{row_cov_before['break_diff_nonzero']}/{row_cov_before['n']} "
          f"({row_cov_before['break_diff_share']:.1%})")
    print(f"  row serve coverage train 2016-2022: hold_diff nonzero "
          f"{row_cov_after['hold_diff_nonzero']}/{row_cov_after['n']} "
          f"({row_cov_after['hold_diff_share']:.1%}), break_diff nonzero "
          f"{row_cov_after['break_diff_nonzero']}/{row_cov_after['n']} "
          f"({row_cov_after['break_diff_share']:.1%})")
    # The fit rows: full-history states, restricted fit set.
    if args.min_train_year is not None:
        train_rows = [r for r in train_rows_full
                      if r["year"] >= args.min_train_year]
        print(f"  D3a filter: fit rows restricted to "
              f">={args.min_train_year}: train={len(train_rows)} "
              f"(was {len(train_rows_full)}); validation unchanged "
              f"({len(val_rows)})")
    else:
        train_rows = train_rows_full
    # D3b: the D3a fit set is 2016-2022, 16,016 rows. Guard it the
    # same way as the test count above.
    if args.min_train_year == 2016:
        assert len(train_rows) == 16016, (
            f"fit rows {len(train_rows)} != D3a-verified 16016")
        print("  fit set verified: train 2016-2022 = 16016")
    print(f"Validation coverage: point-serve data present "
          f"{cov['point_serve_ok']}/{cov['point_serve_n']} "
          f"({cov['point_serve_ok'] / cov['point_serve_n']:.1%}); "
          f"any clutch column nonzero "
          f"{cov['clutch_tb_any']}/{cov['clutch_tb_n']} "
          f"({cov['clutch_tb_any'] / cov['clutch_tb_n']:.1%}); "
          f"any retirement flag nonzero "
          f"{cov['ret_flag_nonzero']}/{cov['ret_flag_n']} "
          f"({cov['ret_flag_nonzero'] / cov['ret_flag_n']:.1%}); "
          f"ranking both present {cov['rank_both']}/{cov['rank_n']} "
          f"({cov['rank_both'] / cov['rank_n']:.1%}); "
          f"venue >=3 prior {cov['venue_prior3']}/{cov['venue_n']} "
          f"({cov['venue_prior3'] / cov['venue_n']:.1%}); "
          f"tournament country known {cov['home_known']}/{cov['home_n']} "
          f"({cov['home_known'] / cov['home_n']:.1%}), "
          f"home flag nonzero {cov['home_nonzero']}, "
          f"home-underdog nonzero {cov['home_ud_nonzero']}/{cov['home_ud_n']}; "
          f"hand both known {cov['hand_both_known']}/{cov['hand_n']} "
          f"({cov['hand_both_known'] / cov['hand_n']:.1%}), "
          f"left-vs-right nonzero {cov['hand_lr_nonzero']}/{cov['hand_n']} "
          f"({cov['hand_lr_nonzero'] / cov['hand_n']:.1%}); "
          f"CPI present {cov['pace_known']}/{cov['pace_n']} "
          f"({cov['pace_known'] / cov['pace_n']:.1%}), "
          f"pace-x-hold nonzero {cov['pace_nonzero']}/{cov['pace_n']}; "
          f"ace-pace present {cov['acepace_known']}/{cov['acepace_n']} "
          f"({cov['acepace_known'] / cov['acepace_n']:.1%}), "
          f"ace-pace-x-hold nonzero {cov['acepace_nonzero']}/{cov['acepace_n']}, "
          f"ace-pace-x-elo nonzero {cov['acepace_elo_nonzero']}/{cov['acepace_n']}; "
          f"serve-elo both-history {cov['serveelo_both_hist']}/{cov['serveelo_n']} "
          f"({cov['serveelo_both_hist'] / cov['serveelo_n']:.1%}), "
          f"serve-elo nonzero {cov['serveelo_nonzero']}/{cov['serveelo_n']}, "
          f"players with serve history {cov['serveelo_players_with_hist']}")
    print(f"D4 coverage (validate + frozen test rows): chall_elo nonzero "
          f"{cov['d4_nonzero']}/{cov['d4_n']} "
          f"({cov['d4_nonzero'] / cov['d4_n']:.1%}); both players "
          f"with Chall/Qual history {cov['d4_both_hist']}/{cov['d4_n']} "
          f"({cov['d4_both_hist'] / cov['d4_n']:.1%}); qual rows fed "
          f"{cov['d4_qual_fed']}/{cov['d4_qual_rows']} "
          f"(skipped W/O {cov['d4_qual_skipped_walkover']}, "
          f"same-player {cov['d4_qual_skipped_same_player']}), "
          f"players with Chall/Qual history {cov['d4_qual_players']}")
    matched_keys = matched_pinnacle_keys_wta(matches, (2023, 2024),
                                             which="closing")
    base_p_win = [r["p_base_winner"] for r in val_rows]
    base_brier = score_outcome(base_p_win)["brier"]
    print(f"WTA locked-baseline validation Brier = {base_brier:.4f} "
          f"(ATP was 0.2185)")
    print(f"Pinnacle closing matched on validation: {len(matched_keys)}")

    # Current best: columns, fitted result, validation p_winner list.
    cur_cols = [COL["elo_diff"]]
    cur_best, _ = _fit_and_select(train_rows, val_rows, cur_cols, "elo-only")
    cur_p_win = cur_best["p_winner_val"]
    _summarize(cur_best, "elo-only (base)", base_p_win, cur_p_win,
               val_rows, matched_keys)

    results = {"elo-only": cur_best}
    adopted_cols = list(cur_cols)

    def run_batch(label, extra_cols, note=None, store=None):
        """Test one batch on top of the adopted set. Adopt iff
        paired z vs current best <= -2. Columns already adopted
        are skipped (no duplicate columns).

        D3b replacement guard: a batch is REFUSED (not tested) if
        it would put a new D1/D2 feature alongside its already
        adopted old counterpart, or an old column alongside its
        already adopted new replacement. The swap tests below are
        the only path that moves between old and new."""
        nonlocal adopted_cols, cur_best, cur_p_win
        for c in extra_cols:
            name = FEATURE_NAMES[c]
            for old in REPLACEMENTS.get(name, []):
                if COL[old] in adopted_cols:
                    print(f"  {label}: REFUSED by replacement rule "
                          f"({name} cannot coexist with adopted {old}); "
                          f"use the swap test")
                    return False
            for new in REPLACED_BY.get(name, []):
                if COL[new] in adopted_cols:
                    print(f"  {label}: REFUSED by replacement rule "
                          f"({name} cannot coexist with adopted {new}); "
                          f"use the swap test")
                    return False
        extra = [c for c in extra_cols if c not in adopted_cols]
        if not extra:
            print(f"  {label}: skipped (all columns already adopted)")
            return False
        cols = adopted_cols + extra
        best, _grid = _fit_and_select(train_rows, val_rows, cols, label)
        _summarize(best, label, base_p_win, cur_p_win, val_rows, matched_keys)
        d = best["paired_vs_current_best"]
        adopted = d["z"] <= Z_BAR
        best["adopted"] = adopted
        best["note"] = note
        (store if store is not None else results)[label] = best
        print(f"    -> {'ADOPT' if adopted else 'DROP'} "
              f"(paired z vs current best = {d['z']:.2f})")
        if adopted:
            adopted_cols = list(cols)
            refit, _ = _fit_and_select(train_rows, val_rows, cols,
                                       label + " (adopted refit)")
            cur_p_win = refit["p_winner_val"]
            cur_best = best
        return adopted

    def run_swap_or_fresh(label, new_cols, old_cols, note=None):
        """D3b replacement test for a new-feature group.

        If any old counterpart is in the adopted set, test the SWAP:
        adopted minus the old columns plus the new ones, head-to-head
        vs the current best (which contains the old ones). Adopt iff
        paired z <= Z_BAR; adoption REMOVES the old columns.
        If no old counterpart is adopted, test the new columns as a
        fresh batch on top of the adopted set (same rule).
        Returns True iff the new group was adopted. The full trace
        (D, z, swapped-vs-fresh, replaced columns) is stored in
        results[label]."""
        nonlocal adopted_cols, cur_best, cur_p_win
        new_idx = [COL[n] for n in new_cols]
        old_idx = [COL[n] for n in old_cols]
        old_in = [c for c in old_idx if c in adopted_cols]
        if old_in:
            mode = "swap"
            cols = ([c for c in adopted_cols if c not in old_idx]
                    + new_idx)
            replaced = [FEATURE_NAMES[c] for c in old_in]
        else:
            mode = "fresh"
            cols = adopted_cols + new_idx
            replaced = []
        best, _grid = _fit_and_select(train_rows, val_rows, cols, label)
        _summarize(best, label, base_p_win, cur_p_win, val_rows,
                   matched_keys)
        d = best["paired_vs_current_best"]
        adopted = d["z"] <= Z_BAR
        best["adopted"] = adopted
        best["mode"] = mode
        best["replaced"] = replaced
        best["note"] = note
        results[label] = best
        print(f"    -> {'ADOPT (' + mode + ')' if adopted else 'DROP (' + mode + ')'} "
              f"(paired z vs current best = {d['z']:.2f})"
              + (f"; replaced {replaced}" if adopted and replaced else ""))
        if adopted:
            adopted_cols = list(cols)
            refit, _ = _fit_and_select(train_rows, val_rows, cols,
                                       label + " (adopted refit)")
            cur_p_win = refit["p_winner_val"]
            cur_best = best
        return adopted

    def run_alt(label, extra_cols, note=None):
        """Test one alternative independently on top of the adopted
        set (ATP alternatives rule). Each alternative is compared
        against the ADOPTED set's probs, not against a set that
        already includes an earlier passer; passers accumulate into
        alt_extra and are folded into adopted_cols only after the
        whole round, so no test is contaminated by another."""
        nonlocal adopted_cols, cur_best, cur_p_win
        extra = [c for c in extra_cols if c not in adopted_cols
                 and c not in alt_extra]
        if not extra:
            print(f"  alt {label}: skipped (already adopted)")
            return False
        cols = adopted_cols + extra
        best, _grid = _fit_and_select(train_rows, val_rows, cols, label)
        _summarize(best, label, base_p_win, adopted_p_win,
                   val_rows, matched_keys)
        d = best["paired_vs_current_best"]
        keep = d["z"] <= Z_BAR
        best["adopted"] = keep
        best["note"] = note
        results.setdefault("alternatives", {})[label] = best
        print(f"    -> {'ADOPT' if keep else 'DROP'} "
              f"(paired z vs adopted = {d['z']:.2f})")
        if keep:
            alt_extra.extend(extra)
        return keep

    # ---- run_logreg_all batches (in ATP order) ----
    print("== all-batches round ==")
    form_raw_adopted = run_batch("form-raw",
                                 [COL["form2m_diff"], COL["form10_diff"]])
    if not form_raw_adopted:
        run_batch("form-resid",
                  [COL["resid2m_diff"], COL["resid10_diff"]])
    else:
        results["form-resid"] = {"adopted": False,
                                 "note": "not tried: raw form adopted"}
        print("  form-resid: not tried (raw form adopted)")
    run_batch("fatigue", [COL["rest_diff"], COL["games7_diff"],
                          COL["games14_diff"], COL["prevmin_diff"]])
    # D3b (D1): the rest split + clean games windows, as a
    # replacement for the old fatigue columns (swap if the old
    # batch was adopted, fresh test if it was dropped).
    # prevmin_diff has no new counterpart and is untouched by the
    # swap (it stays adopted if it was).
    run_swap_or_fresh(
        "fatigue-d1",
        ["acute_rest_diff", "layoff_logdays_diff",
         "games7_clean_diff", "games14_clean_diff"],
        ["rest_diff", "games7_diff", "games14_diff"],
        note="D1: acute_rest (min(days,7)) + layoff_logdays "
             "(ln(days/60) when days>60) + games7/14 windows before "
             "the approx match date; replaces rest_diff/games7_diff/"
             "games14_diff, never alongside them (Worker 3 bug #7)")
    run_batch("welo", [COL["welo_diff"]])
    glicko_a_adopted = run_batch("glicko-A", [COL["rd_diff"]])
    # Glicko-B is a superset of A; if A was adopted, only the
    # shrinkage column is new (ATP never hit this branch: A dropped).
    if glicko_a_adopted:
        run_batch("glicko-B", [COL["elo_x_rdshrink"]],
                  note="glicko-A adopted, so only the shrink column is new")
    else:
        run_batch("glicko-B", [COL["rd_diff"], COL["elo_x_rdshrink"]],
                  note="superset of glicko-A: tests whether RD shrinkage adds")
    # D3b exclusion: age_x_bo5 is dead in the frozen 13-col (coef 0.0)
    # and is never tested here; the other three age columns are tested
    # as a batch exactly as in the original runner.
    run_batch("age", [COL["age_diff"],
                      COL["age_x_close"], COL["age_x_load7"]],
              note="D3b: age_x_bo5 EXCLUDED up front (dead, coef 0.0 in "
                   "the frozen 13-col); other three age columns as usual")
    # Head-to-head: try k = 3, 5, 10, keep the best on validation.
    h2h_candidates = {}
    for k_name in ("h2h_k3", "h2h_k5", "h2h_k10"):
        best, _grid = _fit_and_select(train_rows, val_rows,
                                      adopted_cols + [COL[k_name]],
                                      f"h2h-{k_name}")
        _summarize(best, f"h2h-{k_name}", base_p_win, cur_p_win,
                   val_rows, matched_keys)
        h2h_candidates[k_name] = best
    h2h_best_name = min(h2h_candidates,
                        key=lambda n: h2h_candidates[n]["val_brier"])
    h2h_best = h2h_candidates[h2h_best_name]
    d = h2h_best["paired_vs_current_best"]
    h2h_adopted = d["z"] <= Z_BAR
    h2h_best["adopted"] = h2h_adopted
    h2h_best["note"] = (f"k picked on validation: {h2h_best_name}; "
                        f"other k: " + ", ".join(
                            f"{n}={h2h_candidates[n]['val_brier']:.4f}"
                            for n in h2h_candidates))
    results["h2h"] = h2h_best
    print(f"    -> {'ADOPT' if h2h_adopted else 'DROP'} "
          f"(h2h best k = {h2h_best_name}, "
          f"paired z vs current best = {d['z']:.2f})")
    if h2h_adopted:
        adopted_cols = adopted_cols + [COL[h2h_best_name]]
        refit, _ = _fit_and_select(train_rows, val_rows, adopted_cols,
                                   "h2h (adopted refit)")
        cur_p_win = refit["p_winner_val"]
        cur_best = h2h_best
    run_batch("joint-serve", [COL["hold_diff"], COL["break_diff"]],
              note="serve was NOT adopted alone in ATP (z=-1.24); joint test only")

    # ---- alternatives round (independent tests, accumulate) ----
    # The base for every test is the adopted set from the
    # all-batches round; passers accumulate in alt_extra and are
    # folded in only after the whole round (ATP rule).
    print("== alternatives round ==")
    adopted_p_win = cur_p_win
    alt_extra = []
    run_alt("serve-recent", [COL["hold_rec_diff"], COL["break_rec_diff"]])
    run_alt("serve-resid", [COL["hold_resid_diff"], COL["break_resid_diff"]])
    run_alt("age-x-serve", [COL["age_x_hold_diff"]])
    run_alt("dominance", [COL["dominance_diff"]])
    run_alt("glicko-gate", [COL["elo_x_highrd"]])
    # Glicko-shrink: replace elo_diff with the RD-shrunk variant,
    # head-to-head against the adopted set (not the accumulated
    # set). Moot if elo_x_rdshrink is already adopted.
    if COL["elo_x_rdshrink"] in adopted_cols or COL["elo_x_rdshrink"] in alt_extra:
        results.setdefault("alternatives", {})["glicko-shrink"] = {
            "adopted": False,
            "note": "not tried: elo_x_rdshrink already adopted (glicko-B)",
        }
        print("  glicko-shrink: not tried (elo_x_rdshrink already adopted)")
    else:
        shrink_cols = [COL["elo_x_rdshrink"] if c == COL["elo_diff"] else c
                       for c in adopted_cols]
        best6, _ = _fit_and_select(train_rows, val_rows, shrink_cols,
                                   "glicko-shrink")
        _summarize(best6, "glicko-shrink (elo_diff replaced)",
                   base_p_win, adopted_p_win, val_rows, matched_keys)
        d6 = best6["paired_vs_current_best"]
        keep6 = d6["z"] <= Z_BAR
        best6["adopted"] = keep6
        best6["note"] = ("replaces elo_diff with elo_x_rdshrink; "
                         "head-to-head, not an extra column")
        results.setdefault("alternatives", {})["glicko-shrink"] = best6
        print(f"    -> {'ADOPT (replace elo_diff)' if keep6 else 'DROP'} "
              f"(paired z vs adopted = {d6['z']:.2f})")
        if keep6:
            # Apply the replacement to the accumulated final set.
            adopted_cols = [COL["elo_x_rdshrink"] if c == COL["elo_diff"] else c
                            for c in adopted_cols + alt_extra]
            alt_extra = []
    if alt_extra:
        adopted_cols = adopted_cols + alt_extra
        alt_extra = []
    refit, _ = _fit_and_select(train_rows, val_rows, adopted_cols,
                               "alternatives final refit")
    cur_p_win = refit["p_winner_val"]
    _summarize(refit, "alternatives final", base_p_win, adopted_p_win,
               val_rows, matched_keys)
    cur_best = refit
    print(f"  alternatives round done: adopted set now "
          f"{[FEATURE_NAMES[c] for c in adopted_cols]}, "
          f"val Brier={cur_best['val_brier']:.4f}")

    # ---- benchmark round (sequential) ----
    print("== benchmark round ==")
    run_batch("winpct", [COL["winpct_diff"], COL["surf_winpct_diff"]])
    run_batch("experience", [COL["exp_diff"], COL["surf_exp_diff"]])
    run_batch("ranking", [COL["logrank_diff"], COL["logpoints_diff"]],
              note="previous-year year-end ranking; summary table NOT used (leaks)")
    # D3b (D2): weekly pre-match rankings as a replacement for the
    # year-end ranking columns (swap if adopted, fresh test if not).
    run_swap_or_fresh(
        "ranking-d2",
        ["weekly_logrank_diff", "weekly_logpoints_diff"],
        ["logrank_diff", "logpoints_diff"],
        note="D2: weekly ranking strictly before the approx match "
             "date; replaces the year-end logrank/logpoints diffs, "
             "never alongside them (Worker 3 bug #7)")
    # WElo swap: replace elo_diff with welo_diff, head-to-head.
    # Moot if welo_diff was adopted as a stack.
    if COL["welo_diff"] in adopted_cols:
        results["welo-swap"] = {
            "adopted": False,
            "note": "not tried: welo_diff already adopted as a stack",
        }
        print("  welo-swap: not tried (welo_diff already adopted as stack)")
    else:
        swap_cols = [COL["welo_diff"] if c == COL["elo_diff"] else c
                     for c in adopted_cols]
        swap_best, _ = _fit_and_select(train_rows, val_rows, swap_cols,
                                       "welo-swap")
        swap_p_win = swap_best["p_winner_val"]
        _summarize(swap_best, "welo-swap (elo_diff replaced by welo_diff)",
                   base_p_win, cur_p_win, val_rows, matched_keys)
        d_swap = swap_best["paired_vs_current_best"]
        swap_adopted = d_swap["z"] <= Z_BAR
        swap_best["adopted"] = swap_adopted
        swap_best["note"] = ("WElo as the rating itself (Angelini/Pickledger "
                             "form), not stacked; head-to-head swap, not an "
                             "extra column")
        results["welo-swap"] = swap_best
        print(f"    -> {'ADOPT (swap)' if swap_adopted else 'DROP'} "
              f"(paired z vs current best = {d_swap['z']:.2f})")
        if swap_adopted:
            adopted_cols = swap_cols
            cur_p_win = swap_p_win
            cur_best = swap_best
    # D3b exclusion: venue_winpct_diff is never tested (10.9% coverage,
    # reversed in 2026H1 per Carbon). It is NOT silently dropped: the
    # exclusion is recorded in results and in the output JSON.
    results["venue"] = {
        "adopted": False,
        "note": "D3b: EXCLUDED up front, never tested "
                "(10.9% coverage, reversed 2026H1 per Carbon guidance)",
    }
    print("  venue: EXCLUDED up front (D3b), never tested")
    run_batch("home", [COL["home_diff"]],
              note=f"tournament country known for "
                   f"{cov['home_known']}/{cov['home_n']} validation matches")

    # ---- round-4 batches (sequential) ----
    print("== round-4 round ==")
    run_batch("point-serve", [
        COL["first_win_diff"], COL["second_win_diff"],
        COL["ace_rate_diff"], COL["df_rate_diff"],
        COL["bp_conv_diff"], COL["bp_save_diff"],
    ], note="tour priors from train 2001-2022 (WTA); NULL serve columns "
            "do not update the state")
    run_batch("momentum", [COL["momentum_diff"]],
              note="trajectory, not level; form level/residual dropped in ATP")
    run_batch("clutch", [
        COL["tb_winpct_diff"], COL["decset_winpct_diff"],
        COL["comeback_diff"],
    ], note="shrunk toward 0.5 / 0.5 / 0.1691 (WTA comeback prior)")
    run_batch("event-games", [COL["event_games_diff"]],
              note="in-tournament progression, distinct from games7/14")
    run_batch("retirement", [
        COL["ret_self_diff"], COL["ret_opp_diff"],
    ], note="60-day window; RET marks the loser as the retiree")
    run_batch("elo-x-bo5", [COL["elo_x_bo5"]],
              note="one column; WTA best_of is 3 almost everywhere, "
                   "so this column is near-zero by construction")

    # ---- home-x round (sequential) ----
    print("== home-x round ==")
    run_batch("home-replication", [COL["home_diff"]],
              note="replication control; skipped if home already adopted")
    run_batch("home-x-elo", [COL["home_x_elo"]])
    run_batch("home-x-split", [COL["home_x_underdog"], COL["home_x_fav"]])
    run_batch("home-plus-ud", [COL["home_diff"], COL["home_x_underdog"]],
              note="main effect plus the underdog piece -- the natural crowd model")

    # ---- new-features round (2026-12-08 rescreen) ----
    # Tested last, on top of the accumulated adopted set: the hardest
    # bar, and the established batch order is undisturbed.
    print("== new-features round ==")
    run_batch("handedness", [COL["hand_lr_diff"]],
              note="left-vs-right pairing: +1 A left/B right, "
                   "-1 A right/B left, 0 otherwise (same hand or unknown)")
    run_batch("ace-pace-hold", [COL["acepace_x_hold_diff"]],
              note="ace-based tournament pace (wta_acepace.py, prior-3-year "
                   "mean rating, centered 1.0/0.15) x career surface hold "
                   "diff; missing pace -> 0 (neutral); validation coverage "
                   "86.6% (CPI was 19.3%); replaces the CPI court-pace batch")
    run_batch("ace-pace-elo", [COL["acepace_x_elo_diff"]],
              note="same ace pace x elo_diff: does pace moderate the Elo "
                   "slope (fast courts reward the favourite's edge)?")
    run_batch("serve-elo", [COL["serve_elo_diff"], COL["return_elo_diff"]],
              note="paired serve/return Elo (wta_serveelo.py): 1500 start, "
                   "K=32, 400-scale logistic, expected hold centered on the "
                   "WTA tour hold prior 0.6481 (offset +106.1); updated on "
                   "service games held vs the opponent's return rating; no "
                   "surface split; matches without serve stats skipped")
    # D4: separate Challenger/Qualifying Elo, tested last on top of
    # the accumulated adopted set (the hardest bar, same place as
    # the other new-feature batches). Fresh add: no old counterpart.
    run_batch("chall-elo-d4", [COL["chall_elo_diff"]],
              note="D4: separate Challenger/Qualifying Elo (K=32, surface "
                   "blend prior 100, same formulas as the locked Elo), "
                   "updated only on Chall/Qual matches (ITF tiers, WTA "
                   "125s at level C, main-tour qualifying rounds), W/O "
                   "skipped; A-minus-B blended diff. Fresh add: it has "
                   "no old counterpart to replace.")

    final_cols = list(adopted_cols)
    final_names = [FEATURE_NAMES[c] for c in final_cols]
    print(f"Final adopted set (before candidate re-checks): {final_names}")
    print(f"Final validation Brier={cur_best['val_brier']:.4f} "
          f"vs Pinnacle D={cur_best['vs_pinnacle']['D']:.4f}")

    # ---- near-line candidate re-checks on validation ----
    # Each candidate alone on top of the final set, fit at the final
    # model's (C, l1_ratio) -- the same fixed-hyperparameter protocol
    # the locked test uses, so validation and test re-checks are
    # comparable. ret_self gets the subgroup analysis and the relaxed
    # rule for rare high-prior features.
    print("== candidate re-checks on validation ==")
    cand_results = {}
    final_C, final_l1 = cur_best["C"], cur_best["l1_ratio"]
    final_p_win = cur_p_win
    masks = {
        "ret_self": [r["x"][COL["ret_self_diff"]] != 0.0 for r in val_rows],
        "ret_opp": [r["x"][COL["ret_opp_diff"]] != 0.0 for r in val_rows],
        "event_games": [r["x"][COL["event_games_diff"]] != 0.0 for r in val_rows],
        "glicko_gate": [r["x"][COL["elo_x_highrd"]] != 0.0 for r in val_rows],
        "home_x_elo": [r["x"][COL["home_x_elo"]] != 0.0 for r in val_rows],
        "chall_elo": [r["x"][COL["chall_elo_diff"]] != 0.0 for r in val_rows],
    }
    candidates = {
        "ret_self": [COL["ret_self_diff"]],
        "event_games": [COL["event_games_diff"]],
        "serve_joint": [COL["first_win_diff"], COL["second_win_diff"],
                        COL["ace_rate_diff"], COL["df_rate_diff"],
                        COL["bp_conv_diff"], COL["bp_save_diff"]],
        "home_x_elo": [COL["home_x_elo"]],
        "glicko_gate": [COL["elo_x_highrd"]],
        # D4 re-check: second chance against the FULL final set at
        # the final (C, l1_ratio), same bar as the other candidates.
        "chall_elo": [COL["chall_elo_diff"]],
    }
    column_scales = {}
    for label, extra in candidates.items():
        extra_new = [c for c in extra if c not in final_cols]
        if not extra_new:
            cand_results[label] = {
                "adopted": False,
                "note": "already in the final set; no re-check needed",
            }
            print(f"  candidate {label}: already in final set, no re-check")
            continue
        cols = final_cols + extra_new
        res = _fit_fixed(train_rows, val_rows, cols, final_C, final_l1)
        p_win = res["p_winner_val"]
        paired = _paired_vs_baseline(p_win, final_p_win)
        entry = {
            "cols": [FEATURE_NAMES[c] for c in extra_new],
            "C": final_C, "l1_ratio": final_l1,
            "val_brier": res["val_brier"],
            "paired_vs_final": {k: (float(v) if isinstance(v, float) else v)
                                for k, v in paired.items()},
            "trigger_rate": (sum(masks[label]) / len(val_rows)
                             if label in masks else None),
        }
        if label == "ret_self":
            entry["subgroups"] = {
                "ret_self": _subgroup(p_win, final_p_win, masks["ret_self"]),
                "ret_any": _subgroup(
                    p_win, final_p_win,
                    [a or b for a, b in zip(masks["ret_self"], masks["ret_opp"])]),
            }
            print(f"  candidate ret_self: val Brier={res['val_brier']:.4f} "
                  f"vs final D={paired['D']:.4f} z={paired['z']:.2f}; "
                  f"subgroup ret_self n={entry['subgroups']['ret_self']['n']} "
                  f"D={entry['subgroups']['ret_self']['D']} "
                  f"z={entry['subgroups']['ret_self']['z']}")
        else:
            print(f"  candidate {label}: val Brier={res['val_brier']:.4f} "
                  f"vs final D={paired['D']:.4f} z={paired['z']:.2f}")
        adopted = paired["z"] <= Z_BAR
        relaxed = False
        if label == "ret_self" and not adopted:
            sg = entry["subgroups"]["ret_self"]
            if (-1.5 <= paired["z"] <= -1.0 and sg["z"] is not None
                    and sg["z"] <= -1.5 and sg["D"] is not None and sg["D"] < 0):
                adopted = True
                relaxed = True
                column_scales["ret_self_diff"] = 0.5
                print("    -> ADOPT (relaxed rare-feature rule: overall z in "
                      "[-1.5,-1.0], subgroup z <= -1.5; coefficient shrunk 0.5)")
        entry["adopted"] = bool(adopted)
        entry["adopted_relaxed"] = relaxed
        cand_results[label] = entry
        if adopted and not relaxed:
            print(f"    -> ADOPT (z <= {Z_BAR})")
        elif not adopted:
            print(f"    -> DROP (z > {Z_BAR}; relaxed rule not met)")
    # Apply relaxed-rule shrinkage to the cached rows, if triggered.
    if column_scales:
        for r in rows:
            for name, scale in column_scales.items():
                r["x"][COL[name]] *= scale
        # Refit the final set (with the scaled column) for the record.
        refit, _ = _fit_and_select(train_rows, val_rows,
                                   final_cols + [COL["ret_self_diff"]],
                                   "final (relaxed ret_self, scaled 0.5)")
        # BUGFIX (Dec 30, 2026, found by the 10% re-run): _summarize
        # deletes refit["p_winner_val"], so the probs must be read
        # BEFORE it. The old order crashed with KeyError the first
        # time this branch executed (no 5% run ever adopted here).
        refit_p_win = refit["p_winner_val"]
        _summarize(refit, "final (relaxed ret_self, scaled 0.5)",
                   base_p_win, final_p_win, val_rows, matched_keys)
        final_cols = final_cols + [COL["ret_self_diff"]]
        final_names = [FEATURE_NAMES[c] for c in final_cols]
        cur_best = refit
        cur_p_win = refit_p_win
    elif any(cand_results[l].get("adopted") for l in cand_results
             if l != "ret_self"):
        # A non-relaxed candidate passed on validation: add it to the
        # final set and refit for the record (same rule as ATP rounds).
        for label, entry in cand_results.items():
            if entry.get("adopted") and label != "ret_self":
                final_cols = final_cols + [COL[n] for n in entry["cols"]]
        final_names = [FEATURE_NAMES[c] for c in final_cols]
        refit, _ = _fit_and_select(train_rows, val_rows, final_cols,
                                   "final (candidates added)")
        # BUGFIX (Dec 30, 2026): read the probs before _summarize
        # deletes them (same KeyError as the relaxed branch above;
        # first triggered by the 10% re-run adopting event_games /
        # glicko_gate in the re-checks).
        refit_p_win = refit["p_winner_val"]
        _summarize(refit, "final (candidates added)",
                   base_p_win, final_p_win, val_rows, matched_keys)
        cur_best = refit
        cur_p_win = refit_p_win

    # ---- D3b: D1/D2 re-checks on validation ----
    # The new-feature groups get a second chance against the FULL
    # final set (after the standard re-checks above), at the final
    # model's (C, l1_ratio), as swap tests when their old
    # counterparts are in the final set, else as fresh adds. Same
    # z <= -2.0 bar. A swap adoption removes the old columns.
    print("== D1/D2 re-checks on validation ==")
    d1d2_rechecks = {}
    recheck_C, recheck_l1 = cur_best["C"], cur_best["l1_ratio"]
    recheck_base_p = cur_p_win
    for label, new_names, old_names in (
        ("fatigue-d1-recheck",
         ["acute_rest_diff", "layoff_logdays_diff",
          "games7_clean_diff", "games14_clean_diff"],
         ["rest_diff", "games7_diff", "games14_diff"]),
        ("ranking-d2-recheck",
         ["weekly_logrank_diff", "weekly_logpoints_diff"],
         ["logrank_diff", "logpoints_diff"]),
    ):
        new_idx = [COL[n] for n in new_names]
        old_idx = [COL[n] for n in old_names]
        if any(c in final_cols for c in new_idx):
            d1d2_rechecks[label] = {
                "adopted": False,
                "note": "already in the final set; no re-check needed",
            }
            print(f"  re-check {label}: already in final set, no re-check")
            continue
        old_in = [c for c in old_idx if c in final_cols]
        if old_in:
            mode = "swap"
            cols = ([c for c in final_cols if c not in old_idx]
                    + new_idx)
        else:
            mode = "fresh"
            cols = final_cols + new_idx
        res = _fit_fixed(train_rows, val_rows, cols, recheck_C, recheck_l1)
        p_win = res["p_winner_val"]
        paired = _paired_vs_baseline(p_win, recheck_base_p)
        entry = {
            "cols": new_names,
            "mode": mode,
            "replaced": [FEATURE_NAMES[c] for c in old_in],
            "C": recheck_C, "l1_ratio": recheck_l1,
            "val_brier": res["val_brier"],
            "paired_vs_final": {k: (float(v) if isinstance(v, float) else v)
                                for k, v in paired.items()},
            "trigger_rate": (
                sum(1 for r in val_rows
                    if any(r["x"][c] != 0.0 for c in new_idx))
                / len(val_rows)),
        }
        adopted = paired["z"] <= Z_BAR
        entry["adopted"] = bool(adopted)
        d1d2_rechecks[label] = entry
        print(f"  re-check {label} ({mode}): val Brier={res['val_brier']:.4f} "
              f"vs final D={paired['D']:.4f} z={paired['z']:.2f} "
              f"-> {'ADOPT' if adopted else 'DROP'}")
        if adopted:
            final_cols = list(cols)
            final_names = [FEATURE_NAMES[c] for c in final_cols]
            refit, _ = _fit_and_select(train_rows, val_rows, final_cols,
                                       f"final ({label} adopted)")
            # BUGFIX (Dec 30, 2026): read the probs before _summarize
            # deletes them (same KeyError as the two branches above).
            refit_p_win = refit["p_winner_val"]
            _summarize(refit, f"final ({label} adopted)",
                       base_p_win, recheck_base_p, val_rows, matched_keys)
            cur_best = refit
            cur_p_win = refit_p_win
            recheck_base_p = cur_p_win
            recheck_C, recheck_l1 = cur_best["C"], cur_best["l1_ratio"]
    cand_results["d1d2_rechecks"] = d1d2_rechecks

    # ---- Pinnacle opening vs closing on validation ----
    print("== Pinnacle opening vs closing (validation) ==")
    opening = matched_pinnacle_keys_wta(matches, (2023, 2024), which="opening")
    closing = matched_keys
    val_pos = {r["key"]: i for i, r in enumerate(val_rows)}
    idx_both = [i for i, r in enumerate(val_rows)
                if r["key"] in opening and r["key"] in closing]
    idx_open_only = [i for i, r in enumerate(val_rows) if r["key"] in opening]
    idx_close_only = [i for i, r in enumerate(val_rows) if r["key"] in closing]
    print(f"Validation matches with opening odds: {len(idx_open_only)}; "
          f"with closing odds: {len(idx_close_only)}; with both: {len(idx_both)}")
    # Model probs on validation from the final refit.
    final_model_p = cur_p_win
    opening_vs_closing = None
    if idx_both:
        p_open = [opening[val_rows[i]["key"]] for i in idx_both]
        p_close = [closing[val_rows[i]["key"]] for i in idx_both]
        p_model = [final_model_p[i] for i in idx_both]
        b_open = sum((1.0 - p) ** 2 for p in p_open) / len(p_open)
        b_close = sum((1.0 - p) ** 2 for p in p_close) / len(p_close)
        b_model = sum((1.0 - p) ** 2 for p in p_model) / len(p_model)
        print(f"On the {len(idx_both)}-match intersection:")
        print(f"  Pinnacle opening Brier = {b_open:.6f}")
        print(f"  Pinnacle closing Brier = {b_close:.6f}")
        print(f"  WTA model    Brier     = {b_model:.6f}")
        opening_vs_closing = {
            "n_both": len(idx_both),
            "n_opening": len(idx_open_only),
            "n_closing": len(idx_close_only),
            "brier_opening": b_open,
            "brier_closing": b_close,
            "brier_model": b_model,
            "paired_opening_vs_closing": _paired_vs_baseline(p_open, p_close),
            "paired_model_vs_opening": _paired_vs_baseline(p_model, p_open),
            "paired_model_vs_closing": _paired_vs_baseline(p_model, p_close),
        }

    # D3b: final replacement-clean assertion. If this fires, the
    # selection logic has a bug (a new feature and its old
    # counterpart in the same set) -- stop, do not write output.
    for _new, _olds in REPLACEMENTS.items():
        if COL[_new] in final_cols:
            for _old in _olds:
                assert COL[_old] not in final_cols, (
                    f"replacement rule violated: {_new} and {_old} "
                    f"both in the final set")
    print(f"Replacement rule verified: final set is clean "
          f"({final_names})")

    final = {
        "adopted_columns": final_names,
        "val_brier": cur_best["val_brier"],
        "paired_vs_baseline": cur_best["paired_vs_baseline"],
        "vs_pinnacle": cur_best["vs_pinnacle"],
        "C": cur_best["C"],
        "l1_ratio": cur_best["l1_ratio"],
        "coef": cur_best["coef"],
        "coverage": cov,
        "rd_threshold": rd_threshold,
        "rate_coefs": {k: [float(a), float(b)] for k, (a, b) in rate_coefs.items()},
        "rate_fit_n_players": n_snap,
        "column_scales": column_scales,
        "baseline_val_brier": base_brier,
    }
    print(f"Final adopted set: {final_names}")
    print(f"Final validation Brier={final['val_brier']:.4f} "
          f"vs Pinnacle D={final['vs_pinnacle']['D']:.4f}")

    # Cache the rows for the locked test runner (test rows included
    # in the cache but never scored here). With --out-tag the cache
    # goes to a separate file so the standard wta_rows.pkl is untouched.
    rows_cache = OUT_DIR / f"wta_rows{args.out_tag}.pkl"
    OUT_DIR.mkdir(exist_ok=True)
    with open(rows_cache, "wb") as f:
        pickle.dump(rows, f)
    print(f"Cached {len(rows)} rows -> {rows_cache}")

    out = {
        "model": "logistic regression, no intercept, features as A-minus-B diffs (WTA)",
        "run_date": _dt.date.today().isoformat(),
        "scoring_set": "WTA main-tour non-team matches, validation 2023-2024",
        "baseline": {"val_brier": base_brier,
                     "vs_pinnacle_D": cur_best["vs_pinnacle"]["D"]},
        "selection_rule": (f"adopt iff paired Brier z vs current best <= {Z_BAR}; "
                          "rare high-prior ret_self: relaxed to [-1.5,-1.0] "
                          "with subgroup z <= -1.5 and coefficient shrinkage 0.5"
                          + (" (subsumed by the main bar when Z_BAR >= -1.5)"
                             if Z_BAR >= -1.5 else "")),
        "level_mapping": WTA_LEVEL_TO_A,
        "data": {"db": "data/wta.db", "data_as_of": "2026-05-25",
                 "train_n": len(train_rows), "validate_n": len(val_rows),
                 "test_n": len(test_rows),
                 "frozen_test_cutoff": str(FROZEN_TEST_CUTOFF),
                 "test_n_frozen_2025_2026H1": len(test_rows),
                 "tour_mean_minutes": tour_mean_min,
                 "min_train_year": args.min_train_year,
                 "train_n_unfiltered_2001_2022": len(train_rows_full),
                 "excluded_columns_up_front": [
                     "age_x_bo5", "venue_winpct_diff"],
                 "serve_coverage_raw_matches_by_band": raw_cov,
                 "serve_coverage_train_rows_before_filter_2001_2022":
                     row_cov_before,
                 "serve_coverage_train_rows_after_filter_2016_2022":
                     row_cov_after},
        "d1d2": {
            "new_columns": NEW_D1D2_COLS,
            "replacement_pairs": REPLACEMENTS,
            "rule": ("new D1/D2 features enter only as replacements "
                     "for their old counterparts, never alongside "
                     "them (Worker 3 bug #7); enforced by the "
                     "swap/fresh tests, the run_batch guard, and "
                     "the final assertion"),
            "weekly_rankings": {
                "source": "data/raw/tennis_wta/wta_rankings_*.csv",
                "coverage": [str(v) if v is not None else None
                             for v in weekly.coverage()],
                "dup_keys_dropped": weekly.n_dup_keys_dropped,
                "dup_rows_dropped": weekly.n_dup_rows_dropped,
            },
            "new_feature_coverage_validate_plus_test": {
                "n": cov["d1d2_n"],
                "acute_rest_nonzero": cov["acute_nonzero"],
                "layoff_logdays_nonzero": cov["layoff_nonzero"],
                "games7_clean_nonzero": cov["g7c_nonzero"],
                "games14_clean_nonzero": cov["g14c_nonzero"],
                "weekly_both_ranked": cov["weekly_both"],
                "weekly_nonzero": cov["weekly_nonzero"],
            },
        },
        "d4": {
            "interpretation": (
                "Reading (b) of the review text: a SEPARATE parallel "
                "Elo updated only on Challenger/Qualifying matches, "
                "read as chall_elo_diff alongside elo_diff. Reading "
                "(a) -- feeding Chall/Qual matches into the main Elo "
                "update -- was NOT tested: it would move the frozen "
                "Elo baseline and every locked model built on it, and "
                "is a separate decision for Au."),
            "new_columns": NEW_D4_COLS,
            "definition": (
                "Challenger/Qualifying match = any row of Sackmann "
                "wta_matches_qual_itf_*.csv: ITF tiers (numeric $K "
                "levels), WTA 125s (level C, the Challenger "
                "equivalent; their main-draw matches live ONLY in "
                "these files), and Q1-Q5 rounds of main-tour events "
                "(levels G/P/PM/I/T1-T5/W). The DBs contain no such "
                "matches (main-draw only)."),
            "mechanics": (
                "ChallEloState wraps EloState (K=32, surface blend "
                "prior 100, 1500 start); walkovers do NOT update it "
                "(B10), retirements do; same-player rows skipped; "
                "fed through a pointer sorted before main-draw "
                "matches of the same (date, tourney_id), so a "
                "qualifier's main-draw match sees their qualifying "
                "wins and no lookahead is possible."),
            "source": WTA_QUAL_ITF_GLOB,
            "source_note": (
                "Downloaded 2026-12-31 from the HuggingFace mirror "
                "Aneeshers/tennis-sackmann-archive (Sackmann's GitHub "
                "repos return 404 since ~2026-06); 57 files, "
                "1968-2024."),
            "end_date": str(FROZEN_TEST_CUTOFF),
            "loader_stats": {
                "n_files": qual_stats["n_files"],
                "n_rows_read": qual_stats["n_rows_read"],
                "n_rows_kept": qual_stats["n_rows_kept"],
                "n_dropped_after_end_date":
                    qual_stats["n_dropped_after_end_date"],
                "n_skipped_no_ids": qual_stats["n_skipped_no_ids"],
                "n_skipped_bad_date":
                    qual_stats["n_skipped_bad_date"],
                "levels": qual_stats["levels"],
                "rounds": qual_stats["rounds"],
                "date_range": qual_stats["date_range"],
            },
            "walk_stats": {
                "qual_rows": cov["d4_qual_rows"],
                "qual_fed": cov["d4_qual_fed"],
                "qual_skipped_walkover":
                    cov["d4_qual_skipped_walkover"],
                "qual_skipped_same_player":
                    cov["d4_qual_skipped_same_player"],
                "qual_players": cov["d4_qual_players"],
            },
            "coverage_validate_plus_test": {
                "n": cov["d4_n"],
                "nonzero": cov["d4_nonzero"],
                "both_with_history": cov["d4_both_hist"],
            },
            "identity_check_vs_d1d2": {
                "method": ("fresh wta_d1d2_orig.build_rows_wta on the "
                           "same matches/dob/tour_mean_min/rankings/ioc/"
                           "glicko/rd_threshold/rate_coefs/hand/cpi/"
                           "acepace/weekly, compared on shared row keys"),
                "shared_rows": len(shared),
                "max_abs_diff_old_columns_0_64": worst,
                "max_abs_diff_p_base_winner": max_pbase_diff,
            },
            "alternatives_considered_not_built": (
                "Challenger match-count/recency; blending ChallElo "
                "into main Elo with a weight (= reading (a)); "
                "overall-only ChallElo (no surface split); "
                "Challenger win% (VenueState-style excess). "
                "See features.py D4 header."),
        },
        "batches": results,
        "candidates_validation": cand_results,
        "new_features": {
            "hand_lr_diff": {
                "definition": "+1 when A left-handed and B right-handed, "
                              "-1 when A right-handed and B left-handed, "
                              "0 otherwise (same hand or either hand unknown). "
                              "A plain left-share diff is algebraically "
                              "identical on known R/L hands, so no second column.",
                "source": "wta_players.hand (R/L/U) in data/wta.db",
                "coverage_validation": {
                    "both_known": f"{cov['hand_both_known']}/{cov['hand_n']}",
                    "left_vs_right_nonzero": f"{cov['hand_lr_nonzero']}/{cov['hand_n']}",
                },
            },
            "pace_x_hold_diff": {
                "definition": "pace_c x career surface hold diff, "
                              "pace_c = (CPI - 35.0) / 10.0; missing CPI -> 0.",
                "source": "courtspeed.com CPI Database 2012-2026, "
                          "fetched 2026-12-08 (see wta_cpi.py); 10 WTA-shared "
                          "events mapped, Slams nearly all missing",
                "coverage_validation": {
                    "cpi_present": f"{cov['pace_known']}/{cov['pace_n']}",
                    "nonzero": f"{cov['pace_nonzero']}/{cov['pace_n']}",
                },
                "note": "NOT tested in this run: superseded by the "
                        "ace-pace batches below (z15 round: z=+0.20, DROP).",
            },
            "acepace_x_hold_diff": {
                "definition": "acepace_c x career surface hold diff, "
                              "acepace_c = (prior-3-year mean ace-rate rating "
                              "- 1.0) / 0.15; missing pace -> 0.",
                "source": "own match data, see wta_acepace.py "
                          "(Tennis Abstract style: event ace rate vs the "
                          "same players' baselines, surface-specific)",
                "coverage_validation": {
                    "pace_present": f"{cov['acepace_known']}/{cov['acepace_n']}",
                    "nonzero": f"{cov['acepace_nonzero']}/{cov['acepace_n']}",
                },
            },
            "acepace_x_elo_diff": {
                "definition": "acepace_c x elo_diff.",
                "source": "same ace pace as above (wta_acepace.py).",
                "coverage_validation": {
                    "pace_present": f"{cov['acepace_known']}/{cov['acepace_n']}",
                    "nonzero": f"{cov['acepace_elo_nonzero']}/{cov['acepace_n']}",
                },
            },
            "serve_elo_diff": {
                "definition": "serve Elo diff (A-B, raw Elo points): "
                              "per-player serve rating, 1500 start, K=32, "
                              "expected hold = win_prob(serve_P + 106.1, "
                              "return_O), updated on service games held; no "
                              "surface split; matches without serve stats "
                              "skipped (ratings stay at prior).",
                "source": "own match data, see wta_serveelo.py.",
                "coverage_validation": {
                    "both_have_history":
                        f"{cov['serveelo_both_hist']}/{cov['serveelo_n']}",
                    "nonzero":
                        f"{cov['serveelo_nonzero']}/{cov['serveelo_n']}",
                    "players_with_history":
                        cov.get("serveelo_players_with_hist", "?"),
                },
            },
            "return_elo_diff": {
                "definition": "return Elo diff (A-B, raw Elo points): "
                              "paired with serve Elo; the same match "
                              "observation moves the returner's rating in "
                              "the opposite direction.",
                "source": "same as serve_elo_diff (wta_serveelo.py).",
                "coverage_validation": {
                    "both_have_history":
                        f"{cov['serveelo_both_hist']}/{cov['serveelo_n']}",
                    "nonzero":
                        f"{cov['serveelo_nonzero']}/{cov['serveelo_n']}",
                },
            },
        },
        "opening_vs_closing_validation": opening_vs_closing,
        "final": final,
    }
    out_path = OUT_DIR / f"logreg_round4_wta{args.out_tag}.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
