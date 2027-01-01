"""Walk-forward serve/return state for the backtest.

Definitions (per player, from matches already processed only -- a
match's features never use that match or any later match):
  hold rate  = service games won / service games played
  break rate = return games won / return games played

Service games won are derived from the Sackmann serve columns, not
stored directly:
  server games won = sv_gms - (bp_faced - bp_saved)   (breaks conceded)
  return games won = opponent's bp_faced - bp_saved   (breaks converted)
  return games played = opponent's sv_gms

So for a match row, the winner's hold uses the w_* columns and the
winner's break uses the l_* columns, and vice versa for the loser.

Shrinkage (same idea as the surface-Elo prior-100 blend):
  overall rate = (won + K * tour_prior) / (played + K)
  surface rate = (won_surface + K * overall_rate) / (played_surface + K)
with K = 50 games (SHRINK_K_GAMES). The surface rate is shrunk toward
the player's own overall rate, which is itself shrunk toward the tour
average; a player with no data at all gets the tour prior for the
surface, so the A-minus-B difference for that component is 0.

Tour priors are per-surface hold rates computed once from train-period
data only (2001-2022, both players' service games, unbiased):
  Hard 0.7909, Clay 0.7464, Grass 0.8251, Carpet 0.8141, overall 0.7819.
Break prior for a surface is 1 - hold prior. These are constants, not
fitted per match, so they carry no lookahead into validation.

Missing data: matches with NULL serve columns (pre-2001 coverage is
~26%, 2001+ ~91%) simply do not update the state; a player with no
serve history on the surface falls back to the tour prior as above.
Surface None (rare) falls back to the player's overall rate.

Features enter the regression as A-minus-B differences only
(see logreg.py), so the model is symmetric under swapping A and B.
"""

import bisect
import csv
import datetime as _dt
import glob
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from elo import INITIAL_ELO  # noqa: E402
from surface_elo import blended_elo, win_prob  # noqa: E402

# Tour-average hold rates, train period 2001-2022 (see module docstring).
TOUR_HOLD_PRIOR = {
    "Hard": 0.7909,
    "Clay": 0.7464,
    "Grass": 0.8251,
    "Carpet": 0.8141,
}
TOUR_HOLD_OVERALL = 0.7819

# Games of shrinkage. Tunable on validation; 50 is the starting value.
SHRINK_K_GAMES = 50


def _clamp_won(won, played):
    if won < 0:
        return 0
    if won > played:
        return played
    return won


class ServeState:
    """Per-player walk-forward serve/return game counts.

    Internal layout per player: {"overall": [svc_won, svc_played,
    ret_won, ret_played], "by_surface": {surface: [same four]}}.
    Only matches with complete serve columns update the state.
    """

    def __init__(self, shrink_k=SHRINK_K_GAMES):
        self.shrink_k = shrink_k
        self._players = {}

    def _entry(self, player_id):
        entry = self._players.get(player_id)
        if entry is None:
            entry = {"overall": [0, 0, 0, 0], "by_surface": {}}
            self._players[player_id] = entry
        return entry

    @staticmethod
    def _add(counts, svc_won, svc_played, ret_won, ret_played):
        counts[0] += svc_won
        counts[1] += svc_played
        counts[2] += ret_won
        counts[3] += ret_played

    def update(self, winner_id, loser_id, surface,
               w_sv_gms, w_bp_faced, w_bp_saved,
               l_sv_gms, l_bp_faced, l_bp_saved):
        """Apply one match result. Call only AFTER features were read.

        Any None stat means the match carries no serve data: the state
        is left untouched. All eight stats must be present.
        """
        stats = (w_sv_gms, w_bp_faced, w_bp_saved,
                 l_sv_gms, l_bp_faced, l_bp_saved)
        if any(s is None for s in stats):
            return
        if w_sv_gms <= 0 or l_sv_gms <= 0:
            return
        # Winner: holds from w_* columns, breaks from l_* columns.
        w_svc_won = _clamp_won(w_sv_gms - (w_bp_faced - w_bp_saved), w_sv_gms)
        w_ret_won = _clamp_won(l_bp_faced - l_bp_saved, l_sv_gms)
        # Loser: mirror image.
        l_svc_won = _clamp_won(l_sv_gms - (l_bp_faced - l_bp_saved), l_sv_gms)
        l_ret_won = _clamp_won(w_bp_faced - w_bp_saved, w_sv_gms)
        for pid, svc_won, svc_played, ret_won, ret_played in (
            (winner_id, w_svc_won, w_sv_gms, w_ret_won, l_sv_gms),
            (loser_id, l_svc_won, l_sv_gms, l_ret_won, w_sv_gms),
        ):
            entry = self._entry(pid)
            self._add(entry["overall"], svc_won, svc_played, ret_won, ret_played)
            if surface is not None:
                surf = entry["by_surface"].setdefault(surface, [0, 0, 0, 0])
                self._add(surf, svc_won, svc_played, ret_won, ret_played)

    def _shrunk(self, won, played, prior):
        return (won + self.shrink_k * prior) / (played + self.shrink_k)

    def _overall_rates(self, player_id):
        """(hold, break) shrunk toward the tour overall prior."""
        entry = self._players.get(player_id)
        if entry is None:
            return TOUR_HOLD_OVERALL, 1.0 - TOUR_HOLD_OVERALL
        svc_won, svc_played, ret_won, ret_played = entry["overall"]
        hold = self._shrunk(svc_won, svc_played, TOUR_HOLD_OVERALL)
        brk = self._shrunk(ret_won, ret_played, 1.0 - TOUR_HOLD_OVERALL)
        return hold, brk

    def rates(self, player_id, surface):
        """(hold, break) for one player on a surface, pre-match state.

        Surface rate shrunk toward the player's own overall rate; a
        player with no history gets the tour prior for the surface.
        Surface None falls back to the overall rate.
        """
        hold_overall, brk_overall = self._overall_rates(player_id)
        if surface is None:
            return hold_overall, brk_overall
        entry = self._players.get(player_id)
        if entry is None:
            prior = TOUR_HOLD_PRIOR.get(surface, TOUR_HOLD_OVERALL)
            return prior, 1.0 - prior
        surf = entry["by_surface"].get(surface)
        if surf is None:
            return hold_overall, brk_overall
        svc_won, svc_played, ret_won, ret_played = surf
        hold = self._shrunk(svc_won, svc_played, hold_overall)
        brk = self._shrunk(ret_won, ret_played, brk_overall)
        return hold, brk

    def diffs(self, player_a, player_b, surface):
        """(hold_a - hold_b, break_a - break_b) from pre-match state."""
        ha, ba = self.rates(player_a, surface)
        hb, bb = self.rates(player_b, surface)
        return ha - hb, ba - bb

    def n_players(self):
        return len(self._players)


# ---------------------------------------------------------------------------
# Score parsing (shared by fatigue, WElo and Glicko states)
# ---------------------------------------------------------------------------

def parse_score(score):
    """Parse a Sackmann score string.

    Returns (winner_games, loser_games, sets, retired, walkover).
    The score is from the winner's perspective: the first number in
    each set is the winner's games. Tiebreak points in parentheses
    are ignored (7-6 counts 13 games). A bracketed set "[10-7]" is a
    match tiebreak (58 matches in 2001-2024); points are not games,
    so it counts as a 7-6 tiebreak set (7 winner games, 6 loser
    games), the least distorting one-set proxy. "W/O", "Walkover" and
    bare "RET" mean no games were played. A retirement mid-match
    ("6-2 0-0 RET") keeps the games actually played.
    """
    if score is None:
        return 0, 0, 0, False, True
    s = str(score).strip()
    if s in ("", "W/O", "Walkover", "RET"):
        return 0, 0, 0, False, True
    retired = "RET" in s
    w_games = 0
    l_games = 0
    sets = 0
    for token in s.split():
        if token == "RET":
            continue
        if token.startswith("[") and token.endswith("]"):
            sets += 1
            w_games += 7
            l_games += 6
            continue
        core = token.split("(")[0]
        if "-" not in core:
            continue
        try:
            a, b = core.split("-", 1)
            ga, gb = int(a), int(b)
        except ValueError:
            continue
        w_games += ga
        l_games += gb
        sets += 1
    if sets == 0:
        return 0, 0, 0, retired, True
    return w_games, l_games, sets, retired, False


# ---------------------------------------------------------------------------
# Form: recent-2-month and last-10 win%, raw and residual-vs-Elo
# ---------------------------------------------------------------------------

FORM_2M_DAYS = 60
FORM_2M_SHRINK_K = 5.0   # matches; shrink toward 0.5 (raw) or 0 (residual)
FORM_10_SHRINK_K = 2.0


class FormState:
    """Walk-forward per-player form from matches already processed.

    Each entry is (date, won, p_expected) where p_expected is the
    locked model's calibrated probability that this player would win
    that match, computed from the pre-match Elo state. Raw form is
    the shrunk win%; residual form is the shrunk mean of
    (won - p_expected), i.e. how much the player beat Elo's
    expectation lately. Residual form is the cleaner signal because
    raw form overlaps Elo (a strong player wins a lot lately simply
    by being strong); both are computed so the runner can test them
    as separate batches.
    """

    def __init__(self):
        self._players = {}

    def _entries(self, player_id):
        return self._players.setdefault(player_id, [])

    def update(self, winner_id, loser_id, date, p_winner):
        """Apply one match result. Call only AFTER features were read.

        p_winner is the locked model's pre-match probability that the
        eventual winner wins (calibrated). The loser entries get
        p_expected = 1 - p_winner.
        """
        self._entries(winner_id).append((date, 1, p_winner))
        self._entries(loser_id).append((date, 0, 1.0 - p_winner))

    @staticmethod
    def _window(entries, date, days):
        if days is None:
            return entries
        cutoff = date - _dt.timedelta(days=days)
        return [e for e in entries if e[0] > cutoff]

    def _raw(self, entries, shrink_k):
        n = len(entries)
        if n == 0:
            return 0.0
        w = sum(e[1] for e in entries)
        return (w + shrink_k * 0.5) / (n + shrink_k) - 0.5

    def _resid(self, entries, shrink_k):
        n = len(entries)
        if n == 0:
            return 0.0
        mean_resid = sum(e[1] - e[2] for e in entries) / n
        return mean_resid * n / (n + shrink_k)

    def form_2m(self, player_id, date):
        return self._raw(
            self._window(self._players.get(player_id, []), date, FORM_2M_DAYS),
            FORM_2M_SHRINK_K)

    def form_10(self, player_id, date):
        entries = self._players.get(player_id, [])[-10:]
        return self._raw(entries, FORM_10_SHRINK_K)

    def resid_2m(self, player_id, date):
        return self._resid(
            self._window(self._players.get(player_id, []), date, FORM_2M_DAYS),
            FORM_2M_SHRINK_K)

    def resid_10(self, player_id, date):
        entries = self._players.get(player_id, [])[-10:]
        return self._resid(entries, FORM_10_SHRINK_K)

    def form_5(self, player_id, date):
        entries = self._players.get(player_id, [])[-5:]
        return self._raw(entries, FORM_10_SHRINK_K)

    def form_20(self, player_id, date):
        entries = self._players.get(player_id, [])[-20:]
        return self._raw(entries, FORM_10_SHRINK_K)

    def momentum_diff(self, player_a, player_b, date):
        """(form5 - form20) of A minus the same for B.

        Trajectory, not level: a player at 60% over the last 5
        after 45% over the last 20 is rising; the level versions
        (form raw / residual) were both dropped (z=-0.33 / -0.89),
        so only the slope is tested here. Raw win% is used
        (centred at 0.5, which cancels in the slope); no Elo
        expectation enters.
        """
        mom_a = self.form_5(player_a, date) - self.form_20(player_a, date)
        mom_b = self.form_5(player_b, date) - self.form_20(player_b, date)
        return mom_a - mom_b

    def diffs(self, player_a, player_b, date):
        """(form2m, form10, resid2m, resid10) A-minus-B diffs."""
        return (
            self.form_2m(player_a, date) - self.form_2m(player_b, date),
            self.form_10(player_a, date) - self.form_10(player_b, date),
            self.resid_2m(player_a, date) - self.resid_2m(player_b, date),
            self.resid_10(player_a, date) - self.resid_10(player_b, date),
        )


# ---------------------------------------------------------------------------
# Fatigue: rest, recent load, previous-match minutes
# ---------------------------------------------------------------------------

FATIGUE_REST_CAP_DAYS = 60
FATIGUE_REST_NEUTRAL_DAYS = 7

# --- D1 (Phase D): rest split + approx_match_date -------------------------
# Carbon (Sec. 28 Row 5 / Sec. 32 Phase B) measured >240d layoffs at
# -0.41 to -0.45 logit (z < -9), which the 60-day cap on rest_diff
# makes invisible. The split below keeps rest_diff untouched (frozen
# models use it) and adds two new A-minus-B diffs alongside it:
ACUTE_REST_CAP_DAYS = 7      # acute_rest caps at 7d (short-rest/fatigue)
LAYOFF_THRESHOLD_DAYS = 60   # layoff_logdays is 0 at or below 60d ...
# ... and ln(days / 60) above it (natural log, base e). It is 0 at
# exactly 60d and continuous there: 120d -> ln 2 = 0.693, 240d ->
# ln 4 = 1.386, 365d -> ln(365/60) = 1.806, 500d -> 2.120. A player
# with no match history scores acute_rest = 7 (the same neutral as
# _rest) and layoff_logdays = 0 (an unknown player is not a layoff
# returnee). Rest is whole days between match dates, as in _rest.

# Round -> day offset from the tournament start date (tourney_date).
# Verified against the actual round strings in tsa.db / wta.db, which
# contain exactly: R128, R64, R32, R16, QF, SF, F, RR, BR, ER (plus
# no other values). One day per round is a coarse approximation:
# Slams really spread early rounds over two days each, so this
# slightly underestimates late-round dates there, but it keeps every
# approx date inside the event (max offset 6d, every event lasts
# >= 7 days) and it is strictly better than tourney_date for the
# games7/games14 windows, which previously counted games from up to
# 6 days before the match was actually played. RR (round robin,
# Tour Finals / Fed Cup ties) has no fixed day, so it takes the
# mid-event offset 2; BR (bronze-medal match) is played last, offset
# 6 like a final; ER (early round, 4 ATP ties) offset 0. Unknown or
# missing round -> 0 (tourney_date itself).
ROUND_OFFSET_DAYS = {
    "R128": 0, "R64": 1, "R32": 2, "R16": 3,
    "QF": 4, "SF": 5, "F": 6,
    "RR": 2, "BR": 6, "ER": 0,
}


def approx_match_date(tourney_date, round_str):
    """Reconstructed match date: tourney_date + round offset.

    tourney_date is the tournament START date (every tourney_id in
    both DBs carries a single tourney_date, span 0 days). round_str
    is the Sackmann round label; see ROUND_OFFSET_DAYS for the
    mapping and its caveats.
    """
    offset = ROUND_OFFSET_DAYS.get((round_str or "").strip(), 0)
    return tourney_date + _dt.timedelta(days=offset)


class FatigueState:
    """Walk-forward per-player workload from matches already processed.

    rest_days: days since the player's last match with games > 0
    (walkovers do not count as playing), capped at 60, 7 if no
    history (a typical in-season gap). games7/games14: total games
    played in matches dated within the last 7/14 days before the
    current date. prev_minutes: minutes of the most recent match with
    a recorded duration, falling back to the player's running mean
    and then to the train-period tour mean supplied at construction.
    All four enter the container as A-minus-B diffs.
    """

    def __init__(self, tour_mean_minutes=100.0):
        self.tour_mean_minutes = tour_mean_minutes
        self._players = {}

    def _entry(self, player_id):
        return self._players.setdefault(player_id, {
            "last_date": None, "games": [], "last_minutes": None,
            "minutes_sum": 0.0, "minutes_n": 0,
        })

    def update(self, winner_id, loser_id, date, total_games, minutes,
               match_date=None):
        """Apply one match result. Call only AFTER features were read.

        `date` is the recorded date (tourney_date). `match_date` is
        the optional D1 approx_match_date for this match; when given,
        last_date and the games entries are keyed by it instead, so
        rest and the games windows are measured from the day the
        match was actually played. Default None preserves the exact
        pre-D1 behaviour (all existing callers pass only `date`).
        """
        key_date = match_date if match_date is not None else date
        for pid in (winner_id, loser_id):
            entry = self._entry(pid)
            if total_games > 0:
                entry["last_date"] = key_date
                entry["games"].append((key_date, total_games))
            if minutes is not None and minutes > 0:
                entry["last_minutes"] = minutes
                entry["minutes_sum"] += minutes
                entry["minutes_n"] += 1

    def _rest(self, player_id, date):
        entry = self._players.get(player_id)
        if entry is None or entry["last_date"] is None:
            return float(FATIGUE_REST_NEUTRAL_DAYS)
        days = (date - entry["last_date"]).days
        return float(min(max(days, 0), FATIGUE_REST_CAP_DAYS))

    # --- D1 rest split (new; rest_diff above is untouched) -------------
    def _rest_days(self, player_id, date):
        """Uncapped whole days since the last played match, or None
        when the player has no history. Never negative (a match
        dated before the last recorded one clamps to 0)."""
        entry = self._players.get(player_id)
        if entry is None or entry["last_date"] is None:
            return None
        return max((date - entry["last_date"]).days, 0)

    def _acute_rest(self, player_id, date):
        """Days since last match capped at <= 7d (short-rest/fatigue).
        No history -> 7.0, the same neutral as _rest."""
        days = self._rest_days(player_id, date)
        if days is None:
            return float(ACUTE_REST_CAP_DAYS)
        return float(min(days, ACUTE_REST_CAP_DAYS))

    def _layoff_logdays(self, player_id, date):
        """ln(days / 60) for layoffs > 60d, else exactly 0.0 (natural
        log, base e; 0 at exactly 60d, continuous there). No history
        -> 0.0. This is the term that sees the >240d layoffs Carbon
        measured at -0.41 to -0.45 logit: 240d -> 1.386, 365d -> 1.806."""
        days = self._rest_days(player_id, date)
        if days is None or days <= LAYOFF_THRESHOLD_DAYS:
            return 0.0
        return math.log(days / LAYOFF_THRESHOLD_DAYS)

    def diffs_split(self, player_a, player_b, date):
        """(acute_rest, layoff_logdays) A-minus-B diffs. NEW (D1);
        the existing diffs() rest component is untouched."""
        return (
            self._acute_rest(player_a, date) - self._acute_rest(player_b, date),
            self._layoff_logdays(player_a, date)
            - self._layoff_logdays(player_b, date),
        )

    def diffs_clean(self, player_a, player_b, approx_date):
        """(games7_clean, games14_clean) A-minus-B diffs, counting
        games in the 7/14 days before `approx_date` (the D1
        reconstructed match date) instead of before tourney_date.
        NEW (D1); games7_diff/games14_diff are untouched. The state
        must have been fed with match_date=approx dates (see
        update()) for the window edges to be exact; fed with plain
        tourney_dates it still shifts the window forward by the
        round offset, which is the main correction."""
        return (
            self._games_in(player_a, approx_date, 7)
            - self._games_in(player_b, approx_date, 7),
            self._games_in(player_a, approx_date, 14)
            - self._games_in(player_b, approx_date, 14),
        )

    def games7_diff_clean(self, player_a, player_b, approx_date):
        return (self._games_in(player_a, approx_date, 7)
                - self._games_in(player_b, approx_date, 7))

    def games14_diff_clean(self, player_a, player_b, approx_date):
        return (self._games_in(player_a, approx_date, 14)
                - self._games_in(player_b, approx_date, 14))

    def _games_in(self, player_id, date, days):
        entry = self._players.get(player_id)
        if entry is None:
            return 0.0
        cutoff = date - _dt.timedelta(days=days)
        return float(sum(g for d, g in entry["games"]
                         if cutoff <= d < date))

    def _prev_minutes(self, player_id):
        entry = self._players.get(player_id)
        if entry is None:
            return self.tour_mean_minutes
        if entry["last_minutes"] is not None:
            return float(entry["last_minutes"])
        if entry["minutes_n"] > 0:
            return entry["minutes_sum"] / entry["minutes_n"]
        return self.tour_mean_minutes

    def diffs(self, player_a, player_b, date):
        """(rest, games7, games14, prev_minutes) A-minus-B diffs."""
        return (
            self._rest(player_a, date) - self._rest(player_b, date),
            self._games_in(player_a, date, 7) - self._games_in(player_b, date, 7),
            self._games_in(player_a, date, 14) - self._games_in(player_b, date, 14),
            self._prev_minutes(player_a) - self._prev_minutes(player_b),
        )

    def games7_diff(self, player_a, player_b, date):
        return (self._games_in(player_a, date, 7)
                - self._games_in(player_b, date, 7))


# ---------------------------------------------------------------------------
# D2 (Phase D): weekly pre-match rankings (Sackmann weekly files)
# ---------------------------------------------------------------------------
# Replaces the year-end ranking as the ranking feature. The year-end
# table is stale mid-season (up to ~12 months old) and can leak
# future information where a match year's own year-end table is
# used; the weekly file gives the ranking as of the Monday before
# the match. The year-end loaders/builders (logreg.py
# load_year_end_rankings, wta_load.load_year_end_rankings_wta,
# _rank_feats) are untouched -- frozen models still use them.
#
# Source (verified on this machine, 2026-12-30; NO download needed):
#   WTA: <repo>/data/raw/tennis_wta/wta_rankings_*.csv
#        6 files, 2,154,318 data rows, ranking_date 1984-01-02 to
#        2026-06-08, 2,179 distinct ranking dates (2,167 Mondays;
#        the rest are 1-2 day holiday shifts), 9,900 distinct
#        player_ids, 100% of which match wta_players ids.
#   ATP: /home/hatch/workspace/tsa-vm/data/tennis_atp/atp_rankings_*.csv
#        7 files, 3,420,455 data rows, ranking_date 1973-08-27 to
#        2026-06-08, 17,033 distinct player_ids, 100% of which
#        match atp_players ids.
# Columns: ranking_date (YYYYMMDD), rank, player (Sackmann
# player_id, same id space as the DBs), points (WTA files carry an
# extra `tours` column, ignored). Weekly dates are almost always
# Mondays, 7 days apart (2,129 of 2,178 WTA gaps are exactly 7d).
#
# Coverage caveat: both tours' files end 2026-06-08, so matches
# after 2026-06-08 have NO weekly ranking available from this
# source (rank_before returns None -> the diff is 0.0, neutral).
# Train (<=2022) and validation (2023-2024) are fully covered; the
# locked test (2025-2026) is covered through 2026-06-08 only. A
# fresher weekly file would be needed before D3b rebuilds rows past
# that date. TML publishes no weekly-ranking equivalent, so there
# is no closer alternative on this machine; falling back to
# year-end for the tail would reintroduce the staleness D2 removes,
# so the builder returns neutral 0.0 instead (explicit, not silent).

class WeeklyRankings:
    """Pre-match weekly ranking lookup from Sackmann ranking CSVs.

    Per player, a sorted list of (ranking_date, rank, points).
    rank_before() returns the latest entry dated STRICTLY BEFORE
    the match date (no lookahead: a ranking published on the match
    date itself is never used, since Monday rankings postdate the
    weekend's finals only in the sense that they already include
    them -- strictly-before is the conservative rule and matches
    the year-end convention, whose ranking_date is late December
    of the prior year). weekly_rank_diff() mirrors the _rank_feats
    sign convention: logrank_diff = log(rank_B) - log(rank_A)
    (positive = A better ranked), logpoints_diff =
    log(points_A + 1) - log(points_B + 1) (positive = A more
    points). Either side missing -> 0.0 for that component.
    """

    def __init__(self, per_player=None, n_rows=0, source=""):
        self._players = per_player or {}
        self.n_rows = n_rows
        self.source = source
        self.n_dup_keys_dropped = 0
        self.n_dup_rows_dropped = 0

    @classmethod
    def from_csv_files(cls, paths):
        """Load one or more Sackmann ranking CSVs (paths may be
        globs). Returns a WeeklyRankings. Raises FileNotFoundError
        if no file matches, ValueError if no rows load.

        Duplicate (player, ranking_date) rows: the source
        contradicts itself for 182 (player, date) keys in
        2016-2024 (24 players, mostly 2024-04-29; e.g. Raducanu
        20240429 has (221, 343) AND (302, 236)). Checked against
        the neighbouring weeks and the players' match records,
        neither "keep first" nor "keep last" is right in general:
        for Raducanu/Loeb/Kung/Soboleva the FIRST row matches the
        adjacent weeks and the second is a stale value from months
        earlier, while for Prisacariu/Berberovic the SECOND row
        matches and the first is the outlier. So a contradicted
        (player, date) is DROPPED entirely (both rows): rank_before
        then falls back to the previous week's ranking, at most 14
        days stale and never a contradicted value. Zero matches in
        2016-2024 fall in any affected window, so the drop changes
        no walked feature; it only keeps the loader honest. The
        counts are recorded on the instance (n_dup_keys_dropped,
        n_dup_rows_dropped).
        """
        files = []
        for p in paths:
            files.extend(sorted(glob.glob(p)))
        if not files:
            raise FileNotFoundError(
                f"no weekly ranking files match: {paths}")
        per_player = {}
        n_rows = 0
        seen = {}
        for path in files:
            with open(path, newline="") as fh:
                for row in csv.DictReader(fh):
                    d = _dt.date(int(row["ranking_date"][:4]),
                                 int(row["ranking_date"][4:6]),
                                 int(row["ranking_date"][6:8]))
                    rank = int(row["rank"])
                    pts = row.get("points")
                    points = int(pts) if pts not in (None, "") else None
                    pid = int(row["player"])
                    key = (pid, d)
                    seen[key] = seen.get(key, 0) + 1
                    per_player.setdefault(pid, []).append(
                        (d, rank, points))
                    n_rows += 1
        dup_keys = {k for k, v in seen.items() if v > 1}
        n_dup_rows = 0
        if dup_keys:
            for pid, entries in per_player.items():
                kept = [e for e in entries if (pid, e[0]) not in dup_keys]
                n_dup_rows += len(entries) - len(kept)
                per_player[pid] = kept
            n_rows -= n_dup_rows
        for entries in per_player.values():
            entries.sort()
        if n_rows == 0:
            raise ValueError(f"no ranking rows loaded from {files}")
        obj = cls(per_player, n_rows, source="; ".join(files))
        obj.n_dup_keys_dropped = len(dup_keys)
        obj.n_dup_rows_dropped = n_dup_rows
        return obj

    @classmethod
    def from_csv_glob(cls, pattern):
        """Load every file matching one glob pattern."""
        return cls.from_csv_files([pattern])

    def coverage(self):
        """(n_rows, n_players, min_ranking_date, max_ranking_date)."""
        if not self._players:
            return (0, 0, None, None)
        dates = [e[0] for v in self._players.values() for e in v]
        return (self.n_rows, len(self._players), min(dates), max(dates))

    def rank_before(self, player_id, match_date):
        """(rank, points, ranking_date) of the latest weekly ranking
        dated STRICTLY BEFORE match_date, or None if the player has
        no ranking before that date (incl. no history at all)."""
        entries = self._players.get(player_id)
        if not entries:
            return None
        idx = bisect.bisect_left(entries, (match_date,))
        if idx == 0:
            return None
        d, rank, points = entries[idx - 1]
        return (rank, points, d)

    def weekly_rank_diff(self, player_a, player_b, match_date):
        """(logrank_diff, logpoints_diff) A-minus-B, same signs as
        _rank_feats. Missing either side -> 0.0 for that component."""
        ra = self.rank_before(player_a, match_date)
        rb = self.rank_before(player_b, match_date)
        if (ra is None or rb is None
                or ra[0] is None or rb[0] is None):
            logrank_d = 0.0
        else:
            logrank_d = math.log(rb[0]) - math.log(ra[0])
        if (ra is None or rb is None
                or ra[1] is None or rb[1] is None):
            logpoints_d = 0.0
        else:
            logpoints_d = math.log(ra[1] + 1) - math.log(rb[1] + 1)
        return logrank_d, logpoints_d


# ---------------------------------------------------------------------------
# WElo: games-weighted Elo, run in parallel with the plain Elo state
# ---------------------------------------------------------------------------

class WEloState:
    """Parallel Elo whose update is weighted by the winner's share of
    games, f = winner_games / total_games (Angelini, Candila &
    De Angelis, EJOR 297(1), 2022). Same K=32 and same surface-blend
    prior-100 formula as EloState, so the WElo diff is directly
    comparable with the Elo diff; it is a feature alongside Elo, never
    a replacement. Retirements are skipped (neutral handling, as in
    Pickledger: a retired match carries no reliable games margin),
    as are walkovers and matches with no parseable games. The plain
    Elo state still updates on retirements, exactly as production
    does; only this WElo state skips them.
    """

    def __init__(self, k=32.0, prior=100):
        self.k = k
        self.prior = prior
        self.overall = {}
        self.surface_rating = {}
        self.surface_n = {}

    def _overall(self, player_id):
        return self.overall.get(player_id, INITIAL_ELO)

    def _surface(self, player_id, surface):
        if surface is None:
            return None, 0
        key = (player_id, surface)
        return self.surface_rating.get(key, INITIAL_ELO), self.surface_n.get(key, 0)

    def blended(self, player_id, surface):
        overall = self._overall(player_id)
        if surface is None:
            return overall
        surf, n = self._surface(player_id, surface)
        return blended_elo(surf, overall, n, self.prior)

    def diff(self, player_a, player_b, surface):
        return self.blended(player_a, surface) - self.blended(player_b, surface)

    def update(self, winner_id, loser_id, surface, winner_games, total_games,
               retired=False, walkover=False):
        """Apply one match result. Call only AFTER features were read."""
        if walkover or retired or total_games <= 0:
            return
        f = winner_games / total_games
        self._update_pair(winner_id, loser_id, None, f)
        if surface is not None:
            self._update_pair(winner_id, loser_id, surface, f)

    def _update_pair(self, winner_id, loser_id, surface, f):
        if surface is None:
            w_rating = self._overall(winner_id)
            l_rating = self._overall(loser_id)
        else:
            w_rating, _ = self._surface(winner_id, surface)
            l_rating, _ = self._surface(loser_id, surface)
        expected = win_prob(w_rating, l_rating)
        delta = self.k * f * (1.0 - expected)
        if surface is None:
            self.overall[winner_id] = w_rating + delta
            self.overall[loser_id] = l_rating - delta
        else:
            self.surface_rating[(winner_id, surface)] = w_rating + delta
            self.surface_rating[(loser_id, surface)] = l_rating - delta
            self.surface_n[(winner_id, surface)] = \
                self.surface_n.get((winner_id, surface), 0) + 1
            self.surface_n[(loser_id, surface)] = \
                self.surface_n.get((loser_id, surface), 0) + 1


# ---------------------------------------------------------------------------
# Head-to-head: shrunk win% with a minimum-meetings floor
# ---------------------------------------------------------------------------

class H2HState:
    """Prior meetings between a pair, walk-forward.

    Keyed by (lower_id, higher_id) -> [wins by lower-id player,
    total meetings]. Feature for A (the lower-id player) is the
    shrunk win% minus 0.5, (wins + k*0.5) / (total + k) - 0.5, and
    0 when total < 3 meetings: with fewer meetings the number is
    noise, and the floor keeps the feature exactly neutral there.
    The same value negated is B's feature, so the diff is symmetric.
    """

    MIN_MEETINGS = 3

    def __init__(self):
        self._pairs = {}

    def update(self, winner_id, loser_id):
        lo, hi = (winner_id, loser_id) if winner_id < loser_id else (loser_id, winner_id)
        entry = self._pairs.setdefault((lo, hi), [0, 0])
        if winner_id == lo:
            entry[0] += 1
        entry[1] += 1

    def _feat(self, player_a, player_b, k):
        lo, hi = (player_a, player_b) if player_a < player_b else (player_b, player_a)
        entry = self._pairs.get((lo, hi))
        if entry is None or entry[1] < self.MIN_MEETINGS:
            return 0.0
        wins_lo, total = entry
        wins_a = wins_lo if player_a == lo else total - wins_lo
        return (wins_a + k * 0.5) / (total + k) - 0.5

    def diffs(self, player_a, player_b):
        """(h2h_k3, h2h_k5, h2h_k10) A-minus-B diffs.

        Each is 2x the shrunk win% deviation so the scale is roughly
        comparable with a win% difference: for A the feature is
        2 * (shrunk win% - 0.5), for B its negation.
        """
        return tuple(2.0 * self._feat(player_a, player_b, k)
                     for k in (3, 5, 10))


# ---------------------------------------------------------------------------
# Age: years at match date, from atp_players dob
# ---------------------------------------------------------------------------

def age_years(dob, date):
    """Age in years at `date`, or None if dob is missing."""
    if dob is None:
        return None
    if isinstance(dob, str):
        dob = _dt.date.fromisoformat(dob)
    return (date - dob).days / 365.25


# ---------------------------------------------------------------------------
# Recent-window serve: hold/break over the last 60 days only
# ---------------------------------------------------------------------------

RECENT_SERVE_DAYS = 60
RECENT_SERVE_SHRINK_K = 20  # games; fewer than the career state's 50,
# because a 60-day window holds far fewer games per player


class RecentServeState:
    """Per-player hold/break from matches in the last 60 days only.

    Same serve-column derivation as ServeState, but entries expire:
    only matches dated within RECENT_SERVE_DAYS before the current
    match count. The hypothesis is current serving form, not career
    skill: a player whose serve has recently improved (or declined)
    shows it here before the career rate, and the Elo rating, catch
    up. Shrinkage mirrors ServeState (surface rate toward the
    player's own recent overall rate, overall toward the tour prior)
    with a smaller K because the window is thin. A player with no
    match in the window gets the tour prior, so the diff is 0.
    """

    def __init__(self, shrink_k=RECENT_SERVE_SHRINK_K,
                 window_days=RECENT_SERVE_DAYS):
        self.shrink_k = shrink_k
        self.window_days = window_days
        self._players = {}

    def _entries(self, player_id):
        return self._players.setdefault(player_id, [])

    def update(self, winner_id, loser_id, surface, date,
               w_sv_gms, w_bp_faced, w_bp_saved,
               l_sv_gms, l_bp_faced, l_bp_saved):
        """Apply one match result. Call only AFTER features were read."""
        stats = (w_sv_gms, w_bp_faced, w_bp_saved,
                 l_sv_gms, l_bp_faced, l_bp_saved)
        if any(s is None for s in stats):
            return
        if w_sv_gms <= 0 or l_sv_gms <= 0:
            return
        w_svc_won = _clamp_won(w_sv_gms - (w_bp_faced - w_bp_saved), w_sv_gms)
        w_ret_won = _clamp_won(l_bp_faced - l_bp_saved, l_sv_gms)
        l_svc_won = _clamp_won(l_sv_gms - (l_bp_faced - l_bp_saved), l_sv_gms)
        l_ret_won = _clamp_won(w_bp_faced - w_bp_saved, w_sv_gms)
        for pid, svc_won, svc_played, ret_won, ret_played in (
            (winner_id, w_svc_won, w_sv_gms, w_ret_won, l_sv_gms),
            (loser_id, l_svc_won, l_sv_gms, l_ret_won, w_sv_gms),
        ):
            self._entries(pid).append(
                (date, surface, svc_won, svc_played, ret_won, ret_played))

    def _window(self, player_id, date):
        cutoff = date - _dt.timedelta(days=self.window_days)
        return [e for e in self._players.get(player_id, [])
                if e[0] > cutoff]

    def _shrunk(self, won, played, prior):
        return (won + self.shrink_k * prior) / (played + self.shrink_k)

    def rates(self, player_id, surface, date):
        """(hold, break) over the last 60 days, pre-match state."""
        entries = self._window(player_id, date)
        if not entries:
            prior = TOUR_HOLD_PRIOR.get(surface, TOUR_HOLD_OVERALL) \
                if surface is not None else TOUR_HOLD_OVERALL
            return prior, 1.0 - prior
        svc_won = sum(e[2] for e in entries)
        svc_played = sum(e[3] for e in entries)
        ret_won = sum(e[4] for e in entries)
        ret_played = sum(e[5] for e in entries)
        hold_overall = self._shrunk(svc_won, svc_played, TOUR_HOLD_OVERALL)
        brk_overall = self._shrunk(ret_won, ret_played, 1.0 - TOUR_HOLD_OVERALL)
        if surface is None:
            return hold_overall, brk_overall
        surf = [e for e in entries if e[1] == surface]
        if not surf:
            return hold_overall, brk_overall
        hold = self._shrunk(sum(e[2] for e in surf),
                            sum(e[3] for e in surf), hold_overall)
        brk = self._shrunk(sum(e[4] for e in surf),
                           sum(e[5] for e in surf), brk_overall)
        return hold, brk

    def diffs(self, player_a, player_b, surface, date):
        """(hold_a - hold_b, break_a - break_b) from pre-match state."""
        ha, ba = self.rates(player_a, surface, date)
        hb, bb = self.rates(player_b, surface, date)
        return ha - hb, ba - bb


# ---------------------------------------------------------------------------
# Serve residual: actual hold/break minus what the Elo implies
# ---------------------------------------------------------------------------

def fit_rate_vs_elo(snapshots):
    """OLS fit of a per-player rate on overall Elo, train data only.

    snapshots: list of (elo, hold, break) per player, one row each,
    taken at the end of the train period. Returns
    {"hold": (intercept, slope), "break": (intercept, slope)}.
    The mapping is frozen before validation is ever scored, so it
    carries no lookahead. A player's residual is then
    actual_shrunk_rate - expected_rate(elo): serving skill above or
    below what a player of that rating usually serves. By
    construction the residual is orthogonal (in the linear sense) to
    the Elo level, which is exactly the overlap the career hold%
    suffered from.
    """
    n = len(snapshots)
    if n < 10:
        raise ValueError("need at least 10 player snapshots to fit")
    mean_elo = sum(s[0] for s in snapshots) / n
    out = {}
    for idx, name in ((1, "hold"), (2, "break")):
        mean_rate = sum(s[idx] for s in snapshots) / n
        num = sum((s[0] - mean_elo) * (s[idx] - mean_rate) for s in snapshots)
        den = sum((s[0] - mean_elo) ** 2 for s in snapshots)
        slope = num / den if den > 0 else 0.0
        out[name] = (mean_rate - slope * mean_elo, slope)
    return out


def serve_residual(actual_rate, elo, coef):
    """actual rate minus the Elo-implied rate, clamped to [-0.5, 0.5].

    coef is (intercept, slope) from fit_rate_vs_elo. The implied rate
    is clamped to [0.05, 0.95] so extrapolation to extreme Elos
    cannot produce an absurd expectation.
    """
    intercept, slope = coef
    implied = intercept + slope * elo
    implied = min(max(implied, 0.05), 0.95)
    return min(max(actual_rate - implied, -0.5), 0.5)


# ---------------------------------------------------------------------------
# Dominance: how convincingly a player wins, not just that they win
# ---------------------------------------------------------------------------

DOMINANCE_LAST_WINS = 10
DOMINANCE_SHRINK_K = 2.0  # wins; shrink toward a 0.5 games-share


class DominanceState:
    """Average games-share in a player's recent wins.

    Each completed win contributes winner_games / total_games
    (6-0 6-0 is 1.0, 7-6 7-6 is ~0.54). The feature is the mean over
    the player's last 10 wins, shrunk toward 0.5 and centred, so a
    player with no recent wins scores 0. Retirements and walkovers
    are excluded: their games-share is not a dominance signal. This
    tests a different hypothesis from WElo (dropped, z=-0.82): not a
    second rating, but whether the manner of recent wins carries
    information beyond the win/loss Elo already absorbed.
    """

    def __init__(self, last_wins=DOMINANCE_LAST_WINS,
                 shrink_k=DOMINANCE_SHRINK_K):
        self.last_wins = last_wins
        self.shrink_k = shrink_k
        self._players = {}

    def update(self, winner_id, loser_id, winner_games, total_games,
               retired=False, walkover=False):
        """Apply one match result. Call only AFTER features were read."""
        if walkover or retired or total_games <= 0:
            return
        self._players.setdefault(winner_id, []).append(
            winner_games / total_games)

    def _feat(self, player_id):
        entries = self._players.get(player_id, [])[-self.last_wins:]
        n = len(entries)
        if n == 0:
            return 0.0
        return (sum(entries) + self.shrink_k * 0.5) / (n + self.shrink_k) - 0.5

    def diff(self, player_a, player_b):
        """dominance_a - dominance_b, symmetric by construction."""
        return self._feat(player_a) - self._feat(player_b)


# ---------------------------------------------------------------------------
# Glicko gate: trust Elo less when either player is low-information
# ---------------------------------------------------------------------------

def elo_high_rd_interaction(elo_diff, rd_a, rd_b, threshold):
    """elo_diff when either player is low-information, else 0.

    The gate is max(rd_a, rd_b) >= threshold (threshold = median
    max-RD over train scored matches). The model already has the
    plain elo_diff column, so this one extra column gives it a
    separate Elo slope for low-information matches: if uncertainty
    should dampen Elo, the fitted weight on this column is negative
    and partly cancels the plain Elo slope there. Either player
    being uncertain makes the diff unreliable, hence max, not min.
    A linear RD diff (dropped, z=-0.66) cannot express this: RD
    matters only when it is large, i.e. as a gate, not as a slope.
    """
    if max(rd_a, rd_b) >= threshold:
        return elo_diff
    return 0.0


# ---------------------------------------------------------------------------
# Win rate and experience: career / surface win%, match counts
# ---------------------------------------------------------------------------

WINRATE_SHRINK_K = 10  # matches; shrink toward 0.5 (overall) or the
# player's own overall rate (surface)


class WinRateState:
    """Walk-forward per-player win rates and match counts.

    Overall win% is shrunk toward 0.5, surface win% toward the
    player's own overall rate, both with K = 10 matches. Experience
    is log1p of matches played (career and surface): counts are
    large and skewed, so the log keeps a 500-match veteran from
    dominating the scale. Every entry is a difference, so a player
    with no history scores the prior (win% diff 0, experience diff
    from 0 matches vs the opponent's count, which is the honest
    signal: an unknown player really is inexperienced).
    """

    def __init__(self, shrink_k=WINRATE_SHRINK_K):
        self.shrink_k = shrink_k
        self._players = {}

    def _entry(self, player_id):
        return self._players.setdefault(
            player_id, {"overall": [0, 0], "by_surface": {}})

    def update(self, winner_id, loser_id, surface):
        """Apply one match result. Call only AFTER features were read."""
        for pid, won in ((winner_id, 1), (loser_id, 0)):
            entry = self._entry(pid)
            entry["overall"][0] += won
            entry["overall"][1] += 1
            if surface is not None:
                surf = entry["by_surface"].setdefault(surface, [0, 0])
                surf[0] += won
                surf[1] += 1

    def _overall_rate(self, player_id):
        entry = self._players.get(player_id)
        if entry is None:
            return 0.0  # centred: no history -> 0
        w, n = entry["overall"]
        return (w + self.shrink_k * 0.5) / (n + self.shrink_k) - 0.5

    def _surface_rate(self, player_id, surface):
        overall = self._overall_rate(player_id)
        if surface is None:
            return overall
        entry = self._players.get(player_id)
        if entry is None:
            return 0.0
        surf = entry["by_surface"].get(surface)
        if surf is None:
            return overall
        w, n = surf
        # Shrink toward the player's own overall (uncentred) rate.
        overall_uncentred = overall + 0.5
        return (w + self.shrink_k * overall_uncentred) / (n + self.shrink_k) - 0.5

    def _counts(self, player_id, surface):
        entry = self._players.get(player_id)
        if entry is None:
            return 0, 0
        overall_n = entry["overall"][1]
        surf_n = 0
        if surface is not None:
            surf = entry["by_surface"].get(surface)
            surf_n = surf[1] if surf is not None else 0
        return overall_n, surf_n

    def diffs(self, player_a, player_b, surface):
        """(winpct, surface winpct, log1p experience, log1p surface
        experience) A-minus-B diffs, all centred/symmetric."""
        return (
            self._overall_rate(player_a) - self._overall_rate(player_b),
            self._surface_rate(player_a, surface)
            - self._surface_rate(player_b, surface),
            math.log1p(self._counts(player_a, surface)[0])
            - math.log1p(self._counts(player_b, surface)[0]),
            math.log1p(self._counts(player_a, surface)[1])
            - math.log1p(self._counts(player_b, surface)[1]),
        )


# ---------------------------------------------------------------------------
# Venue win rate: how a player does at THIS tournament
# ---------------------------------------------------------------------------

VENUE_SHRINK_K = 5  # matches; shrink toward the player's overall rate


class VenueState:
    """Walk-forward win rate at a specific tournament (tourney_id).

    The feature is the venue-specific EXCESS: the player's win rate
    at this tournament, shrunk toward their own overall win rate,
    minus that overall rate. A player with no prior match at the
    venue scores exactly 0, so the column is silent where there is
    no information instead of restating the career win% (which the
    win-rate batch already measures). Sparse by construction: most
    (player, venue) pairs have 0-2 prior meetings.
    """

    def __init__(self, shrink_k=VENUE_SHRINK_K):
        self.shrink_k = shrink_k
        self._venues = {}  # (player_id, tourney_id) -> [wins, total]
        self._overall = {}  # player_id -> [wins, total]

    def update(self, winner_id, loser_id, tourney_id):
        """Apply one match result. Call only AFTER features were read."""
        for pid, won in ((winner_id, 1), (loser_id, 0)):
            entry = self._venues.setdefault((pid, tourney_id), [0, 0])
            entry[0] += won
            entry[1] += 1
            overall = self._overall.setdefault(pid, [0, 0])
            overall[0] += won
            overall[1] += 1

    def _overall_rate(self, player_id):
        entry = self._overall.get(player_id)
        if entry is None or entry[1] == 0:
            return 0.5
        return entry[0] / entry[1]

    def _excess(self, player_id, tourney_id):
        entry = self._venues.get((player_id, tourney_id))
        if entry is None or entry[1] == 0:
            return 0.0
        overall = self._overall_rate(player_id)
        w, n = entry
        venue_rate = (w + self.shrink_k * overall) / (n + self.shrink_k)
        return venue_rate - overall

    def diff(self, player_a, player_b, tourney_id):
        """venue excess of A minus venue excess of B."""
        return (self._excess(player_a, tourney_id)
                - self._excess(player_b, tourney_id))

    def n_prior(self, player_id, tourney_id):
        """Prior matches at the venue (for coverage reporting)."""
        entry = self._venues.get((player_id, tourney_id))
        return entry[1] if entry is not None else 0


# ---------------------------------------------------------------------------
# Tournament country (for the home flag)
# ---------------------------------------------------------------------------

# IOC country codes, keyed by Sackmann tourney_name, for the 149
# distinct non-Davis-Cup, non-Olympic tournament names that appear in
# 2001-2024 (the scored window). Every entry is a city the author
# could place from the name itself; the five moving events (Tour
# Finals / Masters Cup, Laver Cup, NextGen Finals, United Cup,
# Atp Cup) are handled by year/rules in tournament_country() below,
# not here. Anything not listed returns None (neutral). Obscure
# pre-2001 one-off events are deliberately left out rather than
# guessed.
TOURNAMENT_COUNTRY = {
    "ATP Rio de Janeiro": "BRA", "Acapulco": "MEX", "Adelaide": "AUS",
    "Adelaide 1": "AUS", "Adelaide 2": "AUS", "Almaty": "KAZ",
    "Amersfoort": "NED", "Amsterdam": "NED", "Antalya": "TUR",
    "Antwerp": "BEL", "Astana": "KAZ", "Athens": "GRE",
    "Atlanta": "USA", "Auckland": "NZL", "Australian Open": "AUS",
    "Bangkok": "THA", "Banja Luka": "BIH", "Barcelona": "ESP",
    "Basel": "SUI", "Bastad": "SWE", "Beijing": "CHN",
    "Belgrade": "SRB", "Belgrade ": "SRB", "Belgrade 2": "SRB",
    "Bogota": "COL", "Brisbane": "AUS", "Brussels": "BEL",
    "Bucharest": "ROU", "Budapest": "HUN", "Buenos Aires": "ARG",
    "Cagliari": "ITA", "Canada Masters": "CAN", "Casablanca": "MAR",
    "Chengdu": "CHN", "Chennai": "IND", "Cincinnati Masters": "USA",
    "Cologne 1": "GER", "Cologne 2": "GER", "Copenhagen": "DEN",
    "Cordoba": "ARG", "Costa Do Sauipe": "BRA", "Dallas": "USA",
    "Delray Beach": "USA", "Doha": "QAT", "Dubai": "UAE",
    "Dusseldorf": "GER", "Eastbourne": "GBR", "Estoril": "POR",
    "Florence": "ITA", "Geneva": "SUI", "Gijon": "ESP",
    "Great Ocean Road Open": "AUS", "Gstaad": "SUI", "Halle": "GER",
    "Hamburg": "GER", "Hamburg Masters": "GER", "Hangzhou": "CHN",
    "Ho Chi Minh City": "VIE", "Hong Kong": "HKG", "Houston": "USA",
    "Indian Wells Masters": "USA", "Indianapolis": "USA",
    "Istanbul": "TUR", "Johannesburg": "RSA", "Kitzbuhel": "AUT",
    "Kuala Lumpur": "MAS", "Las Vegas": "USA", "Long Island": "USA",
    "Los Angeles": "USA", "Los Cabos": "MEX", "Lyon": "FRA",
    "Madrid Masters": "ESP", "Mallorca": "ESP", "Marbella": "ESP",
    "Marrakech": "MAR", "Marseille": "FRA", "Melbourne": "AUS",
    "Memphis": "USA", "Metz": "FRA", "Miami Masters": "USA",
    "Milan": "ITA", "Monte Carlo Masters": "MCO",
    "Montpellier": "FRA", "Moscow": "RUS", "Mumbai": "IND",
    "Munich": "GER", "Murray River Open": "AUS", "Naples": "ITA",
    "New Haven": "USA", "New York": "USA", "Newport": "USA",
    "Nice": "FRA", "Nottingham": "GBR", "Nur-Sultan": "KAZ",
    "Palermo": "ITA", "Paris Masters": "FRA", "Parma": "ITA",
    "Poertschach": "AUT", "Pune": "IND", "Queen's Club": "GBR",
    "Quito": "ECU", "Rio De Janeiro": "BRA", "Rio de Janeiro": "BRA",
    "Roland Garros": "FRA", "Rome Masters": "ITA",
    "Rotterdam": "NED", "San Diego": "USA", "San Jose": "USA",
    "Santiago": "CHI", "Sao Paulo": "BRA", "Sardinia": "ITA",
    "Scottsdale": "USA", "Seoul": "KOR", "Shanghai": "CHN",
    "Shanghai Masters": "CHN", "Shenzhen": "CHN", "Singapore": "SGP",
    "Sofia": "BUL", "Sopot": "POL", "St Petersburg": "RUS",
    "St. Petersburg": "RUS", "St. Poelten": "AUT",
    "Stockholm": "SWE", "Stuttgart": "GER",
    "Stuttgart Masters": "GER", "Sydney": "AUS", "Tashkent": "UZB",
    "Tel Aviv": "ISR", "Tokyo": "JPN", "US Open": "USA",
    "Us Open": "USA", "Umag": "CRO", "Valencia": "ESP",
    "Vienna": "AUT", "Vina del Mar": "CHI", "Warsaw": "POL",
    "Washington": "USA", "Wimbledon": "GBR", "Winston-Salem": "USA",
    "Zagreb": "CRO", "Zhuhai": "CHN", "s Hertogenbosch": "NED",
}

# City -> country for "<City> Olympics" names.
OLYMPIC_CITY_COUNTRY = {
    "Paris": "FRA", "Tokyo": "JPN", "London": "GBR", "Rio": "BRA",
    "Beijing": "CHN", "Athens": "GRE", "Sydney": "AUS",
    "Atlanta": "USA", "Barcelona": "ESP", "Seoul": "KOR",
    "Los Angeles": "USA",
}

# Year-based locations for events that moved. (start_year, country)
# in chronological order; the last entry whose start_year <= the
# match year wins. Tour Finals / Masters Cup: Turin from 2021,
# London 2009-2020, Shanghai 2005-2008 and 2002, Houston 2003-2004,
# Sydney 2001, Lisbon 2000; before 2000 the location is not mapped
# (None).
TOUR_FINALS_LOCATIONS = [
    (2000, "POR"), (2001, "AUS"), (2002, "CHN"), (2003, "USA"),
    (2005, "CHN"), (2009, "GBR"), (2021, "ITA"),
]
LAVER_CUP_LOCATIONS = [
    (2017, "CZE"), (2018, "USA"), (2019, "SUI"), (2021, "USA"),
    (2022, "GBR"), (2023, "CAN"), (2024, "GER"),
]
NEXTGEN_LOCATIONS = [(2017, "ITA"), (2023, "KSA")]


def _year_location(locations, year):
    country = None
    for start_year, code in locations:
        if year >= start_year:
            country = code
        else:
            break
    return country


def tournament_country(tourney_name, date):
    """IOC country code for a tournament, or None if unverifiable.

    Rules, in order:
    - Davis Cup ties ("Davis Cup ...: XXX vs YYY"): the host is the
      first-named team (Davis Cup lists the home team first).
    - "<City> Olympics": the city map above.
    - Tour Finals / Laver Cup / NextGen Finals: year-based tables.
    - United Cup / Atp Cup: Australia (both are played in Australia).
    - Otherwise the static TOURNAMENT_COUNTRY map by tourney name.
    `date` is a datetime.date (tourney_date). Unknown -> None.
    """
    name = (tourney_name or "").strip()
    if name.startswith("Davis Cup"):
        # "...: XXX vs YYY" -- host first. Ties without a colon
        # (e.g. "Davis Cup WG2 PO: ...") still carry the pair.
        if ":" in name:
            pair = name.rsplit(":", 1)[1].strip()
            if " vs " in pair:
                host = pair.split(" vs ", 1)[0].strip()
                if len(host) == 3 and host.isalpha():
                    return host.upper()
        return None
    if name.endswith("Olympics"):
        city = name[:-len("Olympics")].strip()
        return OLYMPIC_CITY_COUNTRY.get(city)
    year = date.year if date is not None else None
    if name in ("Tour Finals", "Masters Cup") and year is not None:
        return _year_location(TOUR_FINALS_LOCATIONS, year)
    if name == "Laver Cup" and year is not None:
        return _year_location(LAVER_CUP_LOCATIONS, year)
    if name in ("NextGen Finals", "Next Gen Finals") and year is not None:
        return _year_location(NEXTGEN_LOCATIONS, year)
    if name in ("United Cup", "Atp Cup"):
        return "AUS"
    return TOURNAMENT_COUNTRY.get(name)


# ---------------------------------------------------------------------------
# Point-level serve stats: 1st/2nd win%, ace/DF rates, BP conv/save
# ---------------------------------------------------------------------------

# Tour priors, train period 2001-2022 (both players' serve points).
# 1st win% 0.7116, 2nd win% 0.5059, ace 0.0758, DF 0.0376,
# BP conversion 0.3970, BP save 0.6030. Per-surface priors for the
# three stats that move most with surface; DF/BP use the overall
# prior on every surface (their surface variation is small).
POINT_SERVE_PRIOR = {
    "first": 0.7116, "second": 0.5059, "ace": 0.0758,
    "df": 0.0376, "bp_conv": 0.3970, "bp_save": 0.6030,
}
POINT_SERVE_SURFACE_PRIOR = {
    "Hard": {"first": 0.7212, "second": 0.5071, "ace": 0.0842},
    "Clay": {"first": 0.6823, "second": 0.4991, "ace": 0.0523},
    "Grass": {"first": 0.7393, "second": 0.5168, "ace": 0.0946},
    "Carpet": {"first": 0.7406, "second": 0.5122, "ace": 0.0961},
}
# Shrinkage in points/chances. First/second serves are plentiful
# (K=100); aces/DFs are rarer per match (K=200); break points are
# the scarcest (K=50 chances).
POINT_SERVE_SHRINK_K = {
    "first": 100, "second": 100, "ace": 200,
    "df": 200, "bp_conv": 50, "bp_save": 50,
}
_POINT_STATS = ("first", "second", "ace", "df", "bp_conv", "bp_save")


class PointServeState:
    """Walk-forward per-player point-level serve stats.

    Same shape as ServeState (surface rate shrunk toward the
    player's own overall rate, overall toward the tour prior), but
    on points rather than games: a decomposition of the serve the
    game-level hold% cannot see (a big first serve vs a steady
    second serve vs break-point nerve). The hypothesis is that the
    mix matters beyond the hold rate itself; the career hold%
    batch (dropped twice, z=-1.24 / -1.41) says the level does not.

    Per match, the winner's serving numbers come from the w_*
    columns and the loser's from the l_* columns; break-point
    conversion is a return stat, so the winner's conversion uses
    the l_* columns (opponent's serve) and vice versa. Any NULL
    serve column means the match carries no point data: the state
    is left untouched, the same all-or-nothing rule as ServeState.
    """

    def __init__(self):
        self._players = {}

    def _entry(self, player_id):
        entry = self._players.get(player_id)
        if entry is None:
            entry = {"overall": {s: [0, 0] for s in _POINT_STATS},
                     "by_surface": {}}
            self._players[player_id] = entry
        return entry

    @staticmethod
    def _add(counts, svc):
        for s in _POINT_STATS:
            counts[s][0] += svc[s][0]
            counts[s][1] += svc[s][1]

    @staticmethod
    def _side_stats(svpt, first_in, first_won, second_won, ace, df,
                    bp_faced, bp_saved, opp_bp_faced, opp_bp_saved):
        """Serving numbers for one player in one match.

        second_won is the Sackmann w_2nd_won count; second-serve
        attempts are svpt - first_in. bp_conv uses the opponent's
        serve columns (breaks the player converted).
        """
        return {
            "first": [first_won, first_in],
            "second": [second_won, max(svpt - first_in, 0)],
            "ace": [ace, svpt],
            "df": [df, svpt],
            "bp_conv": [opp_bp_faced - opp_bp_saved, opp_bp_faced],
            "bp_save": [bp_saved, bp_faced],
        }

    def update(self, winner_id, loser_id, surface,
               w_svpt, w_1st_in, w_1st_won, w_2nd_won, w_ace, w_df,
               w_bp_faced, w_bp_saved,
               l_svpt, l_1st_in, l_1st_won, l_2nd_won, l_ace, l_df,
               l_bp_faced, l_bp_saved):
        """Apply one match result. Call only AFTER features were read."""
        stats = (w_svpt, w_1st_in, w_1st_won, w_2nd_won, w_ace, w_df,
                 w_bp_faced, w_bp_saved,
                 l_svpt, l_1st_in, l_1st_won, l_2nd_won, l_ace, l_df,
                 l_bp_faced, l_bp_saved)
        if any(s is None for s in stats):
            return
        if w_svpt <= 0 or l_svpt <= 0:
            return
        w_svc = self._side_stats(
            w_svpt, w_1st_in, w_1st_won, w_2nd_won, w_ace, w_df,
            w_bp_faced, w_bp_saved, l_bp_faced, l_bp_saved)
        l_svc = self._side_stats(
            l_svpt, l_1st_in, l_1st_won, l_2nd_won, l_ace, l_df,
            l_bp_faced, l_bp_saved, w_bp_faced, w_bp_saved)
        for pid, svc in ((winner_id, w_svc), (loser_id, l_svc)):
            entry = self._entry(pid)
            self._add(entry["overall"], svc)
            if surface is not None:
                surf = entry["by_surface"].setdefault(
                    surface, {s: [0, 0] for s in _POINT_STATS})
                self._add(surf, svc)

    def _shrunk(self, counts, stat, prior):
        won, played = counts[stat]
        k = POINT_SERVE_SHRINK_K[stat]
        return (won + k * prior) / (played + k)

    def rates(self, player_id, surface):
        """{stat: shrunk rate} for one player on a surface."""
        entry = self._players.get(player_id)
        out = {}
        for stat in _POINT_STATS:
            if entry is None:
                prior = POINT_SERVE_PRIOR[stat]
                if surface is not None:
                    prior = POINT_SERVE_SURFACE_PRIOR.get(
                        surface, {}).get(stat, prior)
                out[stat] = prior
                continue
            overall = self._shrunk(entry["overall"], stat,
                                   POINT_SERVE_PRIOR[stat])
            if surface is None:
                out[stat] = overall
                continue
            surf = entry["by_surface"].get(surface)
            if surf is None:
                out[stat] = overall
                continue
            prior = overall
            out[stat] = self._shrunk(surf, stat, prior)
        return out

    def diffs(self, player_a, player_b, surface):
        """Six A-minus-B diffs, in _POINT_STATS order."""
        ra = self.rates(player_a, surface)
        rb = self.rates(player_b, surface)
        return tuple(ra[s] - rb[s] for s in _POINT_STATS)


# Momentum (form slope) is implemented as FormState.form_5,
# FormState.form_20 and FormState.momentum_diff methods on the
# FormState class above: (last-5 win% minus last-20 win%) of A
# minus the same for B. Trajectory, not level: the level versions
# (form raw / residual) were both dropped (z=-0.33 / -0.89), so
# only the slope is tested here.


# ---------------------------------------------------------------------------
# Clutch: tiebreak win%, deciding-set record, comeback after losing
# the first set
# ---------------------------------------------------------------------------

# Tour rate for winning a match after losing the first set,
# train period 2001-2022 (65,131 parsed matches): 0.1923.
COMEBACK_PRIOR = 0.1923
CLUTCH_TB_SHRINK_K = 10.0    # tiebreaks; shrink toward 0.5
CLUTCH_DECSET_SHRINK_K = 5.0  # deciding sets; shrink toward 0.5
CLUTCH_COMEBACK_SHRINK_K = 5.0  # opportunities; shrink toward 0.19


def parse_clutch(score):
    """Set-level detail from a Sackmann score string.

    Returns (tb_won_by_winner, tb_played, set_winners) where
    set_winners is a list of booleans, one per completed set, True
    if the match winner won that set. A set counts as a tiebreak
    set when its token carries "(...)" tiebreak points, or is a
    bracketed match tiebreak "[10-7]". A bare "7-6" with no
    parentheses carries no tiebreak information and is not counted.
    Walkovers / bare RET return empty lists.
    """
    if score is None:
        return 0, 0, []
    s = str(score).strip()
    if s in ("", "W/O", "Walkover", "RET"):
        return 0, 0, []
    tb_won = 0
    tb_played = 0
    set_winners = []
    for token in s.split():
        if token == "RET":
            continue
        if token.startswith("[") and token.endswith("]"):
            tb_played += 1
            tb_won += 1  # bracketed set is won by the match winner
            set_winners.append(True)
            continue
        core = token.split("(")[0]
        if "-" not in core:
            continue
        try:
            ga, gb = core.split("-", 1)
            ga, gb = int(ga), int(gb)
        except ValueError:
            continue
        won_set = ga > gb
        set_winners.append(won_set)
        if "(" in token:
            tb_played += 1
            if won_set:
                tb_won += 1
    return tb_won, tb_played, set_winners


class ClutchState:
    """Walk-forward per-player clutch records.

    Tiebreaks: (won, played) per player; the loser of a tiebreak
    set is recorded as a tiebreak loss. Deciding sets: the last set
    of a match that went the distance (sets == best_of); best_of
    None means the deciding set cannot be identified and is
    skipped. Comebacks: a match whose first set the player lost but
    the match they won (opportunities = matches where they lost the
    first set). All three are win% shrunk toward their prior and
    centred, so a player with no history scores 0. The literature
    says clutch persistence is weak, so this batch is expected to
    be small; it is reported honestly either way.
    """

    def __init__(self):
        self._players = {}

    def _entry(self, player_id):
        return self._players.setdefault(player_id, {
            "tb": [0, 0], "dec": [0, 0], "come": [0, 0]})

    def update(self, winner_id, loser_id, score, best_of):
        """Apply one match result. Call only AFTER features were read."""
        tb_won, tb_played, set_winners = parse_clutch(score)
        if not set_winners:
            return
        w_entry = self._entry(winner_id)
        l_entry = self._entry(loser_id)
        w_entry["tb"][0] += tb_won
        w_entry["tb"][1] += tb_played
        l_entry["tb"][0] += tb_played - tb_won
        l_entry["tb"][1] += tb_played
        if best_of is not None and len(set_winners) == best_of:
            dec_won = set_winners[-1]
            w_entry["dec"][0] += 1 if dec_won else 0
            w_entry["dec"][1] += 1
            l_entry["dec"][0] += 0 if dec_won else 1
            l_entry["dec"][1] += 1
        if not set_winners[0]:
            # Winner lost the first set and still won: a comeback.
            w_entry["come"][0] += 1
            w_entry["come"][1] += 1
        else:
            # Loser won the first set and lost: a failed comeback.
            l_entry["come"][0] += 0
            l_entry["come"][1] += 1

    def _rate(self, player_id, key, shrink_k, prior):
        entry = self._players.get(player_id)
        if entry is None:
            return 0.0
        won, played = entry[key]
        if played == 0:
            return 0.0
        return (won + shrink_k * prior) / (played + shrink_k) - prior

    def diffs(self, player_a, player_b):
        """(tiebreak, deciding-set, comeback) A-minus-B diffs."""
        return (
            self._rate(player_a, "tb", CLUTCH_TB_SHRINK_K, 0.5)
            - self._rate(player_b, "tb", CLUTCH_TB_SHRINK_K, 0.5),
            self._rate(player_a, "dec", CLUTCH_DECSET_SHRINK_K, 0.5)
            - self._rate(player_b, "dec", CLUTCH_DECSET_SHRINK_K, 0.5),
            self._rate(player_a, "come", CLUTCH_COMEBACK_SHRINK_K,
                       COMEBACK_PRIOR)
            - self._rate(player_b, "come", CLUTCH_COMEBACK_SHRINK_K,
                         COMEBACK_PRIOR),
        )


# ---------------------------------------------------------------------------
# In-event games: how much a player has already played at THIS event
# ---------------------------------------------------------------------------

class EventState:
    """Games already played at the current tournament, per player.

    Keyed by (player_id, tourney_id). The walk visits matches in
    (tourney_date, tourney_id, match_num) order, so earlier rounds
    of the same event are processed before later ones, and the
    count at feature-read time is exactly the games played so far
    at this event. Walkovers add 0 games. This is in-tournament
    progression, distinct from the games7/games14 fatigue windows
    (which span events).
    """

    def __init__(self):
        self._games = {}

    def update(self, winner_id, loser_id, tourney_id, total_games):
        for pid in (winner_id, loser_id):
            key = (pid, tourney_id)
            self._games[key] = self._games.get(key, 0) + total_games

    def diff(self, player_a, player_b, tourney_id):
        """Games already played at this event, A minus B."""
        return float(self._games.get((player_a, tourney_id), 0)
                     - self._games.get((player_b, tourney_id), 0))


# ---------------------------------------------------------------------------
# Recent retirements: injury proxy from the last 60 days
# ---------------------------------------------------------------------------

RETIRE_WINDOW_DAYS = 60


class RetirementState:
    """Whether a player (or their opponent) retired recently.

    In Sackmann scores RET marks a match the loser retired from,
    so the loser is always the retiree. Two flags per player, each
    1 if such an event happened within the last 60 days, else 0:
    self-retired (the player retired: an injury signal about them)
    and opponent-retired (an opponent retired against them: the
    player won by retirement, which says little about the player's
    own fitness and may instead mark an easy win). Both enter as
    diffs so the regression can weight them separately.
    """

    def __init__(self, window_days=RETIRE_WINDOW_DAYS):
        self.window_days = window_days
        self._self = {}
        self._opp = {}

    def update(self, winner_id, loser_id, date, retired):
        """Apply one match result. Call only AFTER features were read."""
        if not retired:
            return
        self._self.setdefault(loser_id, []).append(date)
        self._opp.setdefault(winner_id, []).append(date)

    def _flag(self, dates, date):
        if not dates:
            return 0.0
        cutoff = date - _dt.timedelta(days=self.window_days)
        return 1.0 if any(d > cutoff for d in dates) else 0.0

    def diffs(self, player_a, player_b, date):
        """(self-retired, opponent-retired) A-minus-B diffs."""
        return (
            self._flag(self._self.get(player_a, []), date)
            - self._flag(self._self.get(player_b, []), date),
            self._flag(self._opp.get(player_a, []), date)
            - self._flag(self._opp.get(player_b, []), date),
        )


# ---------------------------------------------------------------------------
# D4 (Phase D): Challenger / Qualifying Elo
# ---------------------------------------------------------------------------
# Interpretation (the review text is ambiguous here, so this is
# stated explicitly rather than guessed silently). Two readings:
#   (a) feed Challenger/Qualifying matches into the MAIN Elo update
#       itself (change compute_elo.py / EloState so the locked Elo
#       state also updates on them);
#   (b) keep the main Elo exactly as it is (main-tour matches only)
#       and maintain a SEPARATE parallel Elo, updated only on
#       Challenger/Qualifying matches, read as one extra A-minus-B
#       feature (chall_elo_diff) alongside the existing elo_diff.
# This work implements (b). Reading (a) would change the frozen
# Elo baseline and every locked model built on it (ATP 22-col,
# WTA 20-col: their elo_diff column would move on every row), so
# it is a baseline change for Au to decide separately, not a
# feature test. If (b) shows signal, (a) can then be tested as
# its own decision (it would need a refit and a re-lock).
#
# Definition of a "Challenger/Qualifying match" (per tour; the
# second tiers differ in kind, the concept is the same: matches
# below the main tour, plus qualifying rounds of main-tour events):
#   ATP: any row of Sackmann atp_matches_qual_chall_*.csv.
#        Verified on this machine: every row is level C
#        (Challenger, main draw and its own Q rounds) or a Q1/Q2/Q3
#        round at a main-tour level (G/M/A). The loader asserts
#        this composition and fails loudly on any other row.
#   WTA: any row of Sackmann wta_matches_qual_itf_*.csv.
#        ITF tiers (numeric $K levels: 10/15/20/25/35/40/50/60/
#        75/80/100 across eras), WTA 125s (level C --
#        the Challenger equivalent; their main-draw matches live
#        ONLY in these files), and Q1-Q5 rounds of main-tour
#        events (levels G/P/PM/I/T1-T5/W). The loader asserts the
#        same predicate. (One exception found: 2024 Buenos Aires 125
#        sits in wta.db as level W, 31 rows; it is therefore already
#        in main Elo and is NOT double-counted -- no qual_itf row
#        exists for it.)
# What is NOT in either source: the DBs themselves
# (data/tsa.db / data/wta.db) contain main-draw matches only --
# no level C (ATP), no Q rounds, no ITF tiers -- verified by
# GROUP BY tourney_level / round on both tables.
#
# Mechanics: ChallEloState wraps the SAME EloState as the locked
# model (K=32, INITIAL_ELO 1500, surface blend prior 100), so the
# feature is directly comparable with elo_diff. Differences from
# the main walk, all deliberate:
#   - walkovers do NOT update it (B10 rule: a W/O carries no
#     on-court information). Retirements update normally (B10:
#     RET counts). The main backtest walk still updates its Elo
#     on walkovers (frozen quirk, untouched here).
#   - same-player rows (winner_id == loser_id, the 199999
#     "Unknown" placeholder) are skipped.
#   - it is fed ONLY Challenger/Qualifying matches; no main-tour
#     match ever touches it, and no Challenger/Qualifying match
#     ever touches any other walk-forward state (serve, form,
#     fatigue, ...). The D4 test is therefore clean: the only
#     difference from the D3 z10 rows is one added column.
# Feature: chall_elo_diff = blended ChallElo(A) - blended
# ChallElo(B) on the match surface; 0.0 when neither player has
# Challenger/Qualifying history (both at the 1500 prior).
#
# Walk interleaving / leakage rule: the main walk iterates
# main-tour matches in (tourney_date, tourney_id, match_num)
# order, unchanged. A pointer advances through the
# Challenger/Qualifying matches sorted by chall_qual_sort_key
# (date, tourney_id, 0, match_num) -- the 0 puts a qualifying
# match BEFORE any main-draw match of the same (date,
# tourney_id), so a qualifier's main-draw match sees their
# qualifying wins. A qual match is fed only when its sort key is
# strictly less than the current main match's key
# (date, tourney_id, 1, match_num): only Challenger/Qualifying
# matches from tournaments starting on or before the main
# match's tournament start date are ever visible -- no
# lookahead. Same-date ties between a Challenger match and a
# main-tour match in different cities are unresolvable at
# tourney_date granularity (the same limitation as the existing
# walk) and are documented, not silently resolved.
#
# Alternatives considered, not built:
#   - Challenger match-count / recency (e.g. log1p Chall matches
#     in the last 12 months): measures "playing down" / sharpness,
#     not skill, and overlaps the layoff features. A follow-up
#     if chall_elo_diff shows nothing.
#   - Blending ChallElo into main Elo with a weight: equivalent
#     to reading (a) with a weight; same frozen-baseline problem.
#   - Overall-only ChallElo (no surface split): simpler, but the
#     surface blend is part of the locked formula and Challenger
#     surfaces vary; keep the blend for comparability.
#   - Challenger win% (VenueState-style excess): noisier than Elo
#     for the same history; Elo is the project's established
#     skill measure.

# Tourney levels that mark a sub-tour event outright (no round
# check needed): ATP Challenger 'C'; WTA 125s ('C'); WTA ITF
# prize-money tiers, which are numeric $K codes and changed
# across eras (10/15/20/25/35/40/50/60/75/80/100 -- the first
# version of this predicate listed only the 2024 tiers
# {15,35,50,75,100} and the loader's fail-loud assert caught
# the 1990s $10K/$25K and 2017 $60K/$80K rows before any
# selection ran; the predicate is now "all digits", which covers
# every tier the full-history survey found). Any other level
# counts only as a qualifying round (Q + digits: Q1-Q5 in the
# early years; QF is a quarterfinal and must NOT match).
CHALL_QUAL_LEVELS = {"C"}


def _is_qual_round(round_str):
    """Q1..Q5 (early years had 4- and 5-round qualifying draws).
    QF is a quarterfinal, not a qualifying round."""
    r = (round_str or "").strip()
    return len(r) >= 2 and r[0] == "Q" and r[1:].isdigit()


def is_chall_qual_match(m):
    """True iff m is a Challenger/Qualifying match (see D4 header).

    m needs tourney_level and round. Level C / numeric ITF tier
    counts outright; any other level counts only as a qualifying
    round (Q1-Q5). A main-draw main-tour row returns False.
    """
    level = (m.get("tourney_level") or "").strip()
    if level in CHALL_QUAL_LEVELS or level.isdigit():
        return True
    return _is_qual_round(m.get("round"))


def chall_qual_sort_key(m):
    """Sort key for a Challenger/Qualifying match: (date, tourney_id,
    0, match_num). The 0 sorts it before main-draw matches of the
    same (date, tourney_id) -- see the D4 header for why."""
    return (m["tourney_date"], m["tourney_id"], 0, m["match_num"])


def main_match_sort_key(m):
    """Sort key for a main-tour match in the D4 merge: (date,
    tourney_id, 1, match_num). Main matches keep their existing
    relative order; the 1 only separates them from qual matches
    of the same (date, tourney_id)."""
    return (m["tourney_date"], m["tourney_id"], 1, m["match_num"])


def load_chall_qual_matches(paths, end_date=None):
    """Load Challenger/Qualifying matches from Sackmann qual files.

    paths: list of glob patterns (ATP atp_matches_qual_chall_*.csv
    and/or WTA wta_matches_qual_itf_*.csv). end_date: optional
    date; rows dated after it are dropped (ATP: 2024-12-31, the
    selection window; WTA: the frozen locked-test cutoff
    2026-05-25 -- a post-cutoff qual match must not feed a test
    row). Returns (rows, stats): rows are dicts with tourney_id,
    tourney_name, surface, tourney_level, tourney_date (date),
    match_num (int), winner_id, loser_id, score, round -- the
    fields ChallEloState needs -- sorted by chall_qual_sort_key.
    Rows with missing ids or unparseable dates are skipped and
    counted. Any row failing is_chall_qual_match raises
    ValueError: a main-tour row in a qual file would silently
    contaminate the Challenger Elo, so the loader fails loudly
    instead of feeding it.
    """
    files = []
    for p in paths:
        files.extend(sorted(glob.glob(p)))
    if not files:
        raise FileNotFoundError(
            f"no Challenger/Qualifying files match: {paths}")
    rows = []
    stats = {"n_files": len(files), "n_rows_read": 0,
             "n_rows_kept": 0, "n_dropped_after_end_date": 0,
             "n_skipped_no_ids": 0, "n_skipped_bad_date": 0,
             "levels": {}, "rounds": {}}
    for path in files:
        with open(path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                stats["n_rows_read"] += 1
                raw_date = (r.get("tourney_date") or "").strip()
                try:
                    d = _dt.date(int(raw_date[:4]), int(raw_date[4:6]),
                                 int(raw_date[6:8]))
                except (ValueError, IndexError):
                    stats["n_skipped_bad_date"] += 1
                    continue
                if end_date is not None and d > end_date:
                    stats["n_dropped_after_end_date"] += 1
                    continue
                try:
                    w_id = int(r["winner_id"])
                    l_id = int(r["loser_id"])
                    mnum = int(r["match_num"])
                except (TypeError, ValueError):
                    stats["n_skipped_no_ids"] += 1
                    continue
                m = {
                    "tourney_id": r.get("tourney_id"),
                    "tourney_name": r.get("tourney_name") or None,
                    "surface": r.get("surface") or None,
                    "tourney_level": (r.get("tourney_level") or "").strip(),
                    "tourney_date": d,
                    "match_num": mnum,
                    "winner_id": w_id,
                    "loser_id": l_id,
                    "score": r.get("score") or None,
                    "round": (r.get("round") or "").strip(),
                }
                if not is_chall_qual_match(m):
                    raise ValueError(
                        f"non-Challenger/Qualifying row in {path}: "
                        f"level={m['tourney_level']!r} "
                        f"round={m['round']!r} "
                        f"tourney={m['tourney_id']!r} "
                        f"match_num={mnum}")
                stats["levels"][m["tourney_level"]] = \
                    stats["levels"].get(m["tourney_level"], 0) + 1
                stats["rounds"][m["round"]] = \
                    stats["rounds"].get(m["round"], 0) + 1
                rows.append(m)
                stats["n_rows_kept"] += 1
    rows.sort(key=chall_qual_sort_key)
    stats["date_range"] = (
        str(rows[0]["tourney_date"]) if rows else None,
        str(rows[-1]["tourney_date"]) if rows else None)
    return rows, stats


class ChallEloState:
    """Parallel Elo fed ONLY on Challenger/Qualifying matches.

    Wraps EloState (elo_state.py) with the locked model's exact
    formulas (K=32, prior 100, 1500 start), so chall_elo_diff is
    directly comparable with elo_diff. update_match() skips
    walkovers (B10: no on-court information) and same-player rows
    (the 199999 placeholder); retirements update normally.
    Call only AFTER the feature was read for the current match.
    """

    def __init__(self):
        # Local import, two spellings: the runners run with
        # scripts/backtest on sys.path ("elo_state"), while a
        # package import (scripts.backtest.features) needs the
        # dotted path. elo_state does not import features, so
        # there is no cycle either way.
        try:
            from elo_state import EloState
        except ImportError:  # pragma: no cover - import style
            from scripts.backtest.elo_state import EloState
        self._elo = EloState()
        self._seen = set()
        self.n_fed = 0
        self.n_skipped_walkover = 0
        self.n_skipped_same_player = 0

    def update_match(self, m):
        """Apply one Challenger/Qualifying match result."""
        w_id, l_id = m["winner_id"], m["loser_id"]
        if w_id is None or l_id is None:
            return
        if w_id == l_id:
            self.n_skipped_same_player += 1
            return
        _wg, _lg, _sets, _retired, walkover = parse_score(m.get("score"))
        if walkover:
            self.n_skipped_walkover += 1
            return
        self._elo.update(w_id, l_id, m.get("surface"))
        self._seen.add(w_id)
        self._seen.add(l_id)
        self.n_fed += 1

    def diff(self, player_a, player_b, surface):
        """Blended ChallElo(A) - blended ChallElo(B), 0.0 when
        neither player has Challenger/Qualifying history."""
        blended_a, _, _, _ = self._elo.blended(player_a, surface)
        blended_b, _, _, _ = self._elo.blended(player_b, surface)
        return blended_a - blended_b

    def has_history(self, player_id):
        """True once the player has played a fed Chall/Qual match."""
        return player_id in self._seen

    def n_players(self):
        return len(self._seen)
