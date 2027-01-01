"""WTA 20-column logreg scorer (TSA Phase D, D3f). Stdlib only.

Frozen model: scripts/backtest/outputs/logreg_round4_wta_d1d2_z10.json
'final' (20 adopted columns, C=1.0, l1_ratio=0.0, NO intercept) -- the
locked WTA model for 2027 (single-feature 10% / whole-package 20%
two-tier rule, Au Dec 30 2026). The fitted coefficients apply to
TRAIN-standardised features (fit set train 2016-2022, 16,016 rows,
mean/std frozen below as SCALER_MEAN / SCALER_SCALE; recovered from
the rows pickle wta_rows_d1d2.pkl -- the model JSON carries no
scaler); the live probability is sigmoid(sum(coef * standardised_x)).

This replaces the old WTA default (Elo-only: the 13-col model failed
its locked test, z=-0.97, so WTA stayed on the frozen Elo baseline).
There is no prior WTA logreg scorer module to supersede.

Feature computation is a verbatim stdlib port of
scripts/backtest/run_logreg_wta_rescreen2016_d1d2.py build_rows_wta
for the 20 adopted columns only. Shared tour-neutral helpers
(EloState, FatigueState, score parsing, age) are imported from
twenty_col.py; the WTA states (WElo, H2H, Retirement, ServeElo,
Glicko, Event, WeeklyRankings) are defined here. States that feed no
adopted column (Serve/RecentServe/PointServe, Form/momentum,
Clutch, WinRate, Venue, Dominance, hand/pace/acepace) are not
replayed: they cannot change any of the 20 features. Every other
state is replayed in the same walk order (tourney_date, tourney_id,
match_num) with features read BEFORE the update, so there is no
leakage by construction.

Glicko (welo_diff / rd_diff / elo_x_rdshrink / elo_x_highrd): RDs
come from a Glicko-2 state over ISO-calendar-week rating periods
(glicko.py), replayed inline in the walk exactly as
compute_glicko_features does: a week's games are simultaneous, so
RDs for a match are read from the pre-week state (all earlier weeks
flushed, the current week's bucket NOT yet flushed). The walk keeps
the current week's bucket pending; features() flushes only weeks
strictly before the match date, so live scoring of a match in the
same week as the last DB matches uses the same pre-week RDs the
reference would. RD_THRESHOLD (91.17564107469951) is the median
max-RD over train scored matches, frozen from the model JSON.

Weekly rankings (D2) come from the Sackmann WTA ranking CSVs, same
as the ATP module (see twentytwo_col.py): $TSA_WEEKLY_WTA_GLOB,
then <repo>/data/raw/tennis_wta/wta_rankings_*.csv, then
<data_dir>/raw/tennis_wta/wta_rankings_*.csv. Missing files fail
loudly (FileNotFoundError), never silently 0.0. NOTE (Dec 30 2026):
the CSVs on this machine end 2026-06-08, so weekly diffs for later
matches use the latest ranking strictly before the match date --
up to ~7 months stale by Jan 2027. The locked test used the same
files, so verification reproduces; live 2027 scoring needs a
Sackmann rankings refresh for the weekly features to be current.

ORIENTATION (same finding as twenty_col.py): build_rows always
scores with A = the LOWER player id, and one adopted column
(age_x_load7 = age_diff * games7_diff) is a product of two diffs,
hence EVEN under a swap -- so the model is not symmetric. The
locked test is defined only in the lower-id orientation, so live
scoring MUST canonicalise to it (local_scorer.get_locked_probability
does) and map back to the named sides.

LIVE APPROXIMATIONS (snapshot.py has no round and no tourney_id):
- weekly_date: the reference reads weekly rankings against
  approx_match_date (tourney start + round offset). Live, the
  snapshot passes the actual match date (start_time), which is what
  the approximation estimates -- weekly lookups use it directly.
- event_games_diff: 0.0 live (no tourney_id for the upcoming match);
  the walk/verification path passes the real tourney_id.
- fatigue / age use the match date live, where the reference uses
  tourney_date (same convention as the 20-col arm).

Verification: /tmp/verify_locked.py replays the same walk, scores
every locked-test row (2025 + 2026H1 to the frozen cutoff
2026-05-25, main-tour non-team, n=3,675) and compares Brier/D/z
and per-match probabilities against the reference rows pickle
(wta_rows_d1d2.pkl) and the locked-test JSON.
Locked-test target (locked_test_wta_rescreen2016_z10.json):
baseline Brier 0.21588228821714134, model Brier 0.21209342223196181,
D=-0.003788865985179541, z=-3.3662792872030525.
"""

import bisect
import csv
import datetime as _dt
import glob
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from twenty_col import (  # noqa: E402
    EloState,
    FatigueState,
    age_years,
    parse_score,
)

MODEL_VERSION = (
    "20-col logreg (logreg_round4_wta_d1d2_z10.json final), "
    "C=1.0 l1=0.0, no intercept"
)
MODEL_SOURCE = (
    "scripts/backtest/outputs/logreg_round4_wta_d1d2_z10.json final"
)

ADOPTED_COLUMNS = ['elo_diff', 'rest_diff', 'games7_diff', 'games14_diff', 'prevmin_diff', 'welo_diff', 'rd_diff', 'elo_x_rdshrink', 'age_diff', 'age_x_close', 'age_x_load7', 'h2h_k3', 'weekly_logrank_diff', 'weekly_logpoints_diff', 'ret_self_diff', 'ret_opp_diff', 'serve_elo_diff', 'return_elo_diff', 'event_games_diff', 'elo_x_highrd']
COEF = [-0.17144580769679038, -0.08813432019829104, -0.020277536594506967, 0.12346082308837927, -0.05432395541403928, 0.2615662284362009, -0.17531166052184885, 0.29730461258166985, -0.1701690118783065, 0.07638379579365624, -0.04654929926583875, 0.006165169440849461, -0.1522198093980626, 0.21746784435061128, -0.04206744895702081, -0.0028841766853170674, 0.2483294216030623, 0.15743325588230697, 0.011119606362052567, -0.03104621827331369]
SCALER_MEAN = [27.462967044870123, -0.5120504495504495, 1.0939685314685315, 2.5658716283716285, 1.620392331912813, 35.700534684811466, -15.0920615069063, 20.638003727458162, 4.2095968713011835, 2.8356966027716504, 4.26818595504427, 0.005847560240746033, 0.20103271119535782, 0.16658324237883196, 0.00924075924075924, 0.0010614385614385615, 7.249128946911615, 6.0293304923182625, -0.2584290709290709, 23.202540436000294]
SCALER_SCALE = [155.45113503385934, 17.598789368993486, 32.81341194666332, 49.023508159221606, 54.63516171829812, 149.65321424755368, 57.17024586396147, 123.37466370505474, 3.9857932063639567, 2.943440329007269, 188.30786327235043, 0.12728203087738255, 1.4332357850405548, 1.1428490426780695, 0.3583449621037776, 0.42735084354433, 73.52447598092427, 59.638869146247444, 11.246664957090923, 111.2455207282253]
# Median max-RD over train scored matches (frozen, model JSON final).
RD_THRESHOLD = 91.17564107469951

INITIAL_ELO = 1500.0
DEFAULT_K = 32.0
PRIOR = 100


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def _win_prob(rating_a, rating_b):
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def _blended_elo(surface_elo, overall_elo, n_surface, prior=PRIOR):
    surface_elo = float(surface_elo)
    overall_elo = float(overall_elo)
    if prior is None:
        return overall_elo
    if n_surface is None or n_surface <= 0:
        return overall_elo
    if prior == 0:
        return surface_elo
    w = n_surface / (n_surface + prior)
    return w * surface_elo + (1.0 - w) * overall_elo


def _normalize_name(name):
    import re
    import unicodedata
    if name is None:
        return ""
    text = unicodedata.normalize("NFD", str(name))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("'", "").replace("\u2019", "").replace("`", "")
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _is_team_exhibition(tourney_name):
    norm = _normalize_name(tourney_name)
    return ("united cup" in norm or "laver cup" in norm or "next gen" in norm
            or "nextgen" in norm)


# WTA level mapping (wta_const.WTA_LEVEL_TO_A / WTA_MAIN_TOUR_LEVELS).
WTA_LEVEL_TO_A = {
    "W": "A", "P": "A", "PM": "A", "I": "A",
    "T1": "A", "T2": "A", "T3": "A", "T4": "A", "T5": "A",
    "F": "F", "G": "G", "D": "D", "O": "O",
}
WTA_MAIN_TOUR_LEVELS = {"A", "F", "G", "M"}


def _is_scored(m):
    level = WTA_LEVEL_TO_A.get(m["tourney_level"])
    return level in WTA_MAIN_TOUR_LEVELS and not _is_team_exhibition(
        m["tourney_name"])


# --- D1 approx match date (features.approx_match_date) ----------------------
ROUND_OFFSET_DAYS = {
    "R128": 0, "R64": 1, "R32": 2, "R16": 3,
    "QF": 4, "SF": 5, "F": 6,
    "RR": 2, "BR": 6, "ER": 0,
}


def approx_match_date(tourney_date, round_str):
    """Reconstructed match date: tourney_date + round offset."""
    offset = ROUND_OFFSET_DAYS.get((round_str or "").strip(), 0)
    return tourney_date + _dt.timedelta(days=offset)


# --- Event state (features.EventState) --------------------------------------
class EventState:
    """Games already played at the current tournament, per player."""

    def __init__(self):
        self._games = {}

    def update(self, winner_id, loser_id, tourney_id, total_games):
        for pid in (winner_id, loser_id):
            key = (pid, tourney_id)
            self._games[key] = self._games.get(key, 0) + total_games

    def diff(self, player_a, player_b, tourney_id):
        """Games already played at this event, A minus B."""
        if tourney_id is None:
            return 0.0
        return float(self._games.get((player_a, tourney_id), 0)
                     - self._games.get((player_b, tourney_id), 0))


# --- Weekly rankings (features.WeeklyRankings) ------------------------------
class WeeklyRankings:
    """Pre-match weekly ranking lookup from Sackmann ranking CSVs.

    Per player, a sorted list of (ranking_date, rank, points).
    rank_before() returns the latest entry dated STRICTLY BEFORE
    the match date. weekly_rank_diff() mirrors the _rank_feats
    sign convention: logrank_diff = log(rank_B) - log(rank_A),
    logpoints_diff = log(points_A + 1) - log(points_B + 1).
    Either side missing -> 0.0 for that component.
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
        globs). Raises FileNotFoundError if no file matches,
        ValueError if no rows load. A contradicted (player, date)
        is DROPPED entirely: rank_before then falls back to the
        previous week's ranking.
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
        dated STRICTLY BEFORE match_date, or None."""
        entries = self._players.get(player_id)
        if not entries:
            return None
        idx = bisect.bisect_left(entries, (match_date,))
        if idx == 0:
            return None
        d, rank, points = entries[idx - 1]
        return (rank, points, d)

    def weekly_rank_diff(self, player_a, player_b, match_date):
        """(logrank_diff, logpoints_diff) A-minus-B."""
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


def _default_weekly_glob(data_dir=None):
    """Weekly WTA ranking CSV glob: env override, then the repo
    data tree, then <data_dir>/raw/tennis_wta (nd layout if the
    CSVs are synced there). Returns the first glob with a match."""
    env = os.environ.get("TSA_WEEKLY_WTA_GLOB", "")
    candidates = []
    if env:
        candidates.append(env)
    repo_root = Path(__file__).resolve().parent.parent.parent
    candidates.append(str(repo_root / "data" / "raw" / "tennis_wta"
                          / "wta_rankings_*.csv"))
    if data_dir:
        candidates.append(str(Path(data_dir) / "raw" / "tennis_wta"
                              / "wta_rankings_*.csv"))
    for pat in candidates:
        if glob.glob(pat):
            return pat
    return candidates[0]


# --- WElo (features.WEloState) ------------------------------------------------
class WEloState:
    """Games-weighted Elo (Angelini et al. 2022): update weighted by
    the winner's share of games. Same K=32 and surface-blend
    prior-100 as EloState. Retirements, walkovers and matches with
    no parseable games are skipped; the plain Elo state still
    updates on retirements."""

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
        return _blended_elo(surf, overall, n, self.prior)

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
        expected = _win_prob(w_rating, l_rating)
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


# --- H2H (features.H2HState) --------------------------------------------------
class H2HState:
    """Prior meetings between a pair, walk-forward. Feature for A
    (the lower-id player) is the shrunk win% minus 0.5,
    (wins + k*0.5) / (total + k) - 0.5, and 0 when total < 3
    meetings. diffs() returns 2x the shrunk deviation per k."""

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
        """(h2h_k3, h2h_k5, h2h_k10) A-minus-B diffs."""
        return tuple(2.0 * self._feat(player_a, player_b, k)
                     for k in (3, 5, 10))


# --- Retirement (features.RetirementState) ------------------------------------
RETIRE_WINDOW_DAYS = 60


class RetirementState:
    """Whether a player (or their opponent) retired in the last
    60 days. In Sackmann scores RET marks a match the loser retired
    from, so the loser is always the retiree."""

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


# --- Glicko gate (features.elo_high_rd_interaction) ---------------------------
def elo_high_rd_interaction(elo_diff, rd_a, rd_b, threshold):
    """elo_diff when either player is low-information
    (max(rd_a, rd_b) >= threshold), else 0."""
    if max(rd_a, rd_b) >= threshold:
        return elo_diff
    return 0.0


# --- Serve Elo / return Elo (wta_serveelo.ServeEloState) ----------------------
# Expected hold when serve and return ratings are equal, set to the
# WTA tour hold prior (train 2001-2022): 400*log10(p/(1-p)).
WTA_TOUR_HOLD_OVERALL = 0.6481
HOLD_OFFSET = 400.0 * math.log10(
    WTA_TOUR_HOLD_OVERALL / (1.0 - WTA_TOUR_HOLD_OVERALL))


def _clamp_won(won, played):
    if won < 0:
        return 0
    if won > played:
        return played
    return won


class ServeEloState:
    """Paired serve/return Elo ratings, walk-forward. Both start at
    1500, K=32 on the 400-point logistic scale. Per match, for
    server P against returner O: frac = held / service games,
    E = win_prob(serve_P + HOLD_OFFSET, return_O),
    serve_P += K*(frac - E), return_O += K*(E - frac).
    Matches with incomplete serve stats are skipped."""

    def __init__(self, k=DEFAULT_K):
        self.k = k
        self.serve = {}
        self.ret = {}
        self.n_serve_games = {}

    def _serve(self, player_id):
        return self.serve.get(player_id, INITIAL_ELO)

    def _ret(self, player_id):
        return self.ret.get(player_id, INITIAL_ELO)

    def diffs(self, player_a, player_b):
        """(serve_elo_diff, return_elo_diff, both_have_history)."""
        sa, sb = self._serve(player_a), self._serve(player_b)
        ra, rb = self._ret(player_a), self._ret(player_b)
        both = (self.n_serve_games.get(player_a, 0) > 0
                and self.n_serve_games.get(player_b, 0) > 0)
        return sa - sb, ra - rb, both

    def update(self, winner_id, loser_id,
               w_sv_gms, w_bp_faced, w_bp_saved,
               l_sv_gms, l_bp_faced, l_bp_saved):
        """Apply one match result. Call only AFTER features were read."""
        stats = (w_sv_gms, w_bp_faced, w_bp_saved,
                 l_sv_gms, l_bp_faced, l_bp_saved)
        if any(s is None for s in stats):
            return
        if w_sv_gms <= 0 or l_sv_gms <= 0:
            return
        w_held = _clamp_won(w_sv_gms - (w_bp_faced - w_bp_saved), w_sv_gms)
        l_held = _clamp_won(l_sv_gms - (l_bp_faced - l_bp_saved), l_sv_gms)
        self._update_pair(winner_id, loser_id, w_held, w_sv_gms)
        self._update_pair(loser_id, winner_id, l_held, l_sv_gms)
        self.n_serve_games[winner_id] = (
            self.n_serve_games.get(winner_id, 0) + w_sv_gms)
        self.n_serve_games[loser_id] = (
            self.n_serve_games.get(loser_id, 0) + l_sv_gms)

    def _update_pair(self, server_id, returner_id, held, played):
        frac = held / played
        expected = _win_prob(self._serve(server_id) + HOLD_OFFSET,
                             self._ret(returner_id))
        delta = self.k * (frac - expected)
        self.serve[server_id] = self._serve(server_id) + delta
        self.ret[returner_id] = self._ret(returner_id) - delta


# --- Glicko-2 (glicko.GlickoState) ---------------------------------------------
# Direct port of glicko.py steps 1-8 (Glickman 2022). Rating periods
# are ISO calendar weeks (date.toordinal() // 7). A player who has
# never played starts at 1500 / RD 350 / sigma 0.06; tau = 0.5.
GLICKO_SCALE = 173.7178
GLICKO_TAU = 0.5
GLICKO_EPSILON = 1e-6
GLICKO_INITIAL_RD = 350.0
GLICKO_INITIAL_SIGMA = 0.06


def _glicko_g(phi):
    return 1.0 / math.sqrt(1.0 + 3.0 * phi * phi / (math.pi * math.pi))


def _glicko_e(mu, mu_j, phi_j):
    return 1.0 / (1.0 + math.exp(-_glicko_g(phi_j) * (mu - mu_j)))


def _volatility_update(phi, sigma, v, delta):
    """Paper step 5: new sigma via the Illinois algorithm."""
    a = math.log(sigma * sigma)

    def f(x):
        ex = math.exp(x)
        num = ex * (delta * delta - phi * phi - v - ex)
        den = 2.0 * (phi * phi + v + ex) ** 2
        return num / den - (x - a) / (GLICKO_TAU * GLICKO_TAU)

    A = a
    if delta * delta > phi * phi + v:
        B = math.log(delta * delta - phi * phi - v)
    else:
        k = 1
        while True:
            B = a - k * GLICKO_TAU
            if f(B) > 0:
                break
            k += 1
            if k > 100:
                raise RuntimeError("volatility bracket search did not converge")
    fA, fB = f(A), f(B)
    _iters = 0
    while abs(B - A) > GLICKO_EPSILON:
        C = A + (A - B) * fA / (fB - fA)
        fC = f(C)
        if fC * fB <= 0:
            A, fA = B, fB
        else:
            fA = fA / 2.0
        B, fB = C, fC
        _iters += 1
        if _iters > 1000:
            raise RuntimeError("volatility Illinois iteration did not converge")
    return math.exp(A / 2.0)


def _glicko_update_player(mu, phi, sigma, games):
    """One rating period for one player (paper steps 3-8)."""
    if not games:
        raise ValueError("update_player needs at least one game")
    v_inv = 0.0
    delta_sum = 0.0
    for mu_j, phi_j, s in games:
        g = _glicko_g(phi_j)
        e = _glicko_e(mu, mu_j, phi_j)
        v_inv += g * g * e * (1.0 - e)
        delta_sum += g * (s - e)
    v = 1.0 / v_inv
    delta = v * delta_sum
    sigma_prime = _volatility_update(phi, sigma, v, delta)
    phi_star = math.sqrt(phi * phi + sigma_prime * sigma_prime)
    phi_prime = 1.0 / math.sqrt(1.0 / (phi_star * phi_star) + 1.0 / v)
    mu_prime = mu + phi_prime * phi_prime * delta_sum
    return mu_prime, phi_prime, sigma_prime


class GlickoState:
    """Per-player Glicko-2 state over weekly rating periods.

    Stored per player: (mu, phi, sigma, last_week), all on the
    Glicko-2 scale. phi is the RD at the end of last_week's update;
    the effective pre-period phi for a later week w is
    sqrt(phi^2 + sigma^2 * (w - last_week)).
    """

    def __init__(self):
        self._players = {}

    @staticmethod
    def _week_of(date):
        return date.toordinal() // 7

    def _entry(self, player_id):
        entry = self._players.get(player_id)
        if entry is None:
            entry = {
                "mu": 0.0,
                "phi": GLICKO_INITIAL_RD / GLICKO_SCALE,
                "sigma": GLICKO_INITIAL_SIGMA,
                "last_week": None,
            }
            self._players[player_id] = entry
        return entry

    def phi_eff(self, player_id, date):
        """Pre-period phi for a match on `date` (idle growth applied)."""
        entry = self._entry(player_id)
        if entry["last_week"] is None:
            return entry["phi"]
        weeks = self._week_of(date) - entry["last_week"]
        if weeks <= 0:
            return entry["phi"]
        return math.sqrt(entry["phi"] ** 2 + entry["sigma"] ** 2 * weeks)

    def mu(self, player_id):
        return self._entry(player_id)["mu"]

    def rd(self, player_id, date):
        """Pre-period RD on the original scale (rating points)."""
        return self.phi_eff(player_id, date) * GLICKO_SCALE

    def end_of_week(self, date, games_by_player):
        """Apply one week's games. games_by_player: player_id ->
        list of (opp_id, score). All reads use pre-week states.
        """
        week = self._week_of(date)
        pre = {}
        for pid, games in games_by_player.items():
            entry = self._entry(pid)
            pre[pid] = (entry["mu"], self.phi_eff(pid, date))
            for opp_id, _s in games:
                if opp_id not in pre:
                    o_entry = self._entry(opp_id)
                    pre[opp_id] = (o_entry["mu"], self.phi_eff(opp_id, date))
        updates = {}
        for pid, games in games_by_player.items():
            mu, phi = pre[pid]
            sigma = self._entry(pid)["sigma"]
            opp_games = [(pre[opp][0], pre[opp][1], s) for opp, s in games]
            updates[pid] = _glicko_update_player(mu, phi, sigma, opp_games)
        for pid, (mu_p, phi_p, sigma_p) in updates.items():
            entry = self._entry(pid)
            entry["mu"] = mu_p
            entry["phi"] = phi_p
            entry["sigma"] = sigma_p
            entry["last_week"] = week

    def n_players(self):
        return len(self._players)


# ---------------------------------------------------------------------------
# History loading + replay
# ---------------------------------------------------------------------------

_MATCH_COLS = (
    "tourney_id, match_num, tourney_date, tourney_name, surface, round, "
    "tourney_level, winner_id, loser_id, "
    "w_sv_gms, w_bp_faced, w_bp_saved, l_sv_gms, l_bp_faced, l_bp_saved, "
    "score, minutes, best_of"
)


def load_history(conn):
    """(matches, dob, tour_mean_minutes) from a wta DB conn.

    matches: list of dicts in walk order (tourney_date, tourney_id,
    match_num), tourney_date as datetime.date. dob: player_id ->
    date/None. tour_mean_minutes: mean recorded minutes over
    train-period matches (2001-2022), exactly as
    logreg.tour_mean_minutes.
    """
    cur = conn.cursor()
    cur.execute(
        f"SELECT {_MATCH_COLS} FROM wta_matches "
        "WHERE winner_id IS NOT NULL AND loser_id IS NOT NULL "
        "ORDER BY tourney_date, tourney_id, match_num"
    )
    cols = [d[0] for d in cur.description]
    matches = []
    for row in cur.fetchall():
        m = dict(zip(cols, row))
        m["tourney_date"] = _dt.date.fromisoformat(str(m["tourney_date"]))
        matches.append(m)
    dob = {}
    for pid, d in cur.execute("SELECT player_id, dob FROM wta_players"):
        dob[pid] = _dt.date.fromisoformat(str(d)) if d else None
    vals = [m["minutes"] for m in matches
            if 2001 <= m["tourney_date"].year <= 2022
            and m["minutes"] is not None and m["minutes"] > 0]
    tour_mean_min = sum(vals) / len(vals) if vals else 100.0
    return matches, dob, tour_mean_min


class WtaTwentyColState:
    """Walk-forward state for the 20 adopted columns.

    `dob` is a read-only lookup loaded by load_history; `weekly`
    is a WeeklyRankings. `walk(matches, on_scored=None)` replays
    every match in order; before each update, if the match is a
    scored match (year >= 2001, main-tour non-team after the WTA
    level mapping), on_scored(match, state) is called with the
    pre-match state -- the same hook build_rows uses to read
    features. After a full walk, the state is "as of now" and
    `probability` scores upcoming matches.

    Glicko weeks are flushed inline in the walk, exactly as
    glicko.compute_glicko_features does: when the walk reaches a
    match in a new ISO week, the previous week's bucket is applied
    first; RDs for the match are then read from the pre-week state.
    Walkovers and matches with no games played are not Glicko
    games (they still get RD features from the current state).
    The final week's bucket is left pending after the walk;
    features() flushes only weeks strictly before the match date,
    so a live match in the same week as the last DB matches uses
    the same pre-week RDs the reference would.
    """

    def __init__(self, dob, tour_mean_minutes, weekly):
        self.dob = dob
        self.tour_mean_minutes = tour_mean_minutes
        self.weekly = weekly
        self.elo = EloState()
        self.fatigue = FatigueState(tour_mean_minutes=tour_mean_minutes)
        # D6: parallel approx-dated fatigue state for the layoff
        # offset arm (layoff_offset.py). It feeds NO locked feature
        # -- it exists only so the arm can read layoff days measured
        # exactly as D1 measures them (approx match dates), instead
        # of the tourney-date-keyed `fatigue` state above, which
        # would understate a layoff by the round offset (0-6 days).
        self.fatigue_layoff = FatigueState(
            tour_mean_minutes=tour_mean_minutes)
        self.welo = WEloState()
        self.h2h = H2HState()
        self.event = EventState()
        self.retire = RetirementState()
        self.serveelo = ServeEloState()
        self.glicko = GlickoState()
        self._glicko_week = None
        self._glicko_bucket = []

    def layoff_days(self, a_id, b_id, approx_date):
        """(days_A, days_B) since each player's last played match,
        D1's measure (approx-dated state; None = no history).
        Read-only; the arm never writes state."""
        return (self.fatigue_layoff._rest_days(a_id, approx_date),
                self.fatigue_layoff._rest_days(b_id, approx_date))

    def _flush_glicko_bucket(self):
        """Apply the pending week's games (glicko end_of_week)."""
        bucket = self._glicko_bucket
        if not bucket:
            return
        games_by_player = {}
        for m, _wg, _lg, _ret in bucket:
            w_id, l_id = m["winner_id"], m["loser_id"]
            games_by_player.setdefault(w_id, []).append((l_id, 1))
            games_by_player.setdefault(l_id, []).append((w_id, 0))
        self.glicko.end_of_week(bucket[0][0]["tourney_date"],
                                games_by_player)
        self._glicko_bucket = []

    def _flush_glicko_before(self, date):
        """Flush the pending Glicko bucket if its week is strictly
        before the week of `date`. A bucket for the same week is
        simultaneous with the match and must NOT be flushed."""
        if self._glicko_week is None:
            return
        if self._glicko_week < GlickoState._week_of(date):
            self._flush_glicko_bucket()
            self._glicko_week = GlickoState._week_of(date)

    def features(self, a_id, b_id, surface, date,
                 tourney_id=None, weekly_date=None):
        """The 20 adopted columns as raw (unstandardised) A-minus-B
        diffs, in ADOPTED_COLUMNS order. A is the caller-supplied
        first player (for the locked test A is the lower player id;
        for live scoring A is player_a as named -- callers MUST use
        the lower-id orientation, see module docstring).

        `date` is the match date used for fatigue / retirement /
        age (tourney_date in the reference walk, the actual match
        date live). `weekly_date` is the date the weekly rankings
        are read against (approx_match_date in the reference walk);
        it defaults to `date`. `tourney_id` feeds event_games_diff
        (0.0 when unknown, e.g. live).
        """
        date = date if isinstance(date, _dt.date) else _dt.date.fromisoformat(str(date))
        if weekly_date is None:
            weekly_date = date
        elif not isinstance(weekly_date, _dt.date):
            weekly_date = _dt.date.fromisoformat(str(weekly_date))
        self._flush_glicko_before(date)
        p_cal_a, p_blended_a, blended_a, blended_b = self.elo.predict(
            a_id, b_id, surface)
        elo_diff = blended_a - blended_b
        rest_d, g7_d, g14_d, pmin_d = self.fatigue.diffs(a_id, b_id, date)
        welo_d = self.welo.diff(a_id, b_id, surface)
        rd_a = self.glicko.rd(a_id, date)
        rd_b = self.glicko.rd(b_id, date)
        rd_d = rd_a - rd_b
        mean_rd = 0.5 * (rd_a + rd_b)
        elo_x_rd = elo_diff / (1.0 + mean_rd / 350.0)
        age_a = age_years(self.dob.get(a_id), date)
        age_b = age_years(self.dob.get(b_id), date)
        age_d = 0.0 if age_a is None or age_b is None else age_a - age_b
        close = 1.0 - abs(2.0 * p_blended_a - 1.0)
        h_k3 = self.h2h.diffs(a_id, b_id)[0]
        wlr_d, wlp_d = self.weekly.weekly_rank_diff(
            a_id, b_id, weekly_date)
        ret_s_d, ret_o_d = self.retire.diffs(a_id, b_id, date)
        serve_elo_d, ret_elo_d, _both_hist = self.serveelo.diffs(a_id, b_id)
        ev_d = self.event.diff(a_id, b_id, tourney_id)
        elo_x_highrd = elo_high_rd_interaction(
            elo_diff, rd_a, rd_b, RD_THRESHOLD)
        return [
            elo_diff, rest_d, g7_d, g14_d, pmin_d, welo_d, rd_d,
            elo_x_rd, age_d, age_d * close, age_d * g7_d, h_k3,
            wlr_d, wlp_d, ret_s_d, ret_o_d,
            serve_elo_d, ret_elo_d, ev_d, elo_x_highrd,
        ]

    def probability(self, a_id, b_id, surface, date,
                    tourney_id=None, weekly_date=None):
        """P(A beats B) from the frozen 20-col model (no intercept).

        Orientation: the caller supplies the A/B order, exactly as
        build_rows does -- and build_rows ALWAYS uses A = the lower
        player id. One of the 20 columns is EVEN under a swap
        (age_x_load7 = age_diff * games7_diff: both factors negate,
        so the product does not), so this model is NOT symmetric.
        The locked test is defined only in the lower-id orientation,
        so live callers MUST use that orientation
        (local_scorer.get_locked_probability does) and map the
        result back to the named sides.
        """
        x = self.features(a_id, b_id, surface, date,
                          tourney_id, weekly_date)
        z = sum(c * (v - m) / s for c, v, m, s in
                zip(COEF, x, SCALER_MEAN, SCALER_SCALE))
        return _sigmoid(z)

    def probability_with_features(self, a_id, b_id, surface, date,
                                  tourney_id=None, weekly_date=None):
        """(p_a, features dict) -- same as probability, plus the raw
        20 features keyed by column name (for debugging / later arms)."""
        x = self.features(a_id, b_id, surface, date,
                          tourney_id, weekly_date)
        z = sum(c * (v - m) / s for c, v, m, s in
                zip(COEF, x, SCALER_MEAN, SCALER_SCALE))
        return _sigmoid(z), dict(zip(ADOPTED_COLUMNS, x))

    def update(self, m):
        """Apply one match result. Call only AFTER features were read."""
        date = m["tourney_date"]
        w_id, l_id = m["winner_id"], m["loser_id"]
        w_games, l_games, _sets, retired, walkover = parse_score(m.get("score"))
        total_games = w_games + l_games
        surface = m["surface"]
        self.elo.update(w_id, l_id, surface)
        self.fatigue.update(w_id, l_id, date, total_games, m.get("minutes"))
        # D6: feed the parallel approx-dated state the SAME match
        # (last_date keyed by the reconstructed played date, exactly
        # as D1's fatigue_approx in the row builders).
        self.fatigue_layoff.update(
            w_id, l_id, date, total_games, m.get("minutes"),
            match_date=approx_match_date(date, m.get("round")))
        self.welo.update(w_id, l_id, surface, w_games, total_games,
                         retired=retired, walkover=walkover)
        self.h2h.update(w_id, l_id)
        self.event.update(w_id, l_id, m["tourney_id"], total_games)
        self.retire.update(w_id, l_id, date, retired)
        self.serveelo.update(
            w_id, l_id,
            m["w_sv_gms"], m["w_bp_faced"], m["w_bp_saved"],
            m["l_sv_gms"], m["l_bp_faced"], m["l_bp_saved"],
        )
        if walkover or total_games == 0:
            # No games played: not a Glicko game, but the match
            # still got RD features from the current pre-week state.
            return
        self._glicko_bucket.append((m, w_games, l_games, retired))

    def walk(self, matches, on_scored=None):
        """Replay every match in order. on_scored(match, state) is
        called with the pre-match state for each scored match
        (year >= 2001, main-tour non-team after the WTA level
        mapping). Glicko weeks flush on week change, before the
        first match of the new week is scored."""
        for m in matches:
            week = GlickoState._week_of(m["tourney_date"])
            if self._glicko_week is None:
                self._glicko_week = week
            if week != self._glicko_week:
                self._flush_glicko_bucket()
                self._glicko_week = week
            if on_scored is not None and m["tourney_date"].year >= 2001 \
                    and _is_scored(m):
                on_scored(m, self)
            self.update(m)


def build_state(conn, weekly=None, data_dir=None):
    """Replay the whole wta DB once; returns a WtaTwentyColState as
    of now (the DB holds completed matches only).

    weekly is a WeeklyRankings; when None it is loaded from
    _default_weekly_glob (FileNotFoundError when no CSV matches --
    see module docstring). data_dir is passed through to the glob
    resolution (nd layout candidate). The final Glicko week bucket
    is left pending by design (see class docstring); features()
    flushes it when a later week's match is scored.
    """
    if weekly is None:
        weekly = WeeklyRankings.from_csv_glob(
            _default_weekly_glob(data_dir))
    matches, dob, tour_mean_min = load_history(conn)
    state = WtaTwentyColState(dob, tour_mean_min, weekly)
    state.walk(matches)
    state.n_matches_replayed = len(matches)
    state.weekly_coverage = weekly.coverage()
    return state
