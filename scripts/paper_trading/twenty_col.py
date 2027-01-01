"""ATP 20-column logreg scorer (TSA Phase C, Worker 1 C0). Stdlib only.

SUPERSEDED (Phase D, D3e, 2026-12-30) by twentytwo_col.py (the locked
ATP 22-col model). Kept so rows recorded before the lock can still be
reproduced; snapshot.py no longer calls this module.

Frozen model: scripts/backtest/outputs/logreg_round4.json 'final'
(20 adopted columns, C=0.01, l1_ratio=0.0, NO intercept). The fitted
coefficients apply to TRAIN-standardised features (train 2001-2022
mean/std, frozen below as SCALER_MEAN / SCALER_SCALE); the live
probability is sigmoid(sum(coef * standardised_x)).

Feature computation is a verbatim stdlib port of
scripts/backtest/run_logreg_round4.py build_rows (plus the state
classes in scripts/backtest/features.py and elo_state.py) for the
20 adopted columns only. States that feed no adopted column
(PointServe, Form/momentum, Event, Retirement) are not replayed:
they cannot change any of the 20 features. Every other state is
replayed in the same walk order (tourney_date, tourney_id,
match_num) with features read BEFORE the update, so there is no
leakage by construction.

Live use: the DB holds completed matches only, so replaying the
whole DB once gives the state "as of now"; any number of upcoming
matches can then be scored against that state:
    state = build_state(conn)
    p_a = state.probability(a_id, b_id, surface, match_date, best_of)
`local_scorer.get_20col_probability` wraps this by player name and
caches the built state per DB file (keyed by path + mtime + size).

ORIENTATION (found 2026-12-30, verify before assuming symmetry):
build_rows always scores with A = the LOWER player id, and two
adopted columns (age_x_hold_diff, age_x_load7) are products of two
diffs, hence EVEN under a swap -- so the model is not symmetric
and p(A)+p(B) != 1 in general (Sinner/Alcaraz 2027-01-05: 0.4606
one way, 0.5641 the other). The locked test is defined only in
the lower-id orientation, so live scoring MUST canonicalise to
it (get_20col_probability does) and map back to the named sides.

Verification: /tmp/c0_verify_20col.py replays the same walk, scores
every locked-test row (2025-2026, main-tour non-team, n=5,187) and
compares Brier/D/z and per-match probabilities against the
reference computed from build_rows + the frozen coefficients
(/tmp/c0_ref_test_probs.json). Locked-test target (frozen
locked_test.json): baseline Brier 0.2192221805410748, model Brier
0.2156862885972359, D=-0.003535891943838966, z=-3.5867602647880434.

ATP ONLY. The WTA 13-col model failed its locked test (z=-0.97);
WTA stays on the frozen Elo baseline.
"""

import datetime as _dt
import math
import re
import unicodedata

MODEL_VERSION = (
    "20-col logreg (logreg_round4.json final), C=0.01 l1=0.0, no intercept"
)
MODEL_SOURCE = "scripts/backtest/outputs/logreg_round4.json final"

ADOPTED_COLUMNS = ['elo_diff', 'rest_diff', 'games7_diff', 'games14_diff', 'prevmin_diff', 'age_diff', 'age_x_bo5', 'age_x_close', 'age_x_load7', 'hold_rec_diff', 'break_rec_diff', 'age_x_hold_diff', 'exp_diff', 'surf_exp_diff', 'logrank_diff', 'logpoints_diff', 'tb_winpct_diff', 'decset_winpct_diff', 'comeback_diff', 'elo_x_bo5']
COEF = [0.6013356903905841, -0.05582706780945554, -0.010680209143573049, 0.059874822048267766, -0.016693412256875293, -0.1743295295359187, -0.011788571259081676, -0.0013081372074834408, -0.020951076910106003, 0.13038794824572786, 0.08624822522247413, 0.0262953510410451, -0.28322188676477805, 0.5024113769622823, -0.04064225515754573, 0.21168722491567743, -0.0048378900105491935, -0.06763066234069579, 0.057021724291128104, 0.16831041900721733]
SCALER_MEAN = [9.864059336203491, -0.15304139131610525, -0.027498436628526038, -0.0004563354572650295, 0.5208546171061769, 4.182486012428052, 0.7865540787016072, 2.6831776139075902, -2.753579998340409, -0.0020926803897273645, -0.004791610330453361, 0.028158804767528862, 0.8779718935749758, 0.83382380080743, 0.15912863422459436, 0.15595874872282395, 0.0030078047547718346, 0.0036080714546088805, 0.008376338541442041, 3.075850366422804]
SCALER_SCALE = [189.64899181434998, 16.828931228595025, 37.636499086868746, 58.39502597879946, 53.28412733168049, 3.4316468483072677, 2.2145484661800214, 2.531150937006348, 203.9298434669827, 0.09327045137919847, 0.09479398386815875, 0.3966773178780778, 1.5815388047134813, 1.5468437625221891, 1.5606482264514974, 1.2828457362753656, 0.09083292415552179, 0.12321048648562889, 0.09718148762131198, 97.57473448774395]

# --- locked-model constants (elo_state.py / features.py) -------------------
INITIAL_ELO = 1500.0
DEFAULT_K = 32.0
PRIOR = 100
CAL_A = 0.8
CAL_B = 0.0

TOUR_HOLD_PRIOR = {"Hard": 0.7909, "Clay": 0.7464, "Grass": 0.8251, "Carpet": 0.8141}
TOUR_HOLD_OVERALL = 0.7819
SHRINK_K_GAMES = 50

FATIGUE_REST_CAP_DAYS = 60
FATIGUE_REST_NEUTRAL_DAYS = 7

# --- D1 (Phase D): rest split (features.py, verbatim port) --------------
# Carbon measured >240d layoffs at -0.41 to -0.45 logit (z < -9),
# which the 60-day cap on rest_diff makes invisible. The split
# keeps rest_diff untouched and adds acute_rest (<=7d) +
# layoff_logdays (ln(days/60) above 60d). The D6 layoff-offset arm
# (layoff_offset.py) reads _rest_days / _layoff_logdays off a
# parallel approx-dated FatigueState; the locked features never
# use these methods.
ACUTE_REST_CAP_DAYS = 7      # acute_rest caps at 7d (short-rest/fatigue)
LAYOFF_THRESHOLD_DAYS = 60   # layoff_logdays is 0 at or below 60d ...

RECENT_SERVE_DAYS = 60
RECENT_SERVE_SHRINK_K = 20

COMEBACK_PRIOR = 0.1923
CLUTCH_TB_SHRINK_K = 10.0
CLUTCH_DECSET_SHRINK_K = 5.0
CLUTCH_COMEBACK_SHRINK_K = 5.0

WINRATE_SHRINK_K = 10

MAIN_TOUR_LEVELS = {"A", "F", "G", "M"}


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def _logit(prob):
    prob = min(max(prob, 1e-9), 1.0 - 1e-9)
    return math.log(prob / (1.0 - prob))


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


def _update_elo_pair(winner_rating, loser_rating, k=DEFAULT_K):
    expected = _win_prob(winner_rating, loser_rating)
    delta = k * (1.0 - expected)
    return winner_rating + delta, loser_rating - delta, expected


def _normalize_name(name):
    """Lowercase, strip accents, drop punctuation (names.normalize_name)."""
    if name is None:
        return ""
    text = unicodedata.normalize("NFD", str(name))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace("'", "").replace("\u2019", "").replace("`", "")
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _is_team_exhibition(tourney_name):
    """United Cup / Laver Cup / Next Gen Finals (align._is_team_exhibition)."""
    norm = _normalize_name(tourney_name)
    return ("united cup" in norm or "laver cup" in norm or "next gen" in norm
            or "nextgen" in norm)


def _is_scored(m):
    return m["tourney_level"] in MAIN_TOUR_LEVELS and not _is_team_exhibition(
        m["tourney_name"])


def parse_score(score):
    """(winner_games, loser_games, sets, retired, walkover) -- features.parse_score."""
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


def parse_clutch(score):
    """(tb_won_by_winner, tb_played, set_winners) -- features.parse_clutch."""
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
            tb_won += 1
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


def age_years(dob, date):
    """Age in years at `date`, or None if dob is missing."""
    if dob is None:
        return None
    if isinstance(dob, str):
        dob = _dt.date.fromisoformat(dob)
    return (date - dob).days / 365.25


def _clamp_won(won, played):
    if won < 0:
        return 0
    if won > played:
        return played
    return won


class EloState:
    """Overall + per-surface Elo, K=32, surface blend prior=100,
    calibration a=0.8, b=0.0 (elo_state.EloState, defaults)."""

    def __init__(self, k=DEFAULT_K, prior=PRIOR, cal_a=CAL_A, cal_b=CAL_B):
        self.k = k
        self.prior = prior
        self.cal_a = cal_a
        self.cal_b = cal_b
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
            return overall, overall, None, 0
        surf, n = self._surface(player_id, surface)
        return _blended_elo(surf, overall, n, self.prior), overall, surf, n

    def predict(self, player_a, player_b, surface):
        """(p_calibrated, p_blended, blended_a, blended_b)."""
        blended_a, _, _, _ = self.blended(player_a, surface)
        blended_b, _, _, _ = self.blended(player_b, surface)
        p_blended = _win_prob(blended_a, blended_b)
        p_cal = _sigmoid(self.cal_a * _logit(p_blended) + self.cal_b)
        return p_cal, p_blended, blended_a, blended_b

    def update(self, winner_id, loser_id, surface):
        w_over = self._overall(winner_id)
        l_over = self._overall(loser_id)
        w_new, l_new, _ = _update_elo_pair(w_over, l_over, k=self.k)
        self.overall[winner_id] = w_new
        self.overall[loser_id] = l_new
        if surface is None:
            return
        w_key = (winner_id, surface)
        l_key = (loser_id, surface)
        w_surf = self.surface_rating.get(w_key, INITIAL_ELO)
        l_surf = self.surface_rating.get(l_key, INITIAL_ELO)
        w_s_new, l_s_new, _ = _update_elo_pair(w_surf, l_surf, k=self.k)
        self.surface_rating[w_key] = w_s_new
        self.surface_rating[l_key] = l_s_new
        self.surface_n[w_key] = self.surface_n.get(w_key, 0) + 1
        self.surface_n[l_key] = self.surface_n.get(l_key, 0) + 1


class ServeState:
    """Career hold/break rates, shrunk K=50 (features.ServeState)."""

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
            entry = self._entry(pid)
            self._add(entry["overall"], svc_won, svc_played, ret_won, ret_played)
            if surface is not None:
                surf = entry["by_surface"].setdefault(surface, [0, 0, 0, 0])
                self._add(surf, svc_won, svc_played, ret_won, ret_played)

    def _shrunk(self, won, played, prior):
        return (won + self.shrink_k * prior) / (played + self.shrink_k)

    def _overall_rates(self, player_id):
        entry = self._players.get(player_id)
        if entry is None:
            return TOUR_HOLD_OVERALL, 1.0 - TOUR_HOLD_OVERALL
        svc_won, svc_played, ret_won, ret_played = entry["overall"]
        hold = self._shrunk(svc_won, svc_played, TOUR_HOLD_OVERALL)
        brk = self._shrunk(ret_won, ret_played, 1.0 - TOUR_HOLD_OVERALL)
        return hold, brk

    def rates(self, player_id, surface):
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
        ha, ba = self.rates(player_a, surface)
        hb, bb = self.rates(player_b, surface)
        return ha - hb, ba - bb


class RecentServeState:
    """Hold/break over the last 60 days only (features.RecentServeState)."""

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
        ha, ba = self.rates(player_a, surface, date)
        hb, bb = self.rates(player_b, surface, date)
        return ha - hb, ba - bb


class FatigueState:
    """Rest / recent load / previous-match minutes (features.FatigueState)."""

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
        -> 0.0."""
        days = self._rest_days(player_id, date)
        if days is None or days <= LAYOFF_THRESHOLD_DAYS:
            return 0.0
        return math.log(days / LAYOFF_THRESHOLD_DAYS)

    def diffs_split(self, player_a, player_b, date):
        """(acute_rest, layoff_logdays) A-minus-B diffs. D1."""
        return (
            self._acute_rest(player_a, date) - self._acute_rest(player_b, date),
            self._layoff_logdays(player_a, date)
            - self._layoff_logdays(player_b, date),
        )

    def _rest(self, player_id, date):
        entry = self._players.get(player_id)
        if entry is None or entry["last_date"] is None:
            return float(FATIGUE_REST_NEUTRAL_DAYS)
        days = (date - entry["last_date"]).days
        return float(min(max(days, 0), FATIGUE_REST_CAP_DAYS))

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
        return (
            self._rest(player_a, date) - self._rest(player_b, date),
            self._games_in(player_a, date, 7) - self._games_in(player_b, date, 7),
            self._games_in(player_a, date, 14) - self._games_in(player_b, date, 14),
            self._prev_minutes(player_a) - self._prev_minutes(player_b),
        )


class ClutchState:
    """Tiebreak / deciding-set / comeback records (features.ClutchState)."""

    def __init__(self):
        self._players = {}

    def _entry(self, player_id):
        return self._players.setdefault(player_id, {
            "tb": [0, 0], "dec": [0, 0], "come": [0, 0]})

    def update(self, winner_id, loser_id, score, best_of):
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
            w_entry["come"][0] += 1
            w_entry["come"][1] += 1
        else:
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


class WinRateState:
    """Career / surface win% and log match counts (features.WinRateState)."""

    def __init__(self, shrink_k=WINRATE_SHRINK_K):
        self.shrink_k = shrink_k
        self._players = {}

    def _entry(self, player_id):
        return self._players.setdefault(
            player_id, {"overall": [0, 0], "by_surface": {}})

    def update(self, winner_id, loser_id, surface):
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
            return 0.0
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
# History loading + replay
# ---------------------------------------------------------------------------

_MATCH_COLS = (
    "tourney_id, match_num, tourney_date, tourney_name, surface, "
    "tourney_level, winner_id, loser_id, "
    "w_sv_gms, w_bp_faced, w_bp_saved, l_sv_gms, l_bp_faced, l_bp_saved, "
    "score, minutes, best_of"
)


def load_history(conn):
    """(matches, dob, rankings, tour_mean_minutes) from an atp DB conn.

    matches: list of dicts in walk order (tourney_date, tourney_id,
    match_num), tourney_date as datetime.date. dob: player_id ->
    date/None. rankings: (player_id, year) -> (ranking, points).
    tour_mean_minutes: mean recorded minutes over train-period
    matches (2001-2022), exactly as logreg.tour_mean_minutes.
    """
    cur = conn.cursor()
    cur.execute(
        f"SELECT {_MATCH_COLS} FROM atp_matches "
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
    for pid, d in cur.execute("SELECT player_id, dob FROM atp_players"):
        dob[pid] = _dt.date.fromisoformat(str(d)) if d else None
    rankings = {(pid, y): (r, p) for pid, y, r, p in cur.execute(
        "SELECT player_id, year, ranking, points FROM atp_year_end_rankings")}
    vals = [m["minutes"] for m in matches
            if 2001 <= m["tourney_date"].year <= 2022
            and m["minutes"] is not None and m["minutes"] > 0]
    tour_mean_min = sum(vals) / len(vals) if vals else 100.0
    return matches, dob, rankings, tour_mean_min


def _rank_feats(rankings, a_id, b_id, year):
    """(logrank_diff, logpoints_diff) from the previous year's
    year-end ranking (run_logreg_round4._rank_feats)."""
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


class TwentyColState:
    """Walk-forward state for the 20 adopted columns.

    `dob` and `rankings` are read-only lookups loaded by
    load_history. `walk(matches, on_scored=None)` replays every
    match in order; before each update, if the match is a scored
    match (year >= 2001, main-tour non-team), on_scored(match,
    state) is called with the pre-match state -- the same hook
    build_rows uses to read features. After a full walk, the state
    is "as of now" and `probability` scores upcoming matches.
    """

    def __init__(self, dob, rankings, tour_mean_minutes):
        self.dob = dob
        self.rankings = rankings
        self.tour_mean_minutes = tour_mean_minutes
        self.elo = EloState()
        self.serve = ServeState()
        self.recent_serve = RecentServeState()
        self.fatigue = FatigueState(tour_mean_minutes=tour_mean_minutes)
        self.clutch = ClutchState()
        self.winrate = WinRateState()

    def features(self, a_id, b_id, surface, date, best_of):
        """The 20 adopted columns as raw (unstandardised) A-minus-B
        diffs, in ADOPTED_COLUMNS order. A is the caller-supplied
        first player (for the locked test A is the lower player id;
        for live scoring A is player_a as named)."""
        date = date if isinstance(date, _dt.date) else _dt.date.fromisoformat(str(date))
        year = date.year
        p_cal_a, p_blended_a, blended_a, blended_b = self.elo.predict(
            a_id, b_id, surface)
        elo_diff = blended_a - blended_b
        hold_d, _brk_d = self.serve.diffs(a_id, b_id, surface)
        hold_rec_d, brk_rec_d = self.recent_serve.diffs(
            a_id, b_id, surface, date)
        rest_d, g7_d, g14_d, pmin_d = self.fatigue.diffs(a_id, b_id, date)
        age_a = age_years(self.dob.get(a_id), date)
        age_b = age_years(self.dob.get(b_id), date)
        age_d = 0.0 if age_a is None or age_b is None else age_a - age_b
        bo5 = 1.0 if best_of == 5 else 0.0
        close = 1.0 - abs(2.0 * p_blended_a - 1.0)
        tb_d, dec_d, come_d = self.clutch.diffs(a_id, b_id)
        _wp_d, _swp_d, exp_d, sexp_d = self.winrate.diffs(a_id, b_id, surface)
        logrank_d, logpoints_d = _rank_feats(self.rankings, a_id, b_id, year)
        return [
            elo_diff, rest_d, g7_d, g14_d, pmin_d, age_d,
            age_d * bo5, age_d * close, age_d * g7_d,
            hold_rec_d, brk_rec_d, age_d * hold_d,
            exp_d, sexp_d, logrank_d, logpoints_d,
            tb_d, dec_d, come_d, elo_diff * bo5,
        ]

    def probability(self, a_id, b_id, surface, date, best_of=3):
        """P(A beats B) from the frozen 20-col model (no intercept).

        Orientation: the caller supplies the A/B order, exactly as
        build_rows does -- and build_rows ALWAYS uses A = the lower
        player id. Two of the 20 columns are EVEN under a swap
        (age_x_hold_diff = age_diff * hold_diff and age_x_load7 =
        age_diff * games7_diff: both factors negate, so the product
        does not), so this model is NOT symmetric: scoring the same
        pair in the opposite order gives a different number, and
        p(A)+p(B) != 1 in general. The locked test is defined only
        in the lower-id orientation, so live callers MUST use that
        orientation (local_scorer.get_20col_probability does) and
        map the result back to the named sides.
        """
        x = self.features(a_id, b_id, surface, date, best_of)
        z = sum(c * (v - m) / s for c, v, m, s in
                zip(COEF, x, SCALER_MEAN, SCALER_SCALE))
        return _sigmoid(z)

    def probability_with_features(self, a_id, b_id, surface, date, best_of=3):
        """(p_a, features dict) -- same as probability, plus the raw
        20 features keyed by column name (for debugging / later arms)."""
        x = self.features(a_id, b_id, surface, date, best_of)
        z = sum(c * (v - m) / s for c, v, m, s in
                zip(COEF, x, SCALER_MEAN, SCALER_SCALE))
        return _sigmoid(z), dict(zip(ADOPTED_COLUMNS, x))

    def update(self, m):
        """Apply one match result. Call only AFTER features were read."""
        date = m["tourney_date"]
        w_id, l_id = m["winner_id"], m["loser_id"]
        w_games, l_games, _sets, _retired, _walkover = parse_score(m.get("score"))
        total_games = w_games + l_games
        surface = m["surface"]
        self.elo.update(w_id, l_id, surface)
        self.serve.update(
            w_id, l_id, surface,
            m["w_sv_gms"], m["w_bp_faced"], m["w_bp_saved"],
            m["l_sv_gms"], m["l_bp_faced"], m["l_bp_saved"],
        )
        self.recent_serve.update(
            w_id, l_id, surface, date,
            m["w_sv_gms"], m["w_bp_faced"], m["w_bp_saved"],
            m["l_sv_gms"], m["l_bp_faced"], m["l_bp_saved"],
        )
        self.fatigue.update(w_id, l_id, date, total_games, m.get("minutes"))
        self.clutch.update(w_id, l_id, m.get("score"), m.get("best_of"))
        self.winrate.update(w_id, l_id, surface)

    def walk(self, matches, on_scored=None):
        """Replay every match in order. on_scored(match, state) is
        called with the pre-match state for each scored match
        (year >= 2001, main-tour non-team)."""
        for m in matches:
            if on_scored is not None and m["tourney_date"].year >= 2001 \
                    and _is_scored(m):
                on_scored(m, self)
            self.update(m)


def build_state(conn):
    """Replay the whole atp DB once; returns a TwentyColState as of
    now (the DB holds completed matches only)."""
    matches, dob, rankings, tour_mean_min = load_history(conn)
    state = TwentyColState(dob, rankings, tour_mean_min)
    state.walk(matches)
    state.n_matches_replayed = len(matches)
    return state
