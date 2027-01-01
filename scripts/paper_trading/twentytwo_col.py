"""ATP 22-column logreg scorer (TSA Phase D, D3e). Stdlib only.

Frozen model: scripts/backtest/outputs/logreg_round4_atp_d1d2_z10_homeglicko.json
'final' (22 adopted columns, C=0.01, l1_ratio=0.0, NO intercept) -- the
locked ATP model for 2027 (single-feature 10% / whole-package 20% rule,
Au Dec 30 2026). The fitted coefficients apply to TRAIN-standardised
features (train 2001-2022 mean/std, frozen below as SCALER_MEAN /
SCALER_SCALE; recovered from the selection rows pickle
atp_rows_round4_atp_d1d2_z10_homeglicko.pkl -- the model JSON carries
no scaler); the live probability is sigmoid(sum(coef * standardised_x)).

This supersedes twenty_col.py (the frozen 20-col logreg_round4.json
model, C0). The 22-col drops the year-end ranking diffs
(logrank_diff, logpoints_diff) and adds event_games_diff,
weekly_logrank_diff, weekly_logpoints_diff and home_x_elo.

Feature computation is a verbatim stdlib port of
scripts/backtest/run_logreg_round4_atp_d1d2_z10.py build_rows_d1d2
(plus the home patch in run_z10_homeglicko_select._patch_homeglicko)
for the 22 adopted columns only. Shared state classes
(Elo/Serve/RecentServe/Fatigue/Clutch/WinRate, score parsing, age)
are imported from twenty_col.py -- they are tour-neutral and were
verified there; the states new to this model (EventState,
WeeklyRankings, home) are defined here. States that feed no adopted
column (PointServe, Form/momentum, Retirement) are not replayed:
they cannot change any of the 22 features. Every other state is
replayed in the same walk order (tourney_date, tourney_id,
match_num) with features read BEFORE the update, so there is no
leakage by construction.

Weekly rankings (D2) come from the Sackmann ranking CSVs -- the same
files the backtest reads -- NOT from the DB (the DB has no weekly
rankings table). build_state resolves them via _default_weekly_glob:
$TSA_WEEKLY_ATP_GLOB, then the tsa-vm data tree
(<repo>/../data/tennis_atp/atp_rankings_*.csv), then
<data_dir>/tennis_atp/atp_rankings_*.csv. If no file matches, the
build FAILS LOUDLY (FileNotFoundError): the weekly diffs are
load-bearing for the locked model, and silently scoring them as 0.0
would change predictions without any signal. NOTE (Dec 30 2026):
the CSVs on this machine end 2026-06-08, so weekly diffs for later
matches use the latest ranking strictly before the match date --
up to ~7 months stale by Jan 2027. The locked test used the same
files, so verification reproduces; live 2027 scoring needs a
Sackmann rankings refresh for the weekly features to be current.

Home (home_x_elo = home_diff * elo_diff): home_diff is the A-minus-B
home flag from player IOC (atp_players.ioc) vs the tournament
country (features.tournament_country -- static map + year tables,
copied here verbatim). Unknown country -> 0.

ORIENTATION (same finding as twenty_col.py, 2026-12-30): build_rows
always scores with A = the LOWER player id, and two adopted columns
(age_x_hold_diff, age_x_load7) are products of two diffs, hence EVEN
under a swap -- so the model is not symmetric. The locked test is
defined only in the lower-id orientation, so live scoring MUST
canonicalise to it (local_scorer.get_locked_probability does) and
map back to the named sides.

LIVE APPROXIMATIONS (snapshot.py has no round and no tourney_id):
- weekly_date: the reference reads weekly rankings against
  approx_match_date (tourney start + round offset). Live, the
  snapshot passes the actual match date (start_time), which is what
  the approximation estimates -- weekly lookups use it directly.
- event_games_diff: 0.0 live (no tourney_id for the upcoming match);
  the walk/verification path passes the real tourney_id.
- fatigue / age / recent-serve use the match date live, where the
  reference uses tourney_date (same convention as the 20-col arm).

Verification: /tmp/verify_locked.py replays the same walk, scores
every locked-test row (2025-2026, main-tour non-team, n=5,187) and
compares Brier/D/z and per-match probabilities against the
reference rebuilt from build_rows_d1d2 + _patch_homeglicko.
Locked-test target (locked_test_atp_d1d2_z10_homeglicko.json):
baseline Brier 0.2192221805410748, model Brier 0.21503961439296687,
D=-0.004182566148107971, z=-3.9541416140472196.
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
    ClutchState,
    EloState,
    FatigueState,
    RecentServeState,
    ServeState,
    WinRateState,
    age_years,
    parse_score,
)

MODEL_VERSION = (
    "22-col logreg (logreg_round4_atp_d1d2_z10_homeglicko.json final), "
    "C=0.01 l1=0.0, no intercept"
)
MODEL_SOURCE = (
    "scripts/backtest/outputs/logreg_round4_atp_d1d2_z10_homeglicko.json final"
)

ADOPTED_COLUMNS = ['elo_diff', 'rest_diff', 'games7_diff', 'games14_diff', 'prevmin_diff', 'age_diff', 'age_x_bo5', 'age_x_close', 'age_x_load7', 'hold_rec_diff', 'break_rec_diff', 'age_x_hold_diff', 'exp_diff', 'surf_exp_diff', 'tb_winpct_diff', 'decset_winpct_diff', 'comeback_diff', 'event_games_diff', 'elo_x_bo5', 'weekly_logrank_diff', 'weekly_logpoints_diff', 'home_x_elo']
COEF = [0.5002926816404571, -0.05112264501111727, -0.006450702032787751, 0.04681226779605569, -0.012499043128288397, -0.164781494176201, -0.011716736431006593, -0.001866050966984765, -0.02379172546563724, 0.13289113880907266, 0.08547218943876735, 0.030722432658702184, -0.3189313394912589, 0.5387839353214516, -0.002354010960752243, -0.060685679056038166, 0.06560013178862216, -0.028682998520871732, 0.1688496850217808, -0.11027789800267072, 0.3817914752174077, -0.014247486553249582]
SCALER_MEAN = [9.86405933620349, -0.15304139131610525, -0.027498436628526038, -0.0004563354572650295, 0.5208546171061769, 4.182486012428053, 0.7865540787016072, 2.6831776139075907, -2.7535799983404092, -0.0020926803897273645, -0.00479161033045336, 0.028158804767528866, 0.8779718935749757, 0.83382380080743, 0.0030078047547718346, 0.003608071454608881, 0.008376338541442041, -0.0949008737978941, 3.075850366422804, 0.05102553624321373, 0.05504002913409807, -7.482451409161845]
SCALER_SCALE = [189.64899181434998, 16.828931228595025, 37.636499086868746, 58.39502597879946, 53.28412733168048, 3.4316468483072677, 2.214548466180022, 2.531150937006348, 203.92984346698267, 0.09327045137919847, 0.09479398386815875, 0.3966773178780778, 1.5815388047134813, 1.5468437625221891, 0.09083292415552179, 0.12321048648562889, 0.09718148762131198, 14.234116482118893, 97.57473448774397, 1.5121156664197997, 1.1986625030111564, 93.53611381149344]


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def _is_scored(m):
    return m["tourney_level"] in {"A", "F", "G", "M"} and not _is_team_exhibition(
        m["tourney_name"])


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
        (two different rows for the same key) is DROPPED entirely:
        rank_before then falls back to the previous week's ranking.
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
    """Weekly ATP ranking CSV glob: env override, then the tsa-vm
    data tree, then <data_dir>/tennis_atp (nd layout if the CSVs
    are synced there). Returns the first glob with a match."""
    env = os.environ.get("TSA_WEEKLY_ATP_GLOB", "")
    candidates = []
    if env:
        candidates.append(env)
    repo_root = Path(__file__).resolve().parent.parent.parent
    candidates.append(str(repo_root.parent / "data" / "tennis_atp"
                          / "atp_rankings_*.csv"))
    if data_dir:
        candidates.append(str(Path(data_dir) / "tennis_atp"
                              / "atp_rankings_*.csv"))
    for pat in candidates:
        if glob.glob(pat):
            return pat
    return candidates[0]


# --- Home: tournament country (features.tournament_country) -----------------
# Verbatim copy of the ATP map + year tables in features.py.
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

OLYMPIC_CITY_COUNTRY = {
    "Paris": "FRA", "Tokyo": "JPN", "London": "GBR", "Rio": "BRA",
    "Beijing": "CHN", "Athens": "GRE", "Sydney": "AUS",
    "Atlanta": "USA", "Barcelona": "ESP", "Seoul": "KOR",
    "Los Angeles": "USA",
}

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
    """IOC country code for a tournament, or None if unverifiable."""
    name = (tourney_name or "").strip()
    if name.startswith("Davis Cup"):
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


def _home_diff(ioc, a_id, b_id, country):
    """A-minus-B home flag (-1/0/1); unknown country -> 0."""
    if country is None:
        return 0.0
    ha = 1.0 if ioc.get(a_id) == country else 0.0
    hb = 1.0 if ioc.get(b_id) == country else 0.0
    return ha - hb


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
    """(matches, dob, ioc, tour_mean_minutes) from an atp DB conn.

    matches: list of dicts in walk order (tourney_date, tourney_id,
    match_num), tourney_date as datetime.date. dob: player_id ->
    date/None. ioc: player_id -> IOC code. tour_mean_minutes: mean
    recorded minutes over train-period matches (2001-2022), exactly
    as logreg.tour_mean_minutes.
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
    ioc = {}
    for pid, d, c in cur.execute("SELECT player_id, dob, ioc FROM atp_players"):
        dob[pid] = _dt.date.fromisoformat(str(d)) if d else None
        if c:
            ioc[pid] = c
    vals = [m["minutes"] for m in matches
            if 2001 <= m["tourney_date"].year <= 2022
            and m["minutes"] is not None and m["minutes"] > 0]
    tour_mean_min = sum(vals) / len(vals) if vals else 100.0
    return matches, dob, ioc, tour_mean_min


class TwentyTwoColState:
    """Walk-forward state for the 22 adopted columns.

    `dob` and `ioc` are read-only lookups loaded by load_history;
    `weekly` is a WeeklyRankings. `walk(matches, on_scored=None)`
    replays every match in order; before each update, if the match
    is a scored match (year >= 2001, main-tour non-team),
    on_scored(match, state) is called with the pre-match state --
    the same hook build_rows uses to read features. After a full
    walk, the state is "as of now" and `probability` scores upcoming
    matches.
    """

    def __init__(self, dob, ioc, tour_mean_minutes, weekly):
        self.dob = dob
        self.ioc = ioc
        self.tour_mean_minutes = tour_mean_minutes
        self.weekly = weekly
        self.elo = EloState()
        self.serve = ServeState()
        self.recent_serve = RecentServeState()
        self.fatigue = FatigueState(tour_mean_minutes=tour_mean_minutes)
        # D6: parallel approx-dated fatigue state for the layoff
        # offset arm (layoff_offset.py). It feeds NO locked feature
        # -- it exists only so the arm can read layoff days measured
        # exactly as D1 measures them (approx match dates), instead
        # of the tourney-date-keyed `fatigue` state above, which
        # would understate a layoff by the round offset (0-6 days).
        self.fatigue_layoff = FatigueState(
            tour_mean_minutes=tour_mean_minutes)
        self.clutch = ClutchState()
        self.winrate = WinRateState()
        self.event = EventState()

    def layoff_days(self, a_id, b_id, approx_date):
        """(days_A, days_B) since each player's last played match,
        D1's measure (approx-dated state; None = no history).
        Read-only; the arm never writes state."""
        return (self.fatigue_layoff._rest_days(a_id, approx_date),
                self.fatigue_layoff._rest_days(b_id, approx_date))

    def features(self, a_id, b_id, surface, date, best_of,
                 tourney_id=None, tourney_name=None, weekly_date=None):
        """The 22 adopted columns as raw (unstandardised) A-minus-B
        diffs, in ADOPTED_COLUMNS order. A is the caller-supplied
        first player (for the locked test A is the lower player id;
        for live scoring A is player_a as named -- callers MUST use
        the lower-id orientation, see module docstring).

        `date` is the match date used for fatigue / recent-serve /
        age (tourney_date in the reference walk, the actual match
        date live). `weekly_date` is the date the weekly rankings
        are read against (approx_match_date in the reference walk);
        it defaults to `date`. `tourney_name` feeds the home
        country; `tourney_id` feeds event_games_diff (0.0 when
        unknown, e.g. live).
        """
        date = date if isinstance(date, _dt.date) else _dt.date.fromisoformat(str(date))
        if weekly_date is None:
            weekly_date = date
        elif not isinstance(weekly_date, _dt.date):
            weekly_date = _dt.date.fromisoformat(str(weekly_date))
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
        ev_d = self.event.diff(a_id, b_id, tourney_id)
        wlr_d, wlp_d = self.weekly.weekly_rank_diff(
            a_id, b_id, weekly_date)
        country = tournament_country(tourney_name, date)
        home_d = _home_diff(self.ioc, a_id, b_id, country)
        return [
            elo_diff, rest_d, g7_d, g14_d, pmin_d, age_d,
            age_d * bo5, age_d * close, age_d * g7_d,
            hold_rec_d, brk_rec_d, age_d * hold_d,
            exp_d, sexp_d, tb_d, dec_d, come_d, ev_d,
            elo_diff * bo5, wlr_d, wlp_d, home_d * elo_diff,
        ]

    def probability(self, a_id, b_id, surface, date, best_of=3,
                    tourney_id=None, tourney_name=None, weekly_date=None):
        """P(A beats B) from the frozen 22-col model (no intercept).

        Orientation: the caller supplies the A/B order, exactly as
        build_rows does -- and build_rows ALWAYS uses A = the lower
        player id. Two of the 22 columns are EVEN under a swap
        (age_x_hold_diff, age_x_load7), so this model is NOT
        symmetric: scoring the same pair in the opposite order gives
        a different number. The locked test is defined only in the
        lower-id orientation, so live callers MUST use that
        orientation (local_scorer.get_locked_probability does) and
        map the result back to the named sides.
        """
        x = self.features(a_id, b_id, surface, date, best_of,
                          tourney_id, tourney_name, weekly_date)
        z = sum(c * (v - m) / s for c, v, m, s in
                zip(COEF, x, SCALER_MEAN, SCALER_SCALE))
        return _sigmoid(z)

    def probability_with_features(self, a_id, b_id, surface, date,
                                  best_of=3, tourney_id=None,
                                  tourney_name=None, weekly_date=None):
        """(p_a, features dict) -- same as probability, plus the raw
        22 features keyed by column name (for debugging / later arms)."""
        x = self.features(a_id, b_id, surface, date, best_of,
                          tourney_id, tourney_name, weekly_date)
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
        # D6: feed the parallel approx-dated state the SAME match
        # (last_date keyed by the reconstructed played date, exactly
        # as D1's fatigue_approx in the row builders).
        self.fatigue_layoff.update(
            w_id, l_id, date, total_games, m.get("minutes"),
            match_date=approx_match_date(date, m.get("round")))
        self.clutch.update(w_id, l_id, m.get("score"), m.get("best_of"))
        self.winrate.update(w_id, l_id, surface)
        self.event.update(w_id, l_id, m["tourney_id"], total_games)

    def walk(self, matches, on_scored=None):
        """Replay every match in order. on_scored(match, state) is
        called with the pre-match state for each scored match
        (year >= 2001, main-tour non-team)."""
        for m in matches:
            if on_scored is not None and m["tourney_date"].year >= 2001 \
                    and _is_scored(m):
                on_scored(m, self)
            self.update(m)


def build_state(conn, weekly=None, data_dir=None):
    """Replay the whole atp DB once; returns a TwentyTwoColState as
    of now (the DB holds completed matches only).

    weekly is a WeeklyRankings; when None it is loaded from
    _default_weekly_glob (FileNotFoundError when no CSV matches --
    see module docstring). data_dir is passed through to the glob
    resolution (nd layout candidate).
    """
    if weekly is None:
        weekly = WeeklyRankings.from_csv_glob(
            _default_weekly_glob(data_dir))
    matches, dob, ioc, tour_mean_min = load_history(conn)
    state = TwentyTwoColState(dob, ioc, tour_mean_min, weekly)
    state.walk(matches)
    state.n_matches_replayed = len(matches)
    state.weekly_coverage = weekly.coverage()
    return state
