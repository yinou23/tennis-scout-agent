"""ATP 22-column logreg scorer, QUAL-MERGED Elo variant (TSA Phase D).

Adopted Dec 31 2026 ~11:03 EST (Au): the qual-merged refit of the
locked 22-col model. Source: scripts/backtest/outputs/
qualmerge_locked_test_atp.json 'refit' (coef_primary) and the train
scaler recovered from atp_rows_qualmerge_atp.pkl train rows
(Standardizer: population mean/std, the same definition as
logreg.Standardizer). Same 22 columns, C=0.01, l1=0.0, no
intercept. Test Brier 0.214474 (locked 0.215040); head-to-head vs
locked D=-0.000565, z=-1.77 (passes the 20% adoption line z <= -0.84).

This module is the SAME interface shape as twentytwo_col.py, so
local_scorer.py can call it the same way Phase 2 will wire it:
build_state(conn, weekly=None, data_dir=None, qual_glob=None)
-> QualMergeTwentyTwoColState, with .features(...) /
.probability(...) / .probability_with_features(...) / .walk(...).
The frozen path is UNTOUCHED: twentytwo_col.build_state /
TwentyTwoColState still return the frozen model (COEF/SCALER from
logreg_round4_atp_d1d2_z10_homeglicko.json). Do not edit this
module's QUALMERGE_* / D4COMBO_* constants without a new locked test.

D4 COMBO (23-col), adopted Dec 31 2026 ~11:57 EST (Au): the
qual-merged 22-col refit PLUS chall_elo_diff as the 23rd column.
Source: scripts/backtest/outputs/d4combo_locked_test_atp.json
'refit' (coef_candidate) and the train scaler -- the first 22
scaler entries are the qual-merged scaler (identical: same train
rows, same Standardizer), the 23rd is the chall_elo_diff train
mean/std recovered from atp_rows_qualmerge_atp.pkl train rows
(population mean/std, same definition as logreg.Standardizer;
train rows are untouched by the Dec 31 16:08 VB refresh drift,
which moved only 351 test rows, all 2026). C=0.01, l1=0.0, no
intercept. Test Brier 0.214389 (qual-merged base 0.214474; frozen
locked 0.215040); head-to-head vs qual-merged base D=-0.000085,
z=-0.51. Validation 2023-2024 Brier 0.210105 (base 0.210610,
z=-3.28). chall_elo_diff coef 0.07402182690881863; elo_diff coef
0.5301944434937558.

Walk wiring -- verbatim port of
scripts/backtest/run_qualmerge_elo_atp.py build_rows_qualmerge:
- Main EloState fed on main-draw matches AND tour-qual matches
  (level A/G/M, rounds Q1-Q5 via _is_qual_round; in the data only
  Q1-Q3 occur). K=32, prior 100, calibration a=0.8, b=0.0;
  EloState.update called unconditionally (walkovers included).
- Tour-qual pointer advances BEFORE features are read: every
  tour-qual match whose tour_qual_sort_key is strictly less than
  the current main match's main_match_sort_key feeds first.
  tour_qual_sort_key = (date, tourney_id, 0, round_order,
  match_num); main_match_sort_key = (date, tourney_id, 1,
  match_num). The 0 sorts qual rounds Q1 -> Q2 -> Q3 before any
  main-draw match of the same tournament week; round order (not
  match_num) because the 2000-2006 Slam qual files number rounds
  backwards (e.g. 2000 US Open Q1 = match_num 237-300, Q3 =
  189-204).
- ChallEloState REDEFINED: fed ONLY on Challenger + ITF rows (the
  chall feed, which excludes tour qual by construction). Tour qual
  never touches it. chall_elo_diff IS the adopted 23rd column of
  the D4-combo model (Dec 31 2026); see QualMergeTwentyTwoColState
  .features / D4COMBO_* constants below.
- No other walk-forward state ever sees a qual match.
- Dedup: (tourney_id, winner_id, loser_id, round) exact
  duplicates dropped, first occurrence in chall_qual_sort_key
  order kept (105 rows: 92 VB/Sackmann-2026 overlap + 13
  within-file). Feeding them would double-count those matches.
"""

import csv
import datetime as _dt
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from twenty_col import EloState, parse_score  # noqa: E402
from twentytwo_col import (  # noqa: E402
    ADOPTED_COLUMNS,
    TwentyTwoColState,
    WeeklyRankings,
    _default_weekly_glob,
    _is_scored,
    _sigmoid,
    approx_match_date,
    load_history,
)

MODEL_VERSION = (
    "23-col logreg, D4-COMBO refit "
    "(d4combo_locked_test_atp.json refit: qual-merged 22-col + "
    "chall_elo_diff), C=0.01 l1=0.0, no intercept"
)
MODEL_SOURCE = (
    "scripts/backtest/outputs/d4combo_locked_test_atp.json refit"
    " (coef_candidate) + train scaler (qual-merged scaler + "
    "chall_elo_diff train mean/std from "
    "atp_rows_qualmerge_atp.pkl train rows)"
)

ADOPTED_COLUMNS_QM = list(ADOPTED_COLUMNS)
QUALMERGE_COEF = [0.5315670092002281, -0.04951952857457441, -0.0034059167199719945, 0.04521543939133652, -0.014180334403181423, -0.15222205440022332, -0.00796228554268942, -0.007691107892267863, -0.025783432691874605, 0.13110445751738461, 0.08343117502639681, 0.0331128310638102, -0.32651412474704267, 0.5353190411765614, 0.0036364196175293134, -0.04773231976168831, 0.07112296374549468, -0.030079953391958424, 0.1692371161535394, -0.09645898644816289, 0.33718578447969594, -0.017314626567266015]
QUALMERGE_SCALER_MEAN = [7.32310895738315, -0.15304139131610525, -0.027498436628526038, -0.0004563354572650295, 0.5208546171061769, 4.182486012428053, 0.7865540787016072, 2.6905844055184485, -2.7535799983404092, -0.0020926803897273645, -0.00479161033045336, 0.028158804767528866, 0.8779718935749757, 0.83382380080743, 0.0030078047547718346, 0.003608071454608881, 0.008376338541442041, -0.0949008737978941, 2.4137209378881304, 0.05102553624321373, 0.05504002913409807, -8.845363215817294]
QUALMERGE_SCALER_SCALE = [186.35151489641794, 16.828931228595025, 37.636499086868746, 58.39502597879946, 53.28412733168048, 3.4316468483072677, 2.214548466180022, 2.5142004392061255, 203.92984346698267, 0.09327045137919847, 0.09479398386815875, 0.3966773178780778, 1.5815388047134813, 1.5468437625221891, 0.09083292415552179, 0.12321048648562889, 0.09718148762131198, 14.234116482118893, 94.6672568493712, 1.5121156664197997, 1.1986625030111564, 94.21451065319035]

# --- D4-combo 23-col (adopted Dec 31 2026 ~11:57 EST) ----------------------
# 23rd column chall_elo_diff appended to the qual-merged 22.
# Coef: d4combo_locked_test_atp.json 'refit' coef_candidate.
# Scaler: first 22 entries are the qual-merged train scaler above
# (identical -- same train rows, same Standardizer fit); the 23rd
# entry is the chall_elo_diff train mean/std recovered from
# atp_rows_qualmerge_atp.pkl train rows (population mean/std;
# numpy reproduces the embedded 22-col scaler bit-for-bit, so the
# 23rd entry is the exact scaler the d4combo refit used).
ADOPTED_COLUMNS_QM23 = ADOPTED_COLUMNS_QM + ["chall_elo_diff"]
D4COMBO_COEF = [0.5301944434937558, -0.04459106466117301, -0.002253580474366013, 0.04282729107210635, -0.014324499226482592, -0.15249904369182388, -0.007635896720774696, -0.006538011068353493, -0.027390878009978435, 0.13447223993580504, 0.08180603743705867, 0.037233994054653184, -0.3425731367295458, 0.5324976504224502, 0.011557165320475182, -0.040455679671886895, 0.07575624662077424, -0.03191754076490864, 0.17165196131517596, -0.07497247052588005, 0.2964859361739037, -0.014934438237900683, 0.07402182690881863]
D4COMBO_SCALER_MEAN = QUALMERGE_SCALER_MEAN + [10.465157009776748]
D4COMBO_SCALER_SCALE = QUALMERGE_SCALER_SCALE + [119.1795541861152]

# Reference values from the locked test (never edited by this module).
D4COMBO_TEST_BRIER = 0.21438947616103904
D4COMBO_VAL_BRIER = 0.2101054406227933
QUALMERGE_TEST_BRIER = 0.21447447404715447
QUALMERGE_VAL_BRIER = 0.2106096872051517
LOCKED_TEST_BRIER = 0.21503961439296687
SINNER_ID, ALCARAZ_ID = 206173, 207989
# Re-baselined Dec 31 2026 (Au decision ~17:36 EST): accepted the
# complete tour-qual data from the ITF backfill (full-year 2025/2026
# VB files rewrote the tour-qual feed; ATP unique 32,856 -> 33,964).
# Old values superseded (pre-backfill baselines): Sinner
# 2406.2155739214254, Alcaraz 2326.925585413894.
# Re-baselined AGAIN Dec 31 2026 ~21:26 EST (Au accepted the new
# baselines after the converter + qual-merge second-round fixes):
# Sinner 2409.810806770762 -> 2406.465540044557, Alcaraz
# 2332.3788352526467 -> 2327.385433122023. Full-precision values
# below are from the qual-merged walk on the current (fixed) feed,
# verified by an independent second walk (diff 0.0).
QUALMERGE_ELO = {"Sinner": 2406.465540044557,
                 "Alcaraz": 2327.385433122023}
FROZEN_ELO = {"Sinner": 2299.9922736960225,
              "Alcaraz": 2221.297790707171}

QUAL_END_DATE = _dt.date(2026, 12, 31)
# NOTE (second review, 2026-12-31): QUAL_END_DATE is kept ONLY as
# an explicit replay cutoff for the locked test. The live defaults
# below are end_date=None -- the old default silently dropped all
# 2027 qual/Challenger/ITF data from 2027-01-01 on.
TOUR_QUAL_LEVELS = {"A", "G", "M"}
ROUND_ORDER = {"Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3, "Q5": 4}


def _norm_tourney_id(tid):
    """Normalize a tourney_id for cross-source comparison: strip
    leading zeros from a numeric event number ('2026-0540' ->
    '2026-540'); non-numeric ids pass through unchanged. Same
    function as wta_twenty_col_qm._norm_tourney_id (second
    review, Sonnet #15 / Neon ATP §2): dedupe keys and sort keys
    must use it, or 3-digit-suffix events never dedupe and sort
    inconsistently across sources."""
    parts = (tid or "").split("-", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0] + "-" + str(int(parts[1]))
    return tid or ""


def _is_qual_round(round_str):
    """Q1..Q5 (early years had 4- and 5-round qualifying draws).
    QF is a quarterfinal, not a qualifying round."""
    r = (round_str or "").strip()
    return len(r) >= 2 and r[0] == "Q" and r[1:].isdigit()


def is_tour_qual_match(m):
    """Tour qualifying: level A/G/M + qualifying round Q1-Q5."""
    level = (m.get("tourney_level") or "").strip()
    return level in TOUR_QUAL_LEVELS and _is_qual_round(m.get("round"))


def is_chall_qual_match(m):
    """True iff m is a Challenger/Qualifying match (features.py
    D4 definition). m needs tourney_level and round. Level C /
    numeric ITF tier counts outright; any other level counts only
    as a qualifying round (Q1-Q5). A main-draw main-tour row
    returns False."""
    level = (m.get("tourney_level") or "").strip()
    if level in {"C"} or level.isdigit():
        return True
    return _is_qual_round(m.get("round"))


def chall_qual_sort_key(m):
    """Sort key for a Challenger/Qualifying match: (date,
    tourney_id, 0, match_num). The 0 sorts it before main-draw
    matches of the same (date, tourney_id). Tourney_id normalized
    (second review)."""
    return (m["tourney_date"], _norm_tourney_id(m["tourney_id"]), 0,
            m["match_num"])


def main_match_sort_key(m):
    """Sort key for a main-tour match in the merge: (date,
    tourney_id, 1, match_num). Main matches keep their existing
    relative order; the 1 only separates them from qual matches
    of the same (date, tourney_id). Tourney_id normalized
    (second review)."""
    return (m["tourney_date"], _norm_tourney_id(m["tourney_id"]), 1,
            m["match_num"])


def tour_qual_sort_key(m):
    """Sort key for a tour-qual match: (date, tourney_id, 0,
    round_order, match_num). The 0 sorts it before main-draw
    matches of the same (date, tourney_id); round_order enforces
    Q1 -> Q2 -> Q3 within the tournament (match_num alone does
    not: 2000-2006 Slam qual files number rounds backwards).
    Tourney_id normalized (second review)."""
    return (m["tourney_date"], _norm_tourney_id(m["tourney_id"]), 0,
            ROUND_ORDER.get((m.get("round") or "").strip(), 9),
            m["match_num"])


def load_qual_feed(paths, end_date=None):
    """Load Challenger/Qualifying matches from Sackmann qual files.
    Verbatim stdlib port of features.load_chall_qual_matches:
    paths is a list of glob patterns; end_date drops rows dated
    after it. Returns (rows, stats): rows are dicts with
    tourney_id, tourney_name, surface, tourney_level,
    tourney_date (date), match_num (int), winner_id, loser_id,
    score, round -- sorted by chall_qual_sort_key. Rows with
    missing ids or unparseable dates are skipped and counted. Any
    row failing is_chall_qual_match raises ValueError: a main-tour
    row in a qual file would silently contaminate the Challenger
    Elo, so the loader fails loudly instead of feeding it.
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


def dedupe_qual(rows, label):
    """Drop exact-duplicate rows on (tourney_id, winner_id,
    loser_id, round), keeping the first occurrence in sort order.
    Returns (kept, dropped) where dropped entries record both
    copies (match_num + score) for the audit trail."""
    seen = {}
    kept = []
    dropped = []
    for m in rows:
        k = (_norm_tourney_id(m["tourney_id"]), m["winner_id"],
             m["loser_id"], (m.get("round") or "").strip())
        if k in seen:
            prev = seen[k]
            dropped.append({
                "tourney_id": m["tourney_id"],
                "winner_id": m["winner_id"], "loser_id": m["loser_id"],
                "round": k[3], "level": m.get("tourney_level"),
                "kept_match_num": prev["match_num"],
                "kept_score": prev.get("score"),
                "dropped_match_num": m["match_num"],
                "dropped_score": m.get("score"),
                "same_score": prev.get("score") == m.get("score"),
            })
        else:
            seen[k] = m
            kept.append(m)
    return kept, dropped


def _default_qual_glob(data_dir=None):
    """Tour-qual/Challenger CSV glob: env override, then the
    tsa-vm data tree (<repo>/../data/tennis_atp/
    atp_matches_qual_chall_*.csv), then <data_dir>/tennis_atp.
    Returns the first glob with a match."""
    env = os.environ.get("TSA_QUAL_CHALL_ATP_GLOB", "")
    candidates = []
    if env:
        candidates.append(env)
    repo_root = Path(__file__).resolve().parent.parent.parent
    candidates.append(str(repo_root.parent / "data" / "tennis_atp"
                          / "atp_matches_qual_chall_*.csv"))
    if data_dir:
        candidates.append(str(Path(data_dir) / "tennis_atp"
                              / "atp_matches_qual_chall_*.csv"))
    for pat in candidates:
        if glob.glob(pat):
            return pat
    return candidates[0]


def load_qual_feeds(qual_glob=None, data_dir=None,
                    end_date=None):
    """(tour_qual, chall, stats): the split, deduped, sorted feeds.

    tour_qual: tour qualifying only (level A/G/M, rounds Q1-Q5),
    sorted by tour_qual_sort_key. chall: Challenger + ITF only
    (the REDEFINED ChallEloState feed -- tour qual excluded by
    construction), sorted by chall_qual_sort_key. stats carries
    the loader stats plus raw/split/dedup counts and the dropped
    duplicate records for the audit trail. end_date caps the qual
    feed; None (the live default) loads every row on disk --
    QUAL_END_DATE (2026-12-31) is passed explicitly only by
    locked-test replay.
    """
    if qual_glob is None:
        qual_glob = _default_qual_glob(data_dir)
    qual, stats = load_qual_feed([qual_glob], end_date=end_date)
    tour_qual_raw = [m for m in qual if is_tour_qual_match(m)]
    chall_raw = [m for m in qual if not is_tour_qual_match(m)]
    assert len(tour_qual_raw) + len(chall_raw) == len(qual)
    tour_qual, tq_dropped = dedupe_qual(tour_qual_raw, "tour-qual")
    chall, ch_dropped = dedupe_qual(chall_raw, "chall/itf")
    tour_qual.sort(key=tour_qual_sort_key)
    assert all(tour_qual_sort_key(tour_qual[i])
               <= tour_qual_sort_key(tour_qual[i + 1])
               for i in range(len(tour_qual) - 1)), "tour-qual not sorted"
    assert not any(is_tour_qual_match(m) for m in chall), (
        "tour-qual row leaked into the redefined ChallEloState feed")
    assert all(is_tour_qual_match(m) for m in tour_qual)
    stats["tour_qual_raw"] = len(tour_qual_raw)
    stats["tour_qual_unique"] = len(tour_qual)
    stats["chall_raw"] = len(chall_raw)
    stats["chall_unique"] = len(chall)
    stats["tour_qual_dropped"] = tq_dropped
    stats["chall_dropped"] = ch_dropped
    return tour_qual, chall, stats


# --- Redefined Challenger Elo (Challenger + ITF only) ----------------------
class ChallEloState:
    """Parallel Elo fed ONLY on Challenger/ITF matches (REDEFINED:
    tour qual excluded -- the feed it receives must already
    exclude tour qual; see load_qual_feeds).

    Verbatim port of features.ChallEloState: wraps EloState (K=32,
    prior 100, 1500 start), so chall_elo_diff is directly
    comparable with elo_diff. update_match() skips walkovers (no
    on-court information) and same-player rows (the 199999
    placeholder); retirements update normally. It WAS outside the
    adopted 22-col set (maintained for the record / later arms);
    since the D4-combo adoption (Dec 31 2026) its diff IS the
    adopted 23rd column.
    """

    def __init__(self):
        self._elo = EloState()
        self._seen = set()
        self.n_fed = 0
        self.n_skipped_walkover = 0
        self.n_skipped_same_player = 0

    def update_match(self, m):
        """Apply one Challenger/ITF match result."""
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
        neither player has Challenger/ITF history."""
        blended_a, _, _, _ = self._elo.blended(player_a, surface)
        blended_b, _, _, _ = self._elo.blended(player_b, surface)
        return blended_a - blended_b

    def has_history(self, player_id):
        """True once the player has played a fed Chall/ITF match."""
        return player_id in self._seen

    def n_players(self):
        return len(self._seen)


class QualMergeTwentyTwoColState(TwentyTwoColState):
    """Walk-forward state for the qual-merged 23-col (D4-combo)
    model.

    Same 22 features as TwentyTwoColState (inherited .features),
    PLUS chall_elo_diff as the 23rd column (this class's .features
    override appends it from the redefined ChallEloState, read at
    the same point the other features are read -- after the
    tour-qual and chall pointer advances in .walk). .probability
    uses the D4-combo refit coefficients + train scaler
    (D4COMBO_COEF / D4COMBO_SCALER_*). self.chall_elo is the
    REDEFINED Challenger+ITF-only arm (tour qual excluded). The
    QUALMERGE_* 22-col constants are kept intact as the documented
    base; the live probability is the 23-col D4-combo model.
    """

    def __init__(self, dob, ioc, tour_mean_minutes, weekly,
                 tour_qual=None, chall=None):
        super().__init__(dob, ioc, tour_mean_minutes, weekly)
        self.tour_qual = list(tour_qual) if tour_qual is not None else []
        self.chall = list(chall) if chall is not None else []
        self.chall_elo = ChallEloState()
        self.tour_qual_fed = 0
        self.tour_qual_skipped_same = 0
        self.tour_qual_unfed = 0

    def features(self, a_id, b_id, surface, date, best_of=3,
                 tourney_id=None, tourney_name=None, weekly_date=None):
        """The 23 adopted columns as raw (unstandardised) A-minus-B
        diffs, in ADOPTED_COLUMNS_QM23 order: the 22 inherited
        columns, then chall_elo_diff from the redefined
        ChallEloState (Challenger + ITF only, tour qual excluded).
        The chall value is read at the same point the other
        features are read -- in .walk, after the tour-qual and
        chall pointer advances and before self.update(m); for live
        calls the state is fully fed through the last DB match.
        Same orientation rule as the frozen model: the caller
        supplies the A/B order, and the locked test is defined
        only in the lower-id orientation -- live callers MUST use
        that orientation and map the result back to the named
        sides."""
        x = super().features(a_id, b_id, surface, date, best_of,
                             tourney_id, tourney_name, weekly_date)
        x.append(self.chall_elo.diff(a_id, b_id, surface))
        return x

    def probability(self, a_id, b_id, surface, date, best_of=3,
                    tourney_id=None, tourney_name=None, weekly_date=None):
        """P(A beats B) from the D4-combo 23-col refit (no
        intercept). Same orientation rule as the frozen model:
        the caller supplies the A/B order, and the locked test is
        defined only in the lower-id orientation -- live callers
        MUST use that orientation and map the result back to the
        named sides."""
        x = self.features(a_id, b_id, surface, date, best_of,
                          tourney_id, tourney_name, weekly_date)
        z = sum(c * (v - m) / s for c, v, m, s in
                zip(D4COMBO_COEF, x,
                    D4COMBO_SCALER_MEAN, D4COMBO_SCALER_SCALE))
        return _sigmoid(z)

    def probability_with_features(self, a_id, b_id, surface, date,
                                  best_of=3, tourney_id=None,
                                  tourney_name=None, weekly_date=None):
        """(p_a, features dict) -- same as probability, plus the raw
        23 features keyed by column name."""
        x = self.features(a_id, b_id, surface, date, best_of,
                          tourney_id, tourney_name, weekly_date)
        z = sum(c * (v - m) / s for c, v, m, s in
                zip(D4COMBO_COEF, x,
                    D4COMBO_SCALER_MEAN, D4COMBO_SCALER_SCALE))
        return _sigmoid(z), dict(zip(ADOPTED_COLUMNS_QM23, x))

    def walk(self, matches, on_scored=None):
        """Replay every match in order, interleaving the tour-qual
        feed into the MAIN Elo before features are read (and the
        redefined ChallEloState feed into chall_elo). on_scored
        (match, state) is called with the pre-match state for each
        scored match (year >= 2001, main-tour non-team) -- the
        same hook TwentyTwoColState.walk uses. No state other
        than self.elo ever sees a tour-qual match."""
        tqi = 0
        cqi = 0
        n_tq = len(self.tour_qual)
        n_ch = len(self.chall)
        for m in matches:
            mkey = main_match_sort_key(m)
            while tqi < n_tq and \
                    tour_qual_sort_key(self.tour_qual[tqi]) < mkey:
                q = self.tour_qual[tqi]
                tqi += 1
                # Same-player protection (second review, Neon ATP
                # low-risk): ChallEloState.update_match and the WTA
                # walk already skip winner==loser rows; the tour
                # branch did not, and fed them to the main Elo.
                if q["winner_id"] == q["loser_id"]:
                    self.tour_qual_skipped_same += 1
                    continue
                self.elo.update(q["winner_id"], q["loser_id"],
                                q.get("surface"))
                self.tour_qual_fed += 1
            while cqi < n_ch and \
                    chall_qual_sort_key(self.chall[cqi]) < mkey:
                self.chall_elo.update_match(self.chall[cqi])
                cqi += 1
            if on_scored is not None and m["tourney_date"].year >= 2001 \
                    and _is_scored(m):
                on_scored(m, self)
            self.update(m)
        self.tour_qual_unfed = n_tq - self.tour_qual_fed


def build_state(conn, weekly=None, data_dir=None, qual_glob=None,
                end_date=None):
    """Replay the whole atp DB once with the tour-qual feed
    interleaved; returns a QualMergeTwentyTwoColState as of now
    (the DB holds completed matches only).

    weekly is a WeeklyRankings; when None it is loaded from
    _default_weekly_glob (FileNotFoundError when no CSV matches).
    qual_glob overrides the tour-qual/Challenger CSV glob
    (default _default_qual_glob; FileNotFoundError when no file
    matches). data_dir is passed through to both glob
    resolutions. end_date caps the qual feed (default None: the
    live path loads every row on disk; pass QUAL_END_DATE
    explicitly only for locked-test replay).
    """
    if weekly is None:
        weekly = WeeklyRankings.from_csv_glob(
            _default_weekly_glob(data_dir))
    tour_qual, chall, qual_stats = load_qual_feeds(
        qual_glob, data_dir, end_date=end_date)
    matches, dob, ioc, tour_mean_min = load_history(conn)
    state = QualMergeTwentyTwoColState(dob, ioc, tour_mean_min, weekly,
                                      tour_qual, chall)
    state.walk(matches)
    state.n_matches_replayed = len(matches)
    state.weekly_coverage = weekly.coverage()
    state.qual_stats = qual_stats
    return state
