"""Week 4 Step 2: templated scouting report builder, no LLM writer yet.

Purpose: prove the Week 4 report shape end to end with deterministic
code only, before any LLM writer is added. The writer here is a
template, not a model, so it cannot invent a number: every number
in the text is taken from a tennis_tools return value, or from the
small allowed parameter set listed in verify_scout_report.

Report sections, confirmed by the user 2026-10-29 00:10 EDT:
  Header: players, surface, data as of, not live
  Final probability, with the model tag on that line
  Elo comparison: overall and surface blended, per player
  Surface record: requested surface win-loss, plus career total
  Recent form: win form, games form, retirement descriptor
  Head-to-head: total and wins, descriptor only, not a probability input
  Sources and tool trace: tool names only, no extra numbers

Model tag (Jan 1, 2027: the live model is the locked D4 combo,
ATP 23-col / WTA 21-col, qual-merged + ChallElo):
  The final probability line carries one model tag naming the
  locked model, e.g. [模型：ATP 23列 D4]. The frozen Elo-only
  model (surface blend prior=100, calibration a=0.8) is no longer
  the live probability; it is kept only as the source of the Elo
  / surface descriptor details in this report, and its blended
  and calibrated numbers are not printed. There is no blended
  (pre-calibration) probability in the locked model, so the
  report carries None for both blended fields.

What this file does NOT do:
  It does not use an LLM, an API key, or live data.
  It does not include the last 5 head-to-head meetings with scores
  in version 1. Scores contain numbers that would need to be added
  to the verifier allowed set, and the v1 verifier is kept exact on
  purpose. Last 5 meetings are available from Tool 3 and can be
  added later with their score numbers added to the allowed set.
  It does not change the locked probability model. The live
  probability is the locked D4-combo model (ATP 23-col /
  WTA 21-col, qual-merged + ChallElo), adopted Dec 31, 2026
  and live since Jan 1, 2027. The frozen Elo-only model
  (surface blend prior=100, calibration a=0.8) survives only
  as the source of the Elo / surface descriptor details in
  this report. Form, games, retirement, and head-to-head are
  descriptors only.
  Retirement is reported only as an observable mid-match
  retirement event, never as an injury diagnosis.

Language rule, same as the planner: Chinese question, or a
question containing any Chinese character, gives a Chinese report.
Otherwise the report is English. Default is English.

Usage, from the project root ~/TSA, after activating the venv:
    source .venv/bin/activate
    set -a; source .env; set +a
    python scripts/scout_report.py "Jannik Sinner" "Carlos Alcaraz" "Hard"
    python scripts/scout_report.py "Jannik Sinner" "Carlos Alcaraz" "Clay" "Jannik Sinner 对 Carlos Alcaraz 红土谁是热门"
  The fourth argument is optional, it only controls the report
  language. The third argument, surface, may be omitted for an
  overall-only report, in which case no surface tag appears.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tennis_tools import (  # noqa: E402
    SURFACES,
    get_head_to_head,
    get_match_probability,
    get_player_elo,
    get_player_form,
    get_player_surface_record,
)

DATA_AS_OF = "2026-12-07"
# Data-as-of date per tour: the maximum tourney_date in that
# tour's matches table (Monday convention). ATP 2026-12-07,
# WTA 2026-11-16. build_scout_report picks the tour's date.
TOUR_DATA_AS_OF = {"atp": DATA_AS_OF, "wta": "2026-11-16"}
PRIOR = 100
CALIBRATION_A = 0.8

SURFACE_ZH = {
    "Hard": "硬地",
    "Clay": "红土",
    "Grass": "草地",
    "Carpet": "地毯",
    None: "综合",
}

# Numbers that may appear in report text without being a tool value.
# Window sizes, model parameters, and the data-as-of date parts.
# No other bare number is allowed in the text, by design, so the
# verifier can catch an invented number. In particular, tool names
# are written without numbers, section headings have no numbers,
# and K, initial Elo, and other Week 2 internals are not printed.
# The date parts are derived from the per-tour DATA_AS_OF (not
# hardcoded) so a future data refresh cannot break verification
# the way the 2026-05-25 -> 2026-11-16 change did (it flagged
# "11" and "16"). The WTA date is 2026-11-16, so "11" and "16"
# must be allowed for WTA reports; the ATP set keeps "12" and
# "07". verify_scout_report derives the allowed set from the
# report's own data_as_of, so one report never inherits the
# other tour's date parts.
ALLOWED_PARAMETERS = {"2", "10", "52", "100", "0.8"} | set(
    DATA_AS_OF.split("-"))


def allowed_parameters_for_date(data_as_of):
    """Return the allowed-parameter set for one report date."""
    parts = None
    try:
        raw = str(data_as_of)
        if raw.count("-") == 2:
            parts = set(raw.split("-"))
    except Exception:  # noqa: BLE001 - a bad date falls back to ATP
        parts = None
    if parts is None:
        parts = set(DATA_AS_OF.split("-"))
    return {"2", "10", "52", "100", "0.8"} | parts

_NUMBER_RE = re.compile(r"\d+\.\d+|\d+")


def detect_language(question):
    """Return "zh" if any Chinese character is present, else "en".

    Same rule as planner.detect_language. Default is English.
    """
    if not question:
        return "en"
    for ch in question:
        if "\u4e00" <= ch <= "\u9fff":
            return "zh"
    return "en"


def _fmt_prob(value):
    return f"{value:.4f}"


def _fmt_elo(value):
    return f"{value:.1f}"


def _fmt_pct(value):
    if value is None:
        return None
    return f"{value:.4f}"


def _surface_label(surface, zh):
    if not zh:
        return surface if surface is not None else "Overall"
    return SURFACE_ZH.get(surface, "综合")


def _check_tool_result(result, side_name):
    """Return an error string, or None if the result is usable.

    A result is unusable if it is None, ambiguous, or a player with
    no main-tour Elo row (overall_elo is None).
    """
    if result is None:
        return f"player_not_found:{side_name}"
    if result.get("ambiguous"):
        return f"ambiguous:{side_name}"
    if result.get("overall_elo") is None and "overall_elo" in result:
        return f"no_elo_row:{side_name}"
    return None


def _get_locked_probability(conn, name_a, name_b, surface, tour, match_date=None):
    """Locked-model probability via paper_trading.local_scorer.

    Imported lazily (paper_trading is not a package, so its
    directory is added to sys.path here) so a missing locked
    module is reported as an error dict by the caller, not an
    import crash at module load. Any unexpected exception from
    the locked path is also returned as an error dict: the live
    report must fail loudly, never silently fall back to the
    frozen number.

    match_date is the match date (defaults to today UTC inside
    the locked scorer); the eval passes a fixed date so the
    pinned locked probabilities do not drift day to day.
    """
    try:
        _pt_dir = str(Path(__file__).resolve().parent / "paper_trading")
        if _pt_dir not in sys.path:
            sys.path.insert(0, _pt_dir)
        from local_scorer import get_locked_probability
    except ImportError as exc:
        return {"error": f"locked_arm_missing:{exc}"}
    try:
        return get_locked_probability(
            conn, name_a, name_b, surface=surface, tour=tour,
            match_date=match_date,
        )
    except Exception as exc:  # noqa: BLE001 - locked failure is a report error
        return {"error": f"locked_state:{type(exc).__name__}:{exc}"}


def build_scout_report(conn, player_a, player_b, surface=None, question=None, tour="atp", match_date=None):
    """Build a templated scouting report from tool outputs only.

    Returns a dict with "text", "values", "tags", "surface_applied",
    and the raw tool outputs under "tools", or a dict with "error"
    if any tool result is unusable. No number is invented here:
    "values" is the exact list of number strings that appear in
    "text", apart from ALLOWED_PARAMETERS and the date parts.

    tour selects the database's tour: "atp" (default) or "wta".
    The report's data-as-of date follows the tour.
    match_date is the match date for the locked model (defaults
    to today UTC); the eval passes a fixed date so the pinned
    locked probabilities do not drift day to day.
    """
    from db import normalize_tour

    tour = normalize_tour(tour)
    data_as_of = TOUR_DATA_AS_OF[tour]
    zh = detect_language(question) == "zh"
    if surface is not None and surface not in SURFACES:
        surface = None

    prob = get_match_probability(conn, player_a, player_b, surface, tour)
    err = _check_tool_result(prob, "match")
    if err is not None:
        return {"error": err, "candidates": prob.get("candidates") if isinstance(prob, dict) else None}
    if "player_a" not in prob or "player_b" not in prob:
        return {"error": "no_elo_row:match"}

    # Locked model (D4 combo, ATP 23-col / WTA 21-col, adopted
    # Dec 31, 2026; live since Jan 1, 2027): the headline
    # probability. The frozen Elo-only prob above is kept only
    # for the Elo / surface descriptor details (overall Elo,
    # blended Elo, surface matches) that the locked result does
    # not carry. The locked model is date-sensitive (rest and
    # recency features decay with match_date); match_date
    # defaults to today UTC inside get_locked_probability, so
    # the live number moves slightly day to day in the
    # off-season. A locked-state failure is a hard error here:
    # silently falling back to the frozen number would repeat
    # the Jan 1, 2027 confusion (live site showing frozen
    # numbers while claiming the new model).
    locked = _get_locked_probability(conn, player_a, player_b, surface, tour, match_date=match_date)
    if locked is None:
        return {"error": "player_not_found:locked"}
    if isinstance(locked, dict) and locked.get("ambiguous"):
        return {"error": "ambiguous:match", "candidates": locked.get("candidates")}
    if isinstance(locked, dict) and "error" in locked:
        return {"error": locked["error"]}
    if "prob_a_locked" not in locked or "prob_b_locked" not in locked:
        return {"error": "locked_state:bad_result"}

    elo_a = get_player_elo(conn, player_a, tour)
    elo_b = get_player_elo(conn, player_b, tour)
    form_a = get_player_form(conn, player_a, tour)
    form_b = get_player_form(conn, player_b, tour)
    record_a = get_player_surface_record(conn, player_a, tour)
    record_b = get_player_surface_record(conn, player_b, tour)
    h2h = get_head_to_head(conn, player_a, player_b, tour)

    for label, result in (
        ("elo_a", elo_a),
        ("elo_b", elo_b),
        ("form_a", form_a),
        ("form_b", form_b),
        ("record_a", record_a),
        ("record_b", record_b),
        ("h2h", h2h),
    ):
        if result is None:
            return {"error": f"player_not_found:{label}"}
        if result.get("ambiguous"):
            return {"error": f"ambiguous:{label}", "candidates": result.get("candidates")}

    name_a = prob["player_a"]["name"]
    name_b = prob["player_b"]["name"]

    # Surface-applied rule, confirmed 2026-10-29: true only when
    # a surface is specified and at least one player has a match
    # on it. surface_applied is still recorded (frontend and
    # verifier use it); the locked model takes surface as a
    # feature, so there is no surface-blend tag any more.
    surface_applied = bool(
        surface is not None
        and (
            prob["player_a"]["surface_matches"] > 0
            or prob["player_b"]["surface_matches"] > 0
        )
    )

    surface_label = _surface_label(surface, zh)
    # Model tag: the locked model identity (ATP 23-col /
    # WTA 21-col, D4 combo). The column count is parsed from the
    # locked model string ("23-col ..." / "21-col ..."); its
    # digits are added to the verifier values below, like every
    # other number in the text.
    n_cols = str(locked["model"]).split("-")[0]
    if zh:
        model_tag = f"[模型：{tour.upper()} {n_cols}列 D4]"
    else:
        model_tag = f"[Model: {tour.upper()} {n_cols}-col D4]"
    tags = [model_tag]

    values = []

    def add_value(text):
        if text is not None:
            values.append(str(text))
        return text

    # Final probability values: the locked model output. The
    # locked model has no blended (pre-calibration) step, so
    # there is no blended number: both blended fields are None
    # in the report dict and the frontend shows "-" for them.
    # The model tag's digits (column count, D4) are verifier
    # values too, because they appear in the text.
    prob_a_cal = add_value(_fmt_prob(locked["prob_a_locked"]))
    prob_b_cal = add_value(_fmt_prob(locked["prob_b_locked"]))
    add_value(n_cols)
    add_value("4")
    prob_a_blended = None
    prob_b_blended = None
    favorite = name_a if locked["prob_a_locked"] >= locked["prob_b_locked"] else name_b

    # Elo values, per player. Blended Elo is added to the verifier
    # values only when it is actually printed, which is when a
    # surface is specified. In an overall-only report, blended
    # equals overall, and only overall is printed.
    elo_text = {}
    for side, p, elo in (("a", prob["player_a"], elo_a), ("b", prob["player_b"], elo_b)):
        overall = add_value(_fmt_elo(p["overall_elo"]))
        if surface is not None:
            blended = add_value(_fmt_elo(p["blended_elo"]))
        else:
            blended = _fmt_elo(p["blended_elo"])
        if surface is not None and p["surface_elo"] is not None:
            surf_elo = add_value(_fmt_elo(p["surface_elo"]))
        else:
            surf_elo = None
        surf_n = add_value(str(p["surface_matches"])) if surface is not None else None
        matches = add_value(str(elo["matches_played"]))
        elo_text[side] = {
            "overall": overall,
            "blended": blended,
            "surface_elo": surf_elo,
            "surface_matches": surf_n,
            "matches_played": matches,
            "last_match_date": elo["last_match_date"],
        }

    # Surface record values, requested surface only, plus totals.
    record_text = {}
    for side, record in (("a", record_a), ("b", record_b)):
        entry = record["by_surface"].get(surface) if surface is not None else None
        if entry is not None:
            wins = add_value(str(entry["wins"]))
            losses = add_value(str(entry["losses"]))
            total = add_value(str(entry["total"]))
            win_pct = add_value(_fmt_pct(entry["win_pct"]))
        else:
            # The text for this branch writes "0 matches" for the
            # requested surface, so 0 must be a verifier value here,
            # otherwise the verifier would flag it as invented.
            if surface is not None:
                add_value("0")
            wins = losses = total = win_pct = None
        total_matches = add_value(str(record["total_matches"]))
        total_wins = add_value(str(record["total_wins"]))
        total_losses = add_value(str(record["total_losses"]))
        record_text[side] = {
            "entry": entry,
            "wins": wins,
            "losses": losses,
            "total": total,
            "win_pct": win_pct,
            "total_matches": total_matches,
            "total_wins": total_wins,
            "total_losses": total_losses,
        }

    # Form values, per player. Pct values are added only when present.
    def form_lines(name, form):
        win = form["win_form"]
        games = form["games_form"]
        ret = form["retirement"]
        win2m = _fmt_pct(win["recent2m_pct"])
        win52 = _fmt_pct(win["last52_pct"])
        if win2m is not None:
            add_value(win2m)
        if win52 is not None:
            add_value(win52)
        add_value(str(win["recent2m_wins"]))
        add_value(str(win["recent2m_n"]))
        add_value(str(win["last52_wins"]))
        add_value(str(win["last52_n"]))
        games2m = _fmt_pct(games["recent2m_games_pct"])
        games52 = _fmt_pct(games["last52_games_pct"])
        if games2m is not None:
            add_value(games2m)
        if games52 is not None:
            add_value(games52)
        add_value(str(games["recent2m_games_won"]))
        add_value(str(games["recent2m_games_total"]))
        add_value(str(games["last52_games_won"]))
        add_value(str(games["last52_games_total"]))
        if ret["last_retirement_date"] is not None:
            # The retirement date is printed in full, so its
            # year, month, and day parts must be verifier values,
            # otherwise the verifier would flag them as invented.
            for part in str(ret["last_retirement_date"]).split("-"):
                add_value(part)
        if ret["days_since_last_retirement"] is not None:
            add_value(str(ret["days_since_last_retirement"]))
        if ret["matches_since_last_retirement"] is not None:
            add_value(str(ret["matches_since_last_retirement"]))
        add_value(str(ret["retirements_last10"]))
        add_value(str(ret["retirements_last52"]))
        add_value(str(ret["retirements_total"]))
        return {
            "win": win,
            "win2m": win2m,
            "win52": win52,
            "games": games,
            "games2m": games2m,
            "games52": games52,
            "retirement": ret,
        }

    form_text_a = form_lines(name_a, form_a)
    form_text_b = form_lines(name_b, form_b)

    # Head-to-head values.
    add_value(str(h2h["total"]))
    add_value(str(h2h["wins_a"]))
    add_value(str(h2h["wins_b"]))
    h2h_surface_entry = None
    if surface is not None:
        h2h_surface_entry = h2h["by_surface"].get(surface)
        if h2h_surface_entry is not None:
            add_value(str(h2h_surface_entry["total"]))
            add_value(str(h2h_surface_entry["wins_a"]))
            add_value(str(h2h_surface_entry["wins_b"]))

    # Deduplicate values while keeping order, for the verifier.
    seen = set()
    unique_values = []
    for v in values:
        if v not in seen:
            seen.add(v)
            unique_values.append(v)

    # Build the text. Every number below is either in unique_values
    # or in ALLOWED_PARAMETERS, or part of the data-as-of date.
    # No other number is written here, by design.
    lines = []
    if zh:
        lines.append(f"{name_a} 对 {name_b}（{surface_label}）球探报告")
        lines.append(f"数据截至 {data_as_of}，不是实时数据。")
        tag_text = " ".join(tags)
        lines.append(f"最终概率：{name_a} {prob_a_cal}，{name_b} {prob_b_cal} {tag_text}。热门是 {favorite}。")
        lines.append("Elo 对比：")
        for name, side in ((name_a, "a"), (name_b, "b")):
            e = elo_text[side]
            p = prob[f"player_{side}"]
            if surface is not None and e["surface_elo"] is not None:
                lines.append(
                    f"{name}：综合 {e['overall']}，{surface_label} Elo {e['surface_elo']}（{e['surface_matches']} 场），{surface_label}融合 {e['blended']}，共 {e['matches_played']} 场。"
                )
            elif surface is not None:
                lines.append(
                    f"{name}：综合 {e['overall']}，{surface_label} 0 场，{surface_label}融合等于综合 {e['blended']}，共 {e['matches_played']} 场。"
                )
            else:
                lines.append(f"{name}：综合 {e['overall']}，共 {e['matches_played']} 场。")
        lines.append("场地战绩：")
        for name, side in ((name_a, "a"), (name_b, "b")):
            r = record_text[side]
            if surface is not None and r["entry"] is not None:
                lines.append(
                    f"{name} {surface_label}：{r['wins']} 胜 {r['losses']} 负，共 {r['total']} 场，胜率 {r['win_pct']}；生涯共 {r['total_matches']} 场，{r['total_wins']} 胜 {r['total_losses']} 负。"
                )
            elif surface is not None:
                lines.append(
                    f"{name} {surface_label}：0 场；生涯共 {r['total_matches']} 场，{r['total_wins']} 胜 {r['total_losses']} 负。"
                )
            else:
                lines.append(
                    f"{name}：生涯共 {r['total_matches']} 场，{r['total_wins']} 胜 {r['total_losses']} 负。"
                )
        lines.append("近期状态（只做描述，不进概率）：")
        for name, ft in ((name_a, form_text_a), (name_b, form_text_b)):
            win = ft["win"]
            games = ft["games"]
            ret = ft["retirement"]
            win2m_text = f"最近 2 个月胜率 {ft['win2m']}（{win['recent2m_wins']} 胜 {win['recent2m_n']} 场）" if ft["win2m"] is not None else "最近 2 个月没有比赛"
            win52_text = f"最近 52 周胜率 {ft['win52']}（{win['last52_wins']} 胜 {win['last52_n']} 场）" if ft["win52"] is not None else "最近 52 周无胜率"
            games2m_text = f"局数最近 2 个月 {ft['games2m']}（{games['recent2m_games_won']} 局，共 {games['recent2m_games_total']} 局）" if ft["games2m"] is not None else "局数最近 2 个月无完整比赛"
            games52_text = f"局数最近 52 周 {ft['games52']}（{games['last52_games_won']} 局，共 {games['last52_games_total']} 局）" if ft["games52"] is not None else "局数最近 52 周无完整比赛"
            if ret["last_retirement_date"] is not None:
                ret_text = f"最近一次中途退赛 {ret['last_retirement_date']}，距数据截至日 {ret['days_since_last_retirement']} 天，之后 {ret['matches_since_last_retirement']} 场"
            else:
                ret_text = "记录里没有中途退赛"
            lines.append(
                f"{name}：{win2m_text}，{win52_text}；{games2m_text}，{games52_text}；{ret_text}；最近 10 场退赛 {ret['retirements_last10']} 次，最近 52 周退赛 {ret['retirements_last52']} 次，生涯退赛 {ret['retirements_total']} 次。"
            )
        lines.append("交手（只做描述，不进概率）：")
        if surface is not None and h2h_surface_entry is not None:
            lines.append(
                f"共 {h2h['total']} 场，{name_a} {h2h['wins_a']} 胜，{name_b} {h2h['wins_b']} 胜；{surface_label}共 {h2h_surface_entry['total']} 场，{name_a} {h2h_surface_entry['wins_a']} 胜，{name_b} {h2h_surface_entry['wins_b']} 胜。"
            )
        else:
            lines.append(f"共 {h2h['total']} 场，{name_a} {h2h['wins_a']} 胜，{name_b} {h2h['wins_b']} 胜。")
        lines.append("来源与工具：球员 Elo、近期状态、交手记录、场地战绩、比赛概率，全部来自数据库查询，不是模型凭空写出。状态、局数、退赛、交手不进概率。")
    else:
        lines.append(f"Scouting report: {name_a} vs {name_b} ({surface_label})")
        lines.append(f"Data as of {data_as_of}, not live.")
        tag_text = " ".join(tags)
        lines.append(f"Final probability: {name_a} {prob_a_cal}, {name_b} {prob_b_cal} {tag_text}. Favorite is {favorite}.")
        lines.append("Elo comparison:")
        for name, side in ((name_a, "a"), (name_b, "b")):
            e = elo_text[side]
            if surface is not None and e["surface_elo"] is not None:
                lines.append(
                    f"{name}: overall {e['overall']}, {surface_label} Elo {e['surface_elo']} ({e['surface_matches']} matches), {surface_label} blended {e['blended']}, {e['matches_played']} matches total."
                )
            elif surface is not None:
                lines.append(
                    f"{name}: overall {e['overall']}, {surface_label} 0 matches, {surface_label} blended equals overall {e['blended']}, {e['matches_played']} matches total."
                )
            else:
                lines.append(f"{name}: overall {e['overall']}, {e['matches_played']} matches total.")
        lines.append("Surface record:")
        for name, side in ((name_a, "a"), (name_b, "b")):
            r = record_text[side]
            if surface is not None and r["entry"] is not None:
                lines.append(
                    f"{name} {surface_label}: {r['wins']} wins, {r['losses']} losses, {r['total']} matches, win rate {r['win_pct']}; career {r['total_matches']} matches, {r['total_wins']} wins, {r['total_losses']} losses."
                )
            elif surface is not None:
                lines.append(
                    f"{name} {surface_label}: 0 matches; career {r['total_matches']} matches, {r['total_wins']} wins, {r['total_losses']} losses."
                )
            else:
                lines.append(
                    f"{name}: career {r['total_matches']} matches, {r['total_wins']} wins, {r['total_losses']} losses."
                )
        lines.append("Recent form (descriptors only, not probability inputs):")
        for name, ft in ((name_a, form_text_a), (name_b, form_text_b)):
            win = ft["win"]
            games = ft["games"]
            ret = ft["retirement"]
            win2m_text = f"last 2 months win rate {ft['win2m']} ({win['recent2m_wins']} wins in {win['recent2m_n']} matches)" if ft["win2m"] is not None else "no matches in the last 2 months"
            win52_text = f"last 52 weeks win rate {ft['win52']} ({win['last52_wins']} wins in {win['last52_n']} matches)" if ft["win52"] is not None else "no last 52 weeks win rate"
            games2m_text = f"games last 2 months {ft['games2m']} ({games['recent2m_games_won']} games won, {games['recent2m_games_total']} total)" if ft["games2m"] is not None else "no complete games last 2 months"
            games52_text = f"games last 52 weeks {ft['games52']} ({games['last52_games_won']} games won, {games['last52_games_total']} total)" if ft["games52"] is not None else "no complete games last 52 weeks"
            if ret["last_retirement_date"] is not None:
                ret_text = f"last mid-match retirement {ret['last_retirement_date']}, {ret['days_since_last_retirement']} days before data as of, {ret['matches_since_last_retirement']} matches since"
            else:
                ret_text = "no mid-match retirement in record"
            lines.append(
                f"{name}: {win2m_text}, {win52_text}; {games2m_text}, {games52_text}; {ret_text}; retirements last 10: {ret['retirements_last10']}, last 52 weeks: {ret['retirements_last52']}, total: {ret['retirements_total']}."
            )
        lines.append("Head-to-head (descriptor only, not a probability input):")
        if surface is not None and h2h_surface_entry is not None:
            lines.append(
                f"{h2h['total']} meetings, {name_a} {h2h['wins_a']} wins, {name_b} {h2h['wins_b']} wins; {surface_label} {h2h_surface_entry['total']} meetings, {name_a} {h2h_surface_entry['wins_a']} wins, {name_b} {h2h_surface_entry['wins_b']} wins."
            )
        else:
            lines.append(f"{h2h['total']} meetings, {name_a} {h2h['wins_a']} wins, {name_b} {h2h['wins_b']} wins.")
        lines.append("Sources and tools: player Elo, recent form, head-to-head, surface record, match probability, all from database queries, not model text. Form, games, retirement, and head-to-head are descriptors only.")

    text = "\n".join(lines)
    return {
        "text": text,
        "values": unique_values,
        "tags": tags,
        "surface": surface,
        "surface_applied": surface_applied,
        "favorite": favorite,
        "prob_a_calibrated": locked["prob_a_locked"],
        "prob_b_calibrated": locked["prob_b_locked"],
        "prob_a_blended": None,
        "prob_b_blended": None,
        "model": locked["model"],
        "tools": {
            "match": prob,
            "locked": locked,
            "elo_a": elo_a,
            "elo_b": elo_b,
            "form_a": form_a,
            "form_b": form_b,
            "record_a": record_a,
            "record_b": record_b,
            "h2h": h2h,
        },
        "data_as_of": data_as_of,
    }


def verify_scout_report(report):
    """Verify a templated report. This is the Week 4 Step 2 verifier.

    Checks, in order:
      1. Every value in report["values"] appears in report["text"].
      2. Every number in report["text"] is either in
         report["values"], or in ALLOWED_PARAMETERS, or part of the
         data-as-of date. Any other number is an invented number.
      3. Tag accuracy: the locked-model tag must be present. (Jan 1,
         2027: the frozen calibration tag is gone with the frozen
         live model; the surface-blend tag is gone too, because the
         locked model takes surface as a feature, not a blend.
         Surface application is still recorded in
         report["surface_applied"] and shown in the Elo and
         surface-record sections.)
    Returns {"ok": bool, "missing_values": [...],
             "unexpected_numbers": [...], "tag_error": str or None}.
    This verifier is exact for a templated writer. A future LLM
    writer will need a stronger verifier, because LLM text can
    contain numbers in free sentences, not only in template slots.
    """
    if "text" not in report or "values" not in report:
        return {
            "ok": False,
            "missing_values": [],
            "unexpected_numbers": [],
            "tag_error": "report missing text or values",
        }
    text = report["text"]
    missing = [v for v in report["values"] if v not in text]
    # The allowed date parts follow the report's own data_as_of,
    # so a WTA report (2026-11-16) allows "11" and "16" while an
    # ATP report (2026-12-07) allows "12" and "07". The module
    # ALLOWED_PARAMETERS keeps the ATP set for backward
    # compatibility; a report never inherits the other tour's
    # date parts.
    allowed = set(report["values"]) | allowed_parameters_for_date(
        report.get("data_as_of")
    )
    found = _NUMBER_RE.findall(text)
    unexpected = []
    for num in found:
        if num not in allowed and num not in unexpected:
            unexpected.append(num)
    tag_error = None
    tags = report.get("tags", [])
    model_present = any("Model" in t or "模型" in t for t in tags)
    # Check the text itself, not only the tags list, so a writer
    # that drops a tag from the text is caught too.
    model_in_text = ("Model" in text) or ("模型" in text)
    if not model_present or not model_in_text:
        tag_error = "model tag missing"
    ok = not missing and not unexpected and tag_error is None
    return {
        "ok": ok,
        "missing_values": missing,
        "unexpected_numbers": unexpected,
        "tag_error": tag_error,
    }


def main(argv):
    if len(argv) < 3:
        print('Usage: python scripts/scout_report.py "Jannik Sinner" "Carlos Alcaraz" "Hard"')
        print('Usage: python scripts/scout_report.py "Jannik Sinner" "Carlos Alcaraz"')
        return 1
    from db import get_connection

    player_a = argv[1]
    player_b = argv[2]
    surface = argv[3] if len(argv) >= 4 else None
    question = argv[4] if len(argv) >= 5 else f"{player_a} vs {player_b} {surface or ''}".strip()
    try:
        conn = get_connection()
    except Exception as exc:  # noqa: BLE001 - missing SQLite file is a clean CLI error, not a crash
        print(f"ERROR: could not open SQLite database: {exc}")
        return 1
    with conn:
        report = build_scout_report(conn, player_a, player_b, surface, question)
    if "error" in report:
        print(f"ERROR: {report['error']}")
        if report.get("candidates"):
            for cand in report["candidates"]:
                print(f"  {cand['player_id']}: {cand['name']}")
        return 1
    check = verify_scout_report(report)
    print(report["text"])
    print()
    print(f"Verifier: ok={check['ok']}, missing={check['missing_values']}, unexpected={check['unexpected_numbers']}, tag_error={check['tag_error']}")
    if not check["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
