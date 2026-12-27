"""WTA Pinnacle odds: Valuebetennis CSV reader + alignment helpers.

Mirrors odds.read_valuebetennis_csv (ATP-only) and
run_opening_odds._matched_vb_keys / run_locked_test._matched_pinnacle_2025,
but for genre=wta rows. Valuebetennis is the only available source
with Pinnacle WTA odds history (2021+):
  https://www.valuebetennis.com/datasets/valuebetennis-matchs-{year}.csv
It carries both opening (cote*_ouverture) and closing (cote*_cloture)
Pinnacle odds. tennis-data.co.uk WTA files exist but are Cloudflare
403 from this VM (verified 2026-12-08), so they cannot be used.
Polymarket/Kalshi have only live odds, no historical archive, so
they cannot be backtested at all.

Coverage (verified 2026-12-08, main-tour categories Main tour /
Grand Chelem / Masters): 2025 file 3,792 WTA rows, closing present
3,702 (97.6%), opening 3,717; 2026 file 3,565 rows, closing 3,437
(96.4%), opening 3,497, dates 2026-01-02 to 2026-11-15 -- so the
test-set market gap covers BOTH 2025 and 2026H1 (unlike ATP, which
was 2025-only because no 2026 tennis-data file existed).
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from align import align_matches  # noqa: E402
from metrics import devig  # noqa: E402
from names import name_key  # noqa: E402
from odds import OddsRow, _parse_date, _to_float  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = REPO_ROOT / "scripts" / "backtest" / "data"

_VB_MAIN_CATEGORIES = {"Main tour", "Grand Chelem", "Masters", "Coupe Davis / BJK Cup"}


def read_valuebetennis_csv_wta(path, year, which="closing"):
    """Read one Valuebetennis season CSV into OddsRows (WTA only).

    Same shape as odds.read_valuebetennis_csv, but keeps genre=wta
    rows. which="closing" reads cote1/2_cloture (default);
    which="opening" reads cote1/2_ouverture.
    """
    if which == "opening":
        col1, col2 = "cote1_ouverture", "cote2_ouverture"
    elif which == "closing":
        col1, col2 = "cote1_cloture", "cote2_cloture"
    else:
        raise ValueError(f"which must be 'opening' or 'closing', got {which!r}")
    out = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, delimiter=";"):
            if row.get("genre") != "wta":
                continue
            if row.get("categorie") not in _VB_MAIN_CATEGORIES:
                continue
            p1, p2 = row.get("joueur1"), row.get("joueur2")
            o1, o2 = _to_float(row.get(col1)), _to_float(row.get(col2))
            if not p1 or not p2 or not o1 or not o2:
                continue
            date = _parse_date((row.get("date") or "").split(" ")[0])
            out.append(OddsRow(
                source="valuebetennis",
                year=year,
                date=date,
                tournament=row.get("tournoi") or "",
                round="",
                player_a=p1,
                player_b=p2,
                odds={"pinnacle": (o1, o2)},
            ))
    return out


def _devig_winner(m, o):
    """Pinnacle prob of the match winner, or None if unusable."""
    if "pinnacle" not in o.odds:
        return None
    oa, ob = o.odds["pinnacle"]
    try:
        pa, pb = devig(oa, ob)
    except ValueError:
        return None
    if name_key(o.player_a) == name_key(m["winner_name"]):
        return pa
    if name_key(o.player_b) == name_key(m["winner_name"]):
        return pb
    return None


def matched_pinnacle_keys_wta(matches, years, which="closing"):
    """(tourney_id, match_num) -> Pinnacle prob of the winner.

    Mirrors run_opening_odds._matched_vb_keys: for each year in
    `years`, the odds pool is the neighbouring-year Valuebetennis
    files (year-1, year, year+1), aligned with align_matches on
    that year's matches. `matches` are the Sackmann WTA matches
    (dicts with tourney_date, winner_name, tourney_id, match_num).
    """
    odds_by_year = {}
    for year in years:
        rows = []
        for fy in (year - 1, year, year + 1):
            p = DATA_DIR / f"valuebetennis-matchs-{fy}.csv"
            if p.exists():
                rows += read_valuebetennis_csv_wta(str(p), fy, which=which)
        odds_by_year[year] = rows
    matched_keys = {}
    for year in years:
        year_matches = [m for m in matches if m["tourney_date"].year == year]
        matched, _ = align_matches(year_matches, odds_by_year[year])
        for m, o in matched:
            pw = _devig_winner(m, o)
            if pw is not None:
                matched_keys[(m["tourney_id"], m["match_num"])] = pw
    return matched_keys


def matched_pinnacle_test_wta(matches, years=(2025, 2026)):
    """Market gap for the test years: matched keys + coverage report.

    Returns (matched_keys, {year: (n_scored, n_matched, reasons)}).
    `matches` are the scored test matches (main-tour non-team).
    The odds pool per year is the neighbouring-year files.
    """
    from collections import Counter

    report = {}
    matched_keys = {}
    for year in years:
        rows = []
        for fy in (year - 1, year, year + 1):
            p = DATA_DIR / f"valuebetennis-matchs-{fy}.csv"
            if p.exists():
                rows += read_valuebetennis_csv_wta(str(p), fy, which="closing")
        year_matches = [m for m in matches if m["tourney_date"].year == year]
        matched, unmatched = align_matches(year_matches, rows)
        n_matched = 0
        for m, o in matched:
            pw = _devig_winner(m, o)
            if pw is not None:
                matched_keys[(m["tourney_id"], m["match_num"])] = pw
                n_matched += 1
        report[year] = {
            "n_scored": len(year_matches),
            "n_matched": n_matched,
            "coverage": n_matched / len(year_matches) if year_matches else 0.0,
            "unmatched_reasons": dict(Counter(r for _, r in unmatched)),
        }
    return matched_keys, report
