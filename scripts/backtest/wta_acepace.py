"""Ace-based tournament pace proxy for WTA (Tennis Abstract style).

Tennis Abstract's surface-speed rating compares the ace rate at each
tournament with the ace rates those same players produce elsewhere
(ace rate adjusted for the servers and returners at the event; tour
average 1.0, roughly 0.5 for the slowest clay to 1.5 for the fastest
hard/grass). The CPI round (courtspeed.com, see wta_cpi.py) covered
only 19.3% of validation matches and nearly no Slams, so this module
computes the same idea from our own match data, which covers far
more events.

Method (walk-forward, no leakage):
- Walk all WTA matches in (tourney_date, tourney_id, match_num)
  order, the same order as the model walk.
- Each player carries a surface-specific baseline ace rate: career
  aces / career service points on that surface, from matches already
  seen, shrunk toward the tour surface ace rate (train 2001-2022)
  with prior weight K_PRIOR = 200 service points.
- For each (tournament, year), accumulate observed aces and expected
  aces over matches with serve stats: expected = sum over both
  servers of baseline_rate(server, surface) * svpt. Baselines are
  read BEFORE the match's own update, so no within-match leakage.
- Yearly rating = 1 + (obs/exp - 1) * svpt / (svpt + K_EVENT),
  K_EVENT = 1500 service points; an event-year with < 200 service
  points gets no rating. Ratings are surface-relative by
  construction (baselines are surface-specific), so a clay event
  rating ~1.0 means "typical clay", not "slow".
- Pace for a match in (tournament, year Y) = mean of that
  tournament's yearly ratings for Y-1, Y-2, Y-3 (available ones
  only). No data from year Y itself is ever used: the current
  event's later rounds cannot inform its early rounds.
- pace_c = (pace - 1.0) / SCALE, SCALE = 0.15 (set from the observed
  distribution of prior-3 ratings; see the JSON metadata). Missing
  pace -> 0 (neutral), same convention as the CPI round.

Known limits:
- Serve stats are ~0% before 2003 (13.8% in 2003, 48.1% in 2006,
  99.9% by 2017), so no ratings exist before 2003 and early-train
  pace is neutral. Validation (2023-2024) uses 2020-2023 data at
  91-99% serve coverage.
- Same-event earlier rounds slightly raise the baselines used for
  later rounds (a player's own history, not the event outcome);
  the effect is negligible (a career baseline has hundreds of
  matches; one event adds a few).
- BJK Cup / Olympics names get ratings but are never looked up:
  the scored set excludes team events.

Feature use (run_logreg_wta.py): acepace_x_hold_diff =
pace_c x career surface hold diff (same form as the CPI round, for
comparability); acepace_x_elo_diff = pace_c x elo_diff.
"""

import datetime as _dt
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wta_load import get_wta_connection, load_matches_with_serve_wta  # noqa: E402

K_PRIOR = 200          # service points of prior weight on a player baseline
K_EVENT = 1500         # service points of shrinkage weight on an event rating
MIN_EVENT_SVPT = 200   # minimum service points for an event-year rating
PRIOR_YEARS = 3        # how many prior years of the same event to average
SCALE = 0.15           # pace_c = (pace - 1.0) / SCALE
TRAIN_YEARS = (2001, 2022)  # years used for the tour surface ace priors


def _tour_surface_ace_rates(matches):
    """Tour ace rate per surface from train years (prior only)."""
    agg = defaultdict(lambda: [0, 0])  # surface -> [aces, svpt]
    for m in matches:
        y = m["tourney_date"].year
        if y < TRAIN_YEARS[0] or y > TRAIN_YEARS[1]:
            continue
        if m["w_svpt"] is None or m["l_svpt"] is None:
            continue
        if m["w_ace"] is None or m["l_ace"] is None:
            continue
        s = m["surface"]
        agg[s][0] += (m["w_ace"] or 0) + (m["l_ace"] or 0)
        agg[s][1] += m["w_svpt"] + m["l_svpt"]
    out = {}
    for s, (a, n) in agg.items():
        out[s] = a / n if n else 0.0
    all_a = sum(a for a, _ in agg.values())
    all_n = sum(n for _, n in agg.values())
    out[None] = all_a / all_n if all_n else 0.0
    return out


def compute_acepace(matches):
    """Walk matches; return (yearly ratings, lookup, meta).

    yearly: {(tourney_name, year): {rating, raw, obs, exp, svpt,
    n_matches}}; lookup: {(tourney_name, year): pace_c} from the
    mean of up to PRIOR_YEARS prior yearly ratings.
    """
    priors = _tour_surface_ace_rates(matches)
    # (player_id, surface) -> [aces, svpt] seen so far.
    base = defaultdict(lambda: [0, 0])
    # (name, year) -> [obs_aces, exp_aces, svpt, n_matches]
    events = defaultdict(lambda: [0.0, 0.0, 0, 0])
    n_used = 0
    n_skipped_no_serve = 0
    for m in matches:
        w, l = m["winner_id"], m["loser_id"]
        s = m["surface"]
        svpt_w, svpt_l = m["w_svpt"], m["l_svpt"]
        ace_w, ace_l = m["w_ace"], m["l_ace"]
        if (svpt_w is None or svpt_l is None
                or ace_w is None or ace_l is None):
            n_skipped_no_serve += 1
        else:
            def _rate(pid):
                a, n = base[(pid, s)]
                prior = priors.get(s, priors[None])
                return (a + K_PRIOR * prior) / (n + K_PRIOR)

            exp = _rate(w) * svpt_w + _rate(l) * svpt_l
            obs = (ace_w or 0) + (ace_l or 0)
            key = (m["tourney_name"].strip(), m["tourney_date"].year)
            e = events[key]
            e[0] += obs
            e[1] += exp
            e[2] += svpt_w + svpt_l
            e[3] += 1
            n_used += 1
        # Update baselines AFTER the match is read (walk-forward).
        if svpt_w is not None and ace_w is not None:
            b = base[(w, s)]
            b[0] += ace_w or 0
            b[1] += svpt_w
        if svpt_l is not None and ace_l is not None:
            b = base[(l, s)]
            b[0] += ace_l or 0
            b[1] += svpt_l

    yearly = {}
    for (name, year), (obs, exp, svpt, n) in events.items():
        if svpt < MIN_EVENT_SVPT or exp <= 0:
            continue
        raw = obs / exp
        rating = 1.0 + (raw - 1.0) * svpt / (svpt + K_EVENT)
        yearly[(name, year)] = {
            "rating": rating, "raw": raw, "obs": obs, "exp": exp,
            "svpt": svpt, "n_matches": n,
        }

    by_name = defaultdict(dict)
    for (name, year), v in yearly.items():
        by_name[name][year] = v["rating"]
    lookup = {}
    for name, years in by_name.items():
        for year in years:
            prior = [years[y] for y in (year - 1, year - 2, year - 3)
                     if y in years]
            if prior:
                pace = sum(prior) / len(prior)
                lookup[(name, year)] = (pace - 1.0) / SCALE
    meta = {
        "k_prior_svpt": K_PRIOR,
        "k_event_svpt": K_EVENT,
        "min_event_svpt": MIN_EVENT_SVPT,
        "prior_years": PRIOR_YEARS,
        "scale": SCALE,
        "train_years_for_surface_priors": list(TRAIN_YEARS),
        "tour_surface_ace_rates": {str(k): v for k, v in priors.items()},
        "matches_used_for_ratings": n_used,
        "matches_skipped_no_serve": n_skipped_no_serve,
        "event_years_with_rating": len(yearly),
        "lookup_entries": len(lookup),
    }
    return yearly, lookup, meta


def load_acepace_wta():
    """(tourney_name, year) -> pace_c, from the precomputed table."""
    path = Path(__file__).resolve().parent / "wta_acepace.json"
    with open(path) as f:
        doc = json.load(f)
    out = {}
    for key, v in doc["lookup"].items():
        name, yr = key.rsplit("|", 1)
        out[(name, int(yr))] = float(v)
    return out


def main():
    conn = get_wta_connection()
    matches = load_matches_with_serve_wta(conn, end_year=2026)
    print(f"Matches loaded: {len(matches)}")
    yearly, lookup, meta = compute_acepace(matches)
    ratings = [v["rating"] for v in yearly.values()]
    print(f"Event-years with rating: {len(yearly)}; "
          f"lookup entries: {len(lookup)}")
    print(f"Yearly rating distribution: min={min(ratings):.3f} "
          f"p5={sorted(ratings)[len(ratings)//20]:.3f} "
          f"median={statistics.median(ratings):.3f} "
          f"mean={statistics.mean(ratings):.3f} "
          f"p95={sorted(ratings)[19*len(ratings)//20]:.3f} "
          f"max={max(ratings):.3f}")
    pcs = list(lookup.values())
    print(f"pace_c distribution: min={min(pcs):.2f} "
          f"median={statistics.median(pcs):.2f} "
          f"mean={statistics.mean(pcs):.2f} max={max(pcs):.2f}; "
          f"|pace_c|>1: {sum(1 for v in pcs if abs(v) > 1)}/{len(pcs)}")
    out = {
        "yearly": {f"{n}|{y}": v for (n, y), v in sorted(yearly.items())},
        "lookup": {f"{n}|{y}": v for (n, y), v in sorted(lookup.items())},
        "meta": meta,
    }
    path = Path(__file__).resolve().parent / "wta_acepace.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
