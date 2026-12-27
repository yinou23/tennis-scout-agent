#!/usr/bin/env python3
"""Compute WTA tour-level prior constants from train period (2001-2022).

Mirrors the ATP constants in scripts/backtest/features.py (computed the
same way, from train-period data only, both players' service games):
hold rates overall + per surface, point-serve priors (first/second win,
ace rate) overall + per surface, double-fault rate, break-point save/
conversion rates, and the comeback prior (winner lost set 1).

Method (aggregate, matching the ATP constants): per match and player,
holds = clamp(sv_gms - (bp_faced - bp_saved)) into [0, sv_gms]; the
tour prior is sum(holds) / sum(sv_gms) over all train matches with
serve data. Point-serve priors aggregate won/in over both players.

With --check-atp, the same aggregates are computed on the ATP train
data (data/tsa.db) and printed next to the ATP constants, to validate
the method reproduces them.

Writes scripts/backtest/outputs/wta_priors.json.

Usage (repo root):
  .venv/bin/python scripts/backtest/wta_priors.py [--check-atp]
"""

import argparse
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "backtest"))
from features import _clamp_won, parse_clutch  # noqa: E402

SURFACES = ("Hard", "Clay", "Grass", "Carpet")
OUT_PATH = REPO_ROOT / "scripts" / "backtest" / "outputs" / "wta_priors.json"

MATCH_SQL = """
SELECT surface, w_sv_gms, w_bp_faced, w_bp_saved,
       l_sv_gms, l_bp_faced, l_bp_saved,
       w_ace, w_df, w_svpt, w_1st_in, w_1st_won, w_2nd_won,
       l_ace, l_df, l_svpt, l_1st_in, l_1st_won, l_2nd_won,
       score
FROM {table}
WHERE tourney_date >= '2001-01-01' AND tourney_date <= '2022-12-31'
"""


def _agg(matches):
    """Aggregate serve stats over (surface, side) rows."""
    hold = defaultdict(lambda: [0, 0])          # surface -> [holds, gms]
    first = defaultdict(lambda: [0, 0])         # surface -> [won, in]
    second = defaultdict(lambda: [0, 0])        # surface -> [won, in]
    ace = defaultdict(lambda: [0, 0])           # surface -> [aces, svpt]
    df = [0, 0]                                 # [df, svpt]
    bp = [0, 0]                                 # [saved, faced]
    comeback = [0, 0]                           # [came back, parsed]
    for (surface, wg, wbf, wbs, lg, lbf, lbs,
         wace, wdf, wsv, w1i, w1w, w2w,
         lace, ldf, lsv, l1i, l1w, l2w, score) in matches:
        for gms, bf, bs in ((wg, wbf, wbs), (lg, lbf, lbs)):
            if gms is not None and bf is not None and bs is not None:
                h = _clamp_won(gms - (bf - bs), gms)
                hold[surface][0] += h
                hold[surface][1] += gms
                hold["ALL"][0] += h
                hold["ALL"][1] += gms
        for ace_c, df_c, sv, i1, w1, w2, bf, bs in (
                (wace, wdf, wsv, w1i, w1w, w2w, wbf, wbs),
                (lace, ldf, lsv, l1i, l1w, l2w, lbf, lbs)):
            if sv is not None and sv > 0:
                if ace_c is not None:
                    ace[surface][0] += ace_c
                    ace[surface][1] += sv
                    ace["ALL"][0] += ace_c
                    ace["ALL"][1] += sv
                if df_c is not None:
                    df[0] += df_c
                    df[1] += sv
                if i1 is not None and w1 is not None and i1 > 0:
                    first[surface][0] += w1
                    first[surface][1] += i1
                    first["ALL"][0] += w1
                    first["ALL"][1] += i1
                if w2 is not None and i1 is not None and sv - i1 > 0:
                    second[surface][0] += w2
                    second[surface][1] += sv - i1
                    second["ALL"][0] += w2
                    second["ALL"][1] += sv - i1
            if bf is not None and bs is not None and bf > 0:
                bp[0] += bs
                bp[1] += bf
        if score:
            _, _, set_winners = parse_clutch(score)
            if set_winners:
                comeback[1] += 1
                if not set_winners[0]:
                    comeback[0] += 1
    out = {}
    out["hold"] = {s: (hold[s][0] / hold[s][1] if hold[s][1] else None)
                   for s in ("ALL",) + SURFACES}
    out["hold_n"] = {s: hold[s][1] for s in ("ALL",) + SURFACES}
    out["first_win"] = {s: (first[s][0] / first[s][1] if first[s][1] else None)
                        for s in ("ALL",) + SURFACES}
    out["second_win"] = {s: (second[s][0] / second[s][1] if second[s][1] else None)
                         for s in ("ALL",) + SURFACES}
    out["ace_rate"] = {s: (ace[s][0] / ace[s][1] if ace[s][1] else None)
                       for s in ("ALL",) + SURFACES}
    out["df_rate"] = df[0] / df[1] if df[1] else None
    out["bp_save"] = bp[0] / bp[1] if bp[1] else None
    out["bp_conv"] = 1.0 - out["bp_save"] if out["bp_save"] is not None else None
    out["comeback_prior"] = comeback[0] / comeback[1] if comeback[1] else None
    out["comeback_n"] = comeback[1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-atp", action="store_true")
    args = ap.parse_args()

    conn = sqlite3.connect(REPO_ROOT / "data" / "wta.db")
    wta = _agg(conn.execute(MATCH_SQL.format(table="wta_matches")))
    conn.close()
    print("WTA train 2001-2022 priors:")
    print(json.dumps(wta, indent=2))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(wta, indent=2))
    print(f"Wrote {OUT_PATH}")

    if args.check_atp:
        conn = sqlite3.connect(REPO_ROOT / "data" / "tsa.db")
        atp = _agg(conn.execute(MATCH_SQL.format(table="atp_matches")))
        conn.close()
        print("\nATP same-method aggregates vs features.py constants:")
        print(f"  hold ALL        {atp['hold']['ALL']:.4f}  (const 0.7819)")
        for s, c in (("Hard", 0.7909), ("Clay", 0.7464),
                     ("Grass", 0.8251), ("Carpet", 0.8141)):
            print(f"  hold {s:<6} {atp['hold'][s]:.4f}  (const {c})")
        print(f"  first_win ALL   {atp['first_win']['ALL']:.4f}  (const 0.7116)")
        print(f"  second_win ALL  {atp['second_win']['ALL']:.4f}  (const 0.5059)")
        print(f"  ace_rate ALL    {atp['ace_rate']['ALL']:.4f}  (const 0.0758)")
        print(f"  df_rate         {atp['df_rate']:.4f}  (const 0.0376)")
        print(f"  bp_save         {atp['bp_save']:.4f}  (const 0.6030)")
        print(f"  comeback        {atp['comeback_prior']:.4f}  (const 0.1923)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
