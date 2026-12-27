"""Court Pace Index (CPI) for WTA shared events, from courtspeed.com.

Source: https://www.courtspeed.com/ (Court Pace Index Database
2012-2026), fetched 2026-12-08; raw page saved at
~/workspace/goals/tennis-scout-agent/hidden_files/courtspeed-20261208.html.
The table is ATP-centric (Grand Slams, Masters 1000s, ATP Finals);
only the 10 events shared with the WTA calendar are mapped
(Australian Open, Indian Wells, Miami, Madrid, Rome, Roland Garros
-> French Open, Wimbledon, Canadian Open -> Toronto/Montreal by year,
Cincinnati, US Open -> Us Open). Monte Carlo, Shanghai, Paris and
ATP Finals have no WTA equivalent and are excluded.

Coverage is thin: 107 CPI values fetched in total; on the WTA side
only 60 (tournament, year) entries. Slams are nearly all missing
(Roland Garros 2017 only, Wimbledon 2017 only, Australian Open
2017/2019/2021, US Open 2017/2020), so the pace feature is silent
for Slams in 2023-2024. Validation (2023-2024) coverage is 980/5,187
main-tour matches (18.9%); train 2012-2022 is 2,789/25,862 (10.8%).

Feature use (run_logreg_wta.py): pace_c = (CPI - 35.0) / 10.0, with
35.0 the mean of the 107 fetched CPI values; missing CPI -> 0
(neutral). The pace column is pace_c x career surface hold diff.
"""

import json
from pathlib import Path

CPI_CENTER = 35.0
CPI_SCALE = 10.0


def load_cpi_wta():
    """(tourney_name, year) -> CPI float, WTA-shared events only."""
    path = Path(__file__).resolve().parent / "wta_cpi.json"
    with open(path) as f:
        doc = json.load(f)
    out = {}
    for key, v in doc["cpi"].items():
        name, yr = key.rsplit("|", 1)
        out[(name, int(yr))] = float(v)
    return out
