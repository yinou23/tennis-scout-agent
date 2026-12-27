"""WTA constants for the backtest: level mapping, tour priors, and
tournament countries.

Mirrors the ATP constants in features.py / logreg.py, but computed
from WTA data (train period 2001-2022, data/wta.db) only.

Level mapping (decided in WTA phase 3; ATP uses {A,F,G,M} as the
scored set, Davis Cup D excluded):
  W/P/PM/I/T1/T2/T3/T4/T5 -> A (regular tour)
  F -> F (WTA Finals / year-end championships)
  G -> G (Grand Slams)
  D -> D (BJK Cup / Fed Cup, team; excluded from scoring)
  O -> O (Olympics; excluded from scoring)
  WTA has no M (Masters 1000) level; WTA 1000 events are coded
  P (Premier, 2009-2020) or PM (Premier Mandatory).
Notes:
  - W is undocumented in the Sackmann dictionary but is the code
    for regular tour events: 70,079 rows, mostly pre-2000, plus
    275 rows in 2021 (Bad Homburg, Belgrade, Charleston 2,
    Chicago 1, Cleveland, Eastbourne, Parma, San Jose,
    Strasbourg) and 31 rows in 2024 (Buenos Aires 125).
  - W also codes the 2015 WTA Finals (15 rows); mapping it to A
    instead of F does not change scoring (both are in {A,F,G,M}).
  - The 2024 Buenos Aires 125 (31 validation rows, 0.6% of the
    validation set) is a WTA 125 -- the Challenger equivalent --
    but is coded W and is scored as A under this mapping. This is
    a known, quantified deviation from a strict "main tour only"
    definition, not a hidden one.

Tour priors (scripts/backtest/wta_priors.py, train 2001-2022,
both players; method validated by reproducing the ATP constants
in features.py exactly -- see wta_priors.py --check-atp):
  hold: overall 0.6481 (WTA serve is far weaker than ATP 0.7819)
  first-serve win 0.6282, second-serve win 0.4524, ace 0.0362,
  DF 0.0517, BP save 0.5417, BP conversion 0.4583,
  comeback after losing set 1: 0.1691 (ATP 0.1923).
  The hold prior is effectively 2010-2022: w_SvGms is absent
  from Sackmann WTA files before 2010 (0 rows with SvGms in
  1968-2009), so no hold data exists for the carpet era --
  Carpet falls back to the overall prior, as the ATP code does
  for an unknown surface.

Tournament countries: the ATP TOURNAMENT_COUNTRY map in
features.py is the fallback; this module adds the 127 WTA
tournament names the ATP map does not cover (verified against
the 195 distinct scored names in 2001-2024, 27,138 matches)
plus year-based tables for the moving year-end finals:
  WTA Tour Championships: 1995-2000 New York (USA), 2001 Munich
    (GER), 2002-2005 Los Angeles (USA), 2006-2007 Madrid (ESP),
    2008-2009 Doha (QAT).
  Tournament of Champions: 2009-2011 Bali (IDN), 2012-2014 Sofia
    (BUL).
  WTA Championships: 2010 Doha (QAT), 2011-2013 Istanbul (TUR).
  WTA Finals (2014-2015): Singapore (SGP).
  "Singapore" as a tournament name is SGP in every year it
  appears (regular event 1986-1990, 1994, 2025; Finals 2016-2018).
  "Japan Open" is JPN in every year (Osaka/Tokyo, same country).
"""

from features import TOURNAMENT_COUNTRY, _year_location  # noqa: E402

# --- level mapping -------------------------------------------------------
WTA_LEVEL_TO_A = {
    "W": "A", "P": "A", "PM": "A", "I": "A",
    "T1": "A", "T2": "A", "T3": "A", "T4": "A", "T5": "A",
    "F": "F", "G": "G", "D": "D", "O": "O",
}
# Scored set, same as ATP MAIN_TOUR_LEVELS, after mapping.
WTA_MAIN_TOUR_LEVELS = {"A", "F", "G", "M"}


def wta_mapped_level(level):
    """Map a WTA tourney_level code to the ATP-style code, or None."""
    if level is None:
        return None
    return WTA_LEVEL_TO_A.get(level)


# --- tour priors (train 2001-2022; see wta_priors.json) ------------------
WTA_TOUR_HOLD_OVERALL = 0.6481
WTA_TOUR_HOLD_PRIOR = {
    "Hard": 0.6511,
    "Clay": 0.6236,
    "Grass": 0.6948,
    # Carpet: no SvGms data in the carpet era -> falls back to overall.
}
WTA_POINT_SERVE_PRIOR = {
    "first": 0.6282, "second": 0.4524, "ace": 0.0362,
    "df": 0.0517, "bp_conv": 0.4583, "bp_save": 0.5417,
}
WTA_POINT_SERVE_SURFACE_PRIOR = {
    "Hard": {"first": 0.6307, "second": 0.4520, "ace": 0.0377},
    "Clay": {"first": 0.6104, "second": 0.4481, "ace": 0.0285},
    "Grass": {"first": 0.6567, "second": 0.4651, "ace": 0.0459},
    "Carpet": {"first": 0.6385, "second": 0.4490, "ace": 0.0406},
}
WTA_COMEBACK_PRIOR = 0.1691

# --- tournament countries -----------------------------------------------
# WTA names not covered by the ATP TOURNAMENT_COUNTRY map.
WTA_TOURNAMENT_COUNTRY_ADDITIONS = {
    "Miami": "USA", "Indian Wells": "USA", "Rome": "ITA",
    "Charleston": "USA", "Madrid": "ESP", "Birmingham": "GBR",
    "Cincinnati": "USA", "Strasbourg": "FRA", "Hobart": "AUS",
    "Linz": "AUT", "Toronto": "CAN", "Luxembourg": "LUX",
    "Montreal": "CAN", "Guangzhou": "CHN", "Berlin": "GER",
    "Quebec City": "CAN", "Prague": "CZE", "Monterrey": "MEX",
    "Stanford": "USA", "Pattaya": "THA", "Amelia Island": "USA",
    "Paris": "FRA", "Wuhan": "CHN", "Rabat": "MAR",
    "Bad Gastein": "AUT", "Osaka": "JPN", "Portoroz": "SLO",
    "Japan Open": "JPN", "Bali": "IDN", "'s Hertogenbosch": "NED",
    "Zurich": "SUI", "Tianjin": "CHN", "Fes": "MAR",
    "Canberra": "AUS", "Gold Coast": "AUS", "Nanchang": "CHN",
    "Baku": "AZE", "Bol": "CRO", "Guadalajara": "MEX",
    "Filderstadt": "GER", "Nurnberg": "GER", "Lausanne": "SUI",
    "Katowice": "POL", "Hua Hin": "THA", "Florianopolis": "BRA",
    "Cleveland": "USA", "Bad Homburg": "GER",
    "'s-Hertogenbosch": "NED", "Abu Dhabi": "UAE",
    "United Cup": "AUS", "Nuremberg": "GER", "Monastir": "TUN",
    "Kolkata": "IND", "Hyderabad": "IND", "Hasselt": "BEL",
    "Bangalore": "IND", "Zhengzhou": "CHN", "Philadelphia": "USA",
    "Ostrava": "CZE", "Leipzig": "GER",
    "Forest Hills": "USA", "Waikoloa": "USA", "Taipei": "TPE",
    "Sarasota": "USA", "Ponte Vedra Beach": "USA", "Oporto": "POR",
    "Oeiras": "POR", "Merida": "MEX", "Lugano": "SUI",
    "Hiroshima": "JPN", "Helsinki": "FIN", "Cluj Napoca": "ROU",
    "Bratislava": "SVK", "Austin": "USA", "Ningbo": "CHN",
    "Toronto ": "CAN",  # trailing space in the source data
    "Phillip Island Trophy": "AUS", "Guadalajara 2": "MEX",
    "Chicago 2": "USA", "Charleston 1": "USA", "Bahia": "BRA",
    "Yarra Valley Classic": "AUS", "Gippsland Trophy": "AUS",
    "s-Hertogenbosch": "NED", "Vina Del Mar": "CHI",
    "Vancouver": "CAN", "Tokyo ": "JPN",  # trailing space
    "Tenerife": "ESP", "Tallinn": "EST", "S-Hertogenbosch": "NED",
    "Rouen": "FRA", "Modena": "ITA", "Melbourne 2": "AUS",
    "Melbourne 1": "AUS", "Limoges": "FRA", "Lexington": "USA",
    "Knokke-Heist": "BEL", "Kaohsiung": "TPE", "Jurmala": "LAT",
    "Jiujiang": "CHN", "Japan Open Tokyo": "JPN", "Hua Hin 2": "THA",
    "Granby": "CAN", "Gdynia": "POL", "Courmayeur": "ITA",
    "Cluj-Napoca 2": "ROU", "Cluj-Napoca": "ROU", "Chicago 1": "USA",
    "Charleston 2": "USA", "Calvia": "ESP",
    "Buenos Aires 125": "ARG", "Biel": "SUI", "Basle": "SUI",
    "Iasi": "ROU", "Cluj-Napoca 1": "ROU", "Oklahoma City": "USA",
    "Carlsbad": "USA", "Grampians Trophy": "AUS",
    "Shenzhen Finals": "CHN", "Riyadh Finals": "KSA",
    "Guadalajara Finals": "MEX", "Fort Worth Finals": "USA",
    "Cancun Finals": "MEX",
}

# Year-based locations for the moving year-end finals, in the same
# (start_year, code) format as features._year_location.
WTA_TOUR_CHAMPIONSHIPS_LOCATIONS = [
    (1995, "USA"), (2001, "GER"), (2002, "USA"),
    (2006, "ESP"), (2008, "QAT"),
]
TOURNAMENT_OF_CHAMPIONS_LOCATIONS = [
    (2009, "IDN"), (2012, "BUL"),
]
WTA_CHAMPIONSHIPS_LOCATIONS = [
    (2010, "QAT"), (2011, "TUR"),
]


def wta_tournament_country(tourney_name, date):
    """IOC country code for a WTA tournament, or None if unverifiable.

    Rules, in order:
    - BJK Cup ties ("BJK Cup ...: XXX vs YYY" / "Fed Cup ..."):
      the host is the first-named team (same convention as the ATP
      Davis Cup rule in features.tournament_country).
    - "<City> Olympics": the ATP OLYMPIC_CITY_COUNTRY map.
    - Year-end finals: year-based tables above.
    - WTA additions map, then the ATP TOURNAMENT_COUNTRY map.
    `date` is a datetime.date (tourney_date). Unknown -> None.
    """
    from features import OLYMPIC_CITY_COUNTRY  # noqa: E402

    name = (tourney_name or "").strip()
    if name.startswith(("BJK Cup", "Fed Cup", "Federation Cup")):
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
    if name == "WTA Tour Championships" and year is not None:
        return _year_location(WTA_TOUR_CHAMPIONSHIPS_LOCATIONS, year)
    if name == "Tournament of Champions" and year is not None:
        return _year_location(TOURNAMENT_OF_CHAMPIONS_LOCATIONS, year)
    if name == "WTA Championships" and year is not None:
        return _year_location(WTA_CHAMPIONSHIPS_LOCATIONS, year)
    if name == "WTA Finals":
        return "SGP"  # 2014-2015, Singapore; only years in the data
    if name in WTA_TOURNAMENT_COUNTRY_ADDITIONS:
        return WTA_TOURNAMENT_COUNTRY_ADDITIONS[name]
    return TOURNAMENT_COUNTRY.get(name)
