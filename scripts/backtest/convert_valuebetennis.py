#!/usr/bin/env python3
"""Convert Valuebetennis CSVs to Sackmann schema (qual + main-draw rows).

Data pipeline version: 1.0 (2026-12-31).

Source: https://www.valuebetennis.com/datasets/valuebetennis-matchs-YYYY.csv
(free, no key, CC BY 4.0, semicolon-separated, UTF-8+BOM, regenerated
daily with a 7-day delay on the public CSVs).

Verified round-code mapping (from the 2026 file's draw structures --
Grand Slam 128-draw qual Q1=64/Q2=32/Q3=16 and Masters 96-draw
main R128=32/R64=32/R32=16/R16=8/QF=4/SF=2/F=1; evidence in GOAL.md):
  tour code -> Sackmann round
    1  -> Q1 (first qualifying round)
    2  -> Q2 (second qualifying round; only when 3 qual rounds exist)
    3  -> final qualifying round (Q3 when code 2 is present in the
          event, else Q2). A lone code 3 (no code 1/2) is a one-round
          qual and is labelled Q1 -- see _qual_rounds().
    4,5,6,7 -> pre-QF main rounds in order of play; the round NAME
          (R128/R64/R32/R16) is fixed by the number of main rounds
          in the event (7 rounds -> R128 first; 6 -> R64; 5 -> R32;
          4 -> R16). QF/SF/F are always codes 9/10/12.
    8  -> RR (round-robin: Finals, United Cup, Laver Cup)
    9  -> QF, 10 -> SF, 12 -> F
    0, 11, 13, 14, 16, 17 -> not tour/Challenger/ITF draw rounds
          (0 = pre-qualifying, none in 2026; 13/14/16/17 = Davis
          Cup / BJK Cup ties). Excluded, logged.
  Surface: dur -> Hard, terre battue -> Clay, gazon -> Grass,
  dur interieur -> Hard, moquette interieur -> Carpet.
  Score: 'w/o' -> 'W/O'; 'ret.' -> 'RET' (mid-set partial score kept,
  between-set retirement keeps the completed sets only, TML style);
  a set '10-8' is a match tiebreak -> '[10-8]' (Sackmann's
  bracketed form; parse_score counts it as 7-6, matching the 2,421
  bracketed rows already in the Sackmann files).

Sackmann file composition (verified from the on-disk files -- the
"qual" files are really "qual + sub-tour main draw" files):
  ATP atp_matches_qual_chall_*.csv:
    tour qual (levels A/G/M, rounds Q1-Q3) + Challenger main draw
    and its qual (level C, any round) + ITF qual and main draw
    (numeric $K levels, any round; added Dec 31 2026 backfill).
  WTA wta_matches_qual_itf_*.csv:
    ITF qual and main draw (numeric $K levels, any round; qual
    added Dec 31 2026 backfill) + Challenger main draw and its
    qual (level C) + tour qual (levels G/P/PM/I, rounds Q1-Q3).
  The D4 loader (features.load_chall_qual_matches) asserts exactly
  this composition and fails loudly otherwise, so the converter
  filters to it.

Player resolution: names are resolved against the DB players tables
(data/tsa.db / data/wta.db -- authoritative, current through the
Dec 2026 TML merges) using the TML merge name logic (norm_name,
exact / norm / subsequence / reversed). New players are minted
from 900001 upward per tour (ATP and WTA are separate namespaces;
Sackmann ATP ids stop at 214635 and WTA at 270582, and TML mints
sequentially from max+1 -- 900001+ can never collide with an
upstream id). Minted ids are persisted in the player-mapping JSON
so the daily feed reuses them. If TML later adds the same player
under its own id, the mapping JSON is the reconciliation record
(remap 900xxx -> TML id); the feed itself never double-mints.

Tournament resolution: tourney ids are resolved against the DB
matches tables + the Sackmann CSVs (suffix stable across years for
a series). Unmatched tournaments mint a suffix from the lowest
free number >= 8000 (computed at runtime from DB + CSVs), persisted
in the tourney-mapping JSON. tourney_date is the Monday of the week
of the tournament's first match (TML convention; a Sunday belongs
to the following Monday), which matches the DB's tourney_date for
the same event so ChallElo interleaving works.
tourney_level: ATP Main tour -> A, Masters -> M, Grand Chelem -> G;
WTA Masters -> PM, Grand Chelem -> G, Main tour -> P (500) or I
(250) from the DB/CSV tournament map (a Main-tour event not in the
map defaults to I and is logged); Challenger -> C both tours;
ITF -> the $K tier parsed from the tournament name
(M15/M25/W15/W35/W50/W75/W100/W125).

match_num: sequential per (tourney_id) in chronological order
(match date, then qual rounds before main rounds). Unique within
a tournament; the D4 sort key only needs an int tiebreaker.

Usage:
  python3 scripts/backtest/convert_valuebetennis.py \
      --csv /tmp/vb2026.csv --year 2026 --after 2026-06-01 \
      --out-dir /tmp/vb_out [--apply]
  Without --apply: dry run (writes nothing, prints counts).
  With --apply: writes the backfill CSVs + mapping JSONs.
  The daily feed wraps this script (see the tsa-valuebetennis-feed cron).
"""
import argparse
import csv
import glob
import json
import re
import sqlite3
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ATP_DATA_DIR = Path("/home/hatch/workspace/tsa-vm/data/tennis_atp")
WTA_DATA_DIR = REPO_ROOT / "data" / "raw" / "tennis_wta"
MAP_DIR = REPO_ROOT / "data" / "raw"
PLAYER_MAP_FILE = MAP_DIR / "valuebetennis_player_map.json"
TOURNEY_MAP_FILE = MAP_DIR / "valuebetennis_tourney_map.json"

SURFACE_MAP = {
    "dur": "Hard",
    "terre battue": "Clay",
    "gazon": "Grass",
    "dur intérieur": "Hard",
    "moquette intérieur": "Carpet",
}

# Categories we convert (Davis Cup / BJK Cup and blank categories excluded).
CONVERT_CATEGORIES = {"ITF", "Challenger", "Main tour", "Grand Chelem", "Masters"}

QUAL_CODES = {"1", "2", "3"}
MAIN_CODES = {"4", "5", "6", "7", "8", "9", "10", "12"}
ROUND_LADDER = ["R128", "R64", "R32", "R16", "QF", "SF", "F"]

SACKMANN_COLS = [
    "tourney_id", "tourney_name", "surface", "draw_size", "tourney_level",
    "tourney_date", "match_num", "winner_id", "winner_seed", "winner_entry",
    "winner_name", "winner_hand", "winner_ht", "winner_ioc", "winner_age",
    "loser_id", "loser_seed", "loser_entry", "loser_name", "loser_hand",
    "loser_ht", "loser_ioc", "loser_age", "score", "best_of", "round",
    "minutes", "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon",
    "w_SvGms", "w_bpSaved", "w_bpFaced", "l_ace", "l_df", "l_svpt",
    "l_1stIn", "l_1stWon", "l_2ndWon", "l_SvGms", "l_bpSaved", "l_bpFaced",
    "winner_rank", "winner_rank_points", "loser_rank", "loser_rank_points",
]

NAME_OVERRIDES = {
    "Aleksandr Shevchenko": "Alexander Shevchenko",
    "Abdullah Shelbayh": "Abedallah Shelbayh",
    "Yunchaokete Bu": "Bu Yunchaokete",
    "Soonwoo Kwon": "Soon Woo Kwon",
    "Tung-Lin Wu": "Tung Lin Wu",
    "Chun-Hsin Tseng": "Chun Hsin Tseng",
    "Kaan Isik Kosaner": "Kaan Isak Kosaner",
    "Fares Zakaria": "Faris Zakaryia",
    "Igor Marcondes": "Igor Ribeiro Marcondes",
    # Added 2026-12-31 (loader audit -- each verified against the DB):
    # "Jeff Wolf" is J.J. Wolf (Jeffrey John Wolf, b.1998; DB 'J J Wolf',
    # id 200670, used by the DB's 2026 rows), NOT the 1965-born Jeff
    # Wolf 109404 the exact rule matched. VB's own age for the 2026
    # Wolf rows is 60.9 -- VB's age field is wrong for this player;
    # the matches are J.J. Wolf's (TML agrees, same scores).
    "Jeff Wolf": "J J Wolf",
    # "Juan Alejandro Hernandez" IS Alex Hernandez (Wikipedia: full
    # name Juan Alejandro Hernandez Serrano, b.1999-06-23, MEX, 175cm,
    # right-handed -- matches DB row 207834 exactly); the DB's 2026
    # rows use the short-name id 214631.
    "Juan Alejandro Hernandez": "Alex Hernandez",
    # "Jaume Antoni Munar Clar" IS Jaume Munar: DB rows 132769 and
    # 144719 share dob 1997-05-05 / ESP; 132769 has 0 matches, the
    # DB's matches use 144719.
    "Jaume Antoni Munar Clar": "Jaume Munar",
    # Nickname/diminutive cases (loader audit 2026-12-31): no token
    # rule can bridge a nickname, so these are explicit overrides.
    # "Cori Gauff" is Coco Gauff's real first name (DB 'Coco Gauff'
    # 221103, the only 'Gauff' in the DB); "Greetje Minnen" is the
    # diminutive of Greet Minnen (DB 213889, the only 'Minnen').
    "Cori Gauff": "Coco Gauff",
    "Greetje Minnen": "Greet Minnen",
}

# Hand-maintained aliases: (tour, normalized Valuebetennis name) ->
# Sackmann tourney_name. Only the events whose names do not match by
# city / series name need entries here.
TOURNEY_ALIASES = {
    ("atp", "national bank open montreal"): "Canada Masters",
    ("atp", "nitto atp finals turin"): "Tour Finals",
    ("atp", "next gen atp finals reggio calabria"): "Next Gen ATP Finals",
    ("atp", "french open paris"): "Roland Garros",
    ("wta", "french open paris"): "Roland Garros",
    ("wta", "wta finals"): "Riyadh Finals",
    ("wta", "national bank open toronto"): "Toronto",
    # Added 2026-12-31 (loader investigation): the base part of a
    # "Event - City" name normalizes differently from the DB name, so
    # the plain base lookup misses and the city fallback mis-assigns
    # (US Open -> the old New York Open series, suffix 0424; Paris
    # Masters -> the old plain-Paris series, suffix 2010; Queen's ->
    # a London Challenger). These aliases are keyed on the BASE name
    # (see lookup: aliases are now checked against the base too).
    # "U.S. Open" normalizes to "u s open" (norm_name turns "." into
    # a space), which never equals the DB's "us open".
    ("atp", "u s open"): "Us Open",
    ("wta", "u s open"): "Us Open",
    ("atp", "rolex paris masters"): "Paris Masters",
    ("atp", "hsbc championships"): "Queen's Club",
    ("wta", "the hsbc championships"): "Queen's Club",
    # "Japan Open - Osaka": base "japan open" otherwise hits a 2008
    # T3 ITF entry of the same name in the WTA CSV index, while the
    # current tour event is the DB's "Osaka" series (suffix 405).
    ("wta", "japan open"): "Osaka",
}

MINT_PLAYER_BASE = 900001
MINT_TOURNEY_SUFFIX_FLOOR = 8000

# ----------------------------------------------------------------------
# Mapping-fix tables (2026-12-31, from the two independent reviews of
# vb-mapping-review-20261231-itf.md; see the analytical report
# valuebetennis_2026_12_31_itf.md §4 for the 6 root-cause rules).
# These are read by the converter at runtime; nothing here is
# committed to the DBs and no locked-model constant is touched.
# ----------------------------------------------------------------------

# Rule 2: East Asian surnames banned from `firstlast` / `subseq`.
# Only exact / norm / concat / reversed may match a name whose
# (normalized) surname is in this set. The ban is one-directional
# (a wrong fuzzy match mints a new id instead of misattributing
# the matches); exact/norm matches are unaffected.
EAST_ASIAN_SURNAMES = frozenset("""
kim lee park choi jung cho wang li zhang liu chen yang huang lin wu zhou
xu yu hsu tsai chang cheng chu chou hsieh kuo lu ma peng shen su sun tang
tseng wei wen yao yeh yen zeng zhao zheng zhu guo he hu jiang jin kang
kwon shin yoon han lim moon seo song bae hwang ahn hong jang oh yoo yun
shim ha kawakami
gao fan ye yan ding cao shi cai pan deng tian dong xie fu liang luo xiao
xue yuan zou jeon jeong jo ko nam ryu son woo nguyen tran pham hoang min
""".split())

# Spanish / Portuguese surnames (paternal-surname test for rule 7):
# when a bare 2-token name matches a 3-token DB name whose middle
# token is one of these, the match drops the paternal surname and
# keeps the maternal one (Rodrigo Mendez vs Rodrigo Pacheco Mendez,
# Hugo Castello vs Hugo Palomar Castello) -- a different person.
HISPANIC_SURNAMES = frozenset("""
pacheco palomar garcia fernandez martinez sanchez rodriguez gonzalez
lopez perez torres ramirez flores rivera gomez diaz reyes morales
jimenez herrera medina castro ortiz nunez mendez guzman vargas salazar
delgado romero navarro santos silva souza costa almeida pereira
oliveira ferreira barbosa cardoso teixeira rocha moreira araujo vieira
ribeiro alves pinto correia monteiro freitas mendes cunha fonseca
marques machado santana camargo miranda vasquez aguilar mendoza
guerrero rosales ortega soto chavez rios velasquez cardenas espinoza
luna rico serrano fuentes campos vega cabrera salinas pineda rosas
mejia cardona osorio zapata cortes ibarra sandoval quintero montoya
arroyo santiago figueroa maldonado villanueva escobar suarez molina
pena carrillo dominguez vazquez acosta benitez hidalgo solano quiroz
valenzuela contreras espinosa villalobos saavedra paredes saldivar
ayala vera zuniga munoz valdes garrido sepulveda fuenzalida
""".split())

# Review corrections (2026-12-31, second review round; both
# independent reviewers agree). (tour, VB id) -> Sackmann id.
# Hand-verified identities the fixed rules must not lose, plus the
# confirmed-correct firstlast matches the tightened middle-name
# rule (word-count diff >= 2) would otherwise break -- those are
# preserved here explicitly instead of by weakening the rule:
#  - Yusuf Qaed (2->5 tokens), Daniela Teodoro Souza (3->6),
#    Julia Carvalho Farias Lima (4->6): subseq would also catch
#    them, but the override makes the identity explicit.
#  - Tomas Antonio Serrano Luis (4->2), Reshma V S S Challarapu
#    (5->2): firstlast is their only path; without the override
#    the rule would mint a duplicate id for a known player.
PLAYER_ID_OVERRIDES = {
    ("atp", "16323"): 138467,   # Marvin Bernardo Spiering
    ("wta", "44419"): 246501,   # Maria Camila Romero Vargas
    ("atp", "19380"): 122563,   # Yusuf Qaed
    ("atp", "27739"): 208867,   # Tomas Antonio Serrano Luis
    ("wta", "48368"): 257879,   # Daniela Teodoro Souza
    ("wta", "83330"): 267383,   # Julia Carvalho Farias Lima
    ("wta", "98365"): 270575,   # Reshma V S S Challarapu
    # Savanna Ly -> Savanna Ly Nguyen: the candidate-surname
    # check would block this subseq match (candidate surname
    # Nguyen), but both reviewers confirmed it correct -- the
    # query already carries its surname (Ly); the Seung-Min
    # failure mode is a surname-LESS query, not this one.
    ("wta", "25263"): 221510,   # Savanna Ly
    # Hien Pham (atp:22219): the East Asian surname rule drops
    # the old subseq match to 207573 'Hien Quang Hien Pham', but
    # it is the unique 'Hien ... Pham' row in the DB and the VB
    # name is its natural truncation (same given name + surname).
    ("atp", "22219"): 207573,   # Hien Pham
    # Darrshan Suresh Kumar (atp:77791): both reviewers confirmed
    # 207559 'Darrshan Suresh'. The DB also holds an exact-name
    # duplicate row 212578 'Darrshan Suresh Kumar' (no dob), but
    # the archive CSVs use 207559 for 32 matches (last 20260504)
    # vs 2 stale matches under 212578 (last 20231127), so 207559
    # is the live id; the tiered exact pick must not win here.
    ("atp", "77791"): 207559,   # Darrshan Suresh Kumar
    # Tiantsoa Rakotomanga Rajaonah (wta:41382): the DB holds two
    # rows for the same player; the alias path picked 266531 (0 DB
    # matches), but the Elo walk reads the DB, where only 239456
    # has matches (17, 2025-04-14..2026-05-25). Attach VB rows
    # to 239456 or her Elo splits.
    ("wta", "41382"): 239456,   # Tiantsoa Rakotomanga Rajaonah
    # Mousa Zayed (atp:1844): 'Mousa Shanan Zayed', QAT, b.1994.
    # The 5-year activity gate flip-flops on him across yearly
    # runs -- his last archive match is 2021-10-04, inside the
    # window for his early-2025 rows but one month outside it
    # for his Nov-2026 rows -- so the 2025 run upgraded his
    # minted id to 110476 while the 2026 run dropped it and
    # re-minted, splitting his Elo across years. He is the same
    # Qatari player (VB rows carry IOC QAT, 236 rows 2025-2026),
    # so pin the identity explicitly.
    ("atp", "1844"): 110476,    # Mousa Zayed
}

# Review corrections (2026-12-31, second review round): (tour, VB
# id) pairs both reviewers confirmed are a DIFFERENT person from
# the DB player the old rules matched. These must never resolve
# to a DB player -- they mint a new id. (The tightened rules
# alone would catch some of these, but not all: Jose Gabriel
# Fernandez and Mariia Makarova still match by firstlast/subseq
# under the fixed rules, so the mint is forced here.)
FORCE_MINT_PLAYERS = frozenset({
    ("wta", "113662"),  # Maria Jose Rico Sanchez
    ("atp", "62172"),   # Jose Gabriel Fernandez
    ("atp", "69832"),   # Yi Xin Gao
    ("wta", "108995"),  # Mariia Makarova
    ("atp", "49091"),   # Alex Martinez Sanz
    ("atp", "91103"),   # Ricardo Ramos Vargas
    ("atp", "92018"),   # Joel Santiago Navarro
    ("atp", "92025"),   # Rodrigo Mendez
    ("atp", "110206"),  # Hugo Castello
})

# Rule 1.5 / §1.5 whitelist: (tour, VB id) pairs whose fuzzy match
# the analytical report verified as correct. The new restrictions
# (rules 1-3) are skipped for these ids so the fix does not break
# a known-good match. Keyed by VB id (strings, as in the CSVs).
PLAYER_WHITELIST = frozenset({
    ("atp", "1292"), ("atp", "4"), ("atp", "12525"), ("atp", "11450"),
    ("atp", "2792"), ("atp", "72188"),
    ("wta", "5025"), ("wta", "9005"), ("wta", "13536"), ("wta", "1824"),
    ("wta", "11363"), ("wta", "13723"), ("wta", "93831"), ("wta", "506"),
})

# Rule 5 alias_map: (tour, normalized VB name) -> DB name. Married
# names and common name differences the token rules cannot bridge.
# Every target was verified to exist in the DB players table
# (2026-12-31); targets that do NOT exist are deliberately absent:
#  - "Sanhui Shin" -> "San Hui Shin": no such DB row (report §2.1
#    said "大概率为" -- it is not there), so it mints.
#  - "Daria Lopatetska" -> report §2.1 says "Daria Lopatetskaya"
#    but the DB has no such name; the only Lopatetskaya is
#    "Dasha Lopatetskaya" 221114 (Dasha = diminutive of Daria),
#    so the alias points there instead.
#  - "Raluca Georgiana Serban" -> report §1.5 says "Raluca Serban"
#    but the DB has no such name; the main id is "Raluka Serban"
#    213779 (spelling Raluka), the DUPE row being 260420.
#  - "Nikita Mashtakov" -> "Mykyta Mashtakov" 200125 (Nikita/Mykyta
#    are the same name; the report only said "核对拼写变体").
#  - "Dj Bennett" -> "D J Bennett" 263974 (report:核对 "D.J. Bennett").
#  NOT aliased (insufficient evidence, left to mint + human review):
#  Illya Beloborodko, Pawel Juszczak, Matthew Hulme (-> Matt Hulme
#  has 0 DB matches, so the activity gate would block it anyway),
#  Daria Mishina (-> Valeria Mishina is a different first name),
#  Caroline Werner (no Caroline Werner in the DB),
#  Yannick Theodor Alexandrescou -> "Yannick Alexandrescou" 212960
#  IS aliased (the report's "存疑" is resolved: the DB row exists,
#  b.2008-01-10).
ALIAS_MAP = {
    ("atp", "thiago moura monteiro"): "Thiago Monteiro",
    ("atp", "jason murray kubler"): "Jason Kubler",
    ("atp", "mukund sasikumar"): "Sasi Kumar Mukund",
    ("atp", "santiago rodriguez taverna"): "Santiago Fa Rodriguez Taverna",
    ("atp", "alafia ayeni"): "Olukayode Alafia Damina Ayeni",
    ("atp", "murkel dellien"): "Murkel Alejandro Dellien Velasco",
    ("atp", "paulo saraiva dos santos"): "Paulo Andre Saraiva Dos Santos",
    ("atp", "manas manoj dhamne"): "Manas Dhamne",
    ("atp", "nikita mashtakov"): "Mykyta Mashtakov",
    ("atp", "yannick theodor alexandrescou"): "Yannick Alexandrescou",
    ("wta", "kateryna volodko"): "Kateryna Bondarenko",
    ("wta", "miriam skoch"): "Miriam Kolodziejova",
    ("wta", "maria herazo"): "Maria Fernanda Herazo Gonzalez",
    ("wta", "karman kaur thandi"): "Karman Thandi",
    ("wta", "guiomar zuleta de reales"): "Guiomar Maristany Zuleta De Reales",
    ("wta", "tiphanie lemaitre"): "Tiphanie Fiquet",
    ("wta", "patcharin cheapchadej"): "Patcharin Cheapchandej",
    # NOT aliased: the report's §2.1 "Aneta Kucmova -> Aneta
    # Laboutkova (married name)" is overturned -- VB lists
    # Laboutkova (wta:17152) and Kucmova (wta:15459) as two
    # concurrently active players in the same draws, playing each
    # other 3x in 2026 (Altenkirchen 2026-02-17 match 913186,
    # Trnava 2026-02-23 match 915040, Trnava 2026-11-17 match
    # 1014783). Merging them made winner==loser 216186 and
    # aborted verification. Kucmova is not in the Sackmann DB,
    # so she mints a new id (as the pre-fix map had her, 900026).
    ("wta", "daria lopatetska"): "Dasha Lopatetskaya",
    ("wta", "joelle steur"): "Joelle Lilly Sophie Steur",
    ("wta", "anastasiia sobolieva"): "Anastasiya Soboleva",
    ("wta", "tara wuerth"): "Tara Wurth",
    ("wta", "yara bartashevich"): "Yaroslava Bartashevich",
    ("wta", "johanne svendsen"): "Johanne Christine Svendsen",
    ("wta", "tiantsoa rakotomanga rajaonah"):
        "Tiantsoa Sarah Rakotomanga Rajaonah",
    ("wta", "raluca georgiana serban"): "Raluka Serban",
    ("wta", "raluca georgiana"): "Raluka Serban",
    ("wta", "dj bennett"): "D J Bennett",
}

# Rule 6 / §3.1 tourney overrides: (tour, normalized VB name or base
# name) -> Sackmann suffix. Checked before the cache and before the
# index lookup; a corrected-20261231 cache entry still wins.
# Suffixes verified against the DB/CSVs 2026-12-31. Two corrections
# to the analytical report, verified, NOT applied as written:
#  - Guadalajara WTA 500 is suffix **2075**, not 2076: 2025-2075 is
#    'Guadalajara' level P (27 matches); 2025-2076 is 'Colina 125'
#    level C. Applying 2076 would have merged the 500 into the
#    Colina 125 series.
#  - Rome WTA is suffix **709** ("2026-0709" in the report is the
#    zero-padded rendering of 709; the stored id is 2026-709).
# 2026 equivalents use the same suffixes (suffix is stable per
# series; the year prefix comes from the event season). Toronto
# 2026 is played in Montreal but keeps suffix 421 (Canada Masters).
TOURNEY_OVERRIDES = {
    ("atp", "bnp paribas open"): 404,
    ("atp", "bnp paribas open indian wells"): 404,
    ("atp", "miami open"): 403,
    ("atp", "miami open miami"): 403,
    ("atp", "monte carlo rolex masters"): 410,
    ("atp", "monte carlo rolex masters monte carlo"): 410,
    ("atp", "mutua madrid open"): 1536,
    ("atp", "mutua madrid open madrid"): 1536,
    ("atp", "internazionali bnl ditalia"): 416,
    ("atp", "internazionali bnl ditalia rome"): 416,
    ("atp", "cinch championships"): 311,
    ("atp", "cinch championships london"): 311,
    ("atp", "hsbc championships"): 311,
    ("atp", "hsbc championships london"): 311,
    ("atp", "national bank open"): 421,
    ("atp", "national bank open toronto"): 421,
    ("atp", "national bank open montreal"): 421,
    ("atp", "cincinnati open"): 422,
    ("atp", "cincinnati open cincinnati"): 422,
    ("wta", "asb classic"): 1049,
    ("wta", "asb bank classic"): 1049,
    ("wta", "asb classic auckland"): 1049,
    ("wta", "asb bank classic auckland"): 1049,
    ("wta", "mutua madrid open"): 1038,
    ("wta", "mutua madrid open madrid"): 1038,
    ("wta", "internazionali bnl ditalia"): 709,
    ("wta", "internazionali bnl ditalia rome"): 709,
    ("wta", "guadalajara open akron"): 2075,
    ("wta", "guadalajara open akron guadalajara"): 2075,
    # WTA 125 with a sponsor name that the city+level lookup cannot
    # disambiguate: "Oeiras Open CETO" is the week of 2026-04-20,
    # the "Oeiras 125 Outdoor 2" series (suffix 1159), NOT the
    # "Oeiras 125" series (1106, week of 2026-04-13, the Ladies
    # Open). Verified by event-week Monday match.
    ("wta", "oeiras open ceto"): 1159,
    ("wta", "oeiras open ceto oeiras"): 1159,
}

# (tour, VB tournoi_id) -> full tourney_id. Only for events whose
# season year differs from the first-row-date year: the Canberra
# 125's 2025 edition is played 2024-12-31..2025-01-04 but its
# Sackmann id is 2025-2096 (tourney_date Monday 20241230, id year
# 2025). A suffix-only override would build 2024-2096.
TOURNEY_OVERRIDES_BY_ID = {
    ("wta", "14002"): "2025-2096",
}

# WTA 500 level overrides: (tour, normalized VB full name) -> level.
# Queen's Club women 2025 ("LTA London Championships - London") is
# a NEW event (no archive series) so it mints, but it is a WTA 500
# (P), not a 250 (I, the converter's Main-tour default).
TOURNEY_LEVEL_OVERRIDES = {
    ("wta", "lta london championships london"): "P",
}

# Many-to-one blocklist (rule 4): {(tour, vb_id)} whose fuzzy
# resolution collided on one Sackmann id. Written by the pre-pass
# (many_to_one_prepass.py) from BOTH years' CSVs before the
# --apply runs; blocklisted ids mint directly instead of resolving.
MANY_TO_ONE_FILE = MAP_DIR / "valuebetennis_many_to_one.json"


def _load_many_to_one():
    """Load the rule-4 blocklist written by the pre-pass
    (many_to_one_prepass.py): {"entries": ["wta:105548", ...]}.
    Also accepts a plain list of "genre:vb_id" strings or [g, v]
    pairs. Missing or malformed file -> empty set (no blocking)."""
    try:
        with open(MANY_TO_ONE_FILE, encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            data = data.get("entries", [])
        out = set()
        for item in data:
            if isinstance(item, str) and ":" in item:
                g, v = item.split(":", 1)
                out.add((g, v))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                out.add((str(item[0]), str(item[1])))
        return out
    except (OSError, ValueError):
        return set()


def norm_name(n):
    n = unicodedata.normalize("NFKD", n or "")
    n = "".join(c for c in n if not unicodedata.combining(c))
    return " ".join(
        n.lower().replace("-", " ").replace("'", "").replace(".", " ").split()
    )


# --- Mapping-fix helpers (2026-12-31, rules 1/2/5/6) -------------------

def middle_names_compatible(qtok, ctok):
    """Firstlast middle-name rule: the middle tokens (all but first
    and last) of one name must be a subset of the other's.
    'Maria Jose Escobar Gonzalez' must NOT firstlast-match 'Maria
    Fernanda Herazo Gonzalez' (review: 错了 -- middle-name
    conflict), while 'Danielle Rose Collins' -> 'Danielle Collins'
    still matches (empty middle is a subset of any middle).

    Second-review tightening (2026-12-31):
    - Word-count difference >= 2 is forbidden: a 4-word name must
      not firstlast-match a 2-word name ('Maria Jose Rico Sanchez'
      -> 'Maria Sanchez' dropped both a given name AND the
      paternal surname). Five confirmed-correct diff>=2 matches
      (Yusuf Qaed, Tomas Antonio Serrano Luis, Daniela Teodoro
      Souza, Julia Carvalho Farias Lima, Reshma V S S Challarapu)
      are preserved explicitly in PLAYER_ID_OVERRIDES instead of
      by weakening this rule.
    - When one side is a bare 2-token name (no middle name) and
      the other side's middle token is a Spanish/Portuguese
      surname, the match drops the paternal surname while keeping
      the maternal one ('Rodrigo Mendez' vs 'Rodrigo Pacheco
      Mendez', 'Hugo Castello' vs 'Hugo Palomar Castello') and is
      forbidden. The 2-token restriction matters: a 3+-token query
      already attests surname structure ('Marta Reboredo
      Montesdeoca' -> 'Marta Garcia Reboredo Montesdeoca' is
      confirmed correct and stays allowed)."""
    if abs(len(qtok) - len(ctok)) >= 2:
        return False
    qmid = set(qtok[1:-1]) if len(qtok) >= 2 else set()
    cmid = set(ctok[1:-1]) if len(ctok) >= 2 else set()
    if not qmid or not cmid:
        if len(qtok) == 2 or len(ctok) == 2:
            if (qmid or cmid) & HISPANIC_SURNAMES:
                return False
        return True
    return qmid <= cmid or cmid <= qmid


def parse_disambiguation_suffix(name):
    """(clean_name, constraint) for a VB name carrying a
    disambiguation suffix (rule 1).

    Suffixes: a trailing "2" / "- 2" (a second same-named player),
    "(YYYY)" (birth year), "(XXX)" (nationality). The constraint is
    ('two', None) | ('year', 'YYYY') | ('ioc', 'XXX') | None.
    The clean name is the name with the suffix stripped, for
    matching; the constraint is enforced per-candidate in resolve().
    """
    raw = (name or "").strip()
    m = re.search(r"-\s*2\s*$", raw)
    if m:
        return raw[:m.start()].strip(), ("two", None)
    m = re.search(r"\b2\s*$", raw)
    if m:
        return raw[:m.start()].strip(), ("two", None)
    m = re.search(r"\((\d{4})\)\s*$", raw)
    if m:
        return raw[:m.start()].strip(), ("year", m.group(1))
    m = re.search(r"\(([A-Z]{3})\)\s*$", raw)
    if m:
        return raw[:m.start()].strip(), ("ioc", m.group(1))
    return raw, None


def fold_duplicate_tokens(normed):
    """Fold a duplicated VB name string (rule 5 pre-cleaning):
    "A B A B" -> "A B", and drop a consecutively repeated
    TRAILING token ("Paxton O'Shea O'Shea" -> "Paxton O'Shea").
    Only the trailing repeat is folded: a doubled GIVEN name at
    the front is genuine, not a duplication artifact -- "Jing
    Jing Lu" is a real player, and folding it to "Jing Lu"
    breaks her norm match to 201582 (2026-12-31: the fuzzy
    cache drop exposed this; she wrongly minted 901943).
    """
    toks = normed.split()
    if len(toks) >= 2 and len(toks) % 2 == 0:
        half = len(toks) // 2
        if toks[:half] == toks[half:]:
            toks = toks[:half]
    if len(toks) >= 2 and toks[-1] == toks[-2]:
        toks = toks[:-1]
    return " ".join(toks)


def folded_norm(normed):
    """Diacritic-transliteration fold (rule 5): ue->u, oe->o, ae->a,
    so "Wuerth" matches "Wurth" and "Roehrich" matches "Rohrich".
    Applied as a FALLBACK pass only (plain matching first), so it
    can only add matches, never override a plain one.
    """
    s = normed
    s = s.replace("ue", "u").replace("oe", "o").replace("ae", "a")
    return s


def is_dirty_player_name(name):
    """(is_dirty, reason) for rule 5's minting block: empty strings,
    "Unknown Player", "Xxx" placeholders, single-token names, and
    names containing "/" (doubles pairs). Dirty names may still
    resolve by exact/norm to a DB player, but must never mint a
    new id. The check runs on the cleaned (suffix-stripped,
    dup-folded) name.
    """
    n = (name or "").strip()
    if not n:
        return True, "empty"
    # Raw token count BEFORE norm_name() turns hyphens into spaces:
    # "Jean-Baptiste" is a single hyphenated given name with no
    # surname -- one raw token -- and must be caught here, not
    # split into 2 tokens by normalization and escape.
    if len(n.split()) < 2:
        return True, "single-token"
    nn = fold_duplicate_tokens(norm_name(n))
    if not nn:
        return True, "empty"
    if nn == "unknown player" or "unknown" in nn.split():
        return True, "unknown-player"
    if "xxx" in nn.split():
        return True, "xxx-placeholder"
    if "/" in n:
        return True, "doubles-pair"
    if len(nn.split()) < 2:
        return True, "single-token"
    return False, ""


def expected_tourney_levels(genre, cat, vb_name):
    """Levels a Sackmann archive hit must have for this VB event
    (rule 6). A hit at any other level is a different series in
    the same city/name and must not lend its suffix. WTA Main tour
    cannot distinguish 500 (P) from 250 (I) by category, so both
    are accepted.
    """
    if cat == "Challenger":
        tier = itf_level_from_name(vb_name)
        if tier:
            return ["C"] if tier == "125" else [tier]
        return ["C"]
    if cat == "ITF":
        tier = itf_level_from_name(vb_name)
        return [tier] if tier else ["15"]
    if cat == "Main tour":
        return ["A"] if genre == "atp" else ["P", "I"]
    if cat == "Masters":
        # The Finals are Masters-category events whose archive
        # level is "F", not M/PM (2025-808 / 2026-808 'Riyadh
        # Finals', 2025/2026-0605 'Tour Finals' are all level F
        # in the DBs). Without F here the lookup rejects the only
        # correct hit and the event mints -- exposed when the
        # stale padded cache entry (2025-0808) is dropped.
        return ["M", "F"] if genre == "atp" else ["PM", "F"]
    if cat == "Grand Chelem":
        return ["G"]
    return []


def tourney_monday(d):
    """Monday of the week of d; a Sunday belongs to the following Monday
    (the TML merge convention, matching the DB's tourney_date)."""
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d - timedelta(days=d.weekday())


def norm_score(s):
    """Valuebetennis score -> Sackmann score.

    'w/o' -> 'W/O'; 'ret.' -> 'RET' (mid-set partial score kept,
    between-set retirement keeps the completed sets only, TML style);
    a set '10-8' is a match tiebreak -> '[10-8]'. The score is
    winner-first in both sources.
    """
    s = (s or "").strip()
    if s.lower() == "w/o":
        return "W/O"
    retired = bool(re.search(r"ret\.?\s*$", s, flags=re.I))
    if retired:
        s = re.sub(r"\s*ret\.?\s*$", "", s, flags=re.I).strip()
    # A default ('def.') is recorded as 'DEF' (the DB convention).
    if re.search(r"\bdef\.?\s*$", s, flags=re.I):
        s = re.sub(r"\s*def\.?\s*$", "", s, flags=re.I).strip()
        s = (s + " DEF").strip()
    toks = []
    for tok in s.split():
        core = tok.split("(")[0]
        if "-" in core:
            try:
                a, b = core.split("-", 1)
                ga, gb = int(a), int(b)
            except ValueError:
                toks.append(tok)
                continue
            if ga >= 10 or gb >= 10:
                toks.append(f"[{ga}-{gb}]")
                continue
        toks.append(tok)
    out = " ".join(toks)
    if retired:
        out = (out + " RET").strip()
    return out


def qual_round_map(codes_present):
    """Map Valuebetennis qual codes present in one event to Q labels.

    Code 3 is always the FINAL qualifying round: Q3 when code 2 is
    also present (3-round qual, e.g. Slams), else Q2 (2-round qual).
    A lone code 3 (no code 1/2) is a one-round qual -> Q1.
    """
    codes = set(codes_present)
    if codes == {"1", "2", "3"}:
        return {"1": "Q1", "2": "Q2", "3": "Q3"}
    if codes == {"1", "3"}:
        return {"1": "Q1", "3": "Q2"}
    if codes == {"1", "2"}:
        return {"1": "Q1", "2": "Q2"}
    if codes == {"2", "3"}:
        return {"2": "Q2", "3": "Q3"}
    if codes == {"1"}:
        return {"1": "Q1"}
    if codes == {"3"}:
        return {"3": "Q1"}
    if codes == {"2"}:
        return {"2": "Q1"}
    return {c: "Q1" for c in codes}


def main_round_map(codes_present, code_counts=None):
    """Map Valuebetennis main-draw codes present in one event to labels.

    Codes 9/10/12 are always QF/SF/F; code 8 is RR. Codes 4-7 are the
    pre-QF rounds in order of play. Their names are anchored BACKWARD
    from the lowest fixed round present (9 -> QF rung, 10 -> SF, 12
    -> F): the pre-QF codes fill consecutive rungs ending just below
    it. Anchoring on the COUNT of codes present (the old rule) mislabels
    whenever a round's matches are missing from the VB file -- e.g.
    Guadalajara 2026 has no SF (code 10) rows at all, so the old rule
    counted 4 main codes and called R32 'R16' and R16 'QF'.
    With no fixed code present (event still in progress in the VB
    file), fall back to the first pre-QF code's row count (a full
    R128 round has 64 matches, R64 32, R32 16, R16 8), else the old
    count rule.
    """
    codes = sorted(set(codes_present), key=int)
    out = {}
    pre = [c for c in codes if c in ("4", "5", "6", "7")]
    fixed = [c for c in codes if c in ("9", "10", "12")]
    if fixed:
        anchor_rung = {"9": 4, "10": 5, "12": 6}[min(fixed, key=int)]
        start = anchor_rung - len(pre)
        for i, c in enumerate(pre):
            rung = start + i
            out[c] = ROUND_LADDER[rung] if 0 <= rung < 4 else "QF"
    elif pre and code_counts:
        n = code_counts.get(pre[0], 0)
        if n >= 48:
            start = 0  # R128
        elif n >= 24:
            start = 1  # R64
        elif n >= 12:
            start = 2  # R32
        elif n >= 6:
            start = 3  # R16
        else:
            start = 4  # QF
        for i, c in enumerate(pre):
            rung = start + i
            out[c] = ROUND_LADDER[rung] if rung < 4 else "QF"
    else:
        n_main = len([c for c in codes if c in MAIN_CODES])
        if n_main >= 7:
            start = 0  # R128
        elif n_main == 6:
            start = 1  # R64
        elif n_main == 5:
            start = 2  # R32
        elif n_main == 4:
            start = 3  # R16
        else:
            start = 4  # QF (tiny draw; pre codes should not exist)
        for i, c in enumerate(pre):
            rung = start + i
            out[c] = ROUND_LADDER[rung] if rung < 4 else "QF"
    if "8" in codes:
        out["8"] = "RR"
    if "9" in codes:
        out["9"] = "QF"
    if "10" in codes:
        out["10"] = "SF"
    if "12" in codes:
        out["12"] = "F"
    return out


def _set_complete(a, b, has_tiebreak, is_match_tb, set_target):
    """Is 'a-b' a completed set? A set counts only when someone
    actually won it: a tiebreak was played, a match tiebreak reached
    10, or the leader reached the set target (6 normally, 4 at the
    Next Gen Finals) with the required margin. An INCOMPLETE final
    set -- the retirement set ('2-6 0-4 ret.', '6-3 6-7(6) 1-4
    ret.') or a truncated score ('5-7 2-5') -- must NOT count:
    counting it flags legitimate retirements as flipped winners."""
    if is_match_tb:
        return max(a, b) >= 10 and abs(a - b) >= 2
    if has_tiebreak:
        return True
    if set_target == 4:
        return max(a, b) == 4 and abs(a - b) >= 1
    return (max(a, b) >= 6 and abs(a - b) >= 2) or \
        (max(a, b) == 7 and min(a, b) == 6)


def score_sets_won(score, set_target=6):
    """(winner_sets, loser_sets) from a Sackmann-style score, or None.

    Only COMPLETED sets count (see _set_complete). '[10-8]' match
    tiebreak counts as a set. 'W/O' / 'DEF' and unparseable scores
    carry no set information -> None.
    """
    s = (score or "").strip()
    if not s or s in ("W/O", "DEF"):
        return None
    wsets = lsets = 0
    for tok in s.split():
        if tok in ("RET", "DEF"):
            continue
        is_match_tb = tok.startswith("[")
        has_tb = "(" in tok
        core = tok.split("(")[0].strip("[]")
        if "-" not in core:
            continue
        try:
            a, b = core.split("-", 1)
            ga, gb = int(a), int(b)
        except ValueError:
            continue
        if not _set_complete(ga, gb, has_tb, is_match_tb, set_target):
            continue
        if ga > gb:
            wsets += 1
        elif gb > ga:
            lsets += 1
    if wsets == 0 and lsets == 0:
        return None
    return wsets, lsets


def score_winner_verdict(score, best_of, set_target=6):
    """'ok' | 'drop' | 'warn' for a converted row's score.

    'drop': the score is a COMPLETE match the named winner lost --
    the loser has won enough completed sets to take the match (2 in
    best-of-3, 3 in best-of-5) while the winner has fewer. The source
    flipped winner/loser; the row must not reach the CSVs. Verified
    case 2026-12-31: VB Next Gen RR 'Moise Kouame d. Rei Sakamoto
    3-4(4) 2-4 1-4' -- Kouame won 0 sets; TML has Sakamoto winning
    4-3(4) 4-2 4-1.
    'warn': the named winner trails in completed sets but the match
    is not complete -- legitimate when the loser retired (the winner
    is whoever did not retire), or VB dropped the retirement marker.
    Kept, but logged for review.
    'ok': everything else. Retirements where the winner leads (or
    is tied) in completed sets are 'ok', not warnings.
    """
    s = (score or "").strip()
    if not s or s in ("W/O", "DEF"):
        return "ok"
    sets = score_sets_won(s, set_target)
    if sets is None:
        return "ok"
    wsets, lsets = sets
    needed = 3 if str(best_of) == "5" else 2
    if lsets >= needed and wsets < lsets:
        return "drop"
    if wsets < lsets:
        return "warn"
    return "ok"


# ----------------------------------------------------------------------
# Player resolution
# ----------------------------------------------------------------------

class PlayerIndex:
    """Name index over one tour's DB players table, with the TML merge
    resolve logic (exact / norm / subsequence / reversed)."""

    def __init__(self, db_path, players_table, matches_table,
                 extra_match_glob=None, genre=None):
        self.genre = genre  # 'atp' / 'wta'; drives ALIAS_MAP lookup.
        self.by_exact = defaultdict(list)
        self.by_norm = defaultdict(list)
        self.by_token = defaultdict(set)  # token -> norm-name keys
        self.by_firstlast = defaultdict(list)
        self.by_tokenset = defaultdict(list)
        self.by_first2joined = defaultdict(list)
        self.info = {}  # pid -> (first, last, hand, dob, ioc, height)
        self.used_ids = set()
        self.match_count = Counter()
        self.last_match = {}  # pid -> last match date 'YYYYMMDD'
        self.ambiguous = []  # (name, method, candidate pids, picked pid)
        con = sqlite3.connect(db_path)
        for pid, fn, ln, hand, dob, ioc, ht in con.execute(
            "SELECT player_id, first_name, last_name, hand, dob, ioc, "
            f"height_cm FROM {players_table}"
        ):
            full = f"{fn} {ln}".strip()
            # Rule 4: Sackmann "DUPE " rows are deprecated duplicates
            # (e.g. WTA 260420 'DUPE Raluca Georgiana Serban'); never
            # index them, so no VB name can resolve to one.
            if full.startswith("DUPE "):
                continue
            self.by_exact[full].append(pid)
            nk = norm_name(full)
            self.by_norm[nk].append(pid)
            for tok in nk.split():
                self.by_token[tok].add(nk)
            ntok = nk.split()
            if len(ntok) >= 2:
                self.by_firstlast[(ntok[0], ntok[-1])].append(pid)
            self.by_tokenset[tuple(sorted(ntok))].append(pid)
            if len(ntok) >= 3:
                self.by_first2joined[(ntok[0] + ntok[1],
                                      ntok[-1])].append(pid)
            self.info[pid] = (fn, ln, hand, dob, ioc, ht)
        for col in ("winner_id", "loser_id"):
            for (pid,) in con.execute(
                f"SELECT DISTINCT {col} FROM {matches_table} "
                "WHERE tourney_date >= '2025-01-01'"
            ):
                self.used_ids.add(pid)
            for pid, n in con.execute(
                f"SELECT {col}, COUNT(*) FROM {matches_table} "
                f"GROUP BY {col}"
            ):
                self.match_count[pid] += n
            # Last match date per player (rule 3 activity gate).
            # tourney_date is 'YYYY-MM-DD' in the DBs.
            for pid, d in con.execute(
                f"SELECT {col}, MAX(tourney_date) FROM {matches_table} "
                f"GROUP BY {col}"
            ):
                if d:
                    key = str(d).replace("-", "")
                    if key > self.last_match.get(pid, ""):
                        self.last_match[pid] = key
        con.close()
        # Activity also counts sub-tour matches, which live only in
        # the archive qual CSVs (a player who only ever played
        # Challenger/ITF has 0 DB main-draw matches). Converter
        # output files (*_valuebetennis.csv) are excluded: they
        # carry this converter's own (possibly wrong) ids and would
        # self-certify activity for a misattributed id.
        if extra_match_glob:
            for f in sorted(glob.glob(extra_match_glob)):
                if f.endswith("_valuebetennis.csv"):
                    continue
                with open(f, newline="", encoding="utf-8") as fh:
                    for r in csv.DictReader(fh):
                        d = (r.get("tourney_date") or "").strip()
                        if len(d) != 8 or not d.isdigit():
                            continue
                        for col in ("winner_id", "loser_id"):
                            try:
                                pid = int(r.get(col) or 0)
                            except (TypeError, ValueError):
                                continue
                            if not pid:
                                continue
                            if d > self.last_match.get(pid, ""):
                                self.last_match[pid] = d
                            # Same usage signal as the DB scan: a
                            # sub-tour-only player's live id must win
                            # _pick over a stale firstlast duplicate
                            # ('Mia Celeste Brayotta' exact 270187,
                            # last match 20250922 in the qual CSVs,
                            # vs firstlast 267474, last match 2024).
                            if d >= "20250101":
                                self.used_ids.add(pid)
                            self.match_count[pid] += 1

    def _collect(self, raw, nn, allow_fuzzy=True):
        """Candidate pids for one name, across all rules.
        Returns {pid: first method that found it}. `raw` is the
        display name (for the exact index, keyed on raw "First
        Last"); `nn` is the normalized, dup-folded form. The East
        Asian surname ban (rule 2) is enforced here: a name whose
        surname is East Asian never collects `subseq` / `firstlast`
        hits.
        """
        cands = {}

        def add(ids, method):
            for pid in (ids or []):
                cands.setdefault(pid, method)

        if raw:
            add(self.by_exact.get(raw), "exact")
        add(self.by_norm.get(nn), "norm")
        ntok = nn.split()
        if len(ntok) >= 2 and allow_fuzzy:
            east_asian = ntok[-1] in EAST_ASIAN_SURNAMES
            pref = []
            # Only keys sharing at least one token with the query can
            # match by prefix/subsequence; the token index cuts the
            # scan from ~70k keys to a handful.
            cand_keys = set()
            for tok in ntok:
                cand_keys |= self.by_token.get(tok, set())
            for key in cand_keys:
                c = self.by_norm[key]
                ktok = key.split()
                # Candidate-surname check (rule 2, second review):
                # a DB name whose SURNAME is East Asian never
                # subseq-matches, even when the query carries no
                # surname at all ('Seung Min' -> 'Seung Min Lee').
                if ktok and ktok[-1] in EAST_ASIAN_SURNAMES:
                    continue
                if key.startswith(nn + " ") or nn.startswith(key + " "):
                    pref.extend(c)
                    continue
                for i in range(len(ktok) - len(ntok) + 1):
                    if ktok[i:i + len(ntok)] == ntok:
                        pref.extend(c)
                        break
                else:
                    for i in range(len(ntok) - len(ktok) + 1):
                        if ntok[i:i + len(ktok)] == ktok:
                            pref.extend(c)
                            break
            if not east_asian:
                add(pref, "subseq")
            # reversed (name/surname swapped): 'Ye Chen' -> 'Chen Ye'.
            rev_nn = " ".join([ntok[-1]] + ntok[:-1])
            if raw:
                rev_raw = " ".join([raw.split()[-1]] + raw.split()[:-1])
                add(self.by_exact.get(rev_raw)
                    or self.by_norm.get(rev_nn), "reversed")
            else:
                add(self.by_norm.get(rev_nn), "reversed")
            if not east_asian:
                # first+last token (middle-name rule): 'Bianca Vanessa
                # Andreescu' -> 'Bianca Andreescu'. The middle names
                # must be compatible (see middle_names_compatible):
                # 'Maria Jose Escobar Gonzalez' must NOT match 'Maria
                # Fernanda Herazo Gonzalez' (review: 错了).
                for pid in self.by_firstlast.get((ntok[0], ntok[-1])) \
                        or []:
                    fn, ln, *_ = self.info.get(pid, ("",) * 6)
                    ctok = norm_name(f"{fn} {ln}".strip()).split()
                    # Candidate-surname check (rule 2, second
                    # review): same as subseq above -- a DB name
                    # whose surname is East Asian never
                    # firstlast-matches a surname-less query.
                    if ctok and ctok[-1] in EAST_ASIAN_SURNAMES:
                        continue
                    if middle_names_compatible(ntok, ctok):
                        cands.setdefault(pid, "firstlast")
            # token-set (reordered tokens): 'Noma Akugue Noha' ->
            # 'Noma Noha Akugue'.
            add(self.by_tokenset.get(tuple(sorted(ntok))), "tokenset")
            # concatenated first name ('Yexin Ma' -> 'Ye Xin Ma'):
            # a 2-token query whose first token is a DB name's first
            # two tokens joined, or the reverse.
            if len(ntok) == 2:
                add(self.by_first2joined.get((ntok[0], ntok[1])),
                    "concat")
            elif len(ntok) >= 3:
                add(self.by_firstlast.get((ntok[0] + ntok[1], ntok[-1])),
                    "concat")
        return cands

    def _suffix_ok(self, pid, clean_nn, constraint):
        """Rule 1: does this candidate satisfy the VB name's
        disambiguation suffix? Year must equal dob[:4], nationality
        must equal ioc, a "2" must not resolve to the same-name
        original player."""
        if constraint is None:
            return True
        kind, val = constraint
        fn, ln, _hand, dob, ioc, _ht = self.info.get(pid, ("",) * 6)
        if kind == "year":
            return bool(dob) and dob[:4] == val
        if kind == "ioc":
            return (ioc or "") == val
        if kind == "two":
            return norm_name(f"{fn} {ln}".strip()) != clean_nn
        return True

    def _activity_ok(self, pid, ref_date):
        """Rule 3: for a 2025-2026 fuzzy match, the DB player must
        not be born before 1980 and must have a match within the
        last 5 years. A player with no recorded match at all fails
        (a stub row cannot be verified as the 2025-2026 player).
        ref_date None -> dob gate only."""
        fn, ln, _hand, dob, _ioc, _ht = self.info.get(pid, ("",) * 6)
        if dob and dob < "1980-01-01":
            return False
        if ref_date is None:
            return True
        try:
            thresh = ref_date.replace(year=ref_date.year - 5)
        except ValueError:
            thresh = ref_date.replace(year=ref_date.year - 5, day=28)
        last = self.last_match.get(pid, "")
        return bool(last) and last >= thresh.strftime("%Y%m%d")

    def resolve(self, name, ref_date=None, whitelisted=False,
                fuzzy_ok=True):
        """Return (pid, method) or (None, 'unresolved').

        Candidates are collected across ALL rules (exact, norm,
        subsequence, reversed, first+last, token-set, concatenated
        first name) and _pick disambiguates by current usage
        (2025+ matches, then most matches, then lowest id).
        First-rule-wins was WRONG here: a long VB name
        ('Taylor Harry Fritz') subseq-matched a different person
        ('Harry Fritz', b.1951) while the real player ('Taylor
        Fritz') only matches by first+last -- and subseq fired
        first. Likewise an exact hit can be a stale duplicate row:
        'Chak Lam Coleman Wong' exactly matches a 1-match 2024 row
        while the DB's live id is 'Coleman Wong' (51 matches).

        2026-12-31 fix (rules 1/2/3/5): the name is pre-cleaned
        (disambiguation suffix stripped, duplicated strings folded);
        the alias_map is checked first; East Asian surnames never
        collect subseq/firstlast; every candidate must satisfy the
        suffix constraint; fuzzy candidates must pass the
        age/activity gate for 2025-2026 rows. A whitelisted VB id
        skips the new-rule filters. If the plain pass finds
        nothing, a diacritic-folded pass (ue->u, oe->o, ae->a)
        is tried. Dirty names (fuzzy_ok=False) only try
        exact/norm and never mint (enforced by the caller).
        """
        clean, constraint = parse_disambiguation_suffix(name)
        db_name = NAME_OVERRIDES.get(name)
        if db_name is None:
            db_name = NAME_OVERRIDES.get(clean, clean)
        nn = fold_duplicate_tokens(norm_name(db_name))
        # Alias map (rule 5): hand-verified married-name / variant
        # mappings. The target is a DB name, so it resolves by
        # exact; _pick disambiguates duplicate rows of that name.
        # The Rule 1 disambiguation-suffix constraint is checked
        # BEFORE the alias returns (second review §5): an alias
        # must not bind a suffixed name ('Maria Herazo 2') to the
        # original player's id. A filtered-out alias falls through
        # to the normal collection below.
        if self.genre is not None:
            alias = ALIAS_MAP.get((self.genre,
                                   fold_duplicate_tokens(norm_name(db_name))))
            if alias is not None:
                ids = self.by_exact.get(alias) or \
                    self.by_norm.get(norm_name(alias))
                if ids:
                    ids = [pid for pid in ids
                           if self._suffix_ok(pid, nn, constraint)]
                if ids:
                    picked = self._pick(sorted(ids), db_name)
                    return picked, "alias"
        cands = self._collect(db_name, nn, allow_fuzzy=fuzzy_ok)
        if not cands:
            folded = folded_norm(nn)
            if folded != nn:
                cands = self._collect(None, folded, allow_fuzzy=fuzzy_ok)
        if not cands:
            return None, "unresolved"
        if not whitelisted:
            cands = {pid: m for pid, m in cands.items()
                     if self._suffix_ok(pid, nn, constraint)}
            if ref_date is None or ref_date.year >= 2025:
                # norm is exempt from the activity gate, like exact
                # (second review §6): a hyphen/apostrophe/case-only
                # difference (McDonald/Mcdonald, O'Connell/Oconnell)
                # must not mint a 900xxx id just because the DB
                # player has no match records yet.
                cands = {pid: m for pid, m in cands.items()
                         if m in ("exact", "norm")
                         or self._activity_ok(pid, ref_date)}
        if not cands:
            return None, "unresolved"
        picked = self._pick(cands, db_name)
        return picked, cands[picked]

    # Match-method tiers for _pick (second review §1): an exact /
    # norm candidate that is legal must never lose to a subseq /
    # firstlast candidate with more matches ('Maria Camila Romero
    # Vargas' picked subseq 214713 over exact 246501). Within a
    # tier, live usage (2025+ matches) wins, then most matches,
    # then lowest id -- the old ordering, which stays correct
    # inside a tier ('Taylor Harry Fritz': subseq 'Harry Fritz'
    # vs firstlast 'Taylor Fritz' are both tier 2, and the live
    # id wins on usage).
    _PICK_TIER = {"exact": 0, "norm": 0,
                  "concat": 1, "reversed": 1, "tokenset": 1,
                  "subseq": 2, "firstlast": 2}

    def _pick(self, cands, name, method=None):
        # cands is {pid: method} from resolve(), or a plain list of
        # pids from the alias path (all one tier there).
        if isinstance(cands, dict):
            items = list(cands.items())
        else:
            items = [(p, method or "exact") for p in cands]
        picked = sorted(
            items,
            key=lambda it: (self._PICK_TIER.get(it[1], 2),
                            0 if it[0] in self.used_ids else 1,
                            -self.match_count.get(it[0], 0),
                            it[0]))[0][0]
        if len(items) > 1:
            self.ambiguous.append(
                (name, method, sorted(p for p, _m in items), picked))
        return picked


# ----------------------------------------------------------------------
# Tournament resolution
# ----------------------------------------------------------------------

def strip_tid(t):
    parts = t.split("-")
    if len(parts) == 2 and parts[1].isdigit():
        return f"{parts[0]}-{int(parts[1])}"
    return t


class TourneyIndex:
    """Tournament index from the DB matches tables + the Sackmann CSVs.

    Keys are normalized tournament names; values are (tourney_id,
    tourney_name, tourney_level, draw_size). The DB is the source of
    truth for current events; the CSVs cover Challenger/ITF history.
    """

    def __init__(self, db_path, matches_table, csv_glob):
        self.by_name = {}  # norm name -> dict
        # Rule 6 secondary key: (norm name/city key, level) -> dict.
        # For each key+level the MOST RECENT series wins (greatest
        # tourney_id year, then greatest suffix): a city that hosted
        # several series at one level (e.g. Cali 125: 1065 in 2023,
        # 1110 from 2024) resolves to the current one, and a city
        # with both a tour event and a 125 (Guadalajara P 2075 vs
        # Guadalajara 125 C 2098) is disambiguated by level instead
        # of whichever entry the plain name index happened to keep.
        self.by_city_level = {}
        self.by_suffix = {}  # numeric suffix -> most recent series entry
        self.used_suffixes = set()
        con = sqlite3.connect(db_path)
        for tid, tname, tlvl, dsz in con.execute(
            f"SELECT tourney_id, tourney_name, tourney_level, draw_size "
            f"FROM {matches_table} GROUP BY tourney_id"
        ):
            self.used_suffixes.add(_suffix(tid))
            self._add(norm_name(tname), tid, tname, tlvl, dsz)
            # city-after-dash variant ('National Bank Open - Montreal')
            if " - " in tname:
                self._add(norm_name(tname.split(" - ", 1)[1]), tid, tname, tlvl, dsz)
        con.close()
        for f in sorted(glob.glob(csv_glob)):
            # Skip converter-generated output files: they carry the
            # converter's own (possibly wrong) tourney IDs and would
            # self-reinforce a mis-assignment on the next run -- an
            # exact full-name hit on our own prior output short-circuits
            # the alias/base logic. Only genuine Sackmann archive CSVs
            # belong in the index. (2026-12-31: this is what kept
            # 'The HSBC Championships - London' -> 8042 and
            # 'WTA Finals - Indian Wells' -> 8155 after the alias fix.)
            if f.endswith("_valuebetennis.csv"):
                continue
            with open(f, newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    self.used_suffixes.add(_suffix(r["tourney_id"]))
                    self._add(norm_name(r["tourney_name"]), r["tourney_id"],
                              r["tourney_name"], r["tourney_level"],
                              r.get("draw_size") or "")
                    # 'Aix-en-Provence CH' -> 'aix en provence' variant
                    nm = r["tourney_name"]
                    if nm.endswith(" CH"):
                        self._add(norm_name(nm[:-3]), r["tourney_id"],
                                  nm, r["tourney_level"], r.get("draw_size") or "")
        # DB wins over CSVs on name collisions (more current).
        con = sqlite3.connect(db_path)
        for tid, tname, tlvl, dsz in con.execute(
            f"SELECT tourney_id, tourney_name, tourney_level, draw_size "
            f"FROM {matches_table} GROUP BY tourney_id"
        ):
            self._add(norm_name(tname), tid, tname, tlvl, dsz, force=True)
            if " - " in tname:
                self._add(norm_name(tname.split(" - ", 1)[1]), tid, tname,
                          tlvl, dsz, force=True)
        con.close()

    def _add(self, key, tid, tname, tlvl, dsz, force=False):
        if force or key not in self.by_name:
            self.by_name[key] = {"tourney_id": tid, "tourney_name": tname,
                                 "tourney_level": tlvl, "draw_size": dsz}
        self._add_city(key, tid, tname, tlvl, dsz)
        suf = _suffix(tid)
        if suf is not None:
            m = re.match(r"^(\d{4})-", tid or "")
            year = int(m.group(1)) if m else 0
            cur = self.by_suffix.get(suf)
            if cur is None or year > cur["_year"]:
                self.by_suffix[suf] = {"tourney_id": tid,
                                       "tourney_name": tname,
                                       "tourney_level": tlvl,
                                       "draw_size": dsz,
                                       "_year": year}

    def _add_city(self, key, tid, tname, tlvl, dsz):
        m = re.match(r"^(\d{4})-", tid or "")
        year = int(m.group(1)) if m else 0
        suf = _suffix(tid)
        suf = suf if suf is not None else 0
        ck = (key, tlvl)
        cur = self.by_city_level.get(ck)
        if cur is None or (year, suf) > (cur["_year"], cur["_suffix"]):
            self.by_city_level[ck] = {"tourney_id": tid,
                                      "tourney_name": tname,
                                      "tourney_level": tlvl,
                                      "draw_size": dsz,
                                      "_year": year, "_suffix": suf}

    def lookup(self, genre, vb_name, year=None, expect_levels=None):
        """Resolve a Valuebetennis tournament name to a Sackmann entry.

        Returns the dict or None. Matching: alias table, exact
        normalized name, the part before a ' - <city>' suffix
        ('Boss Open - Stuttgart' -> 'Boss Open', then the city
        'Stuttgart'), city-only, ' Challenger' / ' CH' stripping,
        and tier-prefix stripping ('M15 Ahmedabad' -> 'Ahmedabad').
        NOTE: the dash split uses the RAW name -- norm_name()
        turns hyphens into spaces, so a normalized key never
        contains ' - '.
        `year` is the event season (from the VB row date); the
        city fallback uses it for a recency guard (see below).
        `expect_levels` (rule 6) is the list of Sackmann levels
        this event may match (from its VB category/name). When
        given, every hit -- alias, base, stripped, tier-prefix --
        must carry one of those levels, and the city fallback is
        the level-aware (city, level) lookup instead of the old
        recency-based one: a WTA 125 in Guadalajara must never
        borrow the Guadalajara 500's suffix (2025-2075), and a
        W100 must never borrow the local 125's suffix.
        """
        def level_ok(hit):
            return hit is not None and (
                expect_levels is None
                or hit["tourney_level"] in expect_levels)

        key = norm_name(vb_name)
        alias = TOURNEY_ALIASES.get((genre, key))
        if alias:
            hit = self.by_name.get(norm_name(alias))
            if level_ok(hit):
                return hit
        hit = self.by_name.get(key)
        if level_ok(hit):
            return hit
        base = city = None
        if " - " in vb_name:
            base, city = vb_name.split(" - ", 1)
        if base:
            # Check aliases against the BASE name too: the full-key
            # alias above misses "Event - City" names (e.g. the
            # ("wta", "wta finals") alias never fired for
            # "WTA Finals - Indian Wells"). Added 2026-12-31.
            alias = TOURNEY_ALIASES.get((genre, norm_name(base)))
            if alias:
                hit = self.by_name.get(norm_name(alias))
                if level_ok(hit):
                    return hit
            hit = self.by_name.get(norm_name(base))
            if level_ok(hit):
                return hit
        # Challenger: 'Abidjan 1 Challenger' -> 'Abidjan 1 CH' key
        stripped = re.sub(r"\s+challenger$", "", key)
        if stripped != key:
            hit = self.by_name.get(stripped + " ch")
            if level_ok(hit):
                return hit
            hit = self.by_name.get(stripped)
            if level_ok(hit):
                return hit
        # ITF / WTA 125: strip tier prefix ('M15 Ahmedabad' -> 'Ahmedabad')
        # The hit's level must EQUAL the event's tier (W125 -> 'C'):
        # a W100 in a city with a 125 series must not resolve to the
        # 125's suffix (the old "C or numeric" test allowed exactly
        # that cross-series borrow).
        m = re.match(r"^[mw]\d+\s+(.*)$", key)
        if m:
            tier = itf_level_from_name(vb_name)
            want = "C" if tier == "125" else tier
            hit = self.by_name.get(m.group(1))
            if hit is not None and hit["tourney_level"] == want:
                return hit
            return None
        if city:
            if expect_levels is not None:
                # Rule 6 secondary key: city + level. For a WTA 125
                # try the numbered/venue variants first ('Antalya
                # 125 1' for 'Megasaray Hotels Open 1', 'Oeiras 125
                # Indoor 1' for 'Oeiras 1 Jamor Indoor'), then the
                # plain 'City 125', then the bare city at each
                # expected level. No recency fallback: a miss mints
                # (safe) instead of borrowing another series' id.
                cn = norm_name(city)
                num = None
                if base:
                    mnum = re.search(r"\b(\d+)\b", base)
                    if mnum:
                        num = mnum.group(1)
                indoor = bool(base and "indoor" in base.lower())
                cand_keys = []
                if "C" in expect_levels:
                    if num and indoor:
                        cand_keys.append((cn + f" 125 indoor {num}", "C"))
                    if num:
                        cand_keys.append((cn + f" 125 {num}", "C"))
                    if indoor:
                        cand_keys.append((cn + " 125 indoor", "C"))
                    cand_keys.append((cn + " 125", "C"))
                for lvl in expect_levels:
                    cand_keys.append((cn, lvl))
                for ck in cand_keys:
                    hit = self.by_city_level.get(ck)
                    if hit is not None:
                        return hit
                return None
            # City fallback (legacy, only when no level is known):
            # accept a match only if (a) its level is Challenger
            # ('C') or a numeric ITF tier, or (b) its tourney_id
            # year is within 2 years of the event season.
            # Unrestricted, this matched the CITY of a tour event
            # to a different (older/smaller) series in that city --
            # "New York" (US Open) -> the defunct New York Open
            # (suffix 0424, last id 2020), "Paris" (Paris Masters)
            # -> the old plain-Paris series (suffix 2010, last id
            # 1977). Tour-level events have distinctive names; a
            # city alone never identifies one UNLESS the city key
            # resolves to the current series in that city -- e.g.
            # "Tokyo" -> the DB's own current 'Tokyo' entry
            # (2026-329), which is how the ATP Japan Open ('Japan
            # Open Tennis Championships - Tokyo') was matched in
            # the original backfill. The recency guard keeps that
            # legitimate case while rejecting the stale series: bad
            # hits carry old-year ids (1977/2000/2019/2020), good
            # ones the current season.
            hit = self.by_name.get(norm_name(city))
            if hit:
                if (hit["tourney_level"] == "C"
                        or hit["tourney_level"].isdigit()):
                    return hit
                if year is not None:
                    m = re.match(r"^(\d{4})-", hit["tourney_id"] or "")
                    if m and abs(int(m.group(1)) - int(year)) <= 2:
                        return hit
        return None


def _suffix(tid):
    parts = (tid or "").split("-")
    if len(parts) == 2 and parts[1].isdigit():
        return int(parts[1])
    return None


def itf_level_from_name(vb_name):
    """Parse the $K tier from an ITF / 125 tournament name."""
    m = re.search(r"\b[MW](15|25|35|50|75|100|125)\b", vb_name or "", flags=re.I)
    if m:
        return m.group(1)
    return None


def _itf_name_keys(name):
    """Normalized name keys for matching a VB ITF event against the
    futures files: the full normalized name and the part before a
    ' - <city>' suffix (mirrors TourneyIndex.lookup's full/base
    forms; no city-only key -- two events can share a city)."""
    keys = []
    if not name:
        return keys
    keys.append(norm_name(name))
    if " - " in name:
        keys.append(norm_name(name.split(" - ", 1)[0]))
    return keys


def assign_itf_ids(rows, genre, tourney_index, tourney_map, stats, log):
    """Pre-assign Sackmann long-form tourney_ids to ITF events (both tours).

    Long-form ids are 'YYYY-<W|M>-ITF-<IOC>-<YYYY>-<NNN>' where NNN is a
    per-(year, IOC) sequence shared by every ITF event in that
    country that year. Sequences are assigned in chronological
    order of first match date, starting above the highest sequence
    already in the archive. The IOC comes from the matched archive
    entry (same tournament name); an event with no archive match
    gets no long-form id here and falls back to a numeric id in
    _resolve_tourney. Assigned ids are persisted in tourney_map
    (keyed by VB tournoi_id) so re-runs are stable.

    ATP (added Dec 31 2026, ITF backfill): the futures files
    (atp_matches_futures_YYYY.csv) already hold the main draw of
    2025/2026 ITF events under long-form ids, so a batch event
    whose main draw is in the SAME-YEAR futures file reuses that
    exact id (matched by event-week Monday + normalized name) --
    qual and main draw share one id instead of the event being
    duplicated under a minted numeric id. An event with no
    same-year futures entry mints a fresh long-form id with a
    sequence above the highest already used for that (year, IOC)
    in the futures + qual files, so it can never collide with a
    futures id. WTA keeps the original behaviour (fresh sequence
    above the archive max; the archive qual files already contain
    the main draw, so fresh sequences cannot collide with them).
    """
    letter = "W" if genre == "wta" else "M"
    if genre == "wta":
        seq_files = sorted(glob.glob(
            str(WTA_DATA_DIR / "wta_matches_qual_itf_*.csv")))
    else:
        seq_files = sorted(glob.glob(
            str(ATP_DATA_DIR / "atp_matches_qual_chall_*.csv"))) + \
            sorted(glob.glob(
                str(ATP_DATA_DIR / "atp_matches_futures_*.csv")))
    # Highest sequence already in the archive, per (year, IOC).
    # The IOC is the 3-letter code after 'W-ITF-' (or 'M-ITF-');
    # the sequence part is a 3-digit number in current files but
    # '01A'-style in pre-2020 files, so the IOC regex does not
    # constrain the tail.
    max_seq = {}
    id_re = re.compile(rf"^(\d{{4}})-{letter}-ITF-([A-Z]{{3}})-\d{{4}}-(\d+)$")
    for f in seq_files:
        with open(f, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                m = id_re.match(r["tourney_id"] or "")
                if m:
                    k = (m.group(1), m.group(2))
                    max_seq[k] = max(max_seq.get(k, 0), int(m.group(3)))
    # ATP only: same-year futures entries by (event-week Monday,
    # normalized name) -> tourney_id, so a batch event reuses the
    # exact id its main draw already has. Futures tourney_date is
    # the event-week Monday (YYYYMMDD).
    futures_by_week_name = {}
    if genre == "atp":
        years = {r["date"][:4] for r in rows if r["genre"] == genre}
        for y in sorted(years):
            f = ATP_DATA_DIR / f"atp_matches_futures_{y}.csv"
            if not f.exists():
                continue
            with open(f, newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    tid = r["tourney_id"] or ""
                    if not id_re.match(tid):
                        continue
                    wk = (r.get("tourney_date") or "").strip()
                    if not wk:
                        continue
                    for nm in _itf_name_keys(r["tourney_name"]):
                        futures_by_week_name.setdefault((wk, nm), tid)
    # ITF events in this batch, in chronological order. An event
    # qualifies by name (a tier prefix: M15/M25/W15/W25/W35/W50/
    # W75/W100) OR by VB category ITF -- Valuebetennis puts W35+
    # events in the 'Challenger' category, so the category alone
    # does not identify ITF events.
    events = defaultdict(list)
    for r in rows:
        if r["genre"] == genre and (
                r["categorie"] == "ITF"
                or re.search(r"\b[WM](15|25|35|50|75|100)\b",
                             r["tournoi"] or "")):
            events[event_key(r)].append(r)
    ordered = sorted(events.items(),
                     key=lambda kv: min(x["_date"] for x in kv[1]))
    for ek, ev in ordered:
        vb_name, vb_tid = ev[0]["tournoi"], ev[0]["tournoi_id"]
        key = f"{genre}:{vb_tid}"
        if key in tourney_map:
            continue
        year = ev[0]["date"][:4]
        # ATP: reuse the same-year futures id when the main draw
        # of this event is already there (same week + same name).
        # The week is the MAIN-draw week: futures tourney_date is
        # the Monday of the main-draw week, but ITF qual routinely
        # starts the Saturday before (e.g. qual Sat May 17, main
        # Tue May 20 -> futures week May 19, while
        # Monday-of-first-qual-match is May 12, the PREVIOUS
        # event's week). Matching on the qual week collapsed
        # consecutive weekly events in the same city into one id
        # (verified Dec 31 2026: 8 conflicting duplicates in the
        # 2025 dry run, all same-pair rematches a week apart).
        # Events with no main-draw rows in the file fall back to
        # the first-match week; a miss there just falls through
        # to fresh-minting below (safe, never a wrong reuse).
        if genre == "atp":
            main_dates = [x["_date"] for x in ev
                          if x["tour"] in MAIN_CODES]
            first_main = min(main_dates) if main_dates else \
                min(x["_date"] for x in ev)
            wk = tourney_monday(first_main).strftime("%Y%m%d")
            tid = None
            for nm in _itf_name_keys(vb_name):
                cand = futures_by_week_name.get((wk, nm))
                if cand and cand.startswith(f"{year}-M-ITF-"):
                    tid = cand
                    break
            if tid:
                tier = itf_level_from_name(vb_name) or "15"
                tlevel = "C" if tier == "125" else tier
                tourney_map[key] = {"tourney_id": tid,
                                    "tourney_name": vb_name,
                                    "tourney_level": tlevel, "draw_size": "",
                                    "source": "itf-long-form-reuse",
                                    "vb_name": vb_name}
                stats["tourney_itf_longform"] += 1
                log.setdefault("tourney_itf_longform", []).append(
                    (vb_name, tid))
                continue
        hit = tourney_index.lookup(
            genre, vb_name, ev[0]["date"][:4],
            expected_tourney_levels(genre, ev[0]["categorie"], vb_name))
        ioc = None
        if hit:
            m = re.match(rf"^\d{{4}}-{letter}-ITF-([A-Z]{{3}})-",
                         hit["tourney_id"] or "")
            if m:
                ioc = m.group(1)
        if ioc is None:
            continue  # numeric fallback in _resolve_tourney
        k = (year, ioc)
        seq = max_seq.get(k, 0) + 1
        max_seq[k] = seq
        tid = f"{year}-{letter}-ITF-{ioc}-{year}-{seq:03d}"
        tier = itf_level_from_name(vb_name) or "15"
        tlevel = "C" if tier == "125" else tier
        tourney_map[key] = {"tourney_id": tid, "tourney_name": vb_name,
                            "tourney_level": tlevel, "draw_size": "",
                            "source": "itf-long-form", "vb_name": vb_name}
        stats["tourney_itf_longform"] += 1
        log.setdefault("tourney_itf_longform", []).append((vb_name, tid))


# ----------------------------------------------------------------------
# Conversion
# ----------------------------------------------------------------------

def load_vb_rows(csv_path, after=None, before=None):
    """Read a Valuebetennis CSV; return rows with parsed dates."""
    rows = []
    with open(csv_path, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh, delimiter=";"):
            d = r["date"][:10]
            if after and d < after:
                continue
            if before and d > before:
                continue
            r["_date"] = date.fromisoformat(d)
            rows.append(r)
    return rows


def event_key(r):
    return (r["genre"], r["tournoi_id"], r["tournoi"])


def in_qual_file_scope(genre, categorie, tour_code, round_label):
    """Whether this row belongs in the Sackmann qual file for the tour.

    ATP: tour qual (A/G/M, Q1-Q3) + Challenger qual+main (C, any
    round) + ITF qual+main (numeric tiers, any round). WTA: ITF
    qual+main (numeric tiers, any round), Challenger qual+main (C),
    tour qual (G/P/PM/I, Q1-Q3).
    """
    is_qual = tour_code in QUAL_CODES
    if categorie == "Challenger":
        return True
    if categorie in ("Main tour", "Masters", "Grand Chelem"):
        return is_qual
    if categorie == "ITF":
        # ITF qual + main draw, both tours (backfill Dec 31 2026:
        # WTA ITF qual was missing from 2025 on; ATP ITF was
        # missing entirely from the qual feed). Numeric $K levels
        # pass the D4 loading gate outright.
        return True
    return False


def convert_rows(rows, genre, player_index, tourney_index, player_map,
                 tourney_map, mint_state, stats, log, blocklist=None):
    """Convert one tour's rows to Sackmann-schema dicts.

    player_map / tourney_map: persistent dicts keyed by VB id / VB
    (genre, tournoi_id); mint_state holds the next free player id
    and the next free tourney suffix per tour.
    Returns (qual_rows, main_rows, skipped_rows).
    """
    # Group by event (VB tournoi_id + name) for per-event round maps.
    events = defaultdict(list)
    for r in rows:
        if r["genre"] != genre:
            continue
        events[event_key(r)].append(r)

    qual_rows, main_rows = [], []
    for ek, ev in sorted(events.items()):
        cat = ev[0]["categorie"]
        if cat not in CONVERT_CATEGORIES:
            stats["skip_category"] += len(ev)
            continue
        codes = {r["tour"] for r in ev}
        code_counts = Counter(r["tour"] for r in ev)
        qmap = qual_round_map(codes & QUAL_CODES)
        mmap = main_round_map(codes & MAIN_CODES, code_counts)
        round_map = {**qmap, **mmap}
        # Structural check: the main-draw ladder must be contiguous
        # and no round may exceed its draw maximum. A gap (QF present,
        # SF absent, F present) means the VB file is missing a whole
        # round's matches for this event -- the round labels above it
        # are still anchored correctly by main_round_map, but the
        # event is incomplete in the source. Logged, not fatal.
        main_labels = Counter(round_map[r["tour"]] for r in ev
                              if r["tour"] in MAIN_CODES)
        ladder = ["R128", "R64", "R32", "R16", "QF", "SF", "F"]
        present = [x for x in ladder if main_labels.get(x)]
        maxn = {"R128": 64, "R64": 32, "R32": 16, "R16": 8,
                "QF": 4, "SF": 2, "F": 1}
        problems = []
        if present:
            idx = [ladder.index(x) for x in present]
            if idx != list(range(min(idx), max(idx) + 1)):
                problems.append(f"ladder gap {present}")
        for rnd, n in main_labels.items():
            if rnd in maxn and n > maxn[rnd]:
                problems.append(f"{rnd}={n}>max{maxn[rnd]}")
        if problems:
            stats["round_ladder_warn"] = stats.get("round_ladder_warn", 0) + 1
            log.setdefault("round_ladder_warn", []).append(
                (ev[0]["tournoi"], dict(main_labels), "; ".join(problems)))
        # Only resolve/mint a tournament id if the event has at
        # least one row we will actually convert (otherwise an
        # ATP ITF-only event would burn a minted suffix for nothing).
        convertible = [r for r in ev
                       if r["tour"] in round_map
                       and (in_qual_file_scope(genre, cat, r["tour"],
                                               round_map[r["tour"]])
                            or (cat in ("Main tour", "Masters",
                                        "Grand Chelem")
                                and r["tour"] in MAIN_CODES))]
        if not convertible:
            stats["skip_scope"] += len(ev)
            continue
        # Resolve the tournament once per event.
        tid, tname, tlevel, dsz = _resolve_tourney(
            genre, ev, tourney_index, tourney_map, mint_state, stats, log)
        if tid is None:
            stats["skip_tourney_unresolved"] += len(ev)
            continue
        # tourney_date: Monday of the week of the first match.
        first = min(r["_date"] for r in ev)
        tdate = tourney_monday(first).strftime("%Y%m%d")
        # Per-event match numbering: chronological, qual before main.
        order = sorted(ev, key=lambda r: (r["_date"],
                      0 if r["tour"] in QUAL_CODES else 1, r["tour"],
                      r["match_id"]))
        for i, r in enumerate(order, start=1):
            code = r["tour"]
            if code not in round_map:
                stats["skip_round_code"] += 1
                log.setdefault("skip_round_code", []).append(
                    (r["tournoi"], r["tour"], r["date"]))
                continue
            to_qual = in_qual_file_scope(genre, cat, code, round_map[code])
            to_main = (cat in ("Main tour", "Masters", "Grand Chelem")
                       and code in MAIN_CODES)
            if not to_qual and not to_main:
                stats["skip_scope"] += 1
                continue
            row = _convert_row(r, genre, tid, tname, tlevel, dsz, tdate,
                               i, round_map[code], player_index,
                               player_map, mint_state, stats, log,
                               blocklist=blocklist)
            if row is None:
                continue
            # Score sanity: a row whose score is a complete match the
            # named winner lost is a flipped winner/loser in the
            # source -- drop it, log loudly. Retirements and
            # incomplete scores where the winner trails are kept but
            # logged (the winner is whoever did not retire; VB
            # sometimes drops the retirement marker). Next Gen sets
            # are first to 4 games, so the set target is 4 there.
            set_target = 4 if "next gen" in (r["tournoi"] or "").lower() \
                else 6
            verdict = score_winner_verdict(row["score"], row["best_of"],
                                           set_target)
            if verdict == "drop":
                stats["skip_score_winner_mismatch"] = \
                    stats.get("skip_score_winner_mismatch", 0) + 1
                log.setdefault("skip_score_winner_mismatch", []).append(
                    (r["tournoi"], r["date"], row["winner_name"],
                     row["loser_name"], row["round"], row["score"]))
                continue
            if verdict == "warn":
                stats["score_winner_warn"] = \
                    stats.get("score_winner_warn", 0) + 1
                log.setdefault("score_winner_warn", []).append(
                    (r["tournoi"], r["date"], row["winner_name"],
                     row["loser_name"], row["round"], row["score"]))
            if to_qual:
                qual_rows.append(row)
            else:
                main_rows.append(row)
    return qual_rows, main_rows


def _mint_suffix(mint_state):
    """Next free numeric tourney suffix (>= 8000, not used anywhere)."""
    s = mint_state["next_suffix"]
    while s in mint_state["used_suffixes"]:
        s += 1
    mint_state["next_suffix"] = s + 1
    mint_state["used_suffixes"].add(s)
    return s


def _resolve_tourney(genre, ev, tourney_index, tourney_map, mint_state,
                     stats, log):
    """Resolve one event to (tourney_id, tourney_name, level, draw_size)."""
    vb_name = ev[0]["tournoi"]
    vb_tid = ev[0]["tournoi_id"]
    cat = ev[0]["categorie"]
    key = f"{genre}:{vb_tid}"
    year = ev[0]["date"][:4]
    expect = expected_tourney_levels(genre, cat, vb_name)
    level_ov = TOURNEY_LEVEL_OVERRIDES.get((genre, norm_name(vb_name)))
    cached = tourney_map.get(key)
    # Rule 6 overrides take precedence over a stale cached entry
    # (a minted/collision id must not survive the fix) -- except a
    # corrected-20261231 entry, which is hand-verified and wins.
    if cached is not None and \
            cached.get("source") == "corrected-20261231":
        return (cached["tourney_id"], cached["tourney_name"],
                cached["tourney_level"], cached.get("draw_size", ""))
    ov_tid = TOURNEY_OVERRIDES_BY_ID.get((genre, str(vb_tid)))
    ov_suffix = None
    if ov_tid is None:
        ov_suffix = TOURNEY_OVERRIDES.get((genre, norm_name(vb_name)))
        if ov_suffix is None and " - " in vb_name:
            ov_suffix = TOURNEY_OVERRIDES.get(
                (genre, norm_name(vb_name.split(" - ", 1)[0])))
    if ov_tid is not None or ov_suffix is not None:
        if ov_tid is not None:
            tid = ov_tid
        else:
            # Archive's own suffix format, verbatim (second review
            # §2): the archive stores Rome WTA as 709 but Indian
            # Wells as 0404 -- the suffix string comes from the
            # archive hit, never rebuilt with :04d. A blanket
            # :04d contradicts the archive for Slams/Rome/Osaka;
            # a blanket strip contradicts it for the Masters.
            hit0 = tourney_index.by_suffix.get(ov_suffix)
            suf_str = None
            if hit0 is not None:
                ht = hit0.get("tourney_id") or ""
                if "-" in ht:
                    suf_str = ht.split("-", 1)[1]
            tid = f"{year}-{suf_str if suf_str is not None else ov_suffix}"
        suf = _suffix(tid)
        hit = tourney_index.by_suffix.get(suf) if suf is not None else None
        tname = hit["tourney_name"] if hit else vb_name
        dsz = hit.get("draw_size", "") if hit else ""
        if genre == "wta" and cat == "Main tour" and hit is not None \
                and hit["tourney_level"] in ("P", "I"):
            tlevel = hit["tourney_level"]
        else:
            tlevel = _tourney_level(genre, cat, vb_name, None)
        if level_ov:
            tlevel = level_ov
        clash = [k for k, v in tourney_map.items()
                 if k.startswith(genre + ":") and k != key
                 and v.get("tourney_id") == tid]
        if clash:
            stats["tourney_override_collision"] = \
                stats.get("tourney_override_collision", 0) + 1
            log.setdefault("tourney_override_collision", []).append(
                (vb_name, tid, clash))
        tourney_map[key] = {"tourney_id": tid, "tourney_name": tname,
                            "tourney_level": tlevel, "draw_size": dsz,
                            "source": "override", "vb_name": vb_name}
        stats["tourney_overridden"] = stats.get("tourney_overridden", 0) + 1
        return tid, tname, tlevel, dsz
    if cached is not None:
        tlevel = cached["tourney_level"]
        if level_ov:
            tlevel = level_ov
        return (cached["tourney_id"], cached["tourney_name"], tlevel,
                cached.get("draw_size", ""))
    hit = tourney_index.lookup(genre, vb_name, ev[0]["date"][:4], expect)
    # Per-year tourney_id: suffix is stable, year prefix is the season.
    if hit:
        suffix = _suffix(hit["tourney_id"])
        if suffix is None:
            # Long-form id (ITF 'YYYY-W-ITF-IOC-YYYY-NNN' or a Davis
            # Cup tie): the numeric-suffix derivation does not apply.
            # ITF events are pre-assigned by assign_itf_ids(); if one
            # reaches here it has no IOC to build from, so mint a
            # numeric id instead (logged as a deviation).
            suffix = _mint_suffix(mint_state)
            tid = f"{year}-{suffix}"
            tlevel = _tourney_level(genre, cat, vb_name, None)
            if level_ov:
                tlevel = level_ov
            tourney_map[key] = {"tourney_id": tid, "tourney_name": vb_name,
                                "tourney_level": tlevel, "draw_size": "",
                                "source": "minted-numeric-fallback",
                                "vb_name": vb_name}
            stats["tourney_minted"] += 1
            log.setdefault("tourney_minted", []).append(
                (vb_name, tid, cat + " (long-form hit, numeric fallback)"))
            return tid, vb_name, tlevel, ""
        # The suffix string is the archive hit's own (see the
        # override path above): Slams/Rome/Osaka unpadded, the
        # Masters padded -- verbatim either way.
        suf_str = hit["tourney_id"].split("-", 1)[1]
        tid = f"{year}-{suf_str}"
        # A recurring series can have several occurrences in one
        # year under one name (e.g. two weeks of 'W35 Sydney'). If
        # this id is already assigned to a DIFFERENT VB event of the
        # SAME tour, the archive entry is another occurrence, not
        # this one -- mint a fresh id instead of merging the two
        # weeks. (ATP and WTA share tourney_id namespaces per event
        # -- both Slams are 2026-520 -- so the check is per-tour.)
        if any(k.startswith(genre + ":") and k != key
               and v.get("tourney_id") == tid
               for k, v in tourney_map.items()):
            suffix = _mint_suffix(mint_state)
            tid = f"{year}-{suffix}"
            tlevel = _tourney_level(genre, cat, vb_name, None)
            if level_ov:
                tlevel = level_ov
            tourney_map[key] = {"tourney_id": tid, "tourney_name": vb_name,
                                "tourney_level": tlevel, "draw_size": "",
                                "source": "minted-collision",
                                "vb_name": vb_name}
            stats["tourney_minted"] += 1
            log.setdefault("tourney_minted", []).append(
                (vb_name, tid, cat + " (collision with same-name occurrence)"))
            return tid, vb_name, tlevel, ""
        # Level: the Valuebetennis CATEGORY is authoritative for a
        # new season -- a Challenger must be 'C' even if the name
        # matched an old tour event (e.g. 'Fort Worth Challenger'
        # matching the 1970s tour event 'Fort Worth', level A), and
        # a WTA 125 (VB category Challenger) must be 'C' even if the
        # name matched the old 500 (e.g. Zhengzhou, level P). The
        # ONLY case where the archive level is used is WTA Main
        # tour, where the category cannot distinguish 500 (P) from
        # 250 (I); there the hit's level is used only if it is P/I.
        if genre == "wta" and cat == "Main tour" and hit["tourney_level"] in ("P", "I"):
            tlevel = hit["tourney_level"]
        else:
            tlevel = _tourney_level(genre, cat, vb_name, None)
        if level_ov:
            tlevel = level_ov
        # WTA Main tour: the DB/CSV level already distinguishes P/I.
        tname = hit["tourney_name"]
        dsz = hit.get("draw_size") or ""
        tourney_map[key] = {"tourney_id": tid, "tourney_name": tname,
                            "tourney_level": tlevel, "draw_size": dsz,
                            "source": "matched", "vb_name": vb_name}
        stats["tourney_matched"] += 1
        return tid, tname, tlevel, dsz
    # Unmatched: mint a suffix (new Challenger / ITF / 125 series).
    suffix = _mint_suffix(mint_state)
    tid = f"{year}-{suffix}"
    tname = _sackmann_tourney_name(genre, vb_name, cat)
    tlevel = _tourney_level(genre, cat, vb_name, None)
    if level_ov:
        tlevel = level_ov
    tourney_map[key] = {"tourney_id": tid, "tourney_name": tname,
                        "tourney_level": tlevel, "draw_size": "",
                        "source": "minted", "vb_name": vb_name}
    stats["tourney_minted"] += 1
    log.setdefault("tourney_minted", []).append((vb_name, tid, cat))
    return tid, tname, tlevel, ""


def _sackmann_tourney_name(genre, vb_name, cat):
    """Name a new tournament in Sackmann style."""
    name = vb_name
    if cat == "Challenger":
        name = re.sub(r"\s+challenger$", "", name, flags=re.I)
        # Rule 6: do NOT append " CH" to tier-prefixed ITF names
        # (W15/W25/W35/W50/W75/W100): the old template produced
        # "W35 Naples CH" / "W100 Cary CH", which reads as a
        # Challenger and is confusable with the WTA 125s. Bare
        # Challenger names and W125s keep the " CH" convention.
        tier = itf_level_from_name(name)
        if tier is None or tier == "125":
            name = name + " CH"
    # ITF names keep the tier prefix ('W100 Bengaluru'), matching
    # the Sackmann WTA ITF convention.
    return name


def _tourney_level(genre, cat, vb_name, hit_level):
    if hit_level:
        return hit_level
    if cat == "Challenger":
        # WTA: a tier-prefixed name (W35/W50/...) is an ITF event,
        # level = the tier number (W125 is the exception: WTA 125s
        # are level 'C' in the Sackmann file). A bare 'Challenger'
        # name is a Challenger / WTA 125, level 'C'.
        if genre == "wta":
            tier = itf_level_from_name(vb_name)
            if tier:
                return "C" if tier == "125" else tier
        return "C"
    if cat == "Grand Chelem":
        return "G"
    if cat == "Masters":
        return "M" if genre == "atp" else "PM"
    if cat == "Main tour":
        if genre == "atp":
            return "A"
        # WTA 500 vs 250 cannot be told from the category; the DB
        # map normally supplies it. Default I (250), logged.
        return "I"
    if cat == "ITF":
        tier = itf_level_from_name(vb_name)
        if tier:
            return "C" if tier == "125" else tier
        return "15"
    return ""


def _mint_player_id(genre, name, player_map, mint_state, stats, log,
                     source="minted"):
    """Allocate a minted 900xxx id, reusing the id already minted
    for the same cleaned name (rule 5 / §2.3: two VB ids for one
    name are one person -- e.g. the two 'Haig Daouidian' ids --
    not two players). Names carrying a disambiguation suffix
    ('2' / year / nationality) are distinct people by definition
    and never share an id. Returns the pid."""
    clean, constraint = parse_disambiguation_suffix(name)
    reuse = mint_state.get("minted_by_name", {})
    key = None
    if constraint is None:
        key = (genre, fold_duplicate_tokens(norm_name(clean)))
        pid = reuse.get(key)
        if pid is not None:
            stats["players_minted_reused"] = \
                stats.get("players_minted_reused", 0) + 1
            log.setdefault("players_minted_reused", []).append(
                (name, pid))
            return pid
    nxt = mint_state["next_player_id"]
    pid = nxt.get(genre, MINT_PLAYER_BASE)
    nxt[genre] = pid + 1
    if key is not None:
        reuse[key] = pid
    return pid


def _resolve_player(genre, vb_id, name, player_index, player_map,
                    mint_state, stats, log, ref_date=None, blocklist=None):
    """Resolve one Valuebetennis player to a Sackmann id.

    Returns (pid, method); pid is None only for a dirty name that
    cannot be resolved (rule 5: it must not mint -- the caller
    skips the row). Order: review id-override -> dirty check ->
    many-to-one blocklist (dirty names never mint through it) ->
    hand-verified corrected entry -> alias_map (overrides a stale
    cached entry) -> cache -> fresh resolve (fixed rules 1/2/3/5)
    -> mint.
    """
    key = f"{genre}:{vb_id}"
    whitelisted = (genre, str(vb_id)) in PLAYER_WHITELIST
    # Review id-override (2026-12-31 second round): a hand-verified
    # identity wins over cache and rules.
    if (genre, str(vb_id)) in PLAYER_ID_OVERRIDES:
        pid = PLAYER_ID_OVERRIDES[(genre, str(vb_id))]
        cached = player_map.get(key)
        if cached is None or cached.get("sackmann_id") != pid:
            player_map[key] = {"sackmann_id": pid, "name": name,
                               "source": "override-review-20261231",
                               "vb_id": vb_id}
        return pid, "override-review-20261231"
    cached = player_map.get(key)
    # Dirty names are intercepted BEFORE the blocklist branch
    # (second review §5): a dirty name in the blocklist used to
    # mint straight through the blocklist path, bypassing the
    # rule-5 minting block.
    dirty, _reason = is_dirty_player_name(name)
    if blocklist is not None and not dirty and \
            (genre, str(vb_id)) in blocklist:
        if cached is not None and \
                cached.get("source") == "minted-many-to-one":
            return cached["sackmann_id"], "minted-many-to-one"
        pid = _mint_player_id(genre, name, player_map, mint_state,
                              stats, log, source="minted-many-to-one")
        player_map[key] = {"sackmann_id": pid, "name": name,
                           "source": "minted-many-to-one", "vb_id": vb_id}
        stats["players_minted_many_to_one"] = \
            stats.get("players_minted_many_to_one", 0) + 1
        return pid, "minted-many-to-one"
    if cached is not None and \
            cached.get("source") in ("corrected-20261231",
                                     "override-review-20261231"):
        return cached["sackmann_id"], "cached-corrected"
    # Review force-mint (2026-12-31 second round): both reviewers
    # confirmed this VB id is a different person from the DB
    # player the old rules matched -- it never resolves, it mints.
    # A cached minted id is reused (stable across runs).
    if (genre, str(vb_id)) in FORCE_MINT_PLAYERS:
        if cached is not None and isinstance(
                cached.get("sackmann_id"), int) and \
                cached["sackmann_id"] >= MINT_PLAYER_BASE:
            return cached["sackmann_id"], cached.get("source", "minted")
        pid = _mint_player_id(genre, name, player_map, mint_state,
                              stats, log, source="minted-review-20261231")
        player_map[key] = {"sackmann_id": pid, "name": name,
                           "source": "minted-review-20261231",
                           "vb_id": vb_id}
        stats["players_minted_review"] = \
            stats.get("players_minted_review", 0) + 1
        return pid, "minted-review-20261231"
    clean, _constraint = parse_disambiguation_suffix(name)
    alias_key = (genre, fold_duplicate_tokens(norm_name(clean)))
    if alias_key in ALIAS_MAP:
        pid, method = player_index.resolve(name, ref_date)
        if method == "alias":
            player_map[key] = {"sackmann_id": pid, "name": name,
                               "source": "alias", "vb_id": vb_id}
            stats["players_alias"] = stats.get("players_alias", 0) + 1
            return pid, "alias"
    if cached is not None:
        return cached["sackmann_id"], "cached"
    pid, method = player_index.resolve(name, ref_date,
                                       whitelisted=whitelisted,
                                       fuzzy_ok=not dirty)
    if pid is None:
        if dirty:
            stats["players_blocked_dirty"] = \
                stats.get("players_blocked_dirty", 0) + 1
            log.setdefault("players_blocked_dirty", []).append(
                (name, _reason))
            return None, "blocked-dirty"
        pid = _mint_player_id(genre, name, player_map, mint_state,
                              stats, log)
        player_map[key] = {"sackmann_id": pid, "name": name,
                           "source": "minted", "vb_id": vb_id}
        stats["players_minted"] += 1
        log.setdefault("players_minted", []).append((name, pid))
        return pid, "minted"
    player_map[key] = {"sackmann_id": pid, "name": name,
                       "source": method, "vb_id": vb_id}
    stats[f"players_{method}"] += 1
    return pid, method


def _convert_row(r, genre, tid, tname, tlevel, dsz, tdate, match_num,
                 round_label, player_index, player_map, mint_state,
                 stats, log, blocklist=None):
    surface = SURFACE_MAP.get((r["surface"] or "").lower())
    if surface is None:
        stats["skip_surface"] += 1
        log.setdefault("skip_surface", []).append(
            (r["tournoi"], r["surface"], r["date"]))
        return None
    winner_id = r["vainqueur_id"]
    if winner_id == r["joueur1_id"]:
        w_id, l_id = r["joueur1_id"], r["joueur2_id"]
        w_name, l_name = r["joueur1"], r["joueur2"]
    elif winner_id == r["joueur2_id"]:
        w_id, l_id = r["joueur2_id"], r["joueur1_id"]
        w_name, l_name = r["joueur2"], r["joueur1"]
    else:
        stats["skip_no_winner"] += 1
        log.setdefault("skip_no_winner", []).append(
            (r["match_id"], r["date"], r["tournoi"]))
        return None
    w_pid, _ = _resolve_player(genre, w_id, w_name, player_index,
                               player_map, mint_state, stats, log,
                               ref_date=r["_date"], blocklist=blocklist)
    l_pid, _ = _resolve_player(genre, l_id, l_name, player_index,
                               player_map, mint_state, stats, log,
                               ref_date=r["_date"], blocklist=blocklist)
    if w_pid is None or l_pid is None:
        # Rule 5: a dirty name (empty / Unknown Player / Xxx /
        # single-token / doubles pair) that resolves to no DB player
        # must not mint -- the match is unidentifiable and is
        # skipped, loudly, instead of being attributed to a junk id.
        stats["skip_dirty_player"] = stats.get("skip_dirty_player", 0) + 1
        log.setdefault("skip_dirty_player", []).append(
            (r["tournoi"], r["date"], w_name, l_name))
        return None
    score = norm_score(r["score"])
    # Grand Slam best-of: main draw is best-of-5 (ATP), but modern
    # ATP Grand Slam QUALIFYING is best-of-3 (only Wimbledon Q3 is
    # best-of-5). Marking all Slam qual "5" also made
    # score_winner_verdict use a 3-set threshold and miss flipped
    # winners in qual rows (second review §8).
    round_label = round_label or ""
    if r["categorie"] == "Grand Chelem" and genre == "atp":
        if round_label.startswith("Q"):
            best_of = "5" if (round_label == "Q3" and "wimbledon"
                              in (tname or "").lower()) else "3"
        else:
            best_of = "5"
    else:
        best_of = "3"
    # Draw size: from the event's main-draw round count when known,
    # else from the DB/CSV entry, else blank.
    row = {c: "" for c in SACKMANN_COLS}
    row.update({
        "tourney_id": tid,
        "tourney_name": tname,
        "surface": surface,
        "draw_size": dsz,
        "tourney_level": tlevel,
        "tourney_date": tdate,
        "match_num": match_num,
        "winner_id": w_pid,
        "winner_name": w_name,
        "winner_hand": "",
        "winner_ht": "",
        "winner_ioc": "",
        "winner_age": "",
        "loser_id": l_pid,
        "loser_name": l_name,
        "loser_hand": "",
        "loser_ht": "",
        "loser_ioc": "",
        "loser_age": "",
        "score": score,
        "best_of": best_of,
        "round": round_label,
        "minutes": r.get("duree_min") or "",
        # Provenance (NOT a Sackmann column; write_csv strips it):
        # the VB match_id/date of this row, so the dedupe log can
        # name a dropped source duplicate exactly.
        "_vb_match_id": r["match_id"],
        "_vb_date": r["date"],
    })
    # Fill hand/ht/ioc/age from the players table when resolved.
    for who, pid in (("winner", w_pid), ("loser", l_pid)):
        info = player_index.info.get(pid)
        if not info:
            continue
        fn, ln, hand, dob, ioc, ht = info
        row[f"{who}_hand"] = hand or ""
        row[f"{who}_ht"] = ht or ""
        row[f"{who}_ioc"] = ioc or ""
        if dob:
            try:
                age = (r["_date"] - date.fromisoformat(dob)).days / 365.25
                row[f"{who}_age"] = f"{age:.1f}"
            except ValueError:
                pass
    return row


# ----------------------------------------------------------------------
# Verification
# ----------------------------------------------------------------------

def dedupe_qual_rows(rows, log):
    """Drop true source duplicates from converted qual rows.

    Valuebetennis sometimes lists the same match twice (e.g. under
    two name variants / dates -- W15 Luque R32 2026: VB 955588 and
    VB 1025333 are the same Lopez Ocampos d. Franco 6-1 2-6 6-4).
    A TRUE duplicate shares the dedupe key (tourney_id, winner_id,
    loser_id, round) AND the same (already normalized) score: keep
    the first occurrence -- rows arrive in chronological order,
    qual before main within an event -- drop later ones, log each
    drop with its VB match_id/date so the feed report can name it.

    A same-key row with a DIFFERENT score is a data CONFLICT, not a
    duplicate: it is returned as a problem and the feed still aborts
    (never silently drop a conflicting result). A flipped winner
    never shares a key (winner/loser are ordered in the key), so it
    is unaffected here and stays caught by the score-verdict drop
    upstream in convert_rows.
    Returns (kept_rows, problems).
    """
    seen = {}
    kept = []
    problems = []
    dropped = []
    for i, r in enumerate(rows):
        key = (r["tourney_id"], r["winner_id"], r["loser_id"], r["round"])
        if key not in seen:
            seen[key] = (i, r)
            kept.append(r)
            continue
        kept_i, kept_r = seen[key]
        if r["score"] == kept_r["score"]:
            dropped.append({
                "vb_match_id": r.get("_vb_match_id", ""),
                "date": r.get("_vb_date", ""),
                "tourney": r["tourney_name"],
                "winner": r["winner_name"],
                "loser": r["loser_name"],
                "round": r["round"],
                "score": r["score"],
                "kept_vb_match_id": kept_r.get("_vb_match_id", ""),
                "kept_date": kept_r.get("_vb_date", ""),
                "kept_row": kept_i,
            })
            continue
        problems.append(
            f"row {i}: conflicting duplicate {key}: kept score "
            f"{kept_r['score']!r} (row {kept_i}) vs {r['score']!r}")
    if dropped:
        log.setdefault("dropped_duplicates", []).extend(dropped)
    return kept, problems


def verify_qual_rows(rows, genre, stats):
    """Gate the converted qual rows the way the D4 loader will read them.

    Mirrors features.is_chall_qual_match: level 'C' or all-digits,
    or a Q1-Q5 round. Every row must have the required fields, no
    NaN/empty ids, and no duplicate (tourney_id, winner_id, loser_id,
    round) rows.
    """
    problems = []
    seen = set()
    for i, r in enumerate(rows):
        lvl, rnd = r["tourney_level"], r["round"]
        ok = (lvl == "C" or lvl.isdigit() or rnd in
              ("Q1", "Q2", "Q3", "Q4", "Q5"))
        if not ok:
            problems.append(f"row {i}: {r['tourney_name']!r} level {lvl!r} "
                            f"round {rnd!r} fails is_chall_qual_match")
        for f in ("tourney_id", "tourney_name", "surface", "tourney_level",
                  "tourney_date", "match_num", "winner_id", "loser_id",
                  "score", "round"):
            if r.get(f) in ("", None):
                problems.append(f"row {i}: empty {f}")
        if r["winner_id"] == r["loser_id"]:
            problems.append(f"row {i}: winner==loser {r['winner_id']}")
        key = (r["tourney_id"], r["winner_id"], r["loser_id"], r["round"])
        if key in seen:
            problems.append(f"row {i}: duplicate {key}")
        seen.add(key)
        if r["score"] == "":
            problems.append(f"row {i}: empty score")
    return problems


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SACKMANN_COLS)
        w.writeheader()
        for r in rows:
            # Write Sackmann columns only: rows may carry
            # underscore-prefixed provenance keys (_vb_match_id,
            # _vb_date) used by the dedupe log, which must never
            # leak into the output CSVs.
            w.writerow({c: r.get(c, "") for c in SACKMANN_COLS})


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Map revalidation + migration (2026-12-31 fix). The persistent
# mapping JSONs carry the old (buggy) resolutions; on every run the
# cached entries for the tour being converted are re-checked
# against the fixed rules and dropped (for re-resolution) when they
# violate one. Hand-verified entries (corrected-20261231, the §1.5
# whitelist) are never dropped.
# ----------------------------------------------------------------------

FUZZY_SOURCES = frozenset({"norm", "subseq", "firstlast", "reversed",
                           "concat", "tokenset"})


def revalidate_player_map(player_map, genre, pidx, first_seen, blocklist,
                          stats, log):
    """Drop cached player entries that violate the fixed rules.

    first_seen: {(genre, vb_id): date} of the earliest row for that
    VB id in the current CSVs (stale entries default to 2026-06-01).
    Minted entries are additionally dry-resolved: if the fixed
    logic now finds the DB player (alias, dup-fold, diacritic
    fold), the minted entry is replaced by the real resolution.

    SCOPE: only entries for VB ids in this run's CSV are touched.
    A per-year --apply run must not drop or upgrade the other
    year's entries: it cannot re-resolve them (no rows), so a
    drop here would silently delete them from the shared map
    (2026-12-31: the 2026 run dropped 67 2025-only fuzzy
    entries plus Mousa Zayed via a ref-date skew -- a 2025-only
    id defaults to 2026-06-01, which flips the activity gate).
    Each year's entries are validated by that year's run.
    """
    from datetime import date as _date
    default_date = _date(2026, 6, 1)
    for key in sorted(list(player_map)):
        if not key.startswith(genre + ":"):
            continue
        if (genre, key.split(":", 1)[1]) not in first_seen:
            continue
        entry = player_map[key]
        vb_id = key.split(":", 1)[1]
        name = entry.get("name", "")
        pid = entry.get("sackmann_id")
        source = entry.get("source", "")
        ref_date = first_seen.get((genre, str(vb_id)), default_date)
        whitelisted = (genre, str(vb_id)) in PLAYER_WHITELIST
        if source in ("corrected-20261231", "override-review-20261231",
                      "minted-review-20261231") or whitelisted:
            continue
        # Already minted as a many-to-one rejection (rule 4): the
        # minted id is the correct outcome, and it must survive
        # re-runs -- dropping it here would re-mint a DIFFERENT id
        # on the next run, desyncing the map from the CSVs the
        # previous run already wrote.
        if source == "minted-many-to-one":
            continue
        if blocklist is not None and (genre, str(vb_id)) in blocklist:
            del player_map[key]
            stats["revalidate_drop_many_to_one"] = \
                stats.get("revalidate_drop_many_to_one", 0) + 1
            log.setdefault("revalidate_drop_many_to_one", []).append(
                (name, pid))
            continue
        if not isinstance(pid, int):
            del player_map[key]
            stats["revalidate_drop_no_pid"] = \
                stats.get("revalidate_drop_no_pid", 0) + 1
            continue
        if pid >= MINT_PLAYER_BASE:
            dirty, reason = is_dirty_player_name(name)
            if dirty:
                del player_map[key]
                stats["revalidate_drop_dirty_minted"] = \
                    stats.get("revalidate_drop_dirty_minted", 0) + 1
                log.setdefault("revalidate_drop_dirty_minted", []).append(
                    (name, pid, reason))
                continue
            pid2, method2 = pidx.resolve(name, ref_date)
            if pid2 is not None and pid2 != pid:
                entry["sackmann_id"] = pid2
                entry["source"] = method2
                stats["revalidate_minted_upgraded"] = \
                    stats.get("revalidate_minted_upgraded", 0) + 1
                log.setdefault("revalidate_minted_upgraded", []).append(
                    (name, pid, pid2, method2))
            continue
        # A DB id: it must still be in the index (DUPE rows are not
        # indexed, so a cached DUPE hit drops out here).
        if pid not in pidx.info:
            del player_map[key]
            stats["revalidate_drop_not_in_db"] = \
                stats.get("revalidate_drop_not_in_db", 0) + 1
            log.setdefault("revalidate_drop_not_in_db", []).append(
                (name, pid))
            continue
        if source not in FUZZY_SOURCES:
            continue
        clean, constraint = parse_disambiguation_suffix(name)
        clean_nn = fold_duplicate_tokens(norm_name(clean))
        fn, ln, *_ = pidx.info.get(pid, ("",) * 6)
        ctok = norm_name(f"{fn} {ln}".strip()).split()
        reason = None
        if not pidx._suffix_ok(pid, clean_nn, constraint):
            reason = "suffix"
        elif source in ("subseq", "firstlast") and (
                (clean_nn.split() and clean_nn.split()[-1] in
                 EAST_ASIAN_SURNAMES) or
                (ctok and ctok[-1] in EAST_ASIAN_SURNAMES)):
            # Rule 2, second review: the candidate DB name's
            # surname counts too, not just the query's last word.
            reason = "east-asian-surname"
        # Sequential (not elif): a firstlast entry that passes the
        # middle-name check must still face the activity gate.
        if reason is None and source == "firstlast":
            if not middle_names_compatible(clean_nn.split(), ctok):
                reason = "firstlast-middle-mismatch"
        # norm is exempt from the activity gate, like exact
        # (second review §6) -- only the other fuzzy sources face
        # it here.
        if reason is None and source != "norm" and \
                not pidx._activity_ok(pid, ref_date):
            reason = "age-or-inactive"
        if reason is not None:
            del player_map[key]
            stats[f"revalidate_drop_{reason}"] = \
                stats.get(f"revalidate_drop_{reason}", 0) + 1
            log.setdefault(f"revalidate_drop_{reason}", []).append(
                (name, pid, source))


def drop_fuzzy_player_cache(player_map, genre, stats, log, run_ids=None):
    """Delete every fuzzy-source cache entry for this tour so the
    fixed rules re-parse them (second review, Sonnet #5):
    _resolve_player returns the cache directly and revalidation
    only removes entries violating current rules -- exact and
    alias entries are not re-checked, but a fuzzy entry that
    PASSES the old checks can still be wrong under the new ones
    (e.g. a subseq pick that an exact match should have won
    under tiered _pick). Manual entries (corrected-20261231,
    override-review-20261231, minted-review-20261231, alias,
    exact, minted) are kept; whitelisted ids are kept.

    SCOPE (run_ids: VB player ids in this run's CSV): only those
    entries are dropped. A per-year --apply run cannot re-resolve
    the other year's fuzzy entries, so dropping them would
    silently delete them from the shared map (2026-12-31: the
    2026 run deleted 67 2025-only fuzzy entries this way).
    """
    for key in sorted(list(player_map)):
        if not key.startswith(genre + ":"):
            continue
        if run_ids is not None and key.split(":", 1)[1] not in run_ids:
            continue
        entry = player_map[key]
        if entry.get("source") not in FUZZY_SOURCES:
            continue
        if (genre, key.split(":", 1)[1]) in PLAYER_WHITELIST:
            continue
        del player_map[key]
        stats["fuzzy_cache_dropped"] = \
            stats.get("fuzzy_cache_dropped", 0) + 1
        log.setdefault("fuzzy_cache_dropped", []).append(
            (entry.get("name"), entry.get("sackmann_id"),
             entry.get("source")))


def collapse_minted_duplicates(player_map, genre, stats, log):
    """Merge same-cleaned-name minted duplicates (§2.3): two VB ids
    for one name keep the lowest minted id. Suffixed names are
    distinct people and are never merged."""
    groups = defaultdict(list)
    for key in sorted(list(player_map)):
        if not key.startswith(genre + ":"):
            continue
        entry = player_map[key]
        if not str(entry.get("source", "")).startswith("minted"):
            continue
        name = entry.get("name", "")
        clean, constraint = parse_disambiguation_suffix(name)
        if constraint is not None:
            continue
        groups[(genre, fold_duplicate_tokens(norm_name(clean)))].append(
            (key, entry))
    for gkey, members in groups.items():
        pids = {e["sackmann_id"] for _k, e in members
                if isinstance(e.get("sackmann_id"), int)}
        if len(pids) <= 1:
            continue
        keep = min(pids)
        for k, e in members:
            if e.get("sackmann_id") != keep:
                log.setdefault("minted_duplicates_merged", []).append(
                    (e.get("name"), e["sackmann_id"], keep))
                e["sackmann_id"] = keep
        stats["minted_duplicates_merged"] = \
            stats.get("minted_duplicates_merged", 0) + len(members) - 1


def migrate_tourney_map(tourney_map, genre, stats, log, tidx=None,
                        run_tourney_ids=None):
    """Fix cached tourney entries for the 2026-12-31 rules:
    strip the bogus " CH" from W35-W100 ITF names, apply the WTA
    500 level override, and evict squatters holding an override
    suffix for a different event (e.g. the Guadalajara 125 holding
    the 500's 2025-2075, the Madrid/Rome ITF events holding
    2026-1038 / 2026-0709). Hand-verified (corrected-20261231)
    and ITF long-form entries are never touched.

    SCOPE (run_tourney_ids: VB tourney ids in this run's CSV):
    the zero-padded-id drop below touches only those entries.
    The archive's own suffix is padded for ATP main-tour events
    (2025-0339 Brisbane, 2026-0404 Indian Wells), so the fixed
    verbatim re-resolution RE-CREATES a padded id there -- and
    an unscoped drop would delete the other year's correct
    padded entries on every run (2026-12-31: the 2026 run
    deleted 27 2025-only ATP events, incl. Indian Wells /
    Miami / Monte-Carlo / Rome overrides and the Tour Finals).
    The minted-upgrade loop below stays global: it only ever
    replaces a minted id with a verified archive id.
    """
    # Name keys per override suffix, for the same-series test.
    keys_by_suffix = defaultdict(set)
    for (g, k), s in TOURNEY_OVERRIDES.items():
        if g == genre:
            keys_by_suffix[s].add(k)
    # Drop stale zero-padded cached ids (second review §2): the
    # old code forced :04d on every suffix, so cached entries
    # carry e.g. 2026-0709 for Rome (archive: 2026-709) and
    # 2025-0580 for the Australian Open (archive: 2025-580).
    # Dropping them forces a fresh lookup through the fixed
    # _resolve_tourney, which takes the archive hit's suffix
    # string verbatim. Hand-verified (corrected-20261231) and
    # ITF long-form entries are never touched -- the corrected
    # Tour Finals entry 2026-0605 is padded in the ARCHIVE too,
    # so a blanket strip would corrupt it.
    for key in sorted(list(tourney_map)):
        if not key.startswith(genre + ":"):
            continue
        if run_tourney_ids is not None and \
                key.split(":", 1)[1] not in run_tourney_ids:
            continue
        entry = tourney_map[key]
        source = entry.get("source", "")
        if source in ("corrected-20261231", "itf-long-form",
                      "itf-long-form-reuse"):
            continue
        tid = str(entry.get("tourney_id", ""))
        if re.match(r"^(\d{4})-0\d+$", tid):
            del tourney_map[key]
            stats["tourney_padded_id_dropped"] = \
                stats.get("tourney_padded_id_dropped", 0) + 1
            log.setdefault("tourney_padded_id_dropped", []).append(
                (entry.get("vb_name"), tid, key))
    for key in sorted(list(tourney_map)):
        if not key.startswith(genre + ":"):
            continue
        entry = tourney_map[key]
        source = entry.get("source", "")
        if source in ("corrected-20261231", "itf-long-form",
                      "itf-long-form-reuse"):
            continue
        vb_name = entry.get("vb_name", "")
        tname = entry.get("tourney_name", "")
        # Minted entries are re-validated against the fixed lookup
        # (rule 6): a stale minted 125 that the city+level path now
        # matches (e.g. Canberra 2026 -> 2026-2096, Oeiras Indoor
        # 1/2 -> 1155/1156) is upgraded to the archive series id.
        # Only a well-formed same-year YYYY-NNNN hit counts; a
        # long-form ITF id or a different year never merges.
        if tidx is not None and source in (
                "minted", "minted-collision", "minted-numeric-fallback"):
            tid = entry.get("tourney_id", "")
            # 3- or 4-digit suffix (second review §7): the old
            # ^\d{4}$ pattern ignored every 3-digit archive event
            # (e.g. 2025-709).
            m = re.match(r"^(\d{4})-\d{3,4}$", str(tid))
            lvl = entry.get("tourney_level")
            # Tour levels count too (second review §7): the old
            # expect covered only ITF/C, so a minted tour event
            # could never upgrade through the level-aware lookup.
            # WTA Main tour cannot distinguish P from I, so both
            # are accepted there (as in expected_tourney_levels).
            if lvl in ("P", "I"):
                expect = ["P", "I"]
            elif lvl:
                expect = [lvl]
            else:
                expect = None
            hit = None
            if m:
                hit = tidx.lookup(genre, vb_name, year=int(m.group(1)),
                                  expect_levels=expect)
            if hit is not None:
                hid = str(hit.get("tourney_id", ""))
                hm = re.match(r"^(\d{4})-\d{3,4}$", hid)
                if hm:
                    # Upgrade to the EVENT year's id with the
                    # archive series' suffix (second review §7):
                    # the old same-year requirement
                    # (hm.group(1) == m.group(1)) could never
                    # upgrade a 2026 event whose archive series
                    # latest ends in 2024/2025. The suffix string
                    # is the archive's own (padded or not).
                    new_tid = (m.group(1) + "-" +
                               hid.split("-", 1)[1])
                    if new_tid != tid:
                        # Same-tour collision detection: two
                        # same-city events must never be upgraded
                        # onto one tourney_id.
                        clash = [k for k, v in tourney_map.items()
                                 if k.startswith(genre + ":")
                                 and k != key
                                 and v.get("tourney_id") == new_tid]
                        if clash:
                            log.setdefault(
                                "tourney_minted_upgrade_collision",
                                []).append((vb_name, tid, new_tid,
                                            clash))
                            stats["tourney_minted_upgrade_collision"] = \
                                stats.get(
                                    "tourney_minted_upgrade_collision",
                                    0) + 1
                        else:
                            log.setdefault("tourney_minted_upgraded",
                                         []).append(
                                (vb_name, tid, new_tid))
                            entry["tourney_id"] = new_tid
                            entry["tourney_name"] = hit["tourney_name"]
                            entry["tourney_level"] = \
                                hit["tourney_level"]
                            entry["draw_size"] = hit.get("draw_size", "")
                            entry["source"] = "matched"
                            stats["tourney_minted_upgraded"] = \
                                stats.get("tourney_minted_upgraded", 0) + 1
                            source = "matched"
                            tname = entry["tourney_name"]
        if source in ("minted", "minted-collision",
                      "minted-numeric-fallback") and tname.endswith(" CH"):
            tier = itf_level_from_name(vb_name)
            if tier in ("15", "25", "35", "50", "75", "100"):
                entry["tourney_name"] = tname[:-3]
                stats["tourney_ch_suffix_stripped"] = \
                    stats.get("tourney_ch_suffix_stripped", 0) + 1
                log.setdefault("tourney_ch_suffix_stripped", []).append(
                    (vb_name, tname, entry["tourney_name"]))
        level_ov = TOURNEY_LEVEL_OVERRIDES.get(
            (genre, norm_name(vb_name)))
        if level_ov and entry.get("tourney_level") != level_ov:
            entry["tourney_level"] = level_ov
            stats["tourney_level_fixed"] = \
                stats.get("tourney_level_fixed", 0) + 1
            log.setdefault("tourney_level_fixed", []).append(
                (vb_name, entry.get("tourney_id"), level_ov))
    # Evict squatters on override suffixes (same tour, 2025-2026).
    for (g, vb_tid), tid in TOURNEY_OVERRIDES_BY_ID.items():
        if g != genre:
            continue
        for key in sorted(list(tourney_map)):
            if not key.startswith(genre + ":") or \
                    key == f"{genre}:{vb_tid}":
                continue
            e = tourney_map[key]
            if e.get("tourney_id") == tid and e.get("source") not in (
                    "corrected-20261231", "itf-long-form",
                    "itf-long-form-reuse"):
                del tourney_map[key]
                stats["tourney_squatter_evicted"] = \
                    stats.get("tourney_squatter_evicted", 0) + 1
                log.setdefault("tourney_squatter_evicted", []).append(
                    (e.get("vb_name"), tid, key))
    for suf, name_keys in keys_by_suffix.items():
        for key in sorted(list(tourney_map)):
            if not key.startswith(genre + ":"):
                continue
            e = tourney_map[key]
            tid = e.get("tourney_id", "")
            if _suffix(tid) != suf:
                continue
            # No year restriction (second review: the old
            # `yr not in (2025, 2026)` hardcode died on 2027-01-01;
            # a squatter is a squatter in any year).
            if e.get("source") in ("corrected-20261231", "itf-long-form",
                                   "itf-long-form-reuse", "override"):
                continue
            vb_name = e.get("vb_name", "")
            full = norm_name(vb_name)
            base = norm_name(vb_name.split(" - ", 1)[0]) \
                if " - " in vb_name else full
            if full in name_keys or base in name_keys:
                continue  # same series: keeps the suffix
            del tourney_map[key]
            stats["tourney_squatter_evicted"] = \
                stats.get("tourney_squatter_evicted", 0) + 1
            log.setdefault("tourney_squatter_evicted", []).append(
                (vb_name, tid, key))


def _load_json(path):
    if Path(path).exists():
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def _save_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False, sort_keys=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", required=True, help="Valuebetennis CSV path")
    ap.add_argument("--year", required=True, help="Season year, e.g. 2026")
    ap.add_argument("--after", default=None,
                    help="Only rows with match date >= this (YYYY-MM-DD)")
    ap.add_argument("--before", default=None,
                    help="Only rows with match date <= this (YYYY-MM-DD)")
    ap.add_argument("--atp-db", default=str(REPO_ROOT / "data" / "tsa.db"))
    ap.add_argument("--wta-db", default=str(REPO_ROOT / "data" / "wta.db"))
    ap.add_argument("--out-dir", default=None,
                    help="Where to write the converted CSVs "
                         "(default: the data directories)")
    ap.add_argument("--apply", action="store_true",
                    help="Write outputs and mapping JSONs (default: dry run)")
    ap.add_argument("--player-map", default=str(PLAYER_MAP_FILE))
    ap.add_argument("--tourney-map", default=str(TOURNEY_MAP_FILE))
    args = ap.parse_args()

    rows = load_vb_rows(args.csv, after=args.after, before=args.before)
    print(f"read {len(rows)} rows from {args.csv}")
    print("by genre:", dict(Counter(r['genre'] for r in rows)))
    print("by category:", dict(Counter(r['categorie'] for r in rows)))

    player_map = _load_json(args.player_map)
    tourney_map = _load_json(args.tourney_map)
    blocklist = _load_many_to_one()
    print(f"many-to-one blocklist: {len(blocklist)} VB ids "
          f"(from {MANY_TO_ONE_FILE})")
    # Earliest row date per (genre, VB player id), for the rule-3
    # activity gate during revalidation.
    first_seen = {}
    for r in rows:
        for col in ("joueur1_id", "joueur2_id"):
            k = (r["genre"], str(r[col]))
            if k not in first_seen or r["_date"] < first_seen[k]:
                first_seen[k] = r["_date"]
    # VB ids present in this run's CSV, per genre. The map
    # mutation passes below (revalidate via first_seen, fuzzy
    # cache drop, tourney padded-id drop) are scoped to these,
    # so a per-year --apply run never deletes the other year's
    # entries -- it has no rows to re-resolve them with.
    run_player_ids = {}
    run_tourney_ids = {}
    for r in rows:
        g = r["genre"]
        run_player_ids.setdefault(g, set()).add(str(r["joueur1_id"]))
        run_player_ids.setdefault(g, set()).add(str(r["joueur2_id"]))
        run_tourney_ids.setdefault(g, set()).add(str(r["tournoi_id"]))
    mint_state = {
        # Per-tour mint counters: ATP and WTA are separate player
        # namespaces, so each tour mints from 900001 independently.
        "next_player_id": {},
        "next_suffix": MINT_TOURNEY_SUFFIX_FLOOR,
        "used_suffixes": set(),
        # (genre, cleaned name) -> minted pid, for the §2.3
        # same-name merge (populated per tour after revalidation).
        "minted_by_name": {},
    }
    # Resume each tour's mint counter above the highest id already
    # minted for that tour in the player map.
    for k, v in player_map.items():
        if isinstance(v.get("sackmann_id"), int) and v["sackmann_id"] >= MINT_PLAYER_BASE:
            g = k.split(":", 1)[0]
            mint_state["next_player_id"][g] = max(
                mint_state["next_player_id"].get(g, MINT_PLAYER_BASE),
                v["sackmann_id"] + 1)
    # Tourney suffixes used: from the index (computed below) plus
    # anything already minted in the tourney map.
    for v in tourney_map.values():
        s = _suffix(v.get("tourney_id", ""))
        if s is not None:
            mint_state["used_suffixes"].add(s)

    out = {}
    stats_total = Counter()
    for genre, db, ptbl, mtbl, csv_glob, qual_name, main_name in (
        ("atp", args.atp_db, "atp_players", "atp_matches",
         str(ATP_DATA_DIR / "atp_matches_*.csv"),
         f"atp_matches_qual_chall_{args.year}_valuebetennis.csv",
         f"atp_matches_{args.year}_valuebetennis.csv"),
        ("wta", args.wta_db, "wta_players", "wta_matches",
         str(WTA_DATA_DIR / "wta_matches_*.csv"),
         f"wta_matches_qual_itf_{args.year}_valuebetennis.csv",
         f"wta_matches_{args.year}_valuebetennis.csv"),
    ):
        pidx = PlayerIndex(db, ptbl, mtbl, csv_glob, genre=genre)
        tidx = TourneyIndex(db, mtbl, csv_glob)
        mint_state["used_suffixes"] |= tidx.used_suffixes
        stats, log = Counter(), {}
        revalidate_player_map(player_map, genre, pidx, first_seen,
                              blocklist, stats, log)
        collapse_minted_duplicates(player_map, genre, stats, log)
        drop_fuzzy_player_cache(player_map, genre, stats, log,
                                run_ids=run_player_ids.get(genre, set()))
        for k, v in player_map.items():
            if k.startswith(genre + ":") and str(
                    v.get("source", "")).startswith("minted") and \
                    isinstance(v.get("sackmann_id"), int):
                clean, constraint = parse_disambiguation_suffix(
                    v.get("name", ""))
                if constraint is None:
                    mint_state["minted_by_name"][(genre, fold_duplicate_tokens(
                        norm_name(clean)))] = v["sackmann_id"]
        migrate_tourney_map(tourney_map, genre, stats, log, tidx=tidx,
                            run_tourney_ids=run_tourney_ids.get(genre,
                                                                set()))
        assign_itf_ids(rows, genre, tidx, tourney_map, stats, log)
        qual, main = convert_rows(rows, genre, pidx, tidx, player_map,
                                  tourney_map, mint_state, stats, log,
                                  blocklist=blocklist)
        # True source duplicates (same match listed twice by VB) are
        # dropped here, before verification -- verification then sees
        # the clean set. Same-key rows with DIFFERENT scores come
        # back as problems and still abort (data conflict).
        qual, dedupe_problems = dedupe_qual_rows(qual, log)
        stats["dropped_duplicates"] = len(log.get("dropped_duplicates", []))
        stats_total.update(stats)
        problems = dedupe_problems + verify_qual_rows(qual, genre, stats)
        print(f"\n--- {genre} ---")
        print(f"qual rows: {len(qual)}  main rows: {len(main)}")
        print("stats:", dict(stats))
        print("qual category/level/round breakdown:")
        print("  by level:", dict(Counter(r['tourney_level'] for r in qual)))
        print("  by round:", dict(Counter(r['round'] for r in qual)))
        print("  by surface:", dict(Counter(r['surface'] for r in qual)))
        print("  main by round:", dict(Counter(r['round'] for r in main)))
        if problems:
            print(f"VERIFY PROBLEMS ({len(problems)}):")
            for p in problems[:30]:
                print("  ", p)
        else:
            print("verify_qual_rows: PASS (no problems)")
        if log.get("dropped_duplicates"):
            print(f"  duplicates dropped: {len(log['dropped_duplicates'])}")
            for d in log["dropped_duplicates"]:
                print(f"    DROP VB {d['vb_match_id']} {d['date']} "
                      f"{d['tourney']} {d['round']} {d['winner']} d. "
                      f"{d['loser']} {d['score']} (kept VB "
                      f"{d['kept_vb_match_id']} {d['kept_date']})")
        if log.get("players_minted"):
            print(f"  players minted: {len(log['players_minted'])}")
            for n, pid in log["players_minted"][:10]:
                print(f"    {n} -> {pid}")
        if pidx.ambiguous:
            print(f"  ambiguous name resolutions: {len(pidx.ambiguous)}")
            for n, m, cands, picked in pidx.ambiguous[:10]:
                print(f"    {n} ({m}) cands={cands[:6]}"
                      f"{'...' if len(cands) > 6 else ''} picked={picked}")
        if log.get("tourney_minted"):
            print(f"  tourneys minted: {len(log['tourney_minted'])}")
            for n, tid, cat in log["tourney_minted"][:10]:
                print(f"    {n} -> {tid} ({cat})")
        if stats.get("tourney_overridden"):
            print(f"  tourneys overridden: {stats['tourney_overridden']}")
        for lk in ("revalidate_drop_suffix", "revalidate_drop_east-asian-surname",
                   "revalidate_drop_age-or-inactive",
                   "revalidate_drop_many_to_one",
                   "revalidate_drop_dirty_minted",
                   "revalidate_drop_not_in_db",
                   "revalidate_minted_upgraded",
                   "minted_duplicates_merged",
                   "tourney_squatter_evicted",
                   "tourney_ch_suffix_stripped",
                   "tourney_level_fixed",
                   "tourney_minted_upgraded",
                   "tourney_padded_id_dropped",
                   "fuzzy_cache_dropped",
                   "players_blocked_dirty",
                   "players_minted_many_to_one",
                   "tourney_override_collision"):
            if log.get(lk):
                print(f"  {lk}: {len(log[lk])}")
                for item in log[lk][:8]:
                    print(f"    {item}")
        if stats.get("players_alias"):
            print(f"  players aliased: {stats['players_alias']}")
        if log.get("skip_dirty_player"):
            print(f"  rows skipped (dirty player): "
                  f"{len(log['skip_dirty_player'])}")
            for item in log["skip_dirty_player"][:5]:
                print(f"    {item}")
        if log.get("skip_surface"):
            print("  unknown surfaces:", log["skip_surface"][:5])
        if log.get("skip_no_winner"):
            print("  no-winner rows:", log["skip_no_winner"][:5])
        out[genre] = (qual, main, qual_name, main_name, problems)

    if not args.apply:
        print("\nDRY RUN -- nothing written. Re-run with --apply to write.")
        print("next minted player ids would be "
              f"{mint_state['next_player_id']} (per tour)")
        return 0

    if any(p for _, _, _, _, p in out.values()):
        print("\nABORT: verification problems found; nothing written.")
        return 1

    out_dir = Path(args.out_dir) if args.out_dir else None
    for genre, (qual, main, qual_name, main_name, _) in out.items():
        dest = out_dir or (ATP_DATA_DIR if genre == "atp" else WTA_DATA_DIR)
        dest.mkdir(parents=True, exist_ok=True)
        qp, mp = dest / qual_name, dest / main_name
        if qual:
            write_csv(qp, qual)
            print(f"wrote {len(qual)} qual rows -> {qp}")
        if main:
            write_csv(mp, main)
            print(f"wrote {len(main)} main rows -> {mp}")
    _save_json(args.player_map, player_map)
    _save_json(args.tourney_map, tourney_map)
    print(f"saved player map ({len(player_map)} entries) -> {args.player_map}")
    print(f"saved tourney map ({len(tourney_map)} entries) -> {args.tourney_map}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
