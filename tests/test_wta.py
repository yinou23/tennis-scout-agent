"""Unit tests for WTA support (Dec 27, 2026).

Run from the project root ~/TSA:
    python -m pytest tests/test_wta.py -v

Covers the WTA tour parameter end to end: the database helper,
the Elo tools, the templated report and its verifier, the API
/report /market /matches endpoints, the Kalshi WTA series, the
upcoming-matches WTA filter, and the WTA eval set.

Database tests run only when data/wta.db exists, otherwise they
are skipped (same pattern as the ATP tests: CI has no database).
Market and matches tests inject a fake http_get, so they run
everywhere and never touch Polymarket or Kalshi.

Known numbers (WTA database, data as of 2026-11-16, verified
from the tool output Dec 27, 2026, cross-checked by hand):
  Swiatek Elo 1996.3 (471 matches), Sabalenka Elo 2012.2 (584).
  The frozen Elo-only model gives Swiatek vs Sabalenka on Hard:
  blended 0.4271/0.5729, calibrated 0.4415/0.5585, favorite
  Sabalenka. Hand check: blended Elo 1974.8 vs 2025.9,
  diff -51.1, 10^(51.1/400) gives 0.4270; calibration 0.8 *
  logit gives 0.4415. Overall: blended 0.4772/0.5228,
  calibrated 0.4817/0.5183. Those frozen numbers are now only
  asserted for the frozen tool itself (test_wta_match_probability_*).
  The live report uses the locked WTA 21-col model: at
  match_date 2026-12-31, Swiatek vs Sabalenka on Hard is
  0.5308/0.4692, favorite Swiatek; overall 0.5578/0.4422.
  Head-to-head 13 meetings, Swiatek 8, Sabalenka 5; Hard 3-3.
"""

import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import api
from db import get_connection, get_sqlite_path, normalize_tour

_WTA_DB = Path(__file__).resolve().parents[1] / "data" / "wta.db"
_NEEDS_WTA_DB = pytest.mark.skipif(
    not _WTA_DB.exists(), reason="WTA database file not found; data/wta.db"
)
try:
    from fastapi.testclient import TestClient

    _TESTCLIENT_AVAILABLE = True
except ImportError:  # pragma: no cover - fastapi not installed here
    TestClient = None
    _TESTCLIENT_AVAILABLE = False


# --- db.py -------------------------------------------------------

def test_normalize_tour_wta_variants():
    assert normalize_tour("wta") == "wta"
    assert normalize_tour("WTA") == "wta"
    assert normalize_tour(" wta ") == "wta"


def test_normalize_tour_defaults_to_atp():
    assert normalize_tour("atp") == "atp"
    assert normalize_tour(None) == "atp"
    assert normalize_tour("") == "atp"
    assert normalize_tour("bogus") == "atp"


def test_wta_path_is_wta_db():
    assert get_sqlite_path("wta").name == "wta.db"
    assert get_sqlite_path("atp").name == "tsa.db"
    assert get_sqlite_path().name == "tsa.db"


@_NEEDS_WTA_DB
def test_wta_connection_reads_wta_tables():
    with get_connection("wta") as conn:
        row = conn.execute("SELECT COUNT(*) FROM wta_elo_current").fetchone()
    assert row[0] == 7523


# --- tennis_tools.py (WTA) --------------------------------------

@_NEEDS_WTA_DB
def test_wta_elo_swiatek_sabalenka():
    from tennis_tools import get_player_elo

    with get_connection("wta") as conn:
        swiatek = get_player_elo(conn, "Iga Swiatek", "wta")
        sabalenka = get_player_elo(conn, "Aryna Sabalenka", "wta")
    assert swiatek["overall_elo"] == 1996.3
    assert swiatek["matches_played"] == 471
    assert sabalenka["overall_elo"] == 2012.2
    assert sabalenka["matches_played"] == 584
    assert swiatek["data_as_of"].startswith("Matches imported to 2026-11-16")
    assert sabalenka["surfaces"]["Hard"]["blended_elo"] == 2025.9


@_NEEDS_WTA_DB
def test_wta_match_probability_hard_swiatek_underdog():
    from tennis_tools import get_match_probability

    with get_connection("wta") as conn:
        prob = get_match_probability(conn, "Iga Swiatek", "Aryna Sabalenka", "Hard", "wta")
    assert prob["prob_a_blended"] == 0.4271
    assert prob["prob_b_blended"] == 0.5729
    assert prob["prob_a_calibrated"] == 0.4415
    assert prob["prob_b_calibrated"] == 0.5585
    assert prob["favorite"] == "Aryna Sabalenka"
    assert prob["model"] == "K32 overall Elo + surface blend prior100 + calibration a=0.8, b=0.0"


@_NEEDS_WTA_DB
def test_wta_match_probability_overall():
    from tennis_tools import get_match_probability

    with get_connection("wta") as conn:
        prob = get_match_probability(conn, "Iga Swiatek", "Aryna Sabalenka", None, "wta")
    assert prob["prob_a_calibrated"] == 0.4817
    assert prob["prob_b_calibrated"] == 0.5183
    assert prob["favorite"] == "Aryna Sabalenka"


@_NEEDS_WTA_DB
def test_wta_head_to_head():
    from tennis_tools import get_head_to_head

    with get_connection("wta") as conn:
        h2h = get_head_to_head(conn, "Iga Swiatek", "Aryna Sabalenka", "wta")
    assert h2h["total"] == 13
    assert h2h["wins_a"] == 8
    assert h2h["wins_b"] == 5
    assert h2h["by_surface"]["Hard"] == {"total": 6, "wins_a": 3, "wins_b": 3}
    assert h2h["by_surface"]["Clay"] == {"total": 7, "wins_a": 5, "wins_b": 2}


@_NEEDS_WTA_DB
def test_atp_probability_unchanged():
    # The ATP default report must reproduce 0.5819/0.4181 exactly.
    from tennis_tools import get_match_probability

    with get_connection("atp") as conn:
        prob = get_match_probability(conn, "Jannik Sinner", "Carlos Alcaraz", "Hard", "atp")
    assert prob["prob_a_calibrated"] == 0.5819
    assert prob["prob_b_calibrated"] == 0.4181


# --- scout_report.py (WTA) --------------------------------------

@_NEEDS_WTA_DB
def test_wta_scout_report_verifies():
    from scout_report import build_scout_report, verify_scout_report

    with get_connection("wta") as conn:
        report = build_scout_report(
            conn, "Iga Swiatek", "Aryna Sabalenka", "Hard",
            "Iga Swiatek vs Aryna Sabalenka Hard", tour="wta",
            match_date="2026-12-31",
        )
    assert "error" not in report
    assert report["data_as_of"] == "2026-11-16"
    assert report["favorite"] == "Iga Swiatek"
    assert report["prob_a_calibrated"] == 0.5308
    assert report["prob_b_calibrated"] == 0.4692
    assert report["prob_a_blended"] is None
    assert "2026-11-16" in report["text"]
    assert verify_scout_report(report)["ok"] is True


@_NEEDS_WTA_DB
def test_atp_scout_report_still_verifies():
    from scout_report import build_scout_report, verify_scout_report

    with get_connection("atp") as conn:
        report = build_scout_report(
            conn, "Jannik Sinner", "Carlos Alcaraz", "Hard",
            "Jannik Sinner vs Carlos Alcaraz Hard",
        )
    assert report["data_as_of"] == "2026-12-07"
    assert verify_scout_report(report)["ok"] is True


# --- api.py (/report, /market, /matches) -------------------------

def _locked_prob(conn, name_a, name_b, surface, tour):
    """Locked-model probability for today, computed directly.

    The live /report path uses today's date, so the endpoint
    tests compare against an independent locked-model call for
    the same date instead of pinning a drifting number.
    """
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[1] / "scripts" / "paper_trading")
    )
    from local_scorer import get_locked_probability

    result = get_locked_probability(conn, name_a, name_b, surface=surface, tour=tour)
    return result["prob_a_locked"], result["prob_b_locked"]


@pytest.mark.skipif(not _TESTCLIENT_AVAILABLE, reason="fastapi/httpx not installed, TestClient tests skipped")
@_NEEDS_WTA_DB
def test_report_endpoint_tour_wta():
    client = TestClient(api.create_app())
    res = client.post("/report", json={
        "question": "Iga Swiatek vs Aryna Sabalenka Hard",
        "player_a": "Iga Swiatek",
        "player_b": "Aryna Sabalenka",
        "surface": "Hard",
        "llm": False,
        "tour": "wta",
    })
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["kind"] == "match"
    assert data["tour"] == "wta"
    assert data["verification"]["ok"] is True
    summary = data["summary"]
    assert summary["prob_a_blended"] is None
    assert summary["data_as_of"] == "2026-11-16"
    with get_connection("wta") as conn:
        prob_a, prob_b = _locked_prob(conn, "Iga Swiatek", "Aryna Sabalenka", "Hard", "wta")
    assert summary["prob_a_calibrated"] == prob_a
    assert summary["prob_b_calibrated"] == prob_b
    assert summary["favorite"] == ("Iga Swiatek" if prob_a >= prob_b else "Aryna Sabalenka")


@pytest.mark.skipif(not _TESTCLIENT_AVAILABLE, reason="fastapi/httpx not installed, TestClient tests skipped")
@_NEEDS_WTA_DB
def test_report_endpoint_tour_defaults_to_atp_and_bogus_is_atp():
    client = TestClient(api.create_app())
    body = {
        "question": "Jannik Sinner vs Carlos Alcaraz Hard",
        "player_a": "Jannik Sinner",
        "player_b": "Carlos Alcaraz",
        "surface": "Hard",
        "llm": False,
    }
    res = client.post("/report", json=body)
    assert res.status_code == 200
    assert res.json()["tour"] == "atp"
    res = client.post("/report", json={**body, "tour": "bogus"})
    assert res.status_code == 200
    assert res.json()["tour"] == "atp"
    summary = res.json()["summary"]
    assert summary["prob_a_blended"] is None
    with get_connection("atp") as conn:
        prob_a, prob_b = _locked_prob(conn, "Jannik Sinner", "Carlos Alcaraz", "Hard", "atp")
    assert summary["prob_a_calibrated"] == prob_a
    assert summary["prob_b_calibrated"] == prob_b


@pytest.mark.skipif(not _TESTCLIENT_AVAILABLE, reason="fastapi/httpx not installed, TestClient tests skipped")
@_NEEDS_WTA_DB
def test_report_endpoint_wta_player_on_atp_is_422():
    # A WTA name against the ATP database has no Elo row.
    client = TestClient(api.create_app())
    res = client.post("/report", json={
        "question": "Iga Swiatek vs Aryna Sabalenka Hard",
        "player_a": "Iga Swiatek",
        "player_b": "Aryna Sabalenka",
        "surface": "Hard",
        "llm": False,
        "tour": "atp",
    })
    assert res.status_code == 422


@pytest.mark.skipif(not _TESTCLIENT_AVAILABLE, reason="fastapi/httpx not installed, TestClient tests skipped")
def test_market_cache_is_per_tour(monkeypatch):
    # Same pair, different tour, must not share a cache entry:
    # the Kalshi series differs (KXATPMATCH vs KXWTAMATCH).
    api._market_cache.clear()
    calls = []

    def fake(player_a, player_b, tour="atp"):
        calls.append((player_a, player_b, tour))
        return {"polymarket": None, "kalshi": None}

    monkeypatch.setattr(api, "_get_market_odds", fake)
    api._get_market_odds_cached("Iga Swiatek", "Aryna Sabalenka", now=1000.0, tour="wta")
    api._get_market_odds_cached("Iga Swiatek", "Aryna Sabalenka", now=1010.0, tour="atp")
    assert len(calls) == 2
    assert calls[0][2] == "wta"
    assert calls[1][2] == "atp"


@pytest.mark.skipif(not _TESTCLIENT_AVAILABLE, reason="fastapi/httpx not installed, TestClient tests skipped")
def test_matches_endpoint_tour_param(monkeypatch):
    # The endpoint passes the tour through and echoes it.
    api._matches_cache.clear()
    seen = []

    def fake(tour="atp"):
        seen.append(tour)
        return []

    monkeypatch.setattr(api, "_get_upcoming_matches", fake)
    client = TestClient(api.create_app())
    res = client.get("/matches?tour=wta")
    assert res.status_code == 200
    assert res.json()["matches"] == []
    assert res.json()["tour"] == "wta"
    assert seen == ["wta"]


# --- market_odds.py (Kalshi WTA series) --------------------------

def test_kalshi_wta_series_in_url():
    from market_odds import get_kalshi_odds

    urls = []

    def http_get(url, timeout=10):
        urls.append(url)
        return {"markets": [{
            "title": "Diane Parry wins",
            "event_ticker": "KXWTAMATCH-26NOV22PARGIB",
            "ticker": "KXWTAMATCH-26NOV22PARGIB-PAR",
            "status": "active",
            "yes_bid": 40,
            "yes_ask": 44,
            "volume": 100,
        }]}

    result = get_kalshi_odds("Diane Parry", "Talia Gibson", http_get=http_get, tour="wta")
    assert urls and "series_ticker=KXWTAMATCH" in urls[0]
    assert "KXATPMATCH" not in urls[0]
    assert result is not None
    assert result["prob_a"] == 0.42
    assert result["prob_b"] == 0.58


def test_kalshi_atp_series_unchanged():
    from market_odds import get_kalshi_odds

    urls = []

    def http_get(url, timeout=10):
        urls.append(url)
        return {"markets": []}

    assert get_kalshi_odds("Jannik Sinner", "Carlos Alcaraz", http_get=http_get) is None
    assert urls and "series_ticker=KXATPMATCH" in urls[0]


# --- upcoming_matches.py (WTA filter) ----------------------------

def test_wta_tour_level_names():
    from upcoming_matches import _is_atp_tour_level, _is_wta_tour_level

    assert _is_wta_tour_level("Brisbane International") is True
    assert _is_wta_tour_level("WTA Finals") is True
    assert _is_wta_tour_level("Australian Open") is True
    assert _is_wta_tour_level("W35 Pune") is False
    assert _is_wta_tour_level("Billie Jean King Cup") is False
    assert _is_wta_tour_level("Davis Cup") is False
    # The ATP rule excludes WTA-named events; the WTA rule does not.
    assert _is_atp_tour_level("WTA Finals") is False


_NOW = datetime(2026, 12, 30, tzinfo=timezone.utc)


def _event(title, start, markets):
    return {"title": title, "startDate": start, "closed": False, "active": True, "markets": markets}


def _winner_market(question, outcomes, prices, volume=1200):
    return {
        "question": question,
        "slug": "some-event",
        "volume": volume,
        "closed": False,
        "outcomes": outcomes,
        "outcomePrices": prices,
        "clobTokenIds": "[]",
    }


def _payload(events):
    def http_get(url, timeout=10):
        return {"events": events}

    return http_get


def test_wta_strip_uses_player_filter():
    from upcoming_matches import get_upcoming_matches

    # Same tournament name for both tours: the keyword rule
    # alone cannot separate them, so the player filter must.
    events = [
        _event(
            "Brisbane International: Iga Swiatek vs Aryna Sabalenka",
            "2027-01-04T00:00:00Z",
            [_winner_market(
                "Brisbane International: Iga Swiatek vs Aryna Sabalenka",
                ["Iga Swiatek", "Aryna Sabalenka"], '["0.45", "0.55"]',
            )],
        ),
        _event(
            "Brisbane International: Jannik Sinner vs Carlos Alcaraz",
            "2027-01-04T02:00:00Z",
            [_winner_market(
                "Brisbane International: Jannik Sinner vs Carlos Alcaraz",
                ["Jannik Sinner", "Carlos Alcaraz"], '["0.58", "0.42"]',
            )],
        ),
    ]

    def wta_only(player_a, player_b):
        return {player_a, player_b} <= {"Iga Swiatek", "Aryna Sabalenka"}

    result = get_upcoming_matches(
        http_get=_payload(events), now=_NOW, tour="wta", player_filter=wta_only
    )
    assert len(result) == 1
    assert result[0]["player_a"] == "Iga Swiatek"
    assert result[0]["player_b"] == "Aryna Sabalenka"
    assert result[0]["polymarket"]["prob_a"] == 0.45


# --- eval.py (WTA cases) -----------------------------------------

@_NEEDS_WTA_DB
def test_wta_eval_cases_all_pass():
    from eval import load_cases, run_eval

    cases_path = Path(__file__).resolve().parents[1] / "eval" / "cases-wta.jsonl"
    cases = load_cases(str(cases_path))
    assert len(cases) == 9
    with get_connection("atp") as conn:
        # Deliberately the ATP connection: the WTA cases must
        # open the WTA database themselves (mixed-file path).
        summary = run_eval(conn, cases, failures_path=None, tour="wta")
    assert summary["failed"] == 0, summary["results"]
    assert summary["passed"] == 9


@_NEEDS_WTA_DB
def test_wta_eval_case_ids():
    from eval import load_cases

    cases_path = Path(__file__).resolve().parents[1] / "eval" / "cases-wta.jsonl"
    ids = [c["id"] for c in load_cases(str(cases_path))]
    assert ids == [
        "match-hard-swiatek-sabalenka",
        "match-overall-swiatek-sabalenka",
        "elo-swiatek",
        "elo-sabalenka",
        "form-sabalenka",
        "h2h-swiatek-sabalenka",
        "surface-sabalenka",
        "ambiguous-wang",
        "unknown-wta",
    ]
