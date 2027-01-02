"""Unit tests for Week 9 live upcoming matches.

Run from the project root ~/TSA:
    python -m pytest tests/test_upcoming_matches.py -v

No network, no database, no API key. Tests inject a fake
http_get that returns a fixed Gamma events payload, so they
run everywhere and never touch Polymarket.
"""

import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import api
from fastapi.testclient import TestClient
from upcoming_matches import _is_atp_tour_level, get_upcoming_matches

# Fixed reference time for the stub payloads below (all dated
# 2026-11-08 to 2026-11-10), so the started-match filter
# does not drop them. The filter is tested separately.
_NOW = datetime(2026, 11, 9, tzinfo=timezone.utc)


def _event(title, start, markets, closed=False):
    return {
        "title": title,
        "startDate": start,
        "closed": closed,
        "active": not closed,
        "markets": markets,
    }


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
        assert "gamma-api.polymarket.com/events" in url
        assert "tag_slug=tennis" in url
        return {"events": events}

    return http_get


def test_returns_soonest_match_winner_first():
    late = _event(
        "Moselle Open: Nicolas Mejia vs Max Hans Rehberg",
        "2026-11-10T00:06:26Z",
        [_winner_market(
            "Moselle Open: Nicolas Mejia vs Max Hans Rehberg",
            ["Nicolas Mejia", "Max Hans Rehberg"],
            '["0.485", "0.515"]',
        )],
    )
    early = _event(
        "BNP Paribas Nordic Open: Benjamin Bonzi vs Tom Gentzsch",
        "2026-11-10T00:05:00Z",
        [_winner_market(
            "BNP Paribas Nordic Open: Benjamin Bonzi vs Tom Gentzsch",
            ["Benjamin Bonzi", "Tom Gentzsch"],
            '["0.5", "0.5"]',
        )],
    )
    result = get_upcoming_matches(http_get=_payload([late, early]), now=_NOW)
    assert len(result) == 2
    assert result[0]["player_a"] == "Benjamin Bonzi"
    assert result[0]["player_b"] == "Tom Gentzsch"
    assert result[0]["tournament"] == "BNP Paribas Nordic Open"
    assert result[0]["start_time"] == "2026-11-10T00:05:00Z"
    assert result[0]["polymarket"]["prob_a"] == 0.5
    assert result[0]["polymarket"]["prob_b"] == 0.5
    assert result[0]["polymarket"]["volume"] == 1200.0
    assert result[1]["player_a"] == "Nicolas Mejia"
    assert result[1]["polymarket"]["prob_a"] == 0.485
    assert result[1]["polymarket"]["prob_b"] == 0.515


def test_limit_four():
    events = [
        _event(
            f"Moselle Open: Player A{i} vs Player B{i}",
            f"2026-11-10T00:0{i}:00Z",
            [_winner_market(
                f"Moselle Open: Player A{i} vs Player B{i}",
                [f"Player A{i}", f"Player B{i}"],
                '["0.5", "0.5"]',
            )],
        )
        for i in range(5)
    ]
    result = get_upcoming_matches(http_get=_payload(events), now=_NOW)
    assert len(result) == 4
    assert result[0]["player_a"] == "Player A0"
    assert result[3]["player_a"] == "Player A3"


def test_prop_market_skipped():
    prop = _event(
        "Moselle Open: Nicolas Mejia vs Max Hans Rehberg",
        "2026-11-10T00:06:26Z",
        [_winner_market(
            "Set 1 Winner: Nicolas Mejia vs Max Hans Rehberg",
            ["Nicolas Mejia", "Max Hans Rehberg"],
            '["0.6", "0.4"]',
        )],
    )
    result = get_upcoming_matches(http_get=_payload([prop]))
    assert result == []


def test_closed_event_skipped():
    closed = _event(
        "Moselle Open: Nicolas Mejia vs Max Hans Rehberg",
        "2026-11-10T00:06:26Z",
        [_winner_market(
            "Moselle Open: Nicolas Mejia vs Max Hans Rehberg",
            ["Nicolas Mejia", "Max Hans Rehberg"],
            '["0.485", "0.515"]',
        )],
        closed=True,
    )
    result = get_upcoming_matches(http_get=_payload([closed]))
    assert result == []


def test_doubles_event_skipped():
    doubles = _event(
        "BNP Paribas Nordic Open (Doubles): Frantzen/Stevens vs Nouza/Venus",
        "2026-11-08T05:10:29Z",
        [_winner_market(
            "BNP Paribas Nordic Open (Doubles): Frantzen/Stevens vs Nouza/Venus",
            ["Frantzen/Stevens", "Nouza/Venus"],
            '["0.5", "0.5"]',
        )],
    )
    result = get_upcoming_matches(http_get=_payload([doubles]))
    assert result == []


def test_non_match_event_skipped():
    outright = _event(
        "Will Novak Djokovic announce his retirement by...?",
        "2026-07-23T17:15:29Z",
        [_winner_market(
            "Will Novak Djokovic announce his retirement by...?",
            ["Yes", "No"],
            '["0.1", "0.9"]',
        )],
    )
    result = get_upcoming_matches(http_get=_payload([outright]))
    assert result == []


def test_no_prices_returns_polymarket_none():
    no_price = _event(
        "Moselle Open: Nicolas Mejia vs Max Hans Rehberg",
        "2026-11-10T00:06:26Z",
        [{
            "question": "Moselle Open: Nicolas Mejia vs Max Hans Rehberg",
            "slug": "some-event",
            "volume": None,
            "closed": False,
            "outcomes": ["Nicolas Mejia", "Max Hans Rehberg"],
            "outcomePrices": None,
            "clobTokenIds": "[]",
        }],
    )
    result = get_upcoming_matches(http_get=_payload([no_price]), now=_NOW)
    assert len(result) == 1
    assert result[0]["player_a"] == "Nicolas Mejia"
    assert result[0]["polymarket"] is None


def test_started_match_skipped():
    # A match whose scheduled start is more than the 30-minute
    # grace in the past is not upcoming, even though its market
    # is still active (Polymarket leaves the market open after
    # the match ends; seen 2026-11-21, Alcaraz vs Shelton at
    # 0.9995 two hours after its start). A match inside the
    # grace (delayed start) still shows.
    now = datetime(2026, 11, 10, 12, 0, 0, tzinfo=timezone.utc)
    finished = _event(
        "Moselle Open: Player A vs Player B",
        "2026-11-10T09:40:00Z",
        [_winner_market(
            "Moselle Open: Player A vs Player B",
            ["Player A", "Player B"],
            '["0.9995", "0.0005"]',
        )],
    )
    delayed = _event(
        "Moselle Open: Player C vs Player D",
        "2026-11-10T11:50:00Z",
        [_winner_market(
            "Moselle Open: Player C vs Player D",
            ["Player C", "Player D"],
            '["0.485", "0.515"]',
        )],
    )
    result = get_upcoming_matches(
        http_get=_payload([finished, delayed]), now=now)
    assert len(result) == 1
    assert result[0]["player_a"] == "Player C"


def test_http_error_returns_empty_list():
    def http_get(url, timeout=10):
        raise RuntimeError("network down")

    assert get_upcoming_matches(http_get=http_get) == []


def test_unrecognised_payload_returns_empty_list():
    def http_get(url, timeout=10):
        return {"weird": True}

    assert get_upcoming_matches(http_get=http_get) == []


def test_atp_tour_level_names():
    included = [
        "BNP Paribas Nordic Open",
        "Rolex Paris Masters",
        "Moselle Open",
        "Belgrade Open",
        "Nitto ATP Finals",
        "Next Gen ATP Finals",
        "Australian Open",
        "US Open",
        "Roland Garros",
        "Wimbledon",
        "Adelaide International",
        "Grand Prix Hassan II",
        "U.S. Men's Clay Court Championship",
        "Mallorca Championships",
        "ASB Classic",
    ]
    excluded = [
        "Orleans",
        "Knoxville",
        "Lima",
        "Monastir",
        "Hersonissos 3",
        "Sopo",
        "W15 Sharm ElSheikh",
        "W15 Antalya",
        "M15 Heraklion",
        "M15 Sharm ElSheikh",
        "W35 Heraklion",
        "Davis Cup",
        "Laver Cup",
        "United Cup",
        "Hopman Cup",
        "Billie Jean King Cup",
        "",
        None,
    ]
    for name in included:
        assert _is_atp_tour_level(name) is True, name
    for name in excluded:
        assert _is_atp_tour_level(name) is False, name


def test_challenger_and_itf_events_excluded():
    events = [
        _event(
            f"{tourn}: Player A{i} vs Player B{i}",
            f"2026-11-10T00:0{i}:00Z",
            [_winner_market(
                f"{tourn}: Player A{i} vs Player B{i}",
                [f"Player A{i}", f"Player B{i}"],
                '["0.5", "0.5"]',
            )],
        )
        for i, tourn in enumerate([
            "Orleans", "Knoxville", "W15 Sharm ElSheikh",
            "M15 Heraklion", "Hersonissos 3",
        ])
    ]
    assert get_upcoming_matches(http_get=_payload(events)) == []


def test_level_filter_applies_before_limit():
    challengers = [
        _event(
            f"Orleans: Player C{i} vs Player D{i}",
            f"2026-11-10T00:0{i}:00Z",
            [_winner_market(
                f"Orleans: Player C{i} vs Player D{i}",
                [f"Player C{i}", f"Player D{i}"],
                '["0.5", "0.5"]',
            )],
        )
        for i in range(5)
    ]
    tour = [
        _event(
            "BNP Paribas Nordic Open: Lorenzo Sonego vs Alejandro Tabilo",
            "2026-11-10T00:06:00Z",
            [_winner_market(
                "BNP Paribas Nordic Open: Lorenzo Sonego vs Alejandro Tabilo",
                ["Lorenzo Sonego", "Alejandro Tabilo"],
                '["0.52", "0.48"]',
            )],
        ),
        _event(
            "Moselle Open: Alexander Shevchenko vs Casper Ruud",
            "2026-11-10T00:07:00Z",
            [_winner_market(
                "Moselle Open: Alexander Shevchenko vs Casper Ruud",
                ["Alexander Shevchenko", "Casper Ruud"],
                '["0.4", "0.6"]',
            )],
        ),
    ]
    result = get_upcoming_matches(http_get=_payload(challengers + tour), now=_NOW)
    assert len(result) == 2
    assert result[0]["tournament"] == "BNP Paribas Nordic Open"
    assert result[1]["tournament"] == "Moselle Open"


def test_matches_endpoint_returns_list(monkeypatch):
    fixed = [{
        "tournament": "Knoxville",
        "player_a": "Nicolas Mejia",
        "player_b": "Max Hans Rehberg",
        "start_time": "2026-11-10T00:06:26Z",
        "polymarket": {"prob_a": 0.485, "prob_b": 0.515, "volume": 1200.0},
    }]
    monkeypatch.setattr(api, "_get_upcoming_matches", lambda tour="atp": fixed)
    client = TestClient(api.create_app())
    res = client.get("/matches")
    assert res.status_code == 200
    data = res.json()
    assert data["matches"] == fixed
    assert data["fetched_at"] is not None


def test_wta_finals_excluded():
    """WTA Finals carries 'finals' but is not an ATP event.

    The TSA model only covers ATP players, so a WTA matchup
    would fail the report. Verified live 2026-11-15: the WTA
    Finals (Svitolina vs Andreeva) surfaced once pagination
    reached it, and it must be filtered out.
    """
    assert _is_atp_tour_level("WTA Finals, Final Stage") is False
    wta = _event(
        "WTA Finals, Final Stage: Elina Svitolina vs Mirra Andreeva",
        "2026-11-14T23:14:10Z",
        [_winner_market(
            "WTA Finals, Final Stage: Elina Svitolina vs Mirra Andreeva",
            ["Elina Svitolina", "Mirra Andreeva"],
            '["0.285", "0.715"]',
        )],
    )
    atp = _event(
        "ATP World Tour Finals, John McEnroe Group: Ben Shelton vs Arthur Fils",
        "2026-11-13T00:05:26Z",
        [_winner_market(
            "ATP World Tour Finals, John McEnroe Group: Ben Shelton vs Arthur Fils",
            ["Ben Shelton", "Arthur Fils"],
            '["0.615", "0.385"]',
        )],
    )
    result = get_upcoming_matches(http_get=_payload([wta, atp]), now=_NOW)
    assert len(result) == 1
    assert result[0]["player_a"] == "Ben Shelton"


def test_match_time_prefers_start_time_over_start_date():
    """The match time is startTime, not startDate (creation).

    Verified live 2026-11-15: the ATP Finals markets were
    created 2026-11-13 (startDate) for matches played
    2026-11-15 (startTime). The strip must show the match
    time, and sort by it.
    """
    late_created_early_match = _event(
        "ATP World Tour Finals, John McEnroe Group: Ben Shelton vs Arthur Fils",
        "2026-11-13T00:05:26Z",
        [_winner_market(
            "ATP World Tour Finals, John McEnroe Group: Ben Shelton vs Arthur Fils",
            ["Ben Shelton", "Arthur Fils"],
            '["0.615", "0.385"]',
        )],
    )
    late_created_early_match["startTime"] = "2026-11-15T19:35:00Z"
    early_created_late_match = _event(
        "Moselle Open: Nicolas Mejia vs Max Hans Rehberg",
        "2026-11-10T00:06:26Z",
        [_winner_market(
            "Moselle Open: Nicolas Mejia vs Max Hans Rehberg",
            ["Nicolas Mejia", "Max Hans Rehberg"],
            '["0.485", "0.515"]',
        )],
    )
    early_created_late_match["startTime"] = "2026-11-16T13:00:00Z"
    result = get_upcoming_matches(
        http_get=_payload([early_created_late_match, late_created_early_match]),
        now=_NOW,
    )
    assert len(result) == 2
    # Sorted by match time (Nov 15 before Nov 16), not by
    # creation (Nov 13 before Nov 10 would invert it).
    assert result[0]["player_a"] == "Ben Shelton"
    assert result[0]["start_time"] == "2026-11-15T19:35:00Z"
    assert result[1]["player_a"] == "Nicolas Mejia"
    assert result[1]["start_time"] == "2026-11-16T13:00:00Z"


def _atp_only_filter(player_a, player_b):
    """Stand-in for the API layer's ATP player-table check."""
    atp = {"Ben Shelton", "Arthur Fils", "Lorenzo Sonego", "Alejandro Tabilo"}
    return player_a in atp and player_b in atp


def _wta_only_filter(player_a, player_b):
    """Stand-in for the API layer's WTA player-table check."""
    wta = {"Aryna Sabalenka", "Iga Swiatek", "Mary Stoiana", "Anna Siskova"}
    return player_a in wta and player_b in wta


def test_atp_player_filter_excludes_wta_match_at_shared_name_event():
    """A WTA match at a shared-name event is not an ATP match.

    "ASB Classic" passes the ATP keyword level rule
    ("classic"), and the Gamma feed carries no tour label,
    so without a player filter the ATP strip showed WTA ASB
    Classic qualifiers (seen live 2027-01-02: Mary Stoiana
    vs Anna Siskova in the ATP strip, scored as ATP by the
    paper-trading snapshot). With the ATP player filter the
    WTA match is dropped and the ATP match stays.
    """
    wta = _event(
        "ASB Classic, Qualification: Mary Stoiana vs Anna Siskova",
        "2026-11-10T00:05:00Z",
        [_winner_market(
            "ASB Classic, Qualification: Mary Stoiana vs Anna Siskova",
            ["Mary Stoiana", "Anna Siskova"],
            '["0.655", "0.345"]',
        )],
    )
    atp = _event(
        "Moselle Open: Ben Shelton vs Arthur Fils",
        "2026-11-10T00:06:00Z",
        [_winner_market(
            "Moselle Open: Ben Shelton vs Arthur Fils",
            ["Ben Shelton", "Arthur Fils"],
            '["0.615", "0.385"]',
        )],
    )
    # Without the filter the WTA match passes the keyword
    # rule: this is the bug, and why the API layer must
    # always pass a player filter.
    assert len(get_upcoming_matches(
        http_get=_payload([wta, atp]), now=_NOW, tour="atp")) == 2
    result = get_upcoming_matches(
        http_get=_payload([wta, atp]), now=_NOW, tour="atp",
        player_filter=_atp_only_filter)
    assert len(result) == 1
    assert result[0]["player_a"] == "Ben Shelton"


def test_atp_player_filter_applies_before_limit():
    """The player filter runs during the scan, not after it.

    Five WTA matches would fill the 4-match limit on their
    own; the two ATP matches behind them must still show.
    """
    wta_events = [
        _event(
            f"ASB Classic, Qualification: WTA A{i} vs WTA B{i}",
            f"2026-11-10T00:0{i}:00Z",
            [_winner_market(
                f"ASB Classic, Qualification: WTA A{i} vs WTA B{i}",
                [f"WTA A{i}", f"WTA B{i}"],
                '["0.5", "0.5"]',
            )],
        )
        for i in range(5)
    ]
    atp_events = [
        _event(
            "BNP Paribas Nordic Open: Lorenzo Sonego vs Alejandro Tabilo",
            "2026-11-10T00:06:00Z",
            [_winner_market(
                "BNP Paribas Nordic Open: Lorenzo Sonego vs Alejandro Tabilo",
                ["Lorenzo Sonego", "Alejandro Tabilo"],
                '["0.52", "0.48"]',
            )],
        ),
        _event(
            "Moselle Open: Ben Shelton vs Arthur Fils",
            "2026-11-10T00:07:00Z",
            [_winner_market(
                "Moselle Open: Ben Shelton vs Arthur Fils",
                ["Ben Shelton", "Arthur Fils"],
                '["0.615", "0.385"]',
            )],
        ),
    ]
    result = get_upcoming_matches(
        http_get=_payload(wta_events + atp_events), now=_NOW, tour="atp",
        player_filter=_atp_only_filter)
    assert len(result) == 2
    assert result[0]["tournament"] == "BNP Paribas Nordic Open"
    assert result[1]["tournament"] == "Moselle Open"


def test_wta_player_filter_excludes_atp_match_at_shared_name_event():
    """Mirror case for the WTA strip: an ATP match at a
    shared-name event ("Australian Open" passes the WTA
    keyword rule too) is dropped by the WTA player filter.
    """
    atp = _event(
        "Australian Open: Jannik Sinner vs Carlos Alcaraz",
        "2026-11-10T00:05:00Z",
        [_winner_market(
            "Australian Open: Jannik Sinner vs Carlos Alcaraz",
            ["Jannik Sinner", "Carlos Alcaraz"],
            '["0.6", "0.4"]',
        )],
    )
    wta = _event(
        "ASB Classic: Aryna Sabalenka vs Iga Swiatek",
        "2026-11-10T00:06:00Z",
        [_winner_market(
            "ASB Classic: Aryna Sabalenka vs Iga Swiatek",
            ["Aryna Sabalenka", "Iga Swiatek"],
            '["0.55", "0.45"]',
        )],
    )
    result = get_upcoming_matches(
        http_get=_payload([atp, wta]), now=_NOW, tour="wta",
        player_filter=_wta_only_filter)
    assert len(result) == 1
    assert result[0]["player_a"] == "Aryna Sabalenka"
