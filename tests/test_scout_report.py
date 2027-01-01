"""Unit tests for Week 4 Step 2 templated scouting report.

Run from the project root ~/TSA:
    python -m pytest tests/test_scout_report.py -v

Pure verifier tests run everywhere, no database needed. They use
small hand-built reports, so they check the verifier logic itself,
not the database.
The database end-to-end test runs only when the SQLite database file exists,
otherwise it is skipped. On the Mac, with .env loaded, it asks for
Sinner vs Alcaraz Hard and checks the known locked-model numbers
(match_date 2026-12-31, pinned so the date-sensitive locked model
does not drift): favorite Carlos Alcaraz, locked 0.4642, model
tag present, verifier ok. If that check fails, the report
builder must not be trusted yet.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from db import get_connection, get_sqlite_path

from scout_report import detect_language, verify_scout_report


def test_detect_language_english_default():
    assert detect_language(None) == "en"
    assert detect_language("") == "en"
    assert detect_language("Jannik Sinner vs Carlos Alcaraz Hard") == "en"


def test_detect_language_chinese():
    assert detect_language("Jannik Sinner 对 Carlos Alcaraz 硬地谁是热门") == "zh"
    assert detect_language("谁是热门") == "zh"


def _base_report():
    # A minimal report that follows the template rules: every number
    # is either in values or in ALLOWED_PARAMETERS, tags are correct.
    # The model tag's digits (23, 4) are verifier values, like the
    # real builder adds them.
    text = (
        "Final probability: Jannik Sinner 0.4642, "
        "Carlos Alcaraz 0.5358 [Model: ATP 23-col D4]\n"
        "Data as of 2026-12-07, not live."
    )
    return {
        "text": text,
        "values": ["0.4642", "0.5358", "23", "4"],
        "tags": ["[Model: ATP 23-col D4]"],
        "surface_applied": True,
    }


def test_verifier_passes_for_correct_report():
    check = verify_scout_report(_base_report())
    assert check["ok"] is True
    assert check["missing_values"] == []
    assert check["unexpected_numbers"] == []
    assert check["tag_error"] is None


def test_verifier_catches_invented_number():
    report = _base_report()
    report["text"] = report["text"] + "\nInvented number 9999 here."
    check = verify_scout_report(report)
    assert check["ok"] is False
    assert "9999" in check["unexpected_numbers"]


def test_verifier_catches_missing_value():
    report = _base_report()
    report["values"] = ["0.4642", "0.5358", "23", "4", "0.1234"]
    check = verify_scout_report(report)
    assert check["ok"] is False
    assert "0.1234" in check["missing_values"]


def test_verifier_catches_missing_model_tag():
    report = _base_report()
    report["text"] = report["text"].replace("[Model: ATP 23-col D4]", "")
    report["tags"] = []
    check = verify_scout_report(report)
    assert check["ok"] is False
    assert check["tag_error"] == "model tag missing"


def test_verifier_requires_model_tag_even_without_surface():
    # The model tag is required whether or not a surface was
    # applied; there is no surface tag any more.
    report = {
        "text": (
            "Final probability: Jannik Sinner 0.4538, "
            "Carlos Alcaraz 0.5462\n"
            "Data as of 2026-12-07, not live."
        ),
        "values": ["0.4538", "0.5462", "23", "4"],
        "tags": [],
        "surface_applied": False,
    }
    check = verify_scout_report(report)
    assert check["ok"] is False
    assert check["tag_error"] == "model tag missing"


def test_verifier_passes_overall_only_report_with_model_tag():
    report = {
        "text": (
            "Final probability: Jannik Sinner 0.4538, "
            "Carlos Alcaraz 0.5462 [Model: ATP 23-col D4]\n"
            "Data as of 2026-12-07, not live."
        ),
        "values": ["0.4538", "0.5462", "23", "4"],
        "tags": ["[Model: ATP 23-col D4]"],
        "surface_applied": False,
    }
    check = verify_scout_report(report)
    assert check["ok"] is True


@pytest.mark.skipif(not get_sqlite_path().exists(), reason="SQLite database file not found; set SQLITE_PATH or build it with scripts/pg_to_sqlite.py")
def test_sinner_alcaraz_hard_report_end_to_end():

    from scout_report import build_scout_report

    with get_connection() as conn:
        report = build_scout_report(
            conn, "Jannik Sinner", "Carlos Alcaraz", "Hard",
            match_date="2026-12-31",
        )
    assert "error" not in report
    assert report["favorite"] == "Carlos Alcaraz"
    assert report["prob_a_calibrated"] == 0.4642
    assert report["prob_a_blended"] is None
    assert report["prob_b_blended"] is None
    assert report["surface_applied"] is True
    assert any("Model" in t for t in report["tags"])
    assert "0.4642" in report["text"]
    assert "2300.0" in report["text"]
    assert "2251.7" in report["text"]
    assert "2221.3" in report["text"]
    assert "2179.9" in report["text"]
    # Head-to-head, verified in Week 3.
    assert "17" in report["text"]
    check = verify_scout_report(report)
    assert check["ok"] is True, check


@pytest.mark.skipif(not get_sqlite_path().exists(), reason="SQLite database file not found; set SQLITE_PATH or build it with scripts/pg_to_sqlite.py")
def test_sinner_alcaraz_overall_only_report_has_no_surface_tag():

    from scout_report import build_scout_report, verify_scout_report

    with get_connection() as conn:
        report = build_scout_report(
            conn, "Jannik Sinner", "Carlos Alcaraz", None,
            match_date="2026-12-31",
        )
    assert "error" not in report
    assert report["favorite"] == "Carlos Alcaraz"
    assert report["prob_a_calibrated"] == 0.4538
    assert report["prob_a_blended"] is None
    assert report["surface_applied"] is False
    assert "Model" in report["text"]
    assert "0.4538" in report["text"]
    check = verify_scout_report(report)
    assert check["ok"] is True, check


@pytest.mark.skipif(not get_sqlite_path().exists(), reason="SQLite database file not found; set SQLITE_PATH or build it with scripts/pg_to_sqlite.py")
def test_sinner_alcaraz_hard_chinese_report():

    from scout_report import build_scout_report, verify_scout_report

    with get_connection() as conn:
        report = build_scout_report(
            conn,
            "Jannik Sinner",
            "Carlos Alcaraz",
            "Hard",
            "Jannik Sinner 对 Carlos Alcaraz 硬地谁是热门",
            match_date="2026-12-31",
        )
    assert "error" not in report
    assert "模型" in report["text"]
    assert "最终概率" in report["text"]
    assert "0.4642" in report["text"]
    check = verify_scout_report(report)
    assert check["ok"] is True, check


@pytest.mark.skipif(not get_sqlite_path().exists(), reason="SQLite database file not found; set SQLITE_PATH or build it with scripts/pg_to_sqlite.py")
def test_unknown_player_returns_error_not_report():

    from scout_report import build_scout_report

    with get_connection() as conn:
        report = build_scout_report(conn, "Not A Real Player XYZ", "Carlos Alcaraz", "Hard")
    assert "error" in report
