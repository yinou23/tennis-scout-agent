"""Unit tests for Week 4 Step 4 LLM writer and upgraded verifier.

Run from the project root ~/TSA:
    python -m pytest tests/test_writer_llm.py -v

Pure tests run everywhere, no database, no LangGraph, and no real
LLM API call. They inject fake api_caller and fake writer
functions. A fake writer that returns a correct rewrite proves
the graph plumbing and the verifier, not LLM intelligence.
The database graph tests run only when the SQLite database file exists,
otherwise they are skipped. On the Mac, with .env loaded, they
run the LLM graph with a fake writer (not a real API call) for
Sinner vs Alcaraz Hard, and check the known locked-model numbers
and verifier ok. The fake writer builds its text from the real
report, so the date-sensitive locked probability does not need
pinning. A real LLM demo is a manual run of
scripts/writer_llm.py with a key in .env, and it must pass the
verifier, otherwise it is an error, not a report. That manual
demo is NOT in this test file, on purpose, so tests do not burn
quota and do not flake on a 503.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from db import get_connection, get_sqlite_path

from writer_llm import (
    build_writer_prompt,
    run_llm_graph,
    verify_llm_report,
    write_report_with_llm,
)


def _fake_templated_report():
    # Mimics the real Step 2 report dict for Sinner vs Alcaraz Hard,
    # with the fields verify_llm_report actually reads. The locked
    # model has no blended probability, so blended is None and the
    # model tag's digits (23, 4) are verifier values, like the
    # real builder adds them. Probabilities are the locked values
    # at match_date 2026-12-31.
    return {
        "text": (
            "Final probability: Jannik Sinner 0.4642, Carlos Alcaraz 0.5358 "
            "[Model: ATP 23-col D4]\n"
            "Elo: Jannik Sinner overall 2300.0, Hard blended 2251.7; "
            "Carlos Alcaraz overall 2221.3, Hard blended 2179.9. "
            "Head-to-head: 17 meetings, Jannik Sinner 7 wins, Carlos Alcaraz 10 wins. "
            "Data as of 2026-12-07, not live."
        ),
        "values": [
            "0.4642", "0.5358", "23", "4",
            "2300.0", "2251.7", "2221.3", "2179.9",
            "17", "7", "10",
        ],
        "tags": ["[Model: ATP 23-col D4]"],
        "surface": "Hard",
        "surface_applied": True,
        "prob_a_calibrated": 0.4642,
        "prob_b_calibrated": 0.5358,
        "prob_a_blended": None,
        "prob_b_blended": None,
        "tools": {
            "match": {
                "player_a": {"overall_elo": 2300.0, "blended_elo": 2251.7},
                "player_b": {"overall_elo": 2221.3, "blended_elo": 2179.9},
            },
            "h2h": {"total": 17, "wins_a": 7, "wins_b": 10},
        },
    }


def _correct_llm_text():
    return (
        "Carlos Alcaraz is the favorite on Hard. "
        "Final probability: Jannik Sinner 0.4642, Carlos Alcaraz 0.5358 "
        "[Model: ATP 23-col D4] "
        "Elo: Jannik Sinner overall 2300.0, Hard blended 2251.7; "
        "Carlos Alcaraz overall 2221.3, Hard blended 2179.9. "
        "Head-to-head: 17 meetings, Jannik Sinner 7 wins, Carlos Alcaraz 10 wins. "
        "Data as of 2026-12-07, not live."
    )


def _llm_text_from_report(report):
    """Build a correct LLM-style rewrite from a real report dict.

    The fake writer in the end-to-end test uses the report's own
    numbers, so the date-sensitive locked probability never needs
    hardcoding here.
    """
    match = report["tools"]["match"]
    h2h = report["tools"]["h2h"]
    tag = report["tags"][0]
    fav = report["favorite"]
    return (
        f"{fav} is the favorite on Hard. "
        f"Final probability: Jannik Sinner {report['prob_a_calibrated']:.4f}, "
        f"Carlos Alcaraz {report['prob_b_calibrated']:.4f} {tag} "
        f"Elo: Jannik Sinner overall {match['player_a']['overall_elo']:.1f}, "
        f"Hard blended {match['player_a']['blended_elo']:.1f}; "
        f"Carlos Alcaraz overall {match['player_b']['overall_elo']:.1f}, "
        f"Hard blended {match['player_b']['blended_elo']:.1f}. "
        f"Head-to-head: {h2h['total']} meetings, Jannik Sinner {h2h['wins_a']} wins, "
        f"Carlos Alcaraz {h2h['wins_b']} wins. "
        f"Data as of {report['data_as_of']}, not live."
    )


def test_verify_passes_for_correct_rewrite():
    check = verify_llm_report(_correct_llm_text(), _fake_templated_report())
    assert check["ok"] is True, check


def test_verify_catches_invented_number():
    text = _correct_llm_text() + " The model also says 0.9999."
    check = verify_llm_report(text, _fake_templated_report())
    assert check["ok"] is False
    assert "0.9999" in check["unexpected_numbers"]


def test_verify_catches_percent_conversion():
    text = _correct_llm_text().replace("0.4642", "46.42%")
    check = verify_llm_report(text, _fake_templated_report())
    assert check["ok"] is False
    assert "46.42" in check["unexpected_numbers"]
    assert "0.4642" in check["missing_required"]


def test_verify_catches_rounded_probability():
    text = _correct_llm_text().replace("0.4642", "0.46")
    check = verify_llm_report(text, _fake_templated_report())
    assert check["ok"] is False
    assert "0.46" in check["unexpected_numbers"]
    assert "0.4642" in check["missing_required"]


def test_verify_catches_missing_model_tag():
    text = _correct_llm_text().replace("[Model: ATP 23-col D4] ", "")
    check = verify_llm_report(text, _fake_templated_report())
    assert check["ok"] is False
    assert check["tag_error"] == "model tag missing"


def test_verify_allows_omitting_minor_value():
    # A non-required value may be omitted. Here the templated
    # report gains an extra career-wins value 363, the LLM text
    # does not mention 363, and the verifier must still pass,
    # because it only requires the required numbers, not every
    # templated value. This is the deliberate difference from
    # the template verifier in Step 2.
    template = _fake_templated_report()
    template["values"] = template["values"] + ["363"]
    check = verify_llm_report(_correct_llm_text(), template)
    assert check["ok"] is True, check
    assert "363" not in check["missing_required"]


def test_writer_prompt_contains_template_and_rules():
    prompt = build_writer_prompt(_fake_templated_report()["text"], "Jannik Sinner vs Carlos Alcaraz Hard")
    assert "0.4642" in prompt
    assert "Do not add any number" in prompt
    assert "46.42" not in prompt or "not 46.42" in prompt


def test_write_with_fake_api_caller_returns_text_not_error():
    def fake_caller(prompt, model):
        assert "0.4642" in prompt
        assert model == "gemini-3.5-flash-lite"
        return _correct_llm_text()

    result = write_report_with_llm(_fake_templated_report(), "Jannik Sinner vs Carlos Alcaraz Hard", api_caller=fake_caller)
    assert "error" not in result
    assert result["text"] == _correct_llm_text()
    assert result["model"] == "gemini-3.5-flash-lite"


def test_write_with_failing_api_caller_returns_error_not_template():
    def failing_caller(prompt, model):
        raise RuntimeError("llm_http_error:503")

    result = write_report_with_llm(_fake_templated_report(), "Jannik Sinner vs Carlos Alcaraz Hard", api_caller=failing_caller)
    assert "error" in result
    assert "0.4642" not in result.get("text", "")


def _fake_planner_match(question):
    return {"tool": "match", "player_a": "Jannik Sinner", "player_b": "Carlos Alcaraz", "surface": "Hard"}


def _fake_report_builder(conn, player_a, player_b, surface, question):
    return _fake_templated_report()


def _fake_llm_writer(report, question):
    return {"text": _correct_llm_text(), "model": "fake", "source": "llm"}


def _fake_llm_writer_bad(report, question):
    return {"text": _correct_llm_text() + " Invented 0.9999.", "model": "fake", "source": "llm"}


def test_llm_graph_happy_path_sequential():
    final = run_llm_graph(
        None,
        "Jannik Sinner vs Carlos Alcaraz Hard",
        planner_func=_fake_planner_match,
        report_builder=_fake_report_builder,
        llm_writer_func=_fake_llm_writer,
        use_langgraph=False,
    )
    assert final.get("error") is None, final
    assert final["verification"]["ok"] is True
    assert "0.4642" in final["final_text"]
    # Final text must be the LLM text, not the templated text alone.
    # The LLM text starts with a natural sentence, the template starts with Final probability.
    assert final["final_text"].startswith("Carlos Alcaraz is the favorite")


def test_llm_graph_verifier_fail_blocks_llm_text():
    final = run_llm_graph(
        None,
        "Jannik Sinner vs Carlos Alcaraz Hard",
        planner_func=_fake_planner_match,
        report_builder=_fake_report_builder,
        llm_writer_func=_fake_llm_writer_bad,
        use_langgraph=False,
    )
    assert final.get("error") == "verification_failed"
    assert "0.9999" not in final.get("final_text", "") or "unexpected" in final.get("final_text", "")
    assert "verification failed" in final.get("final_text", "")


@pytest.mark.skipif(not get_sqlite_path().exists(), reason="SQLite database file not found; set SQLITE_PATH or build it with scripts/pg_to_sqlite.py")
def test_llm_graph_hard_end_to_end_with_fake_writer():

    from writer_llm import run_llm_graph

    with get_connection() as conn:
        final = run_llm_graph(
            conn,
            "Jannik Sinner vs Carlos Alcaraz Hard",
            llm_writer_func=lambda report, question: {
                "text": _llm_text_from_report(report),
                "model": "fake",
                "source": "llm",
            },
        )
    assert final.get("error") is None, final
    assert final["verification"]["ok"] is True, final["verification"]
    assert f"{final['report']['prob_a_calibrated']:.4f}" in final["final_text"]
    assert final["_used_langgraph"] is True, "expected real LangGraph on Mac, got fallback"
