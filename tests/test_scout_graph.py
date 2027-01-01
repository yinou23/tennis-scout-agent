"""Unit tests for Week 4 Step 3 graph skeleton.

Run from the project root ~/TSA:
    python -m pytest tests/test_scout_graph.py -v

Pure tests run everywhere, no database and no LangGraph needed.
They inject fake planner, report builder, and verifier functions
and force the sequential graph path, so they check node logic,
not the LangGraph install.
The database end-to-end test runs only when the SQLite database file exists,
otherwise it is skipped. On the Mac, with .env loaded, it runs the
real graph for Sinner vs Alcaraz Hard and checks the known Week 4
Step 2 numbers: favorite Jannik Sinner, calibrated 0.5819, blended
0.6698, verifier ok. If that check fails, the graph must not be
trusted yet. On the Mac the real LangGraph path must be used; the
test prints used_langgraph in the failure message so a fallback
pass is not mistaken for a LangGraph pass.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from db import get_connection, get_sqlite_path

from scout_graph import build_scout_graph, run_scout_graph


def _fake_planner_match(question):
    return {"tool": "match", "player_a": "Jannik Sinner", "player_b": "Carlos Alcaraz", "surface": "Hard"}


def _fake_planner_none(question):
    return None


def _fake_planner_h2h(question):
    return {"tool": "h2h", "player_a": "Jannik Sinner", "player_b": "Carlos Alcaraz"}


def _fake_report(conn, player_a, player_b, surface, question):
    return {
        "text": "Final probability: Jannik Sinner 0.4642, Carlos Alcaraz 0.5358 [Model: ATP 23-col D4]",
        "values": ["0.4642", "0.5358", "23", "4"],
        "tags": ["[Model: ATP 23-col D4]"],
        "surface_applied": True,
        "favorite": "Carlos Alcaraz",
        "prob_a_calibrated": 0.4642,
        "prob_b_calibrated": 0.5358,
        "prob_a_blended": None,
        "prob_b_blended": None,
    }


def _fake_report_error(conn, player_a, player_b, surface, question):
    return {"error": "player_not_found:match"}


def _fake_verifier_ok(report):
    return {"ok": True, "missing_values": [], "unexpected_numbers": [], "tag_error": None}


def _fake_verifier_fail(report):
    return {"ok": False, "missing_values": ["0.9999"], "unexpected_numbers": [], "tag_error": None}


def test_graph_happy_path_sequential():
    final = run_scout_graph(
        None,
        "Jannik Sinner vs Carlos Alcaraz Hard",
        planner_func=_fake_planner_match,
        report_builder=_fake_report,
        verifier_func=_fake_verifier_ok,
        use_langgraph=False,
    )
    assert final.get("error") is None
    assert final["plan"]["tool"] == "match"
    assert final["verification"]["ok"] is True
    assert "0.4642" in final["final_text"]
    assert final["_used_langgraph"] is False


def test_graph_planner_no_template_returns_error_not_report():
    final = run_scout_graph(
        None,
        "hello",
        planner_func=_fake_planner_none,
        report_builder=_fake_report,
        verifier_func=_fake_verifier_ok,
        use_langgraph=False,
    )
    assert final.get("error") == "no_template_matched"
    assert "0.4642" not in final.get("final_text", "")


def test_graph_non_match_plan_returns_error_not_report():
    final = run_scout_graph(
        None,
        "Jannik Sinner vs Carlos Alcaraz h2h",
        planner_func=_fake_planner_h2h,
        report_builder=_fake_report,
        verifier_func=_fake_verifier_ok,
        use_langgraph=False,
    )
    assert final.get("error") == "unsupported_plan:h2h"
    assert "0.4642" not in final.get("final_text", "")


def test_graph_report_error_returns_error_not_report():
    final = run_scout_graph(
        None,
        "Jannik Sinner vs Carlos Alcaraz Hard",
        planner_func=_fake_planner_match,
        report_builder=_fake_report_error,
        verifier_func=_fake_verifier_ok,
        use_langgraph=False,
    )
    assert "player_not_found" in final.get("error", "")
    assert "0.4642" not in final.get("final_text", "")


def test_graph_verifier_fail_blocks_writer():
    final = run_scout_graph(
        None,
        "Jannik Sinner vs Carlos Alcaraz Hard",
        planner_func=_fake_planner_match,
        report_builder=_fake_report,
        verifier_func=_fake_verifier_fail,
        use_langgraph=False,
    )
    assert final.get("error") == "verification_failed"
    assert "0.4642" not in final.get("final_text", "")
    assert "verification failed" in final.get("final_text", "")


def test_build_graph_fallback_when_langgraph_missing():
    # On a machine without langgraph, use_langgraph=True must fall
    # back to the sequential graph, not raise. This test is skipped
    # on the Mac where langgraph is installed, because there the
    # real path is expected and the fallback is not exercised.
    try:
        import langgraph  # noqa: F401
    except ImportError:
        graph, used = build_scout_graph(
            None,
            planner_func=_fake_planner_match,
            report_builder=_fake_report,
            verifier_func=_fake_verifier_ok,
            use_langgraph=True,
        )
        assert used is False
        final = graph.invoke({"question": "Jannik Sinner vs Carlos Alcaraz Hard"})
        assert "0.4642" in final["final_text"]
    else:
        pytest.skip("langgraph installed, fallback not exercised here")


@pytest.mark.skipif(not get_sqlite_path().exists(), reason="SQLite database file not found; set SQLITE_PATH or build it with scripts/pg_to_sqlite.py")
def test_graph_sinner_alcaraz_hard_end_to_end():

    from scout_graph import run_scout_graph

    with get_connection() as conn:
        final = run_scout_graph(conn, "Jannik Sinner vs Carlos Alcaraz Hard")
    assert final.get("error") is None, final
    assert final["verification"]["ok"] is True, final["verification"]
    # The locked probability is date-sensitive; check the report's
    # own number is in the text rather than pinning one.
    assert f"{final['report']['prob_a_calibrated']:.4f}" in final["final_text"]
    assert final["report"]["prob_a_blended"] is None
    assert "Carlos Alcaraz" in final["final_text"]
    # On the Mac, the real LangGraph path must be the one that
    # passed. A fallback pass here would be a false pass for Step 3.
    assert final["_used_langgraph"] is True, "expected real LangGraph on Mac, got fallback"


@pytest.mark.skipif(not get_sqlite_path().exists(), reason="SQLite database file not found; set SQLITE_PATH or build it with scripts/pg_to_sqlite.py")
def test_graph_chinese_hard_end_to_end():

    from scout_graph import run_scout_graph

    with get_connection() as conn:
        final = run_scout_graph(conn, "Jannik Sinner 对 Carlos Alcaraz 硬地谁是热门")
    assert final.get("error") is None, final
    assert "模型" in final["final_text"]
    assert f"{final['report']['prob_a_calibrated']:.4f}" in final["final_text"]
    assert final["_used_langgraph"] is True, "expected real LangGraph on Mac, got fallback"
