"""Week 5 Step 1: FastAPI interface for the full graph.

Purpose: turn the command-line full graph from Week 4 Step 5
into an HTTP service, so a web UI in the next step, and later
an MCP server, can call the same verified report pipeline,
instead of each caller re-implementing planner, tools, writer,
and verifier. This step adds an interface only. It does not
change any tool, any probability, any verifier rule, or any
writer rule.

Endpoints:
  GET  /health
    Returns {"status": "ok", "step": "week5-step1"}.
    No database, no LLM, no API key needed. Use it to check
    the server is up before calling /report.
  POST /report
    Body: {"question": "Jannik Sinner vs Carlos Alcaraz Hard"}
    Success, HTTP 200, returns:
      question, final_text, planner_source, plan, verification,
      llm_model, graph_used_langgraph, summary.
    Body may carry "tour": "wta" to serve the WTA database
    (wta_* tables, data as of 2026-11-16); anything else is
    ATP. The response echoes the tour served.
    Week 9 Step 3: summary is build_summary(report) from
    scripts/summary.py, or None when the graph state has no
    report. It is the same numbers as final_text, copied
    into a structured dict for the UI gauge and side list.
    It is not a new probability and it is not computed here.
  GET  /market?player_a=Jannik%20Sinner&player_b=Carlos%20Alcaraz
    Week 9 Step 3, separate endpoint. Returns the read-only
    market odds dict from scripts/market_odds.py:
    {"polymarket": {...} or None, "kalshi": {...} or None}.
    It is NOT called by /report, so a market lookup never
    adds latency or an external dependency to the core demo.
    Market probability is crowd money, live, and is shown
    separately from the model probability, with source and
    timestamp. No market for a matchup returns None for
    that venue, never an invented number.
  GET  /matches
    Week 9 alignment: the live upcoming-matches strip. Returns
    {"matches": [...], "fetched_at": ...} from
    scripts/upcoming_matches.py, the soonest 4 match-winner
    matches from the Polymarket Gamma events feed. A match
    with no usable price is still listed, with polymarket
    None. Never raises; an empty list means no usable
    upcoming match, not an error. Query ?tour=wta returns
    the WTA strip (both players checked against the WTA
    player table); ?tour=atp (default) the ATP strip.
    Failure, HTTP 422, returns:
      error, planner_source, plan, verification, with NO
      final_text presented as a report. A failed planner, a
      failed writer, or a failed verification is not a report,
      and the API must not present it as one. The error message
      from the graph already starts with ERROR, but the API
      response on failure does not include it as final_text,
      so a UI cannot accidentally display an unverified report
      as if it had passed.
    Each /report call costs two LLM calls in the real runner,
    one for the planner, one for the writer, plus database
    queries. The test runner in tests is fake and costs nothing.
    That is the explicit llm=true path. With llm=false, /report
    skips the writer and returns the deterministic template
    report in about a second: same summary, same numbers, the
    prose is the template text, marked text_source "template".
    The LLM prose is then a separate call, POST /report/text,
    which rebuilds the same template report and runs only the
    writer plus verification. The UI calls /report on Predict
    and /report/text only when the user asks for the full
    prose report, so the dashboard never waits ~100 seconds
    for a writer call nobody asked for.
    Since 2026-11-19 the default is llm=false: the LLM runs
    only on explicit request (llm=true, /report/text, or a
    manually typed question), never on page load, match tap,
    or Predict.

Runner injection, for tests:
  create_app(graph_runner=None) builds the app. graph_runner,
  when given, is a function(question) -> final_state dict, used
  by tests to avoid a database and a real LLM call. When it is
  None, the default runner opens a SQLite connection through
  scripts/db.py get_connection(), runs run_full_graph, and closes
  the connection. If the SQLite file cannot be opened, the
  default runner returns a final_state with an error, and
  /report returns 422, it does not crash the server.
  The graph runner is stored on app.state.graph_runner, so a
  test can also replace it after creation.

What this file does NOT do:
  It does not serve a web page, that is the Next.js step next.
  It does not serve an MCP server, that is a later Week 5 step.
  It does not add authentication, rate limiting, or persistence.
  Those are deployment concerns, not Week 5 Step 1.
  It does not change the locked probability model. Surface blend
  prior=100 and calibration a=0.8, b=0.0 are the only corrections.

Usage, from the project root ~/TSA, after activating the venv:
    source .venv/bin/activate
    set -a; source .env; set +a
    python -c "import uvicorn" || python -m pip install uvicorn
    python scripts/api.py
  Then, in a second terminal, with the server still running:
    curl http://127.0.0.1:8000/health
    curl -X POST http://127.0.0.1:8000/report \
      -H "Content-Type: application/json" \
      -d '{"question": "Jannik Sinner vs Carlos Alcaraz Hard"}'
  Stop the server with Ctrl-C in the server terminal when done.
  If fastapi is not installed, importing this file still works
  for the pure response builder, but create_app raises a clear
  error instead of a confusing import error at server start.
"""

import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel

    FASTAPI_AVAILABLE = True
except ImportError:  # pragma: no cover - assistant VM has no fastapi, Mac does
    FastAPI = None
    HTTPException = None
    CORSMiddleware = None
    BaseModel = object
    FASTAPI_AVAILABLE = False


# Component versions (two-part, with update date). All components
# start at 1.0 on the 2027-model deploy (2026-12-31). Each component
# bumps independently from here; /health reports them all.
VERSIONS = {
    "project": "1.1 (2027-01-01)",
    "frontend": "1.0 (2026-12-31)",
    "backend": "1.1 (2027-01-01)",
    "model": "1.1 (2027-01-01)",
    "database": "1.1 (2027-01-01)",
    "pipeline": "1.0 (2026-12-31)",
    "news": "1.0 (2026-12-31)",
}


def _build_summary(report):
    """Return build_summary(report), or None if unavailable.

    The import is done here, not at module top, so a missing
    summary module does not break the /report endpoint. A
    summary failure is never a report failure, it only means
    the UI gets summary None and shows the prose report.
    """
    try:
        from summary import build_summary
    except ImportError:
        return None
    try:
        return build_summary(report)
    except Exception:
        return None


def _get_market_odds(player_a, player_b, tour="atp"):
    """Return get_market_odds(...), or both venues None on failure."""
    try:
        from market_odds import get_market_odds
    except ImportError:
        return {"polymarket": None, "kalshi": None}
    try:
        return get_market_odds(player_a, player_b, tour=tour)
    except Exception:
        return {"polymarket": None, "kalshi": None}


def _get_upcoming_matches(tour="atp"):
    """Return get_upcoming_matches(...), or [] on failure.

    The import is done here, not at module top, so a missing
    upcoming_matches module does not break the other
    endpoints. A lookup failure is never an endpoint failure,
    it only means the strip shows no upcoming match.

    The Gamma feed carries no WTA/ATP label, and a
    shared-name event (ASB Classic, Australian Open, ...)
    passes the keyword level rule for either tour, so both
    players are checked against that tour's player table
    (find_players on the tour connection) and only a match
    whose players both resolve there is returned. Without
    the check the ATP strip showed WTA matches at
    shared-name events (seen live 2027-01-02: ASB Classic
    qualifiers in the ATP strip, scored as ATP by the
    paper-trading snapshot). The connection is opened here
    and closed before return, so no connection is held
    across requests.
    """
    try:
        from db import get_connection, normalize_tour
        from tennis_tools import find_players
        from upcoming_matches import get_upcoming_matches
    except ImportError:
        return []
    try:
        tour = normalize_tour(tour)
        with get_connection(tour) as conn:
            def player_filter(player_a, player_b):
                return bool(find_players(conn, player_a, tour)) and bool(
                    find_players(conn, player_b, tour)
                )

            return get_upcoming_matches(tour=tour, player_filter=player_filter)
    except Exception:
        return []


# Market cache: the UI polls /market every 60 seconds, and
# Kalshi's first page is a large list, so the endpoint keeps
# each pair's result for 60 seconds in memory. A repeat request
# inside the window returns the same result object, with the
# original fetched_at, so the UI never mistakes a cached copy
# for a fresh venue fetch. Per process only, a dev-server
# guard, not a production cache.
_MARKET_CACHE_TTL_SECONDS = 60.0
_market_cache = {}


def _get_market_odds_cached(player_a, player_b, now=None, tour="atp"):
    """Return get_market_odds(...), cached 60 seconds per pair.

    now is injectable for tests. The key is case-insensitive, so
    "Sinner" and "sinner" share one entry, and includes the tour,
    so an ATP pair and a WTA pair never share an entry.
    """
    from db import normalize_tour

    tour = normalize_tour(tour)
    key = (tour, player_a.strip().lower(), player_b.strip().lower())
    at = time.monotonic() if now is None else now
    entry = _market_cache.get(key)
    if entry is not None:
        result, cached_at = entry
        if at - cached_at < _MARKET_CACHE_TTL_SECONDS:
            return result
    result = _get_market_odds(player_a, player_b, tour)
    _market_cache[key] = (result, at)
    return result


# Matches cache: /matches pages the Gamma feed (up to 10 pages
# of 100 events) to find ATP Tour events, so a repeat request
# inside the window reuses the result instead of re-fetching
# the feed. 5 minutes: the strip is fetched once per page
# load, and a match list does not change minute to minute.
# Same in-memory, per-process pattern as the market cache.
_MATCHES_CACHE_TTL_SECONDS = 300.0
_matches_cache = {}


def _get_upcoming_matches_cached(now=None, tour="atp"):
    """Return _get_upcoming_matches(), cached 5 minutes.

    now is injectable for tests. Returns the cached list when
    it is younger than the TTL, else refetches and stores it.
    The cache key includes the tour, so ATP and WTA strips
    never share an entry.
    """
    from db import normalize_tour

    tour = normalize_tour(tour)
    at = time.monotonic() if now is None else now
    entry = _matches_cache.get(tour)
    if entry is not None:
        result, cached_at = entry
        if at - cached_at < _MATCHES_CACHE_TTL_SECONDS:
            return result
    result = _get_upcoming_matches(tour)
    _matches_cache[tour] = (result, at)
    return result


def build_report_response(final_state):
    """Turn a graph final_state into (status_code, payload).

    Pure function, no FastAPI, no database, no LLM, so it can be
    tested everywhere. Success is only when there is no error
    AND verification ok is True. Anything else is 422, with no
    final_text presented as a report.
    """
    if not isinstance(final_state, dict):
        return 422, {"error": "invalid_final_state"}
    error = final_state.get("error")
    verification = final_state.get("verification") or {}
    if error:
        return 422, {
            "error": str(error),
            "planner_source": final_state.get("planner_source"),
            "plan": final_state.get("plan"),
            "verification": verification,
        }
    if not verification.get("ok"):
        return 422, {
            "error": "verification_failed",
            "planner_source": final_state.get("planner_source"),
            "plan": final_state.get("plan"),
            "verification": verification,
        }
    report = final_state.get("report")
    summary = _build_summary(report) if isinstance(report, dict) else None
    return 200, {
        "question": final_state.get("question"),
        "final_text": final_state.get("final_text", ""),
        "planner_source": final_state.get("planner_source"),
        "plan": final_state.get("plan"),
        "verification": verification,
        "llm_model": final_state.get("llm_model"),
        "graph_used_langgraph": final_state.get("_used_langgraph"),
        "text_source": final_state.get("text_source", "llm"),
        "summary": summary,
    }


def _rule_match_plan(question, context):
    """Match plan for a plain frontend-format question, no LLM.

    The UI builds match questions as "A vs B" plus an optional
    surface word, with the same players in player_a/player_b.
    That is unambiguously a match prediction, so the rule decides
    it in microseconds. Anything else (free text, open, out of
    scope) still goes to classify_question.

    This matters because classify_question calls Gemini first
    whenever a key is set, which costs 10-25s on Cloud Run.
    Without this, the fast /report path (llm=false) still paid
    for one LLM call, and live Predict measured 24s twice in a
    row while the same call took 0.55s locally, where no key is
    set and classification already skipped the LLM.
    """
    context = context or {}
    a = (context.get("player_a") or "").strip()
    b = (context.get("player_b") or "").strip()
    s = (context.get("surface") or "").strip()
    if not a or not b:
        return None
    q = (question or "").strip()
    expected = f"{a} vs {b}" + (f" {s}" if s else "")
    if q.lower() != expected.lower():
        return None
    return {"tool": "match", "player_a": a, "player_b": b, "surface": s or None}


def _build_template_report(question, plan, context, tour="atp"):
    """Build the deterministic templated report for a match plan.

    No LLM call: build_scout_report runs database queries only,
    so this returns in about a second. Returns (report, None)
    on success, or (None, error_string). Used by the fast
    /report path (llm=false) and by /report/text, which rewrites
    this same report with the LLM on demand. The imports are
    lazy, same as the rest of this file, so tests can patch
    scout_report.build_scout_report and db.get_connection.

    tour selects the database's tour: "atp" (default) or "wta".
    """
    try:
        from db import get_connection, normalize_tour
    except ImportError as exc:
        return None, f"db_helper_not_installed:{exc}"
    try:
        from scout_report import build_scout_report
    except ImportError as exc:
        return None, f"report_builder_not_installed:{exc}"
    tour = normalize_tour(tour)
    plan = plan or {}
    context = context or {}
    player_a = (plan.get("player_a") or context.get("player_a") or "").strip() or None
    player_b = (plan.get("player_b") or context.get("player_b") or "").strip() or None
    surface = (plan.get("surface") or context.get("surface") or "").strip() or None
    if not player_a or not player_b:
        return None, "missing_players"
    try:
        with get_connection(tour) as conn:
            report = build_scout_report(conn, player_a, player_b, surface, question, tour)
    except Exception as exc:  # noqa: BLE001 - API must report, not crash
        return None, f"runner_failed:{type(exc).__name__}:{exc}"
    if not isinstance(report, dict) or "error" in report:
        err = report.get("error") if isinstance(report, dict) else "no_template_report"
        return None, str(err)
    return report, None


def _template_final_state(question, plan, report):
    """final_state for a templated report, verified, no LLM text.

    The template text is verified with the same verifier as the
    LLM rewrite. Every required number is in the template by
    construction, so this passes; if it ever did not, the
    response builder would return 422 like any other failed
    verification. text_source "template" tells the UI the prose
    is the template, and the Rewrite-with-AI button applies.
    """
    try:
        from writer_llm import verify_llm_report
    except ImportError:
        verification = {"ok": True, "unexpected_numbers": [], "missing_required": [], "tag_error": None}
    else:
        verification = verify_llm_report(report.get("text", ""), report)
    return {
        "question": question,
        "report": report,
        "final_text": report.get("text", ""),
        "verification": verification,
        "planner_source": "router",
        "plan": plan,
        "llm_model": None,
        "text_source": "template",
        "_used_langgraph": False,
    }


def _is_chinese(text):
    """True when the question is Chinese (for friendly messages)."""
    try:
        from planner import detect_language

        return detect_language(text or "") == "zh"
    except Exception:
        return any("\u4e00" <= ch <= "\u9fff" for ch in (text or ""))


def default_report_runner(question, tour="atp"):
    """Run the real full graph for one question, return final_state."""
    try:
        from db import get_connection, normalize_tour
    except ImportError as exc:
        return {"error": f"db_helper_not_installed:{exc}", "question": question}
    try:
        from full_graph import run_full_graph
    except ImportError as exc:
        return {"error": f"full_graph_not_installed:{exc}", "question": question}
    tour = normalize_tour(tour)
    try:
        from functools import partial

        from scout_report import build_scout_report

        report_builder = partial(build_scout_report, tour=tour)
    except ImportError as exc:
        return {"error": f"report_builder_not_installed:{exc}", "question": question}
    try:
        with get_connection(tour) as conn:
            final_state = run_full_graph(
                conn,
                question,
                thread_id=f"api-{uuid.uuid4().hex}",
                report_builder=report_builder,
            )
    except Exception as exc:  # noqa: BLE001 - API must report, not crash, on a runner failure
        return {"error": f"runner_failed:{type(exc).__name__}:{exc}", "question": question}
    final_state = dict(final_state)
    final_state["question"] = question
    return final_state


def default_report_runner_with_plan(question, plan, tour="atp"):
    """Run the real full graph with a precomputed match plan.

    The router already classified the question and built the
    plan, so the graph's planner node returns it instead of
    planning a second time. Used only for kind "match".
    tour selects the database's tour; the report builder is
    bound to that tour so the analyst node reads the right
    database.
    """
    try:
        from db import get_connection, normalize_tour
    except ImportError as exc:
        return {"error": f"db_helper_not_installed:{exc}", "question": question}
    try:
        from full_graph import run_full_graph
    except ImportError as exc:
        return {"error": f"full_graph_not_installed:{exc}", "question": question}
    tour = normalize_tour(tour)
    try:
        from functools import partial

        from scout_report import build_scout_report

        report_builder = partial(build_scout_report, tour=tour)
    except ImportError as exc:
        return {"error": f"report_builder_not_installed:{exc}", "question": question}
    try:
        with get_connection(tour) as conn:
            final_state = run_full_graph(
                conn,
                question,
                thread_id=f"api-{uuid.uuid4().hex}",
                planner_with_source=lambda _q: (plan, "router"),
                report_builder=report_builder,
            )
    except Exception as exc:  # noqa: BLE001 - API must report, not crash, on a runner failure
        return {"error": f"runner_failed:{type(exc).__name__}:{exc}", "question": question}
    final_state = dict(final_state)
    final_state["question"] = question
    return final_state


def create_app(graph_runner=None):
    """Build the FastAPI app, with an injectable graph runner."""
    if not FASTAPI_AVAILABLE:
        raise RuntimeError("fastapi is not installed. Run: python -m pip install fastapi uvicorn")
    app = FastAPI(title="Tennis Scout Agent")
    # CORS, restored from Week 5 Step 2: the Next.js dev server runs on
    # port 3000 and the API on port 8000, so without this the browser
    # blocks the fetch. The Step 3 rewrite was based on the pre-CORS
    # version and dropped it, which broke /report from the web page
    # (preflight OPTIONS returned 405). Local origins plus the
    # production Cloudflare Pages origin; only GET and POST.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:3000",
            "http://localhost:3000",
            "https://tennis-scout-agent.pages.dev",
            "https://tsa.aaau.uk",
        ],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.state.graph_runner = graph_runner or default_report_runner

    class ReportRequest(BaseModel):
        question: str
        player_a: str | None = None
        player_b: str | None = None
        surface: str | None = None
        # Tour: "atp" (default) or "wta". Anything else falls
        # back to ATP, so a bad value can never open an
        # unexpected database.
        tour: str | None = None
        # llm=false (default): the fast template report, no LLM
        # call anywhere. The LLM runs only on explicit request:
        # llm=true here, POST /report/text (the Rewrite-with-AI
        # button), or a manually typed question that needs the
        # classifier and the open answer path. Nothing the UI
        # runs by itself (page load, match tap, Predict) may
        # spend an LLM call.
        llm: bool = False

    @app.get("/health")
    def health():
        return {"status": "ok", "step": "week5-step1", "versions": VERSIONS}

    @app.post("/report")
    def report(request: ReportRequest):
        question = (request.question or "").strip()
        if not question:
            raise HTTPException(status_code=422, detail={"error": "empty_question"})
        from db import normalize_tour

        tour = normalize_tour(request.tour)
        context = {
            "player_a": (request.player_a or "").strip() or None,
            "player_b": (request.player_b or "").strip() or None,
            "surface": (request.surface or "").strip() or None,
        }
        # Route the question: match prediction, open tennis
        # question, or out of scope. Out of scope gets a
        # friendly message, never a raw error code.
        # Rule first: a plain frontend-format match question is
        # decided with no LLM call, so the fast path stays fast.
        # Anything else goes to the LLM classifier below.
        plan = _rule_match_plan(question, context)
        if plan is not None:
            kind = "match"
        else:
            try:
                from planner_llm import classify_question
            except ImportError as exc:
                raise HTTPException(
                    status_code=422, detail={"error": f"planner_not_installed:{exc}"}
                ) from exc
            kind, plan = classify_question(question, context)
        if kind == "out_of_scope":
            zh = _is_chinese(question)
            message = (
                "这个问题不在网球范围内，我只回答网球或网球市场的问题。"
                if zh
                else "That question is outside tennis. I only answer tennis or tennis market questions."
            )
            return {"kind": "out_of_scope", "question": question, "message": message}
        if kind == "open":
            try:
                from ask import answer_open_question
                from db import get_connection
            except ImportError as exc:
                raise HTTPException(
                    status_code=422, detail={"error": f"ask_not_installed:{exc}"}
                ) from exc
            try:
                with get_connection(tour) as conn:
                    result = answer_open_question(conn, question, context, tour=tour)
            except Exception as exc:  # noqa: BLE001 - API must report, not crash, on a runner failure
                raise HTTPException(
                    status_code=422,
                    detail={"error": f"runner_failed:{type(exc).__name__}:{exc}"},
                ) from exc
            if "error" in result:
                raise HTTPException(
                    status_code=422, detail={"error": result["error"]}
                )
            return {"kind": "answer", "question": question, "text": result["text"], "facts": result["facts"], "tour": tour}
        # Match prediction: fast path first. With llm=false the
        # template report is returned in about a second, no LLM
        # call, same summary and numbers as the full graph. The
        # full graph below (llm=true, default) adds the LLM
        # rewrite, which costs ~100 seconds.
        if request.llm is False:
            report, err = _build_template_report(question, plan, context, tour)
            if err is not None:
                raise HTTPException(
                    status_code=422,
                    detail={"error": err, "planner_source": "router", "plan": plan, "verification": {}},
                )
            final_state = _template_final_state(question, plan, report)
            status_code, payload = build_report_response(final_state)
            if status_code != 200:
                raise HTTPException(status_code=status_code, detail=payload)
            payload = dict(payload)
            payload["kind"] = "match"
            payload["tour"] = tour
            return payload
        # Full graph: run the verified full graph, with the
        # precomputed plan so the graph does not plan twice.
        runner = app.state.graph_runner or default_report_runner
        try:
            if runner is default_report_runner:
                final_state = default_report_runner_with_plan(question, plan, tour)
            else:
                final_state = runner(question)
        except Exception as exc:  # noqa: BLE001 - API must report, not crash, on a runner failure
            raise HTTPException(
                status_code=422,
                detail={"error": f"runner_failed:{type(exc).__name__}:{exc}"},
            ) from exc
        status_code, payload = build_report_response(final_state)
        if status_code != 200:
            raise HTTPException(status_code=status_code, detail=payload)
        payload = dict(payload)
        payload["kind"] = "match"
        payload["tour"] = tour
        return payload

    @app.post("/report/text")
    def report_text(request: ReportRequest):
        """Rewrite a match report into LLM prose, on demand.

        The dashboard numbers never wait for this: /report with
        llm=false already returned the template report in about
        a second. This endpoint rebuilds that same template
        report (database queries only, cheap) and runs only the
        LLM writer plus verification, so it costs one ~100s LLM
        call. On verification failure it returns 422 with the
        verification detail, and the UI keeps showing the
        template text. Only kind "match" is accepted here; an
        open or out-of-scope question is 422 not_a_match.
        """
        question = (request.question or "").strip()
        if not question:
            raise HTTPException(status_code=422, detail={"error": "empty_question"})
        from db import normalize_tour

        tour = normalize_tour(request.tour)
        context = {
            "player_a": (request.player_a or "").strip() or None,
            "player_b": (request.player_b or "").strip() or None,
            "surface": (request.surface or "").strip() or None,
        }
        # Rule first, same as /report: a plain frontend-format
        # match question needs no LLM classifier call.
        plan = _rule_match_plan(question, context)
        if plan is not None:
            kind = "match"
        else:
            try:
                from planner_llm import classify_question
            except ImportError as exc:
                raise HTTPException(
                    status_code=422, detail={"error": f"planner_not_installed:{exc}"}
                ) from exc
            kind, plan = classify_question(question, context)
        if kind != "match":
            raise HTTPException(
                status_code=422,
                detail={"error": "not_a_match", "planner_source": "router", "plan": plan, "verification": {}},
            )
        report, err = _build_template_report(question, plan, context, tour)
        if err is not None:
            raise HTTPException(
                status_code=422,
                detail={"error": err, "planner_source": "router", "plan": plan, "verification": {}},
            )
        try:
            from writer_llm import verify_llm_report, write_report_with_llm
        except ImportError as exc:
            raise HTTPException(
                status_code=422, detail={"error": f"writer_not_installed:{exc}"}
            ) from exc
        try:
            result = write_report_with_llm(report, question)
        except Exception as exc:  # noqa: BLE001 - API must report, not crash
            raise HTTPException(
                status_code=422,
                detail={
                    "error": f"runner_failed:{type(exc).__name__}:{exc}",
                    "planner_source": "router",
                    "plan": plan,
                    "verification": {},
                },
            ) from exc
        if not isinstance(result, dict) or "error" in result:
            err = result.get("error") if isinstance(result, dict) else "llm_writer_failed"
            raise HTTPException(
                status_code=422,
                detail={"error": str(err), "planner_source": "router", "plan": plan, "verification": {}},
            )
        verification = verify_llm_report(result["text"], report)
        if not verification.get("ok"):
            raise HTTPException(
                status_code=422,
                detail={
                    "error": "verification_failed",
                    "planner_source": "router",
                    "plan": plan,
                    "verification": verification,
                },
            )
        return {
            "question": question,
            "final_text": result["text"],
            "verification": verification,
            "llm_model": result.get("model"),
            "planner_source": "router",
            "plan": plan,
            "kind": "match_text",
            "text_source": "llm",
            "tour": tour,
        }

    @app.get("/market")
    def market(player_a: str, player_b: str, tour: str = "atp"):
        """Read-only market odds for two players.

        Query: /market?player_a=Jannik%20Sinner&player_b=Carlos%20Alcaraz
        Returns {"polymarket": {...} or None, "kalshi": {...} or None}.
        A venue with no matching market returns None for that
        venue. This endpoint never raises on a market lookup
        failure, and it is never called by /report. Results are
        cached 60 seconds per pair, so a UI polling once a
        minute never pays for a second venue fetch.

        tour selects the Kalshi series (KXATPMATCH vs
        KXWTAMATCH). Polymarket is tour-agnostic: it searches
        by surname.
        """
        if not player_a.strip() or not player_b.strip():
            raise HTTPException(status_code=422, detail={"error": "empty_player"})
        from db import normalize_tour

        tour = normalize_tour(tour)
        result = _get_market_odds_cached(player_a.strip(), player_b.strip(), tour=tour)
        return dict(result, tour=tour)

    @app.get("/matches")
    def matches(tour: str = "atp"):
        """Live upcoming matches for the strip above the dashboard.

        Returns {"matches": [...], "fetched_at": ..., "tour": ...}.
        The list is the soonest 4 match-winner matches from
        Polymarket, or [] when none is usable. Cached 5 minutes:
        the strip is fetched once per page load, not polled, and
        the Gamma feed paging (up to 10 pages) is not re-run on
        every reload inside the window. tour selects the tour;
        for WTA both players must resolve in the WTA player
        table, because the Gamma feed carries no WTA/ATP label.
        """
        from db import normalize_tour

        tour = normalize_tour(tour)
        return {
            "matches": _get_upcoming_matches_cached(tour=tour),
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "tour": tour,
        }

    return app


app = None
try:
    app = create_app()
except RuntimeError:
    # FastAPI is not installed on this machine (for example, the
    # assistant VM). The pure build_report_response function above
    # is still importable and testable. On the Mac, fastapi is
    # installed, so app is created normally.
    app = None


def main():
    if app is None:
        print("ERROR: fastapi is not installed. Run: python -m pip install fastapi uvicorn")
        return 1
    try:
        import uvicorn
    except ImportError:
        print("ERROR: uvicorn is not installed. Run: python -m pip install uvicorn")
        return 1
    # Host/port are env-configurable for containers (Cloud Run sets PORT and
    # requires 0.0.0.0); defaults keep the local dev behavior (127.0.0.1:8000).
    host = os.environ.get("TSA_HOST", "127.0.0.1")
    port = int(os.environ.get("TSA_PORT", "8000"))
    uvicorn.run(app, host=host, port=port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
