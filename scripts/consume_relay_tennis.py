#!/usr/bin/env python3
"""Fetch relay tennis day files, dedup against the TSA news log, emit candidates.

News version: 1.0 (2026-12-31).

Reads stream/tennis/YYYY-MM-DD.json for today + yesterday (UTC) via
the drip-relay connector helper. Handles the envelope dict
{schema_version, producer, date, updated_at, count, items} and a bare
array. Dedups by canonical URL (query + fragment stripped) against
news-log.json, the same rule the old daily crawl used. Drops items
older than 7 days. Normalizes source names to the names
build_news_events.py knows (BBC Sport Tennis -> BBC, ESPN Tennis ->
ESPN).

Writes candidates to the output path (default
/tmp/relay_tennis_candidates.json) and prints a summary. Does NOT
append to the log and does NOT run the clustering; classification
(players/event_type/direction/severity/tags) stays with the agent
run, because nd does not send those fields yet.
"""
import base64
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

HELPER = Path.home() / "workspace/custom-connectors/custom.github-drip-relay/bin/gh_api.py"
LOG_PATH = Path.home() / "workspace/goals/tennis-scout-agent/files/news-log.json"
DEFAULT_OUT = "/tmp/relay_tennis_candidates.json"

SOURCE_MAP = {
    "BBC Sport Tennis": "BBC",
    "ESPN Tennis": "ESPN",
}

MAX_AGE_DAYS = 7


def canonical_url(u):
    parts = urlsplit(u or "")
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def fetch_day(day):
    """Return (status, items). status is 'ok', 'missing', or 'error'."""
    path = f"/repos/yinou23/drip-relay/contents/stream/tennis/{day}.json"
    out = subprocess.run(
        ["python3", str(HELPER), "GET", path],
        capture_output=True, text=True, timeout=60,
    )
    if out.returncode != 0:
        # gh_api.py raises on any HTTP error; a 404 means the day
        # file has not been written yet, which is normal.
        if "HTTP 404" in (out.stdout + out.stderr):
            return "missing", []
        return "error", []
    payload = json.loads(out.stdout)
    body = payload["body"]
    if isinstance(body, dict) and body.get("message"):
        return "missing", []
    raw = base64.b64decode(body["content"]).decode("utf-8")
    data = json.loads(raw)
    if isinstance(data, dict) and "items" in data:
        return "ok", data["items"]
    if isinstance(data, list):
        return "ok", data
    return "error", []


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT
    now = datetime.now(timezone.utc)
    today = now.date()
    days = [today.isoformat(), (today - timedelta(days=1)).isoformat()]

    log = json.loads(LOG_PATH.read_text())
    log_items = log["items"] if isinstance(log, dict) else log
    seen_urls = {canonical_url(it.get("url", "")) for it in log_items}

    candidates = []
    skipped_dup = 0
    skipped_old = 0
    file_status = {}
    for day in days:
        status, items = fetch_day(day)
        file_status[day] = {"status": status, "items": len(items)}
        if status != "ok":
            continue
        for it in items:
            facts = it.get("facts_json") or {}
            pub = facts.get("published_at") or it.get("source_updated_at")
            if not pub:
                continue
            try:
                pub_dt = datetime.fromisoformat(pub.replace("Z", "+00:00"))
            except ValueError:
                continue
            if (now - pub_dt).total_seconds() > MAX_AGE_DAYS * 86400:
                skipped_old += 1
                continue
            canon = canonical_url(it.get("external_id") or it.get("url", ""))
            if canon in seen_urls:
                skipped_dup += 1
                continue
            seen_urls.add(canon)
            candidates.append({
                "canonical_url": canon,
                "title": it.get("title", ""),
                "summary": it.get("summary", ""),
                "excerpt": facts.get("excerpt", ""),
                "source": SOURCE_MAP.get(facts.get("source", ""), facts.get("source", "")),
                "source_raw": facts.get("source", ""),
                "published_at": pub,
                "url": it.get("url", ""),
                "external_id": it.get("external_id", ""),
                "relay_date": day,
            })

    result = {
        "generated_at": now.isoformat(),
        "files": file_status,
        "log_items_before": len(log_items),
        "candidates": candidates,
        "skipped_dup": skipped_dup,
        "skipped_old": skipped_old,
    }
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"files: {json.dumps(file_status)}")
    print(f"log items before: {len(log_items)}")
    print(f"candidates: {len(candidates)}  skipped_dup: {skipped_dup}  skipped_old: {skipped_old}")
    for c in candidates:
        print(f"  - [{c['relay_date']}] {c['source']} | {c['published_at']} | {c['title'][:70]}")
        print(f"    {c['canonical_url']}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
