#!/usr/bin/env python3
"""Fetch tennis items from nd via Tailscale, dedup, emit candidates.

Replaces consume_relay_tennis.py: drip-relay was retired in Drip
0.9.6-0.9.9 (CHANGELOG) and the last relay file is 2026-12-05.
The new channel is nd's API: GET /api/items?module=tennis&limit=200
(latest 200 items; the default limit=50 window overflows in <24h during
Slams because Tennis365 is ~60% of news volume, evicting low-volume
Bluesky injury scoops). The VM has no direct route to the
tailnet: the request MUST go through the 3130 tunnel proxy
(HTTPS_PROXY with its port swapped to 3130); the 3128 egress proxy
cannot reach tailnet addresses.

Dedups by canonical URL (query + fragment stripped) against
news-log.json, the same rule the old daily crawl and the relay
consumer used, and against a seen-URL watermark file, so items the
agent already reviewed and rejected are not re-offered every run
(the 50-item window spans days). Drops items older than 7 days.
Normalizes source names to the names build_news_events.py knows
(BBC Sport Tennis -> BBC, ESPN Tennis -> ESPN).

Writes candidates to the output path (default
/tmp/direct_tennis_candidates.json) and prints a summary. Does NOT
append to the log and does NOT run the clustering; classification
(players/event_type/direction/severity/tags) stays with the agent
run, because nd does not send those fields yet.
"""
import json
import os
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

ND_ITEMS_URL = "http://100.77.165.72:8090/api/items?module=tennis&limit=200"
LOG_PATH = Path.home() / "workspace/goals/tennis-scout-agent/files/news-log.json"
SEEN_PATH = Path.home() / "workspace/goals/tennis-scout-agent/hidden_files/direct_tennis_seen.json"
DEFAULT_OUT = "/tmp/direct_tennis_candidates.json"

SOURCE_MAP = {
    "BBC Sport Tennis": "BBC",
    "ESPN Tennis": "ESPN",
}

MAX_AGE_DAYS = 7
SEEN_KEEP_DAYS = 10


def canonical_url(u):
    parts = urlsplit(u or "")
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def proxy_3130():
    """3130 tunnel proxy derived from HTTPS_PROXY (3128 cannot reach tailnet)."""
    https_proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or ""
    if not https_proxy:
        raise RuntimeError("HTTPS_PROXY is not set; cannot reach nd via the 3130 tunnel proxy")
    base = https_proxy.rsplit(":", 1)[0]
    return base + ":3130"


def fetch_items():
    proxy = proxy_3130()
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": proxy, "https": proxy})
    )
    req = urllib.request.Request(ND_ITEMS_URL, headers={"Accept": "application/json"})
    with opener.open(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if isinstance(data, dict) and "items" in data:
        return data["items"]
    if isinstance(data, list):
        return data
    raise RuntimeError(f"unexpected /api/items shape: {str(data)[:200]}")


def load_seen():
    try:
        data = json.loads(SEEN_PATH.read_text())
        return data.get("seen", {}) if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT
    now = datetime.now(timezone.utc)

    log = json.loads(LOG_PATH.read_text())
    log_items = log["items"] if isinstance(log, dict) else log
    seen_urls = {canonical_url(it.get("url", "")) for it in log_items}

    seen = load_seen()
    # Prune watermark entries older than SEEN_KEEP_DAYS (by first_seen).
    cutoff = now - timedelta(days=SEEN_KEEP_DAYS)
    seen = {
        u: fs for u, fs in seen.items()
        if _parse_dt(fs) is None or _parse_dt(fs) >= cutoff
    }

    items = fetch_items()
    candidates = []
    skipped_dup = 0
    skipped_seen = 0
    skipped_old = 0
    for it in items:
        facts = it.get("facts") or {}
        pub = facts.get("published_at") or it.get("first_seen_at")
        if not pub:
            continue
        pub_dt = _parse_dt(pub)
        if pub_dt is None:
            continue
        if (now - pub_dt).total_seconds() > MAX_AGE_DAYS * 86400:
            skipped_old += 1
            continue
        canon = canonical_url(it.get("external_id") or it.get("url", ""))
        if canon in seen_urls:
            skipped_dup += 1
            continue
        if canon in seen:
            skipped_seen += 1
            continue
        seen_urls.add(canon)
        candidates.append({
            "canonical_url": canon,
            "title": it.get("title", ""),
            "summary": it.get("ai_summary", ""),
            "excerpt": facts.get("excerpt", ""),
            "source": SOURCE_MAP.get(facts.get("source", ""), facts.get("source", "")),
            "source_raw": facts.get("source", ""),
            "published_at": pub,
            "url": it.get("url", ""),
            "external_id": it.get("external_id", ""),
            "nd_id": it.get("id"),
            "first_seen_at": it.get("first_seen_at"),
        })

    # Mark emitted candidates as seen only after writing them out.
    for c in candidates:
        seen[c["canonical_url"]] = c.get("first_seen_at") or c["published_at"]
    SEEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    SEEN_PATH.write_text(json.dumps({"seen": seen}, ensure_ascii=False, indent=1))

    result = {
        "generated_at": now.isoformat(),
        "source": "direct",
        "fetched": len(items),
        "log_items_before": len(log_items),
        "candidates": candidates,
        "skipped_dup": skipped_dup,
        "skipped_seen": skipped_seen,
        "skipped_old": skipped_old,
    }
    Path(out_path).write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"fetched: {len(items)} from nd /api/items?module=tennis&limit=200")
    print(f"log items before: {len(log_items)}")
    print(f"candidates: {len(candidates)}  skipped_dup: {skipped_dup}  skipped_seen: {skipped_seen}  skipped_old: {skipped_old}")
    for c in candidates:
        print(f"  - {c['source']} | {c['published_at']} | {c['title'][:70]}")
        print(f"    {c['canonical_url']}")
    print(f"wrote {out_path}")


def _parse_dt(s):
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None


if __name__ == "__main__":
    main()
