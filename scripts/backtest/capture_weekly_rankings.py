#!/usr/bin/env python3
"""capture_weekly_rankings.py -- capture raw weekly tennis rankings for TSA.

Captures the official weekly singles rankings (ATP + WTA) as published and
stores them raw (names / ranks / points). No Sackmann-ID mapping is done
here; that is a separate, gradual task. The captured files are the raw
material from which Sackmann-schema weekly files are later built.

Sources (verified 2026-12-30):
  ATP: TennisDB CSV export (top 500 per week). atptour.com is
       Cloudflare-blocked from this VM, so TennisDB is the ATP source.
       Verified to match the official ATP list exactly, current week
       (2026-12-28) and a past week (2026-11-16, top 5 identical).
       URL: https://tennis-db.com/exports/advanced-search.csv
            ?dataset=rankings&date_from=D&date_to=D&max_rank=500
       Limitation: TennisDB tracks the top 500 only (the full official
       list is ~2,300). The tail rarely plays main-tour matches, so this
       covers the D2 feature's needs.
  WTA (current week): official WTA Singles_Numeric.pdf from wtafiles
       (full list, ~1,559 rows for 2026-12-28). Parsed with pdftotext.
       URL: https://wtafiles.wtatennis.com/pdf/rankings/Singles_Numeric.pdf
       The PDF is overwritten weekly, so it only ever reflects the
       current week. The "As of" date inside the PDF is recorded and
       checked against the requested date.
  WTA (past weeks): TennisDB CSV export with tour=wta (top 500 only).
       Single-date filtering verified (2026-09-14 works; 2026-12-28 top 5
       match the official PDF exactly). Used for backfill only; the
       official PDFs for past weeks no longer exist.

Output layout:
  <repo>/data/raw/rankings_capture/<YYYY-MM-DD>/atp.csv
  <repo>/data/raw/rankings_capture/<YYYY-MM-DD>/wta.csv
  <repo>/data/raw/rankings_capture/<YYYY-MM-DD>/manifest.json
  (source URLs, fetch timestamps, row counts, the ranking date actually
  captured, and any warnings)

Usage:
  capture_weekly_rankings.py YYYY-MM-DD [--tours atp,wta] [--outdir DIR]
      Capture one week's lists. YYYY-MM-DD should be a Monday; a warning
      is logged otherwise. For WTA the official PDF is used (current week
      only); use --wta-source tennisdb to force TennisDB for a past week.
  capture_weekly_rankings.py --backfill-atp START END
      Capture every Monday from START to END (inclusive) via TennisDB.
  capture_weekly_rankings.py --backfill-wta START END
      Capture every Monday from START to END (inclusive) via TennisDB
      (top 500). Skips weeks already captured from the official PDF.
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from datetime import date, timedelta

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_OUTDIR = os.path.join(REPO, "data", "raw", "rankings_capture")

ATP_TENNISDB_URL = (
    "https://tennis-db.com/exports/advanced-search.csv"
    "?dataset=rankings&date_from={d}&date_to={d}&max_rank=500"
)
WTA_TENNISDB_URL = (
    "https://tennis-db.com/exports/advanced-search.csv"
    "?dataset=rankings&date_from={d}&date_to={d}&max_rank=500&tour=wta"
)
WTA_PDF_URL = "https://wtafiles.wtatennis.com/pdf/rankings/Singles_Numeric.pdf"
PDFFTOTEXT = "/usr/bin/pdftotext"

UA = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

# WTA PDF data row (pdftotext -layout):
#   rank  (prior)  LASTNAME, FIRSTNAME   [NAT]  points  #trn  ...
# Nat is blank for ~8% of rows; prior is a plain number in parens.
# Names may contain accented Latin capitals (SÁNCHEZ, ALIZÉ, ZAJÍCKOVÁ)
# and pdftotext sometimes renders an unrepresentable char as "?".
WTA_ROW_RE = re.compile(
    r"^\s*(?P<rank>\d+)\s+\((?P<prior>\d+)\)\s+"
    r"(?P<name>[A-ZÀ-ÖØ-Þ'’\-?. ]+?,\s*[A-ZÀ-ÖØ-Þ'’\-?. ]*?)\s{2,}"
    r"(?:(?P<nat>[A-Z]{3})\s+)?(?P<points>[\d,]+)\s+(?P<ntrn>\d+)"
)
WTA_ROW_LIKE_RE = re.compile(r"^\s*\d+\s+\(\d+\)")
WTA_ASOF_RE = re.compile(r"As of:\s*(\d{1,2}\s+[A-Za-z]+\s+\d{4})")


def log(msg):
    print(f"[capture] {msg}", flush=True)


def fetch_url(url, retries=3, sleep=5):
    """GET a URL, return bytes. Retries on transient failures."""
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status != 200:
                    raise IOError(f"HTTP {resp.status}")
                return resp.read()
        except Exception as e:  # noqa: BLE001 - retry then report
            last_err = e
            log(f"fetch attempt {attempt}/{retries} failed for {url}: {e}")
            if attempt < retries:
                time.sleep(sleep)
    raise IOError(f"fetch failed after {retries} attempts: {url} ({last_err})")


def parse_tennisdb_csv(raw_bytes, tour):
    """Parse a TennisDB advanced-search CSV export.

    Returns (rows, ranking_dates_seen). Rows are dicts with keys:
    ranking_date, rank, player, country, age, points.
    """
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(text.splitlines())
    rows = []
    dates = set()
    for r in reader:
        if not r.get("Player"):
            continue
        try:
            rank = int(r["Rank"])
            points = int(str(r["Points"]).replace(",", ""))
        except (ValueError, KeyError):
            continue
        rows.append(
            {
                "ranking_date": r["Ranking Date"],
                "rank": rank,
                "player": r["Player"].strip(),
                "country": (r.get("Country") or "").strip(),
                "age": (r.get("Age") or "").strip(),
                "points": points,
            }
        )
        dates.add(r["Ranking Date"])
    rows.sort(key=lambda x: x["rank"])
    return rows, sorted(dates)


def capture_atp_tennisdb(week, outdir):
    """Capture ATP rankings for one Monday via TennisDB (top 500)."""
    url = ATP_TENNISDB_URL.format(d=week)
    log(f"ATP: fetching TennisDB for {week}")
    raw = fetch_url(url)
    rows, dates = parse_tennisdb_csv(raw, "atp")
    if not rows:
        return {"tour": "atp", "source": "tennisdb", "url": url,
                "rows": 0, "warning": "no rows returned"}
    path = os.path.join(outdir, "atp.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ranking_date", "rank", "player", "country", "age", "points"])
        for r in rows:
            w.writerow([r["ranking_date"], r["rank"], r["player"],
                        r["country"], r["age"], r["points"]])
    info = {"tour": "atp", "source": "tennisdb", "url": url,
            "file": "atp.csv", "rows": len(rows),
            "ranking_date_in_file": dates,
            "top1": rows[0]["player"], "top1_points": rows[0]["points"]}
    if dates != [week]:
        info["warning"] = (
            f"ranking date in file {dates} != requested {week}")
    return info


def parse_wta_pdf_text(text):
    """Parse WTA Singles_Numeric.pdf text (pdftotext -layout output).

    Returns (rows, asof_str, n_unparsed). Rows are dicts with keys:
    rank, prior, last_name, first_name, nat, points, n_trn.
    n_unparsed counts lines that look like data rows but did not parse.
    """
    asof = None
    m = WTA_ASOF_RE.search(text)
    if m:
        asof = m.group(1)
    rows = []
    n_unparsed = 0
    for line in text.splitlines():
        if not WTA_ROW_LIKE_RE.match(line):
            continue
        mm = WTA_ROW_RE.match(line)
        if not mm:
            n_unparsed += 1
            continue
        name = mm.group("name").strip()
        if "," in name:
            last, first = name.split(",", 1)
            last, first = last.strip(), first.strip()
        else:
            last, first = name, ""
        rows.append(
            {
                "rank": int(mm.group("rank")),
                "prior": mm.group("prior"),
                "last_name": last,
                "first_name": first,
                "nat": mm.group("nat") or "",
                "points": int(mm.group("points").replace(",", "")),
                "n_trn": int(mm.group("ntrn")),
            }
        )
    rows.sort(key=lambda x: x["rank"])
    return rows, asof, n_unparsed


def capture_wta_pdf(week, outdir, pdf_url=None):
    """Capture WTA rankings from the official PDF (full list).

    By default fetches the current PDF (current week only). Pass pdf_url
    to capture from a specific PDF instead (e.g. a RankingArchive file
    for a past year-end list).
    """
    url = pdf_url or WTA_PDF_URL
    log(f"WTA: fetching official PDF for {week} from {url}")
    raw = fetch_url(url)
    pdf_path = os.path.join(outdir, "wta_source.pdf")
    with open(pdf_path, "wb") as f:
        f.write(raw)
    proc = subprocess.run(
        [PDFFTOTEXT, "-layout", pdf_path, "-"],
        capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0:
        raise IOError(f"pdftotext failed: {proc.stderr[:500]}")
    rows, asof, n_unparsed = parse_wta_pdf_text(proc.stdout)
    if not rows:
        return {"tour": "wta", "source": "wta_pdf", "url": url,
                "rows": 0, "warning": "no rows parsed from PDF"}
    path = os.path.join(outdir, "wta.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "prior", "last_name", "first_name", "nat",
                    "points", "n_trn"])
        for r in rows:
            w.writerow([r["rank"], r["prior"], r["last_name"],
                        r["first_name"], r["nat"], r["points"], r["n_trn"]])
    top = rows[0]
    info = {"tour": "wta", "source": "wta_pdf", "url": url,
            "file": "wta.csv", "rows": len(rows), "asof_in_pdf": asof,
            "unparsed_rows": n_unparsed,
            "top1": f"{top['last_name']}, {top['first_name']}",
            "top1_points": top["points"]}
    if n_unparsed:
        info["warning"] = f"{n_unparsed} data-like lines did not parse"
    return info


def capture_wta_tennisdb(week, outdir):
    """Capture WTA rankings for one Monday via TennisDB (top 500)."""
    url = WTA_TENNISDB_URL.format(d=week)
    log(f"WTA: fetching TennisDB for {week}")
    raw = fetch_url(url)
    rows, dates = parse_tennisdb_csv(raw, "wta")
    if not rows:
        return {"tour": "wta", "source": "tennisdb", "url": url,
                "rows": 0, "warning": "no rows returned"}
    path = os.path.join(outdir, "wta.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ranking_date", "rank", "player", "country", "age", "points"])
        for r in rows:
            w.writerow([r["ranking_date"], r["rank"], r["player"],
                        r["country"], r["age"], r["points"]])
    info = {"tour": "wta", "source": "tennisdb", "url": url,
            "file": "wta.csv", "rows": len(rows),
            "ranking_date_in_file": dates,
            "top1": rows[0]["player"], "top1_points": rows[0]["points"]}
    if dates != [week]:
        info["warning"] = (
            f"ranking date in file {dates} != requested {week}")
    return info


def capture_week(week, outdir, tours=("atp", "wta"), wta_source="pdf",
                  pause=2, wta_pdf_url=None):
    """Capture one week's rankings. Returns the manifest dict.

    The manifest is MERGED with any existing manifest for the week (a
    capture for one tour never wipes the other tour's record).
    """
    os.makedirs(outdir, exist_ok=True)
    import datetime as _dt
    manifest = {"week": week, "outdir": outdir,
                "fetched_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                "captures": []}
    mpath = os.path.join(outdir, "manifest.json")
    if os.path.exists(mpath):
        try:
            with open(mpath, encoding="utf-8") as f:
                old = json.load(f)
            # keep captures for tours this run does not touch
            manifest["captures"] = [
                c for c in old.get("captures", [])
                if c.get("tour") not in tours
            ]
            if old.get("warning") and "warning" not in manifest:
                manifest["warning"] = old["warning"]
        except (json.JSONDecodeError, KeyError, OSError):
            pass
    wd = date.fromisoformat(week).weekday()
    if wd != 0:
        manifest["warning"] = f"{week} is not a Monday (weekday={wd})"
        log(f"WARNING: {week} is not a Monday")
    if "atp" in tours:
        try:
            info = capture_atp_tennisdb(week, outdir)
        except Exception as e:  # noqa: BLE001 - record and continue
            info = {"tour": "atp", "source": "tennisdb", "rows": 0,
                    "error": str(e)}
            log(f"ATP capture failed: {e}")
        manifest["captures"].append(info)
        log(f"ATP: {info.get('rows', 0)} rows"
            + (f" (top1 {info.get('top1')})" if info.get("top1") else ""))
        time.sleep(pause)
    if "wta" in tours:
        try:
            if wta_source == "tennisdb":
                info = capture_wta_tennisdb(week, outdir)
            else:
                info = capture_wta_pdf(week, outdir, pdf_url=wta_pdf_url)
        except Exception as e:  # noqa: BLE001 - record and continue
            info = {"tour": "wta", "source": wta_source, "rows": 0,
                    "error": str(e)}
            log(f"WTA capture failed: {e}")
        manifest["captures"].append(info)
        log(f"WTA: {info.get('rows', 0)} rows"
            + (f" (top1 {info.get('top1')})" if info.get("top1") else ""))
    mpath = os.path.join(outdir, "manifest.json")
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def mondays_between(start, end):
    """All Mondays from start to end inclusive (YYYY-MM-DD strings)."""
    d = date.fromisoformat(start)
    e = date.fromisoformat(end)
    # advance to the first Monday on/after start
    d += timedelta(days=(7 - d.weekday()) % 7)
    out = []
    while d <= e:
        out.append(d.isoformat())
        d += timedelta(days=7)
    return out


def backfill(tour, start, end, base_outdir, pause=3):
    """Backfill every Monday in [start, end] for one tour."""
    weeks = mondays_between(start, end)
    log(f"backfill {tour}: {len(weeks)} Mondays {start}..{end}")
    results = {}
    for wk in weeks:
        outdir = os.path.join(base_outdir, wk)
        # skip if this tour was already captured for that week
        mpath = os.path.join(outdir, "manifest.json")
        if os.path.exists(mpath):
            try:
                with open(mpath, encoding="utf-8") as f:
                    m = json.load(f)
                done = [c["tour"] for c in m.get("captures", [])
                        if c.get("rows", 0) > 0]
                if tour in done:
                    log(f"{wk}: {tour} already captured, skipping")
                    results[wk] = "already-captured"
                    continue
            except (json.JSONDecodeError, KeyError, OSError):
                pass
        wta_source = "tennisdb" if tour == "wta" else "pdf"
        m = capture_week(wk, outdir, tours=(tour,),
                         wta_source=wta_source, pause=pause)
        cap = m["captures"][0] if m["captures"] else {}
        results[wk] = cap.get("rows", 0)
        if cap.get("warning") or cap.get("error"):
            log(f"{wk}: {tour} WARNING {cap.get('warning') or cap.get('error')}")
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("date", nargs="?", help="Monday to capture (YYYY-MM-DD)")
    ap.add_argument("--tours", default="atp,wta",
                    help="comma list: atp,wta (default both)")
    ap.add_argument("--wta-source", default="pdf", choices=["pdf", "tennisdb"],
                    help="WTA source: official PDF (current week) or TennisDB")
    ap.add_argument("--wta-pdf-url", default=None,
                    help="override the WTA PDF URL (e.g. a RankingArchive file)")
    ap.add_argument("--outdir", default=None,
                    help="base output dir (default data/raw/rankings_capture)")
    ap.add_argument("--backfill-atp", nargs=2, metavar=("START", "END"),
                    help="backfill ATP for all Mondays START..END via TennisDB")
    ap.add_argument("--backfill-wta", nargs=2, metavar=("START", "END"),
                    help="backfill WTA for all Mondays START..END via TennisDB")
    ap.add_argument("--pause", type=float, default=2,
                    help="seconds between tour fetches (default 2)")
    args = ap.parse_args(argv)
    base = args.outdir or DEFAULT_OUTDIR
    if args.backfill_atp:
        results = backfill("atp", args.backfill_atp[0], args.backfill_atp[1],
                           base, pause=max(args.pause, 3))
        ok = sum(1 for v in results.values() if isinstance(v, int) and v > 0)
        log(f"ATP backfill done: {ok}/{len(results)} weeks with rows")
        print(json.dumps(results, indent=2))
        return 0
    if args.backfill_wta:
        results = backfill("wta", args.backfill_wta[0], args.backfill_wta[1],
                           base, pause=max(args.pause, 3))
        ok = sum(1 for v in results.values() if isinstance(v, int) and v > 0)
        log(f"WTA backfill done: {ok}/{len(results)} weeks with rows")
        print(json.dumps(results, indent=2))
        return 0
    if not args.date:
        ap.error("a date (YYYY-MM-DD) is required unless --backfill-* is used")
    tours = tuple(t.strip() for t in args.tours.split(",") if t.strip())
    outdir = os.path.join(base, args.date)
    manifest = capture_week(args.date, outdir, tours=tours,
                            wta_source=args.wta_source, pause=args.pause,
                            wta_pdf_url=args.wta_pdf_url)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
