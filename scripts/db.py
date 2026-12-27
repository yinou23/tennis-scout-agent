"""SQLite connection helper for the TSA runtime.

Every runtime script that needs the database opens it through
get_connection() here, instead of opening its own Postgres
connection from a database URL. The path comes from the SQLITE_PATH
environment variable, defaulting to data/tsa.db under the repo
root (the directory above this file's directory).

Two tours share this helper. The ATP database is data/tsa.db,
the WTA database is data/wta.db (same Sackmann schema, wta_*
tables). get_connection(tour="atp") is the default, so every
existing caller keeps reading the ATP database unchanged;
pass tour="wta" to open the WTA database. Any other tour value
falls back to ATP, so a bad query parameter can never open an
unexpected file.

Rows are plain tuples, the same as the old driver's default: no
row_factory is set, because every caller in the runtime path
reads rows positionally (row[0], tuple unpacking). Do not add
one without checking all callers first.
"""

import os
import sqlite3
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "tsa.db"
WTA_DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "wta.db"

# Environment overrides, one per tour. SQLITE_PATH keeps its old
# meaning (the ATP database); SQLITE_PATH_WTA overrides the WTA
# database only. Cloud Run sets SQLITE_PATH to /app/data/tsa.db;
# the WTA path stays the repo default unless overridden.
TOURS = ("atp", "wta")


def normalize_tour(tour):
    """Return "wta" for a WTA tour value, "atp" otherwise."""
    if isinstance(tour, str) and tour.strip().lower() == "wta":
        return "wta"
    return "atp"


def get_sqlite_path(tour="atp"):
    """Return the SQLite database path for a tour.

    ATP: SQLITE_PATH, or data/tsa.db. WTA: SQLITE_PATH_WTA, or
    data/wta.db.
    """
    if normalize_tour(tour) == "wta":
        raw = os.environ.get("SQLITE_PATH_WTA")
        if raw:
            return Path(raw)
        return WTA_DEFAULT_PATH
    raw = os.environ.get("SQLITE_PATH")
    if raw:
        return Path(raw)
    return DEFAULT_PATH


def get_connection(tour="atp"):
    """Open a sqlite3 connection to the TSA database for a tour.

    Raises sqlite3.OperationalError if the file cannot be opened
    (for example, the data/ directory does not exist). Callers
    that must not crash on a missing database catch that.
    """
    return sqlite3.connect(get_sqlite_path(tour))


def get_wta_connection():
    """Open a sqlite3 connection to the WTA database."""
    return get_connection("wta")
