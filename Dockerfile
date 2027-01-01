# TSA FastAPI backend (SQLite version) — Docker image.
#
# Build from the repo root:
#   docker build -t tsa-api-sqlite .
# Run (host network, so the API is on localhost:8000):
#   docker run --rm --network=host -e TSA_HOST=127.0.0.1 -e TSA_PORT=8000 tsa-api-sqlite
# Or with port mapping (needs the container to listen on 0.0.0.0):
#   docker run --rm -p 8000:8000 -e TSA_HOST=0.0.0.0 -e TSA_PORT=8000 tsa-api-sqlite
#
# The SQLite databases (data/tsa.db, ~172 MB, and data/wta.db) are
# baked into the image. They are read-only at runtime: the API
# never writes to either database (all writes happen offline via
# the import/compute scripts). To refresh the data, rebuild the
# image with a new data/tsa.db and/or data/wta.db.
# No LLM key is baked in; set GEMINI_API_KEY at run time if needed.
# No Postgres, no DATABASE_URL: the runtime reads SQLITE_PATH
# (default /app/data/tsa.db; WTA default /app/data/wta.db).

FROM python:3.12-slim

WORKDIR /app

# Install dependencies first (better layer caching).
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Runtime code + the SQLite databases (ATP and WTA).
COPY scripts/ /app/scripts/
COPY data/tsa.db /app/data/tsa.db
COPY data/wta.db /app/data/wta.db

# Locked-model data: weekly ranking CSVs + tour-qual/Challenger
# CSVs (shipped as the tsa-locked-data.tar.gz release asset,
# extracted by the Cloud Build first step). The locked 23/21-col
# models replay these at startup; without them the locked
# probability call fails and /report returns an error.
COPY data/tennis_atp /app/data/tennis_atp
COPY data/raw/tennis_wta /app/data/raw/tennis_wta

ENV SQLITE_PATH=/app/data/tsa.db
ENV SQLITE_PATH_WTA=/app/data/wta.db
ENV TSA_DATA_DIR=/app/data
ENV TSA_WEEKLY_ATP_GLOB=/app/data/tennis_atp/atp_rankings_*.csv
ENV TSA_QUAL_CHALL_ATP_GLOB=/app/data/tennis_atp/atp_matches_qual_chall_*.csv
ENV TSA_WEEKLY_WTA_GLOB=/app/data/raw/tennis_wta/wta_rankings_*.csv
ENV TSA_WTA_QUAL_GLOB=/app/data/raw/tennis_wta/wta_matches_qual_itf_*.csv
ENV TSA_HOST=0.0.0.0
ENV TSA_PORT=8000

EXPOSE 8000

CMD ["python", "scripts/api.py"]
