#!/usr/bin/env bash
#
# One-command launcher for the Yeast Lifespan Machine public release.
#
# Brings up the full local stack (MySQL + APIs + Streamlit dashboard +
# static frontend) defined in docker-compose.publication.yml, and loads the
# bundled experiment database (db.sql.gz) into MySQL on first run.
#
# Usage:
#   ./run_publication.sh
#
# Environment overrides:
#   YLM_DB_PASSWORD   MySQL root password (default: ylm_local)
#   DB_DUMP           Path to the gzipped SQL dump (default: ./db.sql.gz)
#
set -euo pipefail

cd "$(dirname "$0")"

COMPOSE_FILE="docker-compose.publication.yml"
export YLM_DB_PASSWORD="${YLM_DB_PASSWORD:-ylm_local}"
DB_DUMP="${DB_DUMP:-db.sql.gz}"

# docker compose (v2) vs docker-compose (v1)
if docker compose version >/dev/null 2>&1; then
  DC="docker compose"
elif command -v docker-compose >/dev/null 2>&1; then
  DC="docker-compose"
else
  echo "ERROR: Docker Compose is not installed." >&2
  exit 1
fi
DC="$DC -f $COMPOSE_FILE"

# ── Data directories (bind-mounted into the containers) ────────────
echo "==> Ensuring data/ directories exist..."
mkdir -p data/raw_tifs data/processed_tifs data/processed_jpgs data/cv_results data/runs \
         data/processed_data/metadata_reports data/processed_data/lifespan_records \
         data/acq_demo data/cv_weights data/image_statistics data/fluorescent_data

# ── CV model weights (fetched into the mounted data/ volume) ────────
# Large data artifacts (CV model weights, and the database dump) are not shipped
# in git; they are fetched from the Zenodo record by fetch_artifacts.py — weights
# into data/cv_weights (read by the pipeline-api container via the ./data mount)
# and db.sql.gz into the repo root. This step is NON-BLOCKING: fetch_artifacts.py
# prints loud, explicit instructions for anything it can't obtain, and the stack
# still starts. Missing CV weights only affect the /cv step; a missing db.sql.gz
# is handled definitively by the database-import step below.
echo "==> Fetching data artifacts (CV weights, database dump) if needed..."
if ! python3 bin/fetch_artifacts.py; then
  echo "" >&2
  echo "########################################################################" >&2
  echo "# WARNING: some data artifacts were NOT downloaded (see the message above)." >&2
  echo "# The stack will still start. Missing CV weights (data/cv_weights/) only" >&2
  echo "# affect the /cv step; if db.sql.gz is missing, the database-import step" >&2
  echo "# below will stop with download instructions." >&2
  echo "########################################################################" >&2
  echo "" >&2
fi

echo "==> Building and starting MySQL..."
$DC up -d --build --remove-orphans mysql

echo "==> Waiting for MySQL to accept authenticated connections..."
# NB: `mysqladmin ping` reports "mysqld is alive" even during first-time
# initialization (before the root password is set) and even on access-denied,
# so it is unreliable as a readiness gate. Run a real authenticated query
# instead and only proceed once it succeeds.
for i in $(seq 1 90); do
  if docker exec ylm-mysql mysql -uroot -p"$YLM_DB_PASSWORD" -e "SELECT 1" >/dev/null 2>&1; then
    echo "    MySQL is ready."
    break
  fi
  if [ "$i" -eq 90 ]; then
    echo "ERROR: MySQL did not become ready in time." >&2
    $DC logs mysql | tail -n 40 >&2
    exit 1
  fi
  sleep 3
done

# ── Load the database once ─────────────────────────────────────────
# Skip if the experiments schema already has tables (idempotent re-runs).
TABLE_COUNT="$(docker exec ylm-mysql mysql -uroot -p"$YLM_DB_PASSWORD" -N -B -e \
  "SELECT COUNT(*) FROM information_schema.tables WHERE table_schema='experiments';" 2>/dev/null || echo 0)"

if [ "${TABLE_COUNT:-0}" -gt 0 ]; then
  echo "==> Database already populated (${TABLE_COUNT} tables in 'experiments'); skipping import."
else
  if [ ! -f "$DB_DUMP" ]; then
    echo "" >&2
    echo "########################################################################" >&2
    echo "# Database dump not found: $DB_DUMP" >&2
    echo "#" >&2
    echo "# The experiment database is large and is NOT shipped in git. It is" >&2
    echo "# distributed via the project's Zenodo archive:" >&2
    echo "#" >&2
    echo "#     DOI: 10.5281/zenodo.22035419" >&2
    echo "#     https://doi.org/10.5281/zenodo.22035419" >&2
    echo "#" >&2
    echo "# To finish setup:" >&2
    echo "#   1. Download 'db.sql.gz' from the Zenodo record above." >&2
    echo "#   2. Place it in the repository root, or point DB_DUMP at it:" >&2
    echo "#        DB_DUMP=/path/to/db.sql.gz ./run_publication.sh" >&2
    echo "#   3. Re-run ./run_publication.sh (already-started services are reused)." >&2
    echo "########################################################################" >&2
    echo "" >&2
    echo "MySQL is running but empty, so the APIs will not work until the database" >&2
    echo "is imported. Stop the stack any time with:" >&2
    echo "    $DC down" >&2
    exit 1
  fi
  echo "==> Importing $DB_DUMP into MySQL (this is large and may take a while)..."
  # The dump contains its own CREATE DATABASE / USE statements, so we pipe it
  # to the server without selecting a database. --force skips statements that
  # do not apply to a local server (e.g. Cloud SQL IAM GRANTs / the mysql
  # system schema captured in the dump) instead of aborting the whole import.
  if command -v pv >/dev/null 2>&1; then
    pv "$DB_DUMP" | gunzip -c | docker exec -i ylm-mysql mysql -uroot -p"$YLM_DB_PASSWORD" --force
  else
    echo "    (install 'pv' for a progress bar)"
    gunzip -c "$DB_DUMP" | docker exec -i ylm-mysql mysql -uroot -p"$YLM_DB_PASSWORD" --force
  fi
  echo "    Import complete."
fi

# ── Start the rest of the stack ────────────────────────────────────
echo "==> Building and starting APIs, dashboard, and frontend..."
$DC up -d --build --remove-orphans

# ── Seed the DEMO_YLM mocked scope ─────────────────────────────────
# The acquisition demo is DB-backed: it needs a Scope row named DEMO_YLM.
# Seed it via the main-api container (has Django + DB access), idempotently,
# then restart the demo so it picks up the scope on boot.
echo "==> Seeding DEMO_YLM mocked scope..."
if $DC exec -T main-api python -m yeast_lifespan_machine.database.ylm.maintenance.seed_demo_scope; then
  $DC restart acquisition-demo >/dev/null 2>&1 || true
else
  echo "    (seed failed; the acquisition demo will fall back to an offline mocked scope)"
fi

# ── Summary of running services ────────────────────────────────────
# Aligned table: Service | URL | what it's for. Keep the column widths in
# the divider in sync with the printf format below if you edit them.
row() { printf "  %-13s %-49s %s\n" "$1" "$2" "$3"; }

echo ""
echo "========================================================================================================================"
echo " Yeast Lifespan Machine is up. Open the Frontend first — it links to everything else."
echo "------------------------------------------------------------------------------------------------------------------------"
row "SERVICE" "URL" "PURPOSE"
echo "------------------------------------------------------------------------------------------------------------------------"
row "Frontend"    "http://localhost:8010"                             "Start here — landing page linking all the tools below"
row "Acquisition" "http://localhost:8013/api/static/acquisition.html" "Mocked microscope demo: live view, explore, run a timelapse"
row "Main API"    "http://localhost:8006/docs"                        "Core REST API — experiments & DB access (Swagger docs)"
row "Pipeline API" "http://localhost:8012/docs"                       "CV image-processing pipeline API (Swagger docs)"
row "Survival API" "http://localhost:8011/docs"                       "Survival / lifespan analysis API, R-backed (Swagger docs)"
row "MySQL"       "localhost:3306"                                    "Database — connect with a MySQL client (user: root, db: experiments)"
row "Dashboard"   "http://localhost:8501"                             "Progress of current / recently acquired experiments (Streamlit)"
echo "------------------------------------------------------------------------------------------------------------------------"
echo "  Follow logs:   $DC logs -f"
echo "  Stop stack:    $DC down"
echo "  Reset DB:      $DC down -v   (deletes the imported database volume)"
echo "========================================================================================================================"
