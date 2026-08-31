# Image for the YLM Survival Analysis API.
#
# Build (from repo root):
#   docker build -f dockerfiles/api.surv.Dockerfile -t ylm-survival-api .
#
# Run:
#   docker run --rm -p 8011:8011 ylm-survival-api
#
# Or, as part of the full stack:
#   docker compose -f docker-compose.publication.yml up survival-api

# R >= 4.5 is required: rpy2 >= 3.6 calls R_getVar, which was added in R 4.5.
#
# We pin to R 4.6 (not 4.5.x) because Posit Package Manager only ships
# binaries for the *current* R minor version. R 4.6 succeeded R 4.5 in
# early 2026, after which PPM stopped updating 4.5 binaries — leaving
# rocker/r-ver:4.5.1 stuck on Sep 2025 versions of riskRegression /
# adjustedCurves that have a known memory regression on stratified Cox
# adjustedsurv calls. The 2026.03 versions cut memory by ~3-5x.
#
# Using rocker/r-ver (Ubuntu 22.04 LTS jammy) rather than r-base because
# r-base:4.5+ is on Debian forky, which Posit Package Manager has no
# binary repo for. rocker/r-ver ships with PPM preconfigured.
FROM rocker/r-ver:4.6.0

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/usr/src

# System deps: Python interpreter + dev headers needed by rpy2 and the
# CRAN packages we install below.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-dev \
        python3-venv \
        build-essential \
        pkg-config \
        libcurl4-openssl-dev \
        libssl-dev \
        libxml2-dev \
        libfontconfig1-dev \
        libfreetype6-dev \
        libpng-dev \
        libtiff5-dev \
        libjpeg-dev \
        libharfbuzz-dev \
        libfribidi-dev \
        libcairo2-dev \
        liblapack-dev \
        libblas-dev \
        gfortran \
        libgit2-dev \
        libssh2-1-dev \
    && rm -rf /var/lib/apt/lists/*

# R packages required by yeast_lifespan_machine.analysis.survival_analysis.
# rocker/r-ver has Posit Package Manager wired up as the default repo, so
# install.packages() pulls pre-built jammy binaries — fast, and avoids
# the OOM-during-parallel-compile that hits small packages like `fs`.
RUN R -e " \
      pkgs <- c('survival','emmeans','adjustedCurves','riskRegression','nnet'); \
      install.packages(pkgs); \
      bad <- pkgs[!sapply(pkgs, requireNamespace, quietly=TRUE)]; \
      if (length(bad)) { \
        message('FAILED: ', paste(bad, collapse=', ')); \
        quit(status=1); \
      } \
    "
WORKDIR /usr/src

# Install Python deps before copying source so code edits don't bust the cache.
COPY yeast_lifespan_machine/apis/requirements.survival.txt /tmp/requirements.surv.txt
RUN python3 -m pip install --no-cache-dir --break-system-packages \
        -r /tmp/requirements.surv.txt

# Copy only the parts of the package the survival API actually imports:
# the top-level package init, the survival_analysis module, and the apis
# subpackage. This keeps the image small and avoids dragging in
# acquisition / cv / hardware_control and their dependencies.
COPY yeast_lifespan_machine/__init__.py ./yeast_lifespan_machine/__init__.py
COPY yeast_lifespan_machine/analysis/__init__.py ./yeast_lifespan_machine/analysis/__init__.py
COPY yeast_lifespan_machine/analysis/survival_analysis.py ./yeast_lifespan_machine/analysis/survival_analysis.py
COPY yeast_lifespan_machine/apis ./yeast_lifespan_machine/apis

# Port the container listens on. Override at runtime with -e PORT=...
# (and remember to publish the matching host port with -p <host>:<PORT>).
ENV PORT=8011
EXPOSE 8011

# Shell form via `sh -c` so $PORT is expanded at container start.
CMD ["sh", "-c", "uvicorn yeast_lifespan_machine.apis.survival_api:app --host 0.0.0.0 --port ${PORT}"]
