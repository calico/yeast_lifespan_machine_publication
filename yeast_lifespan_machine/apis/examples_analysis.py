"""
Example usage of the YLM Analysis API.

Start the server:
    python -m yeast_lifespan_machine.apis.main --app analysis

Run this script:
    python -m yeast_lifespan_machine.apis.examples_analysis

Interactive API docs (once server is running):
    http://localhost:8001/docs
"""

import json

import requests

BASE_URL = "http://localhost:8001"


def print_response(label: str, resp: requests.Response) -> None:
    print(f"\n{'='*60}")
    print(f" {label}")
    print(f" Status: {resp.status_code}")
    print(f"{'='*60}")
    data = resp.json()
    print(json.dumps(data, indent=2, default=str)[:2000])
    if len(json.dumps(data)) > 2000:
        print("  ... (truncated)")


def main():
    # ── 1. List experiments ──────────────────────────────────────
    # Equivalent to: the Bokeh app's experiment table on page load.
    # Use filter_on="qc_performed" to show only QC'd experiments.
    resp = requests.get(f"{BASE_URL}/api/experiments", params={
        "filter_on": "processed",
    })
    print_response("1. List experiments (filter: processed)", resp)
    experiments = resp.json()

    if not experiments:
        print("\nNo experiments found. Is the database connected?")
        return

    exp_name = experiments[0]["name"]
    print(f"\n→ Using experiment: {exp_name}")

    # ── 2. Get samples for a single experiment ───────────────────
    # Equivalent to: clicking a row in the Bokeh experiment table.
    # version_view controls which processing versions appear:
    #   "all"    — every version (may have duplicates per channel)
    #   "latest" — most recent processor + CV version per channel
    #   "first"  — earliest version per channel
    resp = requests.get(
        f"{BASE_URL}/api/experiments/{exp_name}/samples",
        params={"version_view": "latest"},
    )
    print_response(f"2. Samples for {exp_name} (latest versions)", resp)
    samples = resp.json()

    if not samples:
        print("\nNo samples found for this experiment.")
        return

    # ── 3. Get samples for multiple experiments at once ──────────
    # Use the /samples endpoint with repeated `name` query params.
    # Equivalent to: selecting multiple rows in the experiment table.
    if len(experiments) >= 2:
        exp_names = [experiments[0]["name"], experiments[1]["name"]]
        resp = requests.get(
            f"{BASE_URL}/api/experiments/samples",
            params={"name": exp_names, "version_view": "latest"},
        )
        print_response(f"3. Samples for {exp_names} (multi-experiment)", resp)

    # ── 4. Search metadata ───────────────────────────────────────
    # Searches across strain names, genotypes, gene names, and media
    # recipe names. Returns matching experiments and (if <100 matches)
    # the matching channel/sample rows.
    search_term = samples[0].get("strain_name", "BY4741")
    resp = requests.get(f"{BASE_URL}/api/search", params={
        "q": search_term,
        "version_view": "latest",
    })
    print_response(f"4. Search for '{search_term}'", resp)

    # ── 5. Compute survival curves ───────────────────────────────
    # This is the main plotting endpoint. The frontend sends:
    #   - which channels to include
    #   - all plot settings (metric, split_by, event_type, etc.)
    # The API returns fitted curve data ready to render.
    selected = samples[:4]
    channel_selections = [
        {
            "experiment_name": s["experiment_name"],
            "channel_number": s["channel_number"],
            "processor_version": s["processor_version"],
            "cv_version": s["cv_version"],
        }
        for s in selected
    ]

    # 5a. Kaplan-Meier, split by strain
    resp = requests.post(f"{BASE_URL}/api/lifespan/curves", json={
        "channels": channel_selections,
        "metric": "bud_cnt",          # "bud_cnt" (RLS) or "tls" (time)
        "split_by": ["strain"],       # group curves by these columns
        "plot_type": "km",            # "km" or "hazard"
        "event_type": "Death",        # what counts as the event
        "nonevent_handling": "censored",  # "censored", "as_event", "excluded"
        "score_threshold": 0.5,
    })
    print_response("5a. KM curves (split by strain, RLS)", resp)

    # 5b. Same request — demonstrates Layer 2 (curve) cache hit
    resp = requests.post(f"{BASE_URL}/api/lifespan/curves", json={
        "channels": channel_selections,
        "metric": "bud_cnt",
        "split_by": ["strain"],
        "plot_type": "km",
        "event_type": "Death",
        "nonevent_handling": "censored",
        "score_threshold": 0.5,
    })
    print_response("5b. KM curves (identical request — full cache hit)", resp)

    # 5c. Switch metric to TLS — Layer 1 (observation) cache hit,
    #     but Layer 2 miss since the metric changed, so curves are refit.
    resp = requests.post(f"{BASE_URL}/api/lifespan/curves", json={
        "channels": channel_selections,
        "metric": "tls",
        "split_by": ["strain"],
        "plot_type": "km",
        "event_type": "Death",
        "nonevent_handling": "censored",
        "score_threshold": 0.5,
    })
    print_response("5c. KM curves (TLS — observations cached, curves refit)", resp)

    # 5d. Nelson-Aalen hazard estimate
    resp = requests.post(f"{BASE_URL}/api/lifespan/curves", json={
        "channels": channel_selections,
        "metric": "bud_cnt",
        "split_by": ["strain"],
        "plot_type": "hazard",
        "event_type": "Death",
        "nonevent_handling": "censored",
        "score_threshold": 0.5,
    })
    print_response("5d. Hazard curves", resp)

    # ── 6. Download raw observations ─────────────────────────────
    # Returns individual lifespan predictions (one row per cell).
    # Use this for CSV export in the frontend.
    resp = requests.post(f"{BASE_URL}/api/lifespan/data", json={
        "channels": channel_selections,
        "score_threshold": 0.5,
    })
    print_response("6. Raw lifespan observations (for download/export)", resp)

    # ── 7. Cache management ──────────────────────────────────────
    resp = requests.get(f"{BASE_URL}/api/lifespan/cache")
    print_response("7a. Cache stats", resp)

    # Uncomment to clear caches:
    # resp = requests.delete(f"{BASE_URL}/api/lifespan/cache")
    # print_response("7b. Clear caches", resp)

    print("\nDone — all endpoints exercised.")


if __name__ == "__main__":
    main()
