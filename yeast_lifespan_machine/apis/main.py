"""
Main entry point for running YLM APIs.

Usage:
    # Run the main API (experiment config + analysis + viewer)
    python -m yeast_lifespan_machine.apis.main

    # Run the pipeline API (launch + monitor the process / CV pipelines)
    python -m yeast_lifespan_machine.apis.main --app pipeline

Or with environment variable:
    YLM_ENVIRONMENT=prod python -m yeast_lifespan_machine.apis.main
"""

import argparse
import os

import uvicorn

from yeast_lifespan_machine.utils.config import CONFIG

APPS = {
    "main": "yeast_lifespan_machine.apis.app:app",
    "pipeline": "yeast_lifespan_machine.apis.pipeline_api:app",
    "acquisition": "yeast_lifespan_machine.apis.acquisition.app:app",
}


def main():
    """Run a FastAPI server."""
    parser = argparse.ArgumentParser(description="Run a YLM API server")
    parser.add_argument(
        "--app",
        choices=list(APPS.keys()),
        default="main",
        help="Which API to run (default: main)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port to listen on (default from config.json)",
    )
    args = parser.parse_args()

    environment = os.getenv("YLM_ENVIRONMENT", "dev")
    default_ports = CONFIG.get("API_PORTS", {})
    port = args.port or int(os.getenv("YLM_PORT", default_ports.get(args.app, 8000)))

    app_path = APPS[args.app]
    print(f"Starting YLM {args.app.title()} API (environment: {environment}) on port {port}...")
    print(f"Loading: {app_path}")
    os.environ["YLM_ENVIRONMENT"] = environment

    reload = os.getenv("YLM_RELOAD", "false").lower() in ("1", "true", "yes")

    # The acquisition app owns per-process hardware singletons and spawns
    # camera/display child processes (mp 'spawn'). Reloading re-imports and
    # re-forks the process, which corrupts that state, so force it off here
    # regardless of YLM_RELOAD. It also must stay single-worker (uvicorn.run
    # defaults to one worker).
    if args.app == "acquisition":
        reload = False

    uvicorn.run(
        app_path,
        host="0.0.0.0",
        port=port,
        reload=reload,
        root_path=os.getenv("ROOT_PATH", ""),
    )


if __name__ == "__main__":
    main()
