"""Seed a DEMO_YLM mocked microscope into the experiments database (idempotent).

The web acquisition demo runs against mocked hardware but is otherwise DB-backed:
it reads its scope config from the database and lets you create/select real
ExperimentConfigs against it from the experiment-setup UI. This script creates the
scope it needs.

Rather than hand-build every field, it clones an existing Scope (its imaging
channels + microfluidics-controller config) into a scope named ``DEMO_YLM``,
adjusted for the demo: storage paths under the demo data dir and a hardware
autofocus entry in ``additional_configuration``. The mocked drivers
(``MOCK_YLM_*``) fake the actual hardware at runtime, so the cloned ports/cards
are irrelevant.

Run (idempotent — skips if DEMO_YLM already exists unless --force):
    python -m yeast_lifespan_machine.database.ylm.maintenance.seed_demo_scope
"""

from __future__ import annotations

import argparse
import json
import os

DEMO_NAME = os.environ.get("YLM_ACQ_SCOPE", "DEMO_YLM")
DEMO_STORAGE = os.environ.get("YLM_ACQ_STORAGE", "/usr/src/data/acq_demo")
DEMO_NET_STORAGE = os.environ.get("YLM_ACQ_NET_STORAGE", "/usr/src/data/acq_demo_network")


def seed(source_scope_name: str | None = None, force: bool = False):
    import yeast_lifespan_machine as ylm

    ylm.db.connect()
    Scope = ylm.db.models.Scope

    existing = Scope.objects.filter(name=DEMO_NAME).first()
    if existing is not None:
        if not force:
            # Non-destructive patch: ensure the mock-required rotation is set
            # (older seeds cloned the source scope's rotation, e.g. 90, which
            # breaks channel-marker registration against the DXF mock).
            if existing.camera_rotation != 0:
                existing.camera_rotation = 0
                existing.save(update_fields=["camera_rotation"])
                print(f"Scope {DEMO_NAME!r} (id={existing.id}): set camera_rotation=0.")
            else:
                print(f"Scope {DEMO_NAME!r} already exists (id={existing.id}); nothing to do.")
            return existing
        print(f"Deleting existing {DEMO_NAME!r} (id={existing.id}) to reseed...")
        existing.delete()  # cascades imaging channels + microfluidics config

    # Choose a source scope to clone from.
    if source_scope_name:
        source = Scope.objects.get(name=source_scope_name)
    else:
        source = Scope.objects.exclude(name=DEMO_NAME).order_by("id").first()
    if source is None:
        raise SystemExit(
            "No source scope found to clone from. Load the database first "
            "(run_publication.sh imports db.sql.gz)."
        )
    print(f"Cloning scope {source.name!r} (id={source.id}) -> {DEMO_NAME!r}")

    # ── Clone the Scope row ──────────────────────────────────────────
    demo = Scope.objects.get(pk=source.pk)
    demo.pk = None
    demo.id = None
    demo.name = DEMO_NAME
    demo.local_storage_path = DEMO_STORAGE
    demo.network_storage_mount_point = DEMO_NET_STORAGE
    demo.ip_address = ""
    # The source scope may carry a live Google Chat webhook. The demo must never
    # inherit it: it is a leaked secret, and an unreachable webhook wedges the
    # timelapse (broadcast() POSTs are joined on the run thread). The runtime
    # session also blanks this in mock mode as a backstop (see session._build).
    if getattr(demo, "webhook_url", None):
        demo.webhook_url = ""
    # The mocked camera renders the device DXF directly in stage-axis orientation
    # (see mocked_dxf_scene), so the demo scope must be rotation 0 or channel-
    # marker registration compares a rotated reference and every non-origin
    # marker drifts on the first timepoint.
    demo.camera_rotation = 0
    try:
        additional = json.loads(source.additional_configuration or "{}")
    except (ValueError, TypeError):
        additional = {}
    additional.setdefault("LEDs", {"488": ["ao", 1]})
    # The demo uses a hardware autofocus (mocked). Matches the previous
    # fully-offline demo config.
    additional["hw_autofocus"] = {"type": "purefocus850", "which_port": "COM4"}
    demo.additional_configuration = json.dumps(additional)
    demo.save()

    # ── Clone imaging channels (reverse FK) ──────────────────────────
    n_channels = 0
    for ch in source.imagingchannel_set.all():
        ch.pk = None
        ch.id = None
        ch.scope = demo
        ch.save()  # keeps its type FK + settings
        n_channels += 1
    print(f"  cloned {n_channels} imaging channel(s)")

    # ── Clone the microfluidics-controller config (OneToOne) ─────────
    try:
        mfc = source.microfluidicscontrollerconfig
    except Exception:  # noqa: BLE001 — RelatedObjectDoesNotExist / no config
        mfc = None
    if mfc is not None:
        mfc.pk = None
        mfc.id = None
        mfc.scope = demo
        mfc.save()
        print("  cloned microfluidics-controller config")

    print(
        f"Done: scope {DEMO_NAME!r} id={demo.id}. "
        f"Create experiments against it from the experiment-setup UI."
    )
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed the DEMO_YLM mocked scope.")
    parser.add_argument("--source", help="Scope name to clone (default: first existing).")
    parser.add_argument("--force", action="store_true", help="Delete + reseed if it exists.")
    args = parser.parse_args()
    seed(args.source, args.force)
