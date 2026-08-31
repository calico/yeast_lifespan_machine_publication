#!/usr/bin/env python3
"""Download large binary artifacts (CV model weights) from the Zenodo record.

These files are deliberately NOT stored in git or baked into the Docker image
(they are hundreds of MB). They live in the host-mounted ``data/`` volume
(``data/cv_weights`` by default), so the pipeline-api container reads them
through the ``./data:/usr/src/data`` bind mount — no image rebuild required.

This script reads ``yeast_lifespan_machine/processor_cv/resources/weights_manifest.json``,
downloads any listed artifact that is missing or whose SHA-256 does not match,
verifies the checksum, and places it under its destination directory.

Usage:
    python bin/fetch_artifacts.py            # fetch anything missing/invalid
    python bin/fetch_artifacts.py --force    # re-download everything
    python bin/fetch_artifacts.py --check    # verify only; don't download

The Zenodo record id comes from the manifest (``zenodo_record``) or the
``YLM_ZENODO_RECORD`` environment variable (which takes precedence). Until a real
record id is set, files that are already present still validate; only genuinely
missing files require the record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import urllib.request

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(
    REPO_ROOT, "yeast_lifespan_machine", "processor_cv", "resources", "weights_manifest.json"
)
PLACEHOLDER_RECORD = "<ZENODO_RECORD>"


def _sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _print_manual_help(items, reason):
    """Print clear, copy-pasteable manual-download instructions to stderr.

    ``items`` is a list of ``(filename, dest_path)`` for the files that could not
    be obtained automatically.
    """
    dirs = sorted({os.path.dirname(dest) or "." for _, dest in items})
    bar = "=" * 72
    lines = [
        "",
        bar,
        "  REQUIRED DATA FILES ARE NOT AVAILABLE",
        f"  {reason}",
        "",
        "  These files must be obtained MANUALLY from the Zenodo archive (they",
        "  are too large to ship in git):",
        "",
    ]
    lines += [f"      - {name}" for name, _ in items]
    lines += ["", "  Save them into:"]
    lines += [f"      {d}" for d in dirs]
    lines += [
        "",
        "  Get them from the project's Zenodo record — open the DOI (or, during",
        "  peer review, the anonymous preview link provided with the submission),",
        "  download each file above, and place it at the path shown. Then re-run",
        "  this command (or the pipeline).",
        bar,
        "",
    ]
    print("\n".join(lines), file=sys.stderr)


def _download(url, dest):
    """Stream ``url`` to ``dest`` atomically (temp file + rename)."""
    dest_dir = os.path.dirname(dest)
    os.makedirs(dest_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest_dir, suffix=".part")
    os.close(fd)
    try:
        with urllib.request.urlopen(url) as resp, open(tmp, "wb") as out:
            while True:
                block = resp.read(1 << 20)
                if not block:
                    break
                out.write(block)
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _confirm_download(names, record, assume_yes):
    """Ask before downloading from Zenodo. Returns True to proceed.

    Auto-proceeds (no prompt) when ``--yes`` is given or stdin is not a TTY
    (e.g. CI / piped), so automation never hangs; a human running it
    interactively (e.g. via run_publication.sh) is asked first.
    """
    print("")
    print(f"About to download {len(names)} file(s) from the Zenodo record "
          f"{record} (this can be a few hundred MB):")
    for n in names:
        print(f"    - {n}")
    if assume_yes or not sys.stdin.isatty():
        print("Proceeding with download (non-interactive / --yes).")
        return True
    try:
        resp = input(f"Download the {len(names)} file(s) now? [Y/n] ").strip().lower()
    except EOFError:
        return True
    return resp not in ("n", "no", "q", "quit")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true",
                        help="Re-download every artifact even if present and valid.")
    parser.add_argument("--check", action="store_true",
                        help="Verify presence/checksums only; never download.")
    parser.add_argument("-y", "--yes", action="store_true",
                        help="Do not prompt before downloading; proceed automatically.")
    parser.add_argument("--manifest", default=MANIFEST, help="Path to the manifest JSON.")
    args = parser.parse_args(argv)

    with open(args.manifest) as f:
        manifest = json.load(f)

    record = os.environ.get("YLM_ZENODO_RECORD") or manifest.get("zenodo_record")
    default_dest = manifest.get("default_dest_dir", "data/cv_weights")
    url_template = manifest["url_template"]

    # First pass: report status and collect what still needs downloading.
    to_fetch = []  # list of (art, dest)
    for art in manifest["artifacts"]:
        name = art["filename"]
        dest_dir = os.path.join(REPO_ROOT, art.get("dest_dir", default_dest))
        dest = os.path.join(dest_dir, name)

        if os.path.exists(dest) and not args.force:
            if _sha256(dest) == art["sha256"]:
                print(f"  ok      {name} (present, checksum matches)")
                continue
            print(f"  STALE   {name} (checksum mismatch)")
        elif os.path.exists(dest) and args.force:
            print(f"  force   {name} (re-downloading)")
        else:
            print(f"  MISSING {name}")
        to_fetch.append((art, dest))

    if not to_fetch:
        return 0

    if args.check:
        _print_manual_help(
            [(a["filename"], d) for a, d in to_fetch],
            "%d artifact(s) are missing or have the wrong checksum." % len(to_fetch),
        )
        return 1

    # We need to download, but can't without a real Zenodo record id.
    if not record or record == PLACEHOLDER_RECORD:
        _print_manual_help(
            [(a["filename"], d) for a, d in to_fetch],
            "No Zenodo record id is configured, so automatic download is not possible.",
        )
        return 2

    # Ask before hitting the network (unless --yes / non-interactive).
    if not _confirm_download([a["filename"] for a, _ in to_fetch], record, args.yes):
        print(f"Skipped downloading {len(to_fetch)} file(s) at your request. Run "
              f"`python bin/fetch_artifacts.py` later to fetch them.", file=sys.stderr)
        return 4

    failed = []  # (filename, dest)
    for art, dest in to_fetch:
        name = art["filename"]
        url = url_template.format(record=record, filename=name)
        print(f"  fetching {name} <- {url}")
        try:
            _download(url, dest)
            if _sha256(dest) != art["sha256"]:
                print(f"  FAILED  {name}: downloaded file has the wrong checksum",
                      file=sys.stderr)
                failed.append((name, dest))
                continue
        except Exception as e:  # noqa: BLE001 — any download error -> manual fallback
            print(f"  FAILED  {name}: {e}", file=sys.stderr)
            failed.append((name, dest))
            continue
        print(f"  ok      {name} (downloaded, checksum verified)")

    if failed:
        _print_manual_help(failed, "Automatic download from Zenodo failed.")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
