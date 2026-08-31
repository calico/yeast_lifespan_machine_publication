"""
Describe an OME-Zarr HCS plate (e.g. the ROI-only plates written by
:mod:`yeast_lifespan_machine.utils.zarr.rois`).

Prints the plate layout (rows / columns / wells), how many fields (ROIs /
fields-of-view) each well holds, and the shape / dtype / pyramid levels of the
image arrays.  Works on local paths and ``gs://`` URIs.

Usage
-----
::

    # human-readable summary
    python -m yeast_lifespan_machine.utils.zarr.describe_rois \\
        gs://example-ylm-zarr-bucket/processed_zarrs/EXP.v1276.processed_catchers.zarr

    # structured JSON (for piping into jq, etc.)
    python -m yeast_lifespan_machine.utils.zarr.describe_rois PATH --json

    # fast: plate-level metadata only, skip the per-well field scan
    python -m yeast_lifespan_machine.utils.zarr.describe_rois PATH --quick

Options
    --json      Emit a structured JSON document instead of the text summary.
    --quick     Skip listing every well (uses plate metadata only).  Much
                faster for large remote plates, but per-well field counts and
                the populated-well count are omitted.
    --indent N  JSON indent (default 2).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

import zarr


# ---------------------------------------------------------------------------
# Store / metadata helpers
# ---------------------------------------------------------------------------

def _open_root(path: str) -> zarr.Group:
    """Open the plate root group read-only (local path or ``gs://`` URI).

    For ``gs://`` we go through ``FsspecStore.from_url`` so the scheme is split
    off into the filesystem and ``store.path`` is scheme-less — passing a
    scheme-qualified path to ``FsspecStore(...)`` breaks member listing.
    ``use_listings_cache=False`` keeps listings fresh/consistent.
    """
    if path.startswith("gs://"):
        store = zarr.storage.FsspecStore.from_url(
            path,
            storage_options={"asynchronous": True, "use_listings_cache": False},
        )
        return zarr.open_group(store, mode="r")
    return zarr.open_group(zarr.storage.LocalStore(os.path.abspath(path)), mode="r")


def _ome(attrs: Dict[str, Any]) -> Dict[str, Any]:
    """Return the OME metadata block, whether nested under ``ome`` (Zarr v3)
    or stored at the top level (Zarr v2)."""
    if isinstance(attrs.get("ome"), dict):
        return attrs["ome"]
    return attrs


def _numeric_children(group: zarr.Group) -> List[str]:
    """Names of a group's children that are integer-indexed (fields / levels)."""
    out = []
    for name in group.keys():
        if str(name).isdigit():
            out.append(str(name))
    return sorted(out, key=int)


# ---------------------------------------------------------------------------
# Description
# ---------------------------------------------------------------------------

def _describe_field(field_group: zarr.Group) -> Dict[str, Any]:
    """Shape / dtype / pyramid info for one field, read from its arrays."""
    field_attrs = dict(field_group.attrs)
    field_ome = _ome(field_attrs)

    # Pyramid levels (multiscale arrays), lowest index = full resolution.
    levels: List[Dict[str, Any]] = []
    for level_name in _numeric_children(field_group):
        arr = field_group[level_name]
        levels.append(
            {
                "level": int(level_name),
                "shape": list(arr.shape),
                "chunks": list(arr.chunks),
                "dtype": str(arr.dtype),
            }
        )

    # Axes + physical scale from the multiscales metadata.
    axes: List[str] = []
    axis_units: Dict[str, Optional[str]] = {}
    scale: Optional[List[float]] = None
    multiscales = field_ome.get("multiscales")
    if isinstance(multiscales, list) and multiscales:
        ms = multiscales[0]
        for ax in ms.get("axes", []):
            nm = ax.get("name")
            axes.append(nm)
            axis_units[nm] = ax.get("unit")
        datasets = ms.get("datasets") or []
        if datasets:
            for tf in datasets[0].get("coordinateTransformations", []):
                if tf.get("type") == "scale":
                    scale = list(tf.get("scale", []))
                    break

    # Channel names from omero metadata.  zarr_rois writes omero to the
    # top-level field attrs; other writers may nest it under "ome".
    channels: List[str] = []
    omero = field_attrs.get("omero")
    if not isinstance(omero, dict):
        omero = field_ome.get("omero")
    if isinstance(omero, dict):
        for ch in omero.get("channels", []):
            channels.append(ch.get("label") or ch.get("name") or "")

    return {
        "num_levels": len(levels),
        "levels": levels,
        "axes": axes,
        "axis_units": axis_units,
        "scale": scale,
        "channels": channels,
        "ylm_roi": field_attrs.get("ylm_roi"),
    }


def describe(path: str, *, scan_wells: bool = True) -> Dict[str, Any]:
    """Build a structured description of the plate at *path*."""
    root = _open_root(path)
    root_ome = _ome(dict(root.attrs))
    plate = root_ome.get("plate")
    if not isinstance(plate, dict):
        raise ValueError(
            f"No OME 'plate' metadata found at {path!r}; is this an HCS plate?"
        )

    rows = [r.get("name") for r in plate.get("rows", [])]
    columns = [c.get("name") for c in plate.get("columns", [])]
    wells = plate.get("wells", [])

    summary: Dict[str, Any] = {
        "path": path,
        "plate": {
            "name": plate.get("name"),
            "num_rows": len(rows),
            "num_columns": len(columns),
            "rows": rows,
            "columns": columns,
            "num_wells_defined": len(wells),
            "field_count": plate.get("field_count"),
            "acquisitions": plate.get("acquisitions"),
        },
    }

    sample_field: Optional[Dict[str, Any]] = None
    sample_field_path: Optional[str] = None

    if scan_wells:
        fields_per_well: Dict[str, int] = {}
        populated = 0
        total_fields = 0
        for w in wells:
            wpath = w.get("path")
            if not wpath:
                continue
            try:
                wg = root[wpath]
            except KeyError:
                fields_per_well[wpath] = 0
                continue
            field_names = _numeric_children(wg)
            n = len(field_names)
            fields_per_well[wpath] = n
            total_fields += n
            if n:
                populated += 1
            if sample_field is None and field_names:
                sample_field_path = f"{wpath}/{field_names[0]}"
                sample_field = _describe_field(wg[field_names[0]])

        counts = [n for n in fields_per_well.values()]
        nonzero = [n for n in counts if n]
        summary["fields"] = {
            "num_wells_populated": populated,
            "total_fields": total_fields,
            "min_per_populated_well": min(nonzero) if nonzero else 0,
            "max_per_well": max(counts) if counts else 0,
            "mean_per_populated_well": (
                round(sum(nonzero) / len(nonzero), 2) if nonzero else 0
            ),
            "per_well": fields_per_well,
        }
    else:
        # Quick mode: sample the first defined well that we can open.
        for w in wells:
            wpath = w.get("path")
            if not wpath:
                continue
            try:
                wg = root[wpath]
            except KeyError:
                continue
            field_names = _numeric_children(wg)
            if field_names:
                sample_field_path = f"{wpath}/{field_names[0]}"
                sample_field = _describe_field(wg[field_names[0]])
                break

    if sample_field is not None:
        summary["image"] = {"sample_field": sample_field_path, **sample_field}
    else:
        summary["image"] = None

    return summary


# ---------------------------------------------------------------------------
# Pretty printing
# ---------------------------------------------------------------------------

def _fmt_row(label: str, value: Any) -> str:
    return f"  {label:<24} {value}"


def print_human(summary: Dict[str, Any]) -> None:
    p = summary["plate"]
    print(f"OME-Zarr HCS plate: {summary['path']}")
    print("-" * 72)
    print("Plate")
    print(_fmt_row("name", p.get("name")))
    print(_fmt_row("grid", f"{p['num_rows']} rows x {p['num_columns']} cols "
                           f"({p['num_rows'] * p['num_columns']} possible wells)"))
    print(_fmt_row("rows", ", ".join(map(str, p["rows"])) or "-"))
    print(_fmt_row("columns", ", ".join(map(str, p["columns"])) or "-"))
    print(_fmt_row("wells defined", p["num_wells_defined"]))
    print(_fmt_row("plate field_count", p.get("field_count")))

    fields = summary.get("fields")
    if fields:
        print("\nFields (per well)")
        print(_fmt_row("wells populated", fields["num_wells_populated"]))
        print(_fmt_row("total fields", fields["total_fields"]))
        print(_fmt_row("fields/well (min..max)",
                       f"{fields['min_per_populated_well']}..{fields['max_per_well']}"))
        print(_fmt_row("fields/well (mean)", fields["mean_per_populated_well"]))
    else:
        print("\nFields: (per-well scan skipped; --quick)")

    img = summary.get("image")
    if img:
        print(f"\nImage arrays (sample: {img['sample_field']})")
        axes = img.get("axes") or []
        print(_fmt_row("axes", "".join(a.upper() for a in axes) or "-"))
        for lvl in img.get("levels", []):
            shape = "x".join(map(str, lvl["shape"]))
            chunks = "x".join(map(str, lvl["chunks"]))
            print(_fmt_row(
                f"level {lvl['level']}",
                f"shape={shape} dtype={lvl['dtype']} chunks={chunks}",
            ))
        if img.get("scale"):
            pairs = ", ".join(
                f"{a}={s:g}{img['axis_units'].get(a) or ''}"
                for a, s in zip(axes, img["scale"])
            )
            print(_fmt_row("scale (per axis)", pairs))
        if img.get("channels"):
            print(_fmt_row("channels", ", ".join(img["channels"])))
        roi = img.get("ylm_roi")
        if isinstance(roi, dict):
            print(_fmt_row("roi patch_size", roi.get("patch_size")))
            print(_fmt_row("roi source", roi.get("source")))
    else:
        print("\nImage arrays: (no populated field found)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Describe an OME-Zarr HCS plate (local path or gs:// URI).",
    )
    parser.add_argument("path", help="Path/URI to the .zarr plate root.")
    parser.add_argument("--json", action="store_true",
                        help="Emit structured JSON instead of a text summary.")
    parser.add_argument("--quick", action="store_true",
                        help="Skip the per-well field scan (plate metadata only).")
    parser.add_argument("--indent", type=int, default=2,
                        help="JSON indent (default: 2).")
    args = parser.parse_args(argv)

    try:
        summary = describe(args.path, scan_wells=not args.quick)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(summary, indent=args.indent, default=str))
    else:
        print_human(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
