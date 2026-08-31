"""Small terminal helpers for the interactive demo prompts.

Draws an eye-catching ``#`` box around a message, optionally bold/colored on
terminals that support it. Color is suppressed when the target stream is not a
TTY, when ``NO_COLOR`` is set, or when ``TERM=dumb`` (so piped/CI output stays
clean).
"""

from __future__ import annotations

import os
import sys
import textwrap

# SGR color codes (foreground).
CYAN = "36"
GREEN = "32"
YELLOW = "33"

DEFAULT_WIDTH = 72


def supports_color(stream=None) -> bool:
    stream = stream if stream is not None else sys.stdout
    try:
        isatty = stream.isatty()
    except Exception:  # noqa: BLE001 — some streams lack isatty
        isatty = False
    return (
        isatty
        and os.environ.get("NO_COLOR") is None
        and os.environ.get("TERM", "") != "dumb"
    )


def colorize(text, color=CYAN, stream=None) -> str:
    """Wrap ``text`` in bold + color SGR codes when the stream supports it."""
    if color and supports_color(stream):
        return f"\033[1;{color}m{text}\033[0m"
    return text


def wrap(text, width=DEFAULT_WIDTH, indent="  ") -> str:
    """Word-wrap ``text`` to ``width``, indenting every line (blank-line aware)."""
    out = []
    for para in str(text).split("\n"):
        if para.strip():
            out.append(textwrap.fill(para, width=width,
                                     initial_indent=indent, subsequent_indent=indent))
        else:
            out.append("")
    return "\n".join(out)


def table(headers, rows, indent="  ") -> str:
    """Return a simple left-aligned text table with a header underline."""
    str_rows = [[str(c) for c in r] for r in rows]
    cols = list(zip(*([list(map(str, headers))] + str_rows))) if str_rows \
        else [[str(h)] for h in headers]
    widths = [max(len(c) for c in col) for col in cols]

    def _fmt(cells):
        return indent + "  ".join(str(c).ljust(w) for c, w in zip(cells, widths))

    sep = indent + "  ".join("-" * w for w in widths)
    return "\n".join([_fmt(headers), sep] + [_fmt(r) for r in str_rows])


def boxed(message, color=CYAN, width=DEFAULT_WIDTH, stream=None) -> str:
    """Return ``message`` wrapped in a ``#`` box, bold+colored when supported."""
    inner = width - 4
    lines = []
    for para in str(message).split("\n"):
        wrapped = textwrap.wrap(para, inner)
        lines.extend(wrapped if wrapped else [""])
    hr = "#" * width
    body = [hr] + [f"# {ln.ljust(inner)} #" for ln in lines] + [hr]
    return colorize("\n".join(body), color, stream)
