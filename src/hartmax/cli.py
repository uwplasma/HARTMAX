"""The ``hartmax`` command: run a schema 3 TOML file, or convert an older one (docs/reference/cli.md)."""

from __future__ import annotations

import json
import sys

from . import _report_placement
from ._programs import _default_device
from .config import _run_case, load, upgrade
from .problem import Q2D

_USAGE = "usage: hartmax CASE.toml [table.key=value ...]\n       hartmax upgrade OLD.toml > CASE.toml"


def main(argv: list[str] | None = None) -> int:
    """Run ``hartmax``; the exit status is 0, or 2 when a run was rejected."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) == 2 and argv[0] == "upgrade":
        print(upgrade(argv[1]), end="")
        return 0
    if argv[:1] in (["-h"], ["--help"]):
        print(_USAGE)
        return 0
    if not argv or not argv[0].endswith(".toml"):
        print(_USAGE, file=sys.stderr)
        return 2
    case = load(*argv)
    if not isinstance(case.problem, Q2D):
        _report_placement("3d", "single-device solve", (_default_device(),))
    print(json.dumps(summary := _run_case(case), indent=2))
    if summary.get("accepted") is False:
        rejected = summary["rejected"]
        print(f"rejected at step {rejected['step']}: {', '.join(rejected['reasons'])}", file=sys.stderr)
        return 2
    return 0
