"""Where a run goes: restart records, ParaView files, a summary and a log (see docs/how_to/restart_and_output.md).

``solve(problem, solver, output=Output("out", every=20))`` runs in compiled chunks of 20 steps. An accepted chunk
writes the record ``{name}_{step:06d}.npz`` (the state, exactly) and the ParaView file ``{name}_{step:06d}.vtr``
(``.vts`` on a polar grid), gathered in ``{name}.pvd``; the first rejected chunk stops the run and writes only
``{name}_{step:06d}_rejected.npz``, which imports but does not resume. ``{name}_summary.json`` holds ``accepted``,
the rejection and the finite flag, last and largest of each diagnostic, folded chunk by chunk so that it does not
grow with the run; the log (to stderr and ``{name}.log``) states the run and, per chunk, the values it measured,
which ``{name}.jsonl`` holds as a JSON line (a steady solve: one line, its drive, flux and residual). A record
resumes the run that wrote it bit for bit, because a step boundary is the whole state; ``Start(path=,
mode="import")`` takes only its fields.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import sys
import time as _time
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .fields import Table
from .grid import FACE, Field, Grid
from .ops import cell_average

__all__ = ["Output", "Start", "read_record", "write_record", "write_vtk"]


@dataclass(frozen=True)
class Output:
    """Where a run is written: ``dir`` and the file ``name`` (default the case's, else ``run``); ``every`` steps per chunk (0: one chunk).

    ``fields`` names the arrays drawn in ParaView (None: every field the run has); ``paraview``, ``restart``,
    ``summary`` and ``log`` switch the four kinds of file.
    """

    dir: str = "out"
    name: str = ""
    every: int = 0
    fields: tuple[str, ...] | None = None
    paraview: bool = True
    restart: bool = True
    summary: bool = True
    log: bool = True

    def __post_init__(self):
        if self.every < 0:
            raise ValueError("every is a number of steps, or 0 for one chunk")


@dataclass(frozen=True)
class Start:
    """Where an unsteady run starts: ``state`` ``"rest"`` or the ``"steady"`` flow, or the record at ``path``.

    ``mode`` ``"resume"`` continues the run that wrote the record (it refuses another problem or solver),
    ``"import"`` takes the state of any record of the same fields.
    """

    state: str = "rest"
    path: str | None = None
    mode: str = "resume"

    def __post_init__(self):
        if self.state not in ("rest", "steady") or self.mode not in ("resume", "import"):
            raise ValueError('state is "rest" or "steady" and mode "resume" or "import"')


# Restart records.

_SCHEMA, _VERSION = "hartmax.record", 1
_SCHEMAS = (_SCHEMA, "lmhdx.record")  # records written under the former name are read


def digest(*objects) -> str:
    """A hash of problems and solvers: arrays by their bytes, functions by their code and closure, a ``Table``
    by the bytes of its file, classes by their fields."""
    hasher = hashlib.sha256()

    def feed(item):
        if isinstance(item, Table):
            hasher.update(b"table" + Path(item.path).read_bytes())
        if callable(item) and hasattr(item, "__code__"):
            code = item.__code__
            hasher.update(f"{item.__module__}:{item.__qualname__}".encode() + code.co_code)
            hasher.update(repr((code.co_consts, code.co_names)).encode())
            feed([cell.cell_contents for cell in item.__closure__ or ()] + list(item.__defaults__ or ()))
            return
        if dataclasses.is_dataclass(item) and not isinstance(item, type):
            hasher.update(type(item).__name__.encode())
            item = [getattr(item, f.name) for f in dataclasses.fields(item)]
        if isinstance(item, dict):
            item = sorted(item.items())
        if isinstance(item, (list, tuple)):
            hasher.update(b"[")
            for part in item:
                feed(part)
        elif item is None or callable(item):
            hasher.update(f"{getattr(item, '__module__', '')}:{getattr(item, '__qualname__', item)}".encode())
        else:
            array = np.asarray(item)
            hasher.update(f"{array.shape}{array.dtype}".encode() + array.tobytes())

    feed(objects)
    return hasher.hexdigest()


def write_record(path: str | Path, state, identity: str, step: int, **notes) -> Path:
    """Write the leaves of ``state`` exactly, with the ``identity`` of its run, its ``step`` and ``notes`` (JSON)."""
    path = Path(path).with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    leaves = {f"leaf{i}": np.asarray(leaf) for i, leaf in enumerate(jax.tree.leaves(state))}
    meta = {"schema": _SCHEMA, "version": _VERSION, "identity": identity, "step": step}
    np.savez(path, notes=json.dumps(notes, sort_keys=True), **meta, **leaves)
    return path


def read_record(path: str | Path, template, identity: str | None = None):
    """Return ``(state, step)`` of a record, shaped like ``template``; refuse a record that does not fit.

    Every leaf must be finite and have the template's shape and dtype. Given ``identity`` the load is a resume
    and the record must come from that problem and solver; without, it is an import.
    """
    with np.load(path, allow_pickle=False) as record:
        arrays = {name: np.asarray(record[name]) for name in record.files}
    leaves, tree = jax.tree.flatten(template)
    try:
        ok = str(arrays["schema"]) in _SCHEMAS and int(arrays["version"]) == _VERSION
        stored = [arrays[f"leaf{i}"] for i in range(len(leaves))]
        step = int(arrays["step"])
    except (KeyError, TypeError, ValueError):
        ok = False
    if not ok or len(arrays) != len(leaves) + 5:
        raise ValueError(
            f"{path} is not a {_SCHEMA} record of version {_VERSION} for this state (one written before the state gained a leaf, as a flow-rate run's drive, is refused: import its velocity as `start`)"
        )
    if identity is not None and str(arrays["identity"]) != identity:
        raise ValueError(f"{path} was written for another problem or solver (import it with mode='import')")
    for i, (found, wanted) in enumerate(zip(stored, leaves)):
        wanted = np.asarray(wanted)
        if found.shape != wanted.shape or found.dtype != wanted.dtype:
            raise ValueError(
                f"{path}: leaf {i} is {found.dtype}{found.shape}, not {wanted.dtype}{wanted.shape}"
            )
        if not np.all(np.isfinite(found)):
            raise ValueError(f"{path}: leaf {i} is not finite")
    return jax.tree.unflatten(tree, [jnp.asarray(a) for a in stored]), step


# ParaView files.


def _text(array) -> str:
    return " ".join(f"{float(value):.12e}" for value in np.ravel(array))


def write_vtk(path: str | Path, grid, **cells) -> Path:
    """Write named cell arrays as a ParaView file; returns ``path`` with the ``.vtr`` or ``.vts`` suffix.

    ``grid`` is a :class:`~hartmax.grid.Grid` or the three axes' face coordinates. A Cartesian grid is a
    rectilinear grid (any stretching); a polar grid a structured one, with the points at ``(r cos t, r sin t, z)``.
    Each array is ``(nx, ny, nz)`` or has a trailing component axis of three, and is written x fastest.
    """
    faces, polar = (grid.faces, grid.is_polar) if isinstance(grid, Grid) else (grid, False)
    target = Path(path).with_suffix(".vts" if polar else ".vtr")
    target.parent.mkdir(parents=True, exist_ok=True)
    extent = " ".join(f"0 {np.size(axis) - 1}" for axis in faces)

    def entry(name, data, extra=""):
        return f'<DataArray type="Float64" Name="{name}"{extra} format="ascii">{_text(data)}</DataArray>'

    def cell(name, data):
        data = np.asarray(data)
        vector = data.ndim == 4
        return entry(
            name,
            np.transpose(data, (2, 1, 0, 3) if vector else (2, 1, 0)),
            ' NumberOfComponents="3"' if vector else "",
        )

    if polar:
        r, theta, z = np.meshgrid(*faces, indexing="ij")
        points = np.transpose(np.stack([r * np.cos(theta), r * np.sin(theta), z], -1), (2, 1, 0, 3))
        kind, where = (
            "StructuredGrid",
            "<Points>" + entry("Points", points, ' NumberOfComponents="3"') + "</Points>",
        )
    else:
        kind, where = (
            "RectilinearGrid",
            "<Coordinates>" + "".join(entry(n, a) for n, a in zip("XYZ", faces)) + "</Coordinates>",
        )
    target.write_text(
        f'<?xml version="1.0"?>\n<VTKFile type="{kind}" version="0.1" byte_order="LittleEndian">\n'
        f'<{kind} WholeExtent="{extent}">\n<Piece Extent="{extent}">\n<CellData>\n'
        + "\n".join(cell(name, data) for name, data in cells.items())
        + f"\n</CellData>\n{where}\n</Piece>\n</{kind}>\n</VTKFile>\n"
    )
    return target


def write_pvd(entries: list[tuple[float, str]], out_dir: str | Path, name: str = "series") -> Path:
    """Gather ``(time, file)`` frames of one series into ``{name}.pvd``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{name}.pvd"
    datasets = "\n".join(f'<DataSet timestep="{t:.8f}" group="" part="0" file="{f}"/>' for t, f in entries)
    target.write_text(
        '<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n'
        f"<Collection>\n{datasets}\n</Collection>\n</VTKFile>\n"
    )
    return target


def _centred(part) -> np.ndarray:
    """A field, or a 2-D array, as an ``(nx, ny, nz)`` array of cell values."""
    if isinstance(part, Field):
        return np.asarray(
            cell_average(part, part.offset.index(FACE)).data if FACE in part.offset else part.data
        )
    return np.asarray(part)[:, :, None]


def cells_of(fields: dict, names=None) -> dict:
    """The ParaView arrays of a run's ``fields``: a scalar per field, a three-component vector per tuple."""
    cells = {}
    for name, value in fields.items():
        parts = value if isinstance(value, (tuple, list)) else (value,)
        if (names is None or name in names) and all(isinstance(p, Field) or np.ndim(p) == 2 for p in parts):
            arrays = [_centred(p) for p in parts]
            cells[name] = (
                arrays[0] if len(arrays) == 1 else np.stack(arrays + [0 * arrays[0]] * (3 - len(arrays)), -1)
            )
    return cells


def rejection(series: dict, limits: dict, done: int) -> dict | None:
    """Return the first sample of a chunk's ``series`` outside the run's ``limits``, its step and reasons, or None.

    Every sample is checked, so a violation inside a chunk is not hidden by a valid last one; a NaN fails.
    """
    if not series:
        return None
    finite = series["finite"] if "finite" in series else np.all([np.isfinite(v) for v in series.values()], 0)
    checks = {"not finite": ~np.asarray(finite, bool)}
    if "backflow_boundary_valid" in series:
        checks["the flow returns through the outlet"] = ~np.asarray(series["backflow_boundary_valid"], bool)
    for name in ("advective_cfl", "buoyancy_courant"):
        if limits.get(name) is not None and name in series:
            checks[f"{name} over {limits[name]}"] = ~(np.asarray(series[name]) <= limits[name])
    failing = {reason: np.flatnonzero(mask) for reason, mask in checks.items()}
    samples = [int(found[0]) for found in failing.values() if found.size]
    if not samples:
        return None
    sample = min(samples)
    values = {
        n: float(np.asarray(series[n])[sample]) for n in ("advective_cfl", "buoyancy_courant") if n in series
    }
    return {
        "step": done + sample + 1,
        "reasons": [r for r, found in failing.items() if sample in found],
        **values,
    }


def _text_of(value) -> str:
    """A logged value: a flag as true or false, a count as an integer, else six digits."""
    value = np.asarray(value)
    if value.dtype == bool:
        return str(bool(value)).lower()
    return str(int(value)) if np.issubdtype(value.dtype, np.integer) else f"{float(value):.6e}"


class Session:
    """The files of one run: fed an accepted or rejected chunk at a time, closed with the summary.

    ``header`` is the log's description of the run (``hartmax.solver._header``), ``first``
    the step it starts at, ``grid`` the ParaView grid, ``limits`` and ``restart`` what the summary records.
    """

    def __init__(
        self, output: Output, identity, grid, dt, first, steps, header, limits=None, restart=None, time=None
    ):
        output = dataclasses.replace(output, name=output.name or "run")
        self.output, self.identity, self.grid, self.dt, self.first = output, identity, grid, dt, first
        self.limits, self.restart = limits, restart
        self.dir, self.frames, self.extremes, self.rejected = Path(output.dir), [], {}, None
        self.done, self.time, self.handles, self.log = first, first * dt if time is None else time, [], None
        self.steps, self.started = steps, _time.perf_counter()
        self.dir.mkdir(parents=True, exist_ok=True)
        if output.log:
            self.log, mode = True, "a" if first else "w"
            self.handles = [
                open(self.dir / f"{output.name}{suffix}", mode, encoding="utf-8")
                for suffix in (".log", ".jsonl")
            ]
            h, end = header, (first + steps) * dt if time is None else time + steps * dt
            (nx, ny, nz), (lx, ly, lz) = h["cells"], h["domain"]
            self._say(
                "HARTMAX solver",
                f"case={output.name} mode={h['mode']} solver={h['solver']} geometry={h['geometry']} cells=({nx},{ny},{nz})",
                f"domain=({lx:.6e},{ly:.6e},{lz:.6e})"
                + (f" dt={dt:.6e} end={end:.6e} max_steps={first + steps}" if steps else ""),
                f"potential={h['potential']}",
                " ".join(
                    f"{k}={v}" if isinstance(v, str | tuple) else f"{k}={float(v):.6e}"
                    for k, v in h["drive"].items()
                ),
                *([] if restart is None else [f"restart={restart['path']} start={self.time:.6e}"]),
            )

    def _say(self, *lines: str) -> None:
        for stream in (sys.stderr, self.handles[0]):
            print(*lines, sep="\n", file=stream, flush=True)

    def _label(self, step: int) -> Path:
        return self.dir / f"{self.output.name}_{step:06d}"

    def accept(self, state, fields: dict, series: dict, step: int) -> None:
        """Record an accepted chunk that ends at ``step``: its record, its frame and its log lines."""
        o, self.done = self.output, step
        self.time = float(getattr(state, "time", step * self.dt))
        if o.restart:
            write_record(self._label(step), state, self.identity, step)
        if o.paraview:
            self.frames.append(
                (self.time, write_vtk(self._label(step), self.grid, **cells_of(fields, o.fields)).name)
            )
        self.fold(series)
        if self.log and series:
            last = {name: float(np.asarray(v)[-1]) for name, v in series.items()}
            speed = [np.max(np.abs(np.asarray(getattr(p, "data", p)))) for p in fields.get("velocity", ())]
            measured = {"max_u": float(max(speed))} if speed else {}
            ends = {name: np.asarray(v)[-1] for name, v in series.items()}
            done, elapsed = (step - self.first) / self.steps, _time.perf_counter() - self.started
            self._say(
                " ".join(
                    [
                        f"step={step} time={self.time:.6e}",
                        *(f"{n}={_text_of(v)}" for n, v in (measured | ends).items()),
                    ]
                ),
                f"progress={100.0 * step / (self.first + self.steps):.1f}% elapsed={elapsed:.3f}s "
                f"remaining={elapsed * (1.0 / done - 1.0):.3f}s",
            )
            self.handles[1].write(json.dumps({"step": step, "time": self.time, **last}) + "\n")
            self.handles[1].flush()

    def reject(self, state, series: dict, rejected: dict, step: int) -> None:
        """Stop at a rejected chunk that would end at ``step``: keep its state as ``{name}_{step:06d}_rejected.npz``."""
        self.rejected = rejected
        self.time = float(getattr(state, "time", self.time))
        if self.output.restart and state is not None:
            write_record(f"{self._label(step)}_rejected", state, "", step, rejected=rejected)
        self.fold(series)
        if self.log:
            self._say(f"rejected at step {rejected['step']}: {'; '.join(rejected['reasons'])}")

    def fold(self, series: dict) -> None:
        """Fold a chunk's ``series`` into the summary's last, largest magnitude and finite flag.

        Only floats are kept, so the summary's memory does not grow with the step count. A NaN, once seen, stays,
        as a maximum over the whole history would give.
        """
        for name, values in series.items():
            values = np.asarray(values)
            if not values.size:
                continue
            seen = self.extremes.get(name, {"largest": -math.inf, "finite": True})
            self.extremes[name] = {
                "last": float(values[-1]),
                "largest": float(np.maximum(seen["largest"], np.max(np.abs(values)))),
                "finite": seen["finite"] and bool(np.all(np.isfinite(values))),
            }

    def abort(self) -> None:
        """Close the log of a run that raised something else."""
        for handle in self.handles:
            handle.close()

    def close(self, **info) -> dict:
        """Write the pvd and ``{name}_summary.json`` and close the log; return the summary."""
        o = self.output
        if self.frames:
            write_pvd(
                self.frames, self.dir, name=o.name if self.first == 0 else f"{o.name}_from_{self.first:06d}"
            )
        summary = {
            "case": o.name,
            "accepted": self.rejected is None,
            "rejected": self.rejected,
            "steps": self.done - self.first,
            "time": self.time,
            "limits": self.limits,
            "restart": self.restart,
            "finite": all(e["finite"] for e in self.extremes.values()),
            "last": {n: e["last"] for n, e in self.extremes.items()},
            "largest": {n: e["largest"] for n, e in self.extremes.items()},
        }
        summary |= info
        if o.summary:
            (self.dir / f"{o.name}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        if self.log:
            measured = {n: info[n] for n in ("pressure_gradient", "flow_rate", "residual") if n in info}
            found = [f"{n}={v:.6e}" for n, v in measured.items()]
            if not self.steps:  # a steady solve: its one line
                self.handles[1].write(json.dumps({"step": self.done, **measured}) + "\n")
            elapsed = _time.perf_counter() - self.started
            self._say(
                " ".join(
                    [
                        f"completed case={o.name}",
                        *([f"time={self.time:.6e}"] if self.steps else []),
                        *found,
                        f"elapsed={elapsed:.3f}s",
                    ]
                )
            )
            self.abort()
        return summary
