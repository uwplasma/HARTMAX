"""One verb, ``solve(problem, solver=None, output=None, start=None)``, over the kernels that exist.

:func:`solve` reads a :class:`hartmax.problem.Problem` (or :class:`~hartmax.problem.Q2D`) and calls
the kernel it describes, so a concrete problem gives that kernel's result bit for bit.
``method`` maps to the kernels as follows: ``stokes`` is :func:`hartmax.steady.solve_compiled`
(:func:`hartmax.axial.solve_open_duct` on an :class:`~hartmax.problem.Open` axis,
:func:`hartmax.pipe.solve_pipe` on a polar grid), ``newton`` the same with advection on, ``march`` the
open duct with advection on solved by the RK3 march instead of Newton (:func:`hartmax.axial.solve_open_duct`), ``euler`` the
projection step (:func:`hartmax.core3d.advance`, or :func:`hartmax.thermal.advance_thermal` with
``Problem.thermal``), ``rk3`` the same step with the three-stage IMEX scheme (:data:`hartmax.core3d.RK3`, a
mechanical run) and ``ifrk4`` :func:`hartmax.q2d.solve_q2d`. ``auto`` takes ``euler`` if ``steps``
is given, else ``stokes`` or ``newton``, which on an open duct is ``march`` where :func:`hartmax.axial.method_for`
says it is faster; ``implicit`` is reserved and raises.

An unsteady run is a loop of compiled chunks (``Output.every`` steps each; one chunk without an
:class:`~hartmax.output.Output`), so a run in chunks, or restarted from a record, is the run in one, bit for bit.

:func:`jax.grad` through the leaves of a problem runs the implicit derivative of the steady solve.
Host factorizations use concrete geometry. A periodic Stokes duct also accepts traced conducting
wall parameters. For unheated, fixed-step Euler or RK3 runs from rest, build the problem inside
the objective to trace fluid properties as scalar arguments. See :func:`solve` for restrictions.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import os
import types
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import solvax

from . import _pin_matmul_precision, configure
from ._programs import host_values, x64
from .axial import CONVERGED, STAGNATED, UNSTEADY, _lift, method_for, solve_open_duct
from .axial import pressure_drop as _pressure_drop
from .core3d import (
    EULER,
    RK3,
    ChannelProblem,
    _flux,
    advance,
    face_currents,
    plane_averages,
    turbulence_statistics,
    zero_velocity,
)
from .fields import Uniform, abstract, is_traced, primal
from .grid import CENTER, Field
from .ops import cell_average
from .output import Output, Session, Start, digest, read_record, rejection
from .pipe import PipeProblem, solve_pipe
from .pipe import flow_rate as _pipe_flow_rate
from .problem import Q2D, Open, Problem, Wall, _thin, channel_kernel, hold_walls, thermal_kernel
from .q2d import Q2DProblem, _setup, evolve_q2d, solve_q2d
from .steady import _MAX_STEPS, solve_compiled, solve_steady_state, with_inflow
from .thermal import ThermalProblem

__all__ = ["Case", "NumericalFailure", "Solution", "Solver", "ensemble", "solve"]


class NumericalFailure(RuntimeError):
    """Raised when a solver produces nonfinite numerical state or a run is rejected.

    A rejected run that wrote files carries its ``summary``.
    """

    summary = None


_RESERVED = {"implicit"}
_STATUS = {CONVERGED: "CONVERGED", STAGNATED: "STAGNATED", UNSTEADY: "UNSTEADY"}
_TIMED = set("method dt steps precision dtype checkpoint history magnetic_damping statistics".split())
_HEATED = _TIMED | {"advective_cfl_limit", "buoyancy_courant_limit", "divergence_tolerance"}
#: The Solver options each kind of run reads (docs/getting_started/problem.md); solve refuses any other set.
_READS = {
    # a periodic or open duct under stokes, newton or march
    "steady": set("method dt tol precision dtype".split()),
    "projection": _TIMED | {"cfl"},
    "heated euler": _HEATED,
    "heated rk3": _HEATED | {"cfl"},
    "ThermalProblem": _HEATED - {"precision", "magnetic_damping"},  # its flow is built already
    "Q2D": set("method dt steps dtype history".split()),
    "pipe": set("method tol dtype".split()),  # a polar duct, solved in the Stokes limit
}
_METHODS = ("auto", "stokes", "newton", "march", "euler", "rk3", "ifrk4")


def _converged(found):
    """``found``, an open-duct solve; one that ended short of a root raises where its status is concrete."""
    if not abstract(found.status) and int(found.status) != CONVERGED:
        raise NumericalFailure(
            f"the open-duct solve ended {_STATUS[int(found.status)]} at residual "
            f"{primal(found.residual_norm, 'the residual'):.3g} of "
            f"{primal(found.initial_residual_norm, 'the residual'):.3g}; "
            "hartmax.axial.solve_open_duct returns that state"
        )
    return found


@dataclass(frozen=True)
class Solver:
    """How a problem is solved.

    ``dt`` and ``steps`` are the time step and count of an unsteady run (a steady solve takes ``dt``
    only as the pseudo-step of its preconditioner). ``tol`` is the relative residual of the steady
    solve (default 1e-9 in float64 and 1e-5 in float32; the pipe's 1e-11 in float64); ``Solution.residual`` is the absolute
    norm, so it is compared with ``tol`` times the drive, not with ``tol`` (a duct accepts 10 ``tol``, a pipe 1e5
    ``tol`` of the drive's largest cell, at every drive size). A solve that misses ``tol`` raises. ``history`` is the stride of the diagnostics
    a run in time returns (default every step; a heated run checks every step against the limits) or of the Q2D frames
    (default none). ``precision`` is
    ``"state"`` or ``"mixed"``, ``dtype`` ``"float64"`` or ``"float32"``; :func:`solve` applies it, so a float32 run
    needs ``Solver(dtype="float32")`` and ``hartmax.configure(dtype="float32")`` alone does not give one. A heated run is rejected, at its
    start or at the first step past them, when its advective Courant number exceeds ``advective_cfl_limit``
    (default the transport scheme's own) or its buoyancy Courant number ``buoyancy_courant_limit`` (default
    none), or when the start's divergence exceeds ``divergence_tolerance``. ``cfl`` makes ``dt`` the largest
    step of a mechanical run and holds each step at that fraction of the scheme's central-transport limit
    (:func:`hartmax.core3d.advance`); its ``dt`` is an argument of the compiled run, so a new one does not compile.
    ``statistics`` integrates the plane averages of a mechanical run inside its scan, through every chunk; the
    solution's ``statistics`` are then their means and covariances (:func:`hartmax.core3d.turbulence_statistics`).
    The sums start at the run's first step and are plain sums in the state's dtype: use float64 for variances far
    below their mean squared, and note a record written without them cannot be resumed with them. A heated run with
    solid walls refuses them.
    Only an unsteady projection run takes ``cfl``, a heated one under ``rk3`` (its Euler step refuses it), and it is
    held at the smaller of ``cfl`` times the RK3 limit and the heat transport's ``advective_cfl_limit``. Under ``cfl`` the
    log's ``end`` is the latest the run can reach, ``start + steps * dt``. ``magnetic_damping`` is an ``euler`` or
    ``rk3`` run's Lorentz force (:class:`hartmax.core3d.ChannelProblem`): ``"implicit"`` slows a balanced transient
    by ``1 + dt sigma B^2/rho``; ``"explicit"`` is time-accurate, that product under 2 at ``dt``, so a mechanical
    run under ``cfl`` compiles again for a new ``dt``. Viscosity is implicit in either case.

    Each kind of run reads only some options (``_READS``, tabled in ``docs/getting_started/problem.md``); :func:`solve`
    refuses any other set away from its default, so no option is silently ignored.
    """

    method: str = "auto"
    dt: float | None = None
    steps: int | None = None
    tol: float | None = None
    precision: str = "state"
    dtype: str = "float64"
    checkpoint: bool = True
    history: int | None = None
    advective_cfl_limit: float | None = None
    buoyancy_courant_limit: float | None = None
    divergence_tolerance: float = 1.0e-10
    magnetic_damping: str = "implicit"
    cfl: float | None = None
    statistics: bool = False

    def resolve(self, problem) -> str:
        """Return the concrete method for ``problem``, refusing what the kernels cannot do."""
        if self.method in _RESERVED:
            raise NotImplementedError(f"method {self.method!r} is not implemented")
        if self.method not in _METHODS:
            raise ValueError(f"method must be one of {list(_METHODS)}, got {self.method!r}")
        q2d, method = isinstance(problem, Q2D), self.method
        steady = None if q2d else "stokes" if problem.advection == "off" else "newton"
        opened = steady == "newton" and hasattr(problem, "ends") and isinstance(problem.ends(0), Open)
        if method == "auto":
            method = "ifrk4" if q2d else "euler" if self.steps is not None else steady
            if method == "newton" and opened:
                method = method_for(channel_kernel(problem, self.dt or 1.0, self.precision)[0])
        allowed = ("ifrk4",) if q2d else ("euler", "rk3", steady, *(("march",) if opened else ()))
        if method not in allowed:
            raise ValueError(f"method {method!r} does not fit this problem; use one of {allowed}")
        if method in ("euler", "rk3", "ifrk4") and (self.dt is None or self.steps is None):
            raise ValueError(f"method {method!r} needs dt and steps")
        if self.steps is not None and not (self.steps >= 1 and int(self.steps) == self.steps):
            raise ValueError(f"steps is a whole number of time steps, at least 1, got {self.steps!r}")
        return method


class Case(NamedTuple):
    """A problem with its solver, start and output, as :func:`hartmax.config.load` reads them from a TOML file."""

    problem: object
    solver: Solver | None = None
    start: object = None
    name: str = ""
    output: Output | None = None


class Solution(NamedTuple):
    """Each entry of ``fields`` is also an attribute. Velocity components are staggered.
    Transient ``pressure`` is the last projection pressure. With time-dependent forcing its error
    relative to final-time pressure can be first order in the time step even for RK3. Runs may also
    supply ``potential``, ``currents``, ``temperature`` and ``vorticity``. A run in time returns the
    ``potential`` and ``currents`` of the velocity it returns. The ``pressure_gradient`` is the
    drive of a periodic duct or a pipe (the body force, or the one that meets ``flow_rate``), ``flow_rate``
    the volumetric flux (through the first x face of a duct, through the section of a pipe, whose
    mean axial velocity is this over the area pi), ``residual`` the kernel's residual norm, ``status`` an open duct's
    :data:`hartmax.axial.CONVERGED` (one that ends ``STAGNATED`` or ``UNSTEADY`` raises :class:`NumericalFailure`, or
    under :func:`jax.jit`, where the status has no value, has NaN fields; :func:`hartmax.axial.solve_open_duct` returns
    that state with its status) and ``summary`` what an
    :class:`~hartmax.output.Output` wrote to ``summary.json`` (None without one).
    """

    fields: dict
    pressure_gradient: object = None
    flow_rate: object = None
    residual: object = None
    iterations: object = None
    history: object = None
    summary: object = None
    status: object = None

    def __getattr__(self, name):
        try:
            return self.fields[name]
        except KeyError:
            raise AttributeError(name) from None

    def pressure_drop(self, start: float, end: float):
        """The pressure drop between two stations of an open duct."""
        return _pressure_drop(self.pressure, start, end)


@functools.lru_cache(maxsize=16)
def _program(kernel, tolerance: float):
    """One compiled steady solve whose forcing, field scale and wall numbers are arguments, so each can be differentiated.

    The kernel holds the wall pattern only, so a new conductance or thickness reuses the program.
    """

    def run(forcing, scale, walls):
        found = solve_steady_state(
            kernel, forcing=forcing, field_scale=scale, walls=walls, tolerance=tolerance, max_steps=_MAX_STEPS
        )
        return found.velocity, found.pressure, found.potential, found.residual_norm

    return jax.jit(run)


def _tolerance(solver: Solver) -> float:
    """``Solver.tol``, or the residual the working precision can reach."""
    return (
        solver.tol if solver.tol is not None else 1.0e-9 if jnp.result_type(float) == jnp.float64 else 1.0e-5
    )


def _steady(problem: Problem, solver: Solver, method: str) -> Solution:
    # Only the Stokes solve of a periodic duct differentiates wall numbers: they ride as arguments.
    carried = problem.advection == "off" and not any(isinstance(entry, Open) for entry in problem.bc)
    kernel, forcing, scale, factor, walls = channel_kernel(
        problem, 1.0 if solver.dt is None else solver.dt, solver.precision, carried=carried
    )
    held, walls = (None, walls) if carried else (walls, None)
    rate = problem.flow_rate
    if kernel.open_axis is not None:
        if any(primal(f, "the forcing") for f in problem.forcing):
            raise ValueError("an open duct is driven by its flow_rate, not a forcing")
        found = _converged(
            solve_open_duct(kernel, field_scale=scale, tolerance=_tolerance(solver), method=method)
        )
        fields = {"velocity": found.velocity, "pressure": found.pressure, "potential": found.potential}
        fields["currents"], residual = found.currents, found.residual_norm
        # Under a trace the status is abstract: a march or Newton that did not converge gives NaN fields instead.
        fields = jax.tree.map(lambda f: f * jnp.where(found.status == CONVERGED, 1.0, jnp.nan), fields)
        if is_traced(factor):
            fields, residual = jax.tree.map(lambda f: f * factor, fields), abs(factor) * residual
        found = Solution(
            fields, None, _flux(fields["velocity"][0]), residual, found.iterations, status=found.status
        )
        return hold_walls(found, held)
    unit = rate is not None
    if unit and problem.advection != "off":
        raise NotImplementedError(
            "a flow rate sets the drive of a Stokes duct; constant-flux control is not implemented"
        )
    if forcing is not None or is_traced(scale) or solver.tol is not None or walls is not None:
        tolerance = _tolerance(solver)
        velocity, pressure, potential, residual = _program(kernel, tolerance)(
            kernel.forcing if forcing is None else tuple(forcing), scale, walls
        )
    else:
        found = solve_compiled(kernel)
        velocity, pressure, potential, residual = (
            found.velocity,
            found.pressure,
            found.potential,
            found.residual_norm,
        )
    # The compiled solve marks a miss with NaN, the only signal a trace can carry; outside a trace it is an error.
    if not is_traced(velocity, residual) and not all(np.isfinite(np.asarray(v.data)).all() for v in velocity):
        raise RuntimeError(f"the steady solve did not converge (residual {float(residual):.1e})")
    drive = kernel.forcing[0] if forcing is None else forcing[0]
    if unit:
        drive = rate / _flux(velocity[0])
        velocity, pressure, potential = (
            jax.tree.map(lambda f: f * drive, part) for part in (velocity, pressure, potential)
        )
        residual = abs(drive) * residual
    fields = {"velocity": velocity, "pressure": pressure, "potential": potential}
    return hold_walls(Solution(fields, drive, _flux(velocity[0]), residual), held)


def _pipe(problem: Problem, solver: Solver) -> Solution:
    if (problem.density, problem.viscosity, problem.conductivity) != (1.0, 1.0, 1.0) or problem.thermal:
        raise NotImplementedError("a pipe is solved in unit properties, without heat")
    if not isinstance(problem.B, Uniform) or problem.advection != "off":
        raise NotImplementedError("a pipe takes a Uniform field and the Stokes limit")
    if problem.bc[0] == "periodic" or isinstance(problem.bc[0], Open) or problem.bc[1:] != ("periodic",) * 2:
        raise ValueError(
            "a pipe's bc is (its wall at r = 1, 'periodic', 'periodic'): a closed azimuth, developed along z"
        )
    inner, wall = problem.ends(0)
    if any(w.slip or w.grounded for w in (inner, wall)):
        raise NotImplementedError("a pipe wall is a wall: it takes no free surface or electrode")
    if (inner != Wall() and inner is not wall) or wall.layers:
        raise NotImplementedError("a pipe has one thin wall, the upper end of r (the lower end is the axis)")
    rate, (bx, by, _) = problem.flow_rate, problem.B.direction
    if rate is not None and any(primal(f, "the forcing") for f in problem.forcing):
        raise ValueError("give forcing or flow_rate, not both")
    if abstract(problem.B.strength):
        raise NotImplementedError(
            "a pipe's field strength is set up on the host: close over it under vmap or jit"
        )
    pipe = PipeProblem(
        problem.grid,
        problem.B.strength * float(np.hypot(bx, by)),  # an axial field exerts no force on an axial flow
        _thin(wall, 1.0),
        1.0 if rate is not None else problem.forcing[2],  # a uniform transverse force is the pressure's
        float(np.arctan2(by, bx)),
    )
    tolerance = (
        solver.tol if solver.tol is not None else 1e-11 if jnp.result_type(float) == jnp.float64 else 1e-5
    )
    velocity, potential = solve_pipe(pipe, tolerance=tolerance)
    if rate is not None:  # the flow is linear in its drive
        pipe = dataclasses.replace(pipe, forcing=rate / _pipe_flow_rate(velocity))
        velocity, potential = (f.replace_data(f.data * pipe.forcing) for f in (velocity, potential))
    return Solution(
        {"velocity": (velocity,), "potential": potential}, pipe.forcing, _pipe_flow_rate(velocity)
    )


class _Run(NamedTuple):
    """An unsteady run in chunks: ``advance(state, n)`` takes ``n`` steps and ``fields(state)`` names what to write."""

    state: object
    advance: Callable
    fields: Callable
    grid: object
    header: dict
    limits: dict | None = None
    check: Callable | None = None
    first: int = 0
    stride: int = 1  # of the history returned; every step of a chunk is checked


def _header(problem, method: str) -> dict:
    """The log's description of a run (:class:`hartmax.output.Session`): its kind, grid, potential solve and drive."""
    mode = "steady" if method in ("stokes", "newton", "march") else "transient"
    if isinstance(problem, Q2D):
        shape = (*problem.initial_vorticity.shape, 1)
        return dict(mode=mode, solver=method, geometry="periodic plane", cells=shape, domain=(*problem.length, 0.0),
                    potential="spectral", drive={"field": "none"})  # fmt: skip
    flow = problem.flow if isinstance(problem, ThermalProblem) else problem
    grid, b = flow.grid, getattr(flow, "B", None)
    if isinstance(problem, ThermalProblem):
        potential = "staggered core / PCG through the walls" if problem.has_walls else "staggered core"
        uniform = isinstance(flow.magnetic_field, tuple)
        field = (
            {"field": "uniform", "value": tuple(float(c) for c in flow.magnetic_field)}
            if uniform
            else {"field": "imposed"}
        )
    else:
        potential = "polar / GMRES" if grid.is_polar else "staggered core / fast diagonalization"
        field = (
            {"field": "uniform", "value": tuple(float(b.strength) * d for d in b.direction)}
            if isinstance(b, Uniform) and not is_traced(b.strength)
            else {"field": type(b).__name__.lower()}
        )
    rate = getattr(flow, "flow_rate", None)
    drive = {"flow_rate": rate} if rate is not None else {"forcing": flow.forcing[0]}  # floats once written
    return dict(mode=mode, solver=method, geometry="polar" if grid.is_polar else "cartesian", cells=grid.shape,
                domain=tuple(float(f[-1] - f[0]) for f in grid.faces), potential=potential, drive=field | drive)  # fmt: skip


def _series(history) -> dict:
    """The per-step scalars of a chunk's history: its one-dimensional arrays."""
    items = history._asdict() if hasattr(history, "_asdict") else history
    return {name: np.asarray(v) for name, v in items.items() if np.ndim(v) == 1}


def _drive(run: _Run, problem, solver: Solver, output: Output | None, record: Start | None):
    """Take ``solver.steps`` steps in chunks of ``output.every`` (one chunk without an output).

    Each chunk is checked against the run's limits before it is written; the first one past them stops the run,
    which raises :class:`~hartmax.solver.NumericalFailure` once the rejected state and the summary are written.
    Returns the end state, the history and the summary (None without an output). The history is that of every chunk
    without an output; with one it is the last chunk's, so that the run's memory does not grow with its length (the
    summary and ``{name}.jsonl`` hold the rest).
    """
    resume = record is not None and record.mode == "resume"
    identity = _identity(problem, solver) if output or resume else None
    state, first = run.state, run.first
    if record is not None:
        state, first = read_record(record.path, state, identity if resume else None)
    if run.check is not None:
        run.check(state)
    steps, session = solver.steps, None
    every = (output.every if output else 0) or steps
    if output is not None and (steps % every or (solver.history and every % solver.history)):
        raise ValueError(
            f"steps ({steps}) and the history stride must be multiples of output.every ({every})"
        )
    if output is not None:
        info = None if record is None else {"path": record.path, "mode": record.mode, "step": first}
        start = None if solver.cfl is None else float(state.time)
        session = Session(
            output, identity, run.grid, solver.dt, first, steps, run.header, run.limits, info, start
        )
    histories, rejected = [], None
    try:
        for done in range(first, first + steps, every):
            new, history = run.advance(state, every)
            values = host_values(history)  # a derivative's primal too: its limits are checked
            series = _series(values) if values is not None else {}
            if run.limits and (rejected := rejection(series, run.limits, done)):
                break
            state, done = new, done + every
            history = jax.tree.map(lambda a: a[run.stride - 1 :: run.stride], history)
            histories[:] = [history] if output is not None else [*histories, history]
            if session:
                session.accept(state, run.fields(state), series, done)
    except NumericalFailure as error:  # a chunk the kernel itself refused (Q2D's gates)
        rejected, new, series = {"step": done + every, "reasons": [str(error)]}, None, {}
    except BaseException:
        if session:
            session.abort()
        raise
    summary = None
    if session:
        if rejected:
            session.reject(new, series, rejected, done + every)
        summary = session.close(method=run.header["solver"])
    if rejected:
        failure = NumericalFailure(f"the run was rejected at step {rejected['step']}: {rejected['reasons']}")
        failure.summary = summary
        raise failure
    history = histories[0] if len(histories) == 1 else jax.tree.map(lambda *p: jnp.concatenate(p), *histories)
    return state, history, summary


def _identity(problem, solver: Solver) -> str:
    """What a record must match to resume: the problem without its initial state, and the solver without its length."""
    if isinstance(problem, Q2D):
        problem = dataclasses.replace(problem, initial_vorticity=None)
    elif isinstance(problem, Problem) and problem.thermal is not None:
        problem = problem.replace(thermal=dataclasses.replace(problem.thermal, initial_temperature=0.0))
    return digest(problem, dataclasses.replace(solver, steps=None, history=None))


class _Flow(NamedTuple):
    """What a projection step advances: the staggered velocity, the last pressure that starts its solve, the time."""

    velocity: tuple
    pressure: Field
    potential: Field
    time: jnp.ndarray
    statistics: dict | None = None
    drive: object = None  # along x, under a held flow rate


class _Plane(NamedTuple):
    """What a Q2D chunk advances: the dealiased spectrum (the whole state), and the fields it gives."""

    spectrum: object
    vorticity: object
    velocity_x: object
    velocity_y: object


def _q2d(problem: Q2D, solver: Solver, output, record) -> Solution:
    coefficients = dict(viscosity=problem.viscosity, hartmann_friction=problem.hartmann_friction)
    if is_traced(problem):
        omega, ux, uy = evolve_q2d(
            problem.initial_vorticity,
            forcing=problem.forcing,
            length=problem.length,
            dt=solver.dt,
            steps=solver.steps,
            **coefficients,
        )
        return Solution({"vorticity": omega, "velocity": (ux, uy)})
    plane = Q2DProblem(
        problem.initial_vorticity,
        problem.forcing,
        problem.length,
        dt=solver.dt,
        steps=solver.steps,
        history_stride=solver.history or 0,
        **coefficients,
    )
    omega, last = plane.initial_vorticity, []
    spectrum = _setup(omega, plane.forcing, plane.length, plane.viscosity, plane.hartmann_friction, plane.dt)[
        0
    ]

    def advance_q2d(state, steps):
        result = solve_q2d(dataclasses.replace(plane, steps=steps, spectrum=state.spectrum))
        if not result.converged:
            raise NumericalFailure(f"the Q2D run ended {result.status}")
        last.append(result)  # a later chunk's first frame is where the one before ended
        history = {
            "frames": result.vorticity_history[len(last) > 1 :],
            "residual": jnp.asarray([result.residual]),
        }
        return _Plane(result.spectrum, result.vorticity, result.velocity_x, result.velocity_y), history

    fields = lambda s: {"vorticity": s.vorticity, "velocity": (s.velocity_x, s.velocity_y)}  # noqa: E731
    axes = [np.linspace(0.0, length, n + 1) for n, length in zip(omega.shape, problem.length)]
    zero = jnp.zeros_like(omega)
    run = _Run(
        _Plane(spectrum, omega, zero, zero),
        advance_q2d,
        fields,
        (*axes, np.array([0.0, 1.0])),
        _header(problem, "ifrk4"),
    )
    state, history, summary = _drive(run, problem, solver, output, record)
    return Solution(
        fields(state), residual=max(r.residual for r in last), history=history["frames"], summary=summary
    )


def _material_run(problem, solver, start, output, record, scheme):
    linear = problem.advection == "off" and solver.magnetic_damping == "implicit"
    options = (start, output, record, solver.cfl, problem.flow_rate)
    if not linear or solver.statistics or any(x is not None for x in options):
        raise NotImplementedError("material gradients require fixed-step Stokes flow from rest")
    if problem.bc[0] != "periodic" or not isinstance(problem.B, Uniform) or is_traced(problem.forcing):
        raise NotImplementedError("material gradients require a periodic duct, uniform field and fixed force")
    material = jnp.asarray([problem.density, problem.viscosity, problem.conductivity])
    valid = jnp.all(jnp.isfinite(material) & (material > 0))
    rho, nu, sigma = jnp.where(valid, material, 1.0)
    bc = ["periodic"]
    for entry in problem.bc[1:]:
        wall = Wall() if entry == "wall" else entry
        if not isinstance(wall, Wall) or wall.layers or wall.grounded or wall.slip:
            raise NotImplementedError("material gradients require symmetric no-slip thin walls")
        if wall.conductivity is not None:
            if is_traced(wall) or wall.conductivity <= 0 or wall.thickness is None or wall.thickness <= 0:
                raise ValueError("expected fixed positive wall conductivity and thickness")
            wall = Wall(_thin(wall, 1.0) / sigma, conducting=True)
        bc.append(wall)
    # With unchanged force per volume, t' = nu*t and u' = rho*nu*u.
    b = jnp.sqrt(sigma / (rho * nu))
    reference = problem.replace(density=1.0, viscosity=1.0, conductivity=1.0, bc=tuple(bc))
    result = _transient(reference, solver, None, None, None, scheme, units=(nu, b))
    speed = jnp.where(valid, 1.0 / (rho * nu), jnp.nan)
    fields = result.fields.copy()
    fields["velocity"] = tuple(v.replace_data(speed * v.data) for v in result.velocity)
    fields["potential"] = result.potential.replace_data(speed * result.potential.data / b)
    fields["pressure"] = result.pressure.replace_data(jnp.where(valid, result.pressure.data, jnp.nan))
    # J = sigma (-grad phi + u x B) is b times the unit-material run's, its field scaled by b.
    fields["currents"] = tuple(j.replace_data(jnp.where(valid, b, jnp.nan) * j.data) for j in result.currents)
    history = dict(result.history, kinetic_energy=result.history["kinetic_energy"] * speed / nu)
    history["divergence"] *= speed
    history["dt"] /= nu
    flow = result.flow_rate * speed
    for key in ("kinetic_energy", "divergence", "dt"):
        history["finite"] &= jnp.isfinite(history[key]) & valid
    outputs = (*fields["velocity"], fields["potential"], fields["pressure"], *fields["currents"])
    final = jnp.isfinite(flow) & jnp.all(jnp.stack([jnp.all(jnp.isfinite(v.data)) for v in outputs]))
    history["finite"] = history["finite"].at[-1].set(history["finite"][-1] & final)
    return result._replace(fields=fields, flow_rate=flow, history=history)


def _transient(problem: Problem, solver: Solver, start, output, record, scheme=EULER, units=None) -> Solution:
    if is_traced((problem.density, problem.viscosity, problem.conductivity)):
        return _material_run(problem, solver, start, output, record, scheme)
    # CFL control and material scaling both pass the step to the compiled run.
    # An explicit Lorentz force keeps the kernel at solver.dt, the largest step, so its bound covers every step.
    controlled = solver.cfl is not None
    argument = controlled and solver.magnetic_damping == "implicit"
    kernel, forcing, scale, _, walls = _timed_kernel(problem, solver, 1.0 if argument else solver.dt)
    if forcing is not None or kernel.open_axis is not None:
        raise NotImplementedError("an unsteady run takes a concrete drive, and no open axis")
    controlled = controlled or is_traced(scale) or float(scale) != 1.0  # the field's scale rides as dt does
    if units is not None:
        controlled, scale = True, scale * units[1]
    viscous = _viscous(kernel, scheme)
    if walls is not None:
        kernel = kernel.with_walls(*walls)
    # A Solution starts with its velocity, pressure and drive; a velocity alone leaves the drive to be found (NaN).
    solution = start if isinstance(start, Solution) else Solution({"velocity": start})
    velocity = zero_velocity(kernel) if solution.velocity in (None, "rest") else solution.velocity
    cell = Field(jnp.zeros(kernel.grid.shape, velocity[0].dtype), (CENTER,) * 3, kernel.grid)

    def step(state, steps):
        try:
            run = advance(
                kernel,
                steps,
                state.velocity,
                viscous=viscous,
                scheme=scheme,
                checkpoint=solver.checkpoint,
                pressure=state.pressure,
                time=state.time,
                dt=solver.dt * units[0] if units is not None else (solver.dt if controlled else None),
                cfl=solver.cfl,
                statistics=state.statistics or False,
                flow_rate=problem.flow_rate,
                drive=state.drive,
                field_scale=scale,
            )
        except NumericalFailure as failure:  # the chunk is rejected below from its series, its state written
            run = failure.trajectory
        history = {
            "divergence": run.divergence_residual,
            "kinetic_energy": run.kinetic_energy,
            "dt": run.dt,
            "finite": run.finite,
        } | ({} if run.drive is None else {"pressure_gradient": run.drive})
        drive = None if run.drive is None else run.drive[-1]
        return _Flow(run.velocity, run.pressure, run.potential, run.time, run.statistics, drive), history

    zero = jnp.zeros((), velocity[0].dtype)
    sums = jax.tree.map(jnp.zeros_like, plane_averages(velocity, kernel)) | {"time": zero}
    sums = sums if solver.statistics else None
    known = jnp.nan if solution.pressure_gradient is None else solution.pressure_gradient
    drive = None if problem.flow_rate is None else zero + known

    def fields(state):
        # The step's potential is its last stage's start, first order in dt behind the velocity, so a run
        # returns and writes the potential and currents of the velocity it returns.
        potential, currents = _synchronous(state.velocity, kernel, scale)
        flow = state._replace(
            potential=potential,
            time=None,
            drive=None,
            statistics=state.statistics and turbulence_statistics(state.statistics),
        )
        return flow._asdict() | {"currents": currents}

    run = _Run(
        _Flow(velocity, solution.fields.get("pressure") or cell, cell, zero, sums, drive),
        step,
        fields,
        kernel.grid,
        _header(problem, "euler" if scheme is EULER else "rk3"),
        {"cfl": solver.cfl},
        stride=solver.history or 1,
    )
    state, history, summary = _drive(run, problem, solver, output, record)
    fields = {name: value for name, value in run.fields(state).items() if value is not None}
    drive = kernel.forcing[0] if state.drive is None else state.drive
    return Solution(fields, drive, _flux(state.velocity[0]), history=history, summary=summary)


_viscous = functools.lru_cache(maxsize=8)(lambda kernel, scheme: kernel.viscous_factorizations(scheme))


def _synchronous(velocity, kernel, scale):
    """The potential and face currents of ``velocity``, compiled once per kernel where the kernel can key a program.

    As in :func:`hartmax.core3d.advance`, a kernel with wall factors, which its hash leaves out, or one that does not
    hash is solved in the caller's trace instead.
    """
    try:
        kept = kernel.potential_walls is None and hash(kernel) is not None
    except TypeError:
        kept = False
    return (_compiled_currents if kept else _currents)(velocity, kernel, scale)


def _currents(velocity, kernel, scale):
    return face_currents(velocity, kernel, None, scale)[:2]


_compiled_currents = jax.jit(_currents, static_argnums=1)


def _timed_kernel(problem: Problem, solver: Solver, dt: float | None = None):
    """:func:`channel_kernel` at ``dt`` (default ``solver.dt``) for a run in time, with the solver's ``magnetic_damping``."""
    kernel, *rest = channel_kernel(
        problem, solver.dt if dt is None else dt, solver.precision, carried=problem.thermal is None
    )
    if solver.magnetic_damping != kernel.magnetic_damping:
        # A scaled field is checked at its scale by the run (``advance``), not at the kernel's reference here.
        scaled = is_traced(rest[1]) or float(rest[1]) != 1.0
        kernel = dataclasses.replace(
            kernel,
            magnetic_damping=solver.magnetic_damping,
            **({"dt": np.finfo(float).tiny} if scaled else {}),
        )
    return (kernel, *rest)


@functools.lru_cache(maxsize=8)
def _thermal_program(heat_problem, dtype, hold_flow, scheme, cfl, checkpoint):
    """One compiled chunk per problem and options, so a run in chunks compiles once; the heat is an argument.

    The last eight problems stay alive with their factorizations: a sweep over more builds again.
    """
    from .thermal import advance_thermal, build_thermal_step

    step = build_thermal_step(heat_problem, dtype=dtype, hold_flow=hold_flow, scheme=scheme, cfl=cfl)
    run = lambda s, heat, steps: advance_thermal(step, s, heat, steps, checkpoint=checkpoint)  # noqa: E731
    return jax.jit(run, static_argnums=2)  # every step's diagnostics, so that each is checked


def _thermal(problem: Problem, solver: Solver, start, output, record, scheme=EULER) -> Solution:
    kernel, forcing, scale, _, walls = _timed_kernel(problem, solver)
    if forcing is not None or is_traced(scale) or float(scale) != 1.0:
        raise NotImplementedError("an unsteady run takes a concrete drive and field")
    if problem.flow_rate is not None:
        raise NotImplementedError("a heated run in time holds no flow rate: give the forcing instead")
    thermal = problem.thermal
    found = _heated(
        thermal_kernel(problem, kernel), problem, solver, start, thermal.initial_temperature,
        thermal.heat_source, output, record, hold_flow=thermal.hold_flow, scheme=scheme,
    )  # fmt: skip
    return hold_walls(found, walls)


def _heated(
    heat_problem,
    subject,
    solver: Solver,
    start,
    temperature,
    source,
    output,
    record,
    hold_flow=False,
    scheme=EULER,
) -> Solution:
    """Run a :class:`~hartmax.thermal.ThermalProblem`, with solid walls or without, in chunks.

    ``subject`` is what a record is the record of (the :class:`Problem`, or the ``ThermalProblem`` itself), and the
    temperature lives on the problem's ``thermal_grid``, the walls' cells included.
    """
    from .thermal import (
        _CELL,
        _SCHEMES,
        ThermalState,
        _with_pressure,
        initial_thermal_state,
        validate_thermal_inputs,
    )

    flow, grid = heat_problem.flow, heat_problem.thermal_grid
    if isinstance(start, ThermalState):
        state = _with_pressure(start)
    else:
        if isinstance(start, Solution):
            raise TypeError(
                'a heated run starts from None, "steady" or a ThermalState: a Solution has no thermal state'
            )
        if flow.open_axis is None:
            velocity = solve_steady_state(flow).velocity if start == "steady" else None
        else:  # an open duct's flow evolves from its steady state, or from the inlet profile carried along it
            velocity = (
                _converged(solve_open_duct(flow)).velocity
                if start == "steady"
                else with_inflow(_lift(flow), flow)
            )
        state = initial_thermal_state(heat_problem, temperature, velocity)
    heat = Field(jnp.full(grid.shape, source, dtype=jnp.result_type(float)), _CELL, grid)
    if solver.statistics and state.statistics is None:
        if heat_problem.has_walls:
            raise NotImplementedError("statistics are of the fluid: a run with solid walls takes none")
        zero = jax.tree.map(jnp.zeros_like, plane_averages(state.velocity, flow, state.temperature))
        state = state._replace(statistics=zero | {"time": jnp.zeros_like(state.time)})
    elif not solver.statistics:  # sums carried in by the start are dropped, not continued
        state = state._replace(statistics=None)
    envelope = _SCHEMES[heat_problem.advection]
    courant = solver.advective_cfl_limit if heat_problem.advection != "off" else None
    limits = {
        "advective_cfl": envelope if courant is None else courant,
        "advective_cfl_override": courant is not None and courant != envelope,
        "buoyancy_courant": solver.buoyancy_courant_limit,
    }
    bounds = {"buoyancy_courant_limit": limits["buoyancy_courant"]}
    bounds |= {} if limits["advective_cfl"] is None else {"advective_cfl_limit": limits["advective_cfl"]}
    cfl = solver.cfl
    if cfl is not None and limits["advective_cfl"] is not None:  # the start's step is the controller's
        bounds["advective_cfl_limit"] = float(np.finfo(float).max)
        cfl = min(
            cfl, (1 - 1e-6) * limits["advective_cfl"] / scheme.limit
        )  # and stays inside the transport's own limit

    def check(state):
        if (values := host_values((state, heat))) is not None:
            validate_thermal_inputs(
                heat_problem, *values, divergence_tolerance=solver.divergence_tolerance, **bounds
            )

    options = (heat_problem, jnp.result_type(float), hold_flow, scheme, cfl, solver.checkpoint)
    try:
        hash(options)
        program = _thermal_program
    except TypeError:  # a traced property is not a key: the program is built in this trace
        program = _thermal_program.__wrapped__
    program = program(*options)
    chunk = lambda s, steps: program(s, heat, steps)  # noqa: E731

    def fields(s):
        velocity, pressure = s.velocity, s.pressure
        # ParaView draws cells: the velocity and the pressure, zero in any wall, padded onto the grid.
        if heat_problem.has_walls:
            velocity = tuple(
                Field(heat_problem.on_thermal_grid(cell_average(v, a).data), _CELL, grid)
                for a, v in enumerate(velocity)
            )
            pressure = Field(heat_problem.on_thermal_grid(pressure.data), _CELL, grid)
        found = {"velocity": velocity, "temperature": s.temperature}
        if not hold_flow:
            found["pressure"] = pressure
        if s.statistics is not None:
            found["statistics"] = turbulence_statistics(s.statistics)
        return found

    first = round(float(state.time) / flow.dt) if not is_traced(state) else 0
    run = _Run(
        state,
        chunk,
        fields,
        grid,
        _header(subject, "euler" if scheme is EULER else "rk3"),
        limits,
        check,
        first,
        solver.history or 1,
    )
    state, history, summary = _drive(run, subject, solver, output, record)
    found = {"velocity": state.velocity, "temperature": state.temperature, "state": state}
    if not hold_flow:
        found["pressure"] = state.pressure
    if state.statistics is not None:
        found["statistics"] = turbulence_statistics(state.statistics)
    return Solution(found, history=history, summary=summary)


def _written(solution: Solution, problem, solver: Solver, method: str, output: Output) -> Solution:
    """Write a steady solution: its fields as the one record, the file, the summary and the log."""
    session = Session(output, _identity(problem, solver), problem.grid, 1.0, 0, 0, _header(problem, method))
    try:
        session.accept(solution.fields, solution.fields, {}, 0)
        scalars = {
            n: float(getattr(solution, n))
            for n in ("pressure_gradient", "flow_rate", "residual")
            if getattr(solution, n) is not None
        }
        return solution._replace(summary=session.close(method=method, **scalars))
    except BaseException:
        session.abort()
        raise


def _in_dtype(function):
    """Run :func:`solve` in ``Solver.dtype`` whatever JAX's process-wide choice: float64 is switched on for
    the process (:func:`hartmax.configure`), float32 off for the call only, and each keys its own programs. An
    outer trace fixes the width of what it traces, so traced inputs of the other width are refused."""

    @functools.wraps(function)
    def run(problem, solver=None, *args, **options):
        dtype = (solver or getattr(problem, "solver", None) or Solver()).dtype
        traced = {str(v.dtype) for v in jax.tree.leaves(problem) if isinstance(v, jax.core.Tracer)}
        cast = isinstance(problem, Q2D) and jax.config.jax_enable_x64  # a Q2D's arrays take the dtype below
        if not cast and traced & {"float32", "float64"} - {dtype}:
            raise ValueError(
                f"Solver.dtype is {dtype}: trace {dtype} inputs (float64 needs hartmax.enable_x64())"
            )
        configure(dtype=dtype)
        with x64(dtype == "float64"):
            if isinstance(problem, Q2D):  # its arrays were built before the call, in the width then on
                problem = jax.tree.map(lambda a: a.astype(dtype) if hasattr(a, "astype") else a, problem)
            return function(problem, solver, *args, **options)

    return run


@_in_dtype
def solve(
    problem: object, solver: Solver | None = None, output: Output | None = None, start: object = None
) -> object:
    """Solve ``problem`` with ``solver``; a :class:`hartmax.core3d.ChannelProblem` or a :class:`hartmax.q2d.Q2DProblem` goes to its kernel.

    A :class:`hartmax.thermal.ThermalProblem`, which may have solid walls the :class:`Problem` has not, is an
    unsteady run at its flow's ``dt`` with Joule heating alone, from rest at zero temperature, the ``"steady"``
    flow or a given :class:`~hartmax.thermal.ThermalState`; its temperature is on ``thermal_grid`` and so are the
    ParaView cells, the velocity zero in a wall. An open duct's flow evolves with it, its rest being the inlet
    profile carried along the duct and its steady flow :func:`hartmax.axial.solve_open_duct`'s. A flow that evolves
    gives its pressure, as a mechanical run does; a held flow does not.

    ``start`` is the initial state of an unsteady run: for a thermal run ``None`` (rest, at the
    problem's initial temperature), ``"steady"`` (the steady flow, temperature at rest) or a
    :class:`hartmax.thermal.ThermalState`; for a mechanical run a velocity, a :class:`Solution` or ``None``; for either
    the path of a record, or a :class:`~hartmax.output.Start`, which resumes the run that wrote it (bit for bit)
    or imports its state. A steady solve takes none. A :class:`Case` brings its own solver, start and output
    unless they are given.

    A steady solve writes fields once with :class:`~hartmax.output.Output`. Omit I/O for ``jax.grad`` and ``jax.jvp``.
    In periodic ducts, use ``Wall(c, conducting=True)`` to trace positive thin-wall conductance in steady
    Stokes or transient mechanical flow. ``jax.jit`` and ``jax.vmap`` support steady periodic duct forcing
    and flow rate, held transient flow rate, pipe forcing and the strength of a uniform field
    in a mechanical run in time or a steady duct. The field strength of a heated run, a pipe or an open duct
    must be concrete when setting up the solve.

    Trace positive density, kinematic viscosity and conductivity in periodic Stokes flow from rest
    with fixed steps and forcing, implicit damping, uniform field and symmetric no-slip thin or
    insulating walls. Omit statistics and I/O. A fixed sheet conductance gives a ratio inversely
    proportional to fluid conductivity. A specified ratio stays fixed.
    """
    if isinstance(problem, Case):
        case = problem
        problem, solver, output = case.problem, solver or case.solver, output or case.output
        start = case.start if start is None else start
        if output is not None and not output.name:
            output = dataclasses.replace(output, name=case.name)
    if not isinstance(problem, (Problem, Q2D, ThermalProblem)):
        if solver is not None or start is not None or output is not None:
            raise TypeError(f"{type(problem).__name__} takes no solver, output or start")
        if isinstance(problem, ChannelProblem):
            return solve_open_duct(problem) if problem.open_axis is not None else solve_compiled(problem)
        if isinstance(problem, Q2DProblem):
            return solve_q2d(problem)
        raise TypeError(
            f"solve expects a Problem, ChannelProblem or Q2DProblem, got {type(problem).__name__}"
        )
    if isinstance(start, (str, os.PathLike)) and start not in ("rest", "steady"):
        start = Start(path=os.fspath(start))
    if isinstance(start, Start) and not start.path:
        start = start.state
    record, start = (start, None) if isinstance(start, Start) else (None, start)
    if (output is not None or record is not None) and is_traced(problem):
        raise ValueError(
            "an Output and a Start record write and read concrete arrays: solve outside jit and grad"
        )
    solver = Solver() if solver is None else solver
    method = solver.resolve(problem)
    kind = (
        "Q2D" if isinstance(problem, Q2D) else "ThermalProblem" if isinstance(problem, ThermalProblem)
        else "pipe" if problem.grid.is_polar else "steady" if method not in ("euler", "rk3")
        else f"heated {method}" if problem.thermal is not None else "projection"
    )  # fmt: skip
    for option in dataclasses.fields(Solver) if kind else ():
        if option.name not in _READS[kind] and getattr(solver, option.name) != option.default:
            readers = ", ".join(k for k in _READS if option.name in _READS[k])
            raise ValueError(
                f"a {kind} run does not read Solver.{option.name}, which only these read: {readers}"
            )
    configure(dtype=solver.dtype)
    if isinstance(problem, ThermalProblem):
        if method != "euler" or solver.dt not in (None, problem.flow.dt):
            raise ValueError("a ThermalProblem is an unsteady run at its flow's dt: give Solver(dt=, steps=)")
        return _heated(problem, problem, solver, start, 0.0, 0.0, output, record)
    if isinstance(problem, Q2D):
        return _q2d(problem, solver, output, record)
    if problem.grid.is_polar:
        if method != "stokes":
            raise NotImplementedError("a pipe is solved in the Stokes limit")
        found = _pipe(problem, solver)
    elif method in ("euler", "rk3"):
        if problem.thermal is not None:
            return _thermal(problem, solver, start, output, record, RK3 if method == "rk3" else EULER)
        return _transient(problem, solver, start, output, record, RK3 if method == "rk3" else EULER)
    else:
        if record is not None or start is not None or problem.thermal is not None:
            raise ValueError("a steady solve takes no start and no heat transport (give Solver(dt=, steps=))")
        found = _steady(problem, solver, method)
    return found if output is None else _written(found, problem, solver, method, output)


def ensemble(
    run: Callable, members: object, devices: int | list | None = None, chunk: int | None = None
) -> object:
    """``run`` of every member, the members split over ``devices`` and mapped on each: one compiled program.

    ``members`` is a pytree whose leaves hold the members along axis 0, or a list of inputs of one structure
    (problems, start velocities), of which only the leaves that differ are mapped. Build them in the solver's dtype.
    ``run`` returns arrays (a pytree of them); the result holds them along axis 0, in the members' order. The
    compiled program is kept while ``run`` lives, per form, chunk and devices, so define ``run`` once, outside a loop:
    a new function compiles again. It is kept while what ``run`` reads is unchanged: the globals it names, its
    closure cells and defaults, through the functions and methods it reaches and the instance attributes of the
    objects it reads, are compared on each call (numbers, strings and pytree structures by value, other objects by
    identity), and a change traces again, where :func:`jax.jit` would keep the first trace. An array changed in place,
    a class attribute and a method reached through an attribute are not followed. ``devices`` is every local device
    (``None``), the first ``n`` of them, or a list of devices or local indices; members on other devices are moved
    onto them; a member count that does not divide them is padded with copies of the last member, evaluated and
    dropped, and one device is a plain :func:`jax.vmap`. ``chunk`` bounds the members mapped at once on a device, as
    :func:`solvax.chunk_map`, and with them the memory. Members are independent: one that ends non-finite is that member's result alone. They
    may differ in a start, a heat source or initial temperature, a Q2D state or coefficient, the strength of a
    :class:`~hartmax.fields.Uniform` field in a run in time or a steady duct, and a steady periodic duct's
    ``Wall(c, conducting=True)``; what the kernels build on the host is refused. A mapped member past its
    magnetic damping limit takes no steps and returns NaN fields and non-finite flags. ``jax.grad``, ``jax.jvp``,
    ``jax.jacrev``, ``jax.jacfwd`` and ``jax.hessian`` pass through.
    """
    _pin_matmul_precision()  # before the trace: a pin inside it would retrace the second call
    local = jax.local_devices()
    integral = isinstance(devices, int | np.integer) and not isinstance(devices, bool)
    if not (devices is None or integral and 0 < devices <= len(local) or isinstance(devices, list | tuple)):
        raise ValueError(f"devices is None, a count 1 to {len(local)} or a list of devices, got {devices!r}")
    index = lambda d: local[d] if isinstance(d, int | np.integer) and 0 <= d < len(local) else d  # noqa: E731
    pool = local[: int(devices)] if integral else local if devices is None else [index(d) for d in devices]
    if not pool or len(set(pool)) < len(pool) or not all(isinstance(d, jax.Device) for d in pool):
        raise ValueError("devices lists at least one local device or its index, each once")
    if chunk is not None and (isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1):
        raise ValueError(f"chunk is None or a positive count of members, got {chunk!r}")
    leaves = [members] if isinstance(members, list) else jax.tree.leaves(members)
    lengths = {len(a) if isinstance(a, list) or np.ndim(a) else None for a in leaves}
    if len(lengths) != 1 or not (count := lengths.pop()):
        raise ValueError("an ensemble needs members: a non-empty list, or leaves with as many along axis 0")
    if not isinstance(members, list):
        return _mapped(run, None, chunk, tuple(pool[:count]))(members)
    flat = [jax.tree.flatten(member) for member in members]
    if any(tree != flat[0][1] for _, tree in flat):
        raise ValueError("the members differ in structure (grid, boundaries, material or options)")
    columns = list(zip(*(leaves for leaves, _ in flat)))
    same = lambda a, b: a is b or not is_traced(a, b) and np.shape(a) == np.shape(b) and np.array_equal(a, b)  # noqa: E731
    varying = tuple(k for k, column in enumerate(columns) if not all(same(column[0], c) for c in column[1:]))
    for kind, of in (("dtypes", lambda c: str(jnp.result_type(c))), ("shapes", np.shape)):
        if mixed := [found for k in varying if len(found := sorted({of(c) for c in columns[k]})) > 1]:
            raise ValueError(f"the members mix {kind} {mixed}: give them one")
    shared, treedef = [None if k in varying else column[0] for k, column in enumerate(columns)], flat[0][1]
    # The program of a list is kept by its structure, what varies, and the type, dtype, shape and bytes of the rest.
    digest = None if is_traced(shared) else _digest(leaf for leaf in shared if leaf is not None)

    def member(call, values):
        leaves = list(shared)
        for k, value in zip(varying, values[1:], strict=True):
            leaves[k] = value
        return call(jax.tree.unflatten(treedef, leaves))

    form = None if digest is None else (treedef, varying, digest)
    stacked = [jnp.arange(len(members)), *(jnp.stack(columns[k]) for k in varying)]
    return _mapped(run, form, chunk, tuple(pool[:count]), member)(stacked)


def _digest(leaves) -> bytes | None:
    values = [(leaf, np.ascontiguousarray(leaf)) for leaf in leaves]
    if any(value.dtype == object for _, value in values):  # its bytes are addresses
        return None
    found = hashlib.sha256()
    for leaf, value in values:
        found.update(repr((type(leaf), getattr(leaf, "weak_type", 0), value.dtype.str, value.shape)).encode())
        found.update(value)
    return found.digest()


def _reads(run: Callable) -> list:
    """What ``run`` reads besides its argument: the globals it names, its closure cells and defaults, each a pytree's
    structure and leaves, through the functions and methods it reaches and the attributes of the objects it reads."""
    found, seen, stack = [], set(), [run]
    while stack:
        item = stack.pop()
        if isinstance(item, types.MethodType):
            stack += [[item.__self__], item.__func__]
        elif isinstance(item, types.FunctionType) and id(item) not in seen:
            seen.add(id(item))
            codes, names = [item.__code__], set()
            while codes:  # with the lambdas and comprehensions inside it
                code = codes.pop()
                names.update(code.co_names)
                codes += [c for c in code.co_consts if isinstance(c, types.CodeType)]
            cells = [c.cell_contents for c in item.__closure__ or () if c != _EMPTY]
            reads = [item.__globals__[n] for n in sorted(names) if n in item.__globals__]
            stack.append([*reads, *cells, *(item.__defaults__ or ()), *(item.__kwdefaults__ or {}).values()])
        elif not isinstance(item, types.FunctionType):
            try:
                leaves, treedef = jax.tree.flatten(item)
            except TypeError:  # a dict whose keys do not sort
                leaves, treedef = [item], None
            found += [treedef, *leaves]
            for leaf in leaves:
                if isinstance(leaf, types.FunctionType | types.MethodType):
                    stack.append(leaf)
                elif _attributes(leaf) and id(leaf) not in seen:
                    seen.add(id(leaf))
                    stack.append(dict(vars(leaf)))
    return found


def _attributes(leaf) -> bool:
    return not isinstance(leaf, types.ModuleType | type) and isinstance(getattr(leaf, "__dict__", None), dict)


def _unchanged(kept: list, reads: list) -> bool:
    """Whether ``reads`` are ``kept``: values (numbers, strings, structures) equal, other objects the same object."""
    return len(kept) == len(reads) and all(
        type(k) is type(r) and k == r
        if isinstance(r, _VALUES)
        else (k() if isinstance(k, weakref.ref) else k) is r
        for k, r in zip(kept, reads, strict=True)
    )


def _kept(item):
    if isinstance(item, _VALUES):
        return item
    try:
        return weakref.ref(item)  # an object is compared by identity; a weak reference keeps none alive
    except TypeError:
        return item


_VALUES = (bool, int, float, complex, str, bytes, type(None), np.generic, jax.tree_util.PyTreeDef)
_EMPTY = types.CellType()  # an empty cell compares unequal to a full one without comparing contents
_PROGRAMS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _mapped(run: Callable, form, chunk: int | None, devices: tuple, member: Callable | None = None):
    """``run`` (through ``member`` for a list) mapped over axis 0 on ``devices`` and compiled.

    Kept while ``run`` lives (a bound method, new on each access: its instance), reached only through a weak
    reference, and while what it reads (:func:`_reads`) is unchanged; ``form`` None is not kept.
    """
    method = getattr(run, "__func__", None)
    try:
        programs = _PROGRAMS.setdefault(run.__self__ if method else run, {})
        ref = (weakref.WeakMethod if method else weakref.ref)(run)
    except TypeError:  # not weakly referable (a builtin): compiled on every call
        programs, ref, form, member = {}, lambda: run, None, member or (lambda call, x: call(x))
    key, keep = (method, form, chunk, devices), form is not None or member is None
    reads = _reads(run) if keep else []
    if not keep or key not in programs or not _unchanged(programs[key][0], reads):
        local = (lambda x: ref()(x)) if member is None else functools.partial(member, lambda p: ref()(p))
        mesh = jax.sharding.Mesh(np.asarray(devices), ("members",)) if len(devices) > 1 else None
        mapped = jax.jit(functools.partial(solvax.chunk_map, local, chunk_size=chunk, mesh=mesh))
        if mesh is not None or devices[0] != jax.local_devices()[0]:  # members placed elsewhere are moved
            mapped = functools.partial(_placed, mapped, mesh, devices)
        if not keep:
            return mapped
        programs[key] = ([_kept(item) for item in reads], mapped)
    return programs[key][1]


def _placed(mapped: Callable, mesh, devices: tuple, members):
    """``mapped`` of ``members`` put on ``devices``: split along axis 0 when they divide it, else on each."""
    if mesh is None:
        return mapped(jax.device_put(members, devices[0]))
    split = len(jax.tree.leaves(members)[0]) % len(devices) == 0
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("members" if split else None))
    return mapped(jax.device_put(members, sharding))
