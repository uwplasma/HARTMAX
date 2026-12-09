"""Quasi-two-dimensional inductionless MHD on periodic planes."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, replace
from functools import cache, partial
from math import isfinite

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from solvax import (
    checkpointed_fori_loop,
    periodic_poisson_eigenvalues,
    solve_periodic_poisson_spectral,
)

from . import _pin_matmul_precision

__all__ = ["Q2DDiagnostics", "Q2DProblem", "Q2DResult", "evolve_q2d", "make_q2d_case", "solve_q2d"]


def _state_arrays(initial_vorticity, forcing, *coefficients):
    """Choose one real working dtype before constructing a loop carry."""
    vorticity = jnp.asarray(initial_vorticity)
    forcing = jnp.zeros_like(vorticity) if forcing is None else jnp.asarray(forcing)
    dtype = jnp.result_type(vorticity, forcing, *coefficients, jnp.float32)
    if not jnp.issubdtype(dtype, jnp.floating):
        raise ValueError("Q2D state, forcing, and coefficients must be real")
    return vorticity.astype(dtype), forcing.astype(dtype)


def require_finite(stage: str, **values) -> None:
    """Raise :class:`~hartmax.solver.NumericalFailure` naming the fields that are nonfinite."""

    failed = [name for name, value in values.items() if not bool(jnp.all(jnp.isfinite(jnp.asarray(value))))]
    if failed:
        from .solver import NumericalFailure

        raise NumericalFailure(f"{stage} produced nonfinite {', '.join(failed)}")


@dataclass(frozen=True)
class Q2DProblem:
    """Periodic Sommeria--Moreau vorticity problem.

    ``forcing`` is a vorticity source. The linear Hartmann-layer closure is
    ``-hartmann_friction * vorticity``; lengths, viscosity, time, and forcing
    must use one consistent unit system. All inputs determine a common real
    working dtype through JAX promotion, with at least float32 precision.
    ``energy_budget_tolerance`` bounds the normalized trapezoidal energy
    defect for host acceptance; it does not change the numerical trajectory.
    ``spectrum``, a result's, continues that run exactly (the physical field would lose a round-off
    to the transform); ``initial_vorticity`` then only gives the shape.
    """

    initial_vorticity: jax.Array
    forcing: jax.Array | None = None
    length: tuple[float, float] = (2.0 * jnp.pi, 2.0 * jnp.pi)
    viscosity: float = 1.0e-2
    hartmann_friction: float = 0.1
    dt: float = 1.0e-2
    steps: int = 100
    history_stride: int = 0
    adjoint_checkpoint_size: int | None = None
    energy_budget_tolerance: float = 1.0e-3
    spectrum: jax.Array | None = None

    def __post_init__(self) -> None:
        vorticity, forcing = _state_arrays(
            self.initial_vorticity,
            self.forcing,
            *self.length,
            self.viscosity,
            self.hartmann_friction,
            self.dt,
        )
        if vorticity.ndim != 2 or min(vorticity.shape) < 4:
            raise ValueError("initial_vorticity must be a 2-D array with at least four points per axis")
        if forcing.shape != vorticity.shape:
            raise ValueError("forcing must match initial_vorticity")
        if any(value <= 0.0 for value in self.length):
            raise ValueError("length values must be positive")
        if self.viscosity < 0.0 or self.hartmann_friction < 0.0:
            raise ValueError("viscosity and hartmann_friction must be non-negative")
        if self.dt <= 0.0 or self.steps < 1 or self.history_stride < 0:
            raise ValueError("dt and steps must be positive and history_stride non-negative")
        if self.adjoint_checkpoint_size is not None and self.adjoint_checkpoint_size < 1:
            raise ValueError("adjoint_checkpoint_size must be positive")
        if not isfinite(self.energy_budget_tolerance) or self.energy_budget_tolerance <= 0:
            raise ValueError("energy_budget_tolerance must be finite and positive")
        object.__setattr__(self, "initial_vorticity", vorticity)
        object.__setattr__(self, "forcing", forcing)
        # True float32 contractions unless the user chose a precision; see hartmax.enable_x64.
        _pin_matmul_precision()


@dataclass(frozen=True)
class Q2DDiagnostics:
    """Compact physical and numerical gates for a Q2D solve."""

    kinetic_energy_initial: float
    kinetic_energy_final: float
    enstrophy_final: float
    energy_budget_residual: float
    max_divergence: float
    max_courant: float


@dataclass(frozen=True)
class Q2DResult:
    """Final Q2D fields, optional frames, and acceptance diagnostics."""

    problem: Q2DProblem
    x: jax.Array
    y: jax.Array
    vorticity: jax.Array
    spectrum: jax.Array
    velocity_x: jax.Array
    velocity_y: jax.Array
    frame_times: jax.Array
    vorticity_history: jax.Array
    diagnostics: Q2DDiagnostics
    status: str

    @property
    def fields(self) -> Q2DResult:
        """Return the field-bearing result, matching the common solve contract."""

        return self

    @property
    def steps(self) -> int:
        return self.problem.steps

    @property
    def converged(self) -> bool:
        """Whether the finite trajectory passed acceptance, not steady convergence."""
        return self.status == "completed"

    @property
    def residual(self) -> float:
        return max(self.diagnostics.energy_budget_residual, self.diagnostics.max_divergence)


def make_q2d_case(
    *,
    shape: tuple[int, int] = (64, 64),
    length: tuple[float, float] = (2.0 * jnp.pi, 2.0 * jnp.pi),
    mode: tuple[int, int] = (1, 1),
    amplitude: float = 1.0,
    viscosity: float = 1.0e-2,
    hartmann_friction: float = 0.1,
    dt: float = 1.0e-2,
    steps: int = 100,
    history_stride: int = 0,
    energy_budget_tolerance: float = 1.0e-3,
) -> Q2DProblem:
    """Build a Taylor--Green decay case with an analytical exponential rate."""

    if len(shape) != 2 or len(length) != 2 or len(mode) != 2 or any(value < 1 for value in mode):
        raise ValueError("shape, length, and positive mode must each describe two axes")
    x = jnp.arange(shape[0]) * length[0] / shape[0]
    y = jnp.arange(shape[1]) * length[1] / shape[1]
    kx, ky = 2.0 * jnp.pi * mode[0] / length[0], 2.0 * jnp.pi * mode[1] / length[1]
    vorticity = amplitude * jnp.sin(kx * x[:, None]) * jnp.sin(ky * y[None, :])
    return Q2DProblem(
        vorticity,
        length=length,
        viscosity=viscosity,
        hartmann_friction=hartmann_friction,
        dt=dt,
        steps=steps,
        history_stride=history_stride,
        energy_budget_tolerance=energy_budget_tolerance,
    )


@cache
def _slab_transforms(ny, mesh):
    """Keep x slabs in physical space and padded ky slabs in spectral space."""
    axis = mesh.axis_names[0]
    x_slabs, ky_slabs = P(axis, None), P(None, axis)
    half = ny // 2 + 1
    padding = (-half) % mesh.size

    def to_ky_slabs(local):
        local = jnp.pad(local, ((0, 0), (0, padding)))
        return jax.lax.all_to_all(local, axis, split_axis=1, concat_axis=0, tiled=True)

    def to_x_slabs(local):
        local = jax.lax.all_to_all(local, axis, split_axis=0, concat_axis=1, tiled=True)
        return local[:, :half]

    # Every operand and result is sharded over the one axis, so there is no replication for JAX to check.
    # JAX 0.7 transposes the checked form of these transforms with a mismatched cotangent type.
    shard = partial(jax.shard_map, mesh=mesh, check_vma=False)

    @jax.jit
    @partial(shard, in_specs=x_slabs, out_specs=ky_slabs)
    def forward(local):
        return jnp.fft.fft(to_ky_slabs(jnp.fft.rfft(local)), axis=0)

    @jax.jit
    @partial(shard, in_specs=ky_slabs, out_specs=x_slabs)
    def inverse(local):
        return jnp.fft.irfft(to_x_slabs(jnp.fft.ifft(local, axis=0)), n=ny)

    pack = jax.jit(shard(to_ky_slabs, in_specs=x_slabs, out_specs=ky_slabs))
    unpack = jax.jit(shard(to_x_slabs, in_specs=ky_slabs, out_specs=x_slabs))
    return forward, inverse, pack, unpack


def _spectral(field, mesh):
    if mesh is None:
        return jnp.fft.rfftn(field)
    return _slab_transforms(field.shape[1], mesh)[0](field)


def _physical(field_hat, shape, mesh=None):
    """Invert a real transform; ``shape`` fixes the parity the half plane cannot store."""
    if mesh is None:
        return jnp.fft.irfftn(field_hat, s=shape)
    return _slab_transforms(shape[1], mesh)[1](field_hat)


def _flow(omega_hat, eigenvalues, kx, ky, shape, mesh=None):
    psi_hat = solve_periodic_poisson_spectral(omega_hat, eigenvalues=eigenvalues)
    ux = _physical(1j * ky * psi_hat, shape, mesh)
    uy = _physical(-1j * kx * psi_hat, shape, mesh)
    return psi_hat, ux, uy


def _nonlinear(omega_hat, forcing_hat, eigenvalues, kx, ky, dealias, shape, mesh):
    _, ux, uy = _flow(omega_hat, eigenvalues, kx, ky, shape, mesh)
    omega_x = _physical(1j * kx * omega_hat, shape, mesh)
    omega_y = _physical(1j * ky * omega_hat, shape, mesh)
    return (forcing_hat - _spectral(ux * omega_x + uy * omega_y, mesh)) * dealias


def _step(omega_hat, forcing_hat, eigenvalues, kx, ky, dealias, dt, decay, half_decay, shape, mesh=None):
    first = _nonlinear(omega_hat, forcing_hat, eigenvalues, kx, ky, dealias, shape, mesh)
    a = half_decay * (omega_hat + 0.5 * dt * first)
    second = _nonlinear(a, forcing_hat, eigenvalues, kx, ky, dealias, shape, mesh)
    b = half_decay * omega_hat + 0.5 * dt * second
    third = _nonlinear(b, forcing_hat, eigenvalues, kx, ky, dealias, shape, mesh)
    c = decay * omega_hat + dt * half_decay * third
    fourth = _nonlinear(c, forcing_hat, eigenvalues, kx, ky, dealias, shape, mesh)
    updated = decay * omega_hat + (dt / 6.0) * (decay * first + 2.0 * half_decay * (second + third) + fourth)
    return (updated * dealias).at[0, 0].set(0.0)


@partial(jax.jit, static_argnames=("mesh",))
def _measures(omega_hat, forcing, eigenvalues, kx, ky, dt, spacing, viscosity, friction, mesh=None):
    # Physical-space means are Parseval-exact, so the half plane needs no mode weights.
    shape = forcing.shape
    psi_hat, ux, uy = _flow(omega_hat, eigenvalues, kx, ky, shape, mesh)
    omega = _physical(omega_hat, shape, mesh)
    psi = _physical(psi_hat, shape, mesh)
    energy = 0.5 * jnp.mean(ux**2 + uy**2)
    enstrophy = 0.5 * jnp.mean(omega**2)
    courant = dt * jnp.max(jnp.abs(ux) / spacing[0] + jnp.abs(uy) / spacing[1])
    energy_rate = -2.0 * viscosity * enstrophy - 2.0 * friction * energy + jnp.mean(psi * forcing)
    return energy, enstrophy, courant, energy_rate


@partial(jax.jit, static_argnames=("steps", "checkpoint_size", "mesh"))
def _integrate(
    omega_hat,
    forcing,
    forcing_hat,
    eigenvalues,
    kx,
    ky,
    dealias,
    decay,
    half_decay,
    spacing,
    viscosity,
    friction,
    dt,
    measures,
    budget,
    max_courant,
    *,
    steps,
    checkpoint_size,
    mesh=None,
):
    shape = forcing.shape

    def advance(_index, carry):
        omega, before, budget, max_courant = carry
        updated = _step(omega, forcing_hat, eigenvalues, kx, ky, dealias, dt, decay, half_decay, shape, mesh)
        after = _measures(updated, forcing, eigenvalues, kx, ky, dt, spacing, viscosity, friction, mesh)
        budget += 0.5 * dt * (before[-1] + after[-1])
        return updated, after, budget, jnp.maximum(max_courant, after[-2])

    initial = (omega_hat, measures, budget, max_courant)
    return checkpointed_fori_loop(0, steps, advance, initial, checkpoint_size=checkpoint_size)


@partial(jax.jit, static_argnames=("mesh",))
def _setup(initial_vorticity, forcing, length, viscosity, friction, dt, mesh=None):
    """Build the real-transform state: full ``x`` axis, non-negative ``y`` half plane."""
    shape, dtype = initial_vorticity.shape, initial_vorticity.dtype
    spacing = (length[0] / shape[0], length[1] / shape[1])
    half = shape[1] // 2 + 1
    kx = 2.0 * jnp.pi * jnp.fft.fftfreq(shape[0], d=spacing[0])
    ky = 2.0 * jnp.pi * jnp.fft.rfftfreq(shape[1], d=spacing[1])
    # An odd derivative of a real field has no real Nyquist component; ``ifftn(...).real`` dropped it.
    kx = jnp.where(jnp.arange(shape[0]) * 2 == shape[0], 0.0, kx).astype(dtype)[:, None]
    ky = jnp.where(jnp.arange(half) * 2 == shape[1], 0.0, ky).astype(dtype)[None, :]
    ix, iy = jnp.fft.fftfreq(shape[0]) * shape[0], jnp.fft.rfftfreq(shape[1]) * shape[1]
    # The first ``half`` columns carry |ky| of the rfft columns, Nyquist included.
    if mesh is None:
        eigenvalues = periodic_poisson_eigenvalues(shape, spacing).astype(dtype)[:, :half]
    else:
        x_eigenvalues = periodic_poisson_eigenvalues(shape[:1], spacing[:1])
        y_eigenvalues = periodic_poisson_eigenvalues(shape[1:], spacing[1:])[:half]
        padding = (-half) % mesh.size
        ky_sharding = NamedSharding(mesh, P(mesh.axis_names[0]))

        def pad_and_shard(values, fill=0):
            values = jnp.pad(values, (0, padding), constant_values=fill)
            return jax.lax.with_sharding_constraint(values, ky_sharding)

        eigenvalues = (x_eigenvalues[:, None] + pad_and_shard(y_eigenvalues)[None, :]).astype(dtype)
        ky = pad_and_shard(ky[0])[None, :]
        iy = pad_and_shard(iy, shape[1])  # Mask the padded columns along with aliased modes.

    dealias = (jnp.abs(ix[:, None]) <= shape[0] / 3.0) & (iy[None, :] <= shape[1] / 3.0)
    omega_hat = (_spectral(initial_vorticity, mesh) * dealias).at[0, 0].set(0.0)
    forcing_hat = (_spectral(forcing, mesh) * dealias).at[0, 0].set(0.0)
    decay = jnp.exp(-dt * (viscosity * eigenvalues + friction))
    return omega_hat, forcing_hat, eigenvalues, kx, ky, dealias, decay, spacing


def _x_slab_mesh(field):
    sharding = getattr(field, "sharding", None)
    if not isinstance(sharding, NamedSharding):
        return None
    mesh = sharding.mesh
    if mesh.size > 1 and len(mesh.axis_names) == 1:
        axis = mesh.axis_names[0]
        if sharding.spec in (P(axis), P(axis, None)):
            return mesh
    return None


def _evolve(initial_vorticity, forcing, length, viscosity, friction, dt, steps, checkpoint_size, mesh):
    shape = initial_vorticity.shape
    omega_hat, forcing_hat, eigenvalues, kx, ky, dealias, decay, _ = _setup(
        initial_vorticity, forcing, length, viscosity, friction, dt, mesh
    )

    def advance(_index, current):
        return _step(
            current, forcing_hat, eigenvalues, kx, ky, dealias, dt, decay, jnp.sqrt(decay), shape, mesh
        )

    omega_hat = checkpointed_fori_loop(0, steps, advance, omega_hat, checkpoint_size=checkpoint_size)
    _, ux, uy = _flow(omega_hat, eigenvalues, kx, ky, shape, mesh)
    return _physical(omega_hat, shape, mesh), ux, uy


def evolve_q2d(
    initial_vorticity: jax.Array,
    *,
    forcing: jax.Array | None = None,
    length: tuple[float, float] = (2.0 * jnp.pi, 2.0 * jnp.pi),
    viscosity: float | jax.Array = 1.0e-2,
    hartmann_friction: float | jax.Array = 0.1,
    dt: float | jax.Array = 1.0e-2,
    steps: int = 100,
    adjoint_checkpoint_size: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return final Q2D fields through a JIT- and autodiff-safe numerical core.

    Array state, forcing, domain lengths, viscosity, Hartmann friction, and
    timestep are differentiable. ``steps`` and ``adjoint_checkpoint_size`` are
    static controls; the default checkpoint schedule retains
    ``O(sqrt(steps))`` trajectory states in reverse mode. State, forcing and
    coefficients use JAX's common real dtype, with at least float32 precision;
    float64 requires enabling JAX x64 before constructing inputs.

    A state placed on several devices along ``x`` takes slab transforms, also under ``grad`` with respect to the
    other arguments. A traced state, as under ``jit`` or when differentiating with respect to the state, has no
    placement and takes the partitioned FFT.
    """
    initial_vorticity, forcing = _state_arrays(
        initial_vorticity, forcing, *length, viscosity, hartmann_friction, dt
    )
    mesh = _x_slab_mesh(initial_vorticity)
    if mesh is not None:
        forcing = jax.device_put(forcing, initial_vorticity.sharding)
    return _evolve(
        initial_vorticity,
        forcing,
        length,
        viscosity,
        hartmann_friction,
        dt,
        steps,
        adjoint_checkpoint_size,
        mesh,
    )


@cache
def _announce(shape, route, count, devices, processes, platform):
    print(f"hartmax q2d {shape[0]}x{shape[1]}: {route} on {count} of {devices} {platform} devices, {processes} process(es); HARTMAX_DEVICES=N or all uses more", file=sys.stderr)  # fmt: skip


def _route(initial, count):
    """Name the transform the solve takes: slabs only for placed x-sharded data, else the partitioned FFT."""
    if count == 1:
        return "single-device FFT"
    return "x-slab FFT" if _x_slab_mesh(initial) is not None else "partitioned FFT"


def spread(problem: Q2DProblem) -> Q2DProblem:
    """Place the state of ``problem`` on the devices JAX sees, sharded along ``x``, and print the route once.

    ``HARTMAX_DEVICES`` chooses: ``1`` one device, ``N`` the first ``N`` of ``jax.devices()`` (``N`` must divide
    ``nx``) and ``all`` every device. On one process, leaving it unset preserves the input placement, which
    defaults to one device. The transforms exchange slabs between local one-dimensional
    FFTs. Under ``jax.distributed``
    (``hartmax.configure(distributed=True)``) the devices span every process. The count must include every device
    and defaults to ``all``. Each process calls this with the same problem. Gather global results with
    ``jax.experimental.multihost_utils.process_allgather``.
    Under ``jit`` or ``grad`` the state gets a sharding constraint instead of being placed. A traced state has no
    placement, so the solve then takes the partitioned FFT, not the slab transforms. The printed line names the
    transform taken.
    """
    devices, shape = jax.devices(), problem.initial_vorticity.shape
    requested = os.environ.get("HARTMAX_DEVICES")
    choice = ("all" if jax.process_count() > 1 else "1") if requested is None else requested
    if choice != "all" and not choice.isdigit():
        raise ValueError(f"HARTMAX_DEVICES={choice!r} must be a positive integer or 'all'")
    count = len(devices) if choice == "all" else int(choice)
    if not 1 <= count <= len(devices) or shape[0] % count:
        raise ValueError(f"HARTMAX_DEVICES={choice} needs 1 <= N <= {len(devices)} dividing nx={shape[0]}")
    if jax.process_count() > 1 and count != len(devices):
        raise ValueError("under jax.distributed every process's devices are used: set HARTMAX_DEVICES=all")
    existing = getattr(problem.initial_vorticity, "sharding", None)
    if count == 1 and requested is None:
        placed_count = 1 if existing is None else len(existing.device_set)
        route = _route(problem.initial_vorticity, placed_count)
        _announce(shape, route, placed_count, len(devices), jax.process_count(), devices[0].platform)
        return problem
    sharding = (
        existing
        if count == 1 and existing is not None and len(existing.device_set) == 1
        else NamedSharding(Mesh(np.array(devices[:count]), ("x",)), P("x", None))
    )

    def place(array):
        if isinstance(
            array, jax.core.Tracer
        ):  # under jit or grad: a constraint, so the route announced is the route taken
            return jax.lax.with_sharding_constraint(array, sharding)
        if array.sharding.is_equivalent_to(sharding, array.ndim):
            return array
        if count == 1 or not array.is_fully_addressable:
            return jax.device_put(array, sharding)
        host = np.asarray(array)
        return jax.make_array_from_callback(host.shape, sharding, lambda index: host[index])

    initial = place(problem.initial_vorticity)
    _announce(shape, _route(initial, count), count, len(devices), jax.process_count(), devices[0].platform)
    forcing = place(problem.forcing)
    spectrum = None if problem.spectrum is None else place(jnp.asarray(problem.spectrum))
    if initial is problem.initial_vorticity and forcing is problem.forcing and spectrum is problem.spectrum:
        return problem
    return replace(problem, initial_vorticity=initial, forcing=forcing, spectrum=spectrum)


def solve_q2d(problem: Q2DProblem) -> Q2DResult:
    """Evolve IFRK4 fields and enforce Courant and normalized energy-budget gates; see :func:`spread` for devices."""

    problem = spread(problem)
    shape, dtype = problem.initial_vorticity.shape, problem.initial_vorticity.dtype
    sharding = problem.initial_vorticity.sharding
    mesh = _x_slab_mesh(problem.initial_vorticity)
    if mesh is not None and not problem.forcing.sharding.is_equivalent_to(sharding, 2):
        problem = replace(problem, forcing=jax.device_put(problem.forcing, sharding))
    omega_hat, forcing_hat, eigenvalues, kx, ky, dealias, decay, spacing = _setup(
        problem.initial_vorticity,
        problem.forcing,
        problem.length,
        problem.viscosity,
        problem.hartmann_friction,
        problem.dt,
        mesh,
    )
    if problem.spectrum is not None:
        omega_hat = jax.device_put(problem.spectrum, sharding)
        if mesh is not None:
            omega_hat = _slab_transforms(shape[1], mesh)[2](omega_hat)
    initial = _measures(
        omega_hat,
        problem.forcing,
        eigenvalues,
        kx,
        ky,
        problem.dt,
        spacing,
        problem.viscosity,
        problem.hartmann_friction,
        mesh,
    )
    stride = problem.history_stride or problem.steps
    frames, frame_steps = [], []
    budget, max_courant, completed = jnp.asarray(0.0, dtype=dtype), initial[-2], 0
    final = initial
    if problem.history_stride:
        frames.append(_physical(omega_hat, shape, mesh))
        frame_steps.append(0)
    while completed < problem.steps:
        segment = min(stride, problem.steps - completed)
        omega_hat, final, budget, max_courant = _integrate(
            omega_hat,
            problem.forcing,
            forcing_hat,
            eigenvalues,
            kx,
            ky,
            dealias,
            decay,
            jnp.sqrt(decay),
            spacing,
            problem.viscosity,
            problem.hartmann_friction,
            problem.dt,
            final,
            budget,
            max_courant,
            steps=segment,
            checkpoint_size=problem.adjoint_checkpoint_size,
            mesh=mesh,
        )
        completed += segment
        if problem.history_stride:
            frames.append(_physical(omega_hat, shape, mesh))
            frame_steps.append(completed)
    psi_hat, ux, uy = _flow(omega_hat, eigenvalues, kx, ky, shape, mesh)
    vorticity = frames[-1] if frames else _physical(omega_hat, shape, mesh)
    # Divergence is a final-field diagnostic; energy and Courant remain checked at every step.
    divergence_hat = 1j * kx * _spectral(ux, mesh) + 1j * ky * _spectral(uy, mesh)
    divergence = jnp.max(jnp.abs(_physical(divergence_hat, shape, mesh)))
    budget_residual = jnp.abs(final[0] - initial[0] - budget) / jnp.maximum(
        jnp.maximum(initial[0], jnp.abs(budget)), jnp.finfo(vorticity.dtype).tiny
    )
    require_finite(
        "Q2D solve",
        vorticity=vorticity,
        ux=ux,
        uy=uy,
        psi=psi_hat,
        diagnostics=jnp.asarray((*initial, *final, budget_residual, max_courant, divergence)),
    )
    diagnostics = Q2DDiagnostics(
        *(
            float(value)
            for value in (initial[0], final[0], final[1], budget_residual, divergence, max_courant)
        )
    )
    status = (
        "courant_limit_exceeded"
        if diagnostics.max_courant > 1.0
        else "energy_budget_exceeded"
        if diagnostics.energy_budget_residual > problem.energy_budget_tolerance
        else "completed"
    )
    return Q2DResult(
        problem=problem,
        x=jnp.arange(shape[0]) * spacing[0],
        y=jnp.arange(shape[1]) * spacing[1],
        vorticity=vorticity,
        spectrum=omega_hat if mesh is None else _slab_transforms(shape[1], mesh)[3](omega_hat),
        velocity_x=ux,
        velocity_y=uy,
        frame_times=jnp.asarray(frame_steps) * problem.dt,
        vorticity_history=(jnp.stack(frames) if frames else jnp.zeros((0, *shape), dtype=vorticity.dtype)),
        diagnostics=diagnostics,
        status=status,
    )
