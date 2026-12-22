"""Quasi-two-dimensional inductionless MHD on periodic planes."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache, partial
from math import isfinite

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec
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
    ``x_mesh``, a one-axis mesh whose size divides ``nx``, splits the plane into x slabs over its devices.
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
    x_mesh: Mesh | None = field(default=None, kw_only=True)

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
    x = jnp.arange(shape[0], dtype=float) * length[0] / shape[0]
    y = jnp.arange(shape[1], dtype=float) * length[1] / shape[1]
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


def _placed(values, mesh):
    """``values`` split over ``mesh`` along their first axis; a constraint under a trace."""
    if mesh is None:
        return values
    return jax.device_put(values, NamedSharding(mesh, PartitionSpec(mesh.axis_names[0])))


@cache
def _transforms(shape, mesh):
    """The real transform of a plane and the inverse of several; ``shape`` fixes the parity a half plane cannot store.

    On ``mesh`` a plane is x slabs and its half plane is ky slabs: the columns the 2/3 rule keeps, padded to a multiple
    of the devices. Each call takes one all-to-all however many planes it inverts.
    """
    if mesh is None:
        return jnp.fft.rfftn, lambda *hats: tuple(jnp.fft.irfftn(hat, s=shape) for hat in hats)
    axis, kept = mesh.axis_names[0], shape[1] // 3 + 1
    swap = partial(jax.lax.all_to_all, axis_name=axis, tiled=True)

    def forward(slab):
        lines = jnp.pad(jnp.fft.rfft(slab)[:, :kept], ((0, 0), (0, -kept % mesh.size)))
        return jnp.fft.fft(swap(lines, split_axis=1, concat_axis=0), axis=0)

    def inverse(*hats):
        lines = swap(jnp.fft.ifft(jnp.stack(hats), axis=1), split_axis=1, concat_axis=2)
        return tuple(jnp.fft.irfft(lines[..., :kept], n=shape[1]))

    x, ky = PartitionSpec(axis), PartitionSpec(None, axis)
    split = partial(jax.shard_map, mesh=mesh, check_vma=False)  # nothing is replicated
    forward, inverse = split(forward, in_specs=x, out_specs=ky), split(inverse, in_specs=ky, out_specs=x)
    return jax.jit(forward), jax.jit(inverse)


def _flow(omega_hat, eigenvalues, kx, ky):
    """The transforms of the streamfunction and the two velocities."""
    psi_hat = solve_periodic_poisson_spectral(omega_hat, eigenvalues=eigenvalues)
    return psi_hat, 1j * ky * psi_hat, -1j * kx * psi_hat


def _nonlinear(omega_hat, forcing_hat, eigenvalues, kx, ky, dealias, transforms):
    forward, inverse = transforms
    _, *flow = _flow(omega_hat, eigenvalues, kx, ky)
    ux, uy, omega_x, omega_y = inverse(*flow, 1j * kx * omega_hat, 1j * ky * omega_hat)
    return (forcing_hat - forward(ux * omega_x + uy * omega_y)) * dealias


def _step(omega_hat, forcing_hat, eigenvalues, kx, ky, dealias, dt, decay, half_decay, transforms):
    first = _nonlinear(omega_hat, forcing_hat, eigenvalues, kx, ky, dealias, transforms)
    a = half_decay * (omega_hat + 0.5 * dt * first)
    second = _nonlinear(a, forcing_hat, eigenvalues, kx, ky, dealias, transforms)
    b = half_decay * omega_hat + 0.5 * dt * second
    third = _nonlinear(b, forcing_hat, eigenvalues, kx, ky, dealias, transforms)
    c = decay * omega_hat + dt * half_decay * third
    fourth = _nonlinear(c, forcing_hat, eigenvalues, kx, ky, dealias, transforms)
    updated = decay * omega_hat + (dt / 6.0) * (decay * first + 2.0 * half_decay * (second + third) + fourth)
    return (updated * dealias).at[0, 0].set(0.0)


@partial(jax.jit, static_argnames="mesh")
def _measures(omega_hat, forcing, eigenvalues, kx, ky, dt, spacing, viscosity, friction, mesh):
    # Physical-space means are Parseval-exact, so the half plane needs no mode weights.
    hats = _flow(omega_hat, eigenvalues, kx, ky)
    psi, ux, uy, omega = _transforms(forcing.shape, mesh)[1](*hats, omega_hat)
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
    mesh,
):
    transforms = _transforms(forcing.shape, mesh)

    def advance(_index, carry):
        omega, before, budget, max_courant = carry
        updated = _step(omega, forcing_hat, eigenvalues, kx, ky, dealias, dt, decay, half_decay, transforms)
        after = _measures(updated, forcing, eigenvalues, kx, ky, dt, spacing, viscosity, friction, mesh)
        budget += 0.5 * dt * (before[-1] + after[-1])
        return updated, after, budget, jnp.maximum(max_courant, after[-2])

    initial = (omega_hat, measures, budget, max_courant)
    return checkpointed_fori_loop(0, steps, advance, initial, checkpoint_size=checkpoint_size)


@partial(jax.jit, static_argnames="mesh")
def _setup(initial_vorticity, forcing, length, viscosity, friction, dt, mesh=None):
    """Build the real-transform state: full ``x`` axis, non-negative ``y`` half plane."""
    shape, dtype = initial_vorticity.shape, initial_vorticity.dtype
    spacing = (length[0] / shape[0], length[1] / shape[1])
    # A split plane carries only the columns the 2/3 rule keeps.
    half = shape[1] // (2 if mesh is None else 3) + 1
    row = jnp.arange(half, dtype=float)
    across = periodic_poisson_eigenvalues(shape[:1], spacing[:1])
    kx = 2.0 * jnp.pi * jnp.fft.fftfreq(shape[0], d=spacing[0])
    ky = 2.0 * jnp.pi * (row / (spacing[1] * shape[1]))
    # From the row as it is: a slice of a longer one would exchange between devices.
    along = jnp.where(spacing[1] > 0.0, ky**2, jnp.nan)
    # An odd derivative of a real field has no real Nyquist component; ``ifftn(...).real`` dropped it.
    kx = jnp.where(jnp.arange(shape[0]) * 2 == shape[0], 0.0, kx).astype(dtype)[:, None]
    ky = jnp.where(jnp.arange(half) * 2 == shape[1], 0.0, ky).astype(dtype)[None, :]
    ix, iy = jnp.fft.fftfreq(shape[0]) * shape[0], row / shape[1] * shape[1]
    if mesh is not None:  # empty columns fill the last slabs: no eigenvalue, no wavenumber, and masked
        columns = lambda a, fill=0: _placed(jnp.pad(a, (0, -half % mesh.size), constant_values=fill), mesh)  # noqa: E731
        along, ky, iy = columns(along), columns(ky[0])[None, :], columns(iy, shape[1])
    eigenvalues = (across[:, None] + along).astype(dtype)
    forward = _transforms(shape, mesh)[0]
    dealias = (jnp.abs(ix[:, None]) <= shape[0] / 3.0) & (iy[None, :] <= shape[1] / 3.0)
    omega_hat = (forward(initial_vorticity) * dealias).at[0, 0].set(0.0)
    forcing_hat = (forward(forcing) * dealias).at[0, 0].set(0.0)
    decay = jnp.exp(-dt * (viscosity * eigenvalues + friction))
    return omega_hat, forcing_hat, eigenvalues, kx, ky, dealias, decay, spacing


def _evolve(initial_vorticity, forcing, length, viscosity, friction, dt, steps, checkpoint_size, mesh):
    transforms = _transforms(initial_vorticity.shape, mesh)
    omega_hat, forcing_hat, eigenvalues, kx, ky, dealias, decay, _ = _setup(
        _placed(initial_vorticity, mesh), _placed(forcing, mesh), length, viscosity, friction, dt, mesh
    )

    def advance(_index, current):
        return _step(
            current, forcing_hat, eigenvalues, kx, ky, dealias, dt, decay, jnp.sqrt(decay), transforms
        )

    omega_hat = checkpointed_fori_loop(0, steps, advance, omega_hat, checkpoint_size=checkpoint_size)
    return transforms[1](omega_hat, *_flow(omega_hat, eigenvalues, kx, ky)[1:])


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
    x_mesh: Mesh | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return final Q2D fields through a JIT- and autodiff-safe numerical core.

    Array state, forcing, domain lengths, viscosity, Hartmann friction, and
    timestep are differentiable. ``steps`` and ``adjoint_checkpoint_size`` are
    static controls; the default checkpoint schedule retains
    ``O(sqrt(steps))`` trajectory states in reverse mode. State, forcing and
    coefficients use JAX's common real dtype, with at least float32 precision;
    float64 requires enabling JAX x64 before constructing inputs. ``x_mesh`` is :class:`Q2DProblem`'s.
    """
    initial_vorticity, forcing = _state_arrays(
        initial_vorticity, forcing, *length, viscosity, hartmann_friction, dt
    )
    return _evolve(
        initial_vorticity,
        forcing,
        length,
        viscosity,
        hartmann_friction,
        dt,
        steps,
        adjoint_checkpoint_size,
        x_mesh,
    )


def solve_q2d(problem: Q2DProblem) -> Q2DResult:
    """Evolve IFRK4 fields and enforce Courant and normalized energy-budget gates."""

    shape, dtype, mesh = problem.initial_vorticity.shape, problem.initial_vorticity.dtype, problem.x_mesh
    forcing, (forward, inverse) = _placed(problem.forcing, mesh), _transforms(shape, mesh)
    kept = shape[1] // 3 + 1  # the columns the 2/3 rule keeps
    omega_hat, forcing_hat, eigenvalues, kx, ky, dealias, decay, spacing = _setup(
        _placed(problem.initial_vorticity, mesh),
        forcing,
        problem.length,
        problem.viscosity,
        problem.hartmann_friction,
        problem.dt,
        mesh,
    )
    if problem.spectrum is not None:
        padding = ((0, 0), (0, omega_hat.shape[1] - kept))
        omega_hat = jax.device_put(jnp.pad(problem.spectrum[:, :kept], padding), omega_hat.sharding)
    initial = _measures(
        omega_hat,
        forcing,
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
        frames.append(*inverse(omega_hat))
        frame_steps.append(0)
    while completed < problem.steps:
        segment = min(stride, problem.steps - completed)
        omega_hat, final, budget, max_courant = _integrate(
            omega_hat,
            forcing,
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
            frames.append(*inverse(omega_hat))
            frame_steps.append(completed)
    psi_hat, *flow = _flow(omega_hat, eigenvalues, kx, ky)
    vorticity, ux, uy = inverse(omega_hat, *flow)
    # Divergence is a final-field diagnostic; energy and Courant remain checked at every step.
    divergence = jnp.max(jnp.abs(*inverse(1j * kx * forward(ux) + 1j * ky * forward(uy))))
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
        spectrum=jnp.pad(omega_hat[:, :kept], ((0, 0), (0, shape[1] // 2 + 1 - kept))),
        velocity_x=ux,
        velocity_y=uy,
        frame_times=jnp.asarray(frame_steps) * problem.dt,
        vorticity_history=(jnp.stack(frames) if frames else jnp.zeros((0, *shape), dtype=vorticity.dtype)),
        diagnostics=diagnostics,
        status=status,
    )
