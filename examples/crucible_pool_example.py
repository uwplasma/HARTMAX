"""Stir a liquid-metal pool with an arc on its surface, and differentiate the mixing with respect to the current.

Edit the inputs below, then run ``python examples/crucible_pool_example.py``.
A current enters through a spot on the flat free surface of a grounded crucible in a uniform axial field, and
heats the surface there. The surface tension gradient and the Lorentz force stir the pool, and a solute that
starts in one corner spreads. The script compares the pool at rest, a fixed spot and a spot moving in a circle
by the variance of the solute, and takes the gradient of that variance with respect to the current.

The model is the one of ``docs/physics/thermal.md``: the surface stays flat, and the field is the imposed one,
without the field of the injected current itself. The variance also falls by the diffusion of the advection
scheme, which the validation page measures.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from hartmax import enable_x64
from hartmax.core3d import ChannelProblem, boundary_current_faces
from hartmax.grid import CENTER, DIRICHLET, NEUMANN, BoundaryCondition, Field, Grid, uniform_faces
from hartmax.thermal import (
    ThermalProblem,
    advance_thermal,
    build_thermal_step,
    initial_thermal_state,
    scalar_variance,
    thermal_boundary,
)

# Inputs: the crucible, the metal, the arc and the time step, in units of the half width and the viscous time.
OUTPUT_DIR = Path("artifacts/examples/crucible_pool")
CELLS = (16, 16, 8)
HALF_WIDTH = 1.0
DEPTH = 0.6
DT = 0.02
STEPS = 100
VISCOSITY = 0.05
AXIAL_FIELD = 1.5
MARANGONI = -0.35  # surface tension falls with temperature: the surface flows away from the spot
SCALAR_DIFFUSIVITY = 0.002
CURRENT = 1.8  # peak current density of the spot
SPOT_RADIUS = 0.5  # of the circle the spot moves on
SPOT_SPEED = 2.5  # angular


def pool_run(current: float | jax.Array, speed: float, marangoni: float, grid: Grid):
    """Advance the pool for ``STEPS`` steps and return the end state, the history and the variance left."""
    grounded = BoundaryCondition(DIRICHLET)
    flow = ChannelProblem(
        grid,
        (BoundaryCondition(NEUMANN),) * 3,
        viscosity=VISCOSITY,
        conductivity=1.0,
        magnetic_field=(0.0, 0.0, AXIAL_FIELD),
        dt=DT,
        slip=((False, False), (False, False), (False, True)),
        electric_conditions=(grounded, grounded, BoundaryCondition(DIRICHLET, upper_kind=NEUMANN)),
    )
    cold = thermal_boundary("temperature", 0.0, 0.0)
    problem = ThermalProblem(
        flow,
        (cold, cold, thermal_boundary("temperature", 0.0, 0.0, upper_kind="heat_flux", conductivity=0.4)),
        specific_heat=1.0,
        thermal_conductivity=0.4,
        reference_temperature=0.0,
        advection="van_leer",
        marangoni=marangoni,
        scalar_diffusivity=SCALAR_DIFFUSIVITY,
    )
    x, y = jnp.asarray(grid.centers[0])[:, None], jnp.asarray(grid.centers[1])[None, :]

    def spot(t):
        """The arc's footprint on the surface, a Gaussian whose centre moves on a circle."""
        xc, yc = SPOT_RADIUS * jnp.cos(speed * t + 0.7), SPOT_RADIUS * jnp.sin(speed * t + 0.7)
        return jnp.exp(-5.0 * ((x - xc) ** 2 + (y - yc) ** 2))

    def arc_current(t):
        """The current density entering through the surface, downwards."""
        return boundary_current_faces(grid, "z", upper=-current * spot(t))

    def arc_heat(t):
        """The arc's heat, deposited in the surface layer of cells."""
        layer = jnp.zeros(grid.shape).at[:, :, -1].set(3.5 * spot(t) / float(grid.widths[2][-1]))
        return Field(layer, (CENTER,) * 3, grid)

    step = build_thermal_step(problem, dtype=jnp.float64, boundary_current=arc_current)
    corner = (jnp.asarray(grid.centers[0])[:, None, None] < -0.2) & (y[:, :, None] < -0.2)
    start = initial_thermal_state(problem, 0.0, scalar=corner * jnp.ones(grid.shape))
    final, history = advance_thermal(step, start, arc_heat, STEPS)
    return final, history, scalar_variance(final.scalar) / scalar_variance(start.scalar)


# Run the pool at rest, with a fixed spot and with a moving one; differentiate; save a figure and a summary.
enable_x64()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
mesh = Grid(
    uniform_faces(CELLS[0], -HALF_WIDTH, HALF_WIDTH),
    uniform_faces(CELLS[1], -HALF_WIDTH, HALF_WIDTH),
    uniform_faces(CELLS[2], 0.0, DEPTH),
)
_, _, rest_left = pool_run(0.0, 0.0, 0.0, mesh)
_, _, fixed_left = pool_run(CURRENT, 0.0, MARANGONI, mesh)
moving, record, moving_left = pool_run(CURRENT, SPOT_SPEED, MARANGONI, mesh)
gradient = jax.grad(lambda c: pool_run(c, SPOT_SPEED, MARANGONI, mesh)[2])(jnp.asarray(CURRENT))

fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), constrained_layout=True)
box = (-HALF_WIDTH, HALF_WIDTH, -HALF_WIDTH, HALF_WIDTH)
shown = axes[0].imshow(
    np.asarray(moving.temperature.data[:, :, -1]).T, origin="lower", cmap="inferno", extent=box
)
fig.colorbar(shown, ax=axes[0], label="temperature")
axes[0].set(title="Surface temperature", xlabel="x", ylabel="y")
shown = axes[1].imshow(np.asarray(moving.scalar.data[:, :, -1]).T, origin="lower", cmap="viridis", extent=box)
fig.colorbar(shown, ax=axes[1], label="concentration")
axes[1].set(title="Surface solute", xlabel="x", ylabel="y")
plot_path = OUTPUT_DIR / "crucible_pool.png"
fig.savefig(plot_path, dpi=140)
plt.close(fig)

summary = {
    "variance_left_at_rest": float(rest_left),
    "variance_left_fixed_spot": float(fixed_left),
    "variance_left_moving_spot": float(moving_left),
    "d_variance_left_d_current": float(gradient),
    "peak_speed": max(float(jnp.max(jnp.abs(u.data))) for u in moving.velocity),
    "max_charge_residual": float(jnp.max(record.charge_residual)),
    "max_mass_residual": float(jnp.max(record.mass_residual)),
    "plot": plot_path.name,
}
(OUTPUT_DIR / "crucible_pool_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
