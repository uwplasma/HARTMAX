"""Simulate a surface-driven liquid-metal crucible pool with Marangoni shear, arc current, and solute mixing.

Edit the inputs below, then run ``python examples/crucible_pool_example.py``.
The script compares static and rotating surface current/magnetic drives in a grounded crucible with a
free-slip thermocapillary top surface, tracks passive-scalar homogenization, and differentiates the
mixing objective with respect to the drive amplitude.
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

# Inputs: crucible geometry, liquid-metal properties, surface arc drive, and time step.
OUTPUT_DIR = Path("artifacts/examples/crucible_pool")
CELLS = (12, 12, 8)
HALF_WIDTH = 1.0
DEPTH = 0.6
DT = 0.025
STEPS = 40
MARANGONI = -0.35
SCALAR_DIFFUSIVITY = 0.015
CURRENT_AMPLITUDE = 1.8
ROTATION_OMEGA = 2.5


def pool_run(omega: float, amplitude: float | jax.Array, grid: Grid):
    """Advance the crucible pool for ``STEPS`` steps and return the end state and mixing ratio."""
    electric = (
        BoundaryCondition(DIRICHLET),
        BoundaryCondition(DIRICHLET),
        BoundaryCondition(DIRICHLET, upper_kind=NEUMANN),
    )
    flow = ChannelProblem(
        grid,
        (BoundaryCondition(NEUMANN),) * 3,
        viscosity=0.12,
        conductivity=1.0,
        dt=DT,
        magnetic_damping="explicit",
        slip=((False, False), (False, False), (False, True)),
        electric_conditions=electric,
    )
    x, y, z = (jnp.asarray(c) for c in grid.centers)
    xx, yy = x[:, None], y[None, :]
    conditions = (
        thermal_boundary("temperature", 0.0, 0.0),
        thermal_boundary("temperature", 0.0, 0.0),
        thermal_boundary("temperature", 0.0, 0.0, upper_kind="heat_flux", conductivity=0.4),
    )
    problem = ThermalProblem(
        flow,
        conditions,
        specific_heat=1.0,
        thermal_conductivity=0.4,
        reference_temperature=0.0,
        advection="upwind",
        marangoni=MARANGONI,
        scalar_diffusivity=SCALAR_DIFFUSIVITY,
    )

    def spot_profile(t):
        """Gaussian arc footprint rotating at angular speed ``omega``."""
        xc, yc = 0.50 * jnp.cos(omega * t + 0.7), 0.50 * jnp.sin(omega * t + 0.7)
        return jnp.exp(-5.0 * ((xx - xc) ** 2 + (yy - yc) ** 2))

    def current_drive(t):
        """Downward normal current density injected across the free top surface."""
        return boundary_current_faces(grid, "z", upper=-amplitude * spot_profile(t))

    def magnetic_drive(t):
        """Rotating horizontal field plus axial guide field across the melt."""
        bx = -0.8 * jnp.sin(omega * t) * jnp.ones(grid.shape)
        by = 0.8 * jnp.cos(omega * t) * jnp.ones(grid.shape)
        bz = 1.2 * jnp.ones(grid.shape)
        return tuple(Field(b, (CENTER,) * 3, grid) for b in (bx, by, bz))

    def heat_drive(t):
        """Top-layer volumetric heat deposition moving with the arc spot."""
        top_layer = jnp.zeros(grid.shape).at[:, :, -1].set(3.5 * spot_profile(t) / float(grid.widths[2][-1]))
        return Field(top_layer, (CENTER,) * 3, grid)

    step = build_thermal_step(
        problem, dtype=jnp.float64, magnetic_field=magnetic_drive, boundary_current=current_drive
    )
    solute0 = ((x[:, None, None] < -0.2) & (y[None, :, None] < -0.2)).astype(float) * jnp.ones(grid.shape)
    start = initial_thermal_state(problem, 0.0, scalar=solute0)
    final, history = advance_thermal(step, start, heat_drive, STEPS)
    ratio = scalar_variance(final.scalar) / scalar_variance(start.scalar)
    return final, history, ratio


# Run static and rotating drives, evaluate the exact gradient, and save diagnostics.
enable_x64()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
mesh = Grid(
    uniform_faces(CELLS[0], -HALF_WIDTH, HALF_WIDTH),
    uniform_faces(CELLS[1], -HALF_WIDTH, HALF_WIDTH),
    uniform_faces(CELLS[2], 0.0, DEPTH),
)
static_state, static_hist, static_ratio = pool_run(0.0, CURRENT_AMPLITUDE, mesh)
rot_state, rot_hist, rot_ratio = pool_run(ROTATION_OMEGA, CURRENT_AMPLITUDE, mesh)
grad_amp = float(jax.grad(lambda a: pool_run(ROTATION_OMEGA, a, mesh)[2])(jnp.asarray(CURRENT_AMPLITUDE)))

fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), constrained_layout=True)
axes[0].imshow(np.asarray(rot_state.temperature.data[:, :, -1]).T, origin="lower", cmap="inferno")
axes[0].set_title("Top-surface temperature")
axes[1].imshow(np.asarray(rot_state.scalar.data[:, CELLS[1] // 2, :]).T, origin="lower", cmap="viridis")
axes[1].set_title("Midplane solute concentration")
plot_path = OUTPUT_DIR / "crucible_pool.png"
fig.savefig(plot_path, dpi=140)
plt.close(fig)

summary = {
    "static_variance_ratio": float(static_ratio),
    "rotating_variance_ratio": float(rot_ratio),
    "d_variance_ratio_d_amplitude": grad_amp,
    "max_charge_residual": float(jnp.max(rot_hist.charge_residual)),
    "max_mass_residual": float(jnp.max(rot_hist.mass_residual)),
    "plot": plot_path.name,
}
(OUTPUT_DIR / "crucible_pool_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
