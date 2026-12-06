"""A heated duct with buoyancy and Joule heating: the Python pair of ``heated_duct.toml``.

Edit the inputs below, then run ``python examples/heated_duct_example.py``.
"""

import hartmax
from hartmax import Problem, Solver
from hartmax.fields import Uniform
from hartmax.grid import Grid, axis
from hartmax.problem import Sides, Thermal, Wall

# Inputs: the field, the cells across the duct, the drive and the time stepping.
HARTMANN_FIELD = 10.0
CELLS = 8
FORCING = 1.0
DT = 2.0e-3
STEPS = 40
UPPER_HEAT_FLUX = 1.0
HEAT_SOURCE = 0.5

# Set up the problem: periodic along x, insulated side walls, a heat flux through the upper wall.
hartmax.configure(dtype="float64")
problem = Problem(
    Grid(axis(1, 0.0, 1.0), axis(CELLS, -1.0, 1.0), axis(CELLS, -1.0, 1.0)),
    bc=dict(
        x="periodic",
        y=Wall(heat_flux=0.0),
        z=Sides(Wall(heat_flux=0.0), Wall(heat_flux=UPPER_HEAT_FLUX)),
    ),
    B=Uniform(0.0, HARTMANN_FIELD, 0.0),
    forcing=(FORCING, 0.0, 0.0),
    thermal=Thermal(
        1.0, 0.05, 0.0, expansion_coefficient=0.02, gravity=(0.0, 0.0, -1.0), heat_source=HEAT_SOURCE
    ),
)

# Run: the time loop of the thermal duct.
print(f"Heated duct, {CELLS} x {CELLS} cells, {STEPS} steps of {DT:g}...", flush=True)
solution = hartmax.solve(problem, Solver(dt=DT, steps=STEPS))
print(f"mean temperature after {STEPS} steps: {float(solution.temperature.data.mean()):.6g}", flush=True)
