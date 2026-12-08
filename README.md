# HARTMAX

[![PyPI version](https://img.shields.io/pypi/v/hartmax.svg)](https://pypi.org/project/hartmax/)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](pyproject.toml)
[![License](https://img.shields.io/github/license/uwplasma/HARTMAX)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/uwplasma/HARTMAX/ci.yml?branch=main&label=ci)](https://github.com/uwplasma/HARTMAX/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/readthedocs/hartmax/latest?label=docs)](https://hartmax.readthedocs.io/)

**Differentiable liquid-metal MHD in JAX, for the ducts of fusion blankets.**

| ![Streamwise velocity fluctuations on three faces of a turbulent channel](docs/_static/channel_turbulence_3d.webp) | ![Electric current loops and side-wall jets in a duct leaving a magnet](docs/_static/fringe_currents_3d.webp) |
|---|---|
| Turbulent channel, Re 6667, Ha 30 along the span: streamwise velocity fluctuations, 128³ cells, five minutes on one A100 GPU. | Duct leaving a magnet, Ha 100 to 0, insulating walls: current loops in the fringe drive jets along the side walls. Inertialess steady solve on 140 × 48 × 48 cells, 30 s on a laptop CPU. |

HARTMAX solves liquid metal flowing through strong magnetic fields. It handles ducts and pipes with insulating or
conducting walls, three-dimensional ducts leaving a magnet, heat transfer through steel walls, and
quasi-two-dimensional vortex dynamics. Steady solves and time runs give reverse-mode gradients, within the
[documented limits](https://hartmax.readthedocs.io/en/latest/getting_started/problem.html#derivatives), so a design
study can take gradients through the solve. It runs on a CPU or a GPU, and [SOLVAX](https://github.com/uwplasma/SOLVAX) supplies
the solvers and implicit derivatives.

![Hunt duct side-layer jets from Ha 20 to 1000](docs/_static/hunt_side_layers.webp)

## Install and run

HARTMAX needs Python 3.11, 3.12 or 3.13. It was called LMhdX until 2.0: `pip install hartmax` replaces
`pip install lmhdx`, and the [migration guide](https://hartmax.readthedocs.io/en/latest/reference/migration.html)
lists what changed. The 1.x releases stay on PyPI as `lmhdx`.

```console
pip install hartmax            # JAX runs on the CPU; for a GPU follow the JAX installation guide
hartmax examples/hartmann_case.toml
```

The same case from Python:

```python
import hartmax

solution = hartmax.solve(hartmax.duct(100.0, 48, wall_conductance=0.027))
print(float(solution.velocity[0].data.max()))
```

`solve` takes a `Problem` and a `Solver`, and a TOML file builds the same objects. The
[first run](https://hartmax.readthedocs.io/en/latest/getting_started/first_run.html) walks through a solve and checks
Hartmann flow between two plates against its exact profile.

## What it does

- **Fully developed ducts and pipes,** with thin or resolved conducting walls and wall stacks, and meshes chosen from
  the layer thicknesses `a/Ha` and `a/√Ha` rather than from a cell count.
- **Steady states as roots.** The steady solve is a differentiable root found by conjugate gradients or
  Newton-Krylov, not a march in time.
- **Three-dimensional and open ducts,** with an inlet and an outlet through a field that varies along them, with or
  without inertia (`method="auto"` picks Newton or marching the Runge-Kutta step).
- **Runs in time,** by `Solver(method="euler" | "rk3", dt=, steps=)`. An `Output` writes records, ParaView files and
  a summary, and a later run restarts from them bit for bit.
- **Heat transfer,** with conduction through solid walls, Joule heat and Boussinesq buoyancy.
- **A flat free surface** with thermocapillary (Marangoni) stress, a current driven through the boundary into
  grounded electrodes, and a carried scalar to measure mixing.
- **Quasi-two-dimensional flow** with Hartmann-layer friction, by a spectral time step.

## Running in parallel

A study of many cases is an ensemble. `hartmax.ensemble(run, members)` runs `run` on every member as one compiled
program, with the members split over every device the process sees:

```python
import jax.numpy as jnp
import hartmax
from hartmax.fields import Uniform

hartmax.configure(dtype="float64")  # before the first array; members are built in the solver's dtype
base = hartmax.channel(R=500, ha=20, cells=(32, 32, 32))
solver = hartmax.Solver(method="rk3", dt=0.02, steps=20, dtype="float64")

def run(ha):  # the preset's field strength is Ha times the square root of the viscosity
    field = Uniform(strength=ha * base.viscosity**0.5, direction=(0.0, 0.0, 1.0))
    return hartmax.solve(base.replace(B=field), solver).velocity[0].data

velocities = hartmax.ensemble(run, jnp.linspace(10.0, 30.0, 8, dtype=jnp.float64))  # a Hartmann sweep, one program
```

Members may differ in their start, heat source, Q2D state and coefficients, and the strength of a uniform field;
members that differ in mesh or material, or in the drive of a run in time, are refused. The answers match a loop over
`hartmax.solve` to round-off, and `jax.grad` passes through. Define `run` once, outside any loop: its compiled
program is kept while it lives and while what it reads is unchanged. `base` and `solver` above are read from
globals; reassigning either, or changing an attribute of an object `run` reads, traces again on the next call,
where `jax.jit` of the same function would return the old answer. An array changed in place is not seen. The options,
with the
[measurements](https://hartmax.readthedocs.io/en/latest/how_to/parallel.html):

- **One device:** `devices=1`, a plain `jax.vmap`. Small members fill a device better together. Every member is mapped
  at once, so `chunk=k` bounds the memory to `k` members at a time: 16 members of a 48³ float64 channel peaked at
  2.4 GB on one CPU, 1.5 GB with `chunk=4` and 0.8 GB with `chunk=1`, for 1.2× and 1.8× the time.
- **The devices of one node, the default:** one process. On four A100-40GB cards a 16-member sweep of a Stokes-limit
  channel at 64³ in float64 runs at 0.98 of four times one card's speed.
- **Several nodes:** one process per node, each running its share of the members on its own cards, launched by
  `srun -N 4 --ntasks-per-node=1 --gpus-per-node=4 python sweep.py`; 64 members of that channel run at 0.90 on 16 cards.
- **One large run** stays on one device: 512³ in float64 and 768³ in float32 fit a 40 GB card. Sharding one run's
  arrays over four cards ran at 0.18–0.36 efficiency, so HARTMAX does not split a run.

Each process starts in about 8 s with a warm compilation cache and 12.5 s cold (A100, 64³), so the time to the
answer for 64 members of 1000 steps reaches 0.69, 0.67 and 0.48 of one card's speed on 1, 2 and 4 nodes. On a cluster
set `HARTMAX_COMPILATION_CACHE` to one directory on scratch shared by every job; a short warm-up job of the same
shape (members per device and steps) fills it. Members too small to fill a card (32³, or few per card) and float32
scale at 0.6–0.8.

## Validation

![Hartmann layers, flow-rate error and mesh convergence](docs/_static/validation_ladder.webp)

HARTMAX is checked against exact solutions, independent spectral references, experiments and other codes, and its
adjoints against finite differences. The [validation record](https://hartmax.readthedocs.io/en/latest/validation/index.html)
gives every result with its gate, what is still at the research stage, and the measured speed on a CPU and a GPU.

## Examples

| Command | Physics |
|---|---|
| `hartmax examples/hartmann_case.toml` | Hartmann duct from a TOML file |
| `hartmax examples/heated_duct.toml` | heated duct with buoyancy |
| `python examples/hunt_example.py` | conducting walls, side-layer jets |
| `python examples/fringe_duct_example.py` | duct leaving a magnet, its drop and the drop's field derivative |
| `python examples/open_duct_inertia_example.py` | inertial share of the fringe drop |
| `python examples/crucible_pool_example.py` | pool stirred by an arc on its free surface, and the mixing's gradient |
| `python examples/q2d_turbulence_demo.py` | Q2D vorticity evolution and energy decay |

Each script except `crucible_pool_example.py` has a deck that `hartmax` runs, with the same stem (`hunt_example.toml` for `hunt_example.py`); `hartmann_example.py` uses `hartmann_case.toml` and `heated_duct_example.py` uses `heated_duct.toml`. Where a deck is one run of its script, its first comment says so.
The Q2D solve can distribute its vorticity field and Fourier transforms across devices or Slurm nodes. See
[Several devices and nodes](https://hartmax.readthedocs.io/en/latest/getting_started/install.html#several-devices-and-nodes).

[`examples/catalog.toml`](examples/catalog.toml) lists each example's parameters and evidence status, and
`python scripts/make_showcase_figures.py` regenerates the figures.

## Documentation

The [documentation](https://hartmax.readthedocs.io/) has
[getting started](https://hartmax.readthedocs.io/en/latest/getting_started/install.html) guides, step-by-step
[tutorials](https://hartmax.readthedocs.io/en/latest/tutorials/fully_developed.html), the
[equations and numerical methods](https://hartmax.readthedocs.io/en/latest/physics/numerics.html), the
[validation](https://hartmax.readthedocs.io/en/latest/validation/index.html) record and the
[API reference](https://hartmax.readthedocs.io/en/latest/reference/api.html).

## Citing

If you use HARTMAX in published work, cite the release you used and the benchmark sources your case relies on.
[CITATION.cff](CITATION.cff) holds the details, GitHub's "Cite this repository" button exports them, and the
[references page](https://hartmax.readthedocs.io/en/latest/reference/bibliography.html) has a BibTeX entry.

## Contributing

Install for development with `pip install -e ".[dev,docs]"`, then run the tests for your changes with
`python scripts/run_full_test_suite.py --changed-from HEAD`. [CONTRIBUTING.md](CONTRIBUTING.md) describes the
workflow, and the [plan](plan.md) shows what is in progress. Questions and bug reports go to the
[issue tracker](https://github.com/uwplasma/HARTMAX/issues). The code was LMX before 1.5 and LMhdX from 1.5
to 1.12; `import lmhdx` and `import lmx` are now `import hartmax`.
