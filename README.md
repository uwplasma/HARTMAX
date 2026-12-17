# HARTMAX

[![PyPI version](https://img.shields.io/pypi/v/hartmax.svg)](https://pypi.org/project/hartmax/)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](pyproject.toml)
[![License](https://img.shields.io/github/license/uwplasma/HARTMAX)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/uwplasma/HARTMAX/ci.yml?branch=main&label=ci)](https://github.com/uwplasma/HARTMAX/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/readthedocs/hartmax/latest?label=docs)](https://hartmax.readthedocs.io/)

**Differentiable liquid-metal MHD in JAX, for the ducts of fusion blankets.**

| ![Streamwise velocity fluctuations on three faces of a turbulent channel](docs/_static/channel_turbulence_3d.webp) | ![Electric current loops and side-wall jets in a duct leaving a magnet](docs/_static/fringe_currents_3d.webp) |
|---|---|
| Turbulent channel, Re 6667, Ha 30 along the span: streamwise velocity fluctuations, 128³ cells on one GPU (`python scripts/make_showcase_figures.py --only turbulence`). | Duct leaving a magnet, Ha 100 to 0, insulating walls: current loops in the fringe drive jets along the side walls. Inertialess steady solve on 140 × 48 × 48 cells, 30 s on a laptop CPU. |

HARTMAX solves liquid metal flowing through strong magnetic fields. The Hartmann number Ha measures the magnetic
force against the viscous one, and the Hartmann layer is the thin boundary layer, about `a/Ha` thick for a duct of
half-width `a`, that forms on the walls normal to the field (the Hartmann walls). It handles ducts and pipes with insulating or
conducting walls, three-dimensional ducts leaving a magnet, heat transfer through steel walls, and
quasi-two-dimensional (Q2D) vortex dynamics. Steady solves and time runs give reverse-mode gradients, within the
[documented limits](https://hartmax.readthedocs.io/en/latest/getting_started/problem.html#derivatives), so a design
study can take gradients through the solve. It runs on a CPU or a GPU, and [SOLVAX](https://github.com/uwplasma/SOLVAX), a JAX library of
linear and nonlinear solvers, supplies the solvers and implicit derivatives.

![Hunt duct side-layer jets from Ha 20 to 1000](docs/_static/hunt_side_layers.webp)

*The square duct of `examples/hunt_example.py`: conducting Hartmann walls with wall conductance ratio c = 0.05 (wall
conductivity times thickness over fluid conductivity times `a`) and insulating side walls. Left: velocity across the duct at
Ha 20 to 1000. Middle: the cross-section at Ha 1000, with jets along the side walls. Right: the jet's distance from
the side wall against Ha, with a `Ha^{−1/2}` guide through Ha 100.*

## Install and run

HARTMAX needs Python 3.11, 3.12 or 3.13. It was called LMhdX until 2.0: `pip install hartmax` replaces
`pip install lmhdx`, and the [migration guide](https://hartmax.readthedocs.io/en/latest/reference/migration.html)
lists what changed. The 1.x releases stay on PyPI as `lmhdx`.

```console
pip install hartmax            # JAX runs on the CPU; for a GPU follow the JAX installation guide
git clone https://github.com/uwplasma/HARTMAX && cd HARTMAX   # for the examples/ decks and scripts
hartmax examples/hartmann_case.toml
```

The same case from Python:

```python
import hartmax

solution = hartmax.solve(hartmax.duct(100.0, 48, wall_conductance=0.027))
print(float(solution.velocity[0].data.max()))    # peak velocity, about 0.00415
```

`solve` takes a `Problem` and a `Solver`, and a TOML file builds the same objects. The
[first run](https://hartmax.readthedocs.io/en/latest/getting_started/first_run.html) walks through a solve and checks
Hartmann flow between two plates against its exact profile.

## What it does

- **Fully developed ducts and pipes,** with thin or resolved conducting walls and wall stacks in ducts and one thin wall
  in pipes, and meshes chosen from the layer thicknesses `a/Ha` and `a/√Ha` rather than from a cell count.
- **Steady states as roots.** The steady solve is a differentiable root found by conjugate gradients or
  Newton-Krylov, not a march in time.
- **Three-dimensional and open ducts,** with an inlet and an outlet through a field that varies along them, with or
  without inertia (`method="auto"` picks Newton or marching the Runge-Kutta step).
- **Runs in time,** by `Solver(method="euler" | "rk3", dt=, steps=)`. An `Output` writes records, ParaView files and
  a summary, and a later run restarts from them bit for bit. In a periodic mechanical duct you can
  [differentiate a transient response with respect to wall conductance](docs/tutorials/differentiation.md#wall-conductance-and-thickness).
- **Thin-sheet currents.** For a closed duct with one conducting sheet pair, request
  [a second charge solve](docs/physics/numerics/solvers.md#thin-sheet-current-refinement) with
  `hartmax.core3d.face_currents(velocity, problem, refine_wall_current=True)`. This corrects the returned
  potential and currents for that call only. Time stepping is unchanged.
- **Heat transfer,** with conduction through solid walls, Joule heat and Boussinesq buoyancy. The Joule heat of a
  conducting wall is not deposited, and the heat ledger closes without it.
- **A flat free surface** with thermocapillary (Marangoni) stress, a current driven through the boundary into
  grounded electrodes, and a carried scalar to measure mixing.
- **Quasi-two-dimensional flow** with Hartmann-layer friction, by a spectral time step.

## Fully developed ducts and pipes

### Duct flows against an independent reference

- Hartmann profiles at Ha 20, 100 and 300 collapse onto `1 − e^{−ξ}` when plotted against the wall distance in layer
  widths; the points are a spectral solve, the lines are HARTMAX (figure under [Validation](#validation)).
- The flow rate is within 0.45–2.6 % of the reference on a fixed 48² mesh, across insulating walls and wall
  conductance 0.027 and 0.1.
- The error falls with the mesh at about second order from 24 to 40 cells at Ha 20, and levels near 0.55 % at 48
  (right panel of the validation figure). The 2 % line in the middle panel is the test bound for insulating ducts,
  which stay under 0.8 %; the conducting duct at c 0.1, Ha 300 is above it at 2.6 %.
- The reference, [`validation/shercliff.py`](validation/shercliff.py), is Chebyshev collocation of the governing
  system. It shares no operator, mesh or solver with the package, and at zero field it
  returns the analytic Poiseuille maximum `0.29468541`.

### Side layers at blanket-scale Hartmann numbers

`python examples/hunt_example.py` (the figure above the install section):

- Conducting Hartmann walls drive jets in the side layers that carry a growing share of the flow as the field rises.
- The jet moves toward the side wall as the field rises: 0.43, 0.13, 0.040 and 0.028 of the half-width at Ha 20,
  100, 500 and 1000 on 72² cells, against a side-layer thickness that scales as `Ha^{−1/2}`.
- The same steady solver reaches Ha 1000 in the insulating duct, 1.1 % from the spectral reference on a
  wall-resolving 64² mesh.

### Pipes

![Pipe profiles, cross-section and flow rate against Hartmann number](docs/_static/pipe_flow.webp)

*A circular pipe at Ha 0 to 400: radial profiles along and across the field, the cross-section at Ha 400, and the
flow rate at a fixed pressure gradient for Ha 20 to 400 against the Poiseuille value. `python scripts/make_showcase_figures.py --only pipe`, 18 s on a laptop CPU.*

- A polar grid with the metric in `hartmax.grid`, so the same flux-form operators solve a circular pipe. The axis
  needs no condition: the face at `r = 0` has zero area.
- The potential Poisson equation still factorizes exactly: a Fourier transform in the azimuth leaves each mode
  separable in `(r, z)`.
- `Q/A = 1/8` at zero field, the exact Hagen–Poiseuille value, at second order; `Q/A` falls as `Ha^{−1}` once the field takes
  over, as the figure shows.
- Within 0.04–0.32 % of [`validation/pipe.py`](validation/pipe.py) at Ha 0 to 100 (Ha 400 in the figure is not compared), a Fourier–Chebyshev solve on the
  diameter, which removes the axis singularity by construction.

## A duct leaving a magnet

`python examples/fringe_duct_example.py`

- `hartmax.fringe_duct` builds a duct with an inlet and an outlet that runs from a uniform field to no field, using
  the field profile of the Argonne report ANL/FPP/TM-228. Fully developed flow enters; the outlet is open.
- Mass and charge are conserved to round-off. The outputs are the extra pressure drop the fringe causes and its
  derivative with respect to the field strength.
- Inertia is optional (`advection="central"` or `"limited"`). The run then reports whether it reached a steady state
  (`converged`), stalled (`stagnated`) or kept changing (`unsteady`). At interaction parameter 1000 (magnetic force over inertia), inertia adds
  0.4–2.3 % to the extra drop; this is reported, not tested against a bound.
- Only the flow without inertia is covered by tests that must pass. On the Argonne case it agrees within 1 % with a
  simpler HARTMAX model of the core flow at wall conductance 0.1, and within 4–5 % at 0.02. Both are HARTMAX models,
  so this is a consistency check, not validation. The report's 0.0178 is a limit for infinite Ha; HARTMAX's
  extrapolations to that limit land 3–18 % above it. The
  [fringe tutorial](https://hartmax.readthedocs.io/en/latest/tutorials/fringing.html) walks through it.

## Heat transfer

![A liquid-metal layer heated from below, without a field and in a horizontal field](docs/_static/thermal_convection_3d.webp)

*Liquid metal heated from below: Rayleigh number Ra = 10⁴ (buoyancy against diffusion), Prandtl number Pr = 0.1
(viscosity over heat diffusivity) and Chandrasekhar number Q = Ha² = 1000 for the field. Nu, the Nusselt number, is
the heat carried across the layer over what conduction alone carries; the movie starts once both layers exceed 1. Without a field the cells keep rearranging; a horizontal field
leaves rolls along it, as in Burr & Müller (2002). An illustration, not a quantitative result.*

`hartmax.thermal` adds a temperature field to the flow solver: heat conducts, is carried by the flow, is released by
the currents as Joule heat and drives buoyant flow, and every step records the residual of the heat budget. Far down a heated duct
HARTMAX matches the exact Nusselt numbers of rectangular ducts and of Hartmann plates to within 0.35 %, and in a
vertical field it follows Chandrasekhar's tenfold rise of the critical Rayleigh number to within 0.8 %. The
[heat transport pages](https://hartmax.readthedocs.io/en/latest/physics/thermal.html) give each comparison, its
conditions and the command that redraws it.

## Design with gradients

```python
import jax
import hartmax

hartmax.configure(dtype="float64")
problem = hartmax.duct(20.0, 48, flow_rate=4.0)    # Hartmann duct, mean velocity one

gradient = jax.grad(lambda p: hartmax.solve(p).pressure_gradient)(problem)
print(gradient.B.strength)                         # d(pressure gradient) / d(field strength)
```

- One adjoint solve at the root, through the implicit function theorem, not a tape of the iteration.
- Adjoints agree with central differences to 3e-11 in the drive and 1.9e-10 in the field scale on the Ha ≤ 5 test
  ducts, where the test gate is 1e-6.
- A solve that stops short raises, rather than returning a plausible field and a gradient taken away from a root.

## Quasi-two-dimensional turbulence

| ![Decaying quasi-2D MHD turbulence](docs/_static/q2d_turbulence_256.webp) | ![Q2D turbulence snapshots and energy spectrum](docs/_static/q2d_turbulence_poster.webp) |
|---|---|
| Vorticity of decaying quasi-2D turbulence with Hartmann-layer friction, 256², from t = 1 to 6. | The same run: vorticity at t = 0, 2 and 6, and the energy spectrum. |

- Hartmann friction drains energy, and the small vortices give way to fewer, larger ones. The spectrum panel draws `k^{−3}` as a guide line, not a fitted slope.
- Every run checks the energy budget identity.
- `python scripts/make_showcase_figures.py --only q2d` draws both in about 25 s on a laptop CPU;
  `python examples/q2d_turbulence_demo.py` runs 64² for 160 steps.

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

## Performance

![Time per step against problem size, CPU and GPU, both precisions](docs/_static/device_scaling.webp)

*Time per step against problem size for the 3-D core and Q2D, on a 36-core CPU and one RTX A4000 GPU, in both precisions, drawn from
the recorded runs in [`benchmarks/results`](benchmarks/results).*

On one idle RTX A4000 (JAX 0.10.2, matmul precision `highest`, median of 12 timed runs, not rerun on the current
stack) one step of the 3-D core takes:

| 3-D core, one A4000 | 64³ | 128³ | 192³ | 256³ |
|---|---|---|---|---|
| float64-accurate (mixed), ms per step | 2.14 | 17.5 | 69.7 | 166 |
| ns per cell per step | 8.2 | 8.4 | 9.8 | 9.9 |
| true float32, ms per step | 0.515 | 4.84 | 19.3 | 48.0 |
| ns per cell per step | 2.0 | 2.3 | 2.7 | 2.9 |

- 256³ fits on one 16 GB card in every mode. Q2D at 2048² takes 75.9 ms per step in float64 and 16.0 ms in true
  float32.
- One baseline for every speed-up here: the recorded CPU run in `benchmarks/results` (this code on XLA:CPU, 36 cores,
  180 ms per step at 128³ in float64, taken without load control). Against it the GPU's mixed mode is 10.3× faster
  at 128³, and the right panel draws the same ratio at every size. It is not a tuned CPU solver.
- Every number carries an `accepted` flag judged against the precision it was computed in; a run that lost its
  divergence-free constraint is reported, not quoted.
- `python scripts/run_benchmarks.py --output benchmarks/results/mine.json` measures your machine, and
  `python scripts/make_showcase_figures.py --only scaling` redraws the figure. The
  [validation record](https://hartmax.readthedocs.io/en/latest/validation/index.html) has the RK3 channel step and
  CPU timings.

## Validation

![Hartmann layers, flow-rate error and mesh convergence](docs/_static/validation_ladder.webp)

HARTMAX is checked against exact solutions, independent spectral references, experiments and other codes, and its
adjoints against finite differences. The [validation record](https://hartmax.readthedocs.io/en/latest/validation/index.html)
gives every result with its gate, what is still at the research stage, and the measured speed on a CPU and a GPU.

### What is validated, what is research

- **Validated:** Hartmann, Shercliff and Hunt ducts against an independent spectral solve and against analytical
  profiles; the pipe against a second, independent spectral solve over Ha 0 to 100; implicit adjoints against finite
  differences; the steady mechanical power balance within a 1e-10 relative test gate (measured 3.6e-15 insulating and 6.8e-15 at wall
  conductance 0.027, Ha 20 on 32² cells); all eight rows of Smolentsev et al. (2015) Table I (Ha 500 to 15,000), each
  gated on three meshes for a monotone error, an observed order of 1.8–2.2 and a Richardson value within 1.5× its
  measured offset from the analytic column; Q2D decay identities.
- **Research stage:** three-dimensional convective transport (`advection="central"` or `"limited"`) is tested for
  conservation, order and boundedness but not validated against a reference flow; the fringe is gated in the
  inertialess limit only; the ALEX B1/B2 benchmarks are open. What the tests check for heat transport is listed under
  [Heat transfer](#heat-transfer).

### Comparison with other codes

| Comparison | What it establishes | Status |
|---|---|---|
| [`validation/shercliff.py`](validation/shercliff.py) spectral solve | Duct flow rates, insulating and Hunt walls | 0.45–2.6 % at Ha 20 to 300 on 48² cells; 1.1 % at Ha 1000, insulating, 64² |
| [`validation/pipe.py`](validation/pipe.py) spectral solve | Pipe flow rates, insulating and conducting walls, Ha 0 to 100 | independent of the package; 0.04–0.32 % |
| Analytic Hartmann, Shercliff, Hunt and Poiseuille | Profiles and flow rates in every limit that has a closed form | `python examples/hartmann_example.py` |
| FreeMHD (OpenFOAM `epotFoam`), B2 case | Both codes run the frozen B2 inputs ([`validation/freemhd.py`](validation/freemhd.py)); HARTMAX through the inertialess core-flow model | executions gated; the cross-code pressure comparison is reported, not gated |
| [`validation/thermal.py`](validation/thermal.py): exact series, Shah & London (1978), the Graetz expansion, Chandrasekhar (1961) | Developed and entrance Nusselt numbers, magnetoconvection onset | the references are tested against their tables and limits |
| ALEX B1 pipe and B2 square duct experiments | Fringing-field pressure drop | open; specs and digitised references are frozen in [`src/hartmax/data/benchmarks`](src/hartmax/data/benchmarks) |

## Examples

| Command | Physics |
|---|---|
| `hartmax examples/hartmann_case.toml` | Hartmann duct from a TOML file |
| `hartmax examples/heated_duct.toml` | heated duct with buoyancy |
| `python examples/hartmann_example.py` | analytical error, conservation, ParaView/CSV/NPZ output |
| `python examples/hunt_example.py` | conducting walls, side-layer jets |
| `python examples/li_aln_wall_stack_example.py` | explicit wall material layers and interface currents |
| `python examples/fringe_duct_example.py` | duct leaving a magnet, its drop and the drop's field derivative |
| `python examples/open_duct_inertia_example.py` | inertial share of the fringe drop |
| `python examples/crucible_pool_example.py` | pool stirred by an arc on its free surface, and the mixing's gradient |
| `python examples/q2d_turbulence_demo.py` | Q2D vorticity evolution and energy decay |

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
