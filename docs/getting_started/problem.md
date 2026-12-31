# Problems, solvers and one verb

Every run in HARTMAX is three objects and one function. A `Problem` says what to
solve, a `Solver` says how, and `solve(problem, solver=None, output=None,
start=None)` runs it. An `Output` writes records, ParaView files, a summary and
a log. This page lists what each object holds, so you can build a case no
preset covers.

A preset such as `duct` only fills a `Problem`. The example below solves one at
a set flow rate and differentiates the pressure gradient with respect to the
field strength:

```python
import jax
import hartmax

hartmax.configure(dtype="float64")                 # explicit; importing HARTMAX changes no JAX setting
problem = hartmax.duct(20.0, 48, flow_rate=4.0)    # Hartmann duct, mean velocity one
solution = hartmax.solve(problem)
print(solution.flow_rate, solution.pressure_gradient)

gradient = jax.grad(lambda p: hartmax.solve(p).pressure_gradient)(problem)
print(gradient.B.strength)                       # d(pressure gradient) / d(field strength)
```

```text
4.000000000000002 25.95273925471314
1.0640124579450974
```

`python examples/problem_example.py` runs this with the inputs written out. The
result reports:
- its arrays by name (`solution.fields`, each also an attribute);
- the drive of a periodic duct (`pressure_gradient`) and the flux (`flow_rate`);
- the kernel's `residual`;
- for an unsteady run, the `history`.

## What a Problem holds

| Field | Meaning |
|---|---|
| `grid` | A `hartmax.grid.Grid`; an axis is `hartmax.grid.axis(cells, lower, upper)` with `beta=` (tanh), `ratio=` (geometric), `layer_thickness=` (wall-resolving) or `blend=` (the sine blend of Krasnov, Zikanov and Boeck, `z = a sin(pi xi/2) + (1 - a) xi`). |
| `bc` | One entry per axis: `"periodic"`, `"wall"`, or from `hartmax.problem` `Wall(conductance=, conductivity=, thickness=, layers=, temperature=, heat_flux=, slip=, grounded=)`, `Sides(lower, upper)` or `Open(profile=None)` (inflow at the lower x end, free outflow at the upper). |
| `density`, `viscosity`, `conductivity` | Material properties. |
| `B` | From `hartmax.fields`: `Uniform(bx, by, bz)`, `Fringe`, `Table(path, scale)` and `Func(fn, params)`. |
| `forcing`, `flow_rate` | The body force, or the flux that sets the drive of a periodic Stokes duct or the inlet of an `Open` axis; one of them. A run in time without heat holds `flow_rate` at every step and reports the drive in `pressure_gradient` (each step's in `history["pressure_gradient"]`); a heated run takes a forcing. |
| `advection`, `thermal` | `"off"`, `"central"` or `"limited"` transport; a `Thermal(...)` adds heat transport. |

Each preset has a kernel counterpart for the advanced layer, built from the same code:

| Preset | Kernel object |
|---|---|
| `duct` | `hartmax.core3d.duct_problem`, the preset through `channel_kernel` |
| `fringe_duct` | `hartmax.axial.fringe_duct`, the preset through `channel_kernel` |
| `hartmax.problem.pipe` | `hartmax.pipe.pipe_problem`; both take the mesh of `pipe_grid` |
| `hartmax.problem.q2d` | `hartmax.q2d.make_q2d_case`, which the preset calls |

`channel` is a plane channel at constant bulk velocity and half-width one. It
takes the bulk Reynolds number `re`, or `R = U0 delta / nu` of Boeck, Krasnov
and Zienicke, a wall-normal or spanwise `field`, and the domain of their Table 1
or of Krasnov, Zikanov and Boeck 2011. HARTMAX builds a Hartmann channel, with
the field normal to the walls, and `solve` solves it: the steady drive of
`channel(re=100, ha=10)` converges at second order to the exact open-circuit
value.

`pipe` is a circular pipe of unit radius on a polar grid, axes `(r, theta, z)`,
in the Stokes limit and unit material. Its `bc` is its thin wall at `r = 1`
(`Wall(conductance)`, or `conductivity` and `thickness`, which give
`c = sigma_w t / sigma`, the thin-wall limit with an error of order `t/a`; the
lower end of `r` is the axis) and `"periodic"` on theta and z. The field and the forcing are
Cartesian, z along the pipe: only the transverse field and the axial force act
on the developed flow, so an axial field gives Poiseuille flow and a uniform
transverse force moves nothing. `flow_rate` is the flux through the section, as
for a duct: pi/8 for Poiseuille flow at unit forcing. Divide by the area, pi, for
the mean axial velocity. A resolved wall (`layers`),
a second wall on the axis, other `bc` or another field refuse in one sentence.

## Solvers

`Solver(method=...)` takes one of:

| `method` | What it runs |
|---|---|
| `stokes` | one certified conjugate-gradient solve |
| `newton` | the same with advection on |
| `march` | an open duct with advection on, marched to its steady state instead |
| `euler` | the projection step as one compiled scan, or with `thermal` the heat step |
| `ifrk4` | the Q2D integrator |
| `rk3` | the unsteady step of the three-stage IMEX scheme; with `thermal`, the flow and heat together, without solid walls, a held flow or an open axis |
| `implicit` | named for plan step H2.2; raises until it exists |

`auto` picks `euler` if you give `steps` and `stokes` or `newton` otherwise. On
an open duct with advection it picks `march` while the Courant step of the inlet
flow is at most four damping steps, and `newton` when the Courant step is
longer. `hartmax.axial.method_for` makes this choice, and
`Solver().resolve(problem)` tells you which method it picked. Both methods
reach the same root and derivative to 1e-6.

Three things to know about a `Solver`:

- `tol` is relative to the drive and `Solution.residual` is the absolute norm, so compare the residual with
  `tol` times the drive. A duct's steady residual is measured in the face volumes (its discrete L2 norm, scaled to
  the plain norm on a uniform mesh), so cells thinner than the rest do not dominate it. A steady solve that misses `tol` raises.
  The certificates are relative at every drive size. A periodic duct accepts a residual of 10 `tol` of the drive's
  (its solvers stop at `tol`, and the certificate reads the residual after a second projection), an open duct `tol`
  of its inlet's, and a pipe 1e5 `tol` of the largest drive, cell by cell.
- `solve` applies `Solver.dtype`, which defaults to `"float64"`. For a float32 run pass
  `Solver(dtype="float32")`; `hartmax.configure(dtype="float32")` alone does not give one.
- To refine `duct`, raise `cells`. Left at `None`, `cells_in_layer` is `max(6, cells // 8)`, so above 55 cells each
  layer gets an eighth of the cells and refines with the core at second order (Shercliff's duct at Ha 100: 0.70 %
  at 48 cells, 0.174 % at 96, 0.044 % at 192). A fixed `cells_in_layer` stalls at that layer's error (with 6: 0.43 %
  at 96 cells, 0.35 % at 192), so refine a count you set yourself with `cells`.
- Changed on 2026-12-04: before, `duct` and `fringe_duct` (and a TOML `preset = "duct"`) kept 6 layer cells at any
  `cells`. A script or TOML file with `cells` of 56 or more and no `cells_in_layer` now gets a finer layer mesh and a
  slightly different, more accurate answer. `pipe` likewise puts `max(6, radial // 8)` cells in its layer. To
  reproduce an earlier result, pass `cells_in_layer = 6`.

Each kind of run reads only some options. `solve` refuses any other option set
away from its default, so none is silently ignored. *steady* is a periodic or
open duct or channel under `stokes`, `newton` or `march`; *projection* a run in
time without heat; *heated* a run in time with `Problem.thermal`, under `euler`
or `rk3`; `ThermalProblem` a heated kernel given to `solve` directly, whose flow
is built already; *pipe* a polar `pipe` problem, solved in the Stokes limit.

| option | steady | projection | heated euler | heated rk3 | `ThermalProblem` | `Q2D` | `pipe` |
|---|---|---|---|---|---|---|---|
| `method` | used | used | used | used | used | used | used |
| `dt` | used | used | used | used | used | used | refused |
| `steps` | refused | used | used | used | used | used | refused |
| `tol` | used | refused | refused | refused | refused | refused | used |
| `precision` | used | used | used | used | refused | refused | refused |
| `dtype` | used | used | used | used | used | used | used |
| `checkpoint` | refused | used | used | used | used | refused | refused |
| `history` | refused | used | used | used | used | used | refused |
| `advective_cfl_limit` | refused | refused | used | used | used | refused | refused |
| `buoyancy_courant_limit` | refused | refused | used | used | used | refused | refused |
| `divergence_tolerance` | refused | refused | used | used | used | refused | refused |
| `magnetic_damping` | refused | used | used | used | refused | refused | refused |
| `cfl` | refused | used | refused | used | refused | refused | refused |
| `statistics` | refused | used | used | used | used | refused | refused |

## Sizing a run

A run keeps its fields on one device, so the card sets the largest mesh. The peak device memory per cell, measured on
an RTX A4000 (JAX 0.7.2, `channel` at Re 6667 and Ha 30 with a spanwise field, a two-step run from rest,
peak taken from `memory_stats()` and the 256³ value quoted):

| Step | float64 | float32 |
|---|---|---|
| `euler` | 192 bytes per cell | 92 bytes per cell |
| `rk3` | 289 bytes per cell | 128 bytes per cell |

The values at 192³ and 256³ agree within 8 %. At 128³ they are up to 50 % higher, because fixed buffers weigh more, so
use the table from about 128³ up. A cube of `n³` cells needs about `n³` times the bytes per cell; leave 10 % of the
card for the compiler and for what the host copies back. The largest cube that fits, rounded down to a multiple of 10
(ADR 0014: 512³ in float64 fits a 40 GiB card, 768³ in float32 takes 97 % of it with no margin; GiB is 2³⁰ bytes):

| Card | `euler` float64 | `euler` float32 | `rk3` float64 | `rk3` float32 |
|---|---|---|---|---|
| 16 GiB | 430³ | 550³ | 370³ | 490³ |
| 24 GiB | 490³ | 630³ | 430³ | 560³ |
| 40 GiB | 580³ | 740³ | 510³ | 670³ |

Wall layers, a heated run, an `Output` with statistics and a derivative through the run add arrays and are not in
these numbers: measure a short run of the real problem with `jax.devices()[0].memory_stats()["peak_bytes_in_use"]`
before a long one.

## Derivatives

You can differentiate with respect to:
- the `forcing` and the `flow_rate`;
- the field amplitude (`Uniform.strength`, `Fringe.strength`, `Table.scale`);
- the Q2D state and coefficients;
- a heat source and an initial temperature;
- the numbers of a conducting `Wall`: its conductance, or conductivity and
  thickness, and those of its layers (see
  [differentiation](../tutorials/differentiation.md)).

HARTMAX computes them through the implicit derivative of the steady solve, at
about the cost of one more solve. The grid, boundary kinds, which walls
conduct, scheme names and the direction of a uniform field are static, and so
are material properties outside the run in time below. A traced one raises an
error instead of returning a zero. Trace a uniform field through
`Uniform(strength=..., direction=...)`. `Uniform(bx, by, bz)` takes a traced
component only when the field lies along that component's axis, as in
`Uniform(0.0, b, 0.0)`, so a tilted field scaled by a traced `b` takes the
`strength=b` form too. HARTMAX builds the factorizations on
the host from the primal values, so differentiate with `jax.grad` outside
`jit`, or close over the problem and `jit` the objective.

In a time run of `hartmax.solve`, the projection solver accepts a traced field amplitude. A heated run
requires concrete forcing and field amplitude and differentiates in the heat source and the initial
temperature. Its derivative in a wall number is NaN, as in an open duct and an advective steady solve. A
mechanical run in time of a periodic duct differentiates a positive thin-wall conductance
([differentiation](../tutorials/differentiation.md)). For Q2D, the state and coefficients can be
differentiated. The thermal kernel `build_thermal_step` accepts a traced `ChannelProblem.forcing`, `marangoni`
and `boundary_current`, but `hartmax.solve` refuses a traced `marangoni`, `specific_heat` or other `Thermal`
number.

The list above holds for the steady solve of a periodic duct. Other runs refuse some of it. A run in time
refuses a traced forcing. A heated run also refuses a traced field amplitude and `flow_rate`. An open duct
with advection refuses a traced `flow_rate`, an open duct refuses a traced forcing, and an open duct under
`jit` or `vmap` refuses a traced field strength. Viscosity, density and conductivity are static, except in a
fixed-step mechanical run of a periodic Stokes duct from rest, which differentiates positive values of each
([differentiation](../tutorials/differentiation.md)).

One limit on an `Open` axis: the derivative with respect to the field amplitude holds the inlet profile at its
solved value. The inlet is the developed flow in the field at the inlet, so it does follow the amplitude, and the
derivative leaves that part out. On a short fringe duct (upstream length 2 half-widths, Ha 10) the pressure drop's
derivative is 1.1e-3 below a finite difference of the whole solve, and equal to one with the inlet held to 4e-10.
A longer upstream length makes the difference smaller.

A thermal run supports forward Jacobians and second derivatives: `jax.jacfwd`, `jax.hessian` and
Hessian-vector products such as `jax.jvp` of `jax.grad`.
See [derivatives of a run in time](../physics/numerics/derivatives.md).
