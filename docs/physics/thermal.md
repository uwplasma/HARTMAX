# Heat transport

HARTMAX carries heat through a liquid-metal duct while the metal flows. Heat spreads by conduction and
moves with the flow. The electric currents heat the metal (Joule heating), and you can add a heat
source of your own. Warm metal can rise by buoyancy, and the walls can hold a temperature, pass a
heat flux, or conduct and store heat themselves.

```{image} ../_static/thermal_heated_duct.webp
:alt: Heated wall, floor and outlet temperatures of an insulating and a Hunt duct in 3-D as heat enters from one side wall
:align: center
```

[Run a heated duct](../how_to/heated_duct.md) runs a case. The subpages cover [solid walls](thermal/walls.md),
the [developed duct and pipe](thermal/developed.md) and [convection and open ducts](thermal/convection.md).

(thermal-model)=
## Equations and assumptions

The temperature equation, with constant properties, is

$$
\rho_0 c_p\left[\frac{\partial T}{\partial t}+\nabla\cdot(\mathbf u T)\right]
=\nabla\cdot(k\nabla T)+\frac{|\mathbf J|^2}{\sigma}+q,
$$

alongside the inductionless momentum and charge equations of [Equations and
assumptions](equations.md). With buoyancy, the momentum equation gains the force density

$$
\mathbf f_b=-\rho_0\beta\,(T-T_r)\,\mathbf g .
$$

| Symbol | Meaning | Where it is set |
|:--|:--|:--|
| $\rho_0$, $\nu$, $\sigma$ | density, kinematic viscosity, electrical conductivity | `ChannelProblem.density`, `.viscosity`, `.conductivity` |
| $c_p$, $k$ | specific heat, thermal conductivity | `ThermalProblem.specific_heat`, `.thermal_conductivity` |
| $\alpha=k/(\rho_0 c_p)$ | thermal diffusivity | `ThermalProblem.diffusivity`, derived |
| $T_r$, $\beta$, $\mathbf g$ | reference temperature, expansion coefficient, gravity (pointing down) | `.reference_temperature`, `.expansion_coefficient`, `.gravity` |
| $\gamma_T = \partial\gamma/\partial T$, $D_c$ | surface-tension temperature slope, passive-scalar diffusivity | `.marangoni`, `.scalar_diffusivity` |
| $q$ | external heat per unit volume and time | the `heat_source` cell field, or function of time, passed to each step |

The model assumes a small magnetic Reynolds number, an incompressible flow, Fourier conduction with
constant properties, and density that varies only in the buoyancy force. The flow should satisfy
$\max\beta|T-T_r|\ll 1$, which the step reports as `boussinesq_measure` but does not enforce. Joule
heat is $|\mathbf J|^2/\sigma$, the dissipation in the moving fluid, without the Lorentz work that
the laboratory-frame $\mathbf J\cdot\mathbf E$ also holds.

The heat equation leaves out these terms:
- viscous heating. Its Brinkman number $\mu U^2/(k\,\Delta T)$ is about $10^{-8}$ for PbLi at
  0.1 m/s and 100 K. The Joule part of the hydraulic power is $Ha^2$ times larger. The duct design
  example measures both and finds them under $10^{-5}$ of its duty, but this depends on the case;
- radiation, phase change, thermoelectric effects and property variation with temperature.

There is no units flag. A run is SI or nondimensional throughout. `duct_problem` is nondimensional
(half width, density, viscosity and conductivity one), so scale its thermal properties the same way.

(thermal-bcs)=
## Boundary conditions

The temperature is periodic on the same axes as the flow. On any other axis, each end prescribes a
wall temperature or an outward conductive heat flux, and the two ends may differ. The thermal,
mechanical and electrical conditions are independent, so an electrically insulating wall need not be
adiabatic. An inflow-outflow axis takes an inlet temperature, a number or a profile, and no
conductive flux at its outlet, for example
`thermal_boundary("temperature", T_in, upper_kind="heat_flux", conductivity=k)`.

A positive `heat_flux` leaves the fluid at both ends. `thermal_boundary` stores it as the Neumann
derivative that `hartmax.grid.pad` applies, $q/k$ at the lower end and $-q/k$ at the upper.

```{warning}
A heat-flux condition is tied to the conductivity it was built with. After changing
`thermal_conductivity`, rebuild the conditions with `thermal_boundary` and the new $k$, and rebuild
the prepared step. Replacing $k$ alone keeps the old derivative, and so a different heat flux.
```

## Discretization of heat

The temperature lives at the cell centres and the velocity on the faces of the
[staggered grid](numerics/grid.md), and the velocity takes the flow's [time step](numerics/time.md).

(thermal-transport)=
### Heat transport

The transport term is the discrete divergence $D(\mathbf u_f T_f)$ of face fluxes, so it conserves
heat. `ThermalProblem.advection` picks $T_f$ as `"upwind"` (the default), `"van_leer"` or `"off"`.

**Upwind.** Each face carries $u_f T_\mathrm{up}$. A wall face carries no advective heat, a periodic
axis reads its wrap face from its last and first cells, an inlet face brings in the inlet
temperature, and an outlet face takes out the last cell's. Flow returning through an outlet is
boundary data ([open ducts](thermal/convection.md)). On a divergence-free flow it makes no new
extremum beyond the initial, inlet and reservoir temperatures while the Courant number stays below
one. It adds a numerical diffusivity of about $|u|h/2$, so refine a heat-transfer result until it
stops changing.

**Van Leer.** From a cell of width $w$ the face takes $T+\tfrac{w}{2}s$, with $s$ van Leer's mean
$(a|b|+|a|b)/(|a|+|b|)$ of the face gradients on either side.
- The limiter zeroes the slope at any extremum, smooth or kinked, so the order drops below second
  near smooth extrema. The orders quoted here are for a profile without one.
- The face value stays between the values of its two cells, which keeps it bounded on a stretched
  grid. Nothing clips the temperature after a step.
- Faces at an inlet, an outlet and a wall keep their first-order value. The step stays first order
  in time, so the steady convergence does not qualify transient solutions at second order.
- Away from kinks the tested gradients agree with central differences. At a kink
  a derivative need not equal a directional derivative.

On the steady plug flow of the [open duct](thermal/convection.md), the face value converges at order
1.95 and 1.98 over 16, 32 and 64 cells, while upwinding converges at order 0.81 and 0.91.

(thermal-conduction)=
### Conduction, sources and the coupled step

Conduction is implicit. It uses one cell-centred fast-diagonal factorization of
$I-\Delta t\,\alpha L_0$, built under the homogeneous conditions, and enters the boundary data as the
fixed lift $b=L(0)$. The unit shift keeps the operator nonsingular under insulated and periodic
walls, so the step keeps the mean temperature rather than removing it as a gauge.

Joule heat is each face current squared, which `ops.face_average_adjoint` shares between the half
cells on either side. It uses the same face currents as the Lorentz force, and its volume integral is
`core3d.energy_budget(...).joule`. A wall face heats only the fluid's half cell. The dissipation
inside a conducting wall belongs to the wall, and the model leaves it out. In the developed duct the
walls take 56 % at Ha 20 with $c = 0.05$, 76 % at Ha 100, and 43 % at Ha 20 with $c = 0.5$. The heat ledger closes
without that heat.

Buoyancy goes onto the velocity faces by the same averaging as the Lorentz force. The step zeroes it
on wall faces and adds it before the division by density and the projection. While $\beta>0$,
building the problem refuses a component of $\mathbf g$ along a periodic axis, because no periodic
pressure balances its mean and the step does not subtract the mean temperature (ADR 0008, D32).

### A free surface, a driven current and a carried scalar

A wall end can be a flat free surface instead: `Wall(slip=True)`, or `ChannelProblem.slip`. The normal
velocity is zero there and the tangential velocity has no normal gradient. With
`ThermalProblem.marangoni` set to $\gamma_T=\partial\gamma/\partial T$, the surface carries the
thermocapillary stress

$$
\mu\,\partial_n\mathbf u_t=\gamma_T\,\nabla_s T_s ,
$$

with $T_s$ the temperature on the surface. The step applies it as the force density
$\gamma_T\nabla_s T_s/\Delta n$ in the layer of cells under the surface, $\Delta n$ their height. That
is the stress integrated over the control volume, so the viscous operator keeps its homogeneous
condition and its fast solve.

A test compares a free surface with the midplane of a no-slip duct of twice the depth, where symmetry makes
the potential even under a field normal to the plane (no current crosses it) and odd under a field along it
(the plane is at zero potential, as a grounded end). That mirror is a verification device. A real free
surface facing a gas is insulating for any field direction; `grounded=True` on it models an electrode.

A boundary can be an electrode. `Wall(grounded=True)`, or `ChannelProblem.electric_conditions`, holds
the potential at zero on that end: an ideal conductor, which returns any net current, so the periodic
axes beside it are short-circuited. `boundary_current` drives a normal current density through insulating
ends (`core3d.boundary_current_faces` builds it). It must have somewhere to go: a grounded end, or a
zero sum over the boundary. Otherwise the potential problem has no solution and the step refuses it. It
is also refused beside thin, resolved or solid conducting walls, where the closure of a driven current is
not formulated. With a driven current the mechanical balance gains a term: the Lorentz work plus the
Joule heat equals the electrical power $-\sum J_n\phi_s A$ fed in through the driven faces, with
$\phi_s$ the surface potential of Ohm's law. The test of the driven current checks it to round-off.
`core3d.energy_budget` given the same `boundary_current` counts that power in its `wall` term.

`magnetic_field`, `boundary_current` and `heat_source` may be functions of time. RK3 takes each at the
time of each stage. The problem's own `magnetic_field` then acts as a bound: every component of the
field in time stays within the largest magnitude of the static one, which is what the stability limit
of the explicit damping (`magnetic_damping="explicit"`, required here) and the open-circuit axes are
computed from. A field beyond its bound is refused. One that passes it only after the start is caught inside the
run: the step is not finite, `history.finite` is false and the run holds its last finite state. A traced
`boundary_current` that is refused (no grounded end and a nonzero sum, or a current on a grounded or periodic
face) shows the same way.

`core3d.self_field` returns the magnetic field of a driven current: the Biot-Savart integral of the
current that `boundary_current` drives through the fluid at rest, times the permeability of vacuum in
the problem's units. Each face current fills the prism between the two cell centres it joins, and the
current through a boundary face continues straight out to infinity, a lead normal to the wall, so the
whole current is closed. The field of a prism is in closed form. A uniform current through a box is
then an infinite bar, and its field is the exact one (Clem 2009) to round-off on any mesh: that checks
the leads, the prisms of a uniform current cancelling. A current bent from the top to a side wall checks
the prisms, to round-off against Biot-Savart by quadrature over the same prisms and leads. The field
converges at second order (Ampère's law around a loop); $\nabla\times\mathbf B = \mu_0\mathbf J$
differenced cell by cell converges at second order in the mean but more slowly in the largest cell
(orders 1.6 and 1.4 on 8, 16 and 32 cells), as the field has kinks at the planes where the prisms
meet. The field is linear in the current, so build it once, scale it, and add it to the imposed field
as a `core3d.ImposedField`. It is finite everywhere, on faces, edges and walls as well. The cost is
one term per cell and point, the square of the cell count for the whole mesh. A uniform current then
only pinches: its force is a gradient, and the fluid stays at rest to the truncation error, at second
order. A current spreading from a spot drives
a jet away from it, the electro-vortex flow, whose speed in slow flow goes as $\mu_0 I^2$.

`scalar_diffusivity` adds a passive scalar on the fluid cells, `ThermalState.scalar`, carried by the same
fluxes as the heat with no flux through any wall. Its total is conserved to round-off. In an inflow-outflow
duct the inlet value is zero, fixed and not an argument, so the inflow carries none in and the outflow takes
it out.
`thermal.scalar_variance` measures how mixed it is.

```{image} ../_static/thermal_marangoni.webp
:alt: Thermocapillary return flow against its exact profile at three Hartmann numbers; surface flow and solute in a pool stirred by an arc; the solute's variance in time at rest, with a fixed spot and with a moving one
:align: center
```

What the model leaves out decides where it applies:

- **The surface is flat and fixed.** Thermocapillary deflection is of the order of the capillary number
  $|\gamma_T|\Delta T/\gamma$ (Zebib, Homsy and Meiburg 1985), and a current $I$ through a pool of radius
  $R$ and depth $H$ lifts the surface by about $\mu_0 I^2/(2\rho g R^2)$: the kinetic energy of the
  electro-vortex flow it drives spent against gravity (Herreman et al. 2019, eq. 20). The static pinch
  pressure of a current uniform over the section, $\mu_0 I^2/(4\pi^2 R^2)$ on the axis, alone lifts it
  $2\pi^2$ times less. The deflection and the lift must be small against $H$. Melting, solidification
  and the arc's pressure are not modelled.
- **The current's own field is its field at rest.** `core3d.self_field` gives the field of the driven
  current, which the electro-vortex flow needs (Shercliff 1970; Bojarevičs et al. 1989); without it the
  field is the imposed one alone, which holds where that is much the larger of the two, the self-field
  being about $\mu_0 I/(2\pi R)$. The field of the currents the flow induces is left out in either
  case, which needs a small magnetic Reynolds number, and so are instabilities that live on it, the
  Tayler instability among them (Weber et al. 2013).
- **The leads are straight and infinite.** The field inside depends on where the current goes outside.
  In a 2 × 2 × 1 pool with a spot on 16 cells, leads cut at one box height change the field by up to
  14 % of its peak and the curl of the force by 5 %; at three box heights by 3 % and 0.7 %; with no
  leads by 55 %. Real leads that bend within a few box heights need their own field added.
- **A field in time induces nothing.** The currents a changing field induces are left out, which
  needs $\mu_0\sigma\omega R^2\ll1$ and $\sigma\omega B R\ll J$ for a field of frequency $\omega$ beside
  a driven current density $J$. The stirring of a rotating field is that induced current, so this model
  does not give it.
- **The scheme mixes too.** First-order upwind adds the diffusivity $u\,\Delta x\,(1-c)/2$ at Courant
  number $c$ (LeVeque 2002), which the tests reproduce to round-off with the scalar's own diffusivity at
  zero. `advection="van_leer"` keeps the scalar within its bounds, but under the Euler step it steepens a
  smooth profile, so the variance can rise: after one period of a sine on 32 cells at $c=0.25$ it is 1.31
  times its start, where upwind leaves 0.40. In the pool example the variance left with the moving spot
  is 0.74 with `van_leer` and 0.67 with upwind on 16 × 16 × 8 cells, and 0.78 and 0.71 on 32 × 32 × 16.
  The order of its three cases holds on both meshes and with both schemes; the values are not converged.
  A variance used as an objective is meaningful where the scalar's own diffusivity exceeds the scheme's,
  or the mesh is refined until it does.
- **The stress acts in runs in time.** The steady solves carry no temperature, so a free surface there
  is stress-free.

The step is first order and partitioned, with every source taken from the old state $n$:

$$
(I-\Delta t\,\alpha L_0)\,T^{n+1}
=T^n-\Delta t\,D\!\left(\mathbf u^n T^n_f\right)
+\frac{\Delta t}{\rho_0 c_p}\left(q_J^n+q\right)+\Delta t\,\alpha\, b .
$$

The velocity takes the projection step of `core3d.step` with the buoyancy of $T^n$, and one electric
solve gives both the Lorentz force and the Joule heat. A state whose temperature varies only along
gravity stays at rest. In general the step converges at first order in $\Delta t$. That is the default,
`Solver(method="euler")`. `method="rk3"` instead advances the flow and the temperature together through the
three stages of the flow's IMEX scheme, second order in time. Each stage carries its heat with that stage's
velocity, buoyancy and Joule heat, and the ledger closes every step. It takes no solid walls, held flow or open
axis. Under `rk3`, `Solver(cfl=)` holds the step at the smaller of that fraction of the RK3 limit and the
transport's Courant limit; the Euler step refuses `cfl`. A step that ends non-finite is not taken.

(thermal-time-step)=
### Time-step limits

- **Advective Courant number.** It is $\Delta t$ times the largest outgoing volume-flux rate of any
  cell. `validate_thermal_inputs` refuses a start above `advective_cfl_limit`, 0.8 for upwind (inside
  its derived bound of one) and 0.5 for van Leer (a tested range, not a derived bound). Conduction
  alone has no limit. For an evolving flow the validator checks only the start, so compare the
  `advective_cfl` that each step reports with the limit, as `hartmax case.toml` does.
- **Buoyancy Courant number.** The step reports `buoyancy_courant` $=\Delta t\sqrt{\beta|\mathbf g|\,G}$,
  with $G$ the largest absolute face-normal gradient on any face. In the Bénard onset (#252) the critical
  Rayleigh number reads 1675.9 near 0.4 and 1675.6 near 0.025, flat to 0.02 % in the step and 1.9 %
  below 1707.76 on the 16-cell mesh. This calibrates that case only.
  `validate_thermal_inputs(..., buoyancy_courant_limit=...)` refuses a start above a chosen limit.

(thermal-ledger)=
## Diagnostics and the heat ledger

Each step returns a `ThermalDiagnostics` of scalars. The heat ledger is

$$
\underbrace{\frac{\rho_0 c_p}{\Delta t}\sum_P V_P\,(T^{n+1}_P-T^n_P)}_{\texttt{storage\_rate}}
+\texttt{conductive\_heat\_out}+\texttt{advective\_heat\_out}-\texttt{joule\_power}-\texttt{external\_power}
=\texttt{heat\_balance\_residual}.
$$

The step computes it from local increments and the same wall gradients the conduction uses. It
closes to its rounding floor, about $\varepsilon\,\rho_0 c_p\sum V\,|T|/\Delta t$ for temperatures
in kelvin, and with solid walls to PCG's tolerance relative to the step's change.
`advective_heat_out` is the enthalpy carried out through an outlet, less what enters at an inlet or
with a returning flow. `finite` says only that every value is a number. To accept a run, check the
Courant numbers, the residuals (`heat_solve_residual`, `mass_residual`, `charge_residual`) and the
Boussinesq measure.

(thermal-envelope)=
## Supported envelope

- **Geometry.** Cartesian grids, with periodic axes and closed no-slip walls. A polar grid works only
  for the [developed pipe](thermal/developed.md). An inflow-outflow duct carries heat on a held or an
  evolving flow at the kernel level (`ThermalProblem`, `build_thermal_step`), and not through `Problem` or TOML
  ([heat on an open duct](thermal/convection.md)). With momentum transport on, a
  periodic axis needs at least two cells.
- **Walls.** Insulating, thin conducting and resolved electrical walls work, their dissipation outside the fluid.
  A thin wall takes no thermal cells. The temperature lives on the fluid cells unless `walls=` adds
  [solid walls](thermal/walls.md). Solid walls exist in the `ThermalProblem` kernel only. They are not in `Problem`
  or TOML, the RK3 step refuses them, and `hartmax.solve` refuses statistics with them.
- **Precision.** The `dtype` of `build_thermal_step` must be the core's compute dtype.
- **Derivatives** work with respect to anything in the state or the heat source and with respect to
  `backflow_temperature`, not with respect to $k$, $c_p$, $\sigma$, $\Delta t$, the geometry or the
  boundary conditions. Upwinding picks its donor by the sign of each face velocity, so a derivative
  is one-sided where a face velocity is exactly zero or flips sign ([derivatives](numerics/derivatives.md)).
  `build_thermal_step` also accepts a traced forcing, `marangoni` and `boundary_current`, and `hartmax.solve`
  refuses them.
- **Memory.** In reverse mode with `checkpoint=True` (the default), `advance_thermal` keeps one state
  per step. `diagnostics=n` keeps the scalars of every `n`-th step and makes the block of `n` steps
  the checkpoint, with the least memory near $n\approx\sqrt{\text{steps}}$.

A `jax.checkpoint`-wrapped chunk in an outer `lax.scan` does the same, and compiles one copy:

```python
chunk = jax.checkpoint(lambda state: advance_thermal(thermal_step, state, heat, 100, diagnostics=100)[0])

def run(state):  # 5000 steps
    final, _ = jax.lax.scan(lambda s, _: (chunk(s), None), state, None, length=50)
    return objective(final)

gradient = jax.jit(jax.grad(run))(start)
```

The gradient matches the plain run's to round-off (`test_the_checkpointing_recipe_has_the_plain_runs_gradient`).
For 1600 differentiated steps on 32 x 16 x 16 cells, one scan takes 418 MiB and 40 chunks of 40 take 21 MiB.

**Not included.** Thermal cells under a thin electrical wall (ADR 0009 D36); solid walls in the
developed duct; solid walls and inflow-outflow axes from TOML (a run from TOML covers closed ducts);
transport above second order; temperature-dependent properties; and a steady solve of the coupled
equations. A `ThermalProblem` goes through `hartmax.solve` as an unsteady Euler run at its flow's
time step. A closed domain with net heating has no steady temperature. The step's measured
cost is in [Run a heated duct](../how_to/heated_duct.md).

```{toctree}
:hidden:

thermal/walls
thermal/developed
thermal/convection
```
