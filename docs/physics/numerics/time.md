(numerics-time)=
# Time stepping

`hartmax.core3d` advances the three-dimensional flow by a projection step, by implicit Euler or by a three-stage IMEX
Runge-Kutta scheme. The same step marches an open duct to its steady state and carries the heat transport's velocity.
[Code verification](../../validation/verification.md) checks its time accuracy with the field on.

(numerics-projection)=
## The projection step and its two stiffnesses

One fractional step solves for the potential, takes the Lorentz force from the face currents, advances momentum, and
returns the velocity to the discretely divergence-free space by a pressure solve.

The velocity part of the Lorentz force is a damping of rate $\lambda=\sigma B^2/\rho$, which would force
$\Delta t\propto Ha^{-2}$ if left explicit. The step applies it implicitly, as a shift of the conservative face force,

$$
H\mathbf u^{*}+\frac{\Delta t}{\rho}G p=\mathbf b,\qquad D\mathbf u^{*}=0,\qquad
H=(1+\Delta t\,\lambda)I\ \bigl(-\Delta t\,\nu\nabla^2\text{ if implicit}\bigr),
$$

with $\mathbf b$ the old velocity plus the forces. The same $H$ acts on the pressure gradient as on every other force.
So a pressure force in balance with the forcing leaves the fluid at rest to round-off, and the stage's fixed point is
the physical steady state. The pressure solves $D H^{-1} G$ ({ref}`Krylov methods <numerics-krylov>`). A time loop
starts each solve from the last step's pressure, so a steady flow takes 0 to 1 iterations in place of 13.

- **A varying field** takes the largest rate over the cells, because the fast solve needs one shift per component. A
  cell of rate $r$ then updates by $1-\Delta t\,r/(1+\Delta t\,\lambda)$, which lies inside $(0,1]$ wherever
  $r\le\lambda$. A smaller shift, such as the volume mean, would overshoot past $-1$ once
  $\Delta t\,r>2(1+\Delta t\,\lambda)$.
- **Round-off is not a source.** The stage drops the divergence of the predicted velocity whole when its largest cell
  is under $16\epsilon\sum_a\max|u_a|/\Delta x_a$, and solves it whole otherwise: a dropped source leaves at most that
  in any cell, a kept one nothing. Cell by cell, a source near that level kept a one-signed part, which the singular
  pressure solve cannot satisfy. The floor sets the value only: derivatives take the divergence as it is, so the
  tangent of a laminar step is the raw source's, and a NaN reaches the solve and is rejected there. A developed flow
  along a periodic axis (a Hartmann channel's $u_x(z)$, a periodic duct's $u_z(x,y)$ in a transverse field) leaves no
  round-off near the floor, so its stages take no iteration (channel: 16$^3$ to 384$^3$; duct: Ha 20 to 100, 24$^3$
  and 32$^3$ at a stable step, CPU; float64 and float32). The implicit viscous solve keeps a velocity component that
  is uniform along its own periodic axis exactly uniform, and the potential solve keeps a potential whose source is
  uniform along the first periodic axis exactly uniform: along that axis each subtracts the first slice before the
  dense transform and carries it to the constants' mode alone, whose eigenvector is set to $r/|r|$ ($r$ the square
  roots of the axis weights), and restores that mode after the inverse transform without it. The uniform part meets
  the transform as exact zeros and the split is exact in arithmetic, at no measurable cost. The divergence takes the
  difference of the face velocities before it multiplies by the face area wherever that area is constant along its own
  axis (all but a radial face), so a uniform flow differences to exact zeros. The largest stage divergence is then
  zero where the axis's cells are equal to the bit. Where they differ by round-off (`uniform_faces` at 24, 31 or 48
  cells over a length of 2), the metric weights of the Lorentz force leave a few $\epsilon$ times that sum (at most
  3.2 measured), under the floor. Transformed whole, a uniform field came back varying by 7 to 20 $\epsilon$ of its
  largest value along the axis, a divergence of 13 to 44 $\epsilon$ times that sum in a channel and 80 to 870 in a
  duct, on which the stages iterated (36 to 37 a step in RK3 at $256^3$ and $384^3$ in float64). A duct at $\Delta
  t\,\sigma B^2/\rho = 20$ (Ha 100, $\Delta t = 2\times10^{-3}$) is unstable to along-flow variations (a $10^{-10}$
  disturbance grows 14 times a step in RK3, 9.5 in Euler; at $\Delta t = 5\times10^{-4}$ it decays): there the
  round-off of the transforms seeded that growth, so that in float32 the flow lost its divergence-free state within 10
  steps; the exact solve leaves a developed flow on its exact state but does not stabilize the step for a flow that
  varies along the axis. `ChannelProblem` refuses a duct with several cells along its one periodic axis at
  $\Delta t\,\sigma(B^2-B_a^2)/\rho\ge10$ ($a$ the periodic axis): the disturbance decays at 5 and grows 1.1 to 1.7
  times a step at 10 to 20 (RK3, $16^3$). The thin-wall potential solve does not split its periodic axis, so the
  zero-iteration claim is for insulating walls; a Hunt duct's thin Hartmann walls were measured at zero iterations
  with 4 cells along the axis, in float64 and float32 (Ha 20, $c=0.1$).
- **Boundary constraints.** Before it takes any divergence, the step sets the wall-normal velocity to zero on its wall
  faces and makes the duplicated first and last face of a periodic axis equal. Without either, the divergence carries a
  net boundary flux that the pressure cannot remove when every axis is periodic or Neumann.
- **Implicit diffusion.** `ChannelProblem.viscous_factorizations` factorizes
  $(1+\Delta t\,\lambda)I-\Delta t\,\nu\nabla^2$ on the free faces of each axis, so one solve removes both stiff
  terms. Integrating the plane channel to the same accuracy takes 29.0 s with explicit diffusion and 1.9 s with
  implicit diffusion at 16 cells, and 95.1 s against 2.6 s at 32, for errors that agree to three digits.
- **Explicit diffusion** is the default. `ChannelProblem.diffusive_step_limit` reports its limit and does not enforce
  it, so a caller sweeping a parameter sees the constraint instead of a step clipped without warning.

Steady Stokes flow between plates has the exact profile $f(1-y^2)/(2\nu)$. The step reproduces it at measured orders
2.01 and 2.04 over 8, 16 and 32 cells across the channel. The run omits convective transport.

(numerics-rk3)=
## The IMEX Runge-Kutta step

`advance(problem, steps, viscous=problem.viscous_factorizations(RK3), scheme=RK3)` takes a low-storage IMEX
Runge-Kutta scheme. Each of its three stages is the constrained step above. The explicit weights
$(8/15, 5/12, 3/4)$ and carried weights $(0, -17/60, -5/12)$ are those of Spalart, Moser and Rogers (1991). The
damping and the viscous term take an even Crank-Nicolson split of each stage, $(4/15, 1/15, 1/6)$ on the old and on
the new velocity, half the stage's total weight, as in Rai and Moin (1991) and Verzicco and Orlandi (1996).
Spalart, Moser and Rogers split the implicit part unevenly, $(29/96, -3/40, 1/6)$ on the old velocity and
$(37/160, 5/24, 1/6)$ on the new; that pair is also second order but is not the one used here. Transport and the rest of the Lorentz force are explicit, so each stage solves
$H_k\mathbf u+c_k\,\Delta t\,G p/\rho=\mathbf b_k$, $D\mathbf u=0$ exactly. A gradient force at balance leaves the
fluid at rest at every stage (peak speed under $10^{-13}$). `Euler` is the one-stage tableau.

**Stability.** For a shear mode carried by a uniform stream at $kh=\pi/2$ the RK3 amplification per step is
$|g|^2=1-C^4/12+C^6/36$, below one up to $C=\sqrt3$. Forward Euler with the same central flux has $|g|^2=1+C^2$ and
grows at every $C$. Limited transport stays bounded under both.

**Accuracy.** Against the same scheme at 64 steps:

- the Shatrov and Gerbeth manufactured flow (3-D, no slip, tanh-stretched $12^3$, $Re=100$) converges at order 2.30
  and 2.24 for RK3 (Euler 1.01, 1.18);
- an exactly damped shear mode converges at order 2.0 (Euler 1.1);
- the kinetic-energy change of an unsteady inviscid box converges at order 2.76, 2.95 and 2.99 (Euler gains energy);
- the energy budget with drive, Lorentz damping and viscosity closes at order 2.0.

The implicit terms are second order, the Crank-Nicolson limit. The transport alone would be third order. By
self-convergence in $\Delta t$ on $16^3$ cells from a smooth three-dimensional start, the velocity is second order in a
periodic box, a channel and a closed box, with transport on or off and with no field, the explicit Lorentz force or the
implicit shift. With explicit viscosity it is third order in all of them, so the walls and the projection do not lower
it. The pressure and potential a step returns are first order in every case. The pressure is the last stage's,
and the potential is that of the last stage's start. The potential of the step's final velocity is second order.
The start must be discretely divergence-free. Otherwise the first stage's explicit terms see the unprojected field,
and the velocity drops to first order. `project` makes a start divergence-free. The
Orr-Sommerfeld mode of plane Poiseuille flow at $Re=8000$ grows at $2.6626\times10^{-3}$ on $32\times48$ cells against
the tabulated $2.66441\times10^{-3}$.

(numerics-cfl)=
## Step control

`courant_step` takes a fraction of the RK3 limit $C=\sqrt3$. The explicit Lorentz force below is stable while
$\Delta t\,\lambda<2$, and the code checks that bound. RK3 under the implicit shift is bounded too, in
$\beta=\Delta t\,\sigma|\mathbf B|^2/\rho$: the current a potential returns is explicit, and so is the off-diagonal part
of $\sigma(B^2I-\mathbf B\mathbf B^{\mathsf T})/\rho$, since the shift takes only its diagonal. The step's amplification
on a periodic Fourier mode is a 3 × 3 map of the field's direction, the wavevector's and $\Delta t\,\nu k^2$. For a field
along an axis its worst mode is a balanced one across the field, which first grows at $\beta=6.749767$ with
$\Delta t\,\nu k^2=5.670$. In other directions the off-diagonal force can grow sooner; over every direction, wavevector
and diffusion rate the least limit is $\beta=4.828713$, for a field 45° between two axes and a wavevector along it
($\Delta t\,\nu k^2=2.229$). `advance` refuses $\beta\ge6.74976$ for a field along an axis, and $\beta\ge4.8287$ at the
peak $|\mathbf B|^2$ for a field with two or more components or one that varies in space, unless the field lies along
the only axis with more than one cell, where no current returns. A field at 17° within a plane, $(0, 0.6, 2)$, has an
axis's own limit and is held at the oblique one. A duct at $Ha=5$ ran to $10^{12}$ at $\beta=25$; a periodic $8^3$ box
with $\mathbf B=3(0,\sin45°,\cos45°)$ grew from round-off to $2\times10^{9}$ in 100 steps at $\beta=6$, holds a
$10^{-12}$ disturbance for 1000 steps at 4.83 and grows at 4.9. Euler under the shift has no such limit on a
periodic mode, but a duct whose side walls are stretched grows under it: 1.14 times a step at $\beta=2$ and 3.7 at $\beta=5$ on
$16^3$ at $Ha=100$
([issue #389](https://github.com/uwplasma/HARTMAX/issues/389)).
The open-duct march takes the smaller of a Courant step and a
damping step ({ref}`March or Newton <open-ducts-march-newton>`). The heat transport has its own Courant limits on
[Heat transport](../thermal.md).

(numerics-lorentz-shift)=
## What the shift costs a transient

```{image} ../../_static/numerics_shift.webp
:alt: Growth rate of a roll along the field under the implicit shift and the explicit force
:align: center
```

*The growth rate of a convection roll along the field, over its exact rate, as the time step grows. The implicit damping shift slows it, by up to the factor 1 + Δt σB²/ρ, and the explicit Lorentz force keeps the exact rate. Drawn by `python scripts/make_showcase_figures.py --only shift` from `docs/_static/data/thermal_buoyancy.json`.*

The shift is implicit, but the step takes the potential's share of the force, $-\sigma\nabla\phi\times\mathbf B$, from
the old velocity. Where the two balance, the Lorentz force nearly vanishes. That happens in a quasi-two-dimensional
core, or in a convection roll whose axis lies along the field, since the roll's electromotive force is a gradient and
drives no current. There the step reads
$(1+\Delta t\,\lambda)(\mathbf u^{n+1}-\mathbf u^n)=\Delta t\,\mathbf F(\mathbf u^n)$, so the motion evolves
$1+\Delta t\,\lambda$ times too slowly. The shift does not affect a steady state, but it does affect a transient.

- Against the Chebyshev growth rate of `validation.thermal.convection_growth_rate`, a roll along the field at
  $Pr=0.02$, $Ra=2\times10^4$ grows 5, 9 and 17 % too slowly at $\Delta t\,\lambda=0.066$, 0.13 and 0.27, and 34, 50
  and 66 % too slowly at 0.66, 1.3 and 2.7.
- `ChannelProblem(magnetic_damping="explicit")` (`Solver(magnetic_damping=...)` for a run in time) drops the shift and
  takes the whole Lorentz force from the old velocity. That is exact for the balanced motion and first order for the
  damped motion. The same roll then grows at the field-free rate to $10^{-6}$ (`tests/test_core3d.py`).
- In an open flow the shift slows a roll's drift as well as its growth. A roll carried by a plane Poiseuille flow at
  $\Delta t\,\lambda=0.34$, on 18 cells a wavelength, grows 26 % slower and drifts 14 % slower under the shift
  (`docs/_static/data/thermal_buoyancy.json`), so its growth per unit length falls about 13 %.

Steady solves and the open-duct march keep the shift.

(numerics-trajectory)=
## Running the step as one compiled trajectory

`hartmax.core3d` compiles a whole run with `jax.lax.scan`, so the device runs ahead instead of waiting for the host
every step. On a laptop CPU, 200 steps of a 4x16x16 duct take 3.58 s through a host loop and 0.44 s through the scan.
`jax.checkpoint` wraps the step body, so reverse mode keeps one state per step and recomputes each step's interior.
Diagnostics come out as scan outputs, so a run reports its divergence residual and kinetic-energy history without
synchronising mid-trajectory. A test greps the step and loop sources for `float(`, `bool(`, `device_get` and `.item()`,
because one of those inside the loop would serialise the queue.
