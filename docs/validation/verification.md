# Code verification

Verification asks whether LMhdX solves its equations correctly: refine the mesh, and the error against a known
solution must fall at the scheme's design order. (Validation, on the other pages, asks whether those equations
describe the flow.)

This page checks the step every run in time takes, `lmhdx.thermal.build_thermal_step`, against solutions that share
none of its operators: a manufactured solution for each term and for all of them at once. **Every term converges at
second order in space. The step is first order in time, and with the explicit Lorentz force its time error does not
grow with the field.**

## Run it

One term, conduction, on two meshes (about 4 s on a laptop CPU):

```python
import numpy as np

from validation.verification import manufactured_run

coarse, fine = (manufactured_run("conduction", cells)["rms"]["T"] for cells in (16, 32))
print(f"RMS error {coarse:.2e} on 16 cells, {fine:.2e} on 32: order {np.log2(coarse / fine):.2f}")
# RMS error 1.29e-03 on 16 cells, 3.51e-04 on 32: order 1.88
```

`validation/verification.py` holds every case in `TERMS`. `tests/test_steady.py` runs each one on 16 and 32 cells
and the coupled case in space and in time; three single terms run on every pull request and the rest on the slow
tier.

## Each term on its own

**Method.**
- Each manufactured solution is a smooth velocity, temperature and, where tested, pressure.
- Its source is the residual of the continuous equations, taken at the step's old time, as the step takes its
  forcing. Only the term under test is on, besides the time derivative and the incompressibility the step always
  enforces.
- The meshes have $N$ = 8, 16, 32 and 64 cells along $x$ and $z$ (128 for the cases with two cells along $y$), and
  half as many along $y$.
- The time step falls as $h^2$ from 0.01 at $N=8$, so that a first-order time error falls with the mesh too.
- The errors, exact less computed, are taken at $t=0.2$ on every velocity face or cell, in $L_\infty$ and RMS.

The field lies along $y$. A flow invariant along it has the electromotive force $B\nabla\psi$, which the potential
$B\psi$ cancels: it carries no current. A flow with no vorticity along it carries $\sigma\mathbf u\times\mathbf B$.
Both vanish with their normal derivatives at the walls $z=\pm1$, so the potential and current are exact, conducting
walls included.

The observed orders on the finest pair of meshes, from the loop above run to those sizes (the tests hold the orders
between 16 and 32 cells):

| Term | Tested | Field | $L_\infty$ | $L_2$ |
|:--|:--|:-:|--:|--:|
| Momentum advection | $(\mathbf u\cdot\nabla)\mathbf u$, limited, triply periodic | $u_x$ | 1.76 | 2.07 |
| Viscous diffusion | $\nu\nabla^2\mathbf u$, no-slip walls | $u_x$ | 1.85 | 1.96 |
| Pressure gradient | $-\nabla p/\rho$, a manufactured pressure | $p$ | 1.96 | 2.00 |
| Lorentz force, balanced part | $\mathbf j=\sigma(-\nabla\phi+\mathbf u\times\mathbf B)=\mathbf 0$ | $u_x$ | 1.93 | 1.99 |
| Lorentz force, damped part | $\mathbf j\times\mathbf B/\rho=-(\sigma B^2/\rho)\,\mathbf u_\perp$ | $u_x$ | 1.98 | 1.98 |
| Lorentz force with conducting walls | $\nabla\cdot(\sigma\nabla\phi)=\nabla\cdot(\sigma\,\mathbf u\times\mathbf B)$ | $u_x$ | 1.93 | 1.94 |
| Buoyancy | $-\beta\,(T-T_{\mathrm r})\,\mathbf g$, the exact velocity zero | $u_z$ | 1.99 | 1.99 |
| Heat conduction | $\kappa\nabla^2T$, isothermal walls | $T$ | 1.84 | 1.97 |
| Heat advection | $\mathbf u\cdot\nabla T$, van Leer, triply periodic | $T$ | 1.36 | 2.08 |
| Joule heating | $\lvert\mathbf j\rvert^2/(\sigma\rho c_p)$ of a held flow | $T$ | 1.93 | 1.99 |
| Conjugate conduction | $\nabla\cdot(k\nabla T)$, $[T]=[k\,\partial_zT]=0$ at the walls | $T$ | 1.94 | 2.00 |
| All terms together | conducting walls | $u_x$ | 1.93 | 2.01 |

- Every term converges at second order in RMS. Heat advection's $L_\infty$ order of 1.36 is the van Leer limiter
  clipping extrema.
- The conjugate case has walls 0.25 thick, with four times the fluid's conductivity and twice its heat capacity. The
  temperature and heat flux are continuous across them, and its errors include the wall cells.

## In time, with the field on

**The coupled case in time.** On 32 cells to $t=1$, the differences between successive halvings of $\Delta t$ fall at
first order.
- With the explicit Lorentz force, their constant on $u_x$ does not grow with the field: 2.20 with none, 2.14 at
  $\sigma B^2/\rho=10$ and 2.12 at 30.
- Under the implicit damping shift it is 3.6 and 7.7: the shift's transient error
  ([numerics](../physics/numerics.md), "What the shift costs a transient").
- At a small step, the shift's error is the floor at which spatial refinement stops.

The exact decay of a vortex between Hartmann walls, and rolls between them, are not here. With Case 2's steel walls
they need a Hartmann channel with conducting walls, which LMhdX refuses until plan row H2.9, so they arrive with
that work.

## Manufactured solutions elsewhere

The other parts of LMhdX carry their own, on the pages of the code they check:
- the thin conducting wall's potential, second order ([numerics](../physics/numerics.md), the staggered grid);
- the RK3 projection step on Shatrov and Gerbeth's manufactured flow, order 2.2–2.3
  ([numerics](../physics/numerics.md), "The IMEX Runge-Kutta step");
- the open duct with heat and buoyancy, a coupled manufactured solution, second order
  ([heat transport](../physics/thermal.md), "Supported envelope");
- the staggered core on stretched meshes ([validation](index.md), row 8).

## Sources

- C. J. Roy, J. Comput. Phys. 205 (2005) 131–156: order-of-accuracy verification with manufactured solutions.
