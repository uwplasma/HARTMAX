(numerics-derivatives)=
# Derivatives

HARTMAX chooses the derivative algorithm as part of each numerical method. A converged solve differentiates by its
implicit equations, and a finite transient differentiates its discrete update.

## The derivative policy

- **Converged linear or steady nonlinear equations** use an implicit tangent and adjoint system. The reverse pass then
  costs one more transposed solve, and that cost does not depend on the number of primal iterations.
- **Finite transient models** differentiate the discrete update. Generic 3-D ducts use an implicit electric VJP and
  exact checkpointed projection and outer recurrences
  ({ref}`One compiled trajectory <numerics-trajectory>`).
- **Q2D** uses the same two-level schedule. Its retained trajectory state is $O(N/C+C)$ for $N$ steps and width $C$,
  with a square-root default width.

JAX traces field arrays and continuous physical coefficients. Mesh topology, array shapes, iteration limits,
checkpoint widths, convergence strings, logging and file output are static or host-side.

## Which derivatives

- **First derivatives** in both modes: `jax.grad`, `jax.jacrev`, `jax.jvp` and `jax.vmap` of `jax.jvp`'s tangent, for
  the steady solve, `core3d.advance` and a thermal rollout, under Euler and RK3.
- **Second derivatives** as a Hessian-vector product, `jax.jvp(jax.grad(f), ...)` or `jax.grad` of a directional
  derivative, on the same three.
- **Not on a run in time: `jax.jacfwd` and `jax.hessian`.** `jax.lax.custom_linear_solve` batches the convergence
  diagnostics of its solve under `jax.vmap` even when no input is batched (JAX 0.7.2 to 0.12.1), and the pressure solves of
  SOLVAX up to 0.38 mask their solution by those diagnostics, so the primal is batched and `jax.jacfwd` refuses it.
  [uwplasma/SOLVAX#253](https://github.com/uwplasma/SOLVAX/pull/253) is the fix. Until then, build the Jacobian as
  `jax.vmap(lambda t: jax.jvp(f, (x,), (t,))[1])(jnp.eye(n))`, or by `jax.jacrev`. The steady solve takes both.

## Implicit derivatives and adjoints

- **Drive elimination.** $df/dQ=1/G$ is analytic ({ref}`Drive elimination <numerics-drive-elimination>`).
- **Fast solves.** A fast-diagonal solve is a linear map, so it differentiates without taping any iteration
  ({ref}`Fast-diagonal solves <numerics-poisson>`).
- **Steady CG.** Derivatives use the same preconditioned CG as the primal solve.
- **The open duct with inertia.** Derivatives come from the implicit function theorem on the fixed point of one step
  (`solvax.root_solve`), with tangent and transposed solves by GMRES on that step's linearization. The march and
  Newton's method agree on the drop and its gradient to $10^{-6}$.
- **The core-flow model.** The direct factorization sits inside `jax.lax.custom_linear_solve`, and the adjoint reuses
  it ({ref}`Discretization <coreflow-discretization>`).

## Acceptance

Gradient acceptance combines an independent analytical, finite-difference or transpose check with primal and adjoint
residuals, compiled memory scaling, warm runtime, and parity between CPU and GPU. Some of the checks:

- the open duct's adjoint of the drop in the field scale matches central differences to 7e-10 on the test mesh, and
  the open pipe's to 2.8e-10;
- RK3 gradients through a short window pass the dot-product identity to $6\times10^{-15}$ and a Taylor-remainder test
  with slope 2.0;
- on the varying duct, gradients before and after the 2b.4 preconditioner agree to $10^{-11}$ and
  $5\times10^{-10}$ relative at Ha 100 and 300.
