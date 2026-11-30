# Evolve a Q2D vortex field

The Sommeria--Moreau (SM82) model describes a depth-averaged conducting flow
under a strong transverse magnetic field. HARTMAX evolves periodic vorticity with
viscous diffusion and linear Hartmann-layer friction.

```python
import jax.numpy as jnp
import hartmax

case = hartmax.make_q2d_case(
    shape=(64, 64),
    viscosity=2.0e-3,
    hartmann_friction=4.0e-2,
    dt=1.5e-2,
    steps=160,
    history_stride=4,
)
result = hartmax.solve(case)

assert result.converged
print(result.diagnostics.kinetic_energy_final)
```

`Q2DProblem` also accepts an arbitrary two-dimensional initial-vorticity array
and a vorticity source of the same shape. Lengths, viscosity, friction, time,
and forcing must use one consistent unit system. The zero Fourier mode is
projected out, so the periodic problem has zero net circulation.

```{image} ../_static/q2d_vortex_decay.webp
:alt: Initial and final Q2D vorticity beside the kinetic-energy decay
:align: center
```

Run `python examples/q2d_turbulence_demo.py` to reproduce this poster, a JSON
diagnostic record, and an MP4 when FFmpeg is installed. Sparse field frames are
opt-in through `history_stride`; the default keeps only the final state.

## Differentiate the finite evolution

`evolve_q2d` is the field-only numerical core for optimization. It omits host
status and output assembly so continuous array, forcing, length, viscosity,
Hartmann-friction, and timestep parameters remain traced:

```python
import jax


def objective(friction):
    vorticity, velocity_x, velocity_y = hartmax.evolve_q2d(
        case.initial_vorticity,
        viscosity=case.viscosity,
        hartmann_friction=friction,
        dt=case.dt,
        steps=case.steps,
    )
    return jnp.mean(vorticity**2) + 0.1 * jnp.mean(velocity_x**2 + velocity_y**2)


value, gradient = jax.jit(jax.value_and_grad(objective))(case.hartmann_friction)
```

This is the exact reverse derivative of the dealiased IFRK4 discretization.
SOLVAX divides a long recurrence into segments and rematerializes one segment
during the backward pass. With $N$ steps and checkpoint width $C$, retained
trajectory state is $O(N/C+C)$; the default $C=\lceil\sqrt N\rceil$ is
`O(sqrt(N))`. Set `adjoint_checkpoint_size` only after measuring a different
memory/recomputation trade-off.

`steps`, grid shape, and checkpoint width are discrete static controls. Use
`Q2DProblem` plus `solve` when validated host diagnostics or saved frames are
needed; use `evolve_q2d` inside `grad`, `jvp`, `vjp`, or `vmap`.

## CPU and GPU execution

The same public API selects JAX's active backend. A controlled office-host run
used JAX 0.6.2, float32 fields, a $256\times256$ grid, 80 steps, one compilation
run, and five warm repetitions. The final CPU and NVIDIA RTX A4000 vorticity
fields agreed to relative $L_2=2.38\times10^{-6}$ and
$L_\infty=3.67\times10^{-6}$.

That run's speed-up is not quoted. A float32 GPU timing counts only when its
report records a true-float32 `jax_default_matmul_precision`, because JAX's
default lets Ampere cards use TensorFloat-32 (ADR 0005, D15). The GPU reports in
`benchmarks/results` record `highest` (plan step 2.1): $256^2$ takes 0.863 ms per
step in true float32 on one A4000. The CPU reports there are from the
uncontrolled 2026-09-07 run and record no precision, so no Q2D CPU/GPU ratio is
quoted.
HARTMAX sets the precision to `'highest'` when a `Q2DProblem` is built, unless you
have already chosen one.

These figures characterize this workload and hardware, not every grid or
device. Timings exclude compilation, use identical precision and inputs, and
synchronize the final field before stopping the clock. Q2D accepts sharded
initial fields; correctness does not imply a parallel speedup.

To check placement locally, run from the repository root in a fresh process:

```sh
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 \
  python scripts/run_benchmarks.py --cases shard --q2d-sizes 64,256 \
  --steps 20 --repeats 3 --x64 1 --output artifacts/q2d-cpu4.json
```

Repeat with two devices and `--x64 0` for float32. Each run compares a
single-device trajectory against the same input distributed over all devices,
checks solver completion and field agreement, and records synchronized times.
The grid's first dimension must divide evenly by the device count.
[JAX CPU devices](https://docs.jax.dev/en/latest/config_options.html)
share host cores and memory: the reported efficiency is a **logical-device
placement comparison**, not fixed-core strong scaling or a prediction for a GPU
interconnect. Record thread settings and host load; one CPU device can already
use multiple threads. Distributed FFT communication still needs profiling.

Setup and diagnostic reductions are compiled; the validated reporting wrapper
still performs host-side checks and optional frame collection. For optimization,
use `evolve_q2d` inside a compiled objective to avoid reporting work on every
evaluation, then qualify the resulting trajectory with `solve_q2d`. The pure
kernel uses SOLVAX's checkpointed recurrence for bounded reverse-state storage;
it does not replace the solver's Courant and energy acceptance gates.

## Interpretation

The solver reports kinetic energy, enstrophy, the integrated energy-budget
residual, final-field spectral velocity divergence, and maximum Courant number.
Energy-budget and Courant reductions run every step; divergence is evaluated
once on the reported final velocity, avoiding repeated transforms. A result is
accepted (`status == "completed"`, `converged == True`) only when fields and
diagnostics are finite, maximum Courant number is at most one, and the
normalized energy-budget residual is at most `energy_budget_tolerance`
(default `1e-3`). This is finite-trajectory acceptance, not steady convergence.

Set the tolerance on `Q2DProblem` or `make_q2d_case`. An energy-budget failure
returns the computed fields with status `energy_budget_exceeded`; a Courant
failure takes precedence. Non-finite fields or diagnostics raise an error.
The budget uses a time-step-by-time-step trapezoidal integral, whose error
is second order even for an accurately evolved mode. Refine the time step
and check the [energy normalization](../physics/equations.md) before relaxing
the tolerance. `evolve_q2d` is a traced field kernel and performs no host
acceptance check; qualify optimization trajectories with `solve_q2d`.

SM82 is a basic quasi-two-dimensional closure, not a general replacement for
the three-dimensional inductionless solver. Use the 3-D model for developing
Hartmann layers, spatially varying transverse structure, fringing fields, and
geometries whose depth-average assumptions are not satisfied. Higher-order
inertial corrections described by Pothérat, Sommeria, and Moreau are not part of
this Q2D path.
