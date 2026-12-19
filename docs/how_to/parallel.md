(parallel)=
# Run cases in parallel

A parameter study runs in parallel as an ensemble: many independent cases, each on one device, as one compiled
program. A single run uses one device by default. For a periodic duct, see [axial slabs](#axial-slabs).

| How | When | Measured on A100-40GB cards (Stokes-limit channel, 64³, float64) |
|---|---|---|
| `hartmax.ensemble(run, members, devices=1)` | one device; small members fill it better together | the reference |
| `hartmax.ensemble(run, members)` | the devices of one node; the default | 0.98 on four cards (16 members) |
| one process per node, each with its share | several nodes | 0.90 on 16 cards (64 members); 4 per card 0.99 |
| `hartmax.solve(problem, solver)` | one large run, on one device | 512³ float64 and 768³ float32 fit 40 GB |

Two limits hold throughout. The time to the answer carries a start-up per process, 8 s from `srun` to the first
step with a warm compilation cache and 12.5 s cold: 64 members of 1000 steps reach 0.69, 0.67 and 0.48 of one card's
speed on 1, 2 and 4 nodes with the cache warm (0.67, 0.57 and 0.41 cold). Members too small to fill a card (32³, or
few members per card) and float32 scale at 0.6–0.8 on four cards and more.

## An ensemble

`hartmax.ensemble(run, members)` maps `run` over the members and splits them over the devices of the process. The
members are best given as an array (or a pytree of arrays) with the members along axis 0, and `run` as a function of
one member: that program is compiled once and reused on every later call.

```python
import jax.numpy as jnp
import hartmax
from hartmax.fields import Uniform

hartmax.configure(dtype="float64")  # before the first array; the members are built in the solver's dtype
base = hartmax.channel(R=500, ha=20, cells=(32, 32, 32))
solver = hartmax.Solver(method="rk3", dt=0.02, steps=20, dtype="float64")

def run(ha):  # the preset's field strength is Ha times the square root of the viscosity
    field = Uniform(strength=ha * base.viscosity**0.5, direction=(0.0, 0.0, 1.0))
    return hartmax.solve(base.replace(B=field), solver).velocity[0].data

velocities = hartmax.ensemble(run, jnp.linspace(10.0, 30.0, 8, dtype=jnp.float64))
```

A list of members of one structure, such as `Problem`s, is accepted too: its leaves equal in every member stay
concrete and only the others are mapped. `run` returns arrays, or a pytree of them. The program is kept as long as
`run` lives, per form, chunk and devices, and a list's program by its structure, which leaves vary and the bytes of
the rest; an 8³ sweep of three problems took 1.4 s and then 0.00 s per call on a laptop CPU. So define `run` once,
outside any loop: a new function, a fresh `lambda` included, compiles again, and is released with its closure when
it is dropped.

A kept program is reused only while what `run` reads is unchanged. On each call HARTMAX compares the globals `run`
names, its closure cells and defaults, through the functions and methods it reaches and the instance attributes of
the objects it reads: numbers, strings and pytree structures by value, other objects by identity. Reassigning `base`
or `solver` above, or an attribute of an object `run` reads, traces again on the next call. `jax.jit` keeps its first
trace in the same case: with `scale = 2.0` and `run = lambda x: x * scale`, `jax.jit(jax.vmap(run))` still returns
`[0, 2, 4]` for `arange(3)` after `scale = 5.0`, and `hartmax.ensemble(run, arange(3))` returns `[0, 5, 10]`. Not
followed: an array changed in place, a class attribute, and a method reached through an attribute. The comparison
cost 23 µs per call for the sweep's `run` above on a laptop CPU.

- **What may differ.** The start of a run in time, its heat source and initial temperature, the state and
  coefficients of a Q2D run, the strength of a `Uniform` field in a run in time or a steady duct, and the conductance
  of a steady periodic duct's wall declared `Wall(c, conducting=True)`. The strength is an argument of the compiled
  run (`field_scale` of `hartmax.core3d.advance`), so a Hartmann sweep on one mesh is one program; the same holds for
  `jax.jit` of `hartmax.solve` with the strength an argument.
- **What may not.** Members that differ in structure (mesh, boundaries, field direction, material, options), mix
  dtypes or are empty raise `ValueError`. What the kernels build on the host from a member is refused by
  `hartmax.solve` with `NotImplementedError` or `TypeError`: the drive of a run in time, the field strength of a
  heated run, a pipe or an open duct, and a wall's numbers outside a steady periodic duct. Run those in a loop, or one
  process per case.
- **Magnetic damping.** `Solver(magnetic_damping="explicit")` needs `dt sigma B^2 / rho` under 2. For RK3 with the
  implicit shift, [the limit depends on the field direction](../physics/numerics/time.md). A concrete strength past
  its limit raises, including under `jax.grad` when the primal is available. A mapped member past its limit takes no
  step and returns NaN fields with `finite` false at every step. Its statistics sums and gradient stay zero, and
  the other members run normally.
- **Devices.** `devices=None` takes every local device, `devices=n` the first `n` (more than the process has raises),
  and a list those devices or their local indices (`[0, 1]`). Members already on other devices, such as an earlier
  ensemble's output or part of it, are moved onto these. A member count that does not divide them is padded with
  copies of the last member, which run and are dropped. One device is a plain `jax.vmap` with no sharding, and its
  results stay on the default device unless another one was chosen. `chunk=k` maps `k` members at a time on each
  device, to bound memory: 16 members of a 48³ float64 channel (RK3, 10 steps) peaked at 2.4 GB on one Xeon W-2295
  CPU, 1.5 GB with `chunk=4` and 0.8 GB with `chunk=1`, taking 17.5, 20.9 and 31.7 s.
- **Members are independent.** A member that ends non-finite is reported in its own history (`finite`) and leaves the
  others unchanged; it did not slow the batch (0.837 s against 0.831 s for 16 members on four cards, limited
  transport).
- **Derivatives.** `jax.grad`, `jax.jvp` and `jax.jacrev` pass through: the gradient of a sweep's energy matched the
  loop's to 1e-12 and a central difference to 1e-7, on one CPU device and on four. `jax.jacfwd` and `jax.hessian` of a
  run in time match reverse mode and central differences to eight digits.

The answers match a loop over `hartmax.solve` to round-off. On the A100 runs with limited transport, against the
serial member, the largest difference was 6.4e-15 of the field in float64 and 3.8e-6 in float32; the ensemble over
one, two and four cards gave the same bits in float64 except at 32³ (6.1e-15). 

## Several nodes

The members are independent, so nodes do not talk to each other. Run one process per node, each with its share of
the members on its own four cards, and join the shares in rank order:

```python
import os
import numpy as np

rank, size = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"])
has = np.linspace(10.0, 30.0, 64)
np.save(f"sweep_{rank}.npy", hartmax.ensemble(run, jnp.asarray(np.array_split(has, size)[rank])))
# srun -N 4 --ntasks-per-node=1 --gpus-per-node=4 python sweep.py; then, in one process:
# velocities = np.concatenate([np.load(f"sweep_{r}.npy") for r in range(4)])
```

`jax.distributed` is not needed and not used. Started under `srun` with one task per node, its
`initialize()` gave each process one of its node's four cards: JAX's Slurm detection binds one device per task unless
`local_device_ids` is given, and the second process then failed reading back an array spanning both.

## Start-up

Each process pays a fixed start before its first answer, whatever the number of members: Python and the imports
(1.2 s), the devices, the host factorizations (0.7 s at 64³), the trace (1.4 s), lowering, the XLA compile (4.0 s at
64³ for 16 members on four cards, limited transport, one measurement each) and `srun`'s launch. From `srun` to the
first step it was 12.5 s with the compilation cache cold and 8 s warm (the table below).

- **The compilation cache, on by default.** HARTMAX separates its default user cache by available CPU count.
  A program compiled with one core can underuse a larger allocation. Explicit `HARTMAX_COMPILATION_CACHE`
  and JAX directories stay unchanged. Choose a private location for each CPU count if you set one.
  A program is keyed by its shapes,
  including the members per device and the number of steps, so a short warm-up job of the same shape fills the
  cache for the production run. A single-device solve also reuses its cached shape programs when the process
  sees several devices. HARTMAX's own `hartmax_shapes` directory in it is not bounded by the 2 GiB limit of JAX's
  entries and grows with each HARTMAX or SOLVAX version; it may be deleted at any time.
- **One process per node or one per card.** The same time to the answer within the noise: each process pays the
  start-up in parallel either way. One per node needs a quarter of the processes and no binding of cards to tasks.
- **XLA flags.** `--xla_gpu_enable_triton_gemm=false` (`hartmax.configure(gpu_gemm=True)`) cut this compile from 4.0 to
  1.9 s but made each run 15 % slower; `--xla_gpu_autotune_level=0` cut it to 2.8 s and made each run 48 % slower.
  Neither is a default; a warm cache removes the compile instead.
- **A sweep over the field.** Run as a loop over `hartmax.solve`, each strength compiles its own program: 16 members
  at 64³ took 48 s on one A100-80GB card. As an ensemble on the same card the sweep compiled once and took 13 s to its
  first answer, 3.4 s per call after that (limited transport, cache off).

Strong scaling of the time to the answer is bounded by the start-up: a run whose compute on one card is $C$ seconds
reaches $(S + C)/(p\,(S + C/p))$ on $p$ cards, $S$ the start-up. With $S \approx 8$ s (warm cache), 0.9 of the
compute efficiency needs about 55 s of compute per card on four cards and 70 s on sixteen.

## A single run

On one device, the channel arrays fit up to 512³ in float64 (the channel's Euler step, 3.9 s per
step and 21 GB) and 768³ in float32 (3.0 s per step and 34 GB) on a 40 GB A100; RK3 reaches 512³ in float64 and 640³
in float32. Above 128³ the cost per cell grows as the number of cells to the power 1.2, because the fast-diagonal
transforms are dense along each axis.

In the channel benchmark, placing the arrays over several cards with a `NamedSharding` along one axis gives the same answer but runs slower
per card: efficiency 0.18–0.36 at 128³ and 256³ on two and four cards, the best a 1.15× speed-up at 256³ on four.
The quasi-two-dimensional run gives the same bits sharded and is slower than one card in every case (0.10–0.28). The
transforms along the sharded axis gather the whole array every step.

### Axial slabs

For one three-dimensional duct, set `x_mesh` on the low-level problem **before** building
the pressure and viscous factors. Use float64 with state precision, uniform periodic x cells
and a one-dimensional mesh named `x`. The number of x cells must divide evenly across the
devices. The transverse grids can retain their wall refinement.

```python
from dataclasses import replace

import jax
import numpy as np
from hartmax import core3d
from hartmax.grid import Grid, uniform_faces

mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ("x",))
duct = core3d.duct_problem(hartmann=20.0, cells=24, wall_conductance=0.1)
grid = Grid(uniform_faces(24, 0.0, 1.0), duct.grid.y_faces, duct.grid.z_faces)
problem = replace(duct, grid=grid, x_mesh=mesh, dt=0.00025)
result = core3d.advance(
    problem, 1, scheme=core3d.RK3,
    factorization=problem.factorization(),
    viscous=problem.viscous_factorizations(core3d.RK3),
)
```

This example fits one, two or four devices. The direct solvers exchange slabs to build
complete x lines. The pressure solve also distributes the Schur preconditioner.
Grids requiring corner corrections for multiple conducting axes are unsupported.
The channel measurements above do not measure this duct algorithm. For a timing comparison,
keep the grid fixed and rebuild the factors with `x_mesh=None` for the single-device reference.

## Measurements

Perlmutter GPU nodes, four NVIDIA A100-SXM4-40GB per node, JAX 0.12.1, SOLVAX 0.37.1, matmul precision `highest`,
December 2026. The members are a channel, periodic in x and y with walls at $z=\pm1$, under a wall-normal field of
strength 0.5 to 3, at viscosity 0.02 in the Stokes limit (`advection="off"`), Euler at $\Delta t = 0.4/n$ on $n^3$
cells, from one perturbed start: `python scripts/run_benchmarks.py --cases ensemble --core3d-sizes 64 --members 16`
runs it. It is a throughput benchmark of the projection step: without transport the step is stable at any $\Delta t$
(viscosity and damping are implicit), so no member is limited by a Courant number; $|u|\,\Delta t/\Delta x$ is at most
0.25 after 100 steps and 1.08 after 1000. Every member of every row below ended finite. Compute is the median of three
warm calls of the whole ensemble, after the first; efficiency is one card's time over $p$ times the time on $p$ cards.

### One node

| member | members | steps | 1 card | 2 cards | 4 cards |
|---|---|---|---|---|---|
| 32³ float64 | 64 | 100 | 1.36 | 0.712 (0.95) | 0.438 (0.77) |
| 32³ float32 | 64 | 100 | 0.545 | 0.312 (0.87) | 0.212 (0.64) |
| 64³ float64 | 16 | 100 | 3.67 | 1.74 (1.06) | 0.935 (0.98) |
| 64³ float64 | 64 | 100 | 13.4 | – | 3.68 (0.91) |
| 64³ float32 | 16 | 100 | 1.27 | 0.676 (0.94) | 0.413 (0.77) |
| 128³ float64 | 8 | 20 | 3.70 | 1.90 (0.97) | 0.998 (0.93) |
| 128³ float32 | 8 | 20 | 1.44 | 0.742 (0.97) | 0.385 (0.93) |

The rows below 0.9 (32³, and 64³ in float32, on four cards) come from batching, not from the devices: a card running
a quarter of the members runs them less efficiently, as `jax.vmap` on one card shows. At a fixed number of members per
card the cards run at one card's speed: 4 members at 64³ in float64 take 0.928 s on one card alone and 0.935 s on each
of four in one process.

### Several nodes

One process per node with its four cards and its share of the members; compute as above, against one card.

| case | 1 card | 1 node, 4 cards | 2 nodes, 8 cards | 4 nodes, 16 cards |
|---|---|---|---|---|
| 64³ float64, 64 members | 13.4 | 3.68 (0.91) | 1.75 (0.96) | 0.935 (0.90) |
| 64³ float32, 64 members | 4.82 | 1.27 (0.95) | 0.678 (0.89) | 0.413 (0.73) |
| 128³ float64, 16 members, 20 steps | 7.30 | 1.90 (0.96) | 0.998 (0.91) | 0.489 (0.93) |

Weak scaling, 4 members per card at 64³ in float64, 100 steps: 0.928 s on one card, 0.935, 0.939 and 0.939 s on 1, 2
and 4 nodes (0.99 of one card on 16).

With limited transport instead (the first measurement, explicit Euler, not re-run): 64³ float64 with 16 members on 4,
8 and 16 cards 0.98, 0.82 and 0.60 (one or two members per card); 32³ float64 with 64 members 0.77, 0.58 and 0.42;
128³ float32 with 16 members 0.96 and 1.00 of one node on 2 and 4 nodes; weak scaling 0.97–1.00.

### Time to the answer

A 1000-step sweep of 64 members at 64³ in float64, one process per node, from `srun` to the last process's answer,
start-up included, one run of each; efficiency against the whole sweep on one card in the same configuration.

| configuration | 1 card | 1 node | 2 nodes | 4 nodes |
|---|---|---|---|---|
| compilation cache on, warm (the default once filled) | 121.4 | 43.9 (0.69) | 22.7 (0.67) | 15.9 (0.48) |
| compilation cache on, cold (four writers at once) | 130.3 | 48.4 (0.67) | 28.8 (0.57) | 20.1 (0.41) |
| compilation cache off, one process per node | 124.9 | 43.2 (0.72) | 26.4 (0.59) | 19.6 (0.40) |
| compilation cache off, one process per card | 124.9 | 44.6 (0.70) | 27.9 (0.56) | 21.2 (0.37) |

The cache was one directory on scratch shared by every process. The start-up bounds these: 16 cards take 15.9 s for a
sweep whose compute is about 7.6 s on them. With limited transport (cache off, two alternated runs) the same rows read
0.72, 0.58 and 0.42 (one per node) and 0.75, 0.60 and 0.41 (one per card), and with 16 members 0.54, 0.31 and 0.18. At
100 steps the start-up is most of the time: 0.35–0.41 on one node and 0.09–0.11 on four (cache off).
