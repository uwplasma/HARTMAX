(parallel)=
# Run cases in parallel

A parameter study runs in parallel as an ensemble: many independent cases, each on one device, as one compiled
program. A single run stays on one device. This page shows the options and what each measured.

| How | When | Measured on A100-40GB cards (64³, float64, 16 members) |
|---|---|---|
| `hartmax.ensemble(run, members, devices=1)` | one device; small members fill it better together | the reference |
| `hartmax.ensemble(run, members)` | the devices of one node; the default | 0.98 efficiency on four cards |
| one process per node, each with its share | several nodes | 64 members: 0.89 on 16 cards; 4 per card: 0.99 |
| `hartmax.solve(problem, solver)` | one large run, on one device | 512³ float64 and 768³ float32 fit 40 GB |

## An ensemble

`hartmax.ensemble(run, members)` maps `run` over the members and splits them over the devices of the process. The
members are a list of inputs of one structure, such as problems, start velocities or numbers, or a pytree whose leaves
hold the members along axis 0:

```python
import jax.numpy as jnp
import hartmax
from hartmax.fields import Uniform

hartmax.configure(dtype="float64")  # before the first array, as in a loop over solve
base = hartmax.channel(R=500, ha=20, cells=(32, 32, 32))
solver = hartmax.Solver(method="rk3", dt=0.02, steps=20)

def run(ha):  # the preset's field strength is Ha times the square root of the viscosity
    field = Uniform(strength=ha * base.viscosity**0.5, direction=(0.0, 0.0, 1.0))
    return hartmax.solve(base.replace(B=field), solver).velocity[0].data

velocities = hartmax.ensemble(run, jnp.linspace(10.0, 30.0, 8))
fields = [Uniform(strength=ha * base.viscosity**0.5, direction=(0.0, 0.0, 1.0)) for ha in (10.0, 20.0)]
same = hartmax.ensemble(lambda p: hartmax.solve(p, solver).velocity[0].data, [base.replace(B=f) for f in fields])
```

- **What may differ.** The start of a run in time, its heat source and initial temperature, the state and
  coefficients of a Q2D run, the strength of a `Uniform` field in a run in time or a steady solve, and the conductance
  of a steady periodic duct's wall declared `Wall(c, conducting=True)`. The strength is an argument of the compiled
  run (`field_scale` of `hartmax.core3d.advance`), so a Hartmann sweep on one mesh is one program. Of a list, the
  leaves equal in every member stay concrete and only the others are mapped.
- **What may not.** Members that differ in structure (mesh, boundaries, material, options) or mix dtypes raise
  `ValueError`. What the kernels build on the host from a member is refused by `hartmax.solve`: the drive of a run in
  time, the field strength of a heated run or a pipe, and a wall's numbers elsewhere. Run those in a loop, or one
  process per case.
- **Devices.** `devices=None` takes every local device, `devices=n` the first `n`, and a list those devices. A member
  count that does not divide them is padded with copies of the last member, which run and are dropped. One device
  is a plain `jax.vmap` with no sharding. `chunk=k` maps `k` members at a time on each device, to bound memory.
- **Members are independent.** A member that ends non-finite is reported in its own history (`finite`) and leaves the
  others unchanged; it did not slow the batch (0.837 s against 0.831 s for 16 members on four cards).
- **Derivatives.** `jax.grad` passes through: the gradient of a sweep's energy matched the loop's to
  1e-12 on four CPU devices.
- **Precision.** Configure the dtype before the first array, as the example does. A list of members is traced on each
  call; a function of an array, as `run` above, is compiled once and reused.

The answers match a loop over `hartmax.solve` to round-off. On the A100 runs below, against the serial member, the
largest difference was 6.4e-15 of the field in float64 and 3.8e-6 in float32; the ensemble over one, two and four
cards gave the same bits in float64 except at 32³ (6.1e-15).

## Several nodes

The members are independent, so nodes do not talk to each other. Run one process per node, each with its share of
the members on its own four cards, and gather the files:

```python
import os
import numpy as np

rank, size = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"])
np.save(f"sweep_{rank}.npy", hartmax.ensemble(run, has[rank::size]))  # srun -N 4 --ntasks-per-node=1 --gpus-per-node=4
```

`jax.distributed` is not needed and not used. Started under `srun` with one task per node, its
`initialize()` gave each process one of its node's four cards: JAX's Slurm detection binds one device per task unless
`local_device_ids` is given, and the second process then failed reading back an array spanning both.

## Start-up

Each process pays a fixed start before its first answer, whatever the number of members. For 16 members at 64³ in
float64 on four cards it was, in seconds:

| import JAX and HARTMAX | factorizations on the host | trace | lower | compile | first run (100 steps) |
|---|---|---|---|---|---|
| 1.2–2.4 | 0.71 | 1.40 | 0.22 | 4.01 | 1.12 |

- **One process per node or one per card.** The same time to the answer within the noise (table below): each
  process pays the start-up in parallel either way. One per node needs a quarter of the processes and no binding of
  cards to tasks.
- **The compilation cache.** HARTMAX keeps compiled programs on disk by default (`HARTMAX_COMPILATION_CACHE`). The
  same process with the cache warm took 9.8 s instead of 12.4 s. Keeping every compile instead of those over a second
  saved another 0.15 s, so the threshold stays.
- **XLA flags.** `--xla_gpu_enable_triton_gemm=false` (`hartmax.configure(gpu_gemm=True)`) cut this compile from 4.0 to
  1.9 s but made each run 15 % slower; `--xla_gpu_autotune_level=0` cut it to 2.8 s and made each run 48 % slower.
  Neither is a default.
- **A sweep over the field.** Run as a loop over `hartmax.solve`, each strength compiles its own program: 16 members
  at 64³ took 48 s on one A100-80GB card. As an ensemble on the same card the sweep compiled once and took 13 s to its
  first answer, 3.4 s per call after that.

Strong scaling of the time to the answer is bounded by the start-up: a run whose compute on one card is $C$ seconds
reaches $(S + C)/(p\,(S + C/p))$ on $p$ cards, $S$ the start-up. With $S \approx 14$ s, 0.9 of the compute
efficiency needs about 90 s of compute per card on four cards and 120 s on sixteen.

## A single run

A run is not split over devices. Its arrays fit one card up to 512³ in float64 (the channel's Euler step, 3.9 s per
step and 21 GB) and 768³ in float32 (3.0 s per step and 34 GB) on a 40 GB A100; RK3 reaches 512³ in float64 and 640³
in float32. Above 128³ the cost per cell grows as the number of cells to the power 1.2, because the fast-diagonal
transforms are dense along each axis.

Placing one run's arrays over several cards with a `NamedSharding` along one axis gives the same answer but runs slower
per card: efficiency 0.18–0.36 at 128³ and 256³ on two and four cards, the best a 1.15× speed-up at 256³ on four.
The quasi-two-dimensional run gives the same bits sharded and is slower than one card in every case (0.10–0.28). The
transforms along the sharded axis gather the whole array every step.

## Measurements

Perlmutter GPU nodes, four NVIDIA A100-SXM4-40GB per node, JAX 0.12.1, SOLVAX 0.37.1, matmul precision `highest`,
December 2026. The members are a channel, periodic in x and y with walls at $z=\pm1$, under a wall-normal field of
strength 0.5 to 3, limited transport at viscosity 0.02, explicit Euler at $\Delta t = 0.4/n$ on $n^3$ cells, from one
perturbed start: `python scripts/run_benchmarks.py --cases ensemble --core3d-sizes 64 --members 16` runs it. Compute
is the median of the warm calls; wall is the process's time to its first answer, start-up included. Efficiency is
the one-card time over $p$ times the $p$-card time.

### One node

Compute: warm seconds per call of the whole ensemble, and in brackets the efficiency, one card's time over $p$ times the
time on $p$ cards.

| member | members | steps | 1 card | 2 cards | 4 cards |
|---|---|---|---|---|---|
| 32³ float64 | 64 | 100 | 1.42 | 0.749 (0.95) | 0.458 (0.78) |
| 32³ float32 | 64 | 100 | 0.584 | 0.330 (0.88) | 0.223 (0.65) |
| 64³ float64 | 16 | 100 | 3.82 | 1.82 (1.05) | 0.971 (0.98) |
| 64³ float64 | 64 | 100 | 14.0 | – | 3.82 (0.92) |
| 64³ float32 | 16 | 100 | 1.31 | 0.695 (0.94) | 0.425 (0.77) |
| 128³ float64 | 8 | 20 | 3.87 | 1.99 (0.97) | 1.04 (0.93) |
| 128³ float32 | 8 | 20 | 1.48 | 0.765 (0.97) | 0.398 (0.93) |

The losses at 32³ and in float32 come from batching, not from the devices: a card running a quarter of the members
runs them less efficiently, as `jax.vmap` on one card shows. At a fixed number of members per card the four cards run
at the one card's speed: 4 members per card at 64³ take 0.972 s on one card alone and 0.971 s on each of four in one
process (float64), 0.42 and 0.42 s in float32; 16 per card at 32³, 0.454 and 0.458 s.

### Several nodes

One process per node with its four cards, the members split by rank; compute as above, against one card.

| case | 1 card | 1 node, 4 cards | 2 nodes, 8 cards | 4 nodes, 16 cards |
|---|---|---|---|---|
| 64³ float64, 64 members | 14.0 | 3.83 (0.91) | 1.82 (0.96) | 0.979 (0.89) |
| 64³ float64, 16 members | 3.82 | 0.973 (0.98) | 0.584 (0.82) | 0.396 (0.60) |
| 64³ float32, 64 members | 4.98 | 1.31 (0.95) | 0.693 (0.90) | 0.423 (0.74) |
| 128³ float64, 16 members, 20 steps | 7.71 | 1.99 (0.97) | 1.04 (0.93) | 0.519 (0.93) |
| 128³ float32, 16 members, 20 steps | – | 0.766 | 0.398 (0.96 of 1 node) | 0.191 (1.00 of 1 node) |
| 32³ float64, 64 members | 1.42 | 0.461 (0.77) | 0.309 (0.58) | 0.211 (0.42) |

Weak scaling, the members per card fixed: seconds per call on 1, 2 and 4 nodes.

| case | 1 node | 2 nodes | 4 nodes |
|---|---|---|---|
| 64³ float64, 4 per card, 100 steps | 0.975 | 0.977 | 0.977 |
| 64³ float32, 4 per card, 100 steps | 0.422 | 0.422 | 0.424 |
| 128³ float64, 1 per card, 20 steps | 0.519 | 0.519 | 0.520 |
| 32³ float64, 4 per card, 100 steps | 0.206 | 0.211 | 0.212 |

### Time to the answer

A 1000-step sweep at 64³ in float64 (field strengths 1.5 to 3, every member finite), from `srun` to the last
process's answer, start-up included; mean of two runs, the two layouts alternated, efficiency against the whole sweep
on one card.

| members | layout | 1 card | 1 node | 2 nodes | 4 nodes |
|---|---|---|---|---|---|
| 64 | one process per node | 154.0 | 53.1 (0.72) | 33.1 (0.58) | 22.7 (0.42) |
| 64 | one process per card | | 51.6 (0.75) | 32.2 (0.60) | 23.7 (0.41) |
| 16 | one process per node | 47.6 | 21.9 (0.54) | 19.2 (0.31) | 16.6 (0.18) |
| 16 | one process per card | | 23.4 (0.51) | 19.9 (0.30) | 17.0 (0.18) |

The start-up, about 14 s from `srun` to the first step, bounds these: 16 cards take 22.7 s for a sweep whose compute
is about 9 s on them. A warm compilation cache took 2 to 3 s off each row (50.3 to 47.3 s on one node, 22.1 to 20.1 s on
four). At 100 steps the start-up is most of the time, and the same rows read 0.35–0.41 on one node and 0.09–0.11 on
four nodes.
