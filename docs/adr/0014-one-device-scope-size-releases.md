# 0014 — One device per run, an inductionless model, the size target, releases and CI

Status: accepted 2026-12-05. It amends goals G3 and G5 of `plan.md` Section 1,
steps 2.4a′, 2.4b, 4.6 and H4.6, D13 (releases) and Section 9 (tests), and
restates the non-goal of magnetic induction. It follows ADR 0013 (#364, #368).

Basis:

- `main` at `1c1185c` (2026-12-01) and its architecture audit
  (`scripts/audit_architecture.py`), in which every budget equals its measured
  value: 19 modules in `src/hartmax/`, 12,758 lines (largest `core3d.py`,
  1,831); tests 26 files, 16,931 lines (1.33× the package).
- Parallel measurements on nodes of four A100-40GB cards, JAX 0.12.1, float64
  unless noted. The tables, protocol and defaults are those of the pull
  request from the branch `feat/parallel-ensembles`.
- Open pull requests #364 and #366 (free surface), #370 (newest-JAX lane), #371
  (layer refinement) and #372 (non-finite RK3 stage on GPUs).

**DR1. A run is a one-device job; ensembles are the parallel path (G5).**
Spatial domain decomposition of one run (G5b, the slab or pencil decomposition
of step 2.4b) is dropped. Measured:

- A 512³ float64 run uses 24 GiB with `euler`. The per-cell estimate for `rk3` is about 36 GiB,
  or 90 % of a 40 GiB card. Both fit on one card, so no float64 run of the plan needs a second card.
  With `euler`, 768³ in float32 takes 97 % of a 40 GiB card. The largest run on a 16 or 24 GiB
  card is smaller. See `docs/getting_started/problem.md` (Sizing a run) for memory per cell.
- One run sharded along an axis reaches an efficiency of 0.18 to 0.36; the
  only speed-up is 1.15× at 256³ on four cards. The sharded Q2D run is slower
  than one card in every case (efficiency 0.10 to 0.28), with bitwise identical
  answers.
- The fast-diagonalisation solves need all-to-all transposes, and the cost per
  cell grows as (cells)^1.2 above 128³.

Ensembles (G5a) are supported: one process sharding a batch over a node's cards
reaches an efficiency of 1.04 on two cards and 0.97 on four; independent
processes across one, two and four nodes (16 cards) reach 0.98 to 1.00 counting
compute and 0.31 to 0.35 in wall-clock time, because each process spends 9 to
11 s on tracing, host factorisation and compilation; weak scaling is flat
within 8 %. The defaults, the API and the scaling tables are the subject of the
`feat/parallel-ensembles` pull request, which closes G5a (step 2.4a′).

Amended by #426 (2026-12-17). For a float64 duct with uniform, periodic
x spacing, `ChannelProblem.x_mesh` may split one run across devices along x.
Correctness checks used CPU devices only. Scaling of this implementation
has not been measured.

**DR2. The model stays inductionless.** The induced magnetic field (finite
magnetic Reynolds number) stays out of scope, as the non-goals of Section 1
(Rm ≪ 1) and ADR 0013 DF2 already say. The anchors that need it, the Tayler
instability and electro-vortex flow, are cylinder problems covered by other
codes. A field supplied as imposed, the driven current's own field of #366
included, stays an imposed field.

**DR3. Size target (G3, steps 4.6 and H4.6).** The target is about 12,000
source lines after the solver consolidation of H4.6 (about −880 lines:
`solvax.separable`, `solvax.compile_cache`, the constrained CG), with no loss
of capability. It replaces ≤ 9,000 lines in ≤ 14 modules, which is not
reachable without dropping Q2D (`q2d.py`, 425 lines), the pipe path (`pipe.py`,
270) or the thermal walls (in `thermal.py`, 1,610). The test-to-source target
(≤ 1.2×) stays as written; at 12,000 source lines it means at most 14,400 test
lines, 2,531 below the 16,931 at `1c1185c`.

**DR4. Layer refinement by default.** The duct presets (`duct`, `fringe_duct`) and the pipe (`pipe`,
`pipe_grid`) refine the boundary layers with the cell count, `cells_in_layer = max(6, cells // 8)` (`radial // 8` for
the pipe), as the default. It is implemented by #371 (plan row H3.2a), which carries the evidence. It is a change of
behaviour: below 56 cells along the layer axis the count stays 6 and nothing moves; from 56 cells it is 7 or more, so
the same call returns a finer mesh and a different, more accurate number than in 2.0.x. The release notes of the
release that ships #371 (2.1.0) list it under changes of behaviour and give `cells_in_layer=6` as the way to
reproduce an earlier result.

**DR5. Releases.** A 2.0.2 patch release carries the fix for the silent non-finite RK3 stage on GPUs (#372) once the
matching SOLVAX release is out. The fix is also a change of behaviour: an eager fixed-step `advance` that ends
non-finite raises `NumericalFailure`, where 2.0.1 returned the non-finite run, so a script that tests `finite` after
the run breaks on the upgrade. The 2.0.2 notes list that raise first, before every other item.

2.1.0 follows the free-surface pull requests (#364, #366), with the README's differentiability sentence corrected
(#368). Its notes open by saying what ships and what does not: Marangoni stress on a flat, non-deforming free surface
(the surface does not move, and there is no volume-of-fluid or level-set interface), driven currents with their own
field, and a passive scalar. They then list the layer-refinement default of DR4 as a change of behaviour.

**DR6. CI.** Every pull request that runs the full test tiers also runs the
whole suite on Linux (the Ubuntu `compatibility` matrix of `ci.yml`, Python
3.11, JAX 0.7.2, SOLVAX 0.36.2, hosted runners, in parallel with the macOS
regression jobs); a draft defers it as it defers the other numerical jobs. A
scheduled lane tests the newest JAX (#370).

**DR7. Platform floor.** HARTMAX supports Python 3.11 to 3.13 and JAX 0.7.2
or newer. Python 3.10 is out: SOLVAX and current JAX need 3.11. JAX 0.6.2 is
out because its CUDA build crashes on the thermal step (#305); 0.7.2 is the
oldest release that passes the whole suite. CI tests the floor (Python 3.11,
JAX 0.7.2) in the `compatibility` matrix and the newest JAX (Python 3.13,
unpinned) in the `newest-jax` job, which runs the physics and API shards, so a
break from either side shows on the pull request that causes it.

Consequences:

- Step 2.4b and the G5b half of G5 are closed as dropped; their rows stay,
  with notes. Multi-device code in `src/` serves ensembles only.
  Amended by #426 (2026-12-17). The single-run exception is `x_mesh` for
  float64 ducts with a uniform periodic x axis. Only CPU correctness has
  been checked. Scaling remains unmeasured.
- The size rule of H.10.8 is unchanged: each budget equals its measured value
  and a raise is a loan with its repayment step.
- A test that is exact on one platform only now fails on the pull request
  that introduces it, not after the merge.
- The combined coverage gate stays on `main`; a pull request's Linux jobs
  measure coverage without a threshold and save no evidence.
