# Restart and write output

This page shows how to save a run to disk and pick it up again. `hartmax.Output`
writes restart records, ParaView files, a summary and a log.

Pass an `Output` as the third argument of `solve`, and a record as `start=`:

```python
import hartmax

hartmax.configure(dtype="float64")
problem = hartmax.duct(20.0, 24)

solution = hartmax.solve(problem, hartmax.Solver(dt=2e-3, steps=40), hartmax.Output("out", every=10))
first = hartmax.Solver(dt=2e-3, steps=20)
hartmax.solve(problem, first, hartmax.Output("out"))                 # out/run_000020.npz
rest = hartmax.solve(problem, first, start="out/run_000020.npz")   # the same state as solution
```

For repeatable studies, prefer the NPZ records plus the JSON summary. Set
`paraview=False` unless a visualization tool needs the files, and keep
generated output outside the repository.

## An unsteady run

`hartmax.solve(problem, solver, Output("out", every=20))` runs in compiled chunks
of 20 steps. After each chunk it writes these files, for projection, heated and
Q2D runs alike. A steady solve writes them once.
- the record `run_000020.npz`, after each accepted chunk, which holds the exact
  state and the identity of the problem and solver that wrote it;
- the ParaView frame `run_000020.vtr`, gathered in `run.pvd`. A polar grid
  writes `.vts` instead, at the points $(r\cos\theta, r\sin\theta, z)$.
  `fields=("velocity",)` limits the arrays. Stretched grids need nothing extra,
  because the rectilinear file holds the face coordinates;
- `run_summary.json`, which holds a finite flag and the last and largest value
  of each diagnostic. It does not grow with the run;
- the solver's log, `run.log`: the run's description (grid, field and drive),
  per chunk the values it measured (those of `run.jsonl`, with the largest
  velocity) and the progress, and the footer, which for a steady solve holds
  its drive, flux and residual. It prints nothing a run does not compute.
  Beside it, `run.jsonl` holds a JSON line per chunk. The log also goes to
  stderr, so the command's stdout is the summary alone.

The snippet above leaves `run.jsonl`, `run.log`, `run.pvd`, `run_summary.json`
and a record and a frame at steps 10, 20, 30 and 40 in `out/`.

`Output(name=)` names the files. In a TOML file, the case's `name` sets it.
Every file carries the run's `name`, so two runs in one directory, or a resume,
do not overwrite each other. A run in chunks, or one restarted from a record,
matches the same run in one chunk bit for bit, because only the state at a step
boundary carries over to the next step.

## Records and restarts

A record is a NPZ file of the state's arrays, its step and an identity hash.
`start=path` resumes. It refuses:
- a record written for another problem or solver, ignoring the run's length;
- a leaf of another shape or dtype;
- any leaf that is not finite.

`hartmax.output.Start(path=..., mode="import")` takes the state of any record of
the same fields, for another experiment. HARTMAX writes a rejected chunk's state
as `run_000030_rejected.npz`, and you can only import that record.

## History

With an `Output`, `Solution.history` holds only the last chunk, so a long run's
memory does not grow. The whole series is in the `.jsonl` file. There, a
history stride must divide `every` and `steps`. Without an `Output`, the
kernel's own rule applies. HARTMAX checks every step of a heated run against its
limits, whatever the stride, and a rejection reports the first step past a
limit.

## Heated runs

`solve` also takes a `hartmax.thermal.ThermalProblem`, with solid walls if it has
them. It runs unsteady at its flow's `dt` with Joule heating alone, and it
starts from rest, from the `"steady"` flow or from a `ThermalState`.
- Its records and ParaView cells are on `thermal_grid`, including the walls'
  cells. The velocity, and an evolving flow's pressure, are zero in a wall.
- A record resumes it bit for bit. The record holds the state's pressure, which
  starts the next pressure solve. A thermal record written before the state
  carried the pressure does not resume.
- A `ThermalState` start at time $t > 0$ numbers its files from step
  $t/\Delta t$.

## Without an Output

Without an `Output`, a run does no I/O. `write_vtk(path, grid, **cells)` writes
named cell arrays with x varying fastest, and `write_pvd` gathers frames into a
time series.

## Pressure at the final time

Keep the pressure returned by `hartmax.core3d.step` for restart. It belongs to the last
stage. To report pressure at the velocity's time in a periodic channel or one with
stationary impermeable walls, use the same `ChannelProblem` and the final velocity.

```python
from hartmax.steady import endpoint_pressure

reported = endpoint_pressure(velocity, problem, force=force(t_final))
```

Omit `force` if there is no extra force density. For time-dependent magnetic fields
or boundary currents, also pass `magnetic_field=B(t_final)` or
`boundary_current=current(t_final)`. Recovery evaluates the electric state and
solves the pressure Poisson equation twice, including one residual correction.
Pressure is defined up to a constant.
