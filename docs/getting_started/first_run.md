# Run a first duct case

This page solves Hartmann flow, the flow between two insulating plates across a
magnetic field, and checks the answer against its exact profile. Then it solves a
square duct from a TOML file on the command line. Both take a second or two on a
laptop.

```{image} ../_static/validation_ladder.webp
:alt: Hartmann-layer collapse, flow-rate error against a spectral reference, and mesh convergence
:align: center
```

## From Python

The steps below are the script `examples/hartmann_example.py`, cut into pieces.

**1. Set up the problem.** `hartmax.duct(ha, cells)` is the square insulating
duct of unit half-width at Hartmann number `ha`, driven by a unit pressure
gradient, with the field along $y$. Making the $z$ axis periodic removes its
side walls and leaves the two Hartmann walls at $y=\pm1$, the channel for which
Hartmann's profile is exact:

```python
import hartmax

hartmax.configure(dtype="float64")
problem = hartmax.duct(20.0, 24, walls=dict(z="periodic"))
```

Properties are nondimensional. Density, viscosity and conductivity are one
unless you change them. [Problems, solvers and one verb](problem.md) lists every
field of a `Problem` and the other presets.

**2. Solve it.** One call runs the solve, and the `Output` writes a restart
record, a ParaView file, a summary and a log into `artifacts/hartmann`:

```python
solution = hartmax.solve(problem, output=hartmax.Output("artifacts/hartmann"))
print(f"residual {float(solution.residual):.2e}, flow rate {float(solution.flow_rate):.6g}")
```

```text
residual 2.22e-09, flow rate 0.193358
```

The printed residual comes from the certified solve. The iterative residual
varies a little with the platform.

**3. Check it.** Compare the velocity along $y$ with the exact Hartmann profile
between insulating plates, $u=(1-\cosh(Ha\,y)/\cosh Ha)/(Ha\tanh Ha)$, relative
to its peak:

```python
import numpy as np

faces = np.asarray(problem.grid.faces[1])
y = 0.5 * (faces[1:] + faces[:-1])                     # cell centres across the field
u = np.asarray(solution.velocity[0].data[0])[:, 0]     # the flow is the same at every z
exact = (1.0 - np.cosh(20.0 * y) / np.cosh(20.0)) / (20.0 * np.tanh(20.0))
error = (u - exact) / exact.max()
print(f"L2 {np.sqrt(np.mean(error**2)):.4f}, Linf {abs(error).max():.4f}")
```

```text
L2 0.0114, Linf 0.0168
```

This is the discretisation error, and it falls at second order when the cells in
the Hartmann layer grow with the mesh: `hartmax.duct(20.0, 48, cells_in_layer=12,
walls=dict(z="periodic"))` gives 0.0028 and 0.0042, and 96 cells with 24 in the
layer 0.0007 and 0.0011. The full script writes the errors beside the solved
fields:

```console
python examples/hartmann_example.py
```

## From a TOML file

The command line reads the same objects from a TOML file, in which a table is a
constructor call. `examples/hartmann_case.toml` is the same duct on 32 cells:

```toml
schema_version = 3
name = "hartmann_ha20_toml"
units = "nondimensional"

[problem]
preset = "duct"
ha = 20.0
cells = 32

[output]
dir = "../artifacts/examples/toml_hartmann"
```

Run it:

```console
hartmax examples/hartmann_case.toml
```

The command writes the files of its `[output]` table, which are a restart
record, a ParaView file, the summary and the log. It then prints the summary and
exits nonzero if the solve did not converge. In the summary, `"flow_rate"` reads
0.154647 and `"residual"` is about 5e-09.

Override any key of the file with `table.key=value`, for example a stronger
field:

```console
hartmax examples/hartmann_case.toml problem.ha=40
```
