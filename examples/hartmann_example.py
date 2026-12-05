"""Solve Hartmann flow between two plates and compare it with the exact Hartmann profile.

Edit the inputs below, then run ``python examples/hartmann_example.py``.
Outputs are written beneath the ignored ``artifacts/`` directory.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import hartmax

# Inputs: the Hartmann number, the cells across the channel and where the files go.
OUTPUT_DIR = Path("artifacts/examples/hartmann")
HARTMANN_NUMBER = 20.0
CELLS = 24

# Set up the channel: the duct preset (half-width one, unit properties, unit pressure gradient, field
# along y) with its side walls replaced by a periodic axis, so only the two Hartmann walls at y = -1, 1 remain.
hartmax.configure(dtype="float64")
problem = hartmax.duct(HARTMANN_NUMBER, CELLS, walls=dict(z="periodic"))

# Run: one certified conjugate-gradient solve on the staggered core; the Output writes the record,
# the ParaView file and the summary.
print(f"Solving Hartmann flow at Ha = {HARTMANN_NUMBER:g} on {CELLS} cells across the field...", flush=True)
solution = hartmax.solve(problem, output=hartmax.Output(str(OUTPUT_DIR)))
print(f"  residual {float(solution.residual):.2e}, flow rate {float(solution.flow_rate):.6g}", flush=True)

# Compare with the exact profile of insulating plates, u = (1 - cosh(Ha y) / cosh Ha) / (Ha tanh Ha).
faces = np.asarray(problem.grid.faces[1])
y = 0.5 * (faces[1:] + faces[:-1])
u = np.asarray(solution.velocity[0].data[0])[:, 0]
ha = HARTMANN_NUMBER
exact = (1.0 - np.cosh(ha * y) / np.cosh(ha)) / (ha * np.tanh(ha))
error = (u - exact) / exact.max()
summary = {
    "case": "hartmann",
    "analytical_profile": {
        "l2_error": float(np.sqrt(np.mean(error**2))),
        "linf_error": float(abs(error).max()),
    },
    "residual": float(solution.residual),
    "flow_rate": float(solution.flow_rate),
}
summary_path = OUTPUT_DIR / "hartmann_summary.json"
summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print(
    f"Analytical profile error (velocity / peak): L2 {summary['analytical_profile']['l2_error']:.3e}, Linf {summary['analytical_profile']['linf_error']:.3e}"
)
print(f"Wrote {summary_path}")
