"""Strong and weak scaling of the quasi-2D solve over devices, cold and warm, written as JSON.

Run it as it is on any machine (``python scripts/scaling_benchmark.py``); under ``srun`` with one process per GPU
it joins ``jax.distributed`` and times the full device count. Set ``XLA_FLAGS=--xla_force_host_platform_device_count=N``
for N logical CPU devices. Cold is the first call of a fresh program (compile included, persistent cache off); warm is
the median of the calls after it. Strong scaling keeps the grid ``SIDE x SIDE``; weak keeps ``WEAK_ROWS x SIDE``
cells per device. The route is the library's own: ``HARTMAX_DEVICES`` is set per count.
"""

import json
import os
import platform
import time

os.environ["HARTMAX_COMPILATION_CACHE"] = "0"

import jax
import numpy as np

import hartmax

SIDE = int(os.environ.get("SCALING_SIDE", 1024))  # strong grid is SIDE x SIDE, divisible by every count
WEAK_ROWS = int(os.environ.get("SCALING_WEAK_ROWS", 128))  # rows of x per device in the weak series
STEPS = int(os.environ.get("SCALING_STEPS", 20))
REPEATS = int(os.environ.get("SCALING_REPEATS", 5))
MACHINE = os.environ.get("SCALING_MACHINE", platform.node())  # the name the figure legend shows
OUTPUT = os.environ.get("SCALING_OUTPUT", "scaling.json")
X64 = os.environ.get("SCALING_X64", "1") == "1"

hartmax.configure(dtype="float64" if X64 else "float32", distributed="SLURM_NTASKS" in os.environ and int(os.environ["SLURM_NTASKS"]) > 1)  # fmt: skip
total = jax.device_count()
counts = [total] if jax.process_count() > 1 else [n for n in (1, 2, 4, 8, 16) if n <= total]


def run(nx, ny, count):
    """One timed solve of an nx x ny grid on the first ``count`` devices: (cold, warm median, warm samples)."""
    jax.clear_caches()  # a cold call compiles, even for a shape an earlier row has used
    os.environ["HARTMAX_DEVICES"] = str(count)
    k = np.hypot(
        np.fft.fftfreq(nx)[:, None] * ny, np.fft.fftfreq(ny)[None, :] * ny
    )  # wavenumbers of an nx x ny grid of spacing 2 pi / ny
    phase = np.exp(2j * np.pi * np.random.default_rng(0).random((nx, ny)))
    field = np.fft.ifftn(np.where(k > 0, (k / 12) ** 4 * np.exp(-2 * (k / 12) ** 2), 0) * phase).real
    field *= 4 / np.sqrt(np.mean(field**2))
    problem = hartmax.q2d.Q2DProblem(
        jax.numpy.asarray(field),
        length=(2.0 * np.pi * nx / ny, 2.0 * np.pi),
        viscosity=2.0e-4,
        hartmann_friction=2.0e-2,
        dt=min(2.0e-3, 2.0 / ny),  # keeps the Courant number below one as the grid refines
        steps=STEPS,
        history_stride=STEPS,
    )
    times = []
    for _ in range(1 + REPEATS):
        started = time.perf_counter()
        result = hartmax.solve(problem)
        jax.block_until_ready(result.vorticity)
        times.append(time.perf_counter() - started)
        assert result.status == "completed", result.status
    return times[0], float(np.median(times[1:])), times[1:]


report = {
    "machine": MACHINE,
    "host": platform.node(),
    "platform": jax.devices()[0].platform,
    "device_kind": jax.devices()[0].device_kind,
    "devices": total,
    "processes": jax.process_count(),
    "jax": jax.__version__,
    "x64": X64,
    "steps": STEPS,
    "strong": [],
    "weak": [],
}
for kind, shape in (("strong", lambda n: (SIDE, SIDE)), ("weak", lambda n: (WEAK_ROWS * n, SIDE))):
    for count in counts:
        nx, ny = shape(count)
        cold, warm, samples = run(nx, ny, count)
        row = {"devices": count, "shape": [nx, ny], "cold_s": cold, "warm_s": warm, "warm_samples": samples}
        report[kind].append(row)
        print(kind, row, flush=True)
if jax.process_index() == 0:
    with open(OUTPUT, "w") as handle:
        json.dump(report, handle, indent=1)
    print("wrote", OUTPUT, flush=True)
