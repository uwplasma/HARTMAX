"""Time cold and warm quasi-2D solves on a fixed grid and at fixed cells per device.

Run ``python -u scripts/scaling_benchmark.py``. For logical CPU devices, set
``XLA_FLAGS=--xla_force_host_platform_device_count=N``. Under ``srun`` with one
process per GPU, every rank joins JAX distributed and uses the full device count.

The square strong grid defaults to 4096 on CPU and 16384 on GPU. The weak grid
has half that many rows per device and the same width. Set ``SCALING_SIDE`` and
``SCALING_WEAK_ROWS`` to override them. ``SCALING_COUNTS`` selects a comma-separated
subset of the available device counts. ``SCALING_STEPS`` and ``SCALING_REPEATS``
control the solve length and the number of warm samples. The JSON report is
written to ``SCALING_OUTPUT`` (default ``scaling.json``) after each completed row.

Cold time includes compilation after input placement. Warm time is the median
of the following solves. GPU allocator peaks are cumulative within each process.
"""

import json
import os
import time
from pathlib import Path

import jax
import numpy as np
from jax.experimental import multihost_utils
from jax.sharding import Mesh, NamedSharding, PartitionSpec

import hartmax
from hartmax.q2d import Q2DProblem


def initial_field(nx, ny, devices, dtype):
    """Evaluate the same periodic multimode field directly on each addressable slab."""
    sharding = NamedSharding(Mesh(np.array(devices), ("x",)), PartitionSpec("x", None))

    def slab(index):
        rows, cols = index
        x = (2.0 * np.pi / nx) * np.arange(*rows.indices(nx))[:, None]
        y = (2.0 * np.pi / ny) * np.arange(*cols.indices(ny))[None, :]
        kx = [max(1, round(mode * nx / ny)) for mode in (4, 6, 10)]
        field = 4.0 * np.sin(kx[0] * x) * np.cos(7.0 * y)
        field += 3.0 * np.cos(kx[1] * x) * np.sin(5.0 * y)
        field += 2.0 * np.sin(kx[2] * x) * np.sin(3.0 * y)
        return field.astype(dtype, copy=False)

    return jax.make_array_from_callback((nx, ny), sharding, slab)


def run(nx, ny, devices, steps, repeats, dtype):
    """Time the public solve after placing its input and disabling compilation caches."""
    count = len(devices)
    os.environ["HARTMAX_DEVICES"] = str(count)
    field = initial_field(nx, ny, devices, dtype)
    problem = Q2DProblem(
        field,
        length=(2.0 * np.pi * nx / ny, 2.0 * np.pi),
        viscosity=2.0e-4,
        hartmann_friction=2.0e-2,
        dt=min(2.0e-3, 2.0 / ny),
        steps=steps,
    )
    jax.block_until_ready((problem.initial_vorticity, problem.forcing))
    jax.clear_caches()
    distributed = jax.process_count() > 1
    times = []
    for sample in range(1 + repeats):
        if distributed:
            multihost_utils.sync_global_devices(f"scaling-{nx}-{ny}-{count}-{sample}")
        started = time.perf_counter()
        result = hartmax.solve(problem)
        jax.block_until_ready((result.vorticity, result.spectrum, result.velocity_x, result.velocity_y))
        times.append(time.perf_counter() - started)
        if result.status != "completed":
            raise RuntimeError(f"{nx} x {ny} on {count} devices: {result.status}")
        del result
    if distributed:
        times = multihost_utils.process_allgather(np.array(times)).max(axis=0).tolist()
    return times[0], float(np.median(times[1:])), times[1:]


def allocator_peaks(devices):
    """The GPU allocator high-water marks since process start, where supported."""
    peaks = [
        (device.memory_stats() or {}).get("peak_bytes_in_use", 0)
        for device in devices
        if device.process_index == jax.process_index()
    ]
    if jax.process_count() > 1:
        peaks = multihost_utils.process_allgather(np.asarray(peaks, dtype=np.float64)).ravel().tolist()
    return [int(peak) for peak in peaks]


def main():
    jax.config.update("jax_enable_compilation_cache", False)
    os.environ["HARTMAX_COMPILATION_CACHE"] = "0"
    x64 = os.environ.get("SCALING_X64", "1") == "1"
    dtype = "float64" if x64 else "float32"
    distributed = int(os.environ.get("SLURM_NTASKS", "1")) > 1
    hartmax.configure(dtype=dtype, distributed=distributed)
    devices = jax.devices()
    total = len(devices)
    platform = devices[0].platform
    side = int(os.environ.get("SCALING_SIDE", 4096 if platform == "cpu" else 16384))
    weak_rows = int(os.environ.get("SCALING_WEAK_ROWS", side // 2))
    steps = int(os.environ.get("SCALING_STEPS", 10))
    repeats = int(os.environ.get("SCALING_REPEATS", 3))
    output = Path(os.environ.get("SCALING_OUTPUT", "scaling.json"))
    output_tmp = output.with_suffix(output.suffix + ".tmp")
    counts = [total] if distributed else [n for n in (1, 2, 4, 8, 16) if n <= total]
    if selected := os.environ.get("SCALING_COUNTS"):
        counts = [int(count) for count in selected.split(",")]
    if side < 4 or weak_rows < 4 or steps < 1 or repeats < 1:
        raise ValueError("grid dimensions must be at least four and steps and repeats must be positive")
    if any(not 1 <= count <= total or side % count or (distributed and count != total) for count in counts):
        raise ValueError(
            f"device counts must divide SCALING_SIDE, with at most {total} devices (all under srun)"
        )

    report = {
        "machine": os.environ.get("SCALING_MACHINE", devices[0].device_kind),
        "platform": platform,
        "device_kind": devices[0].device_kind,
        "devices": total,
        "processes": jax.process_count(),
        "jax": jax.__version__,
        "x64": x64,
        "steps": steps,
        "fft": "slab",
        "strong": [],
        "weak": [],
    }
    for count in counts:
        for kind, nx in (("strong", side), ("weak", weak_rows * count)):
            cold, warm, samples = run(nx, side, devices[:count], steps, repeats, dtype)
            row = {
                "devices": count,
                "shape": [nx, side],
                "cold_s": cold,
                "warm_s": warm,
                "warm_samples": samples,
            }
            if platform == "gpu" and any(peaks := allocator_peaks(devices[:count])):
                row["allocator_peak_bytes_since_start"] = peaks
            report[kind].append(row)
            if jax.process_index() == 0:
                print(kind, row)
                output_tmp.write_text(json.dumps(report, indent=1) + "\n")
                output_tmp.replace(output)
    if jax.process_index() == 0:
        print("wrote", output)
    if distributed:
        jax.distributed.shutdown()


if __name__ == "__main__":
    main()
