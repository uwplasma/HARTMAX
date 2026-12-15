# Install HARTMAX

This page installs HARTMAX, picks the device JAX runs on, and explains the two
settings HARTMAX changes for speed. You need Python 3.11–3.13 and JAX 0.7.2 or
later. A plain install runs on the CPU and needs nothing else. The package is
`hartmax` on PyPI; `lmhdx` is its 1.x name and stops at 1.12.

```console
python -m venv .venv
source .venv/bin/activate
python -m pip install hartmax
hartmax --help
```

`hartmax --help` shows how to run a deck or upgrade an older one. HARTMAX does
not support JAX 0.6.2, the last release for Python 3.10, because its CUDA build
crashes when a thermal step's compiled loop runs a second time at production
sizes. SOLVAX's dependency equinox excludes JAX 0.7.0 and 0.7.1. JAX 0.11 and later
need Python 3.12, so Python 3.11 stops at JAX 0.10. Under JAX 0.7.2 to 0.8.1, SOLVAX
0.37 and later warn on import of a CPU miscompilation in those releases
(jax-ml/jax#33479); HARTMAX's tests pass there at their usual tolerances.

## Plotting and accelerators

Add plotting support with:

```console
python -m pip install "hartmax[visualization]"
```

The standard JAX package uses the CPU. For NVIDIA, AMD or Apple accelerators,
follow the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html),
then check which devices JAX sees:

```console
python -c "import jax; print(jax.devices())"
```

A run uses JAX's default device. That is one GPU when a CUDA `jaxlib` is
installed, and otherwise the CPU with XLA's own threads. Periodic Q2D supports
opt-in sharding on one node. Wall-bounded 3-D solves run on one device.
The CLI reports the selected and visible JAX devices on stderr and writes its JSON summary to stdout.

For a small case started in a fresh process, CPU execution can finish sooner because it avoids CUDA startup.
Use `JAX_PLATFORMS=cpu hartmax examples/q2d_turbulence_demo.toml` to select it. Logical CPU devices can
share the same host cores and memory.

| Setting | Default | Change it when |
| --- | --- | --- |
| `JAX_PLATFORMS=cpu` | GPU when a CUDA `jaxlib` is installed | Small sections, where the CPU can beat a GPU; time your case |
| `XLA_PYTHON_CLIENT_PREALLOCATE=false` | JAX preallocates most GPU memory | Several processes share one GPU |

## Python and TOML pairs

Run `python examples/hunt_example.py` or `hartmax examples/hunt_example.toml`.
Scripts list their inputs at the top. The crucible pool uses Python callbacks.
`hartmann_example.py` pairs with `hartmann_case.toml` and `heated_duct_example.py` with `heated_duct.toml`; the other
decks share their script's stem. Tests check that the deck builds the problem of its script for the Hartmann, Hunt,
problem, fringe-duct and heated-duct pairs. The other decks are one run of the script's case: `q2d_turbulence_demo.toml`
starts from a Taylor-Green mode where the script seeds a multi-scale field, `open_duct_inertia_example.toml` is the
Re = 5 case of the script's Re = 5 and 10, and `channel_turbulence_example.toml` has no flux correction or statistics.

## From source

For development, install the repository in editable mode and run the tests:

```console
git clone https://github.com/uwplasma/HARTMAX.git
cd HARTMAX
python -m pip install -e ".[dev,docs]"
python scripts/run_full_test_suite.py
```

## What HARTMAX sets for you

`import hartmax` is lazy and does not start JAX. The first case you build turns
on JAX's persistent compilation cache in the platform user cache, under
`hartmax/jax_compilation/cpus-N` for N available CPUs. An absolute `XDG_CACHE_HOME`
sets the cache root. An unavailable directory leaves caching off. A
new process, or a new Hartmann number on the same mesh, then reuses compiled
solves instead of compiling them again.

- The cache keeps compiles that take over one second, up to 2 GiB per directory.
- The cache shares programs across field values, which makes a repeated warm
  solve 35–60 % slower. For long loops over one compiled function, call
  `hartmax.enable_compilation_cache(share_across_values=False)` first.
- Set `HARTMAX_COMPILATION_CACHE=0` to turn the cache off, or set it to a
  directory to move it.
- The cache stays off on macOS with jaxlib older than 0.10, which can crash
  reading back a large cached program.

HARTMAX sets no XLA flag on its own. `hartmax.configure(gpu_gemm=True)` adds
`--xla_gpu_enable_triton_gemm=false` to `XLA_FLAGS`. This halves the GPU compile time of a steady solve and
makes a warm solve about 10 % slower. Call it before the first array is made. A value you set yourself takes
precedence.

(several-devices-and-nodes)=
## Several devices and nodes

Periodic Q2D slab sharding is supported on one node as a per-device memory option.
The solve prints its FFT route and device count.
Set `HARTMAX_DEVICES=N` to use the first `N` devices, or `all` to use every device.
On one process, leaving the setting unset preserves the input placement, which defaults to one device.
The number of rows `nx` must be a multiple of `N`.
With several devices, each device transforms its local rows along `y`. An all-to-all exchange gives
each device complete columns for the transform along `x`. Each device holds roughly `1/N` of
the field during the transform. Padding, FFT workspaces and saved output frames also consume memory.
The slab transforms need a state placed on the devices, and they support derivatives with respect to the other
arguments, such as the friction or the viscosity. A traced state takes the partitioned FFT of JAX, which is
slower on several devices. This holds for `jax.jit` around `evolve_q2d` and for a derivative with respect to the
state. Place the state first and keep it outside `jit` to use the slab transforms.
The staggered 3-D core runs on one device.

- Several CPU devices: `XLA_FLAGS=--xla_force_host_platform_device_count=4 HARTMAX_DEVICES=4 python case.py`.
- Several GPUs on one node: `HARTMAX_DEVICES=all python case.py`.
- Several nodes (experimental): call `hartmax.configure(distributed=True)` before the first array is made, then
  `srun --ntasks-per-node=4 --gpus-per-node=4 --gpu-bind=none python case.py` with `HARTMAX_DEVICES=all`. It starts
  `jax.distributed` from the Slurm environment, and every process runs the same script. Under `jax.distributed` the
  default is `all`, and the device count must include every process's devices.
  The result fields are global arrays spread over the processes: `np.asarray(result.vorticity)` fails on a process that
  does not hold every shard. Gather first with `jax.experimental.multihost_utils.process_allgather(result.vorticity)`
  and write files from process 0 (`jax.process_index() == 0`).

To measure strong scaling, keep the grid fixed as the device count increases. For weak scaling,
keep the number of rows **per device** fixed. From the repository root, run the CPU benchmark with

```sh
XLA_FLAGS=--xla_force_host_platform_device_count=8 \
  SCALING_SIDE=4096 SCALING_WEAK_ROWS=2048 python scripts/scaling_benchmark.py
```

On A100 GPUs, use `SCALING_SIDE=16384 SCALING_WEAK_ROWS=8192`. This gives a fixed
16,384 × 16,384 strong-scaling grid and an 8,192 × 16,384 slab per device for weak scaling.
One float64 field on the strong grid occupies 2 GiB. Allow space for the integrator's intermediate
fields and Fourier workspaces. For a grid too large to stage on one GPU, construct the initial
field directly on its devices. The benchmark uses `jax.make_array_from_callback` to evaluate only
the rows each device owns. The JSON records the first solve including compilation and the warm
times used to compare device counts.

At 16,384², ten float64 steps took 5.27 s on one 80 GB A100, 5.67 s on two,
and 2.33 s on four GPUs within one node. Four devices gave a 2.26× warm speedup.
On the 4,096² CPU grid, ten steps took 16.44 s with one logical device on a Xeon W-2295
and 12.11 s with eight (1.36×). The logical devices share host cores and memory.
See the [scaling figure](../physics/numerics/solvers.md) for weak scaling and the two-node GPU run.
