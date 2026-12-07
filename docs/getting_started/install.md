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

`hartmax --help` lists the commands `run`, `benchmark` and `validate`. HARTMAX does
not support JAX 0.6.2, the last release for Python 3.10, because its CUDA build
crashes when a thermal step's compiled loop runs a second time at production
sizes. SOLVAX's dependency equinox excludes JAX 0.7.0 and 0.7.1.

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
installed, and otherwise the CPU with XLA's own threads. The quasi-2D solve also runs over several
devices; see [Several devices and nodes](#several-devices-and-nodes). The 3-D duct solves run on one device.

| Setting | Default | Change it when |
| --- | --- | --- |
| `JAX_PLATFORMS=cpu` | GPU when a CUDA `jaxlib` is installed | Small sections, where the CPU can beat a GPU; time your case |
| `XLA_PYTHON_CLIENT_PREALLOCATE=false` | JAX preallocates most GPU memory | Several processes share one GPU |

## Python and TOML pairs

Every script in `examples/` has a deck that the `hartmax` command runs, for example `python examples/hunt_example.py`
and `hartmax examples/hunt_example.toml`. The script sets its inputs in capitals at the top and runs straight through.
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
on JAX's persistent compilation cache in `~/.cache/hartmax/jax_compilation`. A
new process, or a new Hartmann number on the same mesh, then reuses compiled
solves instead of compiling them again.

- The cache keeps compiles that take over one second, up to 2 GiB in total.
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

## Several devices and nodes

The quasi-2D solve (`hartmax.q2d`) can shard its state along `x` over the devices JAX sees, and prints the route
once, flushed: `hartmax q2d 4096x4096: 1 of 4 gpu devices, 1 process(es); HARTMAX_DEVICES=N or all uses more`.
`HARTMAX_DEVICES=N` uses the first `N` devices (`nx` must divide by `N`) and `all` uses every device; the default is
one device; a value that is not a positive integer or `all` is refused with a message. The answer matches the single-device one to round-off. Sharding is opt-in because it is slower than one device
today: XLA falls back to replicated execution for the sharded FFT and gathers the state for every transform (see the
scaling figure, `docs/_static/device_scaling.webp`). Use it only for grids that do not fit one device. The staggered 3-D
core runs on one device. Run independent cases on the other devices as separate processes
(`CUDA_VISIBLE_DEVICES=1 python case.py`).

- Several CPU devices: `XLA_FLAGS=--xla_force_host_platform_device_count=4 HARTMAX_DEVICES=4 python case.py`.
- Several GPUs on one node: `HARTMAX_DEVICES=all python case.py`.
- Several nodes: call `hartmax.configure(distributed=True)` before the first array is made, then
  `srun --ntasks-per-node=4 --gpus-per-node=4 --gpu-bind=none python case.py` with `HARTMAX_DEVICES=all`. It starts
  `jax.distributed` from the Slurm environment, and every process runs the same script. Under `jax.distributed` the
  default is `all`, and any other value is refused, since each process would otherwise compute its own full copy.
  The result fields are global arrays spread over the processes: `np.asarray(result.vorticity)` fails on a process that
  does not hold every shard. Gather first with `jax.experimental.multihost_utils.process_allgather(result.vorticity)`
  and write files from process 0 (`jax.process_index() == 0`).

`scripts/scaling_benchmark.py` times cold (compile included) and warm solves for strong and weak scaling and writes JSON.
