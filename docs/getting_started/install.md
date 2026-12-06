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
devices; see [Several CPUs, GPUs or nodes](#several-cpus-gpus-or-nodes). The 3-D duct solves run on one device.

| Setting | Default | Change it when |
| --- | --- | --- |
| `JAX_PLATFORMS=cpu` | GPU when a CUDA `jaxlib` is installed | Small sections, where the CPU can beat a GPU; time your case |
| `XLA_PYTHON_CLIENT_PREALLOCATE=false` | JAX preallocates most GPU memory | Several processes share one GPU |

## Several CPUs, GPUs or nodes

The quasi-2D solve (`hartmax.q2d`) shards its grid along `x` over the devices JAX sees and prints the route it
takes, flushed, the first time it runs. `HARTMAX_DEVICES` sets the count: `N` for the first `N` devices (`nx`
must divide by `N`), `all` for every device, and `auto` (the default) for all of them on a grid of at least
2^26 cells and one device below that, where one device is faster. The answer is the single-device one to round-off.

- **Several CPU devices on one host.** `XLA_FLAGS=--xla_force_host_platform_device_count=4 JAX_PLATFORMS=cpu
  HARTMAX_DEVICES=4 python examples/q2d_turbulence_demo.py` makes four logical devices that share the host cores.
- **Several GPUs on one node.** One process sees every GPU: `HARTMAX_DEVICES=all python examples/q2d_turbulence_demo.py`.
- **Several nodes.** Start one process per GPU with `srun --ntasks=8 --gpus-per-task=1 python script.py` and call
  `hartmax.configure(distributed=True)` before the first array is made. It starts `jax.distributed` from the Slurm
  (or MPI, Kubernetes) environment, each process sees all devices, and every process runs the same script with the
  same inputs.

`python scripts/scaling_benchmark.py` times strong and weak scaling this way, cold (compile included) and warm.
The 3-D solves (`duct`, `channel`, `fringe_duct`, `pipe`) use one device; run independent cases, such as a sweep in
Hartmann number, as separate processes, one per device, with `CUDA_VISIBLE_DEVICES` choosing the device.

## Python and TOML pairs

Every script in `examples/` has a deck of the same name that the `hartmax` command runs, for example
`python examples/hunt_example.py` and `hartmax examples/hunt_example.toml`. The script sets its inputs in capitals
at the top and runs straight through; the deck builds the same problem. `hartmann_example.py` pairs with
`hartmann_case.toml` and `heated_duct_example.py` with `heated_duct.toml`.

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
