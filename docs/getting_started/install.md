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

`hartmax --help` prints the usage of `hartmax CASE.toml` and `hartmax upgrade`. HARTMAX does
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
installed, and otherwise the CPU with XLA's own threads. One run stays on one device.
The exception is a uniform periodic duct in float64, whose axial cells
`hartmax.core3d.ChannelProblem(x_mesh=...)` spreads over a one-axis mesh. It is
checked for correctness, and its scaling is not measured yet.
`hartmax.ensemble` spreads independent members over every local device.

| Setting | Default | Change it when |
| --- | --- | --- |
| `JAX_PLATFORMS=cpu` | GPU when a CUDA `jaxlib` is installed | Small sections, where the CPU can beat a GPU; time your case |
| `XLA_PYTHON_CLIENT_PREALLOCATE=false` | JAX preallocates most GPU memory | Several processes share one GPU |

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
