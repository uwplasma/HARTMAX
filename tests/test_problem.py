"""The 2.0 interface (plan H4.1): Problem, the presets and solve agree with the kernels they wrap.

The kernel constructors ``duct_problem`` and ``axial.fringe_duct`` are the presets through ``channel_kernel``, so
one cheap check pins that each pair builds the same object. The run tests compare ``solve`` on a ``Problem`` with the
kernel run it dispatches to, bit for bit. The derivative tests differentiate the leaves of a ``Problem`` with Taylor
remainders, central differences and the JVP/VJP pairing.
"""

import contextlib
import dataclasses
import inspect
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import hartmax
from hartmax import Problem, Solver, duct
from hartmax.axial import fringe_duct as kernel_fringe_duct
from hartmax.core3d import RK3, ChannelProblem, _motional, advance, duct_problem, face_currents
from hartmax.fields import Fringe, Func, Table, Uniform
from hartmax.grid import CENTER, NEUMANN, PERIODIC, BoundaryCondition, Field, Grid, axis, uniform_faces
from hartmax.ops import divergence
from hartmax.pipe import pipe_problem
from hartmax.problem import (
    _BKZ_DOMAINS,
    Open,
    Sides,
    Thermal,
    Wall,
    bulk_ratio,
    channel,
    channel_kernel,
    fringe_duct,
    pipe,
    q2d,
)
from hartmax.q2d import evolve_q2d, make_q2d_case, solve_q2d
from hartmax.steady import solve_compiled
from hartmax.thermal import (
    ThermalProblem,
    advance_thermal,
    build_thermal_step,
    initial_thermal_state,
    thermal_boundary,
)
from hartmax.units import WallLayer

pytestmark = pytest.mark.numerical


def _same(first, second) -> bool:
    return all(
        np.array_equal(a, b) for a, b in zip(jax.tree.leaves(first), jax.tree.leaves(second), strict=True)
    )


def _near(first, second, rel=1e-13) -> bool:
    """Equal to ``rel`` of each leaf's largest magnitude: the round-off of the same steps compiled differently."""
    leaves = zip(jax.tree.leaves(first), jax.tree.leaves(second), strict=True)
    return all(np.max(np.abs(np.subtract(a, b))) <= rel * np.max(np.abs(a)) for a, b in leaves)


def _fresh(code: str) -> str:
    """Run ``code`` in a new process as a user's starts (no x64, no compilation cache); return what it prints."""
    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in ("JAX_ENABLE_X64", "JAX_DEFAULT_MATMUL_PRECISION")
        and not key.startswith(("JAX_COMPILATION_CACHE", "JAX_PERSISTENT_CACHE"))
    }
    environment["HARTMAX_COMPILATION_CACHE"] = "0"
    run = [sys.executable, "-c", code]
    return subprocess.run(
        run, check=True, timeout=120, env=environment, capture_output=True, text=True
    ).stdout


def test_importing_the_facade_changes_no_jax_configuration():
    """The new modules flip no x64, pin no precision and open no cache; ``configure`` does it, explicitly."""
    code = """
import jax
import hartmax, hartmax.fields, hartmax.problem, hartmax.solver
assert not jax.config.jax_enable_x64
assert jax.config.jax_default_matmul_precision is None
assert jax.config.jax_compilation_cache_dir is None
hartmax.configure(dtype="float64")
assert jax.config.jax_enable_x64 and jax.config.jax_default_matmul_precision == "highest"
try:
    hartmax.configure(dtype="float16")
except ValueError:
    pass
else:
    raise AssertionError
"""
    _fresh(code)


def test_axis_is_one_dispatcher_over_the_face_constructors():
    from hartmax.grid import geometric_faces, tanh_faces, wall_resolving_faces

    assert np.array_equal(axis(8, -1, 1), uniform_faces(8, -1, 1))
    assert np.array_equal(axis(8, -1, 1, beta=2.0), tanh_faces(8, -1, 1, 2.0))
    assert np.array_equal(axis(8, 0, 1, ratio=1.2), geometric_faces(8, 0, 1, 1.2))
    assert np.array_equal(
        axis(24, -1, 1, layer_thickness=0.1, cells_in_layer=4, max_ratio=None),
        wall_resolving_faces(24, -1, 1, layer_thickness=0.1, cells_in_layer=4, max_ratio=None),
    )
    with pytest.raises(ValueError, match="one of"):
        axis(8, -1, 1, beta=2.0, ratio=1.2)
    with pytest.raises(ValueError, match="blend"):
        axis(8, -1, 1, blend=1.5)


def test_the_kzb_blend_reproduces_the_published_wall_cells():
    """Krasnov, Zikanov and Boeck 2012: z = 0.96 sin(pi xi / 2) + 0.04 xi on 768 cells (plan T7)."""
    widths = np.diff(axis(768, -1.0, 1.0, blend=0.96))
    assert widths.min() == pytest.approx(1.12e-4, rel=1e-2)
    assert widths.max() == pytest.approx(4.03e-3, rel=1e-2)
    faces = axis(768, -1.0, 1.0, blend=0.96)
    assert faces[0] == -1.0 and faces[-1] == 1.0 and np.allclose(faces, -faces[::-1], atol=1e-15)
    assert np.allclose(axis(8, 0.0, 2.0, blend=1e-12), uniform_faces(8, 0.0, 2.0), atol=1e-9)


_SMALL_FRINGE = dict(
    wall_conductance=0.02,
    half_length=1.0,
    upstream=2.0,
    downstream=2.0,
    spacing=1.0,
    cells=8,
    cells_in_layer=2,
)


def test_the_kernel_constructors_build_the_objects_of_the_presets():
    """``duct_problem`` and ``axial.fringe_duct`` are the presets through ``channel_kernel``; ``pipe_problem``
    shares ``pipe_grid``. A layer as thick as the half-width (Ha <= 1) is no layer: that axis is uniform."""
    fields = dataclasses.astuple
    for ha, conductance in ((20.0, 0.05), (0.5, 0.0), (1.0, 0.0)):
        kernel = duct_problem(hartmann=ha, cells=12, cells_in_layer=2, wall_conductance=conductance)
        preset = channel_kernel(duct(ha, 12, cells_in_layer=2, wall_conductance=conductance))[0]
        assert _same(fields(kernel), fields(preset))
        if ha <= 1.0:
            for faces in kernel.grid.faces[1:]:
                np.testing.assert_allclose(faces, uniform_faces(12, -1.0, 1.0), rtol=0, atol=1e-15)
    kernel = kernel_fringe_duct(hartmann=10.0, **_SMALL_FRINGE)
    assert _same(fields(kernel), fields(channel_kernel(fringe_duct(10.0, **_SMALL_FRINGE))[0]))
    preset, kernel = (
        pipe(10, 16, 24, wall_conductance=0.02),
        pipe_problem(hartmann=10, radial=16, azimuthal=24, wall_conductance=0.02),
    )
    assert _same(preset.grid.faces, kernel.grid.faces) and preset.grid.geometry == kernel.grid.geometry
    assert (preset.B.strength, preset.bc[0].conductance, preset.forcing[2]) == (
        kernel.hartmann,
        kernel.wall_conductance,
        kernel.forcing,
    )
    with pytest.raises(NotImplementedError, match="Stokes"):
        hartmax.solve(preset.replace(advection="central"), Solver(method="newton"))
    for wall in (Wall(slip=True), Wall(grounded=True)):
        with pytest.raises(NotImplementedError, match="free surface or electrode"):
            hartmax.solve(preset.replace(bc=(wall,) + preset.bc[1:]))


def test_resolved_walls_are_the_kernel_wall_layers():
    new = duct(
        10,
        32,
        walls=dict(
            y=Wall(layers=(WallLayer("lithium", 0.5, 0.1, 4),)),
            z=Wall(layers=(WallLayer("steel", 1e-12, 0.1, 4),)),
        ),
    )
    base = duct_problem(hartmann=10.0, cells=32)
    conducting, insulating = ((0.5,) * 4, (0.025,) * 4), ((1e-12,) * 4, (0.025,) * 4)
    old = ChannelProblem(
        base.grid,
        base.conditions,
        magnetic_field=base.magnetic_field,
        forcing=(1.0, 0.0, 0.0),
        dt=1.0,
        wall_layers=(None, (conducting, conducting), (insulating, insulating)),
    )
    found, expected = hartmax.solve(new), hartmax.solve(old)
    assert _same(found.velocity, expected.velocity) and _same(found.potential, expected.potential)


def test_a_flow_rate_sets_the_drive_of_the_stokes_duct_exactly():
    unit, driven = hartmax.solve(duct(20, 32)), hartmax.solve(duct(20, 32, flow_rate=4.0))
    assert float(driven.flow_rate) == pytest.approx(4.0, rel=1e-13)
    assert float(driven.pressure_gradient) == pytest.approx(4.0 / float(unit.flow_rate), rel=1e-13)
    scaled = jax.tree.map(lambda a: a * driven.pressure_gradient, unit.velocity)
    assert _same(scaled, driven.velocity)
    with pytest.raises(ValueError, match="not both"):
        hartmax.solve(duct(20, 32).replace(flow_rate=4.0))
    with pytest.raises(NotImplementedError, match="constant-flux"):
        hartmax.solve(duct(20, 32, flow_rate=4.0, advection="central"))


def test_the_open_axis_takes_an_inlet_profile_and_a_thermal_wall_its_temperature():
    from hartmax.problem import channel_kernel, thermal_kernel

    problem = fringe_duct(10.0, upstream=2.0, downstream=2.0, spacing=1.0, cells=8, cells_in_layer=2)
    profile = np.linspace(0.0, 1.0, 64).reshape(8, 8)
    kernel, forcing, scale, rate, _ = channel_kernel(
        problem.replace(bc=(Open(profile), Wall(0.02), Wall(0.02)))
    )
    assert (
        kernel.open_axis == 0
        and kernel.conditions[0].is_mixed
        and np.array_equal(kernel.conditions[0].lower, profile)
    )
    assert forcing is None and scale == 1.0 and rate == 1.0
    closed = duct(10, 24).replace(
        bc=("periodic", Sides(Wall(temperature=1.0), Wall(heat_flux=2.0)), Wall(heat_flux=0.0)),
        thermal=Thermal(1.0, 0.5, 0.0),
    )
    heated = thermal_kernel(closed, channel_kernel(closed)[0])
    assert heated.thermal_conditions[1].kinds == ("dirichlet", "neumann")
    assert heated.thermal_conditions[1].lower == 1.0 and heated.thermal_conditions[1].upper == -2.0 / 0.5
    with pytest.raises(NotImplementedError, match="heat transport in an open duct is not implemented"):
        thermal_kernel(problem.replace(thermal=Thermal(1.0, 0.5, 0.0)), kernel)


def test_the_q2d_preset_is_the_kernel_q2d_bit_for_bit_and_differentiates_in_its_coefficients():
    problem = q2d(shape=(16, 16))
    found = hartmax.solve(problem, Solver(dt=0.01, steps=20))
    case = make_q2d_case(shape=(16, 16), dt=0.01, steps=20)  # float32 arrays; the Solver's dtype is float64
    expected = solve_q2d(
        dataclasses.replace(case, initial_vorticity=case.initial_vorticity.astype(jnp.float64))
    )
    assert np.array_equal(found.fields["vorticity"], expected.vorticity)
    assert np.array_equal(found.fields["velocity"][0], expected.velocity_x)

    def energy(p):
        return jnp.sum(hartmax.solve(p, Solver(dt=0.01, steps=20)).fields["vorticity"] ** 2)

    gradient = jax.grad(energy)(problem)
    old = jax.grad(
        lambda nu, friction: jnp.sum(
            evolve_q2d(
                problem.initial_vorticity.astype(jnp.float64),
                viscosity=nu,
                hartmann_friction=friction,
                dt=0.01,
                steps=20,
            )[0]
            ** 2
        ),
        argnums=(0, 1),
    )(problem.viscosity, problem.hartmann_friction)
    assert float(gradient.viscosity) == pytest.approx(float(old[0]), rel=1e-12)
    assert float(gradient.hartmann_friction) == pytest.approx(float(old[1]), rel=1e-12)
    with pytest.raises(ValueError, match="dt and steps"):
        hartmax.solve(problem)


def _heated_duct():
    grid = Grid(uniform_faces(1, 0.0, 1.0), uniform_faces(8, -1.0, 1.0), uniform_faces(8, -1.0, 1.0))
    new = Problem(
        grid,
        bc=("periodic", Wall(heat_flux=0.0), Sides(Wall(heat_flux=0.0), Wall(heat_flux=1.0))),
        B=Uniform(0.0, 10.0, 0.0),
        forcing=(1.0, 0.0, 0.0),
        thermal=Thermal(
            1.0, 0.05, 0.0, expansion_coefficient=0.02, gravity=(0.0, 0.0, -1.0), heat_source=0.5
        ),
    )
    wall = BoundaryCondition(NEUMANN)
    flow = ChannelProblem(
        grid,
        (BoundaryCondition(PERIODIC), wall, wall),
        magnetic_field=(0.0, 10.0, 0.0),
        forcing=(1.0, 0.0, 0.0),
        dt=2.0e-3,
    )
    conditions = (
        BoundaryCondition(PERIODIC),
        thermal_boundary("heat_flux", conductivity=0.05),
        thermal_boundary("heat_flux", 0.0, 1.0, conductivity=0.05),
    )
    heated = ThermalProblem(
        flow,
        conditions,
        specific_heat=1.0,
        thermal_conductivity=0.05,
        reference_temperature=0.0,
        expansion_coefficient=0.02,
        gravity=(0.0, 0.0, -1.0),
    )
    return new, flow, heated


def test_the_heated_duct_run_is_the_kernel_thermal_run_bit_for_bit():
    new, flow, heated = _heated_duct()
    found = hartmax.solve(new, Solver(dt=2.0e-3, steps=40))
    state = initial_thermal_state(heated, 0.0)
    source = Field(jnp.full(flow.grid.shape, 0.5), (CENTER,) * 3, flow.grid)
    step = build_thermal_step(heated, dtype=jnp.result_type(float))
    # The heat is an argument, as in `solve`: captured, XLA may fold it into a program that rounds differently.
    final, history = jax.jit(lambda s, heat: advance_thermal(step, s, heat, 40))(state, source)
    assert _same((found.temperature, found.velocity), (final.temperature, final.velocity))
    assert _same(found.history, history)
    assert bool(jnp.all(found.history.finite)) and found.history.heat_balance_residual.shape == (40,)
    # Restarting from the end state is the same as going on: 20 + 20 steps equal 40 steps.
    half = hartmax.solve(new, Solver(dt=2.0e-3, steps=20), start=None)
    from hartmax.thermal import ThermalState

    compiled = hartmax.solver._thermal_program.cache_info()
    resumed = hartmax.solve(
        new,
        Solver(dt=2.0e-3, steps=20),
        start=ThermalState(half.velocity, half.temperature, jnp.asarray(20 * 2.0e-3)),
    )
    assert np.max(np.abs(np.asarray(resumed.temperature.data) - np.asarray(final.temperature.data))) < 1e-12
    # The second chunk runs the first one's program: one compile for a run in chunks.
    now = hartmax.solver._thermal_program.cache_info()
    assert now.hits == compiled.hits + 1 and now.currsize == compiled.currsize
    with pytest.raises(ValueError, match="no start and no heat"):
        hartmax.solve(new)
    # A heat source and an initial temperature are leaves, differentiated through the scan.
    solver = Solver(dt=2.0e-3, steps=5)

    def heat(source, start):
        thermal = dataclasses.replace(new.thermal, heat_source=source, initial_temperature=start)
        return jnp.sum(hartmax.solve(new.replace(thermal=thermal), solver).temperature.data)

    slope = jax.grad(heat, argnums=(0, 1))(0.5, 0.0)
    step = 1.0e-4
    central = [
        (heat(0.5 + step, 0.0) - heat(0.5 - step, 0.0)) / (2 * step),
        (heat(0.5, step) - heat(0.5, -step)) / (2 * step),
    ]
    assert [float(g) for g in slope] == pytest.approx([float(c) for c in central], rel=1e-6)
    with pytest.raises(NotImplementedError, match="concrete drive"):
        jax.grad(lambda q: jnp.sum(hartmax.solve(q, solver).temperature.data))(new)


def test_the_unsteady_duct_is_the_kernel_projection_run_bit_for_bit(tmp_path):
    problem = duct(5, 12, cells_in_layer=3)
    run = hartmax.solve(problem, Solver(dt=0.01, steps=8))
    kernel = ChannelProblem(
        problem.grid,
        duct_problem(hartmann=5.0, cells=12, cells_in_layer=3).conditions,
        magnetic_field=(0.0, 5.0, 0.0),
        forcing=(1.0, 0.0, 0.0),
        dt=0.01,
    )
    expected = advance(kernel, 8, viscous=kernel.viscous_factorizations())
    assert _same(run.velocity, expected.velocity) and _same(run.pressure, expected.pressure)
    assert np.array_equal(run.history["kinetic_energy"], expected.kinetic_energy)
    scheme = hartmax.core3d.RK3  # the same step under the three-stage scheme, which is rk3
    stages = advance(kernel, 8, viscous=kernel.viscous_factorizations(scheme), scheme=scheme)
    three = hartmax.solve(problem, Solver(method="rk3", dt=0.01, steps=8))
    assert _same(three.velocity, stages.velocity) and not _same(three.velocity, run.velocity)
    # The explicit Lorentz force reaches the kernel, and survives the TOML round trip.
    explicit = dataclasses.replace(kernel, magnetic_damping="explicit")
    from hartmax.config import dumps, load

    path = tmp_path / "explicit.toml"
    path.write_text(dumps(problem, Solver(dt=0.01, steps=8, magnetic_damping="explicit")))
    found = hartmax.solve(problem, load(path).solver)
    expected = advance(explicit, 8, viscous=explicit.viscous_factorizations())
    assert _same(found.velocity, expected.velocity) and not _same(found.velocity, run.velocity)
    # Under cfl the bound is checked at dt, the largest step, not at the kernel's placeholder step of 1.
    held = hartmax.solve(problem, Solver(dt=0.01, steps=2, cfl=0.5, magnetic_damping="explicit"))
    assert bool(np.all(held.history["finite"]))
    with pytest.raises(ValueError, match="under 2"):
        hartmax.solve(problem, Solver(dt=0.1, steps=2, cfl=0.5, magnetic_damping="explicit"))


def test_a_run_in_time_returns_the_potential_and_currents_of_the_velocity_it_returns(tmp_path):
    """The step's own potential is its last stage's start, a step behind; the Solution's closes the charge balance.

    The lag is first order in dt: 8.9 % of the potential from rest at dt 2e-3 after 10 Euler steps.
    """
    problem = duct(5, 12, cells_in_layer=3)
    for method in ("euler", "rk3"):
        run = hartmax.solve(problem, Solver(method=method, dt=0.01, steps=4))
        kernel = channel_kernel(problem, 0.01)[0]
        potential, currents, _ = face_currents(run.velocity, kernel)
        assert _near(run.potential, potential, 1e-12) and _near(run.currents, currents, 1e-12)
        scheme = RK3 if method == "rk3" else hartmax.core3d.EULER
        stage = advance(kernel, 4, viscous=kernel.viscous_factorizations(scheme), scheme=scheme).potential
        assert not _near(stage, potential, 1e-3)
        source = float(jnp.max(jnp.abs(divergence(_motional(run.velocity, kernel)[3]).data)))
        assert float(jnp.max(jnp.abs(divergence(run.currents).data))) < 1e-10 * source
    # A thin conducting wall solves for the potential with its own factorization.
    walled = duct(5, 12, cells_in_layer=3, wall_conductance=0.05)
    run = hartmax.solve(walled, Solver(dt=0.01, steps=4))
    potential, currents, _ = face_currents(run.velocity, channel_kernel(walled, 0.01)[0])
    assert _near(run.potential, potential, 1e-12) and _near(run.currents, currents, 1e-12)
    # A written run writes the same fields, and its record still restarts it bit for bit.
    out = hartmax.solve(problem, Solver(dt=0.01, steps=4), output=hartmax.Output(str(tmp_path), every=2))
    resumed = hartmax.solve(problem, Solver(dt=0.01, steps=2), start=tmp_path / "run_000002.npz")
    assert _same(resumed.velocity, out.velocity) and _same(resumed.potential, out.potential)


def test_a_run_in_time_holds_its_flow_rate_and_ends_at_the_steady_drive(tmp_path):
    # It ran a flow_rate problem at the unit drive with no error: target 2.0, flux 0.95 after 50 Euler steps.
    from hartmax.core3d import _flux

    problem = duct(5, 8, cells_in_layer=2, flow_rate=2.0)
    late = hartmax.solve(problem, Solver("euler", dt=1.0, steps=40))
    assert float(_flux(late.velocity[0])) == pytest.approx(2.0, rel=1e-15) and float(late.flow_rate) == float(
        _flux(late.velocity[0])
    )
    assert float(late.pressure_gradient) == pytest.approx(
        float(hartmax.solve(problem).pressure_gradient), rel=1e-11
    )
    assert float(late.pressure_gradient) == float(late.history["pressure_gradient"][-1])
    # The drive rides from chunk to chunk: one-step chunks are the run continued from each step's Solution, the same
    # one-step program on the same state, so bit for bit on any platform.
    solver = Solver(dt=0.01, steps=1)
    second = hartmax.solve(problem, solver, start=hartmax.solve(problem, solver))
    chunks = hartmax.solve(
        problem, dataclasses.replace(solver, steps=2), hartmax.Output(str(tmp_path), every=1)
    )
    assert _same(chunks.fields, second.fields) and chunks.pressure_gradient == second.pressure_gradient
    # The run in one program is the same steps, compiled as a two-step scan: XLA rounds a one-step program's last
    # bits differently, held or not (an unheld Euler duct in one-step chunks differs by 1.1e-16 on macOS arm64).
    # Measured on Linux x86-64: 1.1e-16 in the potential; over 200 steps in one-step pieces, 7 ulps of the
    # velocity and 1.3e-14 of the drive at most, not growing. A drive lost at a boundary is 6.5e-9 (the RK3 test).
    whole = hartmax.solve(problem, dataclasses.replace(solver, steps=2))
    assert _near(whole.fields, chunks.fields) and _near(whole.pressure_gradient, chunks.pressure_gradient)

    def run(q):
        return jnp.sum(hartmax.solve(problem.replace(flow_rate=q), Solver(dt=0.01, steps=1)).velocity[0].data)

    central = (run(2.0 + 1e-5) - run(2.0 - 1e-5)) / 2e-5
    assert float(jax.grad(run)(2.0)) == pytest.approx(float(central), rel=1e-8)


def test_an_advected_rk3_run_holds_its_flow_rate_and_continues_from_a_solution(tmp_path):
    """RK3 with central transport from a 3-D projected start, where advection is not zero."""
    from hartmax.core3d import _flux, project, zero_velocity

    problem = channel(re=100.0, ha=0.0, cells=(4, 4, 8), lengths=(2.0, 1.0), advection="central")
    kernel = channel_kernel(problem, 0.02)[0]
    grid = kernel.grid

    def at(axis):  # the coordinates of the faces normal to ``axis``
        return np.ix_(*(np.asarray(grid.faces[k] if k == axis else grid.centers[k]) for k in range(3)))

    (x, y, z), (s, t, r) = at(0), at(1)
    u = 1.5 * (1 - z**2) + 0.4 * np.sin(np.pi * x) * np.cos(2 * np.pi * y) * (1 - z**2)
    v = 0.3 * np.cos(np.pi * s) * np.sin(2 * np.pi * t) * (1 - r**2)
    rest = zero_velocity(kernel)
    start = (rest[0].replace_data(jnp.asarray(u)), rest[1].replace_data(jnp.asarray(v)), rest[2])
    start = project(start, kernel)[0]
    solver = Solver("rk3", dt=0.02, steps=2)
    one = hartmax.solve(problem, dataclasses.replace(solver, steps=4), start=start)
    first = hartmax.solve(problem, solver, start=start)
    again, alone = (hartmax.solve(problem, solver, start=s) for s in (first, first.velocity))
    assert float(_flux(one.velocity[0])) == pytest.approx(problem.flow_rate, rel=1e-15)
    # A Solution carries its drive and pressure, and so does a chunk of an Output: the same two-step programs.
    chunks = hartmax.solve(
        problem, dataclasses.replace(solver, steps=4), hartmax.Output(str(tmp_path), every=2), start=start
    )
    assert _same(chunks.fields, again.fields) and _near(one.velocity, again.velocity)
    # A velocity alone: the drive is that of a first step held at the rate, taken again at it (it was off by 3.6e-5).
    assert max(float(jnp.max(jnp.abs(a.data - b.data))) for a, b in zip(one.velocity, alone.velocity)) < 1e-8


def test_a_heated_run_in_time_refuses_a_flow_rate():
    heated = _heated_duct()[0]
    with pytest.raises(NotImplementedError, match="holds no flow rate: give the forcing"):
        hartmax.solve(heated.replace(forcing=(0.0, 0.0, 0.0), flow_rate=1.0), Solver(dt=2.0e-3, steps=2))


def _solver_table():
    """The option x run-kind table of docs/getting_started/problem.md, as ``{option: [used, ...]}``."""
    text = (Path(__file__).resolve().parents[1] / "docs/getting_started/problem.md").read_text()
    rows = [
        line.split("|")[1:-1] for line in text.splitlines() if line.startswith("| `") and "| used" in line
    ]
    return {row[0].strip(" `"): [cell.strip() == "used" for cell in row[1:]] for row in rows}


def test_every_solver_option_is_read_by_a_run_or_refused():
    # A run in time ignored tol and the heat limits (advective_cfl_limit=1e-6 ran to the end); a steady solve ignored
    # steps, checkpoint, history, the heat limits and magnetic_damping, all without a word.
    from hartmax.solver import _READS

    kinds = list(_READS)
    assert _solver_table() == {
        f.name: [f.name in _READS[k] for k in kinds] for f in dataclasses.fields(Solver)
    }
    new, _, heated = _heated_duct()
    cases = {
        "steady": (duct(5, 8, cells_in_layer=2), Solver("stokes")),
        "projection": (duct(5, 8, cells_in_layer=2), Solver(dt=0.01, steps=2)),
        "heated euler": (new, Solver(dt=2.0e-3, steps=2)),
        "heated rk3": (new, Solver("rk3", dt=2.0e-3, steps=2)),
        "ThermalProblem": (heated, Solver(dt=2.0e-3, steps=2)),
        "Q2D": (q2d(shape=(8, 8)), Solver(dt=0.01, steps=2)),
        "pipe": (pipe(5, 8, 8), Solver("stokes")),
    }
    assert list(cases) == kinds
    changed = dict(dt=0.5, steps=3, tol=1e-6, precision="mixed", checkpoint=False, history=2, advective_cfl_limit=1.0,
                   buoyancy_courant_limit=1.0, divergence_tolerance=1e-8, magnetic_damping="explicit", cfl=0.5,
                   statistics=True)  # fmt: skip
    for kind, (problem, solver) in cases.items():
        for name in sorted(set(changed) - _READS[kind]):
            with pytest.raises(ValueError, match=f"a {kind} run does not read Solver.{name},"):
                hartmax.solve(problem, dataclasses.replace(solver, **{name: changed[name]}))
    # A run in time without heat reads history now, as the stride of its diagnostics.
    problem, solver = cases["projection"]
    every, second = (
        hartmax.solve(problem, dataclasses.replace(solver, steps=4, history=h)) for h in (None, 2)
    )
    assert _same(second.history, {name: series[1::2] for name, series in every.history.items()})


def test_the_four_fields_are_pytrees_and_agree_on_a_uniform_field(tmp_path):
    base = duct(20, 32)
    reference = hartmax.solve(base).velocity[0].data
    path = tmp_path / "table.npz"
    axes = np.linspace(-1.0, 1.0, 5)
    zeros = np.zeros((5, 5))
    np.savez(path, y=axes, z=axes, bx=zeros, by=20.0 * np.ones((5, 5)), bz=zeros)
    uniform = lambda x, y, z, a: (0 * x, a[0] + 0 * y, 0 * z)  # noqa: E731
    for field in (Func(uniform, jnp.array([20.0])), Table(str(path))):
        found = hartmax.solve(base.replace(B=field)).velocity[0].data
        assert float(jnp.max(jnp.abs(found - reference))) < 1e-10 * float(jnp.max(jnp.abs(reference)))
    for field in (Uniform(0.0, 3.0, 4.0), Fringe(2.0, 3.0), Table("t.npz", 2.0), Func(uniform, (1.0, 2.0))):
        leaves, tree = jax.tree.flatten(field)
        assert jax.tree.unflatten(tree, leaves).__class__ is field.__class__
    assert jax.tree.leaves(Uniform(0.0, 3.0, 4.0)) == [5.0]
    assert Uniform(0.0, 3.0, 4.0).direction == (0.0, 0.6, 0.8)
    assert len(jax.tree.leaves(base)) == 4  # forcing (3) and the field strength; no unsupported leaf
    with pytest.raises(NotImplementedError, match="Func parameter"):
        jax.grad(lambda a: hartmax.solve(base.replace(B=Func(uniform, a))).flow_rate)(jnp.array([20.0]))


def test_ha_derivative_has_a_second_order_taylor_remainder_and_matches_central_differences():
    """dp/dHa of a flow-rate-driven Stokes duct, the grid frozen at Ha 20 (plan 5.5)."""
    base = duct(20, 32, flow_rate=4.0)

    def pressure_gradient(ha):
        return hartmax.solve(base.replace(B=Uniform(0.0, ha, 0.0))).pressure_gradient

    value, slope = jax.value_and_grad(pressure_gradient)(20.0)
    assert float(value) == pytest.approx(25.865404698155118, rel=1e-8)
    step = 1.0e-3
    central = (pressure_gradient(20.0 + step) - pressure_gradient(20.0 - step)) / (2 * step)
    assert float(slope) == pytest.approx(float(central), rel=1e-7)
    remainders = [
        abs(float(pressure_gradient(20.0 + eps)) - float(value) - eps * float(slope))
        for eps in (0.8, 0.4, 0.2)
    ]
    assert 3.6 < remainders[0] / remainders[1] < 4.4 and 3.6 < remainders[1] / remainders[2] < 4.4
    assert remainders[2] > 1e-6  # well above the solver's noise: the ratio is the curvature, not round-off


def test_the_problem_gradient_pairs_forward_and_reverse_mode():
    base = duct(20, 32)

    def response(problem):
        found = hartmax.solve(problem)
        return jnp.concatenate([found.velocity[0].data[0, ::5, ::5].ravel(), found.flow_rate[None]])

    leaves, tree = jax.tree.flatten(base)
    keys = jax.random.split(jax.random.PRNGKey(0), 2)
    tangent = jax.tree.unflatten(tree, [jax.random.normal(keys[0], jnp.shape(leaf)) for leaf in leaves])
    primal, forward = jax.jvp(response, (base,), (tangent,))
    _, pullback = jax.vjp(response, base)
    weight = jax.random.normal(keys[1], primal.shape)
    reverse = pullback(weight)[0]
    left = float(jnp.vdot(forward, weight))
    right = sum(
        float(jnp.vdot(a, b)) for a, b in zip(jax.tree.leaves(tangent), jax.tree.leaves(reverse), strict=True)
    )
    assert left == pytest.approx(right, rel=1e-9)


def test_the_problem_gradient_follows_the_physics():
    base = duct(20, 32)
    # The flux is linear in the drive and falls with the field: both leaves of the gradient follow.
    gradient = jax.grad(lambda p: hartmax.solve(p).flow_rate)(base)
    flux = float(hartmax.solve(base).flow_rate)
    assert float(gradient.forcing[0]) == pytest.approx(flux, rel=1e-8)
    assert (
        float(gradient.forcing[1]) == pytest.approx(0.0, abs=1e-9 * flux) and float(gradient.B.strength) < 0.0
    )
    step = 1.0e-3 * 20.0
    central = (
        hartmax.solve(base.replace(B=Uniform(0.0, 20.0 + step, 0.0))).flow_rate
        - hartmax.solve(base.replace(B=Uniform(0.0, 20.0 - step, 0.0))).flow_rate
    ) / (2 * step)
    assert float(gradient.B.strength) == pytest.approx(float(central), rel=1e-6)
    # A field along one axis may trace that one component: its derivative is the amplitude's.
    along = jax.grad(lambda b: hartmax.solve(base.replace(B=Uniform(0.0, b, 0.0))).flow_rate)(20.0)
    assert float(along) == pytest.approx(float(central), rel=1e-6)
    # On a negative axis too: the field is the strength times the direction, so its derivative is the component's.
    for component in (1, 2):
        field = lambda b, i=component: Uniform(*(-b if j == i else 0.0 for j in range(3)))  # noqa: E731
        assert field(20.0).direction[component] == -1.0
        assert float(jax.grad(lambda b, f=field: f(b).strength)(20.0)) == 1.0


def test_what_cannot_be_differentiated_yet_is_refused_not_silently_zero():
    base = duct(20, 32)
    with pytest.raises(NotImplementedError, match="viscosity"):
        jax.grad(lambda nu: hartmax.solve(base.replace(viscosity=nu)).flow_rate)(1.0)
    with pytest.raises(TypeError, match="abstract"):
        jax.jit(lambda ha: hartmax.solve(base.replace(B=Uniform(0.0, ha, 0.0))).flow_rate)(20.0)
    with pytest.raises(ValueError, match="nonzero primal"):
        jax.grad(lambda b: hartmax.solve(base.replace(B=Uniform(b, 0.0 * b, 0.0))).flow_rate)(0.0)
    # A traced component off the field's axis would turn it, and so would a tilted field scaled by one amplitude.
    for field in (
        lambda b: Uniform(0.0, 20.0, b),
        lambda b: Uniform(0.0, b, 5.0),
        lambda b: Uniform(b, b, 0.0),
        lambda b: Uniform(0.0, 0.6 * b, 0.8 * b),
    ):
        with pytest.raises(ValueError, match=r"would turn it.*Uniform\(strength=b, direction=\.\.\.\)"):
            jax.grad(lambda b, field=field: hartmax.solve(base.replace(B=field(b))).flow_rate)(1.0)
    with pytest.raises(ValueError, match="direction of a uniform field is static"):
        jax.grad(lambda d: Uniform(strength=1.0, direction=(0.0, d, 0.0)).strength)(1.0)
    # The closed-over problem jits, compiling the objective once.
    objective = jax.jit(jax.grad(lambda f: hartmax.solve(base.replace(forcing=(f, 0.0, 0.0))).flow_rate))
    assert float(objective(1.0)) == pytest.approx(float(hartmax.solve(base).flow_rate), rel=1e-8)


@pytest.mark.parametrize(
    ("hartmann", "reynolds", "cells", "method"),
    [(20, 40, 12, "march"), (20, 20, 12, "march"), (20, 10, 12, "newton"), (100, 20, 16, "newton")],
)
def test_auto_marches_an_open_duct_while_the_courant_step_is_within_four_damping_steps(
    hartmann, reynolds, cells, method
):
    """The measured regimes of plan H.10.9 (62 axial cells, warm seconds Newton / march: 15.9 / 5.35, 5.2 / 3.4, 1.7 / 3.9, 33.8 / 41.6)."""
    duct_ = fringe_duct(
        hartmann,
        wall_conductance=0.02,
        spacing=0.5,
        cells=cells,
        cells_in_layer=3 if cells == 12 else 4,
        flow_rate=4.0 * reynolds,
        advection="central",
        growth=1.0,
    )
    assert Solver().resolve(duct_) == method == Solver(method=method).resolve(duct_)


@pytest.mark.parametrize("transform", [lambda f: f, jax.grad], ids=["value", "grad"])
def test_an_open_duct_that_does_not_converge_raises_through_solve_and_under_grad(transform, monkeypatch):
    """A march cut short through ``solve`` raises, also under ``jax.grad``, where its status is concrete.

    The march runs as its compiled program in both. ``tests/test_axial.py`` takes a gradient of ``solve_open_duct``
    outside ``jax.jit``, which compiles its operations one by one.
    """
    import hartmax.axial as axial
    import hartmax.solver as solver_module

    monkeypatch.setattr(
        solver_module, "solve_open_duct", lambda *a, **k: axial._compiled(*a, max_steps=2, check=1, **k)
    )
    problem = fringe_duct(10.0, advection="central", flow_rate=4.0, **_SMALL_FRINGE)
    drop = lambda b: hartmax.solve(  # noqa: E731
        problem.replace(B=dataclasses.replace(problem.B, strength=b)), Solver(method="march")
    ).pressure_drop(-2.0, 2.0)
    with pytest.raises(solver_module.NumericalFailure, match="STAGNATED|UNSTEADY"):
        transform(drop)(10.0)


def test_the_solver_resolves_its_method_and_refuses_what_the_kernels_cannot_do():
    stokes, inertial = duct(20, 32), duct(20, 32, advection="central")
    assert Solver().resolve(stokes) == "stokes" and Solver().resolve(inertial) == "newton"
    assert Solver(steps=3, dt=0.1).resolve(stokes) == "euler"
    assert Solver(dt=0.01, steps=2).resolve(q2d(shape=(8, 8))) == "ifrk4"
    with pytest.raises(ValueError, match="dt and steps"):
        Solver().resolve(q2d(shape=(8, 8)))
    with pytest.raises(NotImplementedError, match="'implicit' is not implemented"):
        Solver(method="implicit").resolve(stokes)
    inflow = fringe_duct(10.0, advection="central", **_SMALL_FRINGE)
    assert {Solver(method=m).resolve(inflow) for m in ("newton", "march")} == {"newton", "march"}
    for method, problem in (("march", inertial), ("march", stokes)):
        with pytest.raises(ValueError, match="does not fit"):
            Solver(method=method).resolve(problem)
    with pytest.raises(ValueError, match="one of"):
        Solver(method="rk4").resolve(stokes)
    with pytest.raises(ValueError, match="does not fit"):
        Solver(method="newton").resolve(stokes)
    with pytest.raises(ValueError, match="does not fit"):
        Solver(method="stokes").resolve(inertial)
    with pytest.raises(ValueError, match="dt and steps"):
        Solver(method="euler").resolve(stokes)
    with pytest.raises(ValueError, match="no start"):
        hartmax.solve(stokes, start="rest")
    with pytest.raises(ValueError, match="bc"):
        Problem(stokes.grid, bc=("periodic", "slip", "wall")).ends(1)
    with pytest.raises(NotImplementedError, match="Open axis is x"):
        hartmax.solve(Problem(stokes.grid, bc=("periodic", Open(), "wall"), flow_rate=1.0))
    with pytest.raises(NotImplementedError, match="no grounded wall"):
        hartmax.solve(Problem(stokes.grid, bc=(Open(), Wall(grounded=True), "wall"), flow_rate=1.0))
    with pytest.raises(NotImplementedError, match="one conductance"):
        hartmax.solve(stokes.replace(bc=("periodic", Sides(Wall(0.1), Wall(0.2)), "wall")))
    with pytest.raises(ValueError, match="not both"):
        Wall(temperature=1.0, heat_flux=1.0)


_SMALL = dict(cells=16, cells_in_layer=2)


@pytest.mark.parametrize(
    ("build", "error"),
    [
        (lambda: duct(5, 12), "lower cells_in_layer"),
        (lambda: duct(10, 16, conductivity=0.0), "conductivity > 0"),
        (lambda: duct(10, 16, viscosity=-1.0), "and viscosity must be positive"),
        (lambda: duct(2, forcing=(1.0, 0.0), **_SMALL), "three components"),
        (lambda: hartmax.solve(duct(0, 1)), "at least two cells"),
        (lambda: hartmax.solve(duct(2, **_SMALL), Solver(dt=0.01, steps=0)), "at least 1"),
        (lambda: hartmax.solve(duct(2, **_SMALL), Solver(dt=0.01, steps=2.5)), "whole number"),
        (lambda: hartmax.solve(pipe(5, 8, 8, cells_in_layer=2).replace(bc=("periodic",) * 3)), "a pipe's bc"),
        (lambda: jax.grad(lambda nu: hartmax.solve(duct(2, **_SMALL).replace(viscosity=nu)).flow_rate)(1.0),
         "close over it"),
        (lambda: jax.grad(lambda g: hartmax.solve(duct(2, **_SMALL).replace(forcing=(g, 0.0, 0.0)),
                                                  Solver(dtype="float32")).flow_rate)(1.0), "trace float32 inputs"),
    ],
)  # fmt: skip
def test_an_input_out_of_range_is_refused_in_a_sentence_that_names_the_fix(build, error):
    with pytest.raises((ValueError, NotImplementedError), match=error):
        build()


def test_one_periodic_cell_carries_central_advection_as_its_derivative_along_it_is_zero():
    """A one-cell periodic axis: the developed duct under advection is the Stokes duct, steady and in time."""
    stokes = duct(2, **_SMALL)
    inertial = stokes.replace(advection="central")
    rate = float(hartmax.solve(stokes).flow_rate)
    assert float(hartmax.solve(inertial).flow_rate) == pytest.approx(rate, rel=1e-13)
    run = Solver(dt=0.01, steps=3)
    for one, three in zip(*(hartmax.solve(p, run).velocity for p in (inertial, inertial.replace(
        grid=Grid(uniform_faces(3, 0.0, 3.0), *inertial.grid.faces[1:]))))):  # fmt: skip
        np.testing.assert_allclose(np.asarray(one.data)[0], np.asarray(three.data)[0], rtol=0, atol=1e-14)


@pytest.mark.parametrize(
    ("problem", "solver", "gate"),
    [
        (duct(10, 16, cells_in_layer=3), {}, 3e-6),
        (channel(re=100.0, ha=10.0, cells=(4, 4, 16), lengths=(1.0, 1.0)), {}, 6e-7),
        (duct(10, 16, cells_in_layer=3), dict(dt=0.01, steps=20), 2e-6),
        (pipe(10, 16, 16, wall_conductance=0.1), {}, 4e-6),
    ],
)
def test_the_dtype_is_the_solvers_in_either_order(problem, solver, gate):
    """float32 after float64 and float64 after float32 on one problem: each its own dtype and programs.

    Measured float32 against float64 (max over the axial velocity, relative): duct 8.6e-7, channel 2.0e-7,
    run in time 6.1e-7, pipe 1.3e-6.
    """
    found = {}
    for dtype in ("float32", "float64", "float32"):
        velocity = np.asarray(hartmax.solve(problem, Solver(dtype=dtype, **solver)).velocity[0].data)
        assert velocity.dtype == np.dtype(dtype)
        found.setdefault(dtype, velocity)
        assert np.array_equal(velocity, found[dtype])
    error = np.max(np.abs(found["float32"] - found["float64"])) / np.max(np.abs(found["float64"]))
    assert 0.0 < error < gate


def test_a_float32_solve_in_a_fresh_process_then_float64_gives_each_its_dtype():
    """Without x64 on at import, as a user's process starts, and without a warning on a new mesh; Q2D too."""
    script = (
        "import warnings; warnings.simplefilter('error')\n"
        "warnings.filterwarnings('default', "
        "'JAX 0[.]5[.]0 to 0[.]8[.]1 constant-fold .*jax-ml/jax#33479', RuntimeWarning)\n"
        "import numpy as np, hartmax\n"
        "p = hartmax.duct(2, 14, cells_in_layer=2)\n"
        "a, b = (np.asarray(hartmax.solve(p, hartmax.Solver(dtype=d)).velocity[0].data) for d in ('float32', 'float64'))\n"
        "print(a.dtype, b.dtype, np.max(np.abs(a - b)) / np.max(np.abs(b)))\n"
        "plane = hartmax.problem.q2d(shape=(8, 8))\n"
        "print(hartmax.solve(plane, hartmax.Solver(dt=0.01, steps=2)).vorticity.dtype)\n"
    )
    first, second, error, plane = _fresh(script).split()
    assert (first, second, plane) == ("float32", "float64", "float64") and 0.0 < float(error) < 3e-6


def test_the_root_solve_takes_the_kernel_problems():
    legacy = duct_problem(hartmann=10.0, cells=16)
    assert np.array_equal(hartmax.solve(legacy).velocity[0].data, solve_compiled(legacy).velocity[0].data)
    with pytest.raises(TypeError, match="no solver"):
        hartmax.solve(legacy, Solver())


def test_the_channel_preset_follows_the_boeck_krasnov_zienicke_conventions():
    ratio = bulk_ratio(20.0)
    assert (bulk_ratio(10.0), ratio) == (pytest.approx(0.90008, abs=1e-5), pytest.approx(0.95000, abs=1e-5))
    problem = channel(R=700, ha=20.0, cells=(4, 4, 32))
    reynolds = 700 * 20.0 * ratio
    assert reynolds == pytest.approx(13300.0, rel=1e-5) and problem.viscosity == pytest.approx(1.0 / reynolds)
    assert problem.B.strength == pytest.approx(20.0 * np.sqrt(problem.viscosity)) and problem.B.direction == (
        0.0,
        0.0,
        1.0,
    )
    assert problem.grid.extent[:2] == pytest.approx(
        (2 * np.pi, 0.8 * np.pi)
    ) and problem.flow_rate == pytest.approx(1.6 * np.pi)
    assert np.array_equal(problem.grid.z_faces, axis(32, -1.0, 1.0, blend=0.96))
    assert np.array_equal(
        channel(re=reynolds, ha=20.0, cells=(4, 4, 32)).grid.y_faces, problem.grid.y_faces
    )  # the same row, by Re
    spanwise = channel(re=6667, ha=30.0, field="spanwise", cells=(4, 4, 16), stretch=dict(beta=2.0))
    assert spanwise.grid.extent[:2] == pytest.approx((2 * np.pi, np.pi)) and spanwise.B.direction == (
        0.0,
        1.0,
        0.0,
    )
    assert np.array_equal(spanwise.grid.z_faces, axis(16, -1.0, 1.0, beta=2.0))
    for bad in (
        dict(re=1000.0, ha=20.0),
        dict(R=700.0, ha=21.0),
        dict(R=700.0, re=1.0, ha=20.0),
        dict(R=700.0),
    ):
        with pytest.raises(ValueError):
            channel(**bad)
    with pytest.raises(ValueError, match="wall_normal"):
        channel(re=1.0, field="up")


# Boeck, Krasnov and Zienicke 2007, Table 1: (R, Ha) -> R_av = Uav delta / nu, Re_tau, c_f.
_BKZ_ROWS = {
    (450, 10): (405.0, 240.7, 7.06e-3),
    (450, 15): (420.0, 359.2, 6.50e-3),
    (450, 20): (427.0, 475.8, 6.21e-3),
    (450, 30): (435.0, 710.8, 5.93e-3),
    (500, 10): (450.0, 268.2, 7.11e-3),
    (500, 15): (466.7, 398.8, 6.49e-3),
    (500, 20): (475.0, 528.4, 6.18e-3),
    (500, 30): (483.3, 785.9, 5.87e-3),
    (700, 10): (630.055, 365.0, 6.72e-3),
    (700, 15): (653.33, 538.0, 6.02e-3),
    (700, 20): (665.0, 708.6, 5.67e-3),
    (700, 30): (676.0, 1047.3, 5.33e-3),
    (900, 10): (810.1, 456.0, 6.34e-3),
    (900, 15): (840.0, 681.3, 5.84e-3),
    (900, 20): (855.0, 891.9, 5.44e-3),
    (900, 25): (864.0, 1101.0, 5.20e-3),
}


def test_the_boeck_krasnov_zienicke_table_is_self_consistent():
    """Re_tau = Re_av sqrt(c_f / 2) holds to 6.4e-4 on all 16 rows (plan T27); the laminar floors follow."""
    assert set(_BKZ_ROWS) == set(_BKZ_DOMAINS)
    for (R, ha), (r_av, re_tau, cf) in _BKZ_ROWS.items():
        assert re_tau == pytest.approx(ha * r_av * np.sqrt(cf / 2.0), rel=6.4e-4)
        assert r_av == pytest.approx(
            R * bulk_ratio(float(ha)), rel=1.2e-3
        )  # row (450, 20) prints 427 for 427.5
    for (R, ha), floor in (
        ((450, 10), 5.486e-3),
        ((450, 30), 4.756e-3),
        ((500, 30), 4.281e-3),
        ((700, 20), 3.166e-3),
        ((900, 25), 2.411e-3),
    ):
        ratio, reynolds = bulk_ratio(float(ha)), R * ha * bulk_ratio(float(ha))
        wall_shear = ha * np.sinh(ha) / (np.cosh(ha) - 1.0) / ratio  # in U0 / d, U0 = Uav / ratio
        assert 2.0 * wall_shear / reynolds == pytest.approx(floor, rel=1e-3)


def test_a_spanwise_field_leaves_the_laminar_channel_a_parabola_and_a_wall_normal_one_is_refused():
    """A field parallel to the walls drives no current in laminar flow: Poiseuille, G Re_av = 3 (c_f = 6 / Re_av)."""
    from validation.gci import grid_convergence

    def drive(cells):
        problem = channel(re=6667, ha=30.0, field="spanwise", cells=(1, 1, cells), stretch=dict(ratio=1.0))
        found = hartmax.solve(problem)
        assert float(found.flow_rate) == pytest.approx(problem.flow_rate, rel=1e-12)
        return float(found.pressure_gradient) * 6667

    result = grid_convergence(drive(16), drive(32), drive(64), 2.0)
    assert 1.95 < result.order < 2.05 and result.extrapolated == pytest.approx(3.0, rel=1e-5)


def test_the_hartmann_channel_carries_no_net_current_and_meets_the_exact_profile():
    """H2.3: no net spanwise current; the drive meets ``G = B^2 Uav t / (1 - t)``, ``t = tanh Ha / Ha``, at second order.

    Without the condition the mean flow would be damped too, and the drive would be ``B^2 Uav / (1 - t)``, ten times higher.
    """
    from hartmax.core3d import face_currents
    from hartmax.ops import face_inner_product
    from validation.gci import grid_convergence

    ha, re = 10.0, 1000.0
    t = np.tanh(ha) / ha
    exact = ha**2 / re * t / (1.0 - t)

    def drive(cells):
        problem = channel(re=re, ha=ha, cells=(1, 1, cells), lengths=(1.0, 1.0), stretch=dict(ratio=1.0))
        found = hartmax.solve(problem)
        z = problem.grid.centers[2]
        profile = (np.cosh(ha) - np.cosh(ha * z)) / (np.cosh(ha) - np.sinh(ha) / ha)
        error = np.max(np.abs(np.asarray(found.velocity[0].data)[0, 0] - profile))
        kernel = channel_kernel(problem)[0]
        currents = face_currents(found.velocity, kernel)[1]
        ones = currents[1].replace_data(jnp.ones_like(currents[1].data))
        net = face_inner_product(currents[1], ones, 1, kernel.scalar_conditions[1])
        assert kernel.open_circuit_axes == (1,) and abs(float(net)) < 1e-12
        return float(found.pressure_gradient), error

    (g1, e1), (g2, e2), (g3, e3) = (drive(cells) for cells in (64, 128, 256))
    result = grid_convergence(g1, g2, g3, 2.0)
    assert 1.9 < result.order < 2.1 and result.extrapolated == pytest.approx(exact, rel=1e-4)
    assert e3 < 1e-3 and 3.5 < e2 / e3 < 4.5 and e1 > e2
    # The undamped mean is implicit too: RK3 at dt sigma B^2 = 40, where it grew as 1e8 before, settles on the same
    # flow; at 1000 Crank-Nicolson barely damps the layers, so atol=1 only checks that the run stays bounded.
    problem = channel(re=re, ha=ha, cells=(1, 1, 64), lengths=(1.0, 1.0), stretch=dict(ratio=1.0))
    steady = hartmax.solve(problem)
    driven = problem.replace(flow_rate=None, forcing=(float(steady.pressure_gradient), 0.0, 0.0))
    for product, steps, tolerance in ((40.0, 200, 1e-5), (1000.0, 60, 1.0)):
        run = hartmax.solve(driven, Solver(method="rk3", dt=product * re / ha**2, steps=steps))
        assert np.allclose(run.velocity[0].data, steady.velocity[0].data, rtol=0, atol=tolerance)


def test_a_field_across_a_periodic_axis_of_an_open_duct_is_refused():
    problem = fringe_duct(10.0, upstream=2.0, downstream=2.0, spacing=1.0, cells=8, cells_in_layer=2)
    with pytest.raises(NotImplementedError, match="inflow-outflow duct"):
        channel_kernel(
            problem.replace(bc=(Open(np.ones((8, 8))), "periodic", Wall(0.0)), B=Uniform(0.0, 0.0, 10.0))
        )


def test_the_beginner_example_solves_and_differentiates_the_duct(tmp_path):
    script = Path(__file__).resolve().parents[1] / "examples/problem_example.py"
    done = subprocess.run(
        [sys.executable, script], cwd=tmp_path, timeout=250, check=True, capture_output=True, text=True
    )
    values = {
        line.split("=")[0].strip(): float(line.split("=")[1])
        for line in done.stdout.splitlines()
        if "=" in line and "Solving" not in line
    }
    assert values["flow rate"] == pytest.approx(4.0, rel=1e-12)
    assert values["pressure gradient"] == pytest.approx(25.9527, rel=1e-5)
    # The flux is fixed, so the field raises the drive, and the drive is linear in the flux.
    assert 1.0 < values["d(pressure gradient)/d(field strength)"] < 1.2
    drive = values["d(pressure gradient)/d(flow rate)"]
    assert drive == pytest.approx(values["pressure gradient"] / 4.0, rel=1e-6)


# Differentiable walls (plan H4.2, T35). The drive of a flow-rate duct is the response: G(c) = dp/dx.


def _drive(problem):
    return hartmax.solve(problem).pressure_gradient


def _hunt(wall, cells=24, ha=20.0):
    return duct(ha, cells, flow_rate=4.0, walls=dict(y=wall))


def _central(function, x, step):
    return (function(x * (1 + step)) - function(x * (1 - step))) / (2 * x * step)


def test_a_walls_numbers_are_leaves_and_the_insulating_wall_is_structure():
    assert jax.tree.leaves(Wall()) == [] and jax.tree.leaves(Wall(0.0)) == []
    assert jax.tree.leaves(Wall(0.05)) == [0.05]
    assert jax.tree.leaves(Wall(conductivity=2.0, thickness=0.025)) == [2.0, 0.025]
    layered = Wall(layers=(WallLayer("a", 2.0, 0.1, 3), WallLayer("b", 0.5, 0.2, 2)), temperature=1.0)
    leaves, tree = jax.tree.flatten(layered)
    assert leaves == [2.0, 0.1, 0.5, 0.2]
    assert (
        jax.tree.unflatten(tree, leaves) == layered
    )  # the cell counts and the thermal condition are structure
    problem = duct(20, 24, walls=dict(y=Wall(0.05), z=Sides(Wall(), Wall(conductivity=3.0, thickness=0.1))))
    flat, tree = jax.tree.flatten(problem)
    assert flat[-3:] == [0.05, 3.0, 0.1] and len(flat) == 7
    assert jax.tree.unflatten(tree, flat).bc == problem.bc
    with pytest.raises(ValueError, match="not both"):
        hartmax.solve(_hunt(Wall(0.05, conductivity=1.0, thickness=0.05)))
    with pytest.raises(ValueError, match="together"):
        hartmax.solve(_hunt(Wall(conductivity=1.0)))
    with pytest.raises(ValueError, match="conducting fluid"):
        hartmax.solve(duct(0, 24, flow_rate=4.0, walls=dict(y=Wall(conductivity=1.0, thickness=0.05))))


def test_the_thin_wall_forms_its_conductance_from_conductivity_and_thickness():
    by_conductance = hartmax.solve(_hunt(Wall(0.05)))
    by_material = hartmax.solve(_hunt(Wall(conductivity=2.0, thickness=0.025)))
    assert _same(
        (by_material.velocity, by_material.potential), (by_conductance.velocity, by_conductance.potential)
    )
    # c = sigma_w t_w / sigma: a wall as conducting as a fluid of twice the conductivity is half as conducting.
    heavy = _hunt(Wall(conductivity=2.0, thickness=0.05)).replace(conductivity=2.0)
    assert _same(
        hartmax.solve(heavy).velocity,
        hartmax.solve(heavy.replace(bc=("periodic", Wall(0.05), "wall"))).velocity,
    )


def test_the_wall_conductance_derivative_meets_the_derivative_standard():
    """T35: central differences with the plateau, Taylor order 2, JVP against VJP, and one program for every value."""
    hartmax.enable_x64()

    def drive(c):
        return _drive(_hunt(Wall(c, conducting=True)))

    value, slope = jax.jit(jax.value_and_grad(drive))(0.05)
    compiled = jax.jit(drive)  # the differences and remainders trace once, not per call
    assert float(value) == pytest.approx(float(_drive(_hunt(Wall(0.05)))), rel=1e-9)
    for step in (1e-3, 1e-4):
        assert float(slope) == pytest.approx(float(_central(compiled, 0.05, step)), rel=1e-6)
    assert float(jax.jvp(drive, (0.05,), (1.0,))[1]) == pytest.approx(float(slope), rel=1e-9)
    remainders = [
        abs(float(compiled(0.05 + eps)) - float(value) - eps * float(slope)) for eps in (0.016, 0.008, 0.004)
    ]
    assert 3.6 < remainders[0] / remainders[1] < 4.4 and 3.6 < remainders[1] / remainders[2] < 4.4
    # A new conductance is a new argument of the same compiled program: no retrace, no recompile.
    from hartmax.solver import _program

    objective, before = jax.jit(jax.grad(drive)), _program.cache_info()
    values = [float(objective(c)) for c in (0.03, 0.05, 0.07)]
    assert objective._cache_size() == 1 and _program.cache_info().misses <= before.misses + 1
    assert values[1] == pytest.approx(float(slope), rel=1e-9) and values[0] > values[1] > values[2] > 0.0
    sweep = jax.vmap(jax.grad(drive))(jnp.array([0.03, 0.05, 0.07]))
    np.testing.assert_allclose(sweep, values, rtol=1e-9)


def test_conductivity_and_thickness_are_distinct_directions_of_the_conductance():
    sigma, thickness = 2.0, 0.025

    def drive(k, t):
        return _drive(_hunt(Wall(conductivity=k, thickness=t)))

    c_slope = jax.grad(lambda c: _drive(_hunt(Wall(c))))(sigma * thickness)
    d_k, d_t = jax.grad(drive, argnums=(0, 1))(sigma, thickness)
    assert float(d_k) == pytest.approx(
        thickness * float(c_slope), rel=1e-9
    )  # the chain rule, each through its own leaf
    assert float(d_t) == pytest.approx(sigma * float(c_slope), rel=1e-9)
    assert float(d_k) == pytest.approx(float(_central(lambda k: drive(k, thickness), sigma, 1e-3)), rel=1e-6)
    assert float(d_t) == pytest.approx(float(_central(lambda t: drive(sigma, t), thickness, 1e-3)), rel=1e-6)
    mixed = jax.jvp(drive, (sigma, thickness), (0.3, -0.7))[1]
    assert float(mixed) == pytest.approx(0.3 * float(d_k) - 0.7 * float(d_t), rel=1e-9)
    assert abs(float(d_k) / float(d_t) - thickness / sigma) < 1e-9 and float(d_t) > 0.0


def test_the_wall_leaves_of_a_problem_pair_forward_and_reverse_mode():
    base = _hunt(Wall(0.05)).replace(bc=("periodic", Wall(0.05), Wall(conductivity=1.5, thickness=0.04)))

    def response(problem):
        found = hartmax.solve(problem)
        return jnp.concatenate([found.velocity[0].data[0, ::5, ::5].ravel(), found.pressure_gradient[None]])

    leaves, tree = jax.tree.flatten(base)
    assert len(leaves) == 8
    keys = jax.random.split(jax.random.PRNGKey(3), 2)
    tangent = jax.tree.unflatten(tree, [jax.random.normal(keys[0], jnp.shape(leaf)) for leaf in leaves])
    primal, forward = jax.jvp(response, (base,), (tangent,))
    reverse = jax.vjp(response, base)[1](weight := jax.random.normal(keys[1], primal.shape))[0]
    right = sum(
        float(jnp.vdot(a, b)) for a, b in zip(jax.tree.leaves(tangent), jax.tree.leaves(reverse), strict=True)
    )
    assert float(jnp.vdot(forward, weight)) == pytest.approx(right, rel=1e-8)
    assert all(np.isfinite(np.asarray(g)).all() for g in jax.tree.leaves(reverse))


def test_resolved_layers_differentiate_in_conductivity_and_thickness_as_the_thin_wall_does_to_a_percent():
    def drive(k, t):
        return _drive(_hunt(Wall(layers=(WallLayer("steel", k, t, 6),)), cells=32))

    k, t, compiled = 1.0, 0.05, jax.jit(drive)  # the differences trace once, not per call
    d_k, d_t = jax.jit(jax.grad(drive, argnums=(0, 1)))(k, t)
    assert float(d_k) == pytest.approx(float(_central(lambda x: compiled(x, t), k, 1e-3)), rel=1e-6)
    assert float(d_t) == pytest.approx(float(_central(lambda x: compiled(k, x), t, 1e-3)), rel=1e-6)
    thin = jax.grad(lambda x: _drive(_hunt(Wall(conductivity=k, thickness=x), cells=32)))(t)
    assert float(d_t) == pytest.approx(float(thin), rel=1e-2) and float(d_t) != float(thin)
    # Measured 0.76 % and 0.55 %: Hunt's wall depends on the product, to the percent by which a resolved wall differs from a thin one.
    assert float(d_k * k / (d_t * t)) == pytest.approx(1.0, rel=1e-2)


def test_two_conducting_axes_differentiate_through_the_corner_correction():
    both = duct(20, 24, flow_rate=4.0, walls=dict(y=Wall(0.05), z=Wall(0.1)))
    for index, c in ((1, 0.05), (2, 0.1)):

        def drive(x, index=index):
            walls = [Wall(0.05), Wall(0.1)]
            walls[index - 1] = Wall(x)
            return _drive(both.replace(bc=("periodic", *walls)))

        assert float(jax.grad(drive)(c)) == pytest.approx(float(_central(drive, c, 1e-3)), rel=1e-6)


def test_the_wall_derivative_is_refused_where_it_is_not_defined_or_not_yet_available():
    hartmax.enable_x64()
    with pytest.raises(ValueError, match="insulating"):
        jax.grad(lambda c: _drive(_hunt(Wall(c))))(0.0)
    with pytest.raises(TypeError, match="conducting=True"):
        jax.jit(lambda c: _drive(_hunt(Wall(c))))(0.05)
    with pytest.raises(NotImplementedError, match="one conductance"):
        jax.grad(
            lambda c: _drive(_hunt(Wall(c)).replace(bc=("periodic", Sides(Wall(c), Wall(2.0 * c)), "wall")))
        )(0.05)
    # An open duct takes the primal and reports a NaN wall derivative.
    fringe = fringe_duct(10.0, **_SMALL_FRINGE)
    gradient = jax.grad(lambda q: hartmax.solve(q).pressure_drop(-1.0, 1.0))(fringe)
    solved = hartmax.solve(fringe)
    drop = float(solved.pressure_drop(-1.0, 1.0))
    assert np.isnan(float(gradient.bc[1].conductance)) and float(solved.flow_rate) == pytest.approx(
        4.0, rel=1e-8
    )
    exact = hartmax.solve(fringe.replace(bc=(Open(), Wall(jnp.asarray(0.02)), Wall(0.02))))
    assert float(exact.pressure_drop(-1.0, 1.0)) == drop
    # The Stokes solution is linear in the flow rate, so its derivative is the drop over the rate.
    assert float(gradient.flow_rate) == pytest.approx(drop / 4.0, rel=1e-8)
    # The inlet profile is solved at the primal field and held, so d drop / d strength is the held-inlet duct's.
    held = fringe.replace(
        bc=(Open(np.asarray(channel_kernel(fringe)[0].conditions[0].lower)), *fringe.bc[1:])
    )
    drops = [
        hartmax.solve(held.replace(B=Fringe(10.0 + h, 1.0))).pressure_drop(-1.0, 1.0) for h in (1e-3, -1e-3)
    ]
    assert float(gradient.B.strength) == pytest.approx(float(drops[0] - drops[1]) / 2e-3, rel=1e-8)
    with pytest.raises(NotImplementedError, match="flow rate"):
        jax.grad(lambda q: hartmax.solve(q).pressure_drop(-1.0, 1.0))(fringe.replace(advection="central"))


def test_a_heated_rk3_run_holds_the_smaller_of_the_two_courant_limits_and_euler_refuses_cfl():
    new = _heated_duct()[0]
    plain = hartmax.solve(new, Solver(method="rk3", dt=2.0e-3, steps=5))
    assert bool(jnp.all(plain.history.finite)) and not _same(
        plain.temperature, hartmax.solve(new, Solver(dt=2.0e-3, steps=5)).temperature
    )
    low = hartmax.solve(new, Solver(method="rk3", dt=1.0, steps=40, cfl=0.2))
    capped = hartmax.solve(
        new, Solver(method="rk3", dt=1.0, steps=40, cfl=1.5)
    )  # 1.5 * sqrt(3) > upwind's 0.8
    assert float(jnp.max(low.history.advective_cfl)) < 0.2 * 1.7321
    assert 0.79 < float(jnp.max(capped.history.advective_cfl)) <= 0.8
    with pytest.raises(ValueError, match="a heated euler run does not read Solver.cfl"):
        hartmax.solve(new, Solver(dt=2.0e-3, steps=2, cfl=0.5))
    with pytest.raises(
        TypeError, match="a Solution has no thermal state"
    ):  # not handed on to the thermal start
        hartmax.solve(new, Solver(dt=2.0e-3, steps=2), start=plain)
    # statistics through solve: a run in two parts is the run in one, and statistics=False drops carried sums
    counted = Solver(method="rk3", dt=2.0e-3, steps=2, statistics=True)
    whole = hartmax.solve(new, dataclasses.replace(counted, steps=4)).statistics
    half = hartmax.solve(new, counted)
    parts = hartmax.solve(new, counted, start=half.state).statistics
    assert all(np.allclose(whole[k], parts[k], rtol=1e-12, atol=1e-14) for k in whole)
    dropped = hartmax.solve(new, dataclasses.replace(counted, statistics=False), start=half.state)
    assert "statistics" not in dropped.fields


# hartmax.ensemble: members over devices. In process there is one CPU device, a plain vmap; four are forced in a child.
_BOX = Grid(axis(8, 0.0, 2.0), axis(8, 0.0, 2.0), axis(8, -1.0, 1.0))
_RUN = Solver(method="euler", dt=0.01, steps=4)


def _channel(strength, direction=(0.0, 0.0, 1.0)):
    field = Uniform(strength=strength, direction=direction)
    return Problem(
        _BOX, bc=("periodic", "periodic", "wall"), B=field, forcing=(1.0, 0.0, 0.0), advection="limited"
    )


def _worst(found, serial) -> float:
    pairs = zip(jax.tree.leaves(found), jax.tree.leaves(serial), strict=True)
    return max(float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) for a, b in pairs)


def _velocity(problem):
    return hartmax.solve(problem, _RUN).velocity


def test_an_ensemble_of_field_strengths_is_the_serial_loop_with_its_gradient():
    """The strength is an argument of the run in time, so a Hartmann sweep is one program; its members match the
    loop, which builds each member's factorization at its own field, to 3e-16, and so does the gradient."""
    strengths = [1.0, 3.5]
    serial = [_velocity(_channel(b)) for b in strengths]
    found = hartmax.ensemble(_velocity, [_channel(jnp.asarray(b)) for b in strengths])
    assert found[0].data.shape == (2, *serial[0][0].data.shape)
    assert _worst(found, jax.tree.map(lambda *m: jnp.stack(m), *serial)) < 1e-14
    one = hartmax.ensemble(_velocity, [_channel(jnp.asarray(3.5))])  # one member
    assert _worst(one, jax.tree.map(lambda u: u[None], serial[1])) < 1e-14

    def energy(scale, members):
        return sum(jnp.sum(u.data**2) for u in members(scale))

    batched = jax.grad(energy)(
        1.0, lambda s: hartmax.ensemble(_velocity, [_channel(s * b) for b in strengths])
    )
    looped = jax.grad(energy)(1.0, lambda s: [u for b in strengths for u in _velocity(_channel(s * b))])
    assert float(batched) == pytest.approx(float(looped), rel=1e-12)
    loop = lambda s: float(energy(s, lambda t: [u for b in strengths for u in _velocity(_channel(t * b))]))  # noqa: E731
    assert float(batched) == pytest.approx((loop(1.0 + 1e-5) - loop(1.0 - 1e-5)) / 2e-5, rel=1e-7)


def test_ensembles_of_a_duct_a_heated_box_and_q2d_meet_their_serial_runs():
    """One family each: a closed duct's steady Stokes flow over field strengths and Hartmann-wall conductances, a box
    walled on every axis heated at different rates, and Q2D at different Hartmann frictions."""
    steady = duct(20.0, 32)
    strengths = [10.0, 20.0, 40.0]
    member = lambda b: steady.replace(B=Uniform(strength=b, direction=(0.0, 1.0, 0.0)))  # noqa: E731
    rate = lambda p: hartmax.solve(p).flow_rate  # noqa: E731
    flows = hartmax.ensemble(rate, [member(jnp.asarray(b)) for b in strengths])
    assert np.allclose(flows, [rate(member(b)) for b in strengths], rtol=1e-11, atol=0)
    hunt = lambda c: steady.replace(bc=("periodic", Wall(c, conducting=True), "wall"))  # noqa: E731
    flows = hartmax.ensemble(rate, [hunt(jnp.asarray(c)) for c in (0.01, 0.1)])
    assert np.allclose(flows, [rate(hunt(c)) for c in (0.01, 0.1)], rtol=1e-11, atol=0)
    flux = Wall(heat_flux=0.0)
    box = Problem(_BOX, bc=(flux, flux, Sides(Wall(temperature=0.0), flux)), B=Uniform(0.0, 0.0, 2.0))
    heated = lambda q: box.replace(thermal=Thermal(1.0, 0.1, 0.0, 0.5, (0.0, 0.0, -1.0), heat_source=q))  # noqa: E731
    warm = lambda p: hartmax.solve(p, _RUN).temperature.data  # noqa: E731
    sources = [0.5, 1.0, 2.0]
    found = hartmax.ensemble(warm, [heated(jnp.asarray(q)) for q in sources])
    assert _worst(found, jnp.stack([warm(heated(q)) for q in sources])) < 1e-14
    plane = q2d(shape=(16, 16))
    swirl = lambda p: hartmax.solve(p, Solver(dt=0.01, steps=10)).vorticity  # noqa: E731
    frictions = [0.05, 0.1, 0.2]
    found = hartmax.ensemble(
        swirl, [dataclasses.replace(plane, hartmann_friction=jnp.asarray(f)) for f in frictions]
    )
    assert (
        _worst(found, jnp.stack([swirl(dataclasses.replace(plane, hartmann_friction=f)) for f in frictions]))
        < 1e-14
    )


def test_a_member_that_ends_non_finite_is_its_own_result():
    base = _channel(2.0)
    starts = [hartmax.core3d.zero_velocity(channel_kernel(base)[0]) for _ in range(3)]
    starts[1] = (starts[1][0].replace_data(starts[1][0].data.at[2, 2, 2].set(jnp.nan)), *starts[1][1:])

    def run(start):
        result = hartmax.solve(base, _RUN, start=start)
        return result.velocity, result.history["finite"]

    velocity, finite = hartmax.ensemble(run, starts)
    assert np.asarray(finite[:, -1]).tolist() == [True, False, True]
    expected, _ = run(starts[0])
    for member in (0, 2):
        assert _worst([u.data[member] for u in velocity], expected) < 1e-15


def test_what_an_ensemble_cannot_take_is_refused():
    with pytest.raises(ValueError, match="mix dtypes"):
        hartmax.ensemble(_velocity, [_channel(jnp.asarray(1.0)), _channel(jnp.asarray(2.0, jnp.float32))])
    with pytest.raises(ValueError, match="differ in structure"):
        hartmax.ensemble(_velocity, [_channel(1.0), _channel(1.0).replace(viscosity=2.0)])
    with pytest.raises(NotImplementedError, match="concrete drive"):
        hartmax.ensemble(_velocity, [_channel(1.0).replace(forcing=(f, 0.0, 0.0)) for f in (1.0, 2.0)])
    with pytest.raises(NotImplementedError, match="pipe's field strength"):
        members = [pipe(10.0, 8, 8).replace(B=Uniform(strength=jnp.asarray(b))) for b in (10.0, 20.0)]
        hartmax.ensemble(lambda p: hartmax.solve(p).flow_rate, members)
    with pytest.raises(NotImplementedError, match="open duct's field strength"):
        duct_ = fringe_duct(5.0, spacing=1.0, upstream=2.0, downstream=2.0, cells=8, cells_in_layer=2)
        members = [duct_.replace(B=Fringe(jnp.asarray(b), 3.0)) for b in (5.0, 6.0)]
        hartmax.ensemble(lambda p: hartmax.solve(p).flow_rate, members)
    for empty in ([], jnp.zeros(0), 3.0, (1.0, 2.0), {"a": jnp.ones(2), "b": jnp.ones(3)}):
        with pytest.raises(ValueError, match="needs members"):
            hartmax.ensemble(_velocity, empty)
    with pytest.raises(ValueError, match="mix shapes"):
        hartmax.ensemble(lambda x: x, [jnp.ones(2), jnp.ones(3)])
    for name, value in [("devices", d) for d in (2, True, [], 2.0, "cpu", [1])] + [
        ("chunk", c) for c in (0, -1, 1.5)
    ]:
        with pytest.raises(ValueError, match=name):
            hartmax.ensemble(lambda x: x, jnp.ones(2), **{name: value})
    for devices in (np.int64(1), [0]):  # a count of any integer type; a list of devices or local indices
        assert np.asarray(hartmax.ensemble(lambda x: x, jnp.ones(2), devices=devices)).shape == (2,)
    with pytest.raises(ValueError, match="each once"):
        hartmax.ensemble(lambda x: x, jnp.ones(2), devices=jax.local_devices() * 2)


def test_an_ensemble_program_is_kept_while_its_function_lives():
    """A list of problems, and a bound method, reuse their program on a second call; a constant's Python type is part
    of the program; a dropped function, with what it closes over, and a call's members are collected, not cached."""
    import gc
    import weakref

    traces = itertools.count()  # one object: counting does not change what ``run`` reads

    def run(p):
        next(traces)
        return hartmax.solve(p, _RUN).velocity[0].data

    product = lambda m: m[0] * m[1]  # noqa: E731
    starts = [jnp.full(16, 1.0), jnp.full(16, 2.0)]
    alive = [weakref.ref(a) for a in starts]
    for _ in range(2):
        hartmax.ensemble(run, [_channel(jnp.asarray(b)) for b in (1.0, 2.0)])
        hartmax.ensemble(product, [(a, 2.0) for a in starts])
    assert next(traces) == 1

    class Model:
        def run(self, m):
            next(traces)
            return m["a"] * m["b"][0]

    model = Model()
    for _ in range(3):
        hartmax.ensemble(model.run, {"a": jnp.ones(2), "b": jnp.ones((2, 2))})
    assert next(traces) == 3
    hartmax.enable_x64()
    for constant in (2.0, np.float64(2.0)):  # weak, then strong: the result dtype is the serial call's
        members = [(jnp.ones(2, jnp.float32), constant)] * 2
        assert hartmax.ensemble(product, members).dtype == product(members[0]).dtype
    data = jnp.ones(1000)
    scaled = lambda x: x * data[0]  # noqa: E731
    alive.append(weakref.ref(scaled))
    hartmax.ensemble(scaled, jnp.ones(2))
    del scaled, starts
    gc.collect()
    assert all(a() is None for a in alive)


def test_a_kept_program_follows_what_its_function_reads():
    """What ``run`` reads is compared on each call, so a changed global, closure cell or instance attribute traces
    again rather than returning the first call's answer (``jax.jit`` of the same function returns the stale one)."""
    global _SCALE
    _SCALE = 2.0
    read = lambda x: x * _SCALE  # noqa: E731
    assert np.asarray(hartmax.ensemble(read, jnp.arange(3.0))).tolist() == [0.0, 2.0, 4.0]
    _SCALE = 5.0
    assert np.asarray(hartmax.ensemble(read, jnp.arange(3.0))).tolist() == [0.0, 5.0, 10.0]

    class Model:
        def __init__(self):
            self.scale, self.offsets = 2.0, {"a": 1.0}

        def run(self, x, solver):
            return x * self.scale + self.offsets["a"] + solver.dt

    model, cell = Model(), [_RUN]
    call = lambda x: model.run(x, cell[0])  # noqa: E731
    found = lambda: float(hartmax.ensemble(call, jnp.ones(2))[0])  # noqa: E731
    first = found()
    model.scale = 3.0
    assert found() == first + 1.0
    model.offsets["a"] = 2.0
    assert found() == first + 2.0
    cell[0] = dataclasses.replace(_RUN, dt=0.02)
    assert found() == pytest.approx(first + 2.01)


@pytest.mark.slow
def test_forward_mode_through_an_ensemble_meets_reverse_mode():
    """``jax.jacfwd`` passes through a run in time: SOLVAX masks a failed solve inside the solve."""
    energy = lambda b: jnp.sum(_velocity(_channel(b))[0].data ** 2)  # noqa: E731
    strengths = jnp.asarray([0.7, 2.9])
    forward = jnp.diag(jax.jacfwd(lambda x: hartmax.ensemble(energy, x))(strengths))
    reverse = jax.grad(lambda x: jnp.sum(hartmax.ensemble(energy, x)))(strengths)
    assert np.allclose(forward, reverse, rtol=1e-10, atol=0)


@pytest.mark.parametrize(
    ("method", "damping", "inside", "outside", "message", "direction"),
    [
        ("euler", "explicit", 14.1, 14.2, "explicit Lorentz force", (0.0, 0.0, 1.0)),
        ("rk3", "explicit", 14.1, 14.2, "explicit Lorentz force", (0.0, 0.0, 1.0)),
        ("rk3", "explicit", 14.1, 14.2, "explicit Lorentz force", (3 / 7, 2 / 7, 6 / 7)),
        ("rk3", "implicit", 25.9, 26.0, "implicit damping shift", (0.0, 0.0, 1.0)),
    ],
)
def test_magnetic_damping_is_checked_at_each_member_s_field(
    method, damping, inside, outside, message, direction
):
    """A strength with a host value raises past the bound. A mapped member past it returns NaN and non-finite."""
    solver = dataclasses.replace(_RUN, method=method, magnetic_damping=damping)

    def run(problem):
        return hartmax.solve(problem.replace(advection="off"), solver)

    def energy(strength):
        return jnp.sum(run(_channel(strength, direction)).velocity[0].data ** 2)

    def fields(problem):
        result = run(problem)
        return result.velocity[0].data, result.history["finite"]

    for call in (energy, jax.grad(energy)):
        with pytest.raises(ValueError, match=message):
            call(outside)
    velocity, finite = hartmax.ensemble(
        fields, [_channel(jnp.asarray(b), direction) for b in (inside, outside)]
    )
    assert np.asarray(finite[0]).all() and not np.asarray(finite[1]).any()
    assert _worst(velocity[0], run(_channel(inside, direction)).velocity[0].data) < 1e-14
    assert np.isnan(np.asarray(velocity[1])).all()


def test_an_ensemble_over_four_devices_is_the_one_device_ensemble(tmp_path):
    """Four CPU devices, forced in a child process before JAX starts: five members (padded to eight), two devices,
    chunks of one, and the gradient through the sharded map all give the one-device answer to round-off; members on
    other devices are moved onto the mesh. A second process restores single-device probes and reruns the ensemble."""
    code = """
import json, jax, jax.numpy as jnp, numpy as np, hartmax
from unittest.mock import patch
from hartmax import Problem, Solver
from hartmax import _programs
from hartmax.fields import Uniform
from hartmax.grid import Grid, axis
hartmax.enable_x64()
with jax.default_device("cpu"):
    assert _programs._store_device() == jax.local_devices(backend="cpu")[0]
# Two Stokes steps from rest give a field-dependent update without compiling transport for every device layout.
grid = Grid(axis(4, 0.0, 2.0), axis(4, 0.0, 2.0), axis(4, -1.0, 1.0))
def run(b):
    p = Problem(grid, bc=("periodic", "periodic", "wall"), B=Uniform(strength=b, direction=(0.0, 0.0, 1.0)),
                forcing=(1.0, 0.0, 0.0), advection="off")
    return hartmax.solve(p, Solver(method="euler", dt=0.01, steps=2)).velocity[0].data
loaded = []
stored = _programs.stored
def observe_load(key):
    entry = stored(key)
    if isinstance(entry, _programs._StoredProgram):
        loaded.append(entry)
    return entry
with patch.object(_programs, "stored", side_effect=observe_load):
    direct = run(1.0)
assert direct.devices() == {jax.local_devices()[0]}
assert all(not entry.broken for entry in loaded)
b = jnp.linspace(1.0, 3.0, 5)
four = hartmax.ensemble(run, b)
result = {"devices": jax.device_count(), "loaded": len(loaded), "direct": np.asarray(direct).tolist(),
          "has_fingerprint": _programs.cpu_fingerprint() is not None,
          "members": np.asarray(four).tolist(), "spread": len(four.sharding.device_set)}
"""
    ensemble_checks = """
one = np.asarray(hartmax.ensemble(run, b, devices=1))
assert np.max(np.abs(np.asarray(direct) - one[0])) < 1e-14
found = {"four": four, "two": hartmax.ensemble(run, b, devices=2),
         "chunk": hartmax.ensemble(run, b, devices=4, chunk=1)}
grad = [jax.grad(lambda s: jnp.sum(hartmax.ensemble(run, s * b, devices=d) ** 2))(1.0) for d in (1, None)]
result.update({"grad": [float(g) for g in grad],
    **{k: float(np.max(np.abs(np.asarray(v) - one))) for k, v in found.items()}})
x = hartmax.ensemble(lambda v: 2 * v, jnp.arange(6.0))  # members on other devices are moved, not refused
placed = [x[:3], x, jax.device_put(jnp.arange(6.0), jax.local_devices()[1])]
for members, devices in zip(placed, (None, 2, None)):
    assert np.array_equal(hartmax.ensemble(lambda v: 2 * v, members, devices=devices), 2 * np.asarray(members))
"""
    cache_safe = not hartmax._cache_read_unsafe()
    env = {
        **os.environ,
        "HARTMAX_COMPILATION_CACHE": "0",
        "JAX_PLATFORMS": "cpu",
        "JAX_ENABLE_COMPILATION_CACHE": str(cache_safe).lower(),
    }
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    if cache_safe:
        env["JAX_COMPILATION_CACHE_DIR"] = str(tmp_path)
    # First: XLA stops reading flags at the bare token CI's XLA_FLAGS carries.
    env["XLA_FLAGS"] = ("--xla_force_host_platform_device_count=4 " + env.get("XLA_FLAGS", "")).strip()

    def run_child(checks):
        child = subprocess.run(
            [sys.executable, "-c", code + checks + "\nprint(json.dumps(result))"],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert child.returncode == 0, child.stderr[-4000:]
        return json.loads(child.stdout.splitlines()[-1])

    cold = run_child(ensemble_checks)
    assert cold["devices"] == 4 and cold["spread"] == 4
    assert all(cold[k] < 1e-14 for k in ("four", "two", "chunk"))
    assert np.isfinite(cold["grad"][0]) and cold["grad"][0] != 0.0
    assert cold["grad"][1] == pytest.approx(cold["grad"][0], rel=1e-12, abs=0.0)
    # Check the ordinary restore and a four-device call with the cache populated.
    warm = run_child("")
    assert warm["devices"] == 4 and warm["spread"] == 4
    if cache_safe and warm["has_fingerprint"]:
        assert cold["loaded"] == 0 and warm["loaded"] > 0
    np.testing.assert_allclose(warm["direct"], cold["direct"], rtol=0, atol=1e-14)
    np.testing.assert_allclose(warm["members"], cold["members"], rtol=0, atol=1e-14)


def test_a_held_flow_rate_under_a_field_scale_is_the_run_at_that_field():
    """``advance(field_scale=s)`` is the run whose field is s times the problem's, a held ``flow_rate`` included: the
    unit response that holds the flux (taken once per run) and each step must be at the scaled field. RK3 from a
    perturbed start, where a response at the reference field is 1e-4 off. Active once ``advance`` takes ``flow_rate``."""
    if "flow_rate" not in inspect.signature(advance).parameters:
        pytest.skip("advance holds no flow rate on this branch")
    conditions = (
        BoundaryCondition(PERIODIC),
        BoundaryCondition(NEUMANN),
        BoundaryCondition(NEUMANN),
    )  # a duct
    kernel = lambda b: ChannelProblem(_BOX, conditions, magnetic_field=(0.0, b, 0.0), viscosity=0.1, dt=0.01)  # noqa: E731
    noise = np.random.default_rng(0)
    start = tuple(
        u.replace_data(jnp.asarray(0.1 * noise.standard_normal(u.data.shape)))
        for u in hartmax.core3d.zero_velocity(kernel(1.0))
    )

    def held(k, **scale):
        return advance(
            k, 6, start, viscous=k.viscous_factorizations(RK3), scheme=RK3, dt=0.01, flow_rate=2.0, **scale
        )  # noqa: E731

    scaled_run = jax.jit(lambda s: held(kernel(1.0), field_scale=s))
    expected = held(kernel(3.0)).velocity
    for scale in (3.0, jnp.asarray(3.0)):
        assert _worst(scaled_run(scale).velocity, expected) < 1e-12
    rejected = scaled_run(26.0)
    assert not np.asarray(rejected.finite).any() and float(rejected.time) == 0.0
    assert np.isnan(np.asarray(rejected.drive)).all()
    assert np.isnan(np.asarray(rejected.velocity[0].data)).all()


def test_two_threads_compiling_probes_leave_the_compilation_cache_as_it_was():
    """Each probe compile saves JAX's cache decision, suspends it and restores it; two threads whose compiles overlap,
    the second finishing last, would restore the suspended value without the lock that keeps them apart."""
    import threading
    import time

    from jax._src import compilation_cache

    from hartmax._programs import _compile_uncached

    meet = threading.Barrier(2, timeout=0.5)

    class Lowered:
        def __init__(self, delay):
            self.delay = delay

        def compile(self):
            with contextlib.suppress(
                threading.BrokenBarrierError
            ):  # with the lock, the other thread waits outside
                meet.wait()
            time.sleep(self.delay)

    before = compilation_cache._cache_used
    compilation_cache._cache_used = True
    try:
        threads = [threading.Thread(target=_compile_uncached, args=(Lowered(d),)) for d in (0.0, 0.2)]
        for thread in threads:
            thread.start()
            time.sleep(0.05)
        for thread in threads:
            thread.join()
        assert compilation_cache._cache_used is True
    finally:
        compilation_cache._cache_used = before


def test_a_stencil_probe_compiled_first_leaves_the_compilation_cache_on(tmp_path):
    """JAX decides at a process's first compile whether its persistent cache is used. A probe of the operators,
    compiled with that cache off, used to be that compile, and the cache then stayed off for the whole process."""
    if hartmax._cache_read_unsafe():
        pytest.skip("the cache stays off on macOS with jaxlib older than 0.10")
    code = """
import os, sys, jax, jax.numpy as jnp, hartmax
from hartmax import Problem, Solver
from hartmax.fields import Uniform
from hartmax.grid import Grid, axis
hartmax.enable_x64()
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
grid = Grid(axis(4, 0.0, 2.0), axis(4, 0.0, 2.0), axis(4, -1.0, 1.0))
problem = Problem(grid, bc=("periodic", "periodic", "wall"), B=Uniform(0.0, 0.0, 1.0), forcing=(1.0, 0.0, 0.0))
hartmax.solve(problem, Solver(method="euler", dt=0.01, steps=2))
print(sorted(os.listdir(sys.argv[1])))
"""
    env = {**os.environ, "HARTMAX_COMPILATION_CACHE": str(tmp_path), "JAX_ENABLE_COMPILATION_CACHE": "true"}
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    child = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)], env=env, capture_output=True, text=True, timeout=300
    )
    assert child.returncode == 0, child.stderr[-4000:]
    assert any(name.startswith("jit_") for name in os.listdir(tmp_path)), child.stdout


def test_transient_wall_conductance_gradient():
    hartmax.enable_x64()
    solver = Solver(method="rk3", dt=2e-3, steps=3)

    def energy(c):
        problem = _hunt(Wall(c, conducting=True))
        return jnp.sum(hartmax.solve(problem, solver).velocity[0].data ** 2)

    evaluate = jax.jit(jax.value_and_grad(energy))
    for c in (0.05, 0.12):
        value, slope = evaluate(c)
        assert float(value) == pytest.approx(float(energy(c)), rel=1e-10)
        assert abs(float(slope)) > 1e-8
        # Reuse the compiled primal for the four perturbed conductances.
        fd = _central(lambda x: evaluate(x)[0], c, 1e-4)
        assert float(slope) == pytest.approx(float(fd), rel=1e-5)


def test_transient_material_response():
    hartmax.enable_x64()
    grid = Grid(axis(2, 0.0, 1.0), axis(6, -1.0, 1.0), axis(6, -1.0, 1.0))
    solver = Solver(method="euler", dt=0.002, steps=3, dtype="float64")
    wall = Wall(conductivity=1.0, thickness=0.05)

    def outputs(z, stress=False):
        p = Problem(
            grid,
            density=z[0],
            viscosity=z[1],
            conductivity=z[2],
            bc=("periodic", Wall(0.05) if stress else wall, "wall"),
            B=Uniform(0.0, 5.0, 0.0),
            forcing=(1.0, 0.25, 0.0),
        )
        r = hartmax.solve(p, solver)
        if stress:
            return r.history["finite"], r.history["kinetic_energy"]
        return jnp.stack(
            (
                r.flow_rate,
                r.history["kinetic_energy"][-1],
                jnp.sum(r.pressure.data**2),
                jnp.sum(r.potential.data**2),
                sum(jnp.sum(j.data**2) for j in r.currents),
            )
        )

    x = np.array([1.2, 0.8, 1.15])
    stress = jax.jit(lambda rho: outputs(jnp.array([rho, 1.0, rho]), stress=True))
    finite, energy = stress(1e-200)
    assert finite.all()
    np.testing.assert_allclose(energy * 1e-200, stress(1.0)[1], rtol=1e-10)
    assert not stress(0.0)[0].any()
    value = jax.jit(outputs)
    actual = value(x)
    assert actual[2] > 1e-4
    np.testing.assert_allclose(actual, outputs(x), rtol=1e-9)
    assert np.all(np.isnan(value(x * [1, 1, 0])))
    grad = jax.jit(jax.grad(lambda z: jnp.sum(outputs(z))))(x)
    for d, slope in zip(np.eye(3), grad, strict=True):
        fd = jnp.sum(outputs(x + 1e-4 * d) - outputs(x - 1e-4 * d)) / 2e-4
        np.testing.assert_allclose(slope, fd, rtol=1e-5, atol=1e-9)


def _material_duct(rho, sigma, wall, force=1.0):
    grid = Grid(axis(2, 0.0, 1.0), axis(6, -1.0, 1.0), axis(6, -1.0, 1.0))
    return Problem(
        grid,
        density=rho,
        conductivity=sigma,
        bc=("periodic", wall, "wall"),
        B=Uniform(0.0, 5.0, 0.0),
        forcing=(force, 0.0, 0.0),
    )


def test_rk3_conductivity_at_fixed_wall_ratio():
    solver = Solver(method="rk3", dt=0.002, steps=2, dtype="float64")

    def flow(sigma):
        p = _material_duct(1.2, sigma, Wall(conductance=0.05))
        return hartmax.solve(p, solver).flow_rate

    value, slope = jax.jit(lambda x: jax.jvp(flow, (x,), (1.0,)))(1.15)
    assert value == pytest.approx(float(flow(1.15)), rel=1e-10)
    assert abs(slope) > 1e-8
    assert slope == pytest.approx(float(_central(flow, 1.15, 1e-4)), rel=1e-5)


def test_material_energy_float32_scaling():
    solver = Solver(method="euler", dt=0.002, steps=2, dtype="float32")

    @jax.jit
    def history(rho):
        p = _material_duct(rho, rho, Wall(0.05), force=1e9)
        return hartmax.solve(p, solver).history

    reference = history(np.float32(1.0))["kinetic_energy"]
    scaled = history(np.float32(1e-21))
    assert reference.dtype == jnp.float32
    assert scaled["finite"].all()
    np.testing.assert_allclose(scaled["kinetic_energy"] * 1e-21, reference, rtol=1e-5)
    overflow = history(np.float32(1e-30))
    assert jnp.isinf(overflow["kinetic_energy"]).all()
    assert not overflow["finite"].any()


def test_material_gradient_rejects_unsupported_settings():
    solver = Solver(method="euler", dt=0.002, steps=2)

    def run(rho, wall, **kwargs):
        return hartmax.solve(_material_duct(rho, 1.0, wall), solver, **kwargs).flow_rate

    with pytest.raises(NotImplementedError, match="from rest"):
        jax.grad(lambda x: run(x, Wall(), start="rest"))(1.0)
    with pytest.raises(NotImplementedError, match="no-slip"):
        jax.grad(lambda x: run(x, Wall(slip=True)))(1.0)
    with pytest.raises(ValueError, match="wall conductivity"):
        jax.grad(lambda x: run(x, Wall(conductivity=1.0)))(1.0)
