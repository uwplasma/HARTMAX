"""The compiled trajectory: equivalence with the host loop, and no host synchronisation."""

import dataclasses
import inspect
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hartmax import core3d
from hartmax.core3d import (
    ChannelProblem,
    advance,
    energy_budget,
    kinetic_energy,
    step,
    trajectory_diagnostics,
    zero_velocity,
)
from hartmax.grid import DIRICHLET, NEUMANN, PERIODIC, BoundaryCondition, Grid, uniform_faces
from hartmax.ops import divergence

pytestmark = pytest.mark.unit

PERIODIC_AXIS = BoundaryCondition(PERIODIC)
WALL = BoundaryCondition(NEUMANN)


def _problem(cells: int = 8, **overrides) -> ChannelProblem:
    grid = Grid(uniform_faces(3, 0.0, 1.0), uniform_faces(cells, -1.0, 1.0), uniform_faces(cells, -1.0, 1.0))
    settings = dict(
        grid=grid,
        conditions=(PERIODIC_AXIS, WALL, WALL),
        forcing=(1.0, 0.0, 0.0),
        dt=2.0e-3,
    )
    settings.update(overrides)
    return ChannelProblem(**settings)


def test_the_compiled_trajectory_reproduces_the_host_loop():
    problem = _problem()
    factorization = problem.factorization()
    steps = 12

    velocity = zero_velocity(problem)
    for _ in range(steps):
        velocity, _, _ = step(velocity, problem, factorization)

    run = advance(problem, steps, factorization=factorization)
    for scanned, looped in zip(run.velocity, velocity, strict=True):
        assert np.max(np.abs(np.asarray(scanned.data) - np.asarray(looped.data))) < 1e-13


def test_the_trajectory_reports_a_history_without_synchronising():
    problem = _problem()
    run = advance(problem, 10)
    assert run.steps == 10
    assert run.divergence_residual.shape == (10,)
    assert run.kinetic_energy.shape == (10,)
    # A driven flow starting from rest gains energy monotonically at first.
    energy = np.asarray(run.kinetic_energy)
    assert np.all(np.diff(energy) > 0.0)
    assert float(np.max(np.asarray(run.divergence_residual))) < 1e-11


def test_the_end_state_carries_the_final_pressure_and_potential():
    problem = _problem()
    run = advance(problem, 6)
    assert run.pressure.shape == problem.grid.shape
    assert run.potential.shape == problem.grid.shape
    assert np.all(np.isfinite(np.asarray(run.pressure.data)))
    assert float(np.max(np.abs(np.asarray(divergence(run.velocity).data)))) < 1e-11


def test_the_time_loop_holds_no_host_synchronisation():
    """A single `float(...)` inside the loop would serialise the device queue."""
    source = inspect.getsource(core3d)
    for pattern in (r"\bfloat\(\s*[a-z_]+\.data", r"\bbool\(", r"device_get", r"\.item\(\)"):
        assert not re.search(pattern, source), pattern


def test_the_trajectory_compiles_once_and_differentiates():
    problem = _problem(cells=6)
    factorization = problem.factorization()

    def kinetic(drive):
        driven = ChannelProblem(
            grid=problem.grid,
            conditions=problem.conditions,
            forcing=(drive, 0.0, 0.0),
            dt=problem.dt,
        )
        return advance(driven, 8, factorization=factorization).kinetic_energy[-1]

    value, gradient = jax.jit(jax.value_and_grad(kinetic))(1.0)
    assert float(value) > 0.0
    size = 1.0e-5
    difference = (kinetic(1.0 + size) - kinetic(1.0 - size)) / (2.0 * size)
    assert float(gradient) == pytest.approx(float(difference), rel=1e-6)


def test_checkpointing_does_not_change_the_answer():
    """Rematerialisation is a memory trade, not a numerical one."""
    problem = _problem(cells=6)
    factorization = problem.factorization()
    plain = advance(problem, 8, factorization=factorization, checkpoint=False)
    saved = advance(problem, 8, factorization=factorization, checkpoint=True)
    for first, second in zip(plain.velocity, saved.velocity, strict=True):
        assert np.max(np.abs(np.asarray(first.data) - np.asarray(second.data))) < 1e-14


def test_a_longer_trajectory_costs_no_extra_live_state():
    """Scan length is static, so the traced graph does not grow with the run."""
    problem = _problem(cells=6)
    factorization = problem.factorization()
    short = jax.make_jaxpr(lambda: advance(problem, 4, factorization=factorization).velocity[0].data)()
    long = jax.make_jaxpr(lambda: advance(problem, 64, factorization=factorization).velocity[0].data)()
    # The scan body is compiled once; only its trip count differs.
    assert abs(len(str(long)) - len(str(short))) < 0.05 * len(str(short))
    # Only scalar diagnostics are stacked per step; the fields ride in the carry. Stacking the
    # pressure and potential held 3.1 GiB over 100 steps at 128^3 to return the last pair.
    # Read the stacked outputs off their shapes: JAX 0.11 replaced the scan's num_carry parameter.
    # The compiled run is a call in the caller's program; its scan is inside.
    call = next(equation for equation in long.eqns if "jaxpr" in equation.params)
    scan = next(equation for equation in call.params["jaxpr"].eqns if equation.primitive.name == "scan")
    stacked = [var.aval.shape for var in scan.outvars if var.aval.shape[:1] == (64,)]
    assert stacked and all(shape == (64,) for shape in stacked)


def test_a_second_run_of_the_same_shape_compiles_nothing_and_a_chunked_restart_loses_nothing():
    """H0.2: the compiled trajectory is kept; the state is its only argument."""
    compiles = []
    jax.monitoring.register_event_duration_secs_listener(
        lambda event, duration, **_: (
            compiles.append(event) if event.endswith("backend_compile_duration") else None
        )
    )
    problem = _problem(cells=5)
    factorization, viscous = problem.factorization(), problem.viscous_factorizations()
    whole = advance(problem, 8, factorization=factorization, viscous=viscous)
    built = len(compiles)
    first = advance(problem, 4, factorization=factorization, viscous=viscous)
    second = advance(problem, 4, first.velocity, factorization=factorization, viscous=viscous)
    again = advance(problem, 4, factorization=factorization, viscous=viscous)
    equal = advance(_problem(cells=5), 4, factorization=factorization, viscous=viscous)
    assert len(compiles) == built + 1  # the four-step program, once
    assert all(np.array_equal(a.data, b.data) for a, b in zip(again.velocity, equal.velocity, strict=True))
    assert core3d._compiled_trajectory.cache_info().hits >= 3
    # The compiled run is the scan it replaces (to 1e-33, in entries that are zero to round-off), and
    # restarting at a step boundary loses nothing.
    inline = core3d._trajectory(problem, 8, factorization, viscous, core3d.EULER, None, True)(
        zero_velocity(problem), 0.0
    )
    for chunked, complete, plain in zip(second.velocity, whole.velocity, inline.velocity, strict=True):
        assert np.max(np.abs(np.asarray(complete.data) - np.asarray(plain.data))) <= 1e-30
        assert np.max(np.abs(np.asarray(chunked.data) - np.asarray(complete.data))) < 1e-14


def test_the_trajectory_is_a_pytree_that_jits_and_vmaps_over_the_state():
    problem = _problem(cells=5)
    rng = np.random.default_rng(1)
    starts = [
        tuple(
            f.replace_data(f.data + 1e-2 * jnp.asarray(rng.standard_normal(f.data.shape)))
            for f in zero_velocity(problem)
        )
        for _ in range(3)
    ]
    batch = jax.tree.map(lambda *leaves: jnp.stack(leaves), *starts)
    mapped = jax.vmap(lambda start: advance(problem, 3, start))(batch)
    jitted = jax.jit(lambda start: advance(problem, 3, start))
    for index, start in enumerate(starts):
        single = jitted(start)
        assert single.steps == 3 and mapped.kinetic_energy.shape == (3, 3)
        assert np.allclose(mapped.kinetic_energy[index], single.kinetic_energy, rtol=1e-13)
        assert np.allclose(mapped.velocity[0].data[index], single.velocity[0].data, atol=1e-14)


def test_diagnostics_match_a_direct_evaluation():
    problem = _problem(cells=6)
    velocity = zero_velocity(problem)
    velocity, _, _ = step(velocity, problem)
    residual, energy = trajectory_diagnostics(velocity, problem)
    assert float(residual) == pytest.approx(float(jnp.max(jnp.abs(divergence(velocity).data))), rel=1e-12)
    assert float(energy) >= 0.0


def test_advance_validates_its_length():
    with pytest.raises(ValueError, match="steps must be positive"):
        advance(_problem(cells=4), 0)


def _uniform_duct(cells: int = 12, hartmann: float = 10.0, conductance: float = 0.0, **overrides):
    """A duct on a uniform mesh."""
    grid = Grid(uniform_faces(1, 0.0, 1.0), uniform_faces(cells, -1.0, 1.0), uniform_faces(cells, -1.0, 1.0))
    settings = dict(
        grid=grid,
        conditions=(PERIODIC_AXIS, WALL, WALL),
        conductivity=1.0,
        magnetic_field=(0.0, hartmann, 0.0),
        forcing=(1.0, 0.0, 0.0),
        dt=2.0e-3,
        wall_conductance=(0.0, conductance, 0.0),
    )
    settings.update(overrides)
    return ChannelProblem(**settings)


def test_the_lorentz_force_does_exactly_minus_the_joule_dissipation():
    """A discrete identity, not an approximation: it holds at any state, to round-off."""
    problem = _uniform_duct()
    run = advance(problem, 20)
    budget = energy_budget(run.velocity, problem)
    assert float(jnp.abs(budget.ohmic_defect / budget.scale)) < 1e-12
    assert float(budget.joule) > 0.0
    assert float(budget.lorentz) < 0.0


@pytest.mark.parametrize(("hartmann", "cells"), [(20.0, 24), (100.0, 32)])
def test_the_ohmic_identity_is_exact_on_a_layer_mesh(hartmann, cells):
    """Stretched cells too: the force interpolation is the transpose of the electromotive one.

    Discretely, Lorentz work plus Joule dissipation is ``<div J, phi>``, which the
    potential solve makes zero to its own round-off. With the distance-weighted
    interpolation the two sides differed by 1e-4 to 3e-3 on these meshes. The
    defect is measured against the Joule dissipation itself, not the largest term
    of the budget, so a small current cannot hide it.

    A random divergence-free velocity carries currents as large as its
    electromotive force, and the identity closes with nothing subtracted. In a
    developed state the current is a small difference between the motional and
    the potential terms, so the round-off of the potential solve is amplified by
    the Hartmann number (1e-10 of the Joule term here); the charge term is then
    subtracted, which leaves the interpolations alone under test.
    """
    import dataclasses

    from hartmax.core3d import duct_problem, face_currents, project, velocity_offset
    from hartmax.grid import Field
    from hartmax.ops import cell_inner_product

    problem = dataclasses.replace(duct_problem(hartmann=hartmann, cells=cells), dt=1.0e-2)
    marched = advance(problem, 10, viscous=problem.viscous_factorizations()).velocity
    keys = jax.random.split(jax.random.PRNGKey(4), 3)
    random = project(
        tuple(
            Field(
                jax.random.normal(
                    keys[axis], problem.grid.offset_shape(velocity_offset(axis)), dtype=jnp.float64
                ),
                velocity_offset(axis),
                problem.grid,
            )
            for axis in range(3)
        ),
        problem,
    )[0]
    for state in (marched, random):
        budget = energy_budget(state, problem)
        potential, currents, _ = face_currents(state, problem)
        charge = cell_inner_product(divergence(currents), potential)
        assert float(budget.joule) > 0.0
        assert float(jnp.abs((budget.ohmic_defect - charge) / budget.joule)) < 1e-12
    assert float(jnp.abs(budget.ohmic_defect / budget.joule)) < 1e-12


def test_a_conducting_wall_takes_power_out_through_the_boundary():
    """Leaving the boundary work out is a large error; with it the ohmic identity closes to round-off.

    The sheet takes its current across the half cell and dissipates it at its own potential. The adjacent
    cell value as the wall potential left a first-order defect: 2.7e-3 and 1.3e-3 on these meshes.
    """
    budgets = {}
    for cells in (12, 24):
        problem = _uniform_duct(cells, conductance=0.05)
        budgets[cells] = energy_budget(
            advance(problem, 20, viscous=problem.viscous_factorizations()).velocity, problem
        )
    budget = budgets[12]
    assert float(budget.wall) > 0.0
    # Dropping the boundary work is a percent-level error.
    without = float(jnp.abs((budget.joule + budget.lorentz) / budget.scale))
    assert without > 1.0e-2
    for budget in budgets.values():
        assert abs(float(budget.ohmic_defect / budget.scale)) < 1e-12


@pytest.mark.parametrize("conductance", [0.0, 0.05])
def test_the_ohmic_identity_holds_in_a_varying_field(conductance):
    """Plan step 1.9a: the ANL fringe with its solenoidal pair, on a layer mesh, with and without a thin wall.

    The field is a coefficient on the current faces of both paths, so the identity stays exact. A thin
    wall's half-cell current carries no electromotive force and so exerts no force; with the force taken
    from it, the fringe's ``B_x`` at the Hartmann walls left a defect of 2.3e-6 of the Joule term.
    """
    import dataclasses

    from hartmax.core3d import duct_problem, fringe_field, project, velocity_offset
    from hartmax.grid import Field

    duct = duct_problem(hartmann=20.0, cells=24, wall_conductance=conductance)
    grid = Grid(uniform_faces(8, -6.0, 6.0), duct.grid.y_faces, duct.grid.z_faces)
    problem = dataclasses.replace(duct, grid=grid, magnetic_field=fringe_field(grid, strength=20.0))
    keys = jax.random.split(jax.random.PRNGKey(4), 3)
    offsets = [velocity_offset(axis) for axis in range(3)]
    random = tuple(
        Field(
            jax.random.normal(keys[axis], grid.offset_shape(offsets[axis]), dtype=jnp.float64),
            offsets[axis],
            grid,
        )
        for axis in range(3)
    )
    budget = energy_budget(project(random, problem)[0], problem)
    assert float(budget.joule) > 0.0
    assert (float(budget.wall) > 0.0) == (conductance > 0.0)
    assert float(jnp.abs(budget.ohmic_defect / budget.joule)) < 1e-12


def test_the_budget_is_the_rate_of_change_of_kinetic_energy():
    """`defect` is dE/dt, so a step of half the size halves the error against it."""
    errors = []
    for step_size in (4.0e-3, 2.0e-3):
        problem = _uniform_duct(dt=step_size)
        start = advance(problem, 10).velocity
        budget = energy_budget(start, problem)
        after, _, _ = step(start, problem)
        rate = (kinetic_energy(after, problem) - kinetic_energy(start, problem)) / step_size
        errors.append(abs(float((rate - budget.defect) / budget.scale)))
    assert errors[1] < 0.6 * errors[0], errors


def test_a_mixed_precision_trajectory_follows_the_float64_one(true_float32_matmuls):
    """Float32 solves with float64 corrections, twenty implicit steps on a layer-resolving duct."""
    from hartmax.grid import wall_resolving_faces

    hartmann = 20.0
    transverse, spanwise = (
        wall_resolving_faces(24, -1.0, 1.0, layer_thickness=thickness, cells_in_layer=6, max_ratio=None)
        for thickness in (1.0 / hartmann, 1.0 / np.sqrt(hartmann))
    )
    grid = Grid(uniform_faces(4, 0.0, 1.0), transverse, spanwise)
    runs = {}
    for precision in ("state", "mixed"):
        problem = _uniform_duct(hartmann=hartmann, grid=grid, precision=precision)
        runs[precision] = advance(
            problem, 20, factorization=problem.factorization(), viscous=problem.viscous_factorizations()
        )
    reference, mixed = runs["state"], runs["mixed"]
    scale = max(float(jnp.max(jnp.abs(field.data))) for field in reference.velocity)
    difference = max(
        float(jnp.max(jnp.abs(first.data - second.data)))
        for first, second in zip(mixed.velocity, reference.velocity, strict=True)
    )
    assert difference < 1e-9 * scale
    potential = reference.potential.data
    assert float(jnp.max(jnp.abs(mixed.potential.data - potential))) < 1e-9 * float(
        jnp.max(jnp.abs(potential))
    )
    # An axially uniform drive leaves no divergence to project: both pressures are round-off.
    assert float(jnp.max(jnp.abs(mixed.pressure.data - reference.pressure.data))) < 1e-12
    with pytest.raises(ValueError, match="precision must be"):
        _uniform_duct(precision="half")


def test_a_run_can_be_taken_in_chunks():
    """Restart is the same physics: the state is the whole of it."""
    problem = _problem()
    factorization = problem.factorization()
    whole = advance(problem, 12, factorization=factorization)
    first = advance(problem, 6, factorization=factorization)
    second = advance(problem, 6, first.velocity, factorization=factorization)
    for chunked, complete in zip(second.velocity, whole.velocity, strict=True):
        assert np.max(np.abs(np.asarray(chunked.data) - np.asarray(complete.data))) < 1e-14


def _thermal_of(problem: ChannelProblem):
    """The flow with insulated thermal walls, for its Joule heat; plan step 5.1d."""
    from hartmax.thermal import ThermalProblem, thermal_boundary

    insulated = thermal_boundary("heat_flux", conductivity=1.0)
    conditions = tuple(PERIODIC_AXIS if c.is_periodic else insulated for c in problem.conditions)
    return ThermalProblem(
        problem, conditions, specific_heat=1.0, thermal_conductivity=1.0, reference_temperature=0.0
    )


def _layered_duct() -> ChannelProblem:
    grid = Grid(uniform_faces(1, 0.0, 1.0), uniform_faces(12, -1.0, 1.0), uniform_faces(12, -1.0, 1.0))
    end = ((2.0, 2.0), (0.1, 0.1))
    return ChannelProblem(
        grid,
        (PERIODIC_AXIS, WALL, WALL),
        magnetic_field=(0.0, 10.0, 0.0),
        wall_layers=(None, (end, end), None),
    )


def _solid_duct() -> ChannelProblem:
    """``_layered_duct``'s walls as solid walls, on the extended grid's PCG (plan step 5.4b, part 3)."""
    import dataclasses

    from hartmax.core3d import SolidWall

    wall = SolidWall(0.2, 2, 1.0, 1.0, 2.0)
    return dataclasses.replace(
        _layered_duct(),
        wall_layers=(None, None, None),
        solid_walls=((None, None), (wall, wall), (None, None)),
    )


@pytest.mark.parametrize("walls", ["insulating-uniform", "insulating-stretched", "thin", "layers", "solid"])
def test_the_deposited_joule_heat_integrates_to_the_budget_joule_power(walls):
    """On one state, the fluid's deposited heat is energy_budget's ``joule`` to 1e-11 (ADR 0008, V12).

    Interior faces share their dissipation between two half cells, a wall face
    gives the fluid only its own, and a conducting wall's dissipation stays out.
    """
    from hartmax.core3d import duct_problem, face_currents, project, velocity_offset
    from hartmax.grid import CENTER, Field
    from hartmax.ops import cell_inner_product
    from hartmax.thermal import _joule_heating

    problem = {
        "insulating-uniform": lambda: _uniform_duct(12),
        "insulating-stretched": lambda: duct_problem(hartmann=20.0, cells=24),
        "thin": lambda: duct_problem(hartmann=20.0, cells=24, wall_conductance=0.05),
        "layers": _layered_duct,
        "solid": _solid_duct,
    }[walls]()
    keys = jax.random.split(jax.random.PRNGKey(5), 3)
    noise = tuple(
        Field(
            jax.random.normal(keys[axis], problem.grid.offset_shape(velocity_offset(axis))),
            velocity_offset(axis),
            problem.grid,
        )
        for axis in range(3)
    )
    state = project(noise, problem)[0]
    heat = _joule_heating(face_currents(state, problem)[1], _thermal_of(problem))
    budget = energy_budget(state, problem)
    deposited = float(
        cell_inner_product(heat, Field(jnp.ones(problem.grid.shape), (CENTER,) * 3, problem.grid))
    )
    assert float(jnp.min(heat.data)) >= 0.0 and float(budget.joule) > 0.0
    assert abs(deposited - float(budget.joule)) <= 1e-11 * float(budget.joule)
    assert (float(budget.wall) > 0.0) == (walls in ("thin", "layers", "solid"))


def test_no_field_or_a_field_along_the_flow_deposits_no_heat():
    from hartmax.core3d import face_currents
    from hartmax.thermal import _joule_heating

    for field in ((0.0, 0.0, 0.0), (3.0, 0.0, 0.0)):
        problem = _uniform_duct(8, magnetic_field=field)
        rest = zero_velocity(problem)
        along = (rest[0].replace_data(jnp.ones_like(rest[0].data)), *rest[1:])
        heat = _joule_heating(face_currents(along, problem)[1], _thermal_of(problem))
        assert float(jnp.max(jnp.abs(heat.data))) <= 1e-24


# The coupled thermal step and its heat ledger (plan step 5.1f).


def _heated(flow: ChannelProblem, conditions=None, **settings):
    from hartmax.thermal import ThermalProblem, thermal_boundary

    insulated = thermal_boundary("heat_flux", conductivity=0.5)
    conditions = conditions or tuple(PERIODIC_AXIS if c.is_periodic else insulated for c in flow.conditions)
    return ThermalProblem(flow, conditions, 2.0, 0.5, 300.0, **settings)


def _cells(thermal, values):
    from hartmax.grid import CENTER, Field

    grid = thermal.thermal_grid
    return Field(jnp.broadcast_to(jnp.asarray(values, dtype=jnp.float64), grid.shape), (CENTER,) * 3, grid)


@pytest.mark.parametrize("gravity", [(0.0, 0.0, 0.0), (1.0, 0.0, -1.0)])
def test_a_passive_thermal_step_moves_the_flow_exactly_as_step_does(monkeypatch, gravity):
    """With one potential solve: the Lorentz force and the Joule heat share it. A stored ``g`` with ``beta = 0`` is passive."""
    from hartmax.thermal import build_thermal_step, initial_thermal_state

    flow = _uniform_duct(8, conductance=0.05)
    viscous = flow.viscous_factorizations()
    velocity = advance(flow, 3, viscous=viscous).velocity
    thermal = _heated(flow, gravity=gravity)
    state = initial_thermal_state(thermal, 300.0, velocity)
    solves, solve = [], core3d._solve_potential
    monkeypatch.setattr(core3d, "_solve_potential", lambda *args: solves.append(1) or solve(*args))
    moved = build_thermal_step(thermal, dtype=jnp.float64)(state, _cells(thermal, 0.0))[0].velocity
    assert len(solves) == 1
    expected = step(velocity, flow, flow.factorization(), viscous)[0]
    assert all(np.array_equal(a.data, b.data) for a, b in zip(moved, expected))


@pytest.mark.parametrize("case", ["heated", "fluxes", "walls", "flowing"])
def test_the_heat_ledger_closes_at_its_rounding_floor(case):
    """Storage plus conduction out is Joule plus external heat, measured at ``max(1e-10 P, 64 eps C V T / dt)``."""
    from hartmax.thermal import build_thermal_step, initial_thermal_state, thermal_boundary

    flow = _uniform_duct(8, hartmann=10.0 if case == "flowing" else 0.0)
    insulated = thermal_boundary("heat_flux", conductivity=0.5)
    walls = {
        "fluxes": thermal_boundary("heat_flux", 2.0, 5.0, conductivity=0.5),
        "walls": thermal_boundary("temperature", 290.0, 310.0),
    }.get(case, insulated)
    thermal = _heated(flow, (PERIODIC_AXIS, walls, insulated))
    noise = 0.1 * np.random.default_rng(17).standard_normal(flow.grid.shape)
    velocity = advance(flow, 5, viscous=flow.viscous_factorizations()).velocity if case == "flowing" else None
    state = initial_thermal_state(thermal, 300.0 + noise, velocity)
    source = _cells(thermal, 7.0 if case in ("heated", "flowing") else 0.0)
    thermal_step = build_thermal_step(thermal, dtype=jnp.float64)
    floor = 64 * np.finfo(float).eps * thermal.heat_capacity * 4.0 * 310.0 / flow.dt
    for _ in range(3):
        state, record = thermal_step(state, source)
        terms = (record.joule_power, record.external_power, record.conductive_heat_out, record.storage_rate)
        power = max(abs(float(value)) for value in terms)
        assert abs(float(record.heat_balance_residual)) <= max(1e-10 * power, floor)
        assert float(record.heat_solve_residual) <= 1e-12 * 310.0 / flow.dt and bool(record.finite)
    if case == "fluxes":
        assert float(record.conductive_heat_out) == pytest.approx((2.0 + 5.0) * 2.0, rel=1e-12)
    if case == "walls":  # the wall cells keep evolving: no wall value is written into them
        assert float(jnp.max(state.temperature.data[:, [0, -1], :])) < 309.0
    assert (float(record.joule_power) > 0.0) == (case == "flowing")
    assert float(record.external_power) == pytest.approx(28.0 if case in ("heated", "flowing") else 0.0)


def test_mean_cooling_by_wall_fluxes():
    from hartmax.thermal import build_thermal_step, initial_thermal_state, thermal_boundary

    flow = _uniform_duct(6, hartmann=0.0)
    walls = thermal_boundary("heat_flux", -2.0, 5.0, conductivity=0.5)
    insulated = thermal_boundary("heat_flux", conductivity=0.5)
    thermal = _heated(flow, (PERIODIC_AXIS, walls, insulated))
    step = build_thermal_step(thermal, dtype=jnp.float64)
    end, _ = step(initial_thermal_state(thermal, 1.0), _cells(thermal, 1.0))
    rate = (4 * 1.0 - 2 * (5.0 - 2.0)) / (4 * 2.0)  # volume 4, wall area 2
    assert float(jnp.mean(end.temperature.data - 1.0)) == pytest.approx(flow.dt * rate, abs=1e-12)


def test_the_thermal_step_keeps_its_structure_and_compute_dtype():
    """Six array leaves in, the pressure's among them, the same out, whole-output jit; a foreign dtype is refused,
    true float32 runs."""
    import subprocess
    import sys

    from hartmax.thermal import build_thermal_step, initial_thermal_state

    thermal = _heated(_uniform_duct(6, hartmann=4.0), expansion_coefficient=1.0e-3, gravity=(0.0, 0.0, -1.0))
    thermal_step = build_thermal_step(thermal, dtype=jnp.float64)
    state = initial_thermal_state(thermal, 300.0)
    leaves, tree = jax.tree_util.tree_flatten(state)
    new, record = jax.jit(thermal_step)(state, _cells(thermal, 1.0))
    assert len(leaves) == 6 and jax.tree_util.tree_structure(new) == tree and len(record) == 21
    flags = ("finite", "backflow_boundary_valid", "conduction_iterations")  # two flags and a count
    values = [value for name, value in record._asdict().items() if name not in flags]
    assert all(leaf.dtype == jnp.float64 for leaf in jax.tree_util.tree_leaves((new, values)))
    assert jax.tree_util.tree_structure(jax.eval_shape(thermal_step, state, _cells(thermal, 1.0))[0]) == tree
    with pytest.raises(ValueError, match="compute dtype"):
        build_thermal_step(thermal, dtype=jnp.float32)
    code = """
import jax.numpy as jnp
from hartmax.core3d import ChannelProblem
from hartmax.grid import NEUMANN, PERIODIC, BoundaryCondition, Grid, uniform_faces
from hartmax.thermal import ThermalProblem, build_thermal_step, initial_thermal_state, thermal_boundary
walls = BoundaryCondition(NEUMANN)
grid = Grid(uniform_faces(1, 0.0, 1.0), uniform_faces(6, -1.0, 1.0), uniform_faces(6, -1.0, 1.0))
flow = ChannelProblem(grid, (BoundaryCondition(PERIODIC), walls, walls), magnetic_field=(0.0, 4.0, 0.0))
insulated = thermal_boundary("heat_flux", conductivity=0.5)
thermal = ThermalProblem(flow, (BoundaryCondition(PERIODIC), insulated, insulated), 2.0, 0.5, 300.0)
state = initial_thermal_state(thermal, 300.0)
new, record = build_thermal_step(thermal, dtype=jnp.float32)(state, state.temperature)
print(new.temperature.dtype, record.sensible_energy.dtype, bool(record.finite))
"""
    environment = {**__import__("os").environ, "JAX_ENABLE_X64": "false"}
    result = subprocess.run(
        [sys.executable, "-c", code], env=environment, capture_output=True, text=True, check=True
    )
    assert result.stdout.split() == ["float32", "float32", "True"]


def test_thermal_inputs_are_checked_before_a_run():
    from hartmax.thermal import initial_thermal_state, validate_thermal_inputs

    thermal = _heated(_uniform_duct(6))
    state, source = initial_thermal_state(thermal, 300.0), _cells(thermal, 0.0)
    validate_thermal_inputs(thermal, state, source, divergence_tolerance=1e-12)
    velocity = state.velocity
    leaky = (velocity[0], velocity[1].replace_data(velocity[1].data.at[:, 0, :].set(1.0)), velocity[2])
    swirl = (velocity[0], velocity[1].replace_data(velocity[1].data.at[:, 3, :].set(1.0)), velocity[2])
    for bad_state, bad_source, tolerance in (
        (state, source, -1.0),
        (state._replace(temperature=velocity[0]), source, 0.0),
        (
            state._replace(
                temperature=state.temperature.replace_data(state.temperature.data.at[0, 0, 0].set(np.nan))
            ),
            source,
            0.0,
        ),
        (
            state._replace(
                temperature=state.temperature.replace_data(state.temperature.data.astype(jnp.float32))
            ),
            source,
            0.0,
        ),
        (state._replace(velocity=velocity[:2]), source, 0.0),
        (state._replace(time=jnp.asarray(np.inf)), source, 0.0),
        (state._replace(velocity=leaky), source, 1e9),
        (state._replace(velocity=swirl), source, 1e-12),
        (state, _cells(_heated(_uniform_duct(8)), 0.0), 0.0),
    ):
        with pytest.raises(ValueError):
            validate_thermal_inputs(thermal, bad_state, bad_source, divergence_tolerance=tolerance)


# The compiled thermal run: scan, derivatives and compilation (plan step 5.1g).


def _buoyant_duct():
    from hartmax.thermal import thermal_boundary

    insulated = thermal_boundary("heat_flux", conductivity=0.5)
    walls = (PERIODIC_AXIS, insulated, thermal_boundary("temperature", 301.0, 299.0))
    return _heated(
        _uniform_duct(6, hartmann=4.0), walls, expansion_coefficient=1.0e-2, gravity=(0.0, 0.0, -1.0)
    )


def _pattern(thermal, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(thermal.flow.grid.shape)


def test_the_thermal_scan_reproduces_the_stepped_loop_and_stacks_only_scalars():
    from hartmax.thermal import advance_thermal, build_thermal_step, initial_thermal_state

    thermal = _buoyant_duct()
    thermal_step = build_thermal_step(thermal, dtype=jnp.float64)
    state, source = initial_thermal_state(thermal, 300.0 + 0.3 * _pattern(thermal, 18)), _cells(thermal, 1.0)
    looped = state
    for _ in range(6):
        looped, _ = thermal_step(looped, source)
    final, history = jax.jit(lambda start, heat: advance_thermal(thermal_step, start, heat, 6))(state, source)
    for scanned, stepped in zip(jax.tree_util.tree_leaves(final), jax.tree_util.tree_leaves(looped)):
        assert float(jnp.max(jnp.abs(scanned - stepped))) <= 1e-12 * max(
            1.0, float(jnp.max(jnp.abs(stepped)))
        )
    assert all(np.shape(value) == (6,) for value in history) and bool(jnp.all(history.finite))

    def traced(steps):
        return jax.make_jaxpr(lambda start: advance_thermal(thermal_step, start, source, steps))(state)

    short, long = traced(4), traced(128)
    assert abs(len(str(long)) - len(str(short))) < 0.01 * len(str(short))
    scan = next(equation for equation in long.eqns if equation.primitive.name == "scan")
    stacked = [var.aval.shape for var in scan.outvars if var.aval.shape[:1] == (128,)]  # by shape: JAX 0.11
    assert stacked and all(shape == (128,) for shape in stacked)
    with pytest.raises(ValueError, match="steps must be positive"):
        advance_thermal(thermal_step, state, source, 0)
    strided_final, strided = advance_thermal(thermal_step, state, source, 6, diagnostics=3)
    assert all(np.shape(value) == (2,) for value in strided)  # the last step of each block of three
    for kept, every in zip(jax.tree_util.tree_leaves(strided), jax.tree_util.tree_leaves(history)):
        assert np.allclose(
            np.asarray(kept), np.asarray(every)[2::3], rtol=1e-9, atol=1e-8
        )  # the ledger's rounding floor
    assert np.allclose(strided_final.temperature.data, final.temperature.data, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="multiple of the diagnostics stride"):
        advance_thermal(thermal_step, state, source, 6, diagnostics=4)

    def counted(start, heat, **options):  # a step is called only while it is traced
        traces.append(1)
        return thermal_step(start, heat, **options)

    traces, counted.problem, counted.cacheable = [], thermal_step.problem, thermal_step.cacheable
    first = advance_thermal(counted, state, source, 6)[0]
    once = len(traces)
    again = advance_thermal(counted, state, _cells(thermal, 2.0), 6)[0]  # new values, same program
    assert len(traces) == once and not np.allclose(again.temperature.data, first.temperature.data)
    level = {"q": 1.0}  # a source in time is never kept: it may read state that changes between calls
    low = advance_thermal(counted, state, lambda t: _cells(thermal, level["q"]), 6)[0]
    level["q"] = 5.0
    high = advance_thermal(counted, state, lambda t: _cells(thermal, level["q"]), 6)[0]
    assert not np.allclose(high.temperature.data, low.temperature.data)

    def driven(a):  # a step built from a traced forcing is never kept past its trace
        problem = dataclasses.replace(thermal, flow=dataclasses.replace(thermal.flow, forcing=(a, 0.0, 0.0)))
        built = build_thermal_step(problem, dtype=jnp.float64)
        return jnp.sum(advance_thermal(built, state, source, 2)[0].velocity[0].data)

    with jax.checking_leaks():
        jax.grad(driven)(1.0)


def test_a_source_in_time_reads_its_closure_at_every_call():
    """A callable source is not kept between eager calls: a changed closure, or one that held a tracer, is read anew."""
    from hartmax.thermal import advance_thermal, build_thermal_step, initial_thermal_state

    thermal = _buoyant_duct()
    thermal_step = build_thermal_step(thermal, dtype=jnp.float64)
    state = initial_thermal_state(thermal, 300.0 + 0.3 * _pattern(thermal, 18))
    amplitude = {"value": 1.0}

    def scaled(time):
        return _cells(thermal, amplitude["value"])

    def mean_temperature(value):
        amplitude["value"] = value
        return jnp.mean(advance_thermal(thermal_step, state, scaled, 1)[0].temperature.data)

    single, doubled = float(mean_temperature(1.0)), float(mean_temperature(2.0))
    assert doubled - single > 1e-4  # a kept run returned the first amplitude's mean again
    assert np.isfinite(float(jax.grad(mean_temperature)(1.0)))  # the closure holds a tracer here
    assert abs(float(mean_temperature(2.0)) - doubled) < 1e-12  # and a concrete value again


@pytest.mark.slow
def test_a_thermal_rollout_takes_forward_jacobians_and_a_symmetric_hessian():
    """``jax.jacfwd`` and ``jax.hessian`` pass through a rollout: SOLVAX masks a failed solve inside the solve."""
    from hartmax.thermal import advance_thermal, build_thermal_step, initial_thermal_state

    thermal = _buoyant_duct()
    thermal_step = build_thermal_step(thermal, dtype=jnp.float64)
    state = initial_thermal_state(thermal, 300.0 + 0.3 * _pattern(thermal, 18))

    def objective(p):
        return p[1] * jnp.mean(
            advance_thermal(thermal_step, state, _cells(thermal, p[0]), 2)[0].temperature.data
        )

    at = jnp.array([0.4, 1.0])
    gradient, hessian = jax.grad(objective)(at), np.asarray(jax.hessian(objective)(at))
    np.testing.assert_allclose(jax.jacfwd(objective)(at), gradient, rtol=1e-10)
    # p[1] = 1 multiplies a function of p[0] whose slope is gradient[0].
    np.testing.assert_allclose(hessian, [[hessian[0, 0], gradient[0]], [gradient[0], 0]], rtol=1e-10)


def test_new_values_reuse_the_compiled_run_and_a_new_problem_rebuilds():
    import dataclasses

    from hartmax.thermal import advance_thermal, build_thermal_step, initial_thermal_state

    thermal = _buoyant_duct()
    thermal_step, traces = build_thermal_step(thermal, dtype=jnp.float64), []

    def run(start, heat):
        traces.append(1)
        return advance_thermal(thermal_step, start, heat, 3)[0].temperature.data

    compiled = jax.jit(run)
    first = compiled(initial_thermal_state(thermal, 300.0), _cells(thermal, 1.0))
    second = compiled(
        initial_thermal_state(thermal, 300.5 + 0.1 * _pattern(thermal, 19)), _cells(thermal, 2.0)
    )
    assert len(traces) == 1 and not np.allclose(first, second)
    for problem, same in ((dataclasses.replace(thermal, thermal_conductivity=2.0), False), (thermal, True)):
        rebuilt = build_thermal_step(problem, dtype=jnp.float64)
        again = advance_thermal(rebuilt, initial_thermal_state(thermal, 300.0), _cells(thermal, 1.0), 3)[0]
        assert np.allclose(again.temperature.data, first, rtol=1e-13, atol=0.0) == same


def _objective(thermal, target: str):
    from hartmax.thermal import advance_thermal, build_thermal_step, initial_thermal_state

    thermal_step = build_thermal_step(thermal, dtype=jnp.float64)
    base, direction = 300.0 + 0.5 * _pattern(thermal, 20), _pattern(thermal, 21)

    def objective(amplitude, checkpoint=True):
        heated = target == "heat source"
        start = initial_thermal_state(thermal, base + (0.0 if heated else amplitude) * direction)
        heat = _cells(thermal, 1.0 + (amplitude if heated else 0.0))
        final, _ = advance_thermal(thermal_step, start, heat, 6, checkpoint=checkpoint)
        if target == "buoyant velocity":
            return sum(jnp.sum(component.data**2) for component in final.velocity)
        return jnp.sum((final.temperature.data - 300.0) ** 2)

    return objective


def test_checkpointing_changes_neither_the_thermal_run_nor_its_gradient():
    objective = _objective(_buoyant_duct(), "initial temperature")
    saved, plain = (jax.value_and_grad(lambda a, c=c: objective(a, c))(0.2) for c in (True, False))
    assert float(saved[0]) == pytest.approx(float(plain[0]), rel=1e-13)
    assert float(saved[1]) == pytest.approx(float(plain[1]), rel=1e-12)


@pytest.mark.parametrize("advection", ["upwind", "van_leer"])
@pytest.mark.parametrize("target", ["initial temperature", "heat source", "buoyant velocity"])
def test_thermal_gradients_match_central_differences(target, advection):
    """The best of three difference sizes within 1e-5 (ADR 0008, V17); the velocity feels the temperature only by buoyancy.
    The van Leer limiter is only piecewise smooth; that the gate holds for it on this random start is a measured
    result of this fixture, not a property of the limiter."""
    import dataclasses

    objective = jax.jit(_objective(dataclasses.replace(_buoyant_duct(), advection=advection), target))
    gradient = float(jax.jit(jax.grad(objective))(0.0))
    errors = [
        abs(gradient - float(objective(size) - objective(-size)) / (2.0 * size)) / abs(gradient)
        for size in (1.0e-2, 1.0e-3, 1.0e-4)
    ]
    assert abs(gradient) > 0.0 and min(errors) < 1e-5, (gradient, errors)


def test_the_thermal_page_workflow_runs_as_written():
    """The worked example of docs/how_to/heated_duct.md, executed from the page (plan step 5.1h)."""
    from pathlib import Path

    page = Path(__file__).resolve().parents[1] / "docs" / "how_to" / "heated_duct.md"
    section = page.read_text().split("## A worked example", 1)[1]
    code = section.split("```python\n", 1)[1].split("```", 1)[0]
    namespace = {"__name__": "thermal_page"}
    exec(compile(code, str(page), "exec"), namespace)
    assert namespace["history"].temperature_max.shape == (200,)
    assert float(namespace["problem"].expansion_coefficient) > 0.0  # both variants ran


# Heat carried into and out of an open duct (plan step 5.3).


def _plug_duct(cells: int, inlet: float = 0.0, conductivity: float = 0.2):
    """A duct open along x on [0, 1], one periodic cell across, and the held unit plug flow it carries."""
    from hartmax.thermal import ThermalProblem, thermal_boundary

    grid = Grid(uniform_faces(cells, 0.0, 1.0), uniform_faces(1, 0.0, 1.0), uniform_faces(1, 0.0, 1.0))
    opening = BoundaryCondition(DIRICHLET, lower=np.ones((1, 1)), upper_kind=NEUMANN)
    flow = ChannelProblem(
        grid, (opening, PERIODIC_AXIS, PERIODIC_AXIS), forcing=(0.0, 0.0, 0.0), dt=0.5 / cells
    )
    ends = thermal_boundary("temperature", inlet, upper_kind="heat_flux", conductivity=conductivity)
    thermal = ThermalProblem(flow, (ends, PERIODIC_AXIS, PERIODIC_AXIS), 1.0, conductivity, 0.0)
    rest = zero_velocity(flow)
    return thermal, (rest[0].replace_data(jnp.ones_like(rest[0].data)), *rest[1:])


def test_an_open_duct_carries_its_heat_out_at_first_order():
    """Plug flow from an inlet at 0 with a source ``q``: the exact steady profile, at first order in ``h``.

    ``C u T' = k T'' + q`` with ``T(0) = 0`` and ``T'(1) = 0`` gives
    ``T = (q / C u) [x - (exp(lambda (x - 1)) - exp(-lambda)) / lambda]``, ``lambda = C u / k = 5``.
    """
    from hartmax.thermal import advance_thermal, build_thermal_step, initial_thermal_state

    errors = []
    for cells in (16, 32, 64):
        thermal, plug = _plug_duct(cells)
        thermal_step = build_thermal_step(thermal, dtype=jnp.float64, hold_flow=True)
        start = initial_thermal_state(thermal, 0.0, plug)
        state, history = advance_thermal(thermal_step, start, _cells(thermal, 2.0), 20 * cells)  # to t = 10
        x = np.asarray(thermal.flow.grid.centers[0])
        exact = 2.0 * (x - (np.exp(5.0 * (x - 1.0)) - np.exp(-5.0)) / 5.0)
        errors.append(float(np.max(np.abs(np.asarray(state.temperature.data)[:, 0, 0] - exact))))
        assert float(jnp.max(jnp.abs(history.heat_balance_residual))) <= 1e-10 * 2.0
        assert abs(float(history.storage_rate[-1])) <= 1e-3 * 2.0 < float(history.advective_heat_out[-1])
    orders = np.log2(np.divide(errors[:-1], errors[1:]))
    assert np.all((orders > 0.8) & (orders < 1.2)), (errors, orders)


def test_van_leer_carries_an_open_duct_s_heat_at_second_order():
    """The same plug flow and exact profile as the first-order test, with ``advection="van_leer"`` at its Courant bound
    0.5: the steady error falls at order 1.8 to 2.3 and on 64 cells is under a tenth of upwinding's (#234, #241). The
    profile is monotone, so the limiter never clips, and at steady state the time step drops out."""
    import dataclasses

    from hartmax.thermal import (
        advance_thermal,
        build_thermal_step,
        initial_thermal_state,
        validate_thermal_inputs,
    )

    errors = {}
    for scheme in ("van_leer", "upwind"):
        errors[scheme] = []
        for cells in (16, 32, 64):
            thermal, plug = _plug_duct(cells)
            thermal = dataclasses.replace(thermal, advection=scheme)
            start = initial_thermal_state(thermal, 0.0, plug)
            validate_thermal_inputs(thermal, start, _cells(thermal, 2.0), divergence_tolerance=1e-12)
            step = build_thermal_step(thermal, dtype=jnp.float64, hold_flow=True)
            state = advance_thermal(step, start, _cells(thermal, 2.0), 20 * cells)[0]
            x = np.asarray(thermal.flow.grid.centers[0])
            exact = 2.0 * (x - (np.exp(5.0 * (x - 1.0)) - np.exp(-5.0)) / 5.0)
            errors[scheme].append(float(np.max(np.abs(np.asarray(state.temperature.data)[:, 0, 0] - exact))))
    orders = np.log2(np.divide(errors["van_leer"][:-1], errors["van_leer"][1:]))
    assert np.all((orders > 1.8) & (orders < 2.3)), (errors, orders)
    assert errors["van_leer"][-1] < 0.1 * errors["upwind"][-1], errors
    fast, plug = _plug_duct(16)
    fast = dataclasses.replace(fast, advection="van_leer", flow=dataclasses.replace(fast.flow, dt=0.6 / 16))
    start = initial_thermal_state(fast, 0.0, plug)
    with pytest.raises(ValueError, match="Courant number 0.6 exceeds advective_cfl_limit 0.5"):
        validate_thermal_inputs(fast, start, _cells(fast, 0.0), divergence_tolerance=1e-12)
    validate_thermal_inputs(
        fast, start, _cells(fast, 0.0), divergence_tolerance=1e-12, advective_cfl_limit=0.8
    )


def test_an_inflow_at_the_duct_temperature_leaves_it_unchanged():
    """No source and an inlet at the duct's own 300: nothing changes, and what flows in flows out."""
    from hartmax.thermal import advance_thermal, build_thermal_step, initial_thermal_state

    thermal, plug = _plug_duct(16, inlet=300.0)
    thermal_step = build_thermal_step(thermal, dtype=jnp.float64, hold_flow=True)
    start = initial_thermal_state(thermal, 300.0, plug)
    state, history = advance_thermal(thermal_step, start, _cells(thermal, 0.0), 40)
    assert float(jnp.max(jnp.abs(state.temperature.data - 300.0))) <= 1e-12 * 300.0
    assert float(jnp.max(jnp.abs(history.advective_heat_out))) <= 1e-12 * 300.0
    assert float(jnp.max(jnp.abs(history.heat_balance_residual))) <= 1e-10 * 300.0


def test_an_open_duct_holds_its_flow_and_takes_an_inlet_temperature():
    import dataclasses

    from hartmax.thermal import (
        build_thermal_step,
        initial_thermal_state,
        thermal_boundary,
        validate_thermal_inputs,
    )

    thermal, plug = _plug_duct(8)
    buoyant = dataclasses.replace(
        thermal, expansion_coefficient=1.0e-3, gravity=(-1.0, 0.0, 0.0)
    )  # along the open x
    for hold_flow, refusal in ((True, "buoyancy"), (False, "gravity along its open axis")):
        with pytest.raises(ValueError, match=refusal):
            build_thermal_step(buoyant, dtype=jnp.float64, hold_flow=hold_flow)
    with pytest.raises(ValueError, match="a held flow takes no force"):
        build_thermal_step(thermal, dtype=jnp.float64, hold_flow=True, force=lambda t: plug)
    for ends in (
        thermal_boundary("heat_flux", conductivity=0.2),
        thermal_boundary("temperature", 0.0, 1.0, upper_kind="heat_flux", conductivity=0.2),
    ):
        with pytest.raises(ValueError, match="inlet temperature"):
            dataclasses.replace(thermal, thermal_conditions=(ends, *thermal.thermal_conditions[1:]))
    state = initial_thermal_state(thermal, 0.0, plug)
    validate_thermal_inputs(thermal, state, _cells(thermal, 0.0), divergence_tolerance=1e-12)


# Flow returning through an outlet (review corrections, part 2): the incoming enthalpy is boundary data.


def _returning_duct(
    amplitude: float = 2.0, shape: str = "outlet", field: float = 0.0, conductance: float = 0.0
):
    """A duct open along x on [0, 2], walls at y = +-1, carrying a held discrete curl: divergence free exactly.

    ``psi = (y + 1) + amplitude s(x) sin(pi (y + 1))`` at the cell corners, with ``s = (x/2)^2`` (``"outlet"``:
    a band returns through the outlet while the net flow is 2) or ``s = sin(pi x / 2)`` (``"inside"``: it
    returns inside only). ``psi`` is constant on each wall, so no flow crosses one.
    """
    from hartmax.thermal import ThermalProblem, thermal_boundary

    x, y = uniform_faces(8, 0.0, 2.0), uniform_faces(6, -1.0, 1.0)
    ramp = (x / 2.0) ** 2 if shape == "outlet" else np.sin(np.pi * x / 2.0)
    wave = np.sin(np.pi * (y + 1.0))
    wave[[0, -1]] = 0.0  # exactly: sin(2 pi) is not zero in floating point, and no flow may cross a wall
    psi = (y + 1.0)[None, :] + amplitude * ramp[:, None] * wave[None, :]
    along = (np.diff(psi, axis=1) / np.diff(y)[None, :])[:, :, None]
    across = (-np.diff(psi, axis=0) / np.diff(x)[:, None])[:, :, None]
    grid = Grid(x, y, uniform_faces(1, 0.0, 1.0))
    opening = BoundaryCondition(DIRICHLET, lower=along[0], upper_kind=NEUMANN)
    rest = zero_velocity(ChannelProblem(grid, (opening, WALL, PERIODIC_AXIS)))
    velocity = (rest[0].replace_data(jnp.asarray(along)), rest[1].replace_data(jnp.asarray(across)), rest[2])
    from hartmax.ops import outgoing_rate

    dt = 0.5 / float(jnp.max(outgoing_rate(velocity)))
    flow = ChannelProblem(
        grid,
        (opening, WALL, PERIODIC_AXIS),
        magnetic_field=(0.0, 0.0, field),
        wall_conductance=(0.0, conductance, 0.0),
        dt=dt,
    )
    walls = (
        thermal_boundary("temperature", 300.0, upper_kind="heat_flux", conductivity=0.05),
        thermal_boundary("heat_flux", conductivity=0.05),
        PERIODIC_AXIS,
    )
    thermal = ThermalProblem(flow, walls, 1.0, 0.05, 0.0, outlet_backflow="reservoir_flux")
    return thermal, velocity


def test_the_outlet_face_brings_in_the_reservoir_temperature_where_the_flow_returns():
    """Two outlet faces, areas 2 and 3, velocities 1 and -0.25, cells at 310 and 330, reservoir at 290 and 280, C = 5.

    Rates 2 out and 0.75 back; 3100 leaves with the cell's temperature, 1050 comes in with the reservoir's, 2050 net.
    The second cell's 330 takes no part.
    """
    import dataclasses

    from hartmax.grid import CENTER, Field
    from hartmax.thermal import (
        ThermalProblem,
        _carried_out,
        _outlet_exchange,
        _upwind_fluxes,
        thermal_boundary,
    )

    grid = Grid(uniform_faces(1, 0.0, 1.0), np.array([0.0, 2.0, 5.0]), uniform_faces(1, 0.0, 1.0))
    opening = BoundaryCondition(DIRICHLET, lower=np.zeros((2, 1)), upper_kind=NEUMANN)
    flow = ChannelProblem(grid, (opening, WALL, PERIODIC_AXIS))
    walls = (
        thermal_boundary("temperature", 300.0, upper_kind="heat_flux", conductivity=1.0),
        thermal_boundary("heat_flux", conductivity=1.0),
        PERIODIC_AXIS,
    )
    thermal = ThermalProblem(flow, walls, 5.0, 1.0, 0.0, outlet_backflow="reservoir_flux")
    rest = zero_velocity(flow)
    velocity = (rest[0].replace_data(rest[0].data.at[1, :, 0].set(jnp.array([1.0, -0.25]))), *rest[1:])
    temperature = Field(jnp.array([[[310.0], [330.0]]]), (CENTER,) * 3, grid)
    reservoir = jnp.array([[290.0], [280.0]])
    fluxes = _upwind_fluxes(temperature, velocity, thermal, reservoir)
    back, out, brought, valid = _outlet_exchange(velocity, reservoir, thermal, jnp.float64)
    assert (float(back), float(out), float(brought), bool(valid)) == (0.75, 2.0, 1050.0, True)
    assert float(_carried_out(fluxes, thermal)) == pytest.approx(2050.0, rel=1e-14)
    assert float(5.0 * 2.0 * fluxes[0].data[1, 0, 0]) == pytest.approx(3100.0, rel=1e-14)
    unchecked = dataclasses.replace(thermal, outlet_backflow="error")
    assert not bool(_outlet_exchange(velocity, None, unchecked, jnp.float64)[3])


@pytest.mark.parametrize("scheme", ["upwind", "van_leer"])
@pytest.mark.parametrize("case", ["uniform", "reservoir", "joule"])
def test_a_returning_outlet_balances_its_heat_and_stays_bounded(case, scheme):
    """Positive net flow with a band returning through the outlet: each ledger closes to max(1e-10 P, 64 eps C V T/dt).

    ``uniform``: inlet, reservoir and duct at 300 stay at 300. ``reservoir``: a 280 reservoir cools the duct from the
    outlet, within [280, 300]. ``joule``: a field and thin conducting walls add Joule heat, and the ledger still closes.
    Each holds with either scheme, at Courant 0.5.
    """
    import dataclasses

    from hartmax.thermal import advance_thermal, build_thermal_step, initial_thermal_state

    thermal, velocity = _returning_duct(**(dict(field=3.0, conductance=0.05) if case == "joule" else {}))
    thermal = dataclasses.replace(thermal, advection=scheme)
    reservoir = 300.0 if case == "uniform" else 280.0
    thermal_step = build_thermal_step(thermal, dtype=jnp.float64, hold_flow=True)
    start = initial_thermal_state(thermal, 300.0, velocity)
    state, history = advance_thermal(
        thermal_step, start, _cells(thermal, 0.0), 30, backflow_temperature=reservoir
    )
    terms = (
        history.storage_rate,
        history.conductive_heat_out,
        history.advective_heat_out,
        history.joule_power,
    )
    power = jnp.max(jnp.stack([jnp.abs(term) for term in terms]), axis=0)
    floor = 64 * np.finfo(float).eps * thermal.heat_capacity * 4.0 * 300.0 / thermal.flow.dt  # volume 4
    assert bool(jnp.all(jnp.abs(history.heat_balance_residual) <= jnp.maximum(1e-10 * power, floor)))
    assert float(history.outlet_backflow_rate[0]) > 0.0
    if case == "uniform":
        assert float(jnp.max(jnp.abs(state.temperature.data - 300.0))) <= 1e-12 * 300.0
    elif case == "reservoir":
        assert 280.0 - 1e-12 <= float(jnp.min(state.temperature.data)) < 300.0
        assert float(jnp.max(state.temperature.data)) <= 300.0 + 1e-12
        assert float(history.outlet_backflow_enthalpy_in[-1]) == pytest.approx(
            thermal.heat_capacity * float(history.outlet_backflow_rate[-1]) * 280.0, rel=1e-14
        )
    else:
        assert float(history.joule_power[-1]) > 0.0  # and the reservoir reaches no electric quantity
        other = advance_thermal(thermal_step, start, _cells(thermal, 0.0), 30, backflow_temperature=300.0)[1]
        assert np.array_equal(history.charge_residual, other.charge_residual)
        assert np.array_equal(history.joule_power, other.joule_power)


def test_the_outlet_condition_is_the_total_flux_one_and_converges_at_first_order():
    """``T = 1 + x^2`` against flow entering at the outlet: the Danckwerts datum converges; T(1) fed as the datum does not.

    With ``u = -1`` the outlet face is incoming, and ``C u T_res = C u T - k dT/dn`` there gives
    ``T_res = T(1) + k T'(1) / C = 2.4``; the source is ``q = C u T' - k T''``. The inlet stays at ``T(0) = 1``.
    Feeding the boundary value ``T(1) = 2`` as the datum solves a different problem: its error stays at least five
    times larger.
    """
    from hartmax.thermal import (
        ThermalProblem,
        advance_thermal,
        build_thermal_step,
        initial_thermal_state,
        thermal_boundary,
    )

    errors = {2.4: [], 2.0: []}
    for cells in (16, 32, 64):
        grid = Grid(uniform_faces(cells, 0.0, 1.0), uniform_faces(1, 0.0, 1.0), uniform_faces(1, 0.0, 1.0))
        opening = BoundaryCondition(DIRICHLET, lower=-np.ones((1, 1)), upper_kind=NEUMANN)
        flow = ChannelProblem(grid, (opening, PERIODIC_AXIS, PERIODIC_AXIS), dt=0.5 / cells)
        ends = thermal_boundary("temperature", 1.0, upper_kind="heat_flux", conductivity=0.2)
        thermal = ThermalProblem(
            flow, (ends, PERIODIC_AXIS, PERIODIC_AXIS), 1.0, 0.2, 0.0, outlet_backflow="reservoir_flux"
        )
        rest = zero_velocity(flow)
        reversed_flow = (rest[0].replace_data(-jnp.ones_like(rest[0].data)), *rest[1:])
        x = np.asarray(grid.centers[0])
        source = _cells(thermal, (-2.0 * x - 0.4)[:, None, None])
        thermal_step = build_thermal_step(thermal, dtype=jnp.float64, hold_flow=True)
        for datum, found in errors.items():
            start = initial_thermal_state(thermal, 1.0, reversed_flow)
            state, _ = advance_thermal(thermal_step, start, source, 20 * cells, backflow_temperature=datum)
            found.append(float(np.max(np.abs(np.asarray(state.temperature.data)[:, 0, 0] - (1.0 + x**2)))))
    orders = np.log2(np.divide(errors[2.4][:-1], errors[2.4][1:]))
    assert np.all((orders > 0.8) & (orders < 1.2)), (errors, orders)
    assert errors[2.0][-1] >= 5.0 * errors[2.4][-1], errors


def test_an_outlet_needs_its_returning_temperature_and_refuses_an_unknown_one():
    import dataclasses

    from hartmax.thermal import build_thermal_step, initial_thermal_state, validate_thermal_inputs

    thermal, velocity = _returning_duct()
    state, heat = initial_thermal_state(thermal, 300.0, velocity), _cells(thermal, 0.0)
    validate_thermal_inputs(thermal, state, heat, divergence_tolerance=1e-10, backflow_temperature=280.0)
    validate_thermal_inputs(
        thermal, state, heat, divergence_tolerance=1e-10, backflow_temperature=np.full((6, 1), 280.0)
    )
    unchecked = dataclasses.replace(thermal, outlet_backflow="error")
    for problem, datum in (
        (thermal, None),
        (thermal, np.full((1, 6), 280.0)),
        (thermal, np.inf),
        (thermal, 280.0 + 1.0j),
        (thermal, np.full((6, 1), 280.0 + 1.0j)),
        (unchecked, None),  # positive net flow, but a band returns through the outlet
        (unchecked, 280.0),
    ):
        with pytest.raises(ValueError):
            validate_thermal_inputs(
                problem, state, heat, divergence_tolerance=1e-10, backflow_temperature=datum
            )
    inside, recirculating = _returning_duct(shape="inside")
    validate_thermal_inputs(  # recirculation that never reaches the outlet is the flow's own business
        dataclasses.replace(inside, outlet_backflow="error"),
        initial_thermal_state(inside, 300.0, recirculating),
        _cells(inside, 0.0),
        divergence_tolerance=1e-10,
    )
    thermal_step = build_thermal_step(thermal, dtype=jnp.float64, hold_flow=True)
    with pytest.raises(ValueError, match="needs backflow_temperature"):
        thermal_step(state, heat)
    plug, _ = _plug_duct(4)
    for change in (
        dict(outlet_backflow="reservoir"),
        dict(advection="off", outlet_backflow="reservoir_flux"),
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(plug, **change)
    with pytest.raises(ValueError, match="inflow-outflow"):
        dataclasses.replace(_heated(_uniform_duct(4)), outlet_backflow="reservoir_flux")


# Host checks and compiled contracts (review corrections, part 3).


def test_a_run_past_its_courant_limit_is_refused_before_it_starts():
    """``dt max(sum_f max(u_f . n_f, 0) A_f / V)``, the transport's own rate: refused above the limit, 0.8 by default.

    A held plug flow at Courant 0.5 passes and fails a 0.4 limit; at Courant 2 it is refused unless the heat only
    conducts. A closed duct's evolving flow is checked at its start: 300 across one unit cell at ``dt = 2e-3`` is 0.6.
    """
    import contextlib
    import dataclasses

    from hartmax.thermal import initial_thermal_state, validate_thermal_inputs

    thermal, plug = _plug_duct(8)
    state, heat = initial_thermal_state(thermal, 0.0, plug), _cells(thermal, 0.0)
    validate_thermal_inputs(thermal, state, heat, divergence_tolerance=1e-12, advective_cfl_limit=0.5)
    with pytest.raises(ValueError, match="Courant number 0.5 exceeds"):
        validate_thermal_inputs(thermal, state, heat, divergence_tolerance=1e-12, advective_cfl_limit=0.4)
    for limit in (0.0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="advective_cfl_limit"):
            validate_thermal_inputs(
                thermal, state, heat, divergence_tolerance=1e-12, advective_cfl_limit=limit
            )
    fast = dataclasses.replace(thermal, flow=dataclasses.replace(thermal.flow, dt=2.0 / 8))
    with pytest.raises(ValueError, match="Courant number 2 exceeds"):
        validate_thermal_inputs(fast, state, heat, divergence_tolerance=1e-12)
    validate_thermal_inputs(
        dataclasses.replace(fast, advection="off"), state, heat, divergence_tolerance=1e-12
    )
    closed = _heated(_uniform_duct(6))
    rest = initial_thermal_state(closed, 300.0)
    for speed in (300.0, 500.0):
        along = rest.velocity[0].replace_data(jnp.full_like(rest.velocity[0].data, speed))
        moving = rest._replace(velocity=(along, *rest.velocity[1:]))
        refused = pytest.raises(ValueError, match="Courant number 1 exceeds")
        with refused if speed > 400.0 else contextlib.nullcontext():
            validate_thermal_inputs(closed, moving, _cells(closed, 0.0), divergence_tolerance=1e-12)
    plug_reservoir = dataclasses.replace(thermal, outlet_backflow="reservoir_flux")
    with pytest.raises(ValueError, match="needs backflow_temperature"):  # even with no face returning
        validate_thermal_inputs(plug_reservoir, state, heat, divergence_tolerance=1e-12)


def _primitives(jaxpr) -> set[str]:
    """Every primitive of a jaxpr and of the jaxprs inside it."""
    from jax.extend.core import ClosedJaxpr, Jaxpr

    names = set()
    for equation in jaxpr.eqns:
        names.add(equation.primitive.name)
        for value in equation.params.values():
            for inner in value if isinstance(value, (tuple, list)) else (value,):
                if isinstance(inner, ClosedJaxpr):
                    names |= _primitives(inner.jaxpr)
                elif isinstance(inner, Jaxpr):
                    names |= _primitives(inner)
    return names


def test_a_reservoir_run_compiles_whole_and_takes_new_values_without_retracing():
    """The reservoir is a numerical input like the heat source: one trace for new values, a loop-invariant scan input.

    The jitted step and scan match the eager steps to 1e-12 relative, keep the state's leaves, grids and offsets, stack
    only scalars, and hold no host callback; the scan's text grows by under 1% from 4 to 128 steps.
    """
    from hartmax.thermal import advance_thermal, build_thermal_step, initial_thermal_state

    thermal, velocity = _returning_duct()
    thermal_step = build_thermal_step(thermal, dtype=jnp.float64, hold_flow=True)
    state, heat = initial_thermal_state(thermal, 300.0, velocity), _cells(thermal, 1.0)
    eager, tree = state, jax.tree_util.tree_structure(state)
    for _ in range(4):
        eager, record = thermal_step(eager, heat, backflow_temperature=280.0)
    first = thermal_step(state, heat, backflow_temperature=280.0)
    one = jax.jit(thermal_step)(state, heat, backflow_temperature=jnp.asarray(280.0))
    assert jax.tree_util.tree_structure(one[0]) == tree
    for jitted, plain in zip(jax.tree_util.tree_leaves(one), jax.tree_util.tree_leaves(first)):
        jitted, plain = (jnp.asarray(leaf, jnp.float64) for leaf in (jitted, plain))  # two are flags
        assert jitted.shape == plain.shape
        assert float(jnp.max(jnp.abs(jitted - plain))) <= 1e-12 * max(1.0, float(jnp.max(jnp.abs(plain))))
    traces = []

    def run(start, source, reservoir):
        traces.append(1)
        return advance_thermal(thermal_step, start, source, 4, backflow_temperature=reservoir)

    compiled = jax.jit(run)
    final, history = compiled(state, heat, jnp.asarray(280.0))
    warmer = compiled(state, heat, jnp.asarray(290.0))[0]
    assert len(traces) == 1 and float(jnp.min(warmer.temperature.data - final.temperature.data)) >= -1e-10
    assert not np.allclose(warmer.temperature.data, final.temperature.data)
    profile = compiled(state, heat, jnp.full((6, 1), 280.0))[0]  # a new shape is a new trace, the same run
    assert len(traces) == 2 and np.array_equal(profile.temperature.data, final.temperature.data)
    assert jax.tree_util.tree_structure(final) == tree and all(np.shape(value) == (4,) for value in history)
    for scanned, stepped in zip(jax.tree_util.tree_leaves(final), jax.tree_util.tree_leaves(eager)):
        assert scanned.dtype == stepped.dtype == jnp.float64 and scanned.shape == stepped.shape
        assert float(jnp.max(jnp.abs(scanned - stepped))) <= 1e-12 * float(jnp.max(jnp.abs(stepped)))

    def traced(steps):
        return jax.make_jaxpr(
            lambda start, reservoir: advance_thermal(
                thermal_step, start, heat, steps, backflow_temperature=reservoir
            )
        )(state, jnp.asarray(280.0))

    short, long = traced(4), traced(128)
    assert abs(len(str(long)) - len(str(short))) < 0.01 * len(str(short))
    scans = [
        next(equation for equation in program.eqns if equation.primitive.name == "scan")
        for program in (short, long)
    ]
    scan = scans[1]
    # Every input of the scan is the same at 4 and 128 steps, so none is stacked by step, and the reservoir is a const.
    assert [var.aval.shape for var in scans[0].invars] == [var.aval.shape for var in scan.invars]
    assert long.jaxpr.invars[-1] in scan.invars  # read by shape and identity: JAX 0.11 dropped num_carry
    stacked = [var.aval.shape for var in scan.outvars if var.aval.shape[:1] == (128,)]
    assert stacked and all(shape == (128,) for shape in stacked)
    assert not any("callback" in name for name in _primitives(long.jaxpr))


@pytest.mark.parametrize("scheme", ["upwind", "van_leer"])
def test_the_reservoir_derivative_lives_on_the_returning_faces_only(scheme):
    """``d(u T_face)/d T_res`` is ``u`` on a returning face and zero on a leaving one, exactly, the outlet face being
    first order with either scheme; a run's derivative in a reservoir amplitude, checkpointed or not, matches
    central differences. With upwinding the run is affine in the reservoir, so the differences are exact to
    rounding at every size, to 1e-8. Van Leer's face value is not affine in the temperature, so the differences
    converge to it, to 1e-7 at the smallest size.

    The held flow does not depend on the reservoir, so no face changes sign under the perturbation. Across a face
    whose velocity changes sign, either scheme is only piecewise differentiable, and so is the limited face value
    where a slope vanishes or the value is held between its cells; nothing is smoothed to hide it.
    """
    import dataclasses

    from hartmax.thermal import _upwind_fluxes, advance_thermal, build_thermal_step, initial_thermal_state

    thermal, velocity = _returning_duct()
    thermal = dataclasses.replace(thermal, advection=scheme)
    state = initial_thermal_state(thermal, 300.0 + 2.0 * _pattern(thermal, 22), velocity)

    def outlet(reservoir):
        return _upwind_fluxes(state.temperature, velocity, thermal, reservoir)[0].data[-1]

    jacobian = np.asarray(jax.jacfwd(outlet)(jnp.full((6, 1), 280.0))).reshape(6, 6)
    normal = np.asarray(velocity[0].data[-1, :, 0])
    assert np.any(normal < 0.0) and np.any(normal > 0.0)
    assert np.array_equal(jacobian, np.diag(np.where(normal < 0.0, normal, 0.0)))
    thermal_step = build_thermal_step(thermal, dtype=jnp.float64, hold_flow=True)
    profile = jnp.asarray(np.linspace(-1.0, 1.0, 6)[:, None])

    def objective(amplitude, checkpoint=True):
        reservoir = 280.0 + amplitude * (1.0 + profile)
        final, _ = advance_thermal(
            thermal_step,
            state,
            _cells(thermal, 0.0),
            6,
            checkpoint=checkpoint,
            backflow_temperature=reservoir,
        )
        return jnp.mean(final.temperature.data)

    saved, plain = (jax.value_and_grad(lambda a, c=c: objective(a, c))(0.5) for c in (True, False))
    assert float(saved[0]) == pytest.approx(float(plain[0]), rel=1e-13)
    assert float(saved[1]) == pytest.approx(float(plain[1]), rel=1e-12)
    compiled = jax.jit(objective)
    gradient = float(jax.jit(jax.grad(objective))(0.5))
    sizes = (1.0e-1, 1.0e-2, 1.0e-3) if scheme == "upwind" else (1.0e-2, 1.0e-3, 1.0e-4)
    errors = [
        abs(gradient - float(compiled(0.5 + size) - compiled(0.5 - size)) / (2.0 * size)) / abs(gradient)
        for size in sizes
    ]
    assert gradient > 0.0, gradient  # a warmer reservoir warms the duct
    assert max(errors) < 1e-8 if scheme == "upwind" else errors[-1] < 1e-7, errors


# Review corrections, part 4: conductivity, electrical walls and preparation.


def test_a_heat_flux_wall_keeps_its_flux_only_when_rebuilt_with_a_new_conductivity():
    """A heat-flux condition stores ``q / k``: rebuilt at each ``k`` it lets out 2 and 5 over area 2, 14, both times;
    kept from ``k = 0.5`` under ``k = 2`` it lets out four times as much (#232)."""
    import dataclasses

    from hartmax.thermal import build_thermal_step, initial_thermal_state, thermal_boundary

    flow, insulated = _uniform_duct(8, hartmann=0.0), thermal_boundary("heat_flux", conductivity=0.5)
    outs = []
    for k, built_with in ((0.5, 0.5), (2.0, 2.0), (2.0, 0.5)):
        walls = (PERIODIC_AXIS, thermal_boundary("heat_flux", 2.0, 5.0, conductivity=built_with), insulated)
        thermal = dataclasses.replace(_heated(flow, walls), thermal_conductivity=k)
        record = build_thermal_step(thermal, dtype=jnp.float64)(
            initial_thermal_state(thermal, 300.0), _cells(thermal, 0.0)
        )[1]
        outs.append(float(record.conductive_heat_out))
        assert float(record.storage_rate) == pytest.approx(-outs[-1], rel=1e-8)  # the temperature loses it
    assert outs == pytest.approx([14.0, 14.0, 56.0], rel=1e-12)


def test_resolved_electrical_walls_leave_the_temperature_on_the_fluid_cells():
    """``wall_layers`` widen only the electric solve (#235). At rest, with 3 in through y = -1 and an uneven start,
    the layered and plain ducts conduct identically, bit for bit, and let in 6 through their fluid wall; flowing, the
    step deposits the fluid's budget Joule power to 1e-11 while the walls dissipate their own."""
    import dataclasses

    from hartmax.core3d import project, velocity_offset
    from hartmax.grid import Field
    from hartmax.thermal import ThermalProblem, build_thermal_step, initial_thermal_state, thermal_boundary

    layered = _layered_duct()
    insulated, heated = (thermal_boundary("heat_flux", q, 0.0, conductivity=1.0) for q in (0.0, -3.0))
    start = 1.0 + 0.1 * np.random.default_rng(29).standard_normal(layered.grid.shape)
    runs = []
    for problem in (layered, dataclasses.replace(layered, wall_layers=(None, None, None))):
        thermal = ThermalProblem(problem, (PERIODIC_AXIS, heated, insulated), 1.0, 1.0, 0.0)
        thermal_step = build_thermal_step(thermal, dtype=jnp.float64, hold_flow=True)
        runs.append(thermal_step(initial_thermal_state(thermal, start), _cells(thermal, 0.0)))
    (layers, with_layers), (plain, without) = runs
    assert layers.temperature.shape == (1, 12, 12) and np.array_equal(
        layers.temperature.data, plain.temperature.data
    )
    assert (
        float(with_layers.conductive_heat_out)
        == float(without.conductive_heat_out)
        == pytest.approx(-6.0, rel=1e-12)
    )
    keys = jax.random.split(jax.random.PRNGKey(5), 3)
    noise = tuple(
        Field(
            jax.random.normal(keys[a], layered.grid.offset_shape(velocity_offset(a))),
            velocity_offset(a),
            layered.grid,
        )
        for a in range(3)
    )
    velocity, thermal = project(noise, layered)[0], _thermal_of(layered)
    record = build_thermal_step(thermal, dtype=jnp.float64, hold_flow=True)(
        initial_thermal_state(thermal, 1.0, velocity), _cells(thermal, 0.0)
    )[1]
    budget = energy_budget(velocity, layered)
    assert float(budget.wall) > 0.0
    assert abs(float(record.joule_power) - float(budget.joule)) <= 1e-11 * float(budget.joule)


def test_a_held_flow_prepares_no_viscous_inverse(monkeypatch):
    from hartmax.thermal import build_thermal_step

    built, prepare = [], ChannelProblem.viscous_factorizations
    monkeypatch.setattr(
        ChannelProblem, "viscous_factorizations", lambda self: built.append(1) or prepare(self)
    )
    closed = _heated(_uniform_duct(6))
    for thermal in (_plug_duct(8)[0], closed):
        build_thermal_step(thermal, dtype=jnp.float64, hold_flow=True)
    assert not built
    build_thermal_step(closed, dtype=jnp.float64)
    assert built == [1]


def test_every_outlet_diagnostic_counts_in_finite_and_conduction_alone_needs_no_reservoir():
    """A NaN reservoir while every face leaves keeps the temperature finite but not ``outlet_backflow_enthalpy_in``,
    so ``finite`` is false; a returning band in a duct that only conducts carries no heat and is accepted."""
    import dataclasses

    from hartmax.thermal import build_thermal_step, initial_thermal_state, validate_thermal_inputs

    thermal, plug = _plug_duct(8)
    reservoir = dataclasses.replace(thermal, outlet_backflow="reservoir_flux")
    state = initial_thermal_state(reservoir, 0.0, plug)
    new, record = build_thermal_step(reservoir, dtype=jnp.float64, hold_flow=True)(
        state, _cells(reservoir, 1.0), backflow_temperature=np.nan
    )
    assert bool(jnp.all(jnp.isfinite(new.temperature.data))) and not bool(record.finite)
    returning, velocity = _returning_duct()
    conducting = dataclasses.replace(returning, outlet_backflow="error", advection="off")
    start, heat = initial_thermal_state(conducting, 300.0, velocity), _cells(conducting, 0.0)
    validate_thermal_inputs(conducting, start, heat, divergence_tolerance=1e-10)
    record = build_thermal_step(conducting, dtype=jnp.float64, hold_flow=True)(start, heat)[1]
    assert bool(record.backflow_boundary_valid) and float(record.outlet_backflow_rate) > 0.0


def test_the_buoyancy_courant_number_is_the_step_over_the_buoyancy_time():
    """A temperature falling 1 per unit height under beta 1e-2 and g 1 has ``sqrt(beta g |dT/dz|) = 0.1``: at
    ``dt = 2e-3`` the step reports 2e-4 to 1e-12, zero without buoyancy, and an opt-in limit refuses a start
    above it (#237, #246)."""
    import dataclasses

    from hartmax.thermal import build_thermal_step, initial_thermal_state, validate_thermal_inputs

    thermal = _buoyant_duct()  # walls at 301 below and 299 above, z in [-1, 1]
    z = np.asarray(thermal.flow.grid.centers[2])
    start, heat = initial_thermal_state(thermal, (300.0 - z)[None, None, :]), _cells(thermal, 0.0)
    record = build_thermal_step(thermal, dtype=jnp.float64)(start, heat)[1]
    assert float(record.buoyancy_courant) == pytest.approx(2.0e-4, rel=1e-12)
    passive = dataclasses.replace(thermal, expansion_coefficient=0.0)
    assert float(build_thermal_step(passive, dtype=jnp.float64)(start, heat)[1].buoyancy_courant) == 0.0
    validate_thermal_inputs(thermal, start, heat, divergence_tolerance=1e-12, buoyancy_courant_limit=1e-3)
    for limit in (1e-4, -1.0):
        with pytest.raises(ValueError, match="buoyancy_courant_limit"):
            validate_thermal_inputs(
                thermal, start, heat, divergence_tolerance=1e-12, buoyancy_courant_limit=limit
            )


# Solid walls in the thermal step (plan step 5.4b, ADR 0009 D36).


def _walled_duct(material=(0.18, 2.3), cells: int = 6, axial: int = 8, inlet: float = 0.0, **settings):
    """A held plug flow along x on [0, 1] through [-1, 1]^2, in walls 0.1 thick on four sides, heated at 3 through
    the outer bottom for 0.25 < x < 0.75, entering at ``inlet``; the walls' ``k`` and ``rho c_p`` are about the
    benchmark's steel over its PbLi. ``settings`` go to the thermal problem, ``walls`` among them."""
    from hartmax.core3d import SolidWall
    from hartmax.thermal import ThermalProblem, thermal_boundary

    fluid = Grid(
        uniform_faces(axial, 0.0, 1.0), uniform_faces(cells, -1.0, 1.0), uniform_faces(cells, -1.0, 1.0)
    )
    opening = BoundaryCondition(DIRICHLET, lower=np.ones((cells, cells)), upper_kind=NEUMANN)
    flow = ChannelProblem(fluid, (opening, WALL, WALL), forcing=(0.0, 0.0, 0.0), dt=0.5 / axial)
    wall = SolidWall(0.1, 2, *material)
    walls = settings.pop("walls", ((None, None), (wall, wall), (wall, wall)))
    across = cells + sum(end.cells for end in walls[1] if end is not None)
    patch = np.abs(np.asarray(fluid.centers[0]) - 0.5) < 0.25
    heated = np.where(patch, -3.0, 0.0)[:, None] * np.ones(across)  # into the wall, over its outer width
    conditions = (
        thermal_boundary("temperature", inlet, upper_kind="heat_flux", conductivity=0.2),
        thermal_boundary("heat_flux", conductivity=material[0]),
        thermal_boundary("heat_flux", heated, 0.0, conductivity=material[0]),
    )
    thermal = ThermalProblem(flow, conditions, 1.0, 0.2, inlet, joule_heating=False, walls=walls, **settings)
    rest = zero_velocity(flow)
    return thermal, (rest[0].replace_data(jnp.ones_like(rest[0].data)), *rest[1:])


def test_the_walled_duct_snippet_runs_as_written():
    """The walled-duct snippet of docs/physics/thermal/walls.md: its PCG iterations and its ledger."""
    from pathlib import Path

    page = (Path(__file__).resolve().parents[1] / "docs/physics/thermal/walls.md").read_text()
    code = page.split("as the ledger test runs it:", 1)[1].split("```python\n", 1)[1].split("```", 1)[0]
    namespace = {"__name__": "walled_duct"}
    exec(compile(code, "walls.md", "exec"), namespace)
    history = namespace["history"]
    assert int(history.conduction_iterations.max()) <= 20
    assert float(np.max(np.abs(history.heat_balance_residual))) < 1e-6


def test_solid_walls_close_the_ledger_of_fluid_and_walls():
    """The walled duct, in kelvin, to its steady state: every step's ledger over the fluid and the walls closes to
    PCG's tolerance, relative to the change, and the sensible heat grows by the storage the cells' own ``rho c_p``
    weigh. The hottest cell is in the heated bottom wall."""
    from hartmax.thermal import advance_thermal, build_thermal_step, initial_thermal_state

    thermal, plug = _walled_duct(inlet=300.0)
    thermal_step = build_thermal_step(thermal, dtype=jnp.float64, hold_flow=True)
    start = initial_thermal_state(thermal, 300.0, plug)
    state, history = advance_thermal(thermal_step, start, _cells(thermal, 0.0), 400)
    terms = (history.storage_rate, history.conductive_heat_out, history.advective_heat_out)
    assert np.all(np.abs(np.asarray(history.heat_balance_residual)) <= 1e-10 * np.max(np.abs(terms), axis=0))
    assert float(jnp.max(history.heat_solve_residual)) <= 1e-8 and bool(jnp.all(history.finite))
    assert (
        1 <= int(jnp.min(history.conduction_iterations)) <= int(jnp.max(history.conduction_iterations)) <= 20
    )
    gained, dt = np.diff(np.asarray(history.sensible_energy)), float(thermal.flow.dt)
    assert gained == pytest.approx(dt * np.asarray(history.storage_rate)[1:], rel=1e-9, abs=1e-12)
    heat_in = 3.0 * 0.5 * 2.2  # the patch: half the length, the wall's full outer width
    assert abs(float(history.storage_rate[-1])) <= 1e-4 * heat_in
    # The rest of the heat is conducted back to the inlet.
    assert 0.5 * heat_in < float(history.advective_heat_out[-1]) < heat_in
    hottest = np.unravel_index(np.argmax(np.asarray(state.temperature.data)), thermal.thermal_grid.shape)
    assert hottest[2] < 2


def test_the_fluid_and_its_walls_exchange_one_interface_flux():
    """Fluid and solid energy, region by region, over one walled step at rest. Each region stores what its
    conductive face fluxes bring in, to PCG's tolerance. The fluid's inflow is the interface flux its walls hand it
    plus what crosses its own ends; the walls' is the heated face's less that same interface flux, equal and
    opposite. In the sum the interface cancels, and the duct stores what crosses its outer boundary."""
    from hartmax.core3d import conjugate_grid
    from hartmax.thermal import build_thermal_step, initial_thermal_state

    thermal, _ = _walled_duct()
    grid, dt, conduction = thermal.thermal_grid, float(thermal.flow.dt), thermal.conduction()
    start = initial_thermal_state(thermal, 0.0, zero_velocity(thermal.flow))
    after, _ = build_thermal_step(thermal, dtype=jnp.float64, hold_flow=True)(start, _cells(thermal, 0.0))
    heated, volumes = np.asarray(after.temperature.data), grid.cell_volumes()
    stored = np.asarray(conduction.shift) * heated / dt * volumes
    fluxes = conduction.face_fluxes(jnp.asarray(heated), thermal.thermal_conditions)
    inflow = np.asarray(divergence(fluxes).data) * volumes
    fluid = np.zeros(grid.shape, dtype=bool)
    fluid[conjugate_grid(thermal.flow.grid, thermal.walls).fluid] = True
    interface, boundary = 0.0, {True: 0.0, False: 0.0}
    for axis, flux in enumerate(fluxes):
        area = np.asarray(flux.data) * grid.face_areas(axis)
        if axis == 2:  # the outer bottom face, heated over the patch
            patch = -np.sum(np.moveaxis(area, axis, 0)[0])
        lower, upper = (np.moveaxis(fluid, axis, 0)[index] for index in (slice(None, -1), slice(1, None)))
        inner = np.moveaxis(area, axis, 0)[1:-1]
        interface += np.sum(np.where(upper & ~lower, -inner, 0.0)) + np.sum(
            np.where(lower & ~upper, inner, 0.0)
        )
        for side, sign in ((0, -1.0), (-1, 1.0)):
            ends, cells = np.moveaxis(area, axis, 0)[side], np.moveaxis(fluid, axis, 0)[side]
            for region in (True, False):
                boundary[region] += sign * np.sum(np.where(cells == region, ends, 0.0))
    for region, exchanged in ((True, interface), (False, -interface)):
        assert np.sum(stored[fluid == region]) == pytest.approx(np.sum(inflow[fluid == region]), rel=1e-9)
        assert np.sum(inflow[fluid == region]) == pytest.approx(exchanged + boundary[region], rel=1e-12)
    assert interface > 0.0 and patch == pytest.approx(3.0 * 0.5 * 2.2, rel=1e-12)
    assert np.sum(stored) == pytest.approx(boundary[True] + boundary[False], rel=1e-9)


def test_the_walled_step_is_first_order_in_time():
    """The conjugate step is backward Euler in conduction and explicit in transport. From 0, the walled duct's
    temperature at t = 0.25 against a run at a 64th of the coarsest step falls at first order as the step halves."""
    import dataclasses

    from hartmax.thermal import advance_thermal, build_thermal_step, initial_thermal_state

    thermal, plug = _walled_duct()

    def run(steps):
        problem = dataclasses.replace(thermal, flow=dataclasses.replace(thermal.flow, dt=0.25 / steps))
        thermal_step = build_thermal_step(problem, dtype=jnp.float64, hold_flow=True)
        start = initial_thermal_state(problem, 0.0, plug)
        state, _ = advance_thermal(thermal_step, start, _cells(problem, 0.0), steps)
        return np.asarray(state.temperature.data)

    reference = run(256)
    errors = [np.max(np.abs(run(steps) - reference)) for steps in (4, 8, 16)]
    orders = np.log2(np.divide(errors[:-1], errors[1:]))
    assert np.all((0.9 < orders) & (orders < 1.2)), (errors, orders)


@pytest.mark.parametrize("advection", ["upwind", "van_leer"])
def test_walls_of_the_fluids_own_material_reproduce_the_step_without_walls(advection):
    """Walls of the fluid's ``k`` and ``rho c_p``, of 1 and 3 cells on axis 1 and 2 on axis 2, make one medium at
    rest around the plug: the walled step, PCG on the extended grid, gives the separable step's temperatures and
    ledger on that grid, its plug placed there by hand."""
    import dataclasses

    from hartmax.core3d import SolidWall
    from hartmax.thermal import advance_thermal, build_thermal_step, initial_thermal_state

    ends = (SolidWall(0.1, 1, 0.2, 1.0), SolidWall(0.2, 3, 0.2, 1.0), SolidWall(0.1, 2, 0.2, 1.0))
    walls = ((None, None), ends[:2], (ends[2], ends[2]))
    walled, plug = _walled_duct(material=(0.2, 1.0), walls=walls, advection=advection)
    grid = walled.thermal_grid
    inlet = np.zeros(grid.shape[1:])
    inlet[1:7, 2:8] = 1.0
    flow = dataclasses.replace(
        walled.flow,
        grid=grid,
        conditions=(BoundaryCondition(DIRICHLET, lower=inlet, upper_kind=NEUMANN), WALL, WALL),
    )
    plain = dataclasses.replace(walled, flow=flow, walls=None)
    rest = zero_velocity(flow)
    padded = (rest[0].replace_data(jnp.broadcast_to(jnp.asarray(inlet), rest[0].shape)), *rest[1:])
    runs = []
    for thermal, velocity in ((walled, plug), (plain, padded)):
        thermal_step = build_thermal_step(thermal, dtype=jnp.float64, hold_flow=True)
        start = initial_thermal_state(thermal, 0.0, velocity)
        runs.append(advance_thermal(thermal_step, start, _cells(thermal, 0.5), 40))
    (state, history), (expected, reference) = runs
    assert np.asarray(state.temperature.data) == pytest.approx(
        np.asarray(expected.temperature.data), abs=1e-10
    )
    for name in ("sensible_energy", "storage_rate", "conductive_heat_out", "advective_heat_out"):
        assert np.asarray(getattr(history, name)) == pytest.approx(
            np.asarray(getattr(reference, name)), rel=1e-9, abs=1e-9
        )
    assert int(jnp.max(reference.conduction_iterations)) == 0 < int(jnp.min(history.conduction_iterations))


def test_a_moving_walled_flow_steps_as_the_flow_does_and_feels_only_the_fluids_buoyancy():
    """A closed duct walled on four sides, its flow moving: without buoyancy the walled step moves the flow exactly as
    ``core3d.step`` does, and gives its pressure, which starts the next step's solve as there; a state without a
    pressure steps as one at rest. With buoyancy, a hot outer wall cell changes neither the new velocity nor the
    Boussinesq measure nor the buoyancy Courant number, which are the fluid's, while the extremes span every cell."""
    import dataclasses

    from hartmax.core3d import SolidWall
    from hartmax.thermal import ThermalProblem, build_thermal_step, initial_thermal_state, thermal_boundary

    flow = _uniform_duct(6, hartmann=4.0)
    viscous = flow.viscous_factorizations()
    velocity = advance(flow, 3, viscous=viscous).velocity
    wall = SolidWall(0.1, 2, 0.18, 2.3)
    insulated = thermal_boundary("heat_flux", conductivity=0.18)
    walls = ((None, None), (wall, wall), (wall, wall))
    passive = ThermalProblem(flow, (PERIODIC_AXIS, insulated, insulated), 2.0, 0.5, 300.0, walls=walls)
    # A uniform vertical push, which only a pressure can balance, on both steps alike.
    push = tuple(
        v.replace_data(jnp.full_like(v.data, 1.0 if a == 2 else 0.0)) for a, v in enumerate(velocity)
    )
    pushed = build_thermal_step(passive, dtype=jnp.float64, force=lambda t: push)
    start, still = initial_thermal_state(passive, 300.0, velocity), _cells(passive, 0.0)
    moved = pushed(start, still)[0]
    # Use the same explicit zero guess on both paths to compile the same pressure solve.
    expected, pressure, _ = step(
        velocity, flow, flow.factorization(), viscous, force=lambda t: push, pressure=start.pressure
    )
    assert all(np.array_equal(a.data, b.data) for a, b in zip(moved.velocity, expected))
    assert np.array_equal(moved.pressure.data, pressure.data) and np.ptp(np.asarray(pressure.data)) > 0.1
    leaves = jax.tree_util.tree_leaves
    bare = pushed(start._replace(pressure=None), still)[0]  # a state built without one
    assert all(np.array_equal(a, b) for a, b in zip(leaves(bare), leaves(moved), strict=True))
    again = pushed(moved, still)[0]
    expected, pressure, _ = step(
        expected, flow, flow.factorization(), viscous, force=lambda t: push, pressure=pressure
    )
    assert all(np.array_equal(a.data, b.data) for a, b in zip(again.velocity, expected))
    assert np.array_equal(again.pressure.data, pressure.data)
    buoyant = dataclasses.replace(passive, expansion_coefficient=1e-3, gravity=(0.0, 0.0, -1.0))
    thermal_step = build_thermal_step(buoyant, dtype=jnp.float64)
    warm = 300.0 + np.random.default_rng(3).random(buoyant.thermal_grid.shape)
    hot = warm.copy()
    hot[:, 0, :] = 400.0  # the outer cells of one wall, touching no fluid face
    (cool, before), (heated, after) = (
        thermal_step(initial_thermal_state(buoyant, start, velocity), _cells(buoyant, 0.0))
        for start in (warm, hot)
    )
    assert all(np.array_equal(a.data, b.data) for a, b in zip(cool.velocity, heated.velocity))
    for name in ("boussinesq_measure", "buoyancy_courant"):
        assert float(getattr(after, name)) == float(getattr(before, name)) > 0.0
    assert float(after.temperature_max) > 350.0 > float(before.temperature_max)  # the hot cell, cooling


def test_a_walled_run_differentiates_in_its_heat_source_and_its_start():
    """Forward and reverse derivatives of a walled run in a heat-source amplitude and in a perturbation of its start
    match central differences: the PCG conduction differentiates through its symmetric ``custom_linear_solve``."""
    from hartmax.thermal import advance_thermal, build_thermal_step, initial_thermal_state

    thermal, plug = _walled_duct()
    thermal_step = build_thermal_step(thermal, dtype=jnp.float64, hold_flow=True)
    start = initial_thermal_state(thermal, 0.0, plug)
    pattern = jnp.asarray(np.random.default_rng(54).random(thermal.thermal_grid.shape))

    def objective(scale, perturbation):
        heat = _cells(thermal, 0.0).replace_data(scale * pattern)
        moved = start._replace(temperature=start.temperature.replace_data(perturbation * pattern))
        state, history = advance_thermal(thermal_step, moved, heat, 6)
        return jnp.sum(state.temperature.data**2) + history.advective_heat_out[-1]

    # The held, upwind step is affine, so the objective is quadratic in each input: the central difference is exact.
    for along in (lambda x: objective(x, 0.0), lambda x: objective(1.0, x - 1.0)):
        difference = float(along(1.5) - along(0.5))
        assert float(jax.grad(along)(1.0)) == pytest.approx(difference, rel=1e-9)
        assert float(jax.jvp(along, (1.0,), (1.0,))[1]) == pytest.approx(difference, rel=1e-9)


def test_a_buoyant_rollout_takes_a_hessian_vector_product():
    """Forward-over-reverse matches a central difference of the gradient (#365).

    The warm start of each pressure solve carries no tangent: with one, forward-over-reverse raised in
    ``jax.lax.custom_linear_solve`` on a symbolic zero. Measured: 2.0e-13 of its size at a step of 1e-3."""
    from hartmax.grid import CENTER, Field
    from hartmax.thermal import ThermalProblem, advance_thermal, build_thermal_step, initial_thermal_state
    from hartmax.thermal import thermal_boundary as boundary

    box = Grid(uniform_faces(4, -1.0, 1.0), uniform_faces(4, -1.0, 1.0), uniform_faces(4, 0.0, 1.0))
    flow = ChannelProblem(
        box, (WALL,) * 3, viscosity=0.2, conductivity=1.0, magnetic_field=(0.0, 1.0, 0.0), dt=0.02
    )
    ends = (boundary("temperature", 0.0, 1.0),) + (boundary("heat_flux", conductivity=0.5),) * 2
    thermal = ThermalProblem(
        flow, ends, 1.0, 0.5, 0.0, advection="upwind", expansion_coefficient=0.5, gravity=(0.0, 0.0, -300.0)
    )
    start, thermal_step = initial_thermal_state(thermal, 0.2), build_thermal_step(thermal, dtype=jnp.float64)
    pattern = 4.0 * jnp.asarray(np.random.default_rng(365).random(box.shape))

    def objective(p):  # buoyancy makes the end temperature nonlinear in the heat source's amplitude p[0]
        heat = Field(p[0] * pattern, (CENTER,) * 3, box)
        return p[1] * jnp.mean(
            advance_thermal(thermal_step, start, heat, 2, checkpoint=False)[0].temperature.data ** 2
        )

    at, along, size = jnp.array([0.4, 1.0]), jnp.array([0.3, -0.7]), 1.0e-3
    gradient = jax.jit(jax.grad(objective))
    forward = jax.jit(lambda p: jax.jvp(jax.grad(objective), (p,), (along,))[1])(at)
    central = (gradient(at + size * along) - gradient(at - size * along)) / (2.0 * size)
    scale = float(jnp.max(jnp.abs(forward)))
    assert float(jnp.max(jnp.abs(central - forward))) <= 1e-11 * scale


def test_solid_walls_are_refused_where_they_cannot_be_and_kept_in_records(tmp_path):
    import dataclasses

    from hartmax.core3d import SolidWall
    from hartmax.output import digest, read_record, write_record
    from hartmax.thermal import (
        ThermalProblem,
        developed_heat,
        initial_thermal_state,
        thermal_boundary,
    )

    thermal, plug = _walled_duct()
    wall = thermal.walls[1][0]
    insulated, periodic = thermal_boundary("heat_flux", conductivity=0.18), BoundaryCondition(PERIODIC)
    across = ChannelProblem(_uniform_duct(4).grid, (periodic, WALL, periodic))
    for flow, conditions, walls, message in (
        (thermal.flow, thermal.thermal_conditions, ((wall, None), (None, None), (None, None)), "transverse"),
        (thermal.flow, thermal.thermal_conditions, ((None, None), (0.1, None), (None, None)), "SolidWall"),
        (
            across,
            (periodic, insulated, periodic),
            ((None, None), (None, None), (wall, wall)),
            "takes no solid",
        ),
        (
            _uniform_duct(4, conductance=0.05),
            (periodic, insulated, insulated),
            ((None, None), (wall, wall), (None, None)),
            "thin electrical",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            ThermalProblem(flow, conditions, 1.0, 0.2, 0.0, walls=walls)
    state = initial_thermal_state(thermal, 1.0, plug)
    assert state.temperature.grid == thermal.thermal_grid != thermal.flow.grid
    # The generic record keeps the extended temperature exactly, and resumes only the problem with these walls.
    path = write_record(tmp_path / "walled", state, digest(thermal), 3)
    loaded, step = read_record(path, state, digest(thermal))
    assert step == 3 and loaded.temperature.grid == thermal.thermal_grid
    assert np.array_equal(loaded.temperature.data, state.temperature.data)
    thicker = SolidWall(0.2, 2, 0.18, 2.3)
    bare = dataclasses.replace(
        thermal, walls=None, thermal_conditions=(thermal.thermal_conditions[0], insulated, insulated)
    )
    assert bare.walls == ((None, None),) * 3
    for other in (dataclasses.replace(thermal, walls=((None, None), (thicker, thicker), (wall, wall))), bare):
        with pytest.raises(ValueError, match="another problem"):
            read_record(path, state, digest(other))
    flow = ChannelProblem(_uniform_duct(4).grid, (periodic, WALL, WALL), forcing=(1.0, 0.0, 0.0))
    walls = ((None, None), (wall, wall), (None, None))
    developed = ThermalProblem(flow, (periodic, insulated, insulated), 1.0, 0.2, 0.0, walls=walls)
    with pytest.raises(ValueError, match="no solid walls"):
        developed_heat(developed, zero_velocity(flow), _cells(developed, 0.0))


def test_statistics_integrate_inside_the_scan_and_give_friction_and_nusselt():
    """H5: plane means and covariances of a known field, slug-flow Nu 12, Poiseuille c_f, chunks equal to one run."""
    from hartmax.core3d import friction_coefficient, nusselt_number, plane_averages, turbulence_statistics
    from hartmax.grid import CENTER, Field, tanh_faces

    grid = Grid(uniform_faces(8, 0.0, 2 * np.pi), uniform_faces(2, 0.0, 1.0), tanh_faces(12, -1.0, 1.0, 1.5))
    problem = ChannelProblem(grid, (PERIODIC_AXIS, PERIODIC_AXIS, WALL), viscosity=0.01, dt=0.05)
    x, z = np.asarray(grid.faces[0])[:, None, None], np.asarray(grid.centers[2])[None, None, :]
    velocity = zero_velocity(problem)
    u = 1.5 * (1 - z**2) + 0.3 * np.sin(x) + 0 * velocity[0].data
    velocity = (velocity[0].replace_data(jnp.asarray(u)), *velocity[1:])
    temperature = Field(jnp.asarray(np.broadcast_to(1.0 - z**2, grid.shape)), (CENTER,) * 3, grid)
    averages = plane_averages(velocity, problem, temperature) | {"time": 1.0}
    stats = turbulence_statistics(averages)
    widths = np.diff(grid.faces[2]) / 2.0
    bulk, heat = (np.sum(f * widths) for f in (1.5 * (1 - z[0, 0] ** 2), 1 - z[0, 0] ** 2))
    assert np.allclose(stats["u"], 1.5 * (1 - z[0, 0] ** 2)) and np.allclose(stats["uT"], 0.0, atol=1e-15)
    assert np.allclose(stats["uu"], 0.0225 * (1 + np.cos(np.pi / 4)))
    assert float(friction_coefficient(stats, problem)) == pytest.approx(2 * 0.01 * 3.0 / bulk**2, rel=1e-12)
    slug = turbulence_statistics(plane_averages(zero_velocity(problem), problem, temperature) | {"time": 1.0})
    slug["u"], slug["uT"] = jnp.ones_like(slug["u"]), jnp.zeros_like(slug["uT"])
    assert np.allclose(nusselt_number(slug, problem), 8.0 / heat, rtol=1e-12) and abs(8.0 / heat - 12.0) < 0.1
    factorization, viscous = problem.factorization(), problem.viscous_factorizations()
    whole = advance(problem, 6, velocity, factorization=factorization, viscous=viscous, statistics=True)
    first = advance(problem, 3, velocity, factorization=factorization, viscous=viscous, statistics=True)
    second = advance(
        problem, 3, first.velocity, factorization=factorization, viscous=viscous, statistics=first.statistics
    )
    assert float(whole.statistics["time"]) == pytest.approx(0.3)
    assert all(
        np.allclose(whole.statistics[k], second.statistics[k], rtol=1e-13, atol=1e-15)
        for k in whole.statistics
    )


def test_the_rk3_heat_step_is_second_order_closes_its_ledger_and_holds_central_transport():
    """H2.2 for heat: temperature through the IMEX stages, against Euler's first order; Euler refuses central."""
    import dataclasses

    from hartmax.core3d import EULER, RK3, plane_averages, turbulence_statistics
    from hartmax.thermal import advance_thermal, build_thermal_step, initial_thermal_state, thermal_boundary

    insulated = thermal_boundary("heat_flux", conductivity=0.5)
    walls = (PERIODIC_AXIS, insulated, thermal_boundary("temperature", 301.0, 299.0))
    flow = _uniform_duct(6, hartmann=4.0, grid=Grid(
        uniform_faces(6, 0.0, 2.0), uniform_faces(6, -1.0, 1.0), uniform_faces(6, -1.0, 1.0)
    ))  # fmt: skip
    thermal = _heated(flow, walls, expansion_coefficient=5e-2, gravity=(0.0, 0.0, -1.0), advection="central")
    with pytest.raises(ValueError, match="central"):
        build_thermal_step(thermal, dtype=jnp.float64)
    start = 300.0 + 0.5 * _pattern(thermal, 3)

    def run(scheme, steps, problem=thermal):
        problem = dataclasses.replace(problem, flow=dataclasses.replace(problem.flow, dt=0.4 / steps))
        thermal_step = build_thermal_step(problem, dtype=jnp.float64, scheme=scheme)
        state = initial_thermal_state(problem, start)
        return advance_thermal(thermal_step, state, _cells(problem, 2.0), steps)

    final, history = run(RK3, 40)
    floor = 64 * np.finfo(float).eps * thermal.heat_capacity * 8.0 * 301.0 / 0.01  # the Euler ledger's own
    assert np.all(history.finite) and np.max(np.abs(history.heat_balance_residual)) < floor
    assert np.max(history.heat_solve_residual) < 1e-12 * 301.0 / 0.01
    tenth = dataclasses.replace(thermal, flow=dataclasses.replace(flow, dt=0.01))
    state = initial_thermal_state(tenth, start)
    sums = jax.tree.map(jnp.zeros_like, plane_averages(state.velocity, flow, state.temperature))
    state = state._replace(statistics=sums | {"time": jnp.zeros(())})
    halves, tenth_step = [state], build_thermal_step(tenth, dtype=jnp.float64, scheme=RK3)
    for _ in range(2):
        halves.append(advance_thermal(tenth_step, halves[-1], _cells(tenth, 2.0), 20)[0])
    stats = turbulence_statistics(halves[-1].statistics)
    assert float(stats["time"]) == pytest.approx(0.4) and stats["T"].shape == (6, 6)
    assert np.allclose(halves[-1].temperature.data, final.temperature.data, rtol=0, atol=1e-12)
    assert np.max(np.abs(final.pressure.data)) > 1e-6
    np.testing.assert_allclose(halves[-1].pressure.data, final.pressure.data, rtol=0, atol=1e-12)
    reference = run(RK3, 160)[0].temperature.data
    errors = [float(jnp.max(jnp.abs(run(RK3, n)[0].temperature.data - reference))) for n in (10, 20, 40)]
    assert np.all(np.log2(np.divide(errors[:-1], errors[1:])) > 1.8), errors
    upwind = dataclasses.replace(thermal, advection="upwind")
    euler = [run(EULER, n, upwind)[0].temperature.data for n in (20, 40, 160)]
    ratio = float(jnp.max(jnp.abs(euler[0] - euler[2])) / jnp.max(jnp.abs(euler[1] - euler[2])))
    assert ratio < 3.0


def test_statistics_equal_the_step_weighted_sum_of_plane_averages():
    """The in-scan integral is sum(dt * plane_averages(state_k)); a duct needs its diameter."""
    from hartmax.core3d import nusselt_number, plane_averages
    from hartmax.problem import duct
    from hartmax.solver import Solver, solve

    grid = Grid(uniform_faces(4, 0.0, 1.0), uniform_faces(4, 0.0, 1.0), uniform_faces(6, -1.0, 1.0))
    problem = ChannelProblem(
        grid, (PERIODIC_AXIS, WALL, WALL), viscosity=0.1, dt=0.05, forcing=(1.0, 0.0, 0.0)
    )
    factorization, viscous = problem.factorization(), problem.viscous_factorizations()
    kw = {"factorization": factorization, "viscous": viscous}
    velocity, total = zero_velocity(problem), None
    for _ in range(4):
        velocity = advance(problem, 1, velocity, **kw).velocity
        step = plane_averages(velocity, problem) | {"time": 1.0}
        total = step if total is None else jax.tree.map(lambda a, b: a + b, total, step)
    # rest start: the states of the four single steps against the one scan
    scan = advance(problem, 4, zero_velocity(problem), statistics=True, **kw).statistics
    assert all(np.allclose(scan[k], 0.05 * total[k], rtol=1e-12, atol=1e-15) for k in total)
    with pytest.raises(ValueError, match="hydraulic diameter"):
        nusselt_number({}, problem)
    with pytest.raises(ValueError, match="Solver.statistics"):  # a steady solve has no run to integrate
        solve(duct(5, 12, cells_in_layer=3), Solver(statistics=True))


def test_a_run_holds_its_last_finite_state_on_the_state_alone_not_the_outlet_diagnostics():
    from hartmax.thermal import advance_thermal, build_thermal_step, initial_thermal_state

    thermal = _heated(_uniform_duct(4))
    step = build_thermal_step(thermal, dtype=jnp.float64)

    def noisy(state, heat, **kw):  # a finite state whose reported ``finite`` is False
        new, diagnostics = step(state, heat, **kw)
        return new, diagnostics._replace(finite=jnp.asarray(False))

    state = initial_thermal_state(thermal, 300.0)
    final, history = advance_thermal(noisy, state, _cells(thermal, 0.0), 3)
    assert float(final.time) == pytest.approx(3 * thermal.flow.dt) and not np.any(history.finite)


def _cavity_core_flow(ha, buoyancy, stress, z):
    """Parallel core flow of a long cavity, depth 1, viscosity 1, under a vertical field, heated at one end.

    ``u'' - Ha^2 u = P' - K z`` with ``u(0) = 0``, ``u'(1) = S`` and no net flow, where ``K = beta g / A`` and
    ``S = -gamma_T / A`` for end temperatures 1 and 0 a length ``A`` apart. ``K = 0`` and ``Ha = 0`` is Birikh's
    (1966) thermocapillary return flow; ``S = 0`` is the buoyant core flow of a long cavity. In decaying
    exponentials it is at round-off for every ``Ha >= 0.5``; below, the ``1/Ha^2`` terms cancel to about
    ``4e-13 / Ha^2``.
    """
    k, s = buoyancy, stress
    if not ha:
        return (1.5 * s + 0.625 * k) * z**2 / 2.0 - k * z**3 / 6.0 - (0.5 * s + 0.125 * k) * z
    e = np.exp(-ha)
    rows = [[1.0, e, -1.0 / ha**2], [-ha * e, ha, 0.0], [(1.0 - e) / ha, (1.0 - e) / ha, -1.0 / ha**2]]
    lower, upper, gradient = np.linalg.solve(rows, [0.0, s - k / ha**2, -k / (2.0 * ha**2)])
    return lower * np.exp(-ha * z) + upper * np.exp(-ha * (1.0 - z)) + (k * z - gradient) / ha**2


@pytest.mark.parametrize(("ha", "gate"), [(0.0, 1.0e-3), (6.0, 3.3e-3), (20.0, 7.0e-3)])
def test_buoyant_and_thermocapillary_core_flow_meets_its_exact_profile_under_a_field(ha, gate):
    """Buoyancy, Marangoni stress and a vertical field together, mid-length in a cavity of aspect 10: second order.

    At ``Ha = 0`` the fluid is insulating, gravity is off and the mesh uniform: Birikh's return flow on its own.
    """
    from hartmax.grid import tanh_faces
    from hartmax.thermal import (
        ThermalProblem,
        advance_thermal,
        build_thermal_step,
        initial_thermal_state,
        thermal_boundary,
    )

    length, beta, gravity, marangoni = 10.0, 1.0, 10.0 if ha else 0.0, -10.0

    def error(cells):
        depth = tanh_faces(cells, 0.0, 1.0, 1.5) if ha else uniform_faces(cells, 0.0, 1.0)
        grid = Grid(uniform_faces(20, 0.0, length), uniform_faces(2, 0.0, 0.1), depth)
        flow = ChannelProblem(
            grid,
            (WALL, PERIODIC_AXIS, WALL),
            conductivity=1.0 if ha else 0.0,
            dt=0.05,
            magnetic_field=(0.0, 0.0, ha),
            slip=((False, False), (False, False), (False, True)),
        )
        ends = (
            thermal_boundary("temperature", 1.0, 0.0),
            thermal_boundary("periodic"),
            thermal_boundary("heat_flux", conductivity=1.0),
        )
        thermal = ThermalProblem(
            flow,
            ends,
            1.0,
            1.0,
            0.0,
            joule_heating=False,
            advection="off",
            expansion_coefficient=beta,
            gravity=(0.0, 0.0, -gravity),
            marangoni=marangoni,
        )
        ramp = (1.0 - grid.centers[0] / length)[:, None, None] * np.ones(grid.shape)
        step = build_thermal_step(thermal, dtype=jnp.float64)
        state, _ = advance_thermal(step, initial_thermal_state(thermal, ramp), _cells(thermal, 0.0), 120)
        assert float(jnp.max(jnp.abs(divergence(state.velocity).data))) < 1e-12
        exact = _cavity_core_flow(ha, beta * gravity / length, -marangoni / length, grid.centers[2])
        return float(
            np.max(np.abs(np.asarray(state.velocity[0].data[10, 0]) - exact)) / np.max(np.abs(exact))
        )

    coarse, fine = error(16), error(32)
    # 3.3e-3 / 7.8e-4 at Ha 0 (uniform), 1.0e-2 / 2.6e-3 at 6, 2.1e-2 / 5.4e-3 at 20 (sigma B^2 dt = 20: implicit)
    assert fine < gate and np.log2(coarse / fine) > 1.9


@pytest.mark.slow
def test_the_thermocapillary_cavity_meets_the_published_codes():
    """A square cavity between a hot and a cold wall under a flat free surface, with no gravity, at Prandtl
    number 1 and Reynolds number 1e4 on the velocity ``|gamma_T| dT / mu``. As Bammou et al. (2012, Table 1)
    tabulate them, Kuhlmann and Albensoeder (2008) on 211 x 211 points give the Nusselt number 4.363 and the
    surface speed 304.27 nu / L at mid-length, Xu and Zebib (1998) 4.36 and 305, Carpenter and Homsy (1990)
    4.33 and 4.36 at the two walls and 296. The run agrees within the spread of its own meshes, 0.1 to 0.4 %
    (16 cells: 4.354 and 304.09 steady; 24: 4.366 and 305.24 at t = 0.35)."""
    from hartmax.core3d import RK3
    from hartmax.grid import CENTER, Field, tanh_faces
    from hartmax.thermal import (
        ThermalProblem,
        advance_thermal,
        build_thermal_step,
        initial_thermal_state,
        thermal_boundary,
    )

    cells, reynolds = 24, 1.0e4
    faces = tanh_faces(cells, 0.0, 1.0, 1.5)
    grid = Grid(faces, uniform_faces(2, 0.0, 0.1), faces)
    x, widths = np.asarray(grid.centers[0]), np.diff(faces)
    flow = ChannelProblem(
        grid,
        (WALL, PERIODIC_AXIS, WALL),
        viscosity=1.0,
        dt=12.5 * widths.min() / reynolds,
        advection="central",
        slip=((False, False), (False, False), (False, True)),
    )
    ends = (
        thermal_boundary("temperature", 1.0, 0.0),
        thermal_boundary("periodic"),
        thermal_boundary("heat_flux", conductivity=1.0),
    )
    cavity = ThermalProblem(
        flow, ends, 1.0, 1.0, 0.0, joule_heating=False, advection="central", marangoni=-reynolds
    )
    start = initial_thermal_state(cavity, (1.0 - x)[:, None, None] * np.ones(grid.shape))
    step = build_thermal_step(cavity, dtype=jnp.float64, scheme=RK3, cfl=0.6)
    still = Field(jnp.zeros(grid.shape), (CENTER,) * 3, grid)
    end = jax.jit(lambda state: advance_thermal(step, state, still, 12000)[0])(start)
    assert float(end.time) > 0.2  # not yet steady to better than 0.1 %: hot 4.370 at t = 0.175, 4.367 at 0.28
    temperature, speed = np.asarray(end.temperature.data)[:, 0], np.asarray(end.velocity[0].data)[:, 0]
    hot = np.sum((1.0 - temperature[0]) / x[0] * widths)
    cold = np.sum(temperature[-1] / (1.0 - x[-1]) * widths)
    assert hot == pytest.approx(4.363, rel=5e-3) and cold == pytest.approx(4.363, rel=5e-3)  # 4.368, 4.365
    assert hot == pytest.approx(cold, rel=9e-4)  # 6.8e-4 apart at t = 0.21, closing as the run settles
    middle = cells // 2  # the face at mid-length; the surface value follows from the stress, mu du/dz
    slope = (temperature[middle, -1] - temperature[middle - 1, -1]) / (x[middle] - x[middle - 1])
    surface = speed[middle, -1] - 0.5 * widths[-1] * reynolds * slope
    assert surface == pytest.approx(304.27, rel=5e-3)  # 305.3


def test_a_heat_source_in_time_is_taken_at_each_stage_and_the_ledger_closes():
    """RK3 integrates ``q(t)`` to third order where one sample a step would be first order."""
    from hartmax.core3d import RK3
    from hartmax.grid import CENTER, Field
    from hartmax.thermal import (
        ThermalProblem,
        advance_thermal,
        build_thermal_step,
        initial_thermal_state,
        thermal_boundary,
    )

    box = Grid(*(uniform_faces(2, 0.0, 1.0),) * 3)
    errors = []
    for steps in (2, 4):
        thermal = ThermalProblem(
            ChannelProblem(box, (WALL,) * 3, dt=1.0 / steps),
            (thermal_boundary("heat_flux", conductivity=1.0),) * 3,
            1.0,
            1.0,
            0.0,
        )
        step = build_thermal_step(thermal, dtype=jnp.float64, scheme=RK3)
        source = lambda t: Field(jnp.full(box.shape, jnp.cos(3.0 * t)), (CENTER,) * 3, box)  # noqa: E731
        end, history = advance_thermal(step, initial_thermal_state(thermal, 0.0), source, steps)
        errors.append(float(jnp.max(jnp.abs(end.temperature.data - np.sin(3.0) / 3.0))))
        assert float(jnp.max(jnp.abs(history.heat_balance_residual))) < 1e-13
    assert errors[1] < 2e-3 and np.log2(errors[0] / errors[1]) > 2.8


def test_a_scalar_is_conserved_and_upwinding_mixes_it_at_the_von_neumann_rate():
    """Without diffusivity a carried scalar keeps its total and its bounds; its variance moves by the scheme alone."""
    from hartmax.thermal import (
        ThermalProblem,
        advance_thermal,
        build_thermal_step,
        initial_thermal_state,
        scalar_variance,
        thermal_boundary,
    )

    cells, courant, steps = 32, 0.25, 64
    line = Grid(uniform_faces(cells, 0.0, 1.0), uniform_faces(1, 0.0, 1.0), uniform_faces(1, 0.0, 1.0))
    flow = ChannelProblem(line, (PERIODIC_AXIS,) * 3, dt=courant / cells)
    wave = np.sin(2.0 * np.pi * line.centers[0])[:, None, None] * np.ones(line.shape)
    carried = tuple(
        v.replace_data(jnp.full(v.shape, float(a == 0))) for a, v in enumerate(zero_velocity(flow))
    )
    kept = {}
    for scheme in ("upwind", "van_leer"):
        thermal = ThermalProblem(
            flow, (thermal_boundary("periodic"),) * 3, 1.0, 1.0, 0.0, advection=scheme, scalar_diffusivity=0.0
        )
        start = initial_thermal_state(thermal, 0.0, velocity=carried, scalar=wave)
        step = build_thermal_step(thermal, dtype=jnp.float64, hold_flow=True)
        end, _ = advance_thermal(step, start, _cells(thermal, 0.0), steps)
        assert (
            float(jnp.abs(jnp.mean(end.scalar.data))) < 1e-13
            and float(jnp.max(jnp.abs(end.scalar.data))) <= 1.0
        )
        kept[scheme] = float(scalar_variance(end.scalar) / scalar_variance(start.scalar))
    # Upwind Euler multiplies a mode's variance by 1 - 2 c (1 - c)(1 - cos k dx) each step: diffusivity u dx (1 - c)/2.
    exact = (1.0 - 2.0 * courant * (1.0 - courant) * (1.0 - np.cos(2.0 * np.pi / cells))) ** steps
    assert kept["upwind"] == pytest.approx(exact, rel=1e-12)  # 0.794 after half a period
    assert (
        1.0 < kept["van_leer"] < 1.2
    )  # bounded, but van Leer under Euler steepens the wave: no mixing measure
    with pytest.raises(ValueError, match="scalar exactly"):  # a diffusivity with no scalar to carry
        step(initial_thermal_state(thermal, 0.0, velocity=carried), _cells(thermal, 0.0))


@pytest.mark.slow
def test_a_driven_pool_conserves_its_scalar_and_differentiates_through_rk3():
    """Marangoni shear, a current and a field in time, and a scalar: conserved, and the gradient meets differences."""
    from hartmax.config import dumps
    from hartmax.core3d import RK3, boundary_current_faces
    from hartmax.grid import CENTER, Field
    from hartmax.problem import Problem, Sides, Thermal, Wall
    from hartmax.solver import Solver, solve
    from hartmax.thermal import (
        ThermalProblem,
        advance_thermal,
        build_thermal_step,
        initial_thermal_state,
        scalar_variance,
        thermal_boundary,
        validate_thermal_inputs,
    )

    box = Grid(uniform_faces(6, -1.0, 1.0), uniform_faces(6, -1.0, 1.0), uniform_faces(6, 0.0, 1.0))
    cold = Wall(grounded=True, temperature=0.0)
    high = Problem(
        box,
        bc=(cold, cold, Sides(cold, Wall(slip=True, heat_flux=-1.0))),
        viscosity=0.2,
        conductivity=1.0,
        thermal=Thermal(1.0, 0.5, 0.0, marangoni=-0.4),
    )
    text = dumps(high, Solver(method="euler", dt=0.02, steps=4))
    assert "slip = true" in text and "grounded = true" in text and "marangoni = -0.4" in text
    assert solve(high, Solver(method="euler", dt=0.02, steps=4)).temperature.shape == box.shape
    grounded = (
        BoundaryCondition(DIRICHLET),
        BoundaryCondition(DIRICHLET),
        BoundaryCondition(DIRICHLET, upper_kind=NEUMANN),
    )
    flow = ChannelProblem(
        box,
        (WALL,) * 3,
        viscosity=0.2,
        conductivity=1.0,
        magnetic_field=(0.0, 1.2, 0.0),
        dt=0.02,
        magnetic_damping="explicit",
        slip=((False, False), (False, False), (False, True)),
        electric_conditions=grounded,
    )
    ends = (
        thermal_boundary("temperature", 0.0, 1.0),
        thermal_boundary("heat_flux", conductivity=0.5),
        thermal_boundary("heat_flux", conductivity=0.5),
    )
    thermal = ThermalProblem(flow, ends, 1.0, 0.5, 0.0, advection="upwind", scalar_diffusivity=0.02)
    layered = (box.centers[2][None, None, :] > 0.5).astype(float) * np.ones(box.shape)
    start = initial_thermal_state(thermal, 0.2, scalar=layered)

    def uniform(value):
        return Field(jnp.full(box.shape, value), (CENTER,) * 3, box)

    def field(t, peak=1.0):
        return uniform(0.0), uniform(peak + 0.2 * jnp.cos(t)), uniform(0.0)

    validate_thermal_inputs(thermal, start, lambda t: uniform(0.4), divergence_tolerance=1e-12)

    @jax.jit
    def objective(parameters):
        step = build_thermal_step(
            thermal,
            dtype=jnp.float64,
            scheme=RK3,
            magnetic_field=field,
            boundary_current=lambda t: boundary_current_faces(
                box, "z", upper=-parameters[1] * (1.0 + 0.1 * jnp.sin(t))
            ),
            marangoni=parameters[0],
        )
        end, _ = advance_thermal(step, start, lambda t: uniform(0.4 * (1.0 + 0.1 * jnp.cos(t))), 6)
        return scalar_variance(end.scalar) + 0.05 * jnp.mean(end.temperature.data**2), end.scalar

    at = jnp.array([-0.4, 1.1])
    with jax.checking_leaks():  # a step closing over the traced coefficient is never kept past its trace
        (_, scalar), gradient = jax.value_and_grad(objective, has_aux=True)(at)
    assert float(jnp.abs(jnp.sum(jnp.asarray(box.cell_volumes()) * (scalar.data - layered)))) < 1e-13
    assert float(scalar_variance(scalar)) < float(scalar_variance(start.scalar))
    shifts = 1e-4 * jnp.eye(2)  # 2e-9 here; at 1e-6 the quotient's own round-off is 1e-7
    differences = jnp.stack([(objective(at + e)[0] - objective(at - e)[0]) / 2e-4 for e in shifts])
    assert float(jnp.linalg.norm(gradient - differences) / jnp.linalg.norm(differences)) < 1e-7

    with pytest.raises(ValueError, match="exceeds the problem's magnetic_field"):
        build_thermal_step(thermal, dtype=jnp.float64, magnetic_field=lambda t: field(t, peak=1.1))
    implicit = dataclasses.replace(thermal, flow=dataclasses.replace(flow, magnetic_damping="implicit"))
    with pytest.raises(ValueError, match="needs magnetic_damping='explicit'"):
        build_thermal_step(implicit, dtype=jnp.float64, magnetic_field=field)
    with pytest.raises(ValueError, match="marangoni requires"):
        ThermalProblem(ChannelProblem(box, (WALL,) * 3), ends, 1.0, 1.0, 0.0, marangoni=-1.0)
    still = ThermalProblem(ChannelProblem(box, (WALL,) * 3), ends, 1.0, 1.0, 0.0)
    build_thermal_step(still, dtype=jnp.float64, marangoni=0.0)  # zero is no stress, as on the problem
    with pytest.raises(ValueError, match="marangoni requires"):
        build_thermal_step(still, dtype=jnp.float64, marangoni=-1.0)
    with pytest.raises(ValueError, match="grounded wall"):
        Wall(conductance=0.05, grounded=True)


def test_jit_and_grad_over_density_and_conductivity_do_not_concretize():
    """Traced problem.density and problem.conductivity trace cleanly through advance and energy_budget."""
    from hartmax.core3d import duct_problem, energy_budget

    base = duct_problem(hartmann=1.0, cells=8)
    fact = base.factorization()

    def objective(rho, sigma):
        problem = dataclasses.replace(base, density=rho, conductivity=sigma)
        traj = advance(problem, 2, factorization=fact)
        budget = energy_budget(traj.velocity, problem, factorization=fact)
        return traj.kinetic_energy[-1] + budget.viscous + budget.joule

    g_rho, g_sigma = jax.jit(jax.grad(objective, argnums=(0, 1)))(1.0, 1.0)
    eps = 1.0e-5
    fd_rho = (objective(1.0 + eps, 1.0) - objective(1.0 - eps, 1.0)) / (2.0 * eps)
    fd_sigma = (objective(1.0, 1.0 + eps) - objective(1.0, 1.0 - eps)) / (2.0 * eps)
    assert float(g_rho) == pytest.approx(float(fd_rho), rel=1e-7)
    assert float(g_sigma) == pytest.approx(float(fd_sigma), rel=1e-7)


def test_traced_zero_conductivity_with_thin_wall_conductance_has_finite_zero_and_tangents():
    """Traced sigma=0 with nonzero thin-wall conductance gives exact zero and finite tangents."""
    from hartmax.core3d import _wall_power, duct_problem, energy_budget, face_currents

    base = dataclasses.replace(duct_problem(hartmann=1.0, cells=8), wall_conductance=(0.0, 0.0, 0.2))
    fact = base.factorization()
    traj0 = advance(base, 2, factorization=fact)
    potential, currents, _ = face_currents(traj0.velocity, base, fact)

    def wall_and_joule(sigma):
        problem = dataclasses.replace(base, conductivity=sigma)
        budget = energy_budget(traj0.velocity, problem, factorization=fact)
        return budget.joule, budget.wall

    (joule, wall), (djoule, dwall) = jax.jit(lambda s: jax.jvp(wall_and_joule, (s,), (1.0,)))(0.0)
    assert float(joule) == 0.0 and float(wall) == 0.0
    assert np.isfinite(float(djoule)) and np.isfinite(float(dwall))
    g_half, g_total = (
        jax.jit(
            jax.grad(
                lambda s: _wall_power(
                    potential, currents, dataclasses.replace(base, conductivity=s), traj0.velocity
                )[0]
            )
        )(0.0),
        jax.jit(
            jax.grad(
                lambda s: _wall_power(
                    potential, currents, dataclasses.replace(base, conductivity=s), traj0.velocity
                )[1]
            )
        )(0.0),
    )
    assert np.isfinite(float(g_half)) and np.isfinite(float(g_total))


def test_solid_walls_traced_conductivity_does_not_concretize_and_eager_zero_still_refuses():
    """_check_solid_walls accepts traced conductivity while still refusing eager sigma=0."""
    from hartmax.core3d import SolidWall, duct_problem

    wall = SolidWall(
        thickness=0.1, cells=2, thermal_conductivity=1.0, heat_capacity=1.0, electrical_conductivity=1.0
    )
    base = dataclasses.replace(
        duct_problem(hartmann=1.0, cells=6), solid_walls=((None, None), (None, None), (wall, wall))
    )
    with pytest.raises(ValueError, match="conducting fluid"):
        dataclasses.replace(base, conductivity=0.0)
    result = jax.jit(lambda s: dataclasses.replace(base, conductivity=s).damping_rates[0])(1.0)
    assert float(result) == pytest.approx(base.damping_rates[0])


@pytest.mark.parametrize("name", ("dt", "viscosity", "density", "conductivity"))
def test_a_step_takes_a_concrete_jax_scalar_as_a_float(name):
    base = dataclasses.replace(core3d.duct_problem(hartmann=5.0, cells=16), dt=1e-4)
    given = dataclasses.replace(base, **{name: jnp.asarray(getattr(base, name))})
    one, other = (
        core3d.step(core3d.zero_velocity(p), p, scheme=core3d.RK3)[0][0].data for p in (base, given)
    )
    np.testing.assert_array_equal(one, other)
