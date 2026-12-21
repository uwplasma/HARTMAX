"""Direct Poisson solves against dense factorizations and the assembled operator."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hartmax.grid import (
    CENTER,
    DIRICHLET,
    NEUMANN,
    PERIODIC,
    BoundaryCondition,
    Field,
    Grid,
    geometric_faces,
    tanh_faces,
    uniform_faces,
)
from hartmax.ops import laplacian
from hartmax.poisson import assemble_axis_laplacian, fast_diagonal_poisson

pytestmark = pytest.mark.unit

WALL = BoundaryCondition(NEUMANN)
FIXED = BoundaryCondition(DIRICHLET)
WRAPPED = BoundaryCondition(PERIODIC)
STRETCHED = Grid(
    geometric_faces(6, 0.0, 3.0, 1.25),
    tanh_faces(8, -1.0, 1.0, 1.6),
    uniform_faces(5, -0.5, 0.5),
)
SMALL = Grid(*(uniform_faces(4, 0.0, 1.0) for _ in range(3)))


def _random_cells(grid: Grid, seed: int = 0) -> Field:
    data = jax.random.normal(jax.random.PRNGKey(seed), grid.shape, dtype=jnp.float64)
    return Field(data, (CENTER,) * 3, grid)


def _dense_operator(grid: Grid, conditions) -> np.ndarray:
    """Assemble the full Laplacian by applying it to unit vectors."""
    size = int(np.prod(grid.shape))
    columns = []
    for index in range(size):
        unit = np.zeros(size)
        unit[index] = 1.0
        field = Field(jnp.asarray(unit.reshape(grid.shape)), (CENTER,) * 3, grid)
        columns.append(np.asarray(laplacian(field, conditions).data).reshape(size))
    return np.stack(columns, axis=1)


@pytest.mark.parametrize(
    "conditions",
    [
        (FIXED, FIXED, FIXED),
        (FIXED, WALL, FIXED),
        (WRAPPED, FIXED, FIXED),
        (WRAPPED, WRAPPED, FIXED),
    ],
    ids=["dirichlet", "mixed-neumann", "one-periodic", "two-periodic"],
)
def test_direct_solve_inverts_the_assembled_operator(conditions):
    grid = STRETCHED
    factorization = fast_diagonal_poisson(grid, conditions)
    assert not factorization.singular
    exact = _random_cells(grid, seed=3)
    rhs = laplacian(exact, conditions)
    solution = factorization.solve(rhs)
    assert float(jnp.max(jnp.abs(solution.data - exact.data))) < 1e-11
    assert float(factorization.residual_norm(solution, rhs)) < 1e-11


def test_direct_solve_matches_a_dense_factorization_on_a_small_grid():
    grid, conditions = SMALL, (FIXED, FIXED, WALL)
    dense = _dense_operator(grid, conditions)
    rhs = _random_cells(grid, seed=5)
    expected = np.linalg.solve(dense, np.asarray(rhs.data).reshape(-1)).reshape(grid.shape)
    solution = fast_diagonal_poisson(grid, conditions).solve(rhs)
    assert np.max(np.abs(np.asarray(solution.data) - expected)) < 1e-12


def test_axis_operator_reproduces_the_three_dimensional_stencil():
    grid, axis = STRETCHED, 1
    operator = assemble_axis_laplacian(grid, axis, FIXED)
    assert operator.shape == (grid.shape[axis],) * 2
    profile = jax.random.normal(jax.random.PRNGKey(7), (grid.shape[axis],), dtype=jnp.float64)
    field = Field(jnp.broadcast_to(profile[None, :, None], grid.shape), (CENTER,) * 3, grid)
    conditions = tuple(FIXED if position == axis else WALL for position in range(3))
    expected = np.asarray(laplacian(field, conditions).data)[0, :, 0]
    assert np.max(np.abs(operator @ np.asarray(profile) - expected)) < 1e-12


@pytest.mark.parametrize(
    "conditions",
    [(WALL, WALL, WALL), (WRAPPED, WRAPPED, WRAPPED), (WALL, WRAPPED, WALL)],
    ids=["all-neumann", "all-periodic", "neumann-periodic"],
)
def test_singular_problems_solve_up_to_a_constant(conditions):
    grid = STRETCHED
    factorization = fast_diagonal_poisson(grid, conditions)
    assert factorization.singular
    volumes = np.asarray(grid.cell_volumes())
    exact = _random_cells(grid, seed=11)
    centred = exact.replace_data(
        exact.data - jnp.sum(jnp.asarray(volumes) * exact.data) / jnp.sum(jnp.asarray(volumes))
    )
    rhs = laplacian(centred, conditions)
    solution = factorization.solve(rhs)
    assert abs(float(jnp.sum(jnp.asarray(volumes) * solution.data))) < 1e-12
    assert float(jnp.max(jnp.abs(solution.data - centred.data))) < 1e-11
    assert float(factorization.residual_norm(solution, rhs)) < 1e-11


def test_singular_solve_discards_the_incompatible_component():
    grid, conditions = SMALL, (WALL, WALL, WALL)
    factorization = fast_diagonal_poisson(grid, conditions)
    rhs = _random_cells(grid, seed=13)
    solution = factorization.solve(rhs)
    # The constant part of the right-hand side cannot be represented; the rest is.
    assert float(factorization.residual_norm(solution, rhs)) < 1e-11


def test_solution_is_differentiable_and_jits():
    grid, conditions = SMALL, (FIXED, FIXED, FIXED)
    factorization = fast_diagonal_poisson(grid, conditions)

    def energy(values):
        solution = factorization.solve(Field(values, (CENTER,) * 3, grid))
        return jnp.sum(solution.data**2)

    values = jax.random.normal(jax.random.PRNGKey(17), grid.shape, dtype=jnp.float64)
    gradient = jax.jit(jax.grad(energy))(values)
    step, direction = 1.0e-6, jax.random.normal(jax.random.PRNGKey(19), grid.shape, dtype=jnp.float64)
    difference = (energy(values + step * direction) - energy(values - step * direction)) / (2.0 * step)
    assert abs(float(jnp.sum(gradient * direction)) - float(difference)) < 1e-6 * abs(float(difference))


@pytest.mark.parametrize("kind", ["dirichlet", "mixed", "neumann", "periodic"])
def test_only_an_insulated_or_periodic_axis_has_a_null_eigenvalue(kind):
    """The null mode is read from the conditions, not from small row sums. On widths 0.5, 1e-4, 1e-4 and 0.5 a
    Dirichlet axis's rows sum to 8e-8 of its largest entry in float32, yet its least-negative eigenvalue is near -8:
    zeroed, ``(I - 1e5 L) x = 1`` would solve to 1 instead of 1.25e-6. Against the eigenvalues and a dense solve of
    the assembled operator, the Helmholtz factorization agrees to rounding; only an insulated or periodic axis has an
    exact zero, in the Poisson factorization too, and only there does a uniform right-hand side solve to
    ``1/shift``."""
    from hartmax.poisson import fast_diagonal_helmholtz

    condition = {
        "dirichlet": BoundaryCondition(DIRICHLET),
        "mixed": BoundaryCondition(DIRICHLET, upper_kind=NEUMANN),
        "neumann": BoundaryCondition(NEUMANN),
        "periodic": BoundaryCondition(PERIODIC),
    }[kind]
    widths = np.array([0.5, 1e-4, 1e-4, 0.5])
    line = Grid(uniform_faces(1, 0.0, 1.0), np.cumsum([0.0, *widths]), uniform_faces(1, 0.0, 1.0))
    ends = (BoundaryCondition(PERIODIC), condition, BoundaryCondition(PERIODIC))
    operator = assemble_axis_laplacian(line, 1, condition)
    root = np.sqrt(widths)
    exact = np.linalg.eigvalsh(0.5 * (root[:, None] * operator / root + (root[:, None] * operator / root).T))
    inverse = fast_diagonal_helmholtz(line, (CENTER,) * 3, ends, shift=1.0, coefficient=1.0e5)
    values = np.sort(inverse.values[1])
    null = kind in ("neumann", "periodic")
    assert bool(values[-1] == 0.0) == null and values[-1] <= 0.0
    rounding = 50.0 * np.finfo(float).eps * np.max(np.abs(exact))  # the 2e8 eigenvalue sets the scale
    np.testing.assert_allclose(
        values[: len(values) - null], exact[: len(exact) - null], rtol=0, atol=rounding
    )
    assert abs(exact[-1]) < 1e-9 * abs(exact[0]) if null else exact[-1] < -2.0  # -8.0 Dirichlet, -2.3 mixed
    solved = np.asarray(inverse.solve(Field(jnp.ones(line.shape), (CENTER,) * 3, line)).data).ravel()
    if null:  # the exact answer is 1/shift; a dense solve amplifies its rounding null eigenvalue by 1e5
        np.testing.assert_allclose(solved, 1.0, rtol=1e-12)
    else:
        dense = np.linalg.solve(np.eye(len(widths)) - 1.0e5 * operator, np.ones(len(widths)))
        # The dense solve's rounding is eps times the operator's size times the solution (macOS LAPACK misses 1e-9 by 4x).
        np.testing.assert_allclose(solved, dense, rtol=1e-9, atol=rounding * np.max(dense))
        assert np.max(solved) < 1e-4
    poisson = fast_diagonal_poisson(line, ends)
    assert bool(np.max(poisson.values[1]) == 0.0) == null


def test_a_float32_helmholtz_factorization_keeps_its_null_mode_at_zero():
    """Assembled in a float32 process, a stretched insulated axis's null eigenvalue came out +4e-6 or -1e-5, so at
    a large coefficient ``shift - coefficient L`` solved a uniform right-hand side, which ``L`` does not see, to
    4.2 or 0.31 times ``1/shift``. The null mode is zeroed as the Poisson factorization's is. In float64 it was
    1e-17 of the largest eigenvalue, and a solve moves by 2e-14 at a unit coefficient, 1e-9 at 1e5. A Dirichlet
    axis whose rows sum to 8e-8 of its largest entry keeps its eigenvalue near -8, and solves to 1.25e-6."""
    import subprocess
    import sys

    code = """
import numpy as np, jax.numpy as jnp
from hartmax.grid import CENTER, DIRICHLET, NEUMANN, PERIODIC, BoundaryCondition, Field, Grid, tanh_faces, uniform_faces
from hartmax.poisson import fast_diagonal_helmholtz
for cells in (24, 32):
    grid = Grid(uniform_faces(2, 0.0, 1.0), *(tanh_faces(cells, -1.0, 1.0, 2.0) for _ in range(2)))
    walls = (BoundaryCondition(PERIODIC), BoundaryCondition(NEUMANN), BoundaryCondition(NEUMANN))
    inverse = fast_diagonal_helmholtz(grid, (CENTER,) * 3, walls, shift=1.0, coefficient=1.0e5)
    assert all(float(np.max(values)) == 0.0 for values in inverse.values)
    x = inverse.solve(Field(jnp.ones(grid.shape, jnp.float32), (CENTER,) * 3, grid)).data
    assert x.dtype == jnp.float32 and np.allclose(np.asarray(x), 1.0, rtol=1e-4), (cells, float(np.min(x)))
# A Dirichlet axis with tiny interior cells: its rows sum to 8e-8 of its largest entry, but it has no null mode.
line = Grid(uniform_faces(1, 0.0, 1.0), np.cumsum([0.0, 0.5, 1e-4, 1e-4, 0.5]), uniform_faces(1, 0.0, 1.0))
ends = (BoundaryCondition(PERIODIC), BoundaryCondition(DIRICHLET), BoundaryCondition(PERIODIC))
inverse = fast_diagonal_helmholtz(line, (CENTER,) * 3, ends, shift=1.0, coefficient=1.0e5)
assert -8.1 < float(np.max(inverse.values[1])) < -7.9, inverse.values[1]
x = np.asarray(inverse.solve(Field(jnp.ones(line.shape, jnp.float32), (CENTER,) * 3, line)).data)
assert np.allclose(x, 1.2503e-6, rtol=1e-3), x.ravel()
"""
    env = {key: value for key, value in __import__("os").environ.items() if key != "JAX_ENABLE_X64"}
    subprocess.run([sys.executable, "-c", code], check=True, env=env, timeout=300)


def test_single_precision_solves_at_single_precision_accuracy():
    grid, conditions = SMALL, (FIXED, FIXED, FIXED)
    factorization = fast_diagonal_poisson(grid, conditions)
    exact = Field(
        jnp.asarray(np.random.default_rng(0).normal(size=grid.shape), dtype=jnp.float32), (CENTER,) * 3, grid
    )
    rhs = laplacian(exact, conditions)
    solution = factorization.solve(rhs)
    assert solution.dtype == jnp.float32
    assert float(jnp.max(jnp.abs(solution.data - exact.data))) < 1e-3


def test_factorization_refuses_inhomogeneous_boundary_data():
    with pytest.raises(ValueError, match="inhomogeneous boundary data"):
        fast_diagonal_poisson(SMALL, (BoundaryCondition(DIRICHLET, lower=1.0), FIXED, FIXED))


def test_factorization_validates_its_inputs():
    with pytest.raises(ValueError, match="one boundary condition per axis"):
        fast_diagonal_poisson(SMALL, (FIXED, FIXED))
    with pytest.raises(ValueError, match="precision must be one of"):
        fast_diagonal_poisson(SMALL, (FIXED, FIXED, FIXED), precision="half")
    with pytest.raises(ValueError, match="refinements must be a positive integer"):
        fast_diagonal_poisson(SMALL, (FIXED, FIXED, FIXED), precision="mixed", refinements=0)
    factorization = fast_diagonal_poisson(SMALL, (FIXED, FIXED, FIXED))
    other = Grid(uniform_faces(5, 0.0, 1.0), *SMALL.faces[1:])
    with pytest.raises(ValueError, match="share the factorized grid"):
        factorization.solve(_random_cells(other))
    with pytest.raises(ValueError, match="cell centred"):
        factorization.solve(Field(jnp.zeros(SMALL.face_shape(0)), (0.0, CENTER, CENTER), SMALL))


def test_factorization_refuses_an_operator_that_is_not_symmetric(monkeypatch):
    """A wall stencil that broke symmetry would invalidate the factorization."""
    import hartmax.poisson as poisson

    def asymmetric(grid, axis, condition):
        operator = assemble_axis_laplacian(grid, axis, condition)
        operator[0, 1] += 1.0
        return operator

    monkeypatch.setattr(poisson, "assemble_axis_laplacian", asymmetric)
    with pytest.raises(ValueError, match="not symmetric under the cell widths"):
        poisson.fast_diagonal_poisson(SMALL, (FIXED, FIXED, FIXED))


@pytest.mark.parametrize(
    ("offset", "conditions", "name"),
    [
        ((0.0, CENTER, CENTER), (WRAPPED, WALL, WRAPPED), "periodic-face"),
        ((CENTER, 0.0, CENTER), (WRAPPED, WALL, WRAPPED), "walled-face"),
        ((CENTER, CENTER, CENTER), (WRAPPED, WALL, WRAPPED), "cell-centred"),
    ],
    ids=["periodic-face", "walled-face", "cell-centred"],
)
def test_the_helmholtz_factorization_inverts_its_operator(offset, conditions, name):
    """A staggered implicit viscous solve, checked against the stencil it factorizes."""
    from hartmax.ops import staggered_laplacian
    from hartmax.poisson import fast_diagonal_helmholtz, free_slice

    del name
    grid = Grid(uniform_faces(4, 0.0, 1.0), geometric_faces(8, -1.0, 1.0, 1.15), uniform_faces(4, -1.0, 1.0))
    coefficient = 0.05
    factorization = fast_diagonal_helmholtz(grid, offset, conditions, shift=1.0, coefficient=coefficient)
    generator = np.random.default_rng(0)
    rhs = Field(jnp.asarray(generator.normal(size=grid.offset_shape(offset))), offset, grid)
    solution = factorization.solve(rhs)
    applied = solution.data - coefficient * staggered_laplacian(solution, conditions).data
    free = tuple(free_slice(grid, axis, offset[axis], conditions[axis]) for axis in range(3))
    residual = np.max(np.abs(np.asarray(applied)[free] - np.asarray(rhs.data)[free]))
    assert residual < 1e-12


def test_the_helmholtz_solve_leaves_prescribed_entries_at_zero():
    """Wall faces are boundary data the caller owns, not unknowns to set."""
    from hartmax.poisson import fast_diagonal_helmholtz

    grid = Grid(uniform_faces(4, 0.0, 1.0), uniform_faces(6, -1.0, 1.0), uniform_faces(4, -1.0, 1.0))
    offset, conditions = (CENTER, 0.0, CENTER), (WRAPPED, WALL, WRAPPED)
    factorization = fast_diagonal_helmholtz(grid, offset, conditions, shift=1.0, coefficient=0.1)
    rhs = Field(jnp.ones(grid.offset_shape(offset)), offset, grid)
    solution = np.asarray(factorization.solve(rhs).data)
    assert np.all(solution[:, 0, :] == 0.0)
    assert np.all(solution[:, -1, :] == 0.0)
    assert np.any(solution[:, 1:-1, :] != 0.0)


def test_the_helmholtz_factorization_validates_its_inputs():
    from hartmax.poisson import fast_diagonal_helmholtz

    grid = Grid(*(uniform_faces(4, 0.0, 1.0) for _ in range(3)))
    with pytest.raises(ValueError, match="one boundary condition per axis"):
        fast_diagonal_helmholtz(grid, (CENTER,) * 3, (WALL, WALL))
    with pytest.raises(ValueError, match="inhomogeneous boundary data"):
        fast_diagonal_helmholtz(grid, (CENTER,) * 3, (BoundaryCondition(DIRICHLET, lower=1.0), WALL, WALL))
    factorization = fast_diagonal_helmholtz(grid, (CENTER,) * 3, (WALL, WALL, WALL))
    with pytest.raises(ValueError, match="match the factorized position"):
        factorization.solve(Field(jnp.zeros(grid.face_shape(0)), (0.0, CENTER, CENTER), grid))


def test_the_helmholtz_factorization_refuses_an_asymmetric_operator(monkeypatch):
    """The same tripwire as the scalar case, for the staggered assembly."""
    import hartmax.poisson as poisson

    grid = Grid(*(uniform_faces(4, 0.0, 1.0) for _ in range(3)))

    original = poisson.assemble_staggered_axis_operator

    def asymmetric(grid_, axis, offset, condition):
        operator = original(grid_, axis, offset, condition)
        operator[0, 1] += 5.0
        return operator

    monkeypatch.setattr(poisson, "assemble_staggered_axis_operator", asymmetric)
    with pytest.raises(ValueError, match="not symmetric under its cell weights"):
        poisson.fast_diagonal_helmholtz(grid, (CENTER,) * 3, (WALL, WALL, WALL))


def test_a_wall_resolving_mesh_still_factorizes():
    """Eight orders of magnitude in the operator is a graded mesh, not a broken stencil."""
    from hartmax.grid import wall_resolving_faces
    from hartmax.poisson import fast_diagonal_poisson

    faces = wall_resolving_faces(48, -1.0, 1.0, layer_thickness=1.0 / 300.0, cells_in_layer=6, max_ratio=1.45)
    grid = Grid(uniform_faces(1, 0.0, 1.0), faces, faces)
    widths = np.diff(faces)
    assert widths.max() / widths.min() > 1.0e3
    factorization = fast_diagonal_poisson(grid, (WRAPPED, WALL, WALL))
    source = _random_cells(grid)
    solved = factorization.solve(source.replace_data(source.data - jnp.mean(source.data)))
    assert bool(jnp.all(jnp.isfinite(solved.data)))


def _polar_grid(radial: int, azimuthal: int, axial: int = 1) -> Grid:
    from hartmax.grid import POLAR

    return Grid(
        uniform_faces(radial, 0.0, 1.0),
        uniform_faces(azimuthal, 0.0, 2.0 * np.pi),
        uniform_faces(axial, 0.0, 1.0),
        geometry=POLAR,
    )


@pytest.mark.parametrize("radial_condition", [FIXED, WALL], ids=["dirichlet", "neumann"])
def test_the_polar_factorization_inverts_its_own_operator(radial_condition):
    """One radial eigendecomposition per azimuthal mode, and the mode zero null space removed."""
    from hartmax.ops import laplacian
    from hartmax.poisson import fast_diagonal_polar_poisson

    grid = _polar_grid(12, 16, 3)
    conditions = (radial_condition, WRAPPED, WRAPPED)
    factorization = fast_diagonal_polar_poisson(grid, conditions)
    volumes = np.asarray(grid.cell_volumes())
    source = np.asarray(_random_cells(grid).data)
    if factorization.singular:
        source = source - (source * volumes).sum() / volumes.sum()
    field = Field(jnp.asarray(source), (CENTER, CENTER, CENTER), grid)
    difference = np.asarray(laplacian(factorization.solve(field), conditions).data) - source
    if factorization.singular:
        difference = difference - (difference * volumes).sum() / volumes.sum()
    assert np.max(np.abs(difference)) / np.max(np.abs(source)) < 1e-11


def test_the_polar_solve_is_second_order_on_a_paraboloid():
    """`lap phi = -4` with `phi(1) = 0` is `1 - r^2`, wall closure and axis included."""
    from hartmax.poisson import fast_diagonal_polar_poisson

    errors = []
    for count in (16, 32, 64):
        grid = _polar_grid(count, 2 * count)
        factorization = fast_diagonal_polar_poisson(grid, (FIXED, WRAPPED, WRAPPED))
        source = Field(jnp.full(grid.shape, -4.0), (CENTER, CENTER, CENTER), grid)
        radius = np.asarray(grid.centers[0])[:, None, None]
        errors.append(float(np.max(np.abs(np.asarray(factorization.solve(source).data) - (1.0 - radius**2)))))
    orders = [np.log2(errors[index] / errors[index + 1]) for index in range(2)]
    assert min(orders) > 1.9, orders


def test_the_polar_factorization_states_what_it_needs():
    from hartmax.poisson import fast_diagonal_polar_poisson

    cartesian = Grid(uniform_faces(4, 0.0, 1.0), uniform_faces(4, 0.0, 1.0), uniform_faces(4, 0.0, 1.0))
    with pytest.raises(ValueError, match="use fast_diagonal_poisson"):
        fast_diagonal_polar_poisson(cartesian, (WALL, WRAPPED, WRAPPED))
    grid = _polar_grid(4, 8)
    with pytest.raises(ValueError, match="azimuth of a polar grid is periodic"):
        fast_diagonal_polar_poisson(grid, (WALL, WALL, WRAPPED))
    from hartmax.grid import POLAR
    from hartmax.poisson import azimuthal_eigenvalues

    stretched = Grid(
        uniform_faces(4, 0.0, 1.0),
        np.array([0.0, 1.0, 3.0, 2.0 * np.pi]),
        uniform_faces(2, 0.0, 1.0),
        geometry=POLAR,
    )
    with pytest.raises(ValueError, match="needs a uniform azimuth"):
        azimuthal_eigenvalues(stretched)


# --- Mixed precision: float32 contractions, float64 residual corrections (D16) ---


def _layer_grid(cells: int, layer: float, axial: int = 4) -> Grid:
    """A duct cross-section resolving a wall layer of ``layer``; 1e-3 at 64 cells is width ratio 2,831."""
    from hartmax.grid import wall_resolving_faces

    faces = wall_resolving_faces(cells, -1.0, 1.0, layer_thickness=layer, cells_in_layer=6, max_ratio=None)
    return Grid(uniform_faces(axial, 0.0, 1.0), faces, faces)


def test_fast_diagonal_bases_are_orthonormal_parity_modes_of_a_symmetric_layer_mesh():
    """Each axis basis is orthonormal to 1e-14, and every mode is even or odd about the duct centre.

    The layer mesh has eigenvalue pairs equal to float64; NumPy 2.5's LAPACK returned a rotated
    pair and the Ha 1000 mixed solve below drifted to 6.4e-10, the Stokes symmetry tests to 7.4e-12.
    """
    for vectors in fast_diagonal_poisson(_layer_grid(64, 1.0e-3), (WRAPPED, WALL, WALL)).vectors:
        assert np.max(np.abs(vectors.T @ vectors - np.eye(len(vectors)))) < 1e-14
        assert np.max(np.abs(np.abs(np.sum(vectors[::-1] * vectors, axis=0)) - 1.0)) < 1e-14


def _relative(candidate, reference) -> float:
    return float(jnp.max(jnp.abs(candidate - reference)) / jnp.max(jnp.abs(reference)))


@pytest.mark.parametrize(("cells", "layer"), [(32, 0.05), (64, 1.0e-3)], ids=["ha20-layer", "ha1000-layer"])
def test_mixed_precision_poisson_reaches_the_float64_solve(true_float32_matmuls, cells, layer):
    """The singular pressure operator of a duct, periodic along it and insulating across."""
    grid, conditions = _layer_grid(cells, layer), (WRAPPED, WALL, WALL)
    rhs = _random_cells(grid, seed=23)
    reference = fast_diagonal_poisson(grid, conditions).solve(rhs)
    mixed = fast_diagonal_poisson(grid, conditions, precision="mixed").solve(rhs)
    assert mixed.dtype == jnp.float64
    assert _relative(mixed.data, reference.data) < 1e-10
    volumes = jnp.asarray(grid.cell_volumes())
    assert abs(float(jnp.sum(volumes * mixed.data))) < 1e-14 * float(jnp.sum(volumes * jnp.abs(mixed.data)))


def test_mixed_precision_is_as_accurate_as_float64_where_float64_is_not_exact(true_float32_matmuls):
    """A 1e-4 layer on 64 cells leaves the float64 solve 1.3e-8 off; mixed lands on its float64 correction."""
    grid, conditions = _layer_grid(64, 1.0e-4), (WRAPPED, WALL, WALL)
    exact = fast_diagonal_poisson(grid, conditions)
    rhs = _random_cells(grid, seed=37)
    first = exact.solve(rhs)
    volumes = jnp.asarray(grid.cell_volumes())
    defect = rhs.data - laplacian(first, conditions).data
    corrected = first.data + exact.solve(rhs.replace_data(defect)).data
    corrected = corrected - jnp.sum(volumes * corrected) / jnp.sum(volumes)
    assert _relative(corrected, first.data) > 1e-9
    mixed = fast_diagonal_poisson(grid, conditions, precision="mixed").solve(rhs)
    assert _relative(mixed.data, corrected) < 1e-12


@pytest.mark.parametrize("component", [0, 1, 2], ids=["u", "v", "w"])
def test_mixed_precision_helmholtz_reaches_the_float64_solve(true_float32_matmuls, component):
    """The implicit viscous solve of each velocity component on the Ha 1000 layer mesh."""
    from hartmax.core3d import velocity_offset
    from hartmax.poisson import fast_diagonal_helmholtz

    grid, conditions = _layer_grid(64, 1.0e-3), (WRAPPED, FIXED, FIXED)
    offset = velocity_offset(component)
    # Ha 20 across y at dt 2e-3: the shift carries the damping of the u and w components.
    settings = dict(shift=1.0 + 2.0e-3 * (0.0 if component == 1 else 400.0), coefficient=2.0e-3)
    rhs = Field(
        jnp.asarray(np.random.default_rng(component).normal(size=grid.offset_shape(offset))), offset, grid
    )
    reference = fast_diagonal_helmholtz(grid, offset, conditions, **settings).solve(rhs)
    mixed = fast_diagonal_helmholtz(grid, offset, conditions, precision="mixed", **settings).solve(rhs)
    assert _relative(mixed.data, reference.data) < 1e-10
    assert np.all(np.asarray(mixed.data)[reference.data == 0.0] == 0.0)


@pytest.mark.parametrize("radial_condition", [WALL, FIXED], ids=["neumann", "dirichlet"])
def test_mixed_precision_polar_poisson_reaches_the_float64_solve(true_float32_matmuls, radial_condition):
    """A pipe section resolving the Ha 1000 layer, singular under the insulating wall."""
    from hartmax.pipe import pipe_grid
    from hartmax.poisson import fast_diagonal_polar_poisson

    grid, conditions = pipe_grid(48, 32, 1000.0), (radial_condition, WRAPPED, WRAPPED)
    rhs = _random_cells(grid, seed=41)
    reference = fast_diagonal_polar_poisson(grid, conditions).solve(rhs)
    mixed = fast_diagonal_polar_poisson(grid, conditions, precision="mixed").solve(rhs)
    assert _relative(mixed.data, reference.data) < 1e-10


def test_mixed_precision_differentiates_like_float64(true_float32_matmuls):
    """Reverse mode runs the transposed corrections, which converge like the forward ones."""
    grid, conditions = _layer_grid(64, 1.0e-3), (WRAPPED, WALL, WALL)
    weights = _random_cells(grid, seed=43).data

    def functional(factorization):
        def value(values):
            return jnp.sum(weights * factorization.solve(Field(values, (CENTER,) * 3, grid)).data ** 2)

        return value

    values = _random_cells(grid, seed=47).data
    reference = jax.grad(functional(fast_diagonal_poisson(grid, conditions)))(values)
    mixed = jax.jit(jax.grad(functional(fast_diagonal_poisson(grid, conditions, precision="mixed"))))(values)
    assert _relative(mixed, reference) < 1e-8


def test_mixed_precision_leaves_float32_states_alone():
    """A float32 right-hand side takes the plain float32 solve, bit for bit."""
    from hartmax.pipe import pipe_grid
    from hartmax.poisson import fast_diagonal_helmholtz, fast_diagonal_polar_poisson

    grid, polar = _layer_grid(24, 0.05), pipe_grid(12, 8, 20.0)
    builders = [
        (lambda **option: fast_diagonal_poisson(grid, (WRAPPED, WALL, WALL), **option), grid, (CENTER,) * 3),
        (
            lambda **option: fast_diagonal_helmholtz(
                grid, (CENTER, 0.0, CENTER), (WRAPPED, FIXED, FIXED), **option
            ),
            grid,
            (CENTER, 0.0, CENTER),
        ),
        (
            lambda **option: fast_diagonal_polar_poisson(polar, (WALL, WRAPPED, WRAPPED), **option),
            polar,
            (CENTER,) * 3,
        ),
    ]
    for build, where, offset in builders:
        data = np.random.default_rng(3).normal(size=where.offset_shape(offset))
        rhs = Field(jnp.asarray(data, dtype=jnp.float32), offset, where)
        state, mixed = build().solve(rhs), build(precision="mixed").solve(rhs)
        assert mixed.dtype == state.dtype
        assert np.array_equal(np.asarray(mixed.data), np.asarray(state.data))


def test_walls_resolved_in_cells_solve_the_dense_conductivity_jump():
    """The Kronecker sum with wall nodes is the five-point operator of the fluid and wall cells together."""
    from hartmax.poisson import fast_diagonal_thin_wall_poisson

    ny, nz = 10, 8
    fy, fz = geometric_faces(ny, -1.0, 1.0, 1.2), uniform_faces(nz, -1.0, 1.0)
    grid = Grid(uniform_faces(1, 0.0, 1.0), fy, fz)
    lower, upper = (5.0, (0.03, 0.04, 0.05)), (0.5, (0.1, 0.1))
    periodic, insulating = BoundaryCondition(PERIODIC), BoundaryCondition(NEUMANN)
    solver = fast_diagonal_thin_wall_poisson(
        grid, (periodic, insulating, insulating), (0.0, 0.0, 0.0), layers=(None, (lower, upper), None)
    )
    volumes = np.diff(fy)[:, None] * np.diff(fz)[None, :]
    rhs = np.random.default_rng(0).standard_normal((ny, nz))
    rhs -= np.sum(rhs * volumes) / np.sum(volumes)
    potential, walls = solver.solve_with_walls(Field(jnp.asarray(rhs[None]), (CENTER,) * 3, grid))
    widths = np.concatenate([lower[1][::-1], np.diff(fy), upper[1]])
    sigma = np.concatenate([[lower[0]] * 3, [1.0] * ny, [upper[0]] * 2])
    rows, hz = widths.size, np.diff(fz)
    matrix = np.zeros((rows * nz, rows * nz))
    for i in range(rows):
        for k in range(nz):
            links = []
            if i + 1 < rows:
                links.append(
                    (
                        (i + 1) * nz + k,
                        hz[k] / (0.5 * widths[i] / sigma[i] + 0.5 * widths[i + 1] / sigma[i + 1]),
                    )
                )
            if k + 1 < nz:
                links.append((i * nz + k + 1, sigma[i] * widths[i] / (0.5 * (hz[k] + hz[k + 1]))))
            for other, link in links:
                for a, b in ((i * nz + k, other), (other, i * nz + k)):
                    matrix[a, a] -= link
                    matrix[a, b] += link
    source = np.zeros((rows, nz))
    source[3 : 3 + ny] = rhs * volumes
    dense = np.linalg.lstsq(matrix, source.ravel(), rcond=None)[0].reshape(rows, nz)
    dense -= np.sum(dense[3 : 3 + ny] * volumes) / np.sum(volumes)
    np.testing.assert_allclose(potential.data[0], dense[3 : 3 + ny], atol=1e-11 * np.max(np.abs(dense)))
    # The reported interface potential carries the series current of the two half cells.
    series = 1.0 / (0.5 * np.diff(fy)[0] + 0.5 * 0.03 / 5.0)
    reported = (walls[1].data[0, 0] - potential.data[0, 0]) / (0.5 * np.diff(fy)[0])
    np.testing.assert_allclose(reported, series * (dense[2] - dense[3]), rtol=1e-10)
    assert walls[0] is None and walls[2] is None
    with pytest.raises(ValueError, match="no thin wall"):
        fast_diagonal_thin_wall_poisson(
            grid, (periodic, insulating, insulating), (0.0, 0.0, 0.1), layers=(None, (lower, None), None)
        )


def test_the_corners_of_walls_of_equal_cells_are_shared_alike():
    """Walls of the same cells on both axes but of different materials: the corner cells' depths tie exactly, and
    every tie goes to the first axis alike, so a mirror-symmetric charge has a mirror-symmetric potential. The
    rounding of the cells' centres split the ties unevenly before."""
    from hartmax.poisson import fast_diagonal_thin_wall_poisson

    grid = Grid(uniform_faces(1, 0.0, 1.0), uniform_faces(6, -1.0, 1.0), uniform_faces(6, -1.0, 1.0))
    periodic, insulating = BoundaryCondition(PERIODIC), BoundaryCondition(NEUMANN)
    hartmann, side = ((4.0, 4.0), (0.1, 0.1)), ((0.5, 0.5), (0.1, 0.1))
    solver = fast_diagonal_thin_wall_poisson(
        grid, (periodic, insulating, insulating), (0.0, 0.0, 0.0), layers=(None, (hartmann,) * 2, (side,) * 2)
    )
    rhs = np.random.default_rng(1).standard_normal((6, 6))
    rhs = rhs + rhs[::-1] + rhs[:, ::-1] + rhs[::-1, ::-1]
    rhs -= rhs.mean()
    potential = np.asarray(solver.solve(Field(jnp.asarray(rhs[None]), (CENTER,) * 3, grid)).data[0])
    scale = 1e-12 * np.max(np.abs(potential))
    np.testing.assert_allclose(potential[::-1], potential, atol=scale)
    np.testing.assert_allclose(potential[:, ::-1], potential, atol=scale)


def test_resolved_walls_on_two_axes_give_each_corner_cell_its_nearer_wall():
    """The Woodbury corner correction against the five-point operator of fluid, walls and corners."""
    from hartmax.poisson import fast_diagonal_thin_wall_poisson

    ny, nz = 10, 8
    fy, fz = geometric_faces(ny, -1.0, 1.0, 1.2), uniform_faces(nz, -1.0, 1.0)
    grid = Grid(uniform_faces(1, 0.0, 0.7), fy, fz)
    walls_y = (((5.0, 0.2, 0.2), (0.03, 0.04, 0.05)), (0.5, (0.1, 0.1)))
    walls_z = ((3.0, (0.05, 0.05)), ((2.0, 0.1), (0.02, 0.06)))
    periodic, insulating = BoundaryCondition(PERIODIC), BoundaryCondition(NEUMANN)
    solver = fast_diagonal_thin_wall_poisson(
        grid, (periodic, insulating, insulating), (0.0, 0.0, 0.0), layers=(None, walls_y, walls_z)
    )
    volumes = np.diff(fy)[:, None] * np.diff(fz)[None, :]
    rhs = np.random.default_rng(0).standard_normal((ny, nz))
    rhs -= np.sum(rhs * volumes) / np.sum(volumes)
    potential = solver.solve(Field(jnp.asarray(rhs[None]), (CENTER,) * 3, grid)).data[0]

    def axis(walls, fluid):
        (low_ratio, low_widths), (high_ratio, high_widths) = walls
        widths = np.concatenate([low_widths[::-1], fluid, high_widths])
        ratios = np.concatenate(
            [
                np.broadcast_to(low_ratio, len(low_widths))[::-1],
                np.ones(fluid.size),
                np.broadcast_to(high_ratio, len(high_widths)),
            ]
        )
        centres = np.cumsum(widths) - 0.5 * widths
        lower, upper = (
            centres[len(low_widths)] - 0.5 * fluid[0],
            centres[-len(high_widths) - 1] + 0.5 * fluid[-1],
        )
        depth = np.maximum(lower - centres, 0.0) + np.maximum(centres - upper, 0.0)
        return widths, ratios, depth, len(low_widths)

    hy, sy, dy, ly = axis(walls_y, np.diff(fy))
    hz, sz, dz, lz = axis(walls_z, np.diff(fz))
    wy, wz = dy[:, None] > 0, dz[None, :] > 0
    nearer = dy[:, None] <= dz[None, :] + 1e-9 * np.maximum(dy[:, None], dz[None, :])  # ties to y, as built
    sigma = np.where(wy & wz, np.where(nearer, sy[:, None], sz[None, :]), 1.0)
    sigma = np.where(wy & ~wz, sy[:, None], np.where(wz & ~wy, sz[None, :], sigma))
    rows, columns = hy.size, hz.size
    matrix = np.zeros((rows * columns, rows * columns))
    for i in range(rows):
        for k in range(columns):
            for j, m, area, h0, h1 in (
                (i + 1, k, hz[k], hy[i], hy[min(i + 1, rows - 1)]),
                (i, k + 1, hy[i], hz[k], hz[min(k + 1, columns - 1)]),
            ):
                if j < rows and m < columns:
                    link = area / (0.5 * h0 / sigma[i, k] + 0.5 * h1 / sigma[j, m])
                    for a, b in ((i * columns + k, j * columns + m), (j * columns + m, i * columns + k)):
                        matrix[a, a] -= link
                        matrix[a, b] += link
    source = np.zeros((rows, columns))
    source[ly : ly + ny, lz : lz + nz] = rhs * volumes
    dense = np.linalg.lstsq(matrix, source.ravel(), rcond=None)[0].reshape(rows, columns)[
        ly : ly + ny, lz : lz + nz
    ]
    dense -= np.sum(dense * volumes) / np.sum(volumes)
    np.testing.assert_allclose(potential, dense, atol=1e-12 * np.max(np.abs(dense)))


def test_the_solves_carry_no_cell_sized_constants():
    """H0.3: reciprocal eigenvalue sums and weights are formed in the trace from one-dimensional vectors."""
    import re

    from hartmax.core3d import ChannelProblem, advance

    n = 24
    grid = Grid(uniform_faces(n, 0.0, 1.0), tanh_faces(n, -1.0, 1.0, 1.4), tanh_faces(n, -1.0, 1.0, 1.4))
    problem = ChannelProblem(grid=grid, conditions=(WRAPPED, WALL, WALL), magnetic_field=(0.0, 5.0, 0.0))
    text = jax.jit(lambda: advance(problem, 2, viscous=problem.viscous_factorizations()).velocity[0].data)
    text = text.lower().as_text()
    sizes = [
        int(np.prod([int(d) for d in shape.split("x")]))
        for shape in re.findall(r'dense<[\["][^\n]*>\s*:\s*tensor<([\dx]+)x', text)
    ]
    assert sizes and max(sizes) < n**3 // 2


def _wall_grid():
    return Grid(uniform_faces(1, 0.0, 1.0), geometric_faces(10, -1.0, 1.0, 1.2), uniform_faces(8, -1.0, 1.0))


def _compatible(grid, seed=0):
    volumes = grid.cell_volumes()
    data = np.random.default_rng(seed).standard_normal(grid.shape)
    return Field(jnp.asarray(data - np.sum(data * volumes) / np.sum(volumes)), (CENTER,) * 3, grid)


def test_a_wall_operator_assembled_in_the_trace_is_the_host_operator():
    from hartmax.poisson import assemble_thick_wall_operator, assemble_thin_wall_operator

    grid = _wall_grid()
    thin = assemble_thin_wall_operator(grid, 1, (0.05, 0.05))
    traced = jax.jit(lambda c: assemble_thin_wall_operator(grid, 1, (c, c)))(0.05)
    assert all(np.array_equal(a, b) for a, b in zip(thin, traced, strict=True))
    layers = ((5.0, (0.03, 0.04, 0.05)), (0.5, (0.1, 0.1)))
    host = assemble_thick_wall_operator(grid, 1, layers)
    traced = jax.jit(lambda r, w: assemble_thick_wall_operator(grid, 1, ((r[0], w[0]), (r[1], w[1]))))(
        (5.0, 0.5), (jnp.array([0.03, 0.04, 0.05]), jnp.array([0.1, 0.1]))
    )
    for a, b in zip(host[:2], traced[:2], strict=True):
        np.testing.assert_allclose(b, a, rtol=1e-15, atol=0.0)  # XLA fuses one product: one rounding at most
    np.testing.assert_allclose(traced[2], host[2], rtol=1e-15)
    for wall in (-0.05, 0.0):
        with pytest.raises(ValueError, match="positive"):
            jax.grad(lambda c: assemble_thin_wall_operator(grid, 1, (c, 0.05))[0].sum())(wall)


@pytest.mark.parametrize("precision", ["state", "mixed"])
@pytest.mark.parametrize("walls", [(0.0, 0.05, 0.0), (0.0, 0.05, 0.2)])
def test_a_traced_wall_factorization_solves_as_the_host_one_and_differentiates_implicitly(walls, precision):
    """The potential of walls built in the trace: the host solve to 1e-11, the derivative against differences."""
    from hartmax.poisson import fast_diagonal_thin_wall_poisson

    grid = _wall_grid()
    conditions = (BoundaryCondition(PERIODIC), WALL, WALL)
    rhs = _compatible(grid)

    def potential(c):
        built = fast_diagonal_thin_wall_poisson(
            grid, conditions, (0.0, c, walls[2]), precision=precision, layers=None
        )
        return built.solve_with_walls(rhs)[0].data

    expected = fast_diagonal_thin_wall_poisson(grid, conditions, walls, precision=precision)
    expected = expected.solve_with_walls(rhs)[0].data
    scale = float(jnp.max(jnp.abs(expected)))
    assert float(jnp.max(jnp.abs(jax.jit(potential)(walls[1]) - expected))) <= 1e-11 * scale
    weight = jax.random.normal(jax.random.PRNGKey(1), grid.shape)

    def objective(c):
        return jnp.sum(weight * potential(c))

    slope = jax.grad(objective)(walls[1])
    assert float(jax.jvp(objective, (walls[1],), (1.0,))[1]) == pytest.approx(float(slope), rel=1e-10)
    step = 1e-3 * walls[1]
    central = (objective(walls[1] + step) - objective(walls[1] - step)) / (2 * step)
    assert float(slope) == pytest.approx(float(central), rel=2e-5)


def test_a_wall_factorization_is_a_pytree_that_crosses_jit_and_vmap():
    from hartmax.poisson import fast_diagonal_thin_wall_poisson

    grid = _wall_grid()
    conditions = (BoundaryCondition(PERIODIC), WALL, WALL)
    rhs = _compatible(grid)
    built = jax.jit(lambda c: fast_diagonal_thin_wall_poisson(grid, conditions, (0.0, c, 0.0)))(0.05)
    leaves, tree = jax.tree.flatten(built)
    again = jax.tree.unflatten(tree, leaves)
    assert again.pads == built.pads and again.grid == grid
    solve = jax.jit(lambda factorization: factorization.solve_with_walls(rhs)[0].data)
    host = fast_diagonal_thin_wall_poisson(grid, conditions, (0.0, 0.05, 0.0)).solve(rhs).data
    assert float(jnp.max(jnp.abs(solve(built) - host))) <= 1e-11 * float(jnp.max(jnp.abs(host)))
    sweep = jax.vmap(
        lambda c: fast_diagonal_thin_wall_poisson(grid, conditions, (0.0, c, 0.0)).solve(rhs).data
    )
    swept = sweep(jnp.array([0.05, 0.5]))
    assert float(jnp.max(jnp.abs(swept[0] - host))) <= 1e-11 * float(jnp.max(jnp.abs(host)))
    assert float(jnp.max(jnp.abs(swept[1] - swept[0]))) > 1e-3 * float(jnp.max(jnp.abs(host)))


def test_two_resolved_walls_refuse_traced_parameters_and_the_insulating_wall_takes_no_node():
    from hartmax.poisson import fast_diagonal_thin_wall_poisson

    grid = Grid(uniform_faces(1, 0.0, 1.0), geometric_faces(6, -1.0, 1.0, 1.2), uniform_faces(6, -1.0, 1.0))
    conditions = (BoundaryCondition(PERIODIC), WALL, WALL)

    def build(ratio):
        walls = ((ratio, (0.1, 0.1)), None)
        return fast_diagonal_thin_wall_poisson(grid, conditions, (0.0,) * 3, layers=(None, walls, walls))

    with pytest.raises(NotImplementedError, match="two axes"):
        jax.jit(build)(2.0)
    assert build(2.0).corner_fix is not None


def test_periodic_slab_factors():
    from dataclasses import replace

    from hartmax import core3d as c

    mesh = jax.sharding.Mesh(np.array(jax.devices()), ("x",))
    base = c.duct_problem(hartmann=20.0, cells=24, wall_conductance=0.1, advection="central")
    grid = Grid(uniform_faces(10 * mesh.size, 0.0, 1.0), base.grid.y_faces, base.grid.z_faces)
    base = replace(base, grid=grid, dt=0.0025)
    split = replace(base, x_mesh=mesh)

    def factors(p):
        grid35 = Grid(grid.x_faces, uniform_faces(5, 0.0, 1.0), uniform_faces(7, 0.0, 1.0))
        odd = replace(p, grid=grid35).factorization()
        return (*p.viscous_factorizations(c.RK3)[0], p.factorization(), p.potential_factorization(), odd)

    rng = np.random.default_rng(402)
    for reference, solver in zip(factors(base), factors(split), strict=True):
        assert solver.x_mesh is mesh
        rhs = jnp.asarray(rng.standard_normal(tuple(len(v) for v in solver.values)))
        result = jax.jit(solver._direct)(rhs)
        np.testing.assert_allclose(result, reference._direct(rhs), atol=1e-11, rtol=1e-11)
        assert all(shard.data.shape[0] == 10 for shard in result.addressable_shards)
    with pytest.raises(ValueError, match="float64"):
        solver._direct(rhs.astype(jnp.float32))
    with pytest.raises(ValueError, match="mesh named x"):
        replace(solver, x_mesh=jax.sharding.Mesh(mesh.devices, ("z",)))._direct(rhs)

    velocity = c.zero_velocity(base)
    data = rng.standard_normal(velocity[0].data.shape) * 1e-3
    data[-1] = data[0]
    initial = c.project((velocity[0].replace_data(jnp.asarray(data)), *velocity[1:]), base)[0]

    def energy(wall):
        _, current, _ = c.face_currents(initial, split.with_walls((0.0, wall, 0.0)))
        return jnp.sum(current[1].data ** 2)

    h = 1e-5
    fd = (energy(0.1 + h) - energy(0.1 - h)) / (2 * h)
    np.testing.assert_allclose(jax.jit(jax.grad(energy))(0.1), fd, rtol=1e-6, equal_nan=False)

    def advance(p):
        return c.advance(p, 1, initial, viscous=p.viscous_factorizations(c.RK3), scheme=c.RK3)

    stock, slabs = advance(base), advance(split)
    for left, right in zip(stock.velocity, slabs.velocity, strict=True):
        np.testing.assert_allclose(left.data, right.data, rtol=0, atol=1e-11, equal_nan=False)
    np.testing.assert_array_equal(slabs.velocity[0].data[0], slabs.velocity[0].data[-1])
    np.testing.assert_allclose(stock.pressure.data, slabs.pressure.data, rtol=0, atol=1e-10, equal_nan=False)

    def loss(p, scale):
        return jnp.sum(c.advance(p, 1, initial, scheme=c.RK3, field_scale=scale).velocity[0].data[:-1] ** 2)

    fd = (loss(base, 1 + h) - loss(base, 1 - h)) / (2 * h)
    assert abs(fd) > 1e-12
    np.testing.assert_allclose(jax.grad(lambda s: loss(split, s))(1.0), fd, rtol=1e-6, equal_nan=False)


def _fourier_schur_setup(nx: int, cells: int = 24, mesh=None):
    from dataclasses import replace

    from hartmax import core3d as c

    base = c.duct_problem(hartmann=20.0, cells=cells, wall_conductance=0.1, advection="central")
    grid = Grid(uniform_faces(nx, 0.0, 1.0), base.grid.y_faces, base.grid.z_faces)
    base = replace(base, grid=grid, dt=2.5e-4)
    rng = np.random.default_rng(402)
    velocity = c.zero_velocity(base)
    data = rng.standard_normal(velocity[0].data.shape) * 1e-3
    data[-1] = data[0]
    initial = c.project((velocity[0].replace_data(jnp.asarray(data)), *velocity[1:]), base)[0]
    fourier = replace(base, x_mesh=mesh, fourier_schur=True)
    return base, fourier, initial


def test_fourier_schur_parity_x0_and_padding():
    """Opt-in x-Fourier Schur matches 3-D PCG with x0=None, explicit x0, and non-divisible yz padding."""
    from dataclasses import replace

    from hartmax import core3d as c

    devs = jax.devices()
    mesh = jax.sharding.Mesh(np.array(devs), ("x",))
    # cells=25 -> ny*nz = 625 is not divisible by 2 or 3, exercising the all_to_all padding path.
    base, fourier_n, initial = _fourier_schur_setup(8 * mesh.size, cells=25, mesh=mesh)
    fourier_1 = replace(base, fourier_schur=True)

    def run(p):
        return c.advance(p, 2, initial, viscous=p.viscous_factorizations(c.RK3), scheme=c.RK3)

    ref, f1, fn = run(base), run(fourier_1), run(fourier_n)
    for out in (f1, fn):
        assert bool(jnp.all(out.finite))
        for left, right in zip(ref.velocity, out.velocity, strict=True):
            np.testing.assert_allclose(left.data, right.data, rtol=1e-11, atol=1e-12, equal_nan=False)
        np.testing.assert_allclose(
            ref.pressure.data, out.pressure.data, rtol=1e-10, atol=1e-11, equal_nan=False
        )

    # Direct stage solve with explicit nonzero x0 warm start.
    visc_b = base.viscous_factorizations(c.RK3)[0]
    visc_n = fourier_n.viscous_factorizations(c.RK3)[0]
    dt, imp = float(base.dt), c.RK3.implicit[0]
    shifts = tuple(1.0 + imp * dt * r for r in base.implicit_damping_rates)
    coeff = imp * dt * float(base.viscosity)
    _, _, _, solve_ref = c._stage(base.grid, base.conditions, base.pressure_conditions, shifts, coeff, visc_b)
    _, _, _, solve_fn = c._stage(
        fourier_n.grid, fourier_n.conditions, fourier_n.pressure_conditions, shifts, coeff, visc_n, True
    )
    rng = np.random.default_rng(7)
    rhs = jnp.asarray(rng.standard_normal(base.grid.shape), dtype=jnp.float64)
    rhs = rhs - jnp.mean(rhs)
    x0 = jnp.asarray(rng.standard_normal(base.grid.shape), dtype=jnp.float64) * 1e-2
    q_ref, info_ref = solve_ref(rhs, x0=x0, rtol=1e-12)
    q_fn, info_fn = solve_fn(rhs, x0=x0, rtol=1e-12)
    assert bool(info_fn.converged) and int(info_fn.status) == int(info_ref.status)
    np.testing.assert_allclose(q_fn, q_ref, rtol=1e-10, atol=1e-11, equal_nan=False)


def test_fourier_schur_grad():
    """Implicit reverse-mode derivative through x-Fourier Schur matches finite differences."""
    from hartmax import core3d as c

    mesh = jax.sharding.Mesh(np.array(jax.devices()), ("x",))
    base, fourier_n, initial = _fourier_schur_setup(8 * mesh.size, cells=24, mesh=mesh)

    def loss(p, scale):
        return jnp.sum(
            c.advance(p, 1, initial, viscous=p.viscous_factorizations(c.RK3), scheme=c.RK3, field_scale=scale)
            .velocity[0]
            .data[:-1]
            ** 2
        )

    h = 1e-5
    fd = (loss(base, 1.0 + h) - loss(base, 1.0 - h)) / (2 * h)
    np.testing.assert_allclose(jax.jit(jax.grad(lambda s: loss(fourier_n, s)))(1.0), fd, rtol=1e-6)


def test_fourier_schur_validation_and_failure_contract():
    """Invalid grids/configurations raise ValueError, and non-convergence returns NaN + failure status."""
    from dataclasses import replace

    import solvax

    from hartmax import core3d as c

    mesh = jax.sharding.Mesh(np.array(jax.devices()), ("x",))
    base, fourier_n, initial = _fourier_schur_setup(8 * mesh.size, cells=24, mesh=mesh)
    fourier_1 = replace(base, fourier_schur=True)
    grid = base.grid

    nonuniform = np.cumsum(np.array([0.0, 0.1, 0.2, 0.3, 0.4]))
    with pytest.raises(ValueError, match="uniform x"):
        replace(base, grid=Grid(nonuniform, grid.y_faces, grid.z_faces), fourier_schur=True)
    with pytest.raises(ValueError, match="even"):
        replace(base, grid=Grid(uniform_faces(5, 0.0, 1.0), grid.y_faces, grid.z_faces), fourier_schur=True)
    with pytest.raises(ValueError, match="viscous"):
        c.advance(fourier_1, 1, initial, viscous=None, scheme=c.RK3)

    # Non-converged solve must match the default failure contract: NaN output, converged=False, MAX_ITERATIONS.
    visc_n = fourier_n.viscous_factorizations(c.RK3)[0]
    dt, imp = float(base.dt), c.RK3.implicit[0]
    shifts = tuple(1.0 + imp * dt * r for r in base.implicit_damping_rates)
    coeff = imp * dt * float(base.viscosity)
    kinds = [sc.kind for sc in base.pressure_conditions]
    schur = solvax.fast_diagonal_schur(grid.widths, kinds, shifts, coeff)
    rhs = jnp.asarray(np.random.default_rng(13).standard_normal(grid.shape), dtype=jnp.float64)
    q_fail, info_fail = c._fourier_schur_solve(
        grid, base.pressure_conditions, schur, visc_n, shifts, coeff, rhs, 1e-12, None, max_steps=1
    )
    from solvax.pcg import MAX_ITERATIONS

    assert not bool(info_fail.converged)
    assert int(info_fail.status) == int(MAX_ITERATIONS)
    assert bool(jnp.all(jnp.isnan(q_fail)))


def test_fourier_schur_uniform_x_rhs():
    """A right-hand side uniform in x (k>=1 zero or round-off) converges with CONVERGED and no NaN."""
    from dataclasses import replace

    from solvax.pcg import CONVERGED

    from hartmax import core3d as c

    mesh = jax.sharding.Mesh(np.array(jax.devices()), ("x",))
    base, _, _ = _fourier_schur_setup(8 * mesh.size, cells=24, mesh=mesh)
    nx, ny, nz = base.grid.shape
    rng = np.random.default_rng(99)
    rhs_unif = jnp.broadcast_to(jnp.asarray(rng.standard_normal((ny, nz)))[None], (nx, ny, nz))
    rhs_roundoff = rhs_unif + jnp.asarray(rng.standard_normal((nx, ny, nz)) * 1e-16)
    x0 = jnp.asarray(rng.standard_normal((nx, ny, nz)) * 1e-2)

    dt, imp = float(base.dt), c.RK3.implicit[0]
    shifts = tuple(1.0 + imp * dt * r for r in base.implicit_damping_rates)
    coeff = imp * dt * float(base.viscosity)
    _, _, _, solve_ref = c._stage(
        base.grid,
        base.conditions,
        base.pressure_conditions,
        shifts,
        coeff,
        base.viscous_factorizations(c.RK3)[0],
    )

    for m in (None, mesh):
        p = replace(base, x_mesh=m, fourier_schur=True)
        _, _, _, solve_r2 = c._stage(
            p.grid,
            p.conditions,
            p.pressure_conditions,
            shifts,
            coeff,
            p.viscous_factorizations(c.RK3)[0],
            True,
        )
        for rhs_in in (rhs_unif, rhs_roundoff):
            for x0_in in (None, x0):
                q_ref, _ = solve_ref(rhs_in, x0=x0_in, rtol=1e-12)
                q_r2, info = solve_r2(rhs_in, x0=x0_in, rtol=1e-12)
                assert bool(info.converged) and int(info.status) == int(CONVERGED)
                assert bool(jnp.all(jnp.isfinite(q_r2)))
                np.testing.assert_allclose(q_r2, q_ref, rtol=1e-10, atol=1e-11, equal_nan=False)
