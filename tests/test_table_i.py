"""Smolentsev et al. 2015 Table I solved on the staggered core, not only stored.

Table I lists the flow rate of a square duct for unit ``-dP/dx`` with half-width,
density, viscosity and conductivity one, which is the normalisation of
``duct_problem``: the flow rate is the area integral of the axial velocity. A1 is
Shercliff's insulating duct and A2 is Hunt's duct with conducting Hartmann walls
(c 0.01) and insulating side walls. Every row, Ha 500 to 15,000, is gated against
the analytic column the package ships (validation row 27).
"""

import tomllib
from importlib.resources import files

import numpy as np
import pytest

import hartmax
from validation.gci import TABLE_I_MESHES, TABLE_I_RATIO, grid_convergence, table_i_flow_rate
from validation.shercliff import quadrant_flow_rate, series_flow_rate

pytestmark = pytest.mark.validation

_TABLE = tomllib.loads(
    files("hartmax").joinpath("data/benchmarks/references/samper-table-i.toml").read_text(encoding="utf-8")
)
ROWS = {
    ("A1" if case["hartmann_wall_conductance"] == 0.0 else "A2", case["hartmann_number"]): case
    for case in _TABLE["cases"]
}


def test_the_grid_convergence_index_reproduces_celik_2008_table_1():
    """Celik et al. 2008, Table 1, phi_p (N 18,000 / 8,000 / 4,500 on a 2-D mesh, so r 1.5 and 4/3).

    The paper gives p 1.53, phi_ext 6.1685, e_a 1.5 %, e_ext 1.7 % and GCI_fine 2.2 %.
    """
    result = grid_convergence(5.863, 5.972, 6.063, 1.5, 4.0 / 3.0)
    assert result.monotone
    assert round(result.order, 2) == 1.53
    assert round(result.extrapolated, 4) == 6.1685
    assert (round(100 * result.relative_change, 1), round(100 * result.extrapolated_error, 1)) == (1.5, 1.7)
    assert round(100 * result.gci_fine, 1) == 2.2
    # Equal ratios solve in closed form.
    exact = grid_convergence(1.0 + 4.0, 1.0 + 1.0, 1.0 + 0.25, 2.0)
    assert exact.order == pytest.approx(2.0, abs=1e-12)
    assert exact.extrapolated == pytest.approx(1.0, abs=1e-12)


# Richardson value minus the table, relative, measured in float64 on macOS arm64 and Linux x86-64 (the same to
# 3 digits except A2 at Ha 15,000: 5.20e-5 on macOS, 4.84e-5 on Linux; the larger is kept); the gate is 1.5 times it. The table's own four digits round at 6.5e-5 to 3.6e-4.
RICHARDSON_OFFSET = {
    ("A1", 500): 1.46e-5,
    ("A2", 500): 2.22e-4,
    ("A1", 5000): 1.38e-5,
    ("A2", 5000): 1.99e-4,
    ("A1", 10000): 1.40e-4,
    ("A2", 10000): 8.61e-5,
    ("A1", 15000): 1.46e-5,
    ("A2", 15000): 5.20e-5,
}


# Ha 500 runs on pull requests. The higher rows take 15-35 s each from a cold cache,
# more than the channel shard's pull-request budget leaves, so they run on main.
@pytest.mark.parametrize(
    "row, hartmann",
    [
        pytest.param(row, hartmann, marks=() if hartmann == 500 else pytest.mark.slow)
        for row, hartmann in sorted(ROWS, key=lambda key: (key[1], key[0]))
    ],
)
def test_table_i_converges_at_second_order_to_the_analytic_flow_rate(row, hartmann):
    """Three meshes give the observed order and a Richardson value to compare with Table I.

    Measured (Python 3.13, JAX 0.12.1), the error of the finest mesh is 0.16-0.43 %, the
    observed order 1.96-2.02 and the Richardson value within 1.4e-5 to 2.2e-4 of the
    table, gated at 1.5 times each row's offset (row 27 asked only for 1e-3 up to
    Ha 5,000 and 5e-3 above). A1 at Ha 15,000 needs the Neumann null
    eigenvalue held at exactly zero (#183): with the computed one, which carries
    round-off, the finest mesh reads -0.65 % and 128:16:64:8 +3.16 %.
    """
    case = ROWS[(row, hartmann)]
    reference = case["analytical_flow_rate"]
    rates = [
        table_i_flow_rate(hartmann, case["hartmann_wall_conductance"], *mesh)
        for mesh in TABLE_I_MESHES.get(hartmann, TABLE_I_MESHES["high"])
    ]
    errors = [(rate - reference) / reference for rate in rates]
    # The discretisation overestimates the flow rate and approaches it monotonically.
    assert errors[0] > errors[1] > errors[2] > 0.0
    convergence = grid_convergence(*rates, TABLE_I_RATIO)
    assert 1.8 < convergence.order < 2.2
    assert abs(convergence.extrapolated - reference) / reference < 1.5 * RICHARDSON_OFFSET[(row, hartmann)]
    # The analytic value lies inside the fine mesh's uncertainty band (Celik 2008, safety factor 1.25).
    assert abs(rates[2] - reference) / reference < convergence.gci_fine


def test_shercliffs_and_hunts_series_give_table_i_and_the_spectral_solve():
    """The exact-in-y series meets the analytic column within its rounding and the spectral solve to its convergence.

    Seven rows round to the series; A1 at Ha 10,000 is 3.96556e-4, printed 3.965e-4 (0.56 of the last digit).
    """
    for (row, hartmann), case in ROWS.items():
        table, wall = case["analytical_flow_rate"], case["hartmann_wall_conductance"]
        digit = 10.0 ** (np.floor(np.log10(table)) - 3)
        offset = abs(4.0 * series_flow_rate(hartmann, hartmann_wall=wall) - table) / digit
        assert offset < (0.6 if (row, hartmann) == ("A1", 10000) else 0.5), (row, hartmann, offset)
    # Ha 500 on 48 points: Shercliff 1.6e-8 apart (64 points the same); Hunt's spectral value rises to the series
    # from below, 1.1e-5 and 3.5e-6 short on 48 and 64 points.
    for wall, gap in ((0.0, 2.1e-8), (0.01, 1.4e-5)):
        series, spectral = (f(500.0, hartmann_wall=wall) for f in (series_flow_rate, quadrant_flow_rate))
        assert abs(series / spectral - 1.0) < gap


# Default `hartmax.duct` meshes (max(6, cells // 8) cells per layer): the flow-rate error against the series at 48
# cells, measured in float64 (the same to 6e-12 on a CPU and a GPU). Each is gated within 0.7 to 1.3 times its value.
_DEFAULT_DUCT = {
    ("A1", 500): 9.803e-3,
    ("A2", 500): 3.358e-3,
    ("A1", 5000): 1.570e-2,
    ("A2", 5000): 6.727e-3,
    ("A1", 10000): 1.789e-2,
    ("A2", 10000): 9.707e-3,
    ("A1", 15000): 1.926e-2,
    ("A2", 15000): 1.201e-2,
}


@pytest.mark.parametrize(("row", "hartmann"), sorted(_DEFAULT_DUCT, key=lambda key: (key[1], key[0])))
def test_the_default_duct_meets_table_i_at_its_measured_error(row, hartmann):
    """``hartmax.duct`` at 48 cells overestimates the exact flow rate by its measured discretisation error."""
    wall = ROWS[(row, hartmann)]["hartmann_wall_conductance"]
    found = float(hartmax.solve(hartmax.duct(hartmann, 48, wall_conductance=wall)).flow_rate)
    error = found / (4.0 * series_flow_rate(hartmann, hartmann_wall=wall)) - 1.0
    assert 0.7 < error / _DEFAULT_DUCT[(row, hartmann)] < 1.3, error


def test_refining_cells_alone_converges_at_second_order():
    """Shercliff, Ha 100: the default meshes are 0.698 % and 0.174 % off at 48 and 96 cells (order 2.00).

    Six cells per layer at any count stall at the layer's own error: 3.8, 0.70, 0.43 and 0.35 % at 24 to 192 cells.
    """
    exact = 4.0 * series_flow_rate(100.0)
    coarse, fine, held = (
        float(hartmax.solve(hartmax.duct(100.0, cells, cells_in_layer=layer)).flow_rate) / exact - 1.0
        for cells, layer in ((48, None), (96, None), (96, 6))
    )
    assert 1.9 < np.log2(coarse / fine) < 2.1
    assert 0.7 < fine / 1.744e-3 < 1.3 and held > 2.0 * fine


# Ni, Munipalli, Huang, Morley and Abdou 2007 Part I (J. Comput. Phys. 227, 174): their published tables.
#
# Section 4 of the paper validates its consistent and conservative current scheme on
# fully developed duct flow. HARTMAX's staggered scheme conserves charge exactly, so it
# is a different scheme with the same property, and the paper's numbers are a
# code-to-code band, not an exact target. Three anchors, all run from the paper's data:
#
# * Table 2: mass flow rate of Shercliff's duct (insulating walls) at Ha 50, 500 and
#   1000 on three meshes of 38^2, 46^2 and 62^2 cells (4, 8 and 16 cells across 2/Ha
#   and 2/sqrt(Ha), 30 in the core), the pressure gradient chosen so that the exact
#   rate is 4. HARTMAX meshes follow that recipe with ``wall_resolving_faces``; the
#   paper does not give the stretching, so the match is of layer resolution.
# * Tables 3 and 4: the analytic pressure gradient of Hunt's duct (Ha 300, c 0.1 and
#   Ha 500, c 0.05, Hartmann walls conducting), quoted as ``Re * dp/dx``. The
#   independent spectral solve of ``validation.shercliff`` is compared with them.
# * Table 3's own 3-D error, 0.06 %, is not reproduced at 47^2: see the documentation.

# Table 2, Mesh-1 to Mesh-3: 38^2, 46^2 and 62^2 cells (4, 8 and 16 layer cells), coarse to fine.
NI_TABLE_2 = {
    50: (4.13534, 4.03574, 4.01075),
    500: (4.14244, 4.04400, 4.01862),
    1000: (4.13525, 4.03927, 4.01476),
}
# HARTMAX's error on those meshes, measured on macOS arm64 and Linux x86-64; the gate is 1.3 times it.
TABLE_2_ERROR = {
    50: (2.680e-2, 7.712e-3, 3.503e-3),
    500: (2.581e-2, 1.070e-2, 8.603e-3),
    1000: (2.632e-2, 1.254e-2, 1.080e-2),
}
# Tables 3 and 4: Re x analytic pressure gradient, equal in every column of a table.
NI_TABLE_3_4 = {(300, 0.1): 5854.302, (500, 0.05): 9531.4475}


@pytest.mark.parametrize("hartmann", [50, 500, 1000])
def test_table_2_flow_rates_of_shercliffs_duct_on_the_papers_layer_resolutions(hartmann):
    """HARTMAX errors are 0.35-2.7 % and monotone, below Ni's on the coarsest mesh and within 1.4x on the middle one.

    Each error is gated at 1.3 times its measured value, which a band of Ni's errors (0.72-2.9x) could not see.
    Measured (error of the flow rate, HARTMAX against Ni): Ha 50 2.7/3.4, 0.77/0.89, 0.35/0.27 %;
    Ha 500 2.6/3.6, 1.1/1.1, 0.86/0.47 %; Ha 1000 2.6/3.4, 1.3/0.98, 1.1/0.37 %.
    """
    reference = quadrant_flow_rate(hartmann)
    ours, theirs = [], []
    for layer_cells, published in zip((4, 8, 16), NI_TABLE_2[hartmann], strict=True):
        count = 30 + 2 * layer_cells
        rate = table_i_flow_rate(hartmann, 0.0, count, layer_cells, count, layer_cells, 2.0) / reference
        ours.append(rate / 4.0 - 1.0)
        theirs.append(published / 4.0 - 1.0)
    assert ours[0] > ours[1] > ours[2] > 0.0
    assert ours[0] < theirs[0] and ours[1] < 1.4 * theirs[1]
    assert all(mine < 1.3 * measured for mine, measured in zip(ours, TABLE_2_ERROR[hartmann], strict=True))


@pytest.mark.parametrize(("hartmann", "wall"), sorted(NI_TABLE_3_4))
def test_tables_3_and_4_analytic_pressure_gradient_of_hunts_duct(hartmann, wall):
    """The paper's analytic ``Re dp/dx`` agrees with the independent spectral solve to 6e-4.

    Measured: the spectral values are 5857.20 and 9535.10 (converged to 1e-5 with 80 points),
    against Ni's 5854.302 and 9531.4475: +4.9e-4 and +4.2e-4. These are the size of Ni's own
    reported 3-D errors (0.016-0.075 %), so their error is partly the reference.
    """
    # With unit mean velocity the dimensionless gradient is 1 / (flow rate per unit forcing / area).
    spectral = 1.0 / quadrant_flow_rate(hartmann, 64, hartmann_wall=wall)
    assert spectral / NI_TABLE_3_4[(hartmann, wall)] - 1.0 == pytest.approx(4.5e-4, abs=2e-4)
