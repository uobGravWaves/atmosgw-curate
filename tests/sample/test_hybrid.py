"""Column-dependent vertical coordinates: hybrid levels and a stored pressure.

The reference operator (relation S-R7): interpolate vertically within each of the
four columns of the horizontal stencil at the node's pressure (linear in log
pressure between that column's two bracketing levels), then combine the four
column values with the bilinear weights. Tolerances:

- closed-form comparisons: 1e-9 K. The field is exactly linear in log
  pressure within each column, so the operator has an exact value; the
  computed one differs by rounding of sums of a few thousand products of
  values near 250 K (about 1e-13 K), and 1e-9 K is 1e4 times that and far below
  the margins by which the wrong operators differ (stated where used);
- method against method: 1e-10 K (as test_methods.py), fractions 1e-12.
"""

import numpy as np
import pytest
from builders import make_obs
from test_methods import F_TOL, NODES, T_TOL, assert_same, characterisation

from atmosgw.curate.atmosphere import height_to_pressure, pressure_to_height
from atmosgw.sample.blob import make_template, place_nodes
from atmosgw.sample.engine import sample_direct, sample_factored
from atmosgw.sample.fields import GriddedField, HybridLevels, StoredPressure
from atmosgw.sample.plan import make_plan
from atmosgw.sample.weights import EXCEPTION, SEPARABLE, apply_weights, build_weights

A = np.array([0.05, 0.12, 0.3, 0.7, 1.4, 2.5, 4.0, 6.0, 9.0, 13.0, 18.0, 25.0,
              33.0, 40.0])
B = np.array([0.0, 0.0, 0.0, 0.0, 0.002, 0.004, 0.006, 0.008, 0.010, 0.012,
              0.014, 0.016, 0.018, 0.02])
LON = np.arange(-30.0, 10.1, 2.5)
LAT = np.arange(30.0, 70.1, 2.5)
# surface pressure: a checkerboard, 550 or 1050 hPa in neighbouring columns, so
# the pressure of a level differs strongly between the columns of a stencil
JJ, II = np.meshgrid(np.arange(LAT.size), np.arange(LON.size), indexing="ij")
PS = 800.0 + 250.0 * (-1.0) ** (II + JJ)


def column_pressure(ps):
    """(level, lat, lon) pressure of the test levels for surface pressure ps."""
    return A[:, None, None] + B[:, None, None] * ps[None, :, :]


def alpha_beta():
    """Column-dependent intercept (K) and slope (K per unit ln p)."""
    lon, lat = np.meshgrid(LON, LAT)
    return (250.0 + 5.0 * np.sin(np.deg2rad(4 * lon)) + 0.2 * (lat - 50.0),
            24.0 + 6.0 * np.cos(np.deg2rad(6 * lat)) + 0.15 * lon)


def linear_values(ps):
    """T = alpha + beta ln p in every column, exactly."""
    alpha, beta = alpha_beta()
    return alpha[None] + beta[None] * np.log(column_pressure(ps))


def hybrid_field(ps=PS, values=None, **kw):
    values = linear_values(ps) if values is None else values
    return GriddedField(LON, LAT, None, values,
                        vertical=HybridLevels(A, B, ps), **kw)


def stored_field(ps=PS, values=None, **kw):
    values = linear_values(ps) if values is None else values
    return GriddedField(LON, LAT, None, values,
                        vertical=StoredPressure(column_pressure(ps)), **kw)


def plan_at(heights, n=1, vertical=3.0, start=(50.7, -9.3), bearing=60.0,
            spacing=150.0, los=None):
    obs = make_obs(n_profiles=n, spacing_km=spacing, start=start, bearing=bearing,
                   heights=np.asarray(heights, dtype=float))
    return make_plan(obs, characterisation(vertical),
                     line_of_sight=[0.0, 37.0, 90.0, 227.0][:n] if los is None else los)


def stencil_of(lon, lat):
    """Independent bilinear stencil on the test grid: [(j, i, weight)] x 4."""
    fi, fj = (lon - LON[0]) / 2.5, (lat - LAT[0]) / 2.5
    i0, j0 = int(np.floor(fi)), int(np.floor(fj))
    wi, wj = fi - i0, fj - j0
    return [(j0, i0, (1 - wj) * (1 - wi)), (j0, i0 + 1, (1 - wj) * wi),
            (j0 + 1, i0, wj * (1 - wi)), (j0 + 1, i0 + 1, wj * wi)]


def closed_form(lon, lat, p, ps=PS):
    """S-R7 for the linear-in-ln-p field: sum over columns of weight x (alpha +
    beta ln p); NaN where a column with weight does not contain p."""
    alpha, beta = alpha_beta()
    total = 0.0
    for j, i, w in stencil_of(lon, lat):
        if w > 0:
            col = column_pressure(ps)[:, j, i]
            if not col[0] <= p <= col[-1]:
                return np.nan
            total += w * (alpha[j, i] + beta[j, i] * np.log(p))
    return total


def alternative(lon, lat, p, ps=PS):
    """The other order: bilinear on model levels first, then vertical."""
    values, pres = linear_values(ps), column_pressure(ps)
    t = np.zeros(A.size)
    q = np.zeros(A.size)
    for j, i, w in stencil_of(lon, lat):
        t += w * values[:, j, i]
        q += w * pres[:, j, i]
    return float(np.interp(np.log(p), np.log(q), t))


def blob_expected(plan, fine_grid, ps=PS):
    """Independent blob value of measurement (0, level 0): node loop with the
    closed form; returns (value, on_grid weight, valid weight)."""
    sig = [float(plan[n][0, 0]) for n in ("sigma_x", "sigma_y",
                                          "sigma_z")]
    t = make_template(*sig, fine_grid, 4.0)
    lat0, lon0 = (float(plan[n][0, 0]) for n in ("latitude", "longitude"))
    az = float(plan["horizontal_viewing_angle"][0, 0])
    p0 = float(plan["pressure"][0, 0])
    z = pressure_to_height(p0) + t.z
    pn = height_to_pressure(z)
    lat, lon = place_nodes(lat0, lon0, az, t.x[:, None], t.y[None, :])
    num = valid = 0.0
    for ix in range(t.x.size):
        for iy in range(t.y.size):
            for iz in range(t.z.size):
                v = closed_form(lon[ix, iy], lat[ix, iy], pn[iz], ps)
                if np.isfinite(v):
                    w = t.wx[ix] * t.wy[iy] * t.wz[iz]
                    num += w * v
                    valid += w
    return num / valid, valid


def methods(plan, field, **kw):
    kw = {"fine_grid": NODES, **kw}
    direct = sample_direct(plan, field, **kw)
    factored = sample_factored(plan, field, **kw)
    table = build_weights(plan, field, **kw)
    return direct, factored, apply_weights(table, field), table


# (a) closed form


def test_point_operator_matches_the_closed_form_and_the_alternative_does_not():
    field = hybrid_field()
    rng = np.random.default_rng(5)
    lon = rng.uniform(-25, 5, 40)
    lat = rng.uniform(35, 65, 40)
    p = np.exp(rng.uniform(np.log(1.0), np.log(30.0), 40))
    got, on = field.evaluate(lon, lat, p)
    expected = np.array([closed_form(a, b, c) for a, b, c in zip(lon, lat, p)])
    other = np.array([alternative(a, b, c) for a, b, c in zip(lon, lat, p)])
    assert on.all() and np.isfinite(expected).all()
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-9)
    margin = np.abs(other - expected)
    print(f"alternative operator differs by {margin.min():.3f} to "
          f"{margin.max():.3f} K (median {np.median(margin):.3f}) from the closed "
          "form; ours by "
          f"{np.abs(got - expected).max():.2e} K")
    # the test discriminates: the order of the interpolations changes the answer
    # by 0.1 K or more at the median point (a 250 K field; tolerance 1e-9 K)
    assert np.median(margin) > 0.1


def test_blob_value_matches_the_closed_form_in_every_route():
    field = hybrid_field()
    plan = plan_at([30.0], vertical=3.0)
    expected, valid = blob_expected(plan, NODES)
    assert abs(valid - 1.0) < 1e-12  # fully supported: nothing to drop
    direct, factored, applied, table = methods(plan, field)
    for result in (direct, factored, applied):
        assert abs(result["temperature"][0, 0] - expected) < 1e-9
    centre = closed_form(plan["longitude"].values[0, 0], plan["latitude"].values[0, 0],
                         float(plan["pressure"].values[0, 0]))
    for result in (direct, factored, applied):
        assert abs(result["temperature_simple"][0, 0] - centre) < 1e-9
    assert table.counts["exception"] == 1  # b != 0 levels: a sparse, flagged row
    assert table.dependent[0]


# (b) methods agree


def test_routes_agree_on_a_fully_supported_hybrid_case():
    field = hybrid_field(values=linear_values(PS) + np.random.default_rng(1).normal(
        0, 2.0, (A.size,) + PS.shape))
    plan = plan_at([28.0, 33.0, 40.0, 46.0], n=4, spacing=100.0)
    direct, factored, applied, table = methods(plan, field)
    assert_same(direct, factored)
    assert_same(direct, applied)
    assert np.isfinite(direct["temperature"]).all()
    on, valid = direct["on_grid_fraction"], direct["valid_weight_fraction"]
    np.testing.assert_allclose(valid, 1.0, rtol=0, atol=F_TOL)
    np.testing.assert_allclose(on, 1.0, rtol=0, atol=F_TOL)


def test_routes_agree_when_some_measurements_are_only_partly_supported():
    field = hybrid_field()
    # 36, 30 km: fully supported; 22 and 20 km reach below the lowest level of
    # some columns (their pressure is 40 and 55 hPa; the lowest level is at 52
    # to 61 hPa); 62 km: the top of the blob reaches above the first level
    plan = plan_at([36.0, 30.0, 22.0, 62.0])
    direct, factored, applied, table = methods(plan, field)
    assert_same(direct, factored)
    assert_same(direct, applied)
    on, valid = direct["on_grid_fraction"][0], direct["valid_weight_fraction"][0]
    print("valid / on-grid:", np.round(valid, 4), np.round(on, 4))
    assert np.all(valid <= on + 1e-12)
    assert valid[0] > 0.999 and valid[2] < 0.999  # a mixture of both cases
    assert np.isfinite(direct["temperature"][0, :3]).all()


# (c) support rules


def test_centre_supported_by_only_some_columns_has_no_value_in_every_route():
    field = hybrid_field()
    lat0, lon0 = 50.7, -9.3
    bottoms = [column_pressure(PS)[-1, j, i] for j, i, w in stencil_of(lon0, lat0)
               if w > 0]
    assert max(bottoms) - min(bottoms) > 5.0  # the columns differ in range
    p_centre = 0.5 * (min(bottoms) + max(bottoms))
    # between the lowest levels of the columns: supported by some only
    plan = plan_at([float(pressure_to_height(p_centre))], n=1)
    assert abs(float(plan["pressure"][0, 0]) - p_centre) < 1e-9 * p_centre
    direct, factored, applied, table = methods(plan, field)
    for result in (direct, factored, applied):
        assert np.isnan(result["temperature"]).all()
        assert np.isnan(result["temperature_simple"]).all()
        assert (result["valid_weight_fraction"] == 0).all()
        assert result["on_grid_fraction"][0, 0] > 0.9
    assert table.counts["unsupported"] == 1
    assert table.dependent[0]  # the outcome depends on the surface pressure


def test_blob_partly_below_the_surface_follows_the_node_level_rule():
    field = hybrid_field()
    plan = plan_at([22.0], vertical=3.0)
    expected, valid = blob_expected(plan, NODES)
    direct, factored, applied, table = methods(plan, field)
    on = direct["on_grid_fraction"][0, 0]
    assert 0.0 < valid < on - 1e-3  # part of the blob has no value
    for result in (direct, factored, applied):
        assert abs(result["valid_weight_fraction"][0, 0] - valid) < 1e-12
        assert abs(result["temperature"][0, 0] - expected) < 1e-9
        assert result["valid_weight_fraction"][0, 0] < \
            result["on_grid_fraction"][0, 0] - 1e-3
    print(f"on-grid {on:.4f}, valid {valid:.4f}")


# (d) the surface-pressure flag


def test_rows_on_fixed_levels_are_reusable_and_the_others_refuse_a_new_ps():
    p_high, p_low = 0.35, 3.0  # levels with b == 0 only; levels with b != 0
    heights = [float(pressure_to_height(p_high)), float(pressure_to_height(p_low))]
    plan = plan_at(heights, n=1, vertical=1.0)  # 0.42 km sigma
    field = hybrid_field()
    other_ps = 900.0 + 120.0 * (-1.0) ** (II + JJ + 1) + 3.0 * II
    # the same temperatures on other level pressures (the closed-form field
    # would give the same answer for any surface pressure, hiding the change)
    other = hybrid_field(other_ps, values=linear_values(PS))
    table = build_weights(plan, field, fine_grid=NODES)
    assert table.kind[0] == SEPARABLE and not table.dependent[0]
    assert table.kind[1] == EXCEPTION and table.dependent[1]
    # a table applied whole is refused on a different surface pressure ...
    with pytest.raises(ValueError, match="surface pressure"):
        apply_weights(table, other)
    # ... and accepted on the same one
    assert_same(sample_direct(plan, field, fine_grid=NODES),
                apply_weights(table, field))
    # the separable row alone is reusable: it equals the direct method on another
    # surface pressure, which differs for the dependent measurement
    only_high = plan.isel(level=[0])
    table_high = build_weights(only_high, field, fine_grid=NODES)
    assert not table_high.dependent.any()
    assert_same(sample_direct(only_high, other, fine_grid=NODES),
                apply_weights(table_high, other))
    differ = abs(sample_direct(plan, field, fine_grid=NODES)["temperature"][0, 1]
                 - sample_direct(plan, other, fine_grid=NODES)["temperature"][0, 1])
    print(f"the dependent measurement changes by {differ:.3f} K with the surface "
          "pressure")
    assert differ > 0.05  # so refusing it matters


def test_a_reused_row_on_another_time_step_with_different_surface_pressure():
    t0 = np.datetime64("2007-01-01T12:00:00", "us")
    times = np.array([t0 - np.timedelta64(1, "h"), t0 + np.timedelta64(1, "h")])
    ps_a = np.stack([PS, 900.0 + 100.0 * (-1.0) ** (II + JJ)])
    ps_b = np.stack([PS * 1.05, 700.0 + 200.0 * (-1.0) ** (II + JJ + 1)])
    plan = plan_at([float(pressure_to_height(0.35))], n=2, vertical=1.0)
    # profile 0 is half way: the earlier step; profile 1 (15 s later): the later
    values = np.stack([linear_values(ps_a[0]), linear_values(ps_a[1])])
    one = GriddedField(LON, LAT, None, values, times,
                       vertical=HybridLevels(A, B, ps_a))
    two = GriddedField(LON, LAT, None, values, times,
                       vertical=HybridLevels(A, B, ps_b))
    table = build_weights(plan, one, fine_grid=NODES)
    assert not table.dependent.any() and table.counts["separable"] == 2
    assert table.step.tolist() == [0, 1]
    assert_same(sample_direct(plan, two, fine_grid=NODES), apply_weights(table, two))


def test_a_table_refuses_a_field_with_another_pressure_range():
    # pressure_range decides which nodes are on the grid, but was not part of the
    # grid identity: a table built with the default range was applied silently
    plan = plan_at([float(pressure_to_height(0.35)), float(pressure_to_height(3.0))],
                   n=2, vertical=1.0)
    table = build_weights(plan, hybrid_field(), fine_grid=NODES)
    with pytest.raises(ValueError, match="differs"):
        apply_weights(table, hybrid_field(pressure_range=(1.0, 1000.0)))
    apply_weights(table, hybrid_field(pressure_range=(0.0, np.inf)))  # the default


@pytest.mark.parametrize("where", ["everywhere", "under_the_blob"])
def test_a_missing_surface_pressure_leaves_the_b0_levels_in_every_route(where):
    """A NaN surface pressure removes the levels with b != 0 of its column but
    not those with b == 0 (their pressure is a): a measurement on the b == 0
    levels keeps its value, the same in every method and the same as with the
    surface pressure present; one on the b != 0 levels has none in every method."""
    p_high, p_low = 0.35, 3.0  # levels with b == 0 only; levels with b != 0
    heights = [float(pressure_to_height(p_high)), float(pressure_to_height(p_low))]
    plan = plan_at(heights, n=1, vertical=1.0)
    ps = PS.copy()
    if where == "everywhere":
        ps[:] = np.nan
    else:  # the columns within about 5 degrees of the measurement
        lat0, lon0 = (float(plan[n][0, 0]) for n in ("latitude", "longitude"))
        near = (np.abs(LAT[:, None] - lat0) < 5.0) & (np.abs(LON[None, :] - lon0) < 5.0)
        ps[near] = np.nan
    values = linear_values(PS)  # the temperatures do not depend on ps
    field = hybrid_field(ps, values=values)
    present = sample_direct(plan, hybrid_field(values=values), fine_grid=NODES)
    direct, factored, applied, table = methods(plan, field)
    for result in (direct, factored, applied):
        assert_same(direct, result)
    # on the b == 0 levels: unchanged by the missing surface pressure
    np.testing.assert_allclose(direct["temperature"][0, 0],
                               present["temperature"][0, 0], rtol=0, atol=T_TOL)
    assert abs(direct["valid_weight_fraction"][0, 0] - 1.0) < F_TOL
    assert table.kind[0] == SEPARABLE and not table.dependent[0]
    # on the b != 0 levels: nothing, and the row is flagged as dependent
    assert np.isnan(direct["temperature"][0, 1])
    assert direct["valid_weight_fraction"][0, 1] == 0.0
    assert table.dependent[1]


# (e) stored pressure


@pytest.mark.parametrize("make", ["hybrid_reversed", "stored", "stored_reversed",
                                  "stored_transposed"])
def test_stored_pressure_and_storage_orders_give_the_hybrid_answers(make):
    reference = hybrid_field()
    plan = plan_at([28.0, 36.0, 22.0, 46.0], n=4, spacing=100.0)
    expected = sample_direct(plan, reference, fine_grid=NODES)
    values, pres = linear_values(PS), column_pressure(PS)
    if make == "hybrid_reversed":  # levels stored from the surface upwards
        field = GriddedField(LON, LAT, None, values[::-1],
                             vertical=HybridLevels(A[::-1], B[::-1], PS))
    elif make == "stored":
        field = stored_field()
    elif make == "stored_reversed":
        field = GriddedField(LON, LAT, None, values[::-1],
                             vertical=StoredPressure(pres[::-1],
                                                     increasing_with_index=False))
    else:  # (longitude, level, latitude) storage
        field = GriddedField(LON, LAT, None, values.transpose(2, 0, 1),
                             axes=("longitude", "level", "latitude"),
                             vertical=StoredPressure(pres.transpose(2, 0, 1),
                                                     axes=("longitude", "level",
                                                           "latitude")))
    for result in methods(plan, field)[:3]:
        assert_same(expected, result)
    np.testing.assert_allclose(
        sample_direct(plan, field, fine_grid=NODES)["temperature"],
        expected["temperature"], rtol=0, atol=T_TOL)


def test_unsorted_level_pressures_in_a_column_are_refused():
    pres = column_pressure(PS).copy()
    pres[[3, 4]] = pres[[4, 3]]  # two levels swapped in every column
    field = GriddedField(LON, LAT, None, linear_values(PS),
                         vertical=StoredPressure(pres))
    with pytest.raises(ValueError, match="increase"):
        field.evaluate(-10.0, 50.0, 3.0)


def test_hybrid_field_checks_its_inputs():
    with pytest.raises(ValueError, match="surface_pressure has shape"):
        GriddedField(LON, LAT, None, linear_values(PS),
                     vertical=HybridLevels(A, B, PS[:3]))
    with pytest.raises(ValueError, match="pressure must be None"):
        GriddedField(LON, LAT, A, linear_values(PS),
                     vertical=HybridLevels(A, B, PS))
    with pytest.raises(NotImplementedError, match="vary between columns"):
        hybrid_field().vertical_stencil(3.0)
    from atmosgw.sample import matlab
    with pytest.raises(TypeError, match="fixed pressure levels"):
        matlab.model_from_field(hybrid_field())


def test_hybrid_with_log_surface_pressure_and_pascals():
    field = hybrid_field()
    pa = GriddedField(LON, LAT, None, linear_values(PS),
                      vertical=HybridLevels(A * 100.0, B, np.log(PS * 100.0),
                                            log_surface_pressure=True,
                                            pressure_scale=0.01))
    q = (np.array([-10.0, -3.3]), np.array([50.0, 41.2]), np.array([4.0, 12.0]))
    a, _ = field.evaluate(*q)
    b, _ = pa.evaluate(*q)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)


def test_fixed_mask_and_nan_values_on_hybrid_levels_follow_the_node_level_rule():
    values = linear_values(PS)
    plan = plan_at([28.0, 33.0, 40.0], n=1)
    clean = hybrid_field(values=values)
    base = sample_direct(plan, clean, fine_grid=NODES)
    # a NaN in the column and level nearest the middle measurement's centre
    lat0, lon0 = (float(plan[n][0, 1]) for n in ("latitude", "longitude"))
    j, i = max(stencil_of(lon0, lat0), key=lambda s: s[2])[:2]
    p0 = float(plan["pressure"][0, 1])
    k = int(np.argmin(np.abs(column_pressure(PS)[:, j, i] - p0)))
    holed_values = values.copy()
    holed_values[k, j, i] = np.nan
    holed = hybrid_field(values=holed_values)
    mask = ~np.isnan(holed_values.reshape(A.size, -1))
    direct = sample_direct(plan, holed, fine_grid=NODES)
    assert direct["valid_weight_fraction"][0, 1] < 1.0 - 1e-6  # the cell cuts nodes
    assert abs(direct["temperature"][0, 1] - base["temperature"][0, 1]) > 1e-3
    table = build_weights(plan, clean, fine_grid=NODES, fixed_mask=mask)
    # the mask wins over the finite field; a NaN not in the mask goes to the
    # direct method; both equal the direct method on the holed field
    assert_same(direct, apply_weights(table, clean))
    assert_same(direct, apply_weights(table, holed))
    assert_same(direct, sample_factored(plan, holed, fine_grid=NODES))
    assert (table.kind > 0).all() and table.counts["exception"] == 3


# (f) lazy reads of the vertical coordinate


class Counting:
    """An array-like that records the bytes of every read."""

    def __init__(self, array):
        self.array = np.asarray(array)
        self.shape, self.dtype = self.array.shape, self.array.dtype
        self.reads = []

    def __getitem__(self, index):
        out = self.array[index]
        self.reads.append(np.asarray(out).nbytes)
        return out


@pytest.mark.parametrize("kind", ["hybrid", "stored"])
def test_lazy_reads_of_surface_pressure_and_pressure_count_in_the_budget(kind):
    values = Counting(linear_values(PS) + np.random.default_rng(2).normal(
        0, 1.0, (A.size,) + PS.shape))
    if kind == "hybrid":
        aux = Counting(np.log(PS))
        vertical = HybridLevels(A, B, aux, log_surface_pressure=True)
    else:
        aux = Counting(column_pressure(PS))
        vertical = StoredPressure(aux)
    field = GriddedField(LON, LAT, None, values, vertical=vertical)
    plan = plan_at([28.0, 33.0, 40.0, 46.0, 24.0], n=3, spacing=100.0)
    budget = 250_000  # blocks 31 kB, working arrays 125 kB; the grid is 32 kB
    reference = {k: v for k, v in zip(("d", "f", "a"), methods(plan, field)[:3])}
    for reads in (values.reads, aux.reads):
        reads.clear()
    field.clear_cache()
    small = methods(plan, field, memory_budget=budget)[:3]
    for ref, got in zip(reference.values(), small):
        assert_same(ref, got)
    assert len(values.reads) > 3 and len(aux.reads) > 3
    for reads in (values.reads, aux.reads):
        assert max(reads) <= budget // 8
    # a plan whose block cannot fit says so, naming the budget (the surface
    # pressure or pressure counts in it)
    from atmosgw.sample.budget import MemoryBudgetError
    with pytest.raises(MemoryBudgetError, match="memory_budget=3,000"):
        sample_direct(plan, field, fine_grid=(3, 3, 3), memory_budget=3000)
