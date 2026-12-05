"""Every method stays inside ``memory_budget`` in adverse conditions.

The models are generated lazily from the indices asked for (never realised): a
0.25 degree global grid with 40 levels (fixed), 14 hybrid levels or a stored
pressure. Adverse conditions: NaN in every 5th level of every 3rd column (the
factored method and the table fall back to the direct method for almost every
measurement), a fixed mask that makes every row an exception row, hybrid
levels with the blobs partly below the surface in most measurements, and
linear time (two steps). Each case runs the methods with ``memory_budget`` of
64 MiB at the default nodes and requires the traced peak above the start to be
below the budget plus a 40 MiB margin (results, plan arrays and library
overhead, as in test_lazy.py), and the results to equal the direct method's
(1e-9 K: the same sums in a different order).
"""

import json
import tracemalloc

import numpy as np
import pytest
from builders import make_obs
from test_hybrid import A, B
from test_methods import characterisation

from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.sample.blob import DEFAULT_FINE_GRID
from atmosgw.sample.budget import MemoryBudgetError, Shares
from atmosgw.sample.engine import sample_direct, sample_factored
from atmosgw.sample.fields import GriddedField, HybridLevels, StoredPressure
from atmosgw.sample.output import sample_model
from atmosgw.sample.plan import make_plan
from atmosgw.sample.weights import apply_weights, build_weights

BUDGET = 64 << 20
MARGIN = 40 << 20
N_LAT, N_LON = 721, 1440
TIMES = np.array(["2007-01-01T11:50:00", "2007-01-01T12:50:00"], dtype="datetime64[us]")
STORED_P = 100.0 * np.exp(-0.2 * np.arange(40))  # hPa, as stored (descending)


class Lazy:
    """An array-like (time, level, latitude, longitude) made from indices, with
    NaN in every 5th level of every 3rd column if ``holes``."""

    def __init__(self, n_lev, function, holes=False, steps=2):
        self.shape = (steps, n_lev, N_LAT, N_LON)
        self.dtype = np.dtype("float32")
        self.function, self.holes = function, holes

    def __getitem__(self, index):
        t, k, j, i = index
        kk, jj, ii = (np.arange(*s.indices(n)) for s, n in
                      zip((k, j, i), self.shape[1:]))
        out = self.function(t, kk[:, None, None], jj[None, :, None],
                            ii[None, None, :]).astype(np.float32)
        if self.holes:
            out = np.where((kk[:, None, None] % 5 == 0) & (ii[None, None, :] % 3 == 0),
                           np.nan, out)
        return out


class LazySurface:
    shape = (2, N_LAT, N_LON)
    dtype = np.dtype("float32")

    def __getitem__(self, index):
        t, j, i = index
        jj, ii = (np.arange(*s.indices(n)) for s, n in zip((j, i), self.shape[1:]))
        return (800.0 + 250.0 * (-1.0) ** (jj[:, None] + ii[None, :])
                + 5.0 * t).astype(np.float32)


def temperature(t, k, j, i):
    return 200.0 + 1.5 * k + 0.01 * j + 0.003 * i + 2.0 * t


def fixed_field(holes=False):
    return GriddedField(np.arange(N_LON) * 0.25, np.arange(N_LAT) * 0.25 - 90.0,
                        STORED_P, Lazy(40, temperature, holes), TIMES)


def hybrid_field(holes=False):
    return GriddedField(np.arange(N_LON) * 0.25, np.arange(N_LAT) * 0.25 - 90.0,
                        None, Lazy(14, temperature, holes), TIMES,
                        vertical=HybridLevels(A, B, LazySurface()))


def stored_field(holes=False):
    def pressure(t, k, j, i):
        return (A[k] + B[k] * (800.0 + 250.0 * (-1.0) ** (j + i)))

    return GriddedField(np.arange(N_LON) * 0.25, np.arange(N_LAT) * 0.25 - 90.0,
                        None, Lazy(14, temperature, holes), TIMES,
                        vertical=StoredPressure(Lazy(14, pressure)))


def plan_of(heights, n_profiles=100):
    obs = make_obs(n_profiles=n_profiles, spacing_km=20.0, start=(45.0, 10.0),
                   bearing=45.0, heights=np.asarray(heights, dtype=float))
    return obs, make_plan(obs, characterisation(),
                          line_of_sight=np.full(n_profiles, 45.0))


def traced(function):
    field_cache_before = tracemalloc.is_tracing()
    assert not field_cache_before
    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    try:
        result = function()
        peak = tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()
    return result, peak


def check(label, peak):
    print(f"{label}: traced peak {peak / 2**20:.1f} MiB, "
          f"budget {BUDGET / 2**20:.0f} MiB")
    assert peak < BUDGET + MARGIN, label


def assert_equal(result, reference):
    for name in ("temperature", "temperature_simple"):
        np.testing.assert_allclose(result[name], reference[name], rtol=0, atol=1e-9,
                                   equal_nan=True, err_msg=name)


@pytest.mark.slow  # CI runs it on one cell only
@pytest.mark.parametrize("kind", ["fixed", "hybrid", "hybrid_low", "stored"])
@pytest.mark.parametrize("time", ["nearest", "linear"])
def test_nan_laden_fields_stay_in_budget_in_every_route(kind, time):
    make = {"fixed": fixed_field, "hybrid": hybrid_field, "hybrid_low": hybrid_field,
            "stored": stored_field}[kind]
    field = make(holes=True)
    heights = {"fixed": [30.0, 36.0, 42.0], "hybrid_low": [19.0, 21.0, 23.0]}.get(
        kind, [20.0, 23.0, 26.0])  # hybrid_low: most blobs partly below the surface
    obs, plan = plan_of(heights)
    # fixed counts: the automatic choice is tested separately below
    kw = {"time": time, "memory_budget": BUDGET, "fine_grid": DEFAULT_FINE_GRID}
    reference, peak = traced(lambda: sample_direct(plan, field, **kw))
    check(f"{kind} {time} direct", peak)
    assert np.isfinite(reference["temperature"]).mean() > 0.5
    factored, peak = traced(lambda: sample_factored(plan, field, **kw))
    check(f"{kind} {time} factored", peak)
    assert_equal(factored, reference)

    def table_route():
        table = build_weights(plan, field, **kw)
        return apply_weights(table, field, memory_budget=BUDGET)

    applied, peak = traced(table_route)
    check(f"{kind} {time} table", peak)
    assert_equal(applied, reference)
    # sample_model "auto" (the factored method) from observations
    model, peak = traced(lambda: sample_model(
        obs, field, characterisation(), method="auto", time=time,
        memory_budget=BUDGET, fine_grid=DEFAULT_FINE_GRID))
    check(f"{kind} {time} auto", peak)
    np.testing.assert_allclose(model["temperature"].values.astype(np.float64),
                               reference["temperature"], rtol=0, atol=5e-5,
                               equal_nan=True)


@pytest.mark.slow  # CI runs it on one cell only
def test_the_automatic_node_choice_stays_in_budget():
    """fine_grid=None: the check (subsample, refined counts) is budgeted too; on a
    NaN-laden field the cut blobs do not drive the counts up."""
    field = fixed_field(holes=True)
    obs, plan = plan_of([30.0, 36.0, 42.0])
    with pytest.warns(UserWarning, match="could not be estimated"):
        model, peak = traced(lambda: sample_model(obs, field, characterisation(),
                                                  method="auto", memory_budget=BUDGET))
    check("automatic nodes", peak)
    choice = json.loads(model.attrs["options"])["fine_grid_choice"]
    print("node choice:", choice)
    # the holes cut every blob: nothing to estimate from, said so, start kept
    assert not choice["converged"] and choice["rounds"] == 1
    assert choice["partial_left_out"] > 0 and choice["measurements_used"] == 0


@pytest.mark.slow  # CI runs it on one cell only
@pytest.mark.parametrize("kind", ["fixed", "hybrid"])
def test_a_fixed_mask_that_makes_every_row_an_exception_stays_in_budget(kind):
    field = fixed_field() if kind == "fixed" else hybrid_field()
    n_lev = field.vertical.n_levels
    heights = [30.0, 36.0, 42.0] if kind == "fixed" else [28.0, 33.0, 38.0]
    obs, plan = plan_of(heights, n_profiles=40)
    cells = np.arange(n_lev)[:, None] + np.arange(N_LAT * N_LON)[None, :]
    mask = (cells % 11) != 0  # 9 % of the cells invalid, in a diagonal pattern
    del cells
    kw = {"memory_budget": BUDGET}
    table, peak = traced(lambda: build_weights(plan, field, fixed_mask=mask, **kw))
    # the table is the OUTPUT (about 10 kB a row here) and not part of the budget
    print(f"table {table.nbytes / 2**20:.1f} MiB")
    check(f"{kind} fixed mask build (peak less the table)", peak - table.nbytes)
    assert table.counts["exception"] >= 0.9 * plan["valid"].values.sum()
    applied, peak = traced(lambda: apply_weights(table, field, **kw))
    check(f"{kind} fixed mask apply", peak)
    if kind == "fixed":
        holed = GriddedField(field.longitude, field.latitude, STORED_P,
                             _Masked(field, mask, flip=True), TIMES)
    else:
        holed = GriddedField(field.longitude, field.latitude, None,
                             _Masked(field, mask, flip=False), TIMES,
                             vertical=HybridLevels(A, B, LazySurface()))
    reference = sample_direct(plan, holed, **kw)
    assert_equal(applied, reference)


class _Masked:
    """The lazy field's values with the cells of ``mask`` set to NaN; ``flip``:
    the stored levels run opposite to the internal (ascending pressure) ones."""

    def __init__(self, field, mask, flip):
        self.field, self.mask, self.flip = field, mask, flip
        self.shape, self.dtype = field._values.shape, field._values.dtype

    def __getitem__(self, index):
        out = self.field._values[index].astype(np.float64)
        t, k, j, i = index
        kk, jj, ii = (np.arange(*s.indices(n)) for s, n in
                      zip((k, j, i), self.shape[1:]))
        if self.flip:
            kk = self.shape[1] - 1 - kk
        ok = self.mask[kk[:, None, None],
                       (jj[None, :, None] * N_LON + ii[None, None, :])]
        return np.where(ok, out, np.nan)


class RecordingSurface(LazySurface):
    def __init__(self):
        self.reads = []

    def __getitem__(self, index):
        out = super().__getitem__(index)
        self.reads.append(out.nbytes)
        return out


def test_the_surface_pressure_area_scanned_for_levels_is_within_the_block_share():
    """A wide batch used to read the whole surface-pressure hull of its columns
    (here about 480 kB) before the block share was checked; now a request whose
    hull exceeds the share is refused unscanned and the batch halved."""
    surface = RecordingSurface()
    field = GriddedField(np.arange(N_LON) * 0.25, np.arange(N_LAT) * 0.25 - 90.0, None,
                         Lazy(14, temperature), TIMES,
                         vertical=HybridLevels(A, B, surface))
    # a wide request: scanned without a limit, refused unread under one
    lon = np.linspace(10.0, 60.0, 40)[:, None]
    lat = np.linspace(30.0, 70.0, 40)[:, None]
    with field.limit_cache(1 << 20, hull_limit=1000):
        request = field.block_request([(lon, lat, 30.0)], 0)
    assert surface.reads == [] and request.nbytes > 1 << 20
    request = field.block_request([(lon, lat, 30.0)], 0)
    assert surface.reads and request.nbytes < 1 << 20
    surface.reads.clear()
    field.clear_cache()
    obs = make_obs(n_profiles=20, spacing_km=300.0, start=(30.0, 10.0), bearing=45.0,
                   heights=np.array([28.0, 33.0, 38.0]))
    plan = make_plan(obs, characterisation(), line_of_sight=np.full(20, 45.0))
    budget = 1 << 20
    result = sample_direct(plan, field, fine_grid=(5, 3, 5), memory_budget=budget)
    assert np.isfinite(result["temperature"]).any()
    print(f"largest surface-pressure read {max(surface.reads)} bytes, block share "
          f"{Shares(budget).block}")
    assert max(surface.reads) <= Shares(budget).block


def test_node_level_bytes_cover_the_traced_peak_of_a_row():
    """NODE_LEVEL_BYTES per node (nh nz) of a row is at least the traced peak of
    ``_node_level`` for m rows (the constant of budget.py)."""
    from atmosgw.sample import engine as eng
    from atmosgw.sample import weights as wt
    from atmosgw.sample.blob import make_template
    from atmosgw.sample.budget import NODE_LEVEL_BYTES
    field = fixed_field()
    obs, plan = plan_of([30.0, 36.0, 42.0], n_profiles=4)
    flat, _ = eng.prepare_plan(plan)
    index = np.flatnonzero(flat["valid"])
    lat0, lon0, p0, az = (flat[k][index] for k in ("latitude", "longitude", "pressure",
                                                   "horizontal_viewing_angle"))
    sig = [float(flat[k][index[0]]) for k in ("sigma_x", "sigma_y",
                                              "sigma_z")]
    fine_grid = (33, 9, 61)
    template = make_template(*sig, fine_grid, 4.0)
    mask = (np.arange(40)[:, None] + np.arange(N_LAT * N_LON)[None, :]) % 11 != 0
    stencils = eng.node_stencils(field, template, lat0, lon0, p0, az)
    n = index.size
    acc = {"kind": np.zeros(n, np.int8), "val_frac": np.full(n, np.nan),
           "n_cols": N_LAT * N_LON, "n_levs": 40, "h": [], "v": [], "sep": [],
           "w": [], "exc": []}
    centre = np.ones(n, dtype=bool)
    part = np.arange(n)
    wt._node_level(field, template, stencils, part, index, centre, mask, acc)  # warm
    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    wt._node_level(field, template, stencils, part, index, centre, mask, acc)
    peak = tracemalloc.get_traced_memory()[1] - before
    tracemalloc.stop()
    kept = sum(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes
               for name in ("w", "h", "v") for m in acc[name][-1:])  # the output
    per_node = (peak - kept) / (n * 297 * 61)
    print(f"node level: {per_node:.0f} bytes per node (constant {NODE_LEVEL_BYTES})")
    assert per_node <= NODE_LEVEL_BYTES


def test_one_row_that_cannot_fit_raises_in_the_node_level_build():
    field = fixed_field()
    obs, plan = plan_of([30.0], n_profiles=2)
    mask = np.ones((40, N_LAT * N_LON), dtype=bool)
    mask[:, ::7] = False
    with pytest.raises(MemoryBudgetError, match="memory_budget=1,048,576"):
        build_weights(plan, field, fixed_mask=mask, memory_budget=1 << 20)
    assert Shares(1 << 20).work > 0
    assert height_to_pressure(30.0) > 0
