"""Lazy block reads and the memory budget.

Tolerances: results of the same field sampled with different budgets (so
different batches and blocks) agree to 1e-10 K, as the methods do among
themselves (test_methods.py: only the order of summation differs); the
analytic comparisons of the acceptance test use 1e-9 K (the field is exactly
linear in latitude, longitude and log pressure, so the bilinear and log-linear
interpolation is exact up to rounding of sums of a few thousand products of
values near 300 K, about 1e-13 K).
"""

import tracemalloc

import numpy as np
import pytest
from builders import make_obs
from test_hybrid import hybrid_field, plan_at
from test_methods import NODES, assert_same, global_field, plan_for

from atmosgw.curate.atmosphere import height_to_pressure, pressure_to_height
from atmosgw.sample import engine as eng
from atmosgw.sample.blob import make_template, place_nodes
from atmosgw.sample.budget import (
    MemoryBudgetError,
    Shares,
    direct_bytes,
    factored_bytes,
)
from atmosgw.sample.engine import sample_direct, sample_factored
from atmosgw.sample.fields import GriddedField
from atmosgw.sample.fields.blocks import Hyperslab, cyclic_range
from atmosgw.sample.plan import make_plan
from atmosgw.sample.weights import apply_weights, build_weights

BUDGET_TEST = 200 << 20


class Recorder:
    """An array-like that records the size of every read."""

    def __init__(self, array):
        self.array = array
        self.shape, self.dtype = array.shape, array.dtype
        self.reads = []

    def __getitem__(self, index):
        out = self.array[index]
        self.reads.append(np.asarray(out).nbytes)
        return out


def test_cyclic_range_is_the_shortest_cover():
    assert cyclic_range([0, 1, 143], 144, True) == (143, 3)
    assert cyclic_range([5, 6, 9], 144, True) == (5, 5)
    assert cyclic_range([5, 6, 9], 144, False) == (5, 5)
    assert cyclic_range([7], 144, True) == (7, 1)
    assert cyclic_range([0, 36, 72, 108], 144, True)[1] == 109
    assert cyclic_range([], 144, True) == (0, 1)
    assert cyclic_range(np.arange(144), 144, True)[1] == 144


@pytest.mark.parametrize("axes", [
    ("time", "level", "latitude", "longitude"),
    ("level", "time", "longitude", "latitude"),
    ("longitude", "latitude", "level", "time"),
])
def test_blocks_in_every_storage_order_with_descending_latitude_and_levels(axes):
    rng = np.random.default_rng(0)
    nt, nl, nj, ni = 2, 6, 7, 12
    truth = rng.normal(250.0, 10.0, (nt, nl, nj, ni)).astype(np.float32)  # internal
    lon = np.arange(ni) * 30.0
    lat = np.linspace(-60.0, 60.0, nj)
    pres = np.array([0.3, 1.0, 3.0, 10.0, 30.0, 100.0])  # internal: ascending
    # stored with descending latitude and the levels in a shuffled order
    lat_order = np.arange(nj)[::-1]
    lev_order = np.array([3, 0, 5, 1, 4, 2])
    stored = truth[:, lev_order][:, :, lat_order]
    names = ("time", "level", "latitude", "longitude")
    order = [names.index(a) for a in axes]
    backing = Recorder(np.ascontiguousarray(stored.transpose(order)))
    times = np.array(["2007-01-01T00", "2007-01-01T06"], dtype="datetime64[us]")
    field = GriddedField(lon, lat[lat_order], pres[lev_order], backing, times,
                         axes=axes)
    assert field.periodic
    for t in (0, 1):
        for lon_range in ((2, 5), (10, 5), (0, 12), (11, 1)):
            backing.reads.clear()
            with field.limit_cache(0):  # every read goes to the backing
                block = field.read_block(t, (1, 5), (2, 6), lon_range,
                                         with_vertical=False)
            wraps = lon_range[0] + lon_range[1] > ni
            assert len(backing.reads) == (2 if wraps else 1)  # at most two reads
            lon_i = (lon_range[0] + np.arange(lon_range[1])) % ni
            expected = truth[t][1:5][:, 2:6][:, :, lon_i]
            assert block.values.dtype == np.float32
            assert np.array_equal(block.values, expected)  # equal bit for bit
            assert not np.shares_memory(block.values, backing.array)  # a copy
            # gather: internal level and flattened (lat, lon) column indices
            cols = 3 * ni + lon_i
            got = block.gather(np.full(lon_i.size, 2), cols)
            assert np.array_equal(got, truth[t][2, 3, lon_i].astype(np.float64))
    # the whole step
    assert np.array_equal(field.values(1), truth[1].reshape(nl, -1))


def test_masked_and_integer_backings_decode_to_nan_and_float():
    lon, lat, pres = np.arange(0.0, 40.0, 10.0), np.array([0.0, 10.0]), [10.0, 1.0]
    data = np.ma.masked_array(np.arange(16.0).reshape(2, 2, 4),
                              mask=np.zeros((2, 2, 4), bool))
    data[1, 0, 2] = np.ma.masked
    field = GriddedField(lon, lat, pres, data)
    block = field.read_block(None, (0, 2), (0, 2), (0, 4))
    assert np.isnan(block.values[0, 0, 2]) and np.isfinite(block.values).sum() == 15
    ints = GriddedField(lon, lat, pres, np.arange(16).reshape(2, 2, 4))
    assert ints.read_block(None, (0, 2), (0, 2), (0, 4)).values.dtype == np.float64


def test_cache_returns_covered_blocks_and_respects_its_limit():
    arr = np.random.default_rng(1).normal(size=(6, 20, 40))
    backing = Recorder(arr)
    field = GriddedField(np.arange(40) * 9.0, np.linspace(-80, 80, 20),
                         np.geomspace(100, 0.1, 6)[::-1], backing)
    big = field.read_block(None, (0, 6), (2, 12), (0, 20))
    n = len(backing.reads)
    same = field.read_block(None, (0, 6), (2, 12), (0, 20))
    inside = field.read_block(None, (1, 3), (4, 8), (5, 6))
    assert same is big and inside is big and len(backing.reads) == n  # no new reads
    with field.limit_cache(0):  # nothing can be cached
        field.read_block(None, (0, 2), (0, 2), (0, 2))
        field.read_block(None, (0, 2), (0, 2), (0, 2))
    assert len(backing.reads) == n + 2
    with field.limit_cache(big.nbytes // 2):
        a = field.read_block(None, (0, 6), (13, 17), (0, 10))
        assert a.nbytes <= big.nbytes // 2 + 1
    # the cache limit of the engine is restored after a call
    assert field._cache.limit == 64 << 20


def test_blocks_are_snapshots_and_clear_cache_sees_an_in_place_change():
    arr = np.random.default_rng(3).normal(250.0, 5.0, size=(6, 20, 40))
    field = GriddedField(np.arange(40) * 9.0, np.linspace(-80, 80, 20),
                         np.geomspace(100, 0.1, 6)[::-1], arr)
    plan = plan_for((10.0, 40.0), n=2, bearing=50.0)
    before = sample_direct(plan, field, fine_grid=NODES)
    # contiguous runs (would be views) and a picked range (a copy) alike
    blocks = [field.read_block(None, (0, 6), (2, 12), (0, 20)),
              field.read_block(None, (0, 6), (2, 12), (35, 10))]
    kept = [b.values.copy() for b in blocks]
    arr += 7.0  # the backing changed in place
    for block, values in zip(blocks, kept):
        assert np.array_equal(block.values, values)  # a block is a snapshot
    # the cache outlives a call: the change is seen only after clear_cache
    assert_same(before, sample_direct(plan, field, fine_grid=NODES))
    field.clear_cache()
    after = sample_direct(plan, field, fine_grid=NODES)
    np.testing.assert_allclose(after["temperature"], before["temperature"] + 7.0,
                               rtol=0, atol=1e-9)


def test_a_lazy_backing_must_have_the_stated_shape():
    with pytest.raises(ValueError, match="expected"):
        GriddedField(np.arange(4) * 10.0, [0.0, 1.0], [10.0, 1.0],
                     np.zeros((2, 3, 4)))
    with pytest.raises(ValueError, match="axes"):
        Hyperslab(np.zeros((2, 2)), ("latitude", "longitude", "latitude"), None,
                  [0, 1], 2)


# the budget does not change the answer


@pytest.mark.parametrize("budget, min_reads", [(150_000, 5), (1_000_000, 1)])
def test_small_budgets_give_the_same_answers_in_every_route(budget, min_reads):
    base = global_field()
    backing = Recorder(np.asarray(base._values))
    stored_pressure = height_to_pressure(np.arange(15.0, 65.1, 2.5))  # as stored
    field = GriddedField(base.longitude, base.latitude, stored_pressure, backing)
    plan = plan_for((45.0, -10.0), n=4, bearing=50.0)
    reference = [sample_direct(plan, base, fine_grid=NODES),
                 sample_factored(plan, base, fine_grid=NODES)]
    table_big = build_weights(plan, base, fine_grid=NODES)
    reference.append(apply_weights(table_big, base))
    kw = {"fine_grid": NODES, "memory_budget": budget}
    backing.reads.clear()
    small = [sample_direct(plan, field, **kw), sample_factored(plan, field, **kw)]
    table = build_weights(plan, field, **kw)
    small.append(apply_weights(table, field, memory_budget=budget))
    for a, b in zip(reference, small):
        assert_same(a, b)
    # the blocks were small and there were many reads
    assert len(backing.reads) >= min_reads
    assert max(backing.reads) <= Shares(budget).block
    assert table.nnz == table_big.nnz


def test_a_plan_that_needs_a_block_above_the_budget_raises_a_clear_error():
    lon, lat = np.arange(0.0, 360.0, 0.25), np.arange(-90.0, 90.01, 0.25)
    p = np.geomspace(100.0, 0.1, 8)[::-1]
    backing = Recorder(np.zeros((8, lat.size, lon.size), dtype=np.float32))
    field = GriddedField(lon, lat, p, backing)
    obs = make_obs(n_profiles=1, heights=np.array([40.0]), start=(45.0, 10.0))
    from test_methods import characterisation
    plan = make_plan(obs, characterisation(), line_of_sight=[30.0])
    tiny = 16 * 1024  # blocks 2 KiB, working arrays 8 KiB; a blob needs ~3.5 KiB
    fine_grid = (3, 3, 3)  # 9 horizontal nodes: the working arrays fit
    for call in (lambda: sample_direct(plan, field, fine_grid=fine_grid,
                                       memory_budget=tiny),
                 lambda: sample_factored(plan, field, fine_grid=fine_grid,
                                         memory_budget=tiny)):
        with pytest.raises(MemoryBudgetError, match="memory_budget=16,384") as info:
            call()
        assert "model block" in str(info.value) and "single measurement" in str(
            info.value)
    # a table is built without reading the model (fixed levels), and its apply
    # needs the values: it raises in the same way
    table = build_weights(plan, field, fine_grid=fine_grid, memory_budget=tiny)
    with pytest.raises(MemoryBudgetError, match="model block"):
        apply_weights(table, field, memory_budget=tiny)
    with pytest.raises(MemoryBudgetError, match="working arrays"):
        sample_direct(plan, field, fine_grid=(33, 9, 61), memory_budget=tiny)
    # and the same plan runs when the budget is raised: the blocks are as stated
    result = sample_direct(plan, field, fine_grid=fine_grid, memory_budget=64 << 20)
    assert np.isfinite(result["temperature"]).all()
    assert max(backing.reads) < 2 << 20


# acceptance: a model larger than the budget, never realised


class OnTheFly:
    """A (1, 60, 1801, 3600) float64 model (3.1 GB) made from the indices asked
    for; records every read. T = 200 + 1.5 k + 0.01 j + 0.003 i, with the 60
    levels evenly spaced in log pressure (p = 100 exp(-0.12 k) hPa), so that the
    field is exactly linear in log pressure, latitude and longitude."""

    shape = (1, 60, 1801, 3600)
    dtype = np.dtype("float64")
    DLNP = 0.12

    def __init__(self):
        self.reads = []

    @staticmethod
    def make(k, j, i):
        return (200.0 + 1.5 * k[:, None, None] + 0.01 * j[None, :, None]
                + 0.003 * i[None, None, :])

    def __getitem__(self, index):
        t, k, j, i = index
        assert isinstance(t, int)
        out = self.make(*(np.arange(*s.indices(n)) for s, n in
                          zip((k, j, i), self.shape[1:])))
        self.reads.append(out.nbytes)
        return out


def expected_blob(plan, measurement, fine_grid):
    """Independent blob value for a field linear in (lat, lon, ln p)."""
    lat0, lon0, p0, az = (float(plan[n].values.reshape(-1)[measurement]) for n in
                          ("latitude", "longitude", "pressure",
                           "horizontal_viewing_angle"))
    sig = [float(plan[n].values.reshape(-1)[measurement]) for n in
           ("sigma_x", "sigma_y", "sigma_z")]
    t = make_template(*sig, fine_grid, 4.0)
    lat, lon = place_nodes(lat0, lon0, az, t.x[:, None], t.y[None, :])
    pn = height_to_pressure(pressure_to_height(p0) + t.z)
    k = np.log(100.0 / pn) / OnTheFly.DLNP
    value = (200.0 + 1.5 * k[None, None, :] + 0.01 * (lat[:, :, None] + 90.0) / 0.1
             + 0.003 * (lon[:, :, None] % 360.0) / 0.1)
    return float(np.sum(t.weights() * value))


def test_a_model_larger_than_the_budget_is_sampled_within_it():
    backing = OnTheFly()
    field = GriddedField(np.arange(3600) * 0.1, np.arange(1801) * 0.1 - 90.0,
                         100.0 * np.exp(-OnTheFly.DLNP * np.arange(60)), backing,
                         np.array(["2007-01-01T12:00"], dtype="datetime64[us]"))
    model_bytes = int(np.prod(backing.shape)) * 8
    assert model_bytes > 3_000_000_000
    obs = make_obs(n_profiles=100, spacing_km=10.0, start=(45.0, 10.0), bearing=45.0,
                   heights=np.array([30.0, 40.0, 49.0]))
    from test_methods import characterisation
    plan = make_plan(obs, characterisation(), line_of_sight=np.full(100, 45.0))
    # DEFAULT_FINE_GRID, the fallback without a [sampling] table
    fine_grid = (33, 9, 61)
    n_meas = int(plan["valid"].values.sum())
    assert n_meas == 300
    peaks = {}
    for method in ("direct", "factored", "table"):
        field.clear_cache()
        backing.reads.clear()
        tracemalloc.start()
        before = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        kw = {"fine_grid": fine_grid, "memory_budget": BUDGET_TEST}
        if method == "direct":
            result = sample_direct(plan, field, **kw)
        elif method == "factored":
            result = sample_factored(plan, field, **kw)
        else:
            table = build_weights(plan, field, **kw)
            result = apply_weights(table, field, memory_budget=BUDGET_TEST)
        peak = tracemalloc.get_traced_memory()[1] - before
        tracemalloc.stop()
        total_read = sum(backing.reads)
        peaks[method] = (peak, max(backing.reads), total_read, len(backing.reads))
        margin = 40 << 20  # results, plan arrays and library overhead
        assert peak < BUDGET_TEST + margin, method
        assert max(backing.reads) < Shares(BUDGET_TEST).block, method
        assert total_read < 0.05 * model_bytes, method
        assert np.isfinite(result["temperature"]).all()
        # against the analytic expectation, on every 25th measurement
        for m in range(0, n_meas, 25):
            exact = expected_blob(plan, m, fine_grid)
            assert abs(result["temperature"].reshape(-1)[m] - exact) < 1e-9, (method, m)
        # and against the same field realised only on a window around the track
        crop = OnTheFly.make(np.arange(60), np.arange(1300, 1600), np.arange(50, 500))
        small = GriddedField(np.arange(50, 500) * 0.1,
                             np.arange(1300, 1600) * 0.1 - 90.0,
                             100.0 * np.exp(-OnTheFly.DLNP * np.arange(60)), crop)
        part = plan.isel(profile=slice(0, 100, 20))
        ref = sample_direct(part, small, fine_grid=fine_grid)
        np.testing.assert_allclose(result["temperature"][0:100:20], ref["temperature"],
                                   rtol=0, atol=1e-9)
        np.testing.assert_allclose(result["temperature_simple"][0:100:20],
                                   ref["temperature_simple"], rtol=0, atol=1e-9)
    for method, (peak, largest, total, reads) in peaks.items():
        print(f"{method}: budget {BUDGET_TEST / 2**20:.0f} MiB, traced peak "
              f"{peak / 2**20:.1f} MiB, largest read {largest / 2**20:.2f} MiB, "
              f"{reads} reads, {total / 2**20:.0f} MiB read = "
              f"{100 * total / model_bytes:.2f} % of the {model_bytes / 2**30:.1f} "
              "GiB model")


def test_estimates_cover_the_traced_peak():
    """The accounting constants in budget.py are at least the measured traced
    peak of one batch (m measurements) of each chunk function."""
    shares = Shares(1 << 30)
    cases = [("fixed", global_field(), plan_for((45.0, -10.0), n=4)),
             ("hybrid", hybrid_field(), plan_at([28.0, 33.0, 40.0, 46.0], n=4,
                                                spacing=100.0))]
    for fine_grid in ((33, 9, 13), (9, 3, 61)):
        for label, field, plan in cases:
            flat, _ = eng.prepare_plan(plan)
            index = np.flatnonzero(flat["valid"])
            lat0, lon0, p0, az = (flat[k][index] for k in (
                "latitude", "longitude", "pressure", "horizontal_viewing_angle"))
            sig = [float(flat[k][index[0]]) for k in ("sigma_x", "sigma_y",
                                                      "sigma_z")]
            template = make_template(*sig, fine_grid, 4.0)
            nh, nz = fine_grid[0] * fine_grid[1], fine_grid[2]
            pairs = 0
            if field.column_dependent:
                lat, lon, pr = eng._nodes(template, lat0, lon0, p0, az)
                block = field._auto_block([(lon[:, :, None], lat[:, :, None],
                                            pr[:, None, :]), (lon0, lat0, p0)], None)
                pairs = field.column_blobs(lon, lat, pr, block).u_col.size
            chunk = (eng._factored_chunk_columns if field.column_dependent
                     else eng._factored_chunk)
            for name, fn, estimate in (
                    ("direct", eng._direct_chunk,
                     direct_bytes(index.size, nh, nz, pairs)),
                    ("factored", chunk,
                     factored_bytes(index.size, nh, nz, pairs,
                                    field.column_dependent))):
                fn(field, template, lat0, lon0, p0, az, None, shares)  # warm
                tracemalloc.start()
                before = tracemalloc.get_traced_memory()[0]
                tracemalloc.reset_peak()
                fn(field, template, lat0, lon0, p0, az, None, shares)
                peak = tracemalloc.get_traced_memory()[1] - before
                tracemalloc.stop()
                print(f"{label} {name} nodes {fine_grid}: peak {peak / 1e6:.2f} MB, "
                      f"estimate {estimate / 1e6:.2f} MB")
                assert peak <= estimate, (label, name, fine_grid)


def test_apply_estimates_cover_the_traced_peak():
    """P_BYTES per entry pair (separable rows) and C_BYTES per stored cell
    (exception and centre rows) are at least the traced peak of the apply."""
    from atmosgw.sample import weights as wt
    from atmosgw.sample.budget import C_BYTES, P_BYTES
    shares = Shares(1 << 30)
    field = global_field()
    plan = plan_for((45.0, -10.0), n=40, spacing=60.0, los=[30.0] * 40)
    table = build_weights(plan, field, fine_grid=(33, 9, 13))
    h, v = table.h, table.v
    pairs = int((np.diff(h.indptr) * np.diff(v.indptr)).sum())
    cells = table.simple_w
    for name, fn, size, unit in (
            ("separable", lambda: wt._separable_rows(h, v, field, None, shares,
                                                     pairs), pairs, P_BYTES),
            ("cells", lambda: wt._cell_rows(cells, field, None, shares), cells.nnz,
             C_BYTES)):
        fn()
        tracemalloc.start()
        before = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        fn()
        peak = tracemalloc.get_traced_memory()[1] - before
        tracemalloc.stop()
        print(f"apply {name}: peak {peak / size:.0f} bytes per entry, constant {unit}")
        assert peak <= unit * size
