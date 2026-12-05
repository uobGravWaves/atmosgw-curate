"""Weight table: fixed masks, exception rows and field-dependent missing values.

Tolerances as in test_methods.py: 1e-10 K between methods (rounding of sums of a
few thousand products in different orders is about 1e-13 K), 1e-12 for
fractions and for sums of weights.
"""

import numpy as np
import pytest
from test_methods import (
    NODES,
    T_TOL,
    assert_same,
    global_field,
    plan_for,
)

from atmosgw.sample.engine import sample_direct
from atmosgw.sample.fields import GriddedField
from atmosgw.sample.weights import (
    EXCEPTION,
    SEPARABLE,
    apply_weights,
    build_weights,
    mask_from_field,
    outer_product_validity,
)


def with_nan_at(field, cells):
    """A copy of a field with NaN at the given (level, column) cells."""
    values = np.asarray(field.values()).copy()
    for k, c in cells:
        values[k, c] = np.nan
    return GriddedField(field.longitude, field.latitude, field.pressure,
                        values.reshape(field.pressure.size, field.latitude.size,
                                       field.longitude.size))


def nearest_cell(field, plan, profile, level):
    lat = plan["latitude"].values[profile, level]
    lon = plan["longitude"].values[profile, level] % 360.0
    j = int(np.argmin(np.abs(field.latitude - lat)))
    i = int(np.argmin(np.abs(field.longitude - lon)))
    k = int(np.argmin(np.abs(np.log(field.pressure / plan["pressure"].values[profile,
                                                                           level]))))
    return k, j * field.longitude.size + i


def test_outer_product_check_on_the_two_by_two_diagonal():
    # two columns, two levels, equal weights, only the diagonal valid
    diagonal = np.eye(2, dtype=bool)
    assert not outer_product_validity(diagonal)
    weights = 0.5 * diagonal  # diag(1/2, 1/2)
    singular = np.linalg.svd(weights, compute_uv=False)
    assert singular[1] > 0.4  # rank 2: no outer product H V^T represents it
    assert outer_product_validity(np.ones((2, 2), dtype=bool))
    assert outer_product_validity(np.array([[True, True], [False, False]]))
    assert outer_product_validity(np.zeros((2, 2), dtype=bool))
    assert outer_product_validity(np.array([[True, False], [True, False]]))
    batch = np.stack([diagonal, np.ones((2, 2), dtype=bool)])
    assert outer_product_validity(batch).tolist() == [False, True]


def test_masked_cell_applied_to_two_fields_through_one_table():
    base = global_field()
    plan = plan_for((45.0, -10.0))
    cell = nearest_cell(base, plan, 1, 1)
    field_a = with_nan_at(base, [cell])
    other = nearest_cell(base, plan, 2, 2)
    assert other != cell
    field_b = with_nan_at(base, [cell, other])  # a second, unmasked, NaN cell
    table = build_weights(plan, field_a, fine_grid=NODES,
                          fixed_mask=mask_from_field(field_a))
    assert table.counts["exception"] >= 1  # the NaN cell cuts nodes non-separably
    for field in (field_a, field_b):
        direct = sample_direct(plan, field, fine_grid=NODES)
        applied = apply_weights(table, field)
        assert_same(direct, applied)
    direct = sample_direct(plan, field_a, fine_grid=NODES)
    # the whole blob is on the grid, but the nodes using the NaN cell have no value
    assert abs(direct["on_grid_fraction"][1, 1] - 1.0) < 1e-12
    assert direct["valid_weight_fraction"][1, 1] < 1.0 - 1e-6
    # field B's extra NaN cell reduces the weight of the measurement it touches
    direct_b = sample_direct(plan, field_b, fine_grid=NODES)
    key = "valid_weight_fraction"
    assert direct_b[key][2, 2] < direct[key][2, 2]
    # row sums of every stored row are 1 and entries non-negative
    assert np.abs(np.asarray(table.w.sum(axis=1)).ravel() - 1).max() < 1e-12
    assert table.w.data.min() > 0


def test_non_separable_fixed_mask_needs_exception_rows():
    base = global_field()
    plan = plan_for((45.0, -10.0))
    k0, c0 = nearest_cell(base, plan, 1, 1)
    n_lat, n_lon = base.latitude.size, base.longitude.size
    # a field with a cross term between level and longitude index, so that a
    # separable (outer-product) weight matrix cannot reproduce the sampling:
    # T = 250 + 0.5 (k - k0)(i - i0) + 0.2 (j - j0)
    kk, jj, ii = np.meshgrid(np.arange(base.pressure.size), np.arange(n_lat),
                             np.arange(n_lon), indexing="ij")
    j0, i0 = divmod(c0, n_lon)
    cross = GriddedField(base.longitude, base.latitude, base.pressure,
                         250.0 + 0.5 * (kk - k0) * (ii - i0) + 0.2 * (jj - j0))
    # the mask exists only in memory: one invalid cell
    mask = np.ones((base.pressure.size, n_lat * n_lon), dtype=bool)
    mask[k0, c0] = False
    table = build_weights(plan, cross, fine_grid=NODES, fixed_mask=mask)
    assert table.kind[1 * plan.sizes["level"] + 1] == EXCEPTION
    assert table.counts["exception"] >= 1
    # the field the table is applied to has NaN in the masked cell: the direct
    # method sees the same missing node set
    holed = with_nan_at(cross, [(k0, c0)])
    direct = sample_direct(plan, holed, fine_grid=NODES)
    applied = apply_weights(table, holed)
    assert_same(direct, applied)
    assert np.isfinite(direct["temperature"]).all()

    # the best separable (rank-1) approximation of an exception row would be
    # wrong: compare on the finite field
    row = int(np.flatnonzero(table.exception_index == 1 * plan.sizes["level"] + 1)[0])
    block = table.w[row].toarray().reshape(base.pressure.size, n_lat * n_lon)
    levels = np.flatnonzero(block.any(axis=1))
    columns = np.flatnonzero(block.any(axis=0))
    sub = block[np.ix_(levels, columns)]
    u, s, vt = np.linalg.svd(sub)
    rank1 = s[0] * np.outer(u[:, 0], vt[0])
    values = np.asarray(cross.values())[np.ix_(levels, columns)]
    exact = float(np.sum(sub * values))
    approx = float(np.sum(rank1 * values) / np.sum(rank1))  # renormalised
    margin = abs(exact - approx)
    print(f"exception row: second singular value {s[1]:.3e} (first {s[0]:.3f}); "
          f"exact {exact:.6f} rank-1 {approx:.6f} margin {margin:.3e} K")
    assert s[1] > 1e-3 * s[0]  # the weights are not rank 1
    # dropping exception rows (using a separable stand-in) would be wrong by at
    # least this, 1e6 times the agreement tolerance
    assert margin > 1e-4
    # the stored row reproduces the table's own result (the masked cell has no weight)
    assert abs(exact - applied["temperature"][1, 1]) < T_TOL


def test_all_valid_mask_gives_only_separable_rows():
    base = global_field()
    plan = plan_for((45.0, -10.0))
    table = build_weights(plan, base, fine_grid=NODES, fixed_mask=mask_from_field(base))
    assert table.counts["separable"] == plan["valid"].values.sum()
    assert table.counts["exception"] == 0
    assert (table.kind[table.kind > 0] == SEPARABLE).all()
    assert_same(sample_direct(plan, base, fine_grid=NODES), apply_weights(table, base))


def test_fixed_mask_shape_is_checked():
    base = global_field()
    plan = plan_for((45.0, -10.0))
    with pytest.raises(ValueError, match="fixed_mask"):
        build_weights(plan, base, fine_grid=NODES,
                      fixed_mask=np.ones((3, 3), dtype=bool))


def test_fixed_mask_is_honoured_by_the_fallback_and_wins_over_finite_values():
    base = global_field()
    plan = plan_for((45.0, -10.0))
    cell = nearest_cell(base, plan, 1, 1)
    mask = np.ones((base.pressure.size, base.latitude.size * base.longitude.size),
                   dtype=bool)
    mask[cell] = False
    # the table is built on a finite field with the mask on one finite cell
    table = build_weights(plan, base, fine_grid=NODES, fixed_mask=mask)
    measurement = 1 * plan.sizes["level"] + 1
    assert table.kind[measurement] == EXCEPTION
    # a second cell that the stored row gives most weight to
    row = table.w[int(np.flatnonzero(table.exception_index == measurement)[0])]
    heaviest = int(row.indices[np.argmax(row.data)])
    neighbour = (heaviest // (base.latitude.size * base.longitude.size),
                 heaviest % (base.latitude.size * base.longitude.size))
    assert neighbour != cell
    only_mask = with_nan_at(base, [cell])
    both = with_nan_at(base, [cell, neighbour])
    # the mask wins: the field is finite in the masked cell, yet the answer is the
    # direct method's with that cell missing
    assert_same(sample_direct(plan, only_mask, fine_grid=NODES),
                apply_weights(table, base))
    # a new NaN in another cell of the same row sends it to the fallback, which
    # must still treat the masked cell as missing (before: it used the finite
    # value there, so the row's answer changed with the second NaN)
    new_nan = with_nan_at(base, [neighbour])
    direct = sample_direct(plan, both, fine_grid=NODES)
    applied = apply_weights(table, new_nan)
    assert_same(direct, applied)
    assert direct["valid_weight_fraction"][1, 1] < sample_direct(
        plan, only_mask, fine_grid=NODES)["valid_weight_fraction"][1, 1] - 1e-6


def test_table_checks_its_plan_and_refuses_a_bare_array():
    base = global_field()
    plan = plan_for((45.0, -10.0))
    table = build_weights(plan, base, fine_grid=NODES)
    plan["latitude"] += 0.5  # changing the caller's plan does not change the table
    assert_same(sample_direct(plan_for((45.0, -10.0)), base, fine_grid=NODES),
                apply_weights(table, base))
    apply_weights(table, base, plan=plan_for((45.0, -10.0)))
    with pytest.raises(ValueError, match="plan differs"):
        apply_weights(table, base, plan=plan)
    table.plan["latitude"] += 0.5  # the stored copy altered after the build
    with pytest.raises(ValueError, match="stored in the weight table"):
        apply_weights(table, base)
    with pytest.raises(TypeError, match="GriddedField"):
        apply_weights(table, np.asarray(base.values()))
