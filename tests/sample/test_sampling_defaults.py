"""Per-instrument default integration (the characterisation's [sampling] table).

The node counts and extent come, in order, from the argument, the plan (copied
from the characterisation by make_plan) and the package defaults. Results are
compared exactly: the same settings give the same arithmetic.
"""

import json

import numpy as np
import pytest
from builders import make_obs
from test_methods import characterisation

from atmosgw.sample.auto_fine_grid import choose_fine_grid
from atmosgw.sample.blob import DEFAULT_FINE_GRID
from atmosgw.sample.characterisation import read_characterisation
from atmosgw.sample.engine import sample_direct, sample_factored
from atmosgw.sample.fields import PlaneWave, synthetic_field
from atmosgw.sample.fields.analytic import field_on_grid
from atmosgw.sample.output import sample_model
from atmosgw.sample.plan import make_plan, sampling_settings
from atmosgw.sample.weights import apply_weights, build_weights


def with_sampling(fine_grid=(9, 3, 7), extent=3.5):
    char = characterisation()
    char["sampling"] = {"fine_grid": list(fine_grid), "extent_sigma": extent,
                        "source": "test"}
    return char


def test_the_sampling_table_is_checked():
    read_characterisation(with_sampling())
    char = with_sampling()
    char["sampling"]["fine_grid"] = (9, 3, 7)  # a tuple from Python is accepted
    read_characterisation(char)
    for bad in ({"fine_grid": [9, 3], "extent_sigma": 4.0, "source": "x"},
                {"fine_grid": [9, 4, 7], "extent_sigma": 4.0, "source": "x"},
                {"fine_grid": [9, 3, 7], "extent_sigma": 0.0, "source": "x"},
                {"fine_grid": [9, 3, 7], "extent_sigma": 4.0},
                {"fine_grid": [9, 3, 7], "extent_sigma": 4.0, "source": "x",
                 "nodez": 1},
                {"fine_grid": [9, True, 7], "extent_sigma": 4.0, "source": "x"}):
        char = characterisation()
        char["sampling"] = bad
        with pytest.raises(ValueError, match="sampling"):
            read_characterisation(char)


def test_instrument_files_carry_their_defaults():
    for name, fine_grid in (("HIRDLS", [49, 7, 31]), ("SABER", [49, 9, 31]),
                        ("MLS", [49, 5, 121])):
        char = read_characterisation(name.lower())
        assert char["sampling"]["fine_grid"] == fine_grid
        assert char["sampling"]["extent_sigma"] == 4.0


def test_settings_come_from_the_argument_then_the_plan_then_the_package():
    obs = make_obs(n_profiles=2)
    plan = make_plan(obs, with_sampling())
    assert plan.attrs["fine_grid"] == [9, 3, 7] and plan.attrs["extent_sigma"] == 3.5
    assert sampling_settings(plan) == ((9, 3, 7), 3.5)
    assert sampling_settings(plan, (5, 3, 5), None) == ((5, 3, 5), 3.5)
    assert sampling_settings(plan, None, 4.5) == ((9, 3, 7), 4.5)
    bare = make_plan(obs, characterisation())
    assert "fine_grid" not in bare.attrs
    assert sampling_settings(bare) == (tuple(DEFAULT_FINE_GRID), 4.0)


def test_every_route_uses_the_plan_defaults():
    obs = make_obs(n_profiles=3, heights=np.array([30.0, 40.0]))
    wave = PlaneWave(2.0, 0.004, 0.003, 2 * np.pi / 8.0, 0.4,
                     float(obs["latitude"].values[1, 0]),
                     float(obs["longitude"].values[1, 0]), 35.0)
    analytic = synthetic_field([wave], background=250.0)
    lon = np.arange(-40.0, 0.01, 0.5)
    lat = np.arange(30.0, 60.01, 0.5)
    grid = field_on_grid(analytic, lon, lat, np.geomspace(100.0, 0.1, 60))
    plan = make_plan(obs, with_sampling())
    # the default (automatic) counts start from the plan's and use its extent
    on_analytic, report_a = choose_fine_grid(plan, analytic)
    on_grid, report_g = choose_fine_grid(plan, grid)
    for report in (report_a, report_g):
        assert report["start"] == [9, 3, 7] and report["extent_sigma"] == 3.5
    given_a = {"fine_grid": on_analytic, "extent_sigma": 3.5}
    given_g = {"fine_grid": on_grid, "extent_sigma": 3.5}
    pairs = [(sample_direct(plan, analytic), sample_direct(plan, analytic, **given_a)),
             (sample_factored(plan, grid), sample_factored(plan, grid, **given_g)),
             (apply_weights(build_weights(plan, grid), grid),
              apply_weights(build_weights(plan, grid, **given_g), grid))]
    for default, given in pairs:
        np.testing.assert_array_equal(default["temperature"], given["temperature"])
    # and the plan's extent matters: the package extent gives a different answer
    other = sample_direct(plan, analytic, fine_grid=on_analytic, extent_sigma=4.0)
    assert np.nanmax(np.abs(other["temperature"] - pairs[0][0]["temperature"])) > 1e-6
    table = build_weights(plan, grid)
    assert table.settings["fine_grid"] == list(on_grid)
    assert table.settings["extent_sigma"] == 3.5
    assert table.settings["fine_grid_choice"]["start"] == [9, 3, 7]


def test_defaults_in_every_sample_model_route_linear_time_and_the_table_fallback():
    """The values computed (not only the record) follow the defaults: every
    method of sample_model, linear time, and apply_weights' direct-method
    fallback for a NaN cell all equal the same call with explicit nodes."""
    obs = make_obs(n_profiles=3, heights=np.array([30.0, 40.0]))
    wave = PlaneWave(2.0, 0.004, 0.003, 2 * np.pi / 8.0, 0.4,
                     float(obs["latitude"].values[1, 0]),
                     float(obs["longitude"].values[1, 0]), 35.0)
    analytic = synthetic_field([wave], background=250.0)
    t0 = obs["time"].values.min().astype("datetime64[us]")
    times = np.array([t0 - np.timedelta64(1, "h"), t0 + np.timedelta64(2, "h")])
    lon = np.arange(-40.0, 0.01, 0.5)
    lat = np.arange(30.0, 60.01, 0.5)
    grid = field_on_grid(analytic, lon, lat, np.geomspace(100.0, 0.1, 60), times)
    chosen, _ = choose_fine_grid(make_plan(obs, with_sampling()), grid)
    explicit = {"fine_grid": chosen, "extent_sigma": 3.5}
    for method in ("direct", "factored", "table", "auto"):
        for time in ("nearest", "linear"):
            a = sample_model(obs, grid, with_sampling(), method=method, time=time)
            b = sample_model(obs, grid, with_sampling(), method=method, time=time,
                             **explicit)
            np.testing.assert_array_equal(a["temperature"].values,
                                          b["temperature"].values, err_msg=method)
    # a NaN cell under the blob sends rows to the direct method at apply time
    values = np.asarray(grid._values).copy()
    j = int(np.argmin(np.abs(lat - obs["latitude"].values[1, 0])))
    i = int(np.argmin(np.abs(lon - obs["longitude"].values[1, 0])))
    values[:, :, j, i] = np.nan
    holed = type(grid)(lon, lat, np.geomspace(100.0, 0.1, 60)[::-1], values[:, ::-1],
                       times)
    plan = make_plan(obs, with_sampling())
    table = build_weights(plan, holed)
    applied = apply_weights(table, holed)
    explicit = {"fine_grid": tuple(table.settings["fine_grid"]), "extent_sigma": 3.5}
    direct = sample_direct(plan, holed, **explicit)
    np.testing.assert_allclose(applied["temperature"], direct["temperature"],
                               rtol=0, atol=1e-10, equal_nan=True)
    assert np.isfinite(direct["temperature"]).any()
    # the hole is under a blob (else the fallback would not have run)
    clean = sample_direct(plan, grid, **explicit)
    cut = direct["valid_weight_fraction"] < clean["valid_weight_fraction"] - 1e-9
    assert cut.any()


def test_sample_model_uses_and_records_the_instrument_defaults():
    obs = make_obs(n_profiles=2, heights=np.array([30.0, 40.0]))
    model = synthetic_field([], background=lambda z: 250.0 - 0.5 * z)
    out = sample_model(obs, model, with_sampling())
    options = json.loads(out.attrs["options"])
    chosen, _ = choose_fine_grid(make_plan(obs, with_sampling()), model)
    assert options["fine_grid"] == list(chosen) and options["extent_sigma"] == 3.5
    assert options["fine_grid_choice"]["start"] == [9, 3, 7]
    out = sample_model(obs, model, with_sampling(), fine_grid=(5, 3, 5))
    assert json.loads(out.attrs["options"])["fine_grid"] == [5, 3, 5]
