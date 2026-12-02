"""Per-instrument default integration (the characterisation's [sampling] table).

The node counts and extent come, in order, from the argument, the plan (copied
from the characterisation by make_plan) and the package defaults. Results are
compared exactly: the same settings give the same arithmetic.
"""

import json

import numpy as np
import pytest
from builders import make_obs
from test_routes import characterisation

from atmosgw.sample import (
    DEFAULT_NODES,
    PlaneWave,
    apply_weights,
    build_weights,
    make_plan,
    read_characterisation,
    sample_direct,
    sample_factored,
    sample_model,
    synthetic_field,
)
from atmosgw.sample.fields.analytic import field_on_grid
from atmosgw.sample.plan import sampling_settings


def with_sampling(nodes=(9, 3, 7), extent=3.5):
    char = characterisation()
    char["sampling"] = {"nodes": list(nodes), "extent_sigma": extent, "source": "test"}
    return char


def test_the_sampling_table_is_checked():
    read_characterisation(with_sampling())
    for bad in ({"nodes": [9, 3], "extent_sigma": 4.0, "source": "x"},
                {"nodes": [9, 4, 7], "extent_sigma": 4.0, "source": "x"},
                {"nodes": [9, 3, 7], "extent_sigma": 0.0, "source": "x"},
                {"nodes": [9, 3, 7], "extent_sigma": 4.0}):
        char = characterisation()
        char["sampling"] = bad
        with pytest.raises(ValueError, match="sampling"):
            read_characterisation(char)


def test_instrument_files_carry_their_defaults():
    for name, nodes in (("HIRDLS", [49, 7, 31]), ("SABER", [49, 9, 31]),
                        ("MLS", [49, 5, 121])):
        char = read_characterisation(f"{name}-TEMPERATURE-gaussian/1")
        assert char["sampling"]["nodes"] == nodes
        assert char["sampling"]["extent_sigma"] == 4.0


def test_settings_come_from_the_argument_then_the_plan_then_the_package():
    obs = make_obs(n_profiles=2)
    plan = make_plan(obs, with_sampling())
    assert plan.attrs["nodes"] == [9, 3, 7] and plan.attrs["extent_sigma"] == 3.5
    assert sampling_settings(plan) == ((9, 3, 7), 3.5)
    assert sampling_settings(plan, (5, 3, 5), None) == ((5, 3, 5), 3.5)
    assert sampling_settings(plan, None, 4.5) == ((9, 3, 7), 4.5)
    bare = make_plan(obs, characterisation())
    assert "nodes" not in bare.attrs
    assert sampling_settings(bare) == (tuple(DEFAULT_NODES), 4.0)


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
    explicit = {"nodes": (9, 3, 7), "extent_sigma": 3.5}
    pairs = [(sample_direct(plan, analytic), sample_direct(plan, analytic, **explicit)),
             (sample_factored(plan, grid), sample_factored(plan, grid, **explicit)),
             (apply_weights(build_weights(plan, grid), grid),
              apply_weights(build_weights(plan, grid, **explicit), grid))]
    for default, given in pairs:
        np.testing.assert_array_equal(default["temperature"], given["temperature"])
    # and the defaults matter: the package defaults give a different answer
    other = sample_direct(plan, analytic, nodes=DEFAULT_NODES, extent_sigma=4.0)
    assert np.nanmax(np.abs(other["temperature"] - pairs[0][0]["temperature"])) > 1e-6
    table = build_weights(plan, grid)
    assert table.settings["nodes"] == [9, 3, 7]
    assert table.settings["extent_sigma"] == 3.5


def test_sample_model_uses_and_records_the_instrument_defaults():
    obs = make_obs(n_profiles=2, heights=np.array([30.0, 40.0]))
    model = synthetic_field([], background=lambda z: 250.0 - 0.5 * z)
    out = sample_model(obs, model, with_sampling())
    options = json.loads(out.attrs["options"])
    assert options["nodes"] == [9, 3, 7] and options["extent_sigma"] == 3.5
    out = sample_model(obs, model, with_sampling(), nodes=(5, 3, 5))
    assert json.loads(out.attrs["options"])["nodes"] == [5, 3, 5]
