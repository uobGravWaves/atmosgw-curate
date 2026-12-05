"""The readers and the sampler on real model files (local data only).

Skipped (a skip is not a pass) if the data folder is not configured or the
files are absent. Each test caps its address space at 8 GiB while it runs
(``matlab_compare.limit_memory``, put back afterwards), opens the files lazily
and uses every 20th profile of 2007-01-01 (every 40th for MERRA-2, whose 0.5
degree grid is the slowest) of HIRDLS, SABER and MLS (``load_limb_sounders``,
native levels; HIRDLS with ``ViewDirectionAtNominalAltitude``, SABER with
``saber_los=True``, MLS with ``LineOfSightAngle``).

What is asserted, and why the bounds are what they are (the numbers observed on
2026-12-02, on the 0.5 km grid the loader then returned, and on 2026-12-04, on
native levels, are printed with ``-s`` and in ``docs/sample/validation.md``):

- the output passes ``atmosgw.curate.data.validate`` and every measurement
  between 18 and 60 km that the plan can sample (``valid``: points the loader
  removed have no position) has a value and ``on_grid_fraction`` 1 (the
  models' tops are at 0.01 hPa and their bottoms below 10 km); the output
  grids like the observations (``grid_limb_sounders(..., like=)``) and the
  result validates;
- sampled minus point value (the blob's effect), over those 18-60 km
  measurements (native levels reach further): rms below 1 K and largest
  value below 8 K (observed on the grid 0.12-0.17 K rms for HIRDLS and
  0.32-0.42 K for SABER, whose blob is much deeper, up to 4.2 K at the
  steepest gradients; native 0.14-0.21 K and 0.32-0.42 K, up to 4.5 K); for
  MLS, whose blob is 4 to 13 km deep, rms below 2.5 K and largest below 16 K
  (observed on the grid 1.43-1.65 K rms, largest 9.2-11.1 K, the five models
  alike; native 1.27-1.52 K, largest 7.4-8.2 K), and smooth in height (lag-1
  correlation of the difference along the profile above 0.3; observed 0.49 to
  0.8 on the grid, 0.41 to 0.86 native: the blob's vertical width is 1 to 4
  km, and native levels are a median 0.4 (SABER), 0.7 (HIRDLS) and 1.4 km
  (MLS) apart between 18 and 60 km);
- the direct, factored and table methods agree on 4 profiles to 1e-4 K, which
  is the float32 resolution of the stored temperature (observed: identical);
- nearest and linear time: rms difference below 1.5 K and largest below 12 K
  (waves moving between model steps 1 to 6 hours apart; the same models have
  point differences of the order of the wave amplitude, a few K).
"""

import time
import warnings

import matlab_compare as mc
import numpy as np
import pytest
from builders import make_obs
from test_methods import characterisation

from atmosgw.curate.data import validate
from atmosgw.curate.grid import grid_limb_sounders
from atmosgw.curate.obs import load_limb_sounders
from atmosgw.sample.engine import sample_direct
from atmosgw.sample.fields import open_era5, open_model, readers
from atmosgw.sample.output import sample_model
from atmosgw.sample.plan import make_plan

DAY = "2007-01-01"
CHAR = {"HIRDLS": "HIRDLS-TEMPERATURE-gaussian/2",
        "SABER": "SABER-TEMPERATURE-gaussian/1",
        "MLS": "MLS-TEMPERATURE-gaussian/2"}
MODELS = {"era5": {}, "era5 matlab": {"surface_pressure": "matlab"}, "jawara": {},
          "jra3q": {}, "merra2": {}}
STRIDE = {"merra2": 40}
BOUNDS = {"MLS": (2.5, 16.0)}  # blob minus point (rms, largest), K; see the docstring


def _need(**files):
    """Skip unless every file exists: ``model=(relative paths in its folder)``,
    the folder resolved as the readers do (``readers._root``)."""
    for name, relative in files.items():
        try:
            root = readers._root(name, None)
        except Exception as error:
            pytest.skip(f"no data folder for {name}: {error}")
        for file in relative:
            if not (root / file).is_file():
                pytest.skip(f"{root / file} not found")


@pytest.fixture(scope="module")
def capped():
    previous = mc.limit_memory(8.0)
    try:
        yield
    finally:
        mc.restore_memory(previous)


@pytest.fixture(scope="module")
def observations(capped):
    _need(era5=("2007/era5_2007d001.nc", "2007/era5_2007d002.nc"),
          jawara=("2007/jawara_t_20070101.nc", "2007/jawara_t_20070102.nc"),
          jra3q=("2007/jra3q_t_20070101.nc", "2007/jra3q_t_20070102.nc"),
          merra2=("2007/merra2_t_2007001.nc", "2007/merra2_t_2007002.nc"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return {
                "HIRDLS": load_limb_sounders(
                    DAY, "HIRDLS", additional_vars=["ViewDirectionAtNominalAltitude"]),
                "SABER": load_limb_sounders(DAY, "SABER", saber_los=True),
                "MLS": load_limb_sounders(
                    DAY, "MLS", additional_vars=["LineOfSightAngle"])}
        except Exception as error:  # observation data absent
            pytest.skip(f"observations not available: {type(error).__name__}: "
                        f"{str(error)[:100]}")


def _subset(obs, stride):
    return obs.isel(profile=slice(None, None, stride))


def _span(obs):
    # (native levels padded with NaT)
    time = obs["time"].values
    time = time[~np.isnat(time)]
    return time.min(), time.max()


@pytest.mark.parametrize("instrument", ["HIRDLS", "SABER", "MLS"])
@pytest.mark.parametrize("model", list(MODELS))
def test_sampling_real_models(observations, model, instrument, record_property):
    stride = STRIDE.get(model, 20)
    obs = _subset(observations[instrument], stride)
    start = time.time()
    name = model.split()[0]
    field = open_model(name, _span(obs), **MODELS[model])
    kw = {"fine_grid": (17, 5, 31)}
    out = sample_model(obs, field, CHAR[instrument], method="auto", **kw)
    seconds = time.time() - start
    validate(out, "profile")
    validate(grid_limb_sounders(out, like=grid_limb_sounders(obs)), "profile")
    with np.errstate(invalid="ignore"):
        inner = (out["altitude"].values >= 18.0) & (out["altitude"].values <= 60.0)
    inner &= make_plan(obs, CHAR[instrument])["valid"].values
    temperature = out["temperature"].values.astype(np.float64)
    assert np.isfinite(temperature[inner]).all(), "a measurement has no value"
    assert (out["on_grid_fraction"].values[inner] >= 1 - 1e-6).all()
    diff = temperature - out["temperature_simple"].values.astype(np.float64)
    diff[~inner] = np.nan  # (18-60 km, as the 0.5 km grid the bounds were set on)
    rms = float(np.sqrt(np.nanmean(diff ** 2)))
    largest = float(np.nanmax(np.abs(diff)))
    # smoothness: lag-1 correlation of the difference along each profile
    a, b = diff[:, :-1], diff[:, 1:]
    good = np.isfinite(a) & np.isfinite(b)
    corr = float(np.sum(a[good] * b[good]) / np.sqrt(np.sum(a[good] ** 2)
                                                     * np.sum(b[good] ** 2)))
    print(f"{model} {instrument}: {obs.sizes['profile']} profiles, {field.times.size} "
          f"steps, {seconds:.1f} s; blob minus point rms {rms:.3f} K, max "
          f"{largest:.2f} K, lag-1 correlation {corr:.3f}")
    for key, value in (("rms", rms), ("max", largest), ("lag1", corr), ("s", seconds)):
        record_property(f"{model}_{instrument}_{key}", value)
    rms_bound, max_bound = BOUNDS.get(instrument, (1.0, 8.0))
    assert rms < rms_bound and largest < max_bound and corr > 0.3


@pytest.mark.parametrize("model", ["era5", "jra3q"])
def test_routes_and_time_interpolation_on_real_models(observations, model):
    obs = _subset(observations["HIRDLS"], 20)
    few = obs.isel(profile=slice(0, 4))
    field = open_model(model, _span(obs))
    kw = {"fine_grid": (17, 5, 31)}
    direct = sample_model(few, field, CHAR["HIRDLS"], method="direct", **kw)
    factored = sample_model(few, field, CHAR["HIRDLS"], method="factored", **kw)
    table = sample_model(few, field, CHAR["HIRDLS"], method="table", **kw)
    diff_f = np.nanmax(np.abs(direct["temperature"].values.astype(np.float64)
                              - factored["temperature"].values))
    diff_t = np.nanmax(np.abs(direct["temperature"].values.astype(np.float64)
                              - table["temperature"].values))
    # the stored values are float32: compare at its resolution (3e-5 K at 250 K)
    near = sample_model(obs, field, CHAR["HIRDLS"], method="auto", **kw)
    lin = sample_model(obs, field, CHAR["HIRDLS"], method="auto", time="linear", **kw)
    d = lin["temperature"].values.astype(np.float64) - near["temperature"].values
    inside = np.isfinite(d)
    # (share of the measurements that nearest time sampled: native levels are
    # NaN padded)
    covered = inside.sum() / np.isfinite(near["temperature"].values).sum()
    rms = float(np.sqrt(np.mean(d[inside] ** 2)))
    largest = float(np.abs(d[inside]).max())
    step = np.diff(field.times).astype("timedelta64[h]").max()
    print(f"{model}: direct-factored {diff_f:.2e} K, direct-table {diff_t:.2e} K "
          f"(float32 output); nearest vs linear: {covered:.4f} with a value, "
          f"rms {rms:.3f} K, max {largest:.2f} K, model step {step}")
    assert diff_f < 1e-4 and diff_t < 1e-4
    assert covered > 0.95 and rms < 1.5 and largest < 12.0


def test_new_format_era5_on_a_synthetic_track(capped):
    _need(era5=("2020/era5_2020d020.nc",))
    when = np.datetime64("2020-01-20T10:00", "us")
    obs = make_obs(n_profiles=6, spacing_km=200.0, start=(45.0, 10.0),
                   heights=np.arange(20.0, 60.1, 5.0))
    obs["time"] = obs["time"] + (when - np.datetime64("2007-01-01T12:00", "us"))
    plan = make_plan(obs, characterisation(), line_of_sight=np.full(6, 45.0))
    field = open_era5((when, when + np.timedelta64(100, "s")))
    assert field.times.size == 2 and "hybrid" in field.description
    out = sample_direct(plan, field, fine_grid=(17, 5, 31))
    t = out["temperature"]
    print(f"new format 2020-01-20: {field.description}; temperature "
          f"{np.nanmin(t):.1f} to {np.nanmax(t):.1f} K, on-grid min "
          f"{np.nanmin(out['on_grid_fraction']):.3f}")
    assert np.isfinite(t).all() and (out["on_grid_fraction"] > 1 - 1e-9).all()
    assert 150 < np.nanmin(t) and np.nanmax(t) < 320
    # temperature falls through the stratosphere at 45 N in January then rises
    # above the stratopause; the point value is within 3 K of the blob value
    assert np.abs(t - out["temperature_simple"]).max() < 3.0
