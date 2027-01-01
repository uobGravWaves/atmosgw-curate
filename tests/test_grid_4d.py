"""grid_4d format, grid.grid_4d, detrend on it and analyse_waves "grid_3dp1"."""
# ruff: noqa: E741  (l is the standard y-wavenumber symbol)

import json

import numpy as np
import pytest
import xarray as xr
from ndst import ndst
from ndst._core import fft_scale_vector, hermitian_fftn

import atmosgw as gw
from atmosgw.curate.analysis import _grid_3dp1
from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.data import validate

X = np.arange(0, 800, 25.0)
Y = np.arange(0, 600, 25.0)
Z = np.arange(20, 46, 1.0)
T0 = np.datetime64("2007-01-01T00")


def plane_wave(k, l, m, f, n_t=25, dt_h=1.0, amplitude=2.0, z=Z):
    """A 4-D cosine of 2 pi (k x + l y + m z - f t) on 240 K; f in s^-1."""
    times = T0 + (np.arange(n_t) * dt_h * 3600).astype("timedelta64[s]")
    s = (times - times[0]) / np.timedelta64(1, "s")
    phase = 2 * np.pi * (k * X[None, :, None, None] + l * Y[None, None, :, None]
                         + m * z[None, None, None, :] - f * s[:, None, None, None])
    ds = xr.Dataset({"temperature": (("time", "x", "y", "level"),
                                     240 + amplitude * np.cos(phase))},
                    coords={"time": times, "x": X, "y": Y, "level": z})
    return gw.grid_4d(ds, centre=(-50.0, -60.0))


def interior(da):
    return da.isel(time=slice(4, -4), x=slice(6, -6), y=slice(6, -6),
                   level=slice(4, -4)).values


def test_format_and_netcdf_round_trip(tmp_path):
    g = plane_wave(1 / 200, 1 / 300, 1 / 8, 1 / 36000, n_t=3)
    validate(g, "grid_4d")
    gw.to_netcdf(g, tmp_path / "g.nc")
    back = gw.load_netcdf(tmp_path / "g.nc")
    assert back.attrs["format"] == "grid_4d"
    np.testing.assert_array_equal(back.temperature.values, g.temperature.values)


def test_grid_4d_from_field_interpolates():
    # a field linear in latitude and in ln p is reproduced exactly
    p = np.array([100.0, 50, 10, 5, 1])
    lat, lon = np.arange(-30, 31, 1.0), np.arange(0, 360, 1.0)
    times = T0 + np.arange(4) * np.timedelta64(3, "h")
    v = 200 + 0.1 * lat[None, None, :, None] + np.log(p)[None, :, None, None]
    v = np.broadcast_to(v, (4, 5, lat.size, lon.size)).copy()
    src = xr.Dataset({"temperature": (("time", "pressure", "latitude", "longitude"),
                                      v)},
                     coords={"time": times, "pressure": ("pressure", p,
                                                         {"units": "hPa"}),
                             "latitude": lat, "longitude": lon})
    g = gw.grid_4d(gw.from_dataset(src), centre=(0.0, 10.0),
                   x_km=np.arange(-200, 201, 100.0), y_km=np.arange(-200, 201, 100.0),
                   altitude_km=np.arange(20, 40, 5.0), times=times[1:])
    validate(g, "grid_4d")
    expected = (200 + 0.1 * g.latitude.values[None, :, :, None]
                + np.log(height_to_pressure(g.altitude.values))[None, None, None])
    np.testing.assert_allclose(g.temperature.values, np.broadcast_to(
        expected, g.temperature.shape), atol=1e-4)
    assert g.sizes["time"] == 3
    # x is east and y north at the centre
    assert g.longitude.values[-1, 2] > 10 > g.longitude.values[0, 2]
    assert g.latitude.values[2, -1] > 0 > g.latitude.values[2, 0]


def test_irregular_axis_refused():
    g = plane_wave(1 / 200, 1 / 300, 1 / 8, 1 / 36000, n_t=3)
    ds = xr.Dataset({"temperature": g.temperature},
                    coords={"x": np.r_[X[:-1], X[-1] + 10], "y": Y, "level": Z})
    with pytest.raises(ValueError, match="not regular"):
        gw.grid_4d(ds, centre=(0, 0))


def test_detrend_needs_a_preset_and_works_along_time():
    g = plane_wave(1 / 200, 1 / 300, 1 / 8, 1 / 36000, n_t=9)
    with pytest.raises(ValueError, match="no default detrend"):
        gw.detrend(g)
    # a slow drift in time is removed by a running mean along time
    drift = g.copy()
    hours = np.arange(9.0)[:, None, None, None]
    drift["temperature"] = g.temperature + 0.5 * hours
    d = gw.detrend(drift, steps=[("smooth", {"filter": "highpass", "dim": "time",
                                             "window": 5})])
    validate(d, "grid_4d")
    mid = d.temperature_background.isel(time=4).values
    np.testing.assert_allclose(mid.mean(), 240 + 2.0, atol=0.05)


def test_voices_are_ndst_voices():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 8, 6, 10))
    spacing, c = np.array([25.0, 30.0, 1.5]), np.full(3, 0.25)
    scales = np.array([[1.0, -2, 3], [2, 1, -1], [1, 3, 2]])
    mask = _grid_3dp1.nph_hilbertmask(x.shape[1:]).astype(np.float32)
    vectors = [fft_scale_vector(n).astype(float) for n in x.shape[1:]]
    for t in range(x.shape[0]):
        st = ndst(x[t], scales, spacing, c, "full", "noboost")
        spec = hermitian_fftn(x[t] - np.mean(x[t])).astype(np.complex64) * mask
        for k in range(scales.shape[1]):
            window = _grid_3dp1._window(vectors, scales[:, k], c).astype(np.float32)
            voice = np.fft.ifftn(spec * window).astype(np.complex64)
            np.testing.assert_allclose(voice, st["ST"][..., k], rtol=0,
                                       atol=1e-6)


def test_boost_is_ndsts():
    # given ndst's own strongest voice, _boost gives ndst's boosted amplitude
    rng = np.random.default_rng(2)
    x = rng.standard_normal((2, 8, 6, 10))
    scales = np.array([[1.0, -2, 3], [2, 1, -1], [1, 3, 2]])
    args = (scales, np.array([25.0, 30.0, 1.5]), np.full(3, 0.25))
    mask = _grid_3dp1.nph_hilbertmask(x.shape[1:]).astype(np.float32)
    spec = np.stack([hermitian_fftn(s - np.mean(s)).astype(np.complex64) * mask
                     for s in x])
    plain = np.stack([ndst(s, *args, "noboost")["C"] for s in x])
    want = np.stack([ndst(s, *args)["A"] for s in x])
    got = _grid_3dp1._boost(spec, plain, np.abs(plain))
    np.testing.assert_allclose(got, want, rtol=1e-4)


def test_hilbert_is_ndsts_and_plane_wave():
    # the largest window over the scales gives ndst's HA (float32 rounding)
    rng = np.random.default_rng(2)
    x = rng.standard_normal((2, 8, 6, 10))
    scales = np.array([[1.0, -2, 3], [2, 1, -1], [1, 3, 2]])
    spacing, c = np.array([25.0, 30.0, 1.5]), np.full(3, 0.25)
    mask = _grid_3dp1.nph_hilbertmask(x.shape[1:])
    spec = np.stack([hermitian_fftn(s - np.mean(s)).astype(np.complex64)
                     * mask.astype(np.float32) for s in x])
    vectors = [fft_scale_vector(n).astype(float) for n in x.shape[1:]]
    largest = np.max([_grid_3dp1._window(vectors, scales[:, k], c)
                      for k in range(scales.shape[1])], axis=0)
    want = np.stack([ndst(s, scales, spacing, c, "noboost")["HA"] for s in x])
    got = _grid_3dp1._hilbert(spec, largest, mask)
    np.testing.assert_allclose(got, want, rtol=1e-5)
    g = plane_wave(1 / 170, -1 / 230, 1 / 6.5, 1 / (8 * 3600))
    d = gw.detrend(g, steps=[("polynomial", {"order": 0, "dim": "x"})])
    r = gw.analyse_waves(d, "grid_3dp1", n_scales=50)
    np.testing.assert_allclose(np.median(interior(r.amplitude_hilbert)), 2.0,
                               rtol=0.05)
    assert gw.wave_parameters(r, d, amplitude="hilbert").attrs["parameters"]


def test_boosted_plane_wave_and_option():
    # off the Fourier bins the voice reads low; boosting brings it near the truth
    g = plane_wave(1 / 170, -1 / 230, 1 / 6.5, 1 / (8 * 3600))
    d = gw.detrend(g, steps=[("polynomial", {"order": 0, "dim": "x"})])
    r = gw.analyse_waves(d, "grid_3dp1", n_scales=50)
    assert np.median(interior(r.amplitude_voice)) < 1.96
    np.testing.assert_allclose(np.median(interior(r.amplitude_boosted)), 2.0,
                               rtol=0.05)
    np.testing.assert_allclose(r.boost_factor, r.amplitude_boosted
                               / r.amplitude_voice, rtol=1e-5)
    assert json.loads(r.attrs["analysis"])["options"]["boost"] is True
    p = gw.wave_parameters(r, d, amplitude="boosted")
    assert p.attrs["parameters"]
    off = gw.analyse_waves(d, "grid_3dp1", n_scales=50, boost=False)
    assert "amplitude_boosted" not in off and "boost_factor" not in off
    np.testing.assert_array_equal(off.amplitude_voice, r.amplitude_voice)


@pytest.mark.parametrize("k, l, m, f", [
    (1 / 200, -1 / 300, 1 / 6.5, 1 / (8 * 3600)),     # phase along +(k, l, m)
    (-1 / 160, 1 / 200, 1 / 6.5, -1 / (5 * 3600)),    # f < 0
])
def test_known_wave_end_to_end(k, l, m, f):
    g = plane_wave(k, l, m, f)
    d = gw.detrend(g, steps=[("polynomial", {"order": 0, "dim": "x"})])
    r = gw.analyse_waves(d, "grid_3dp1", n_scales=50)
    assert r.attrs["format"] == "wave_record_grid_4d"
    # wavenumbers on the FFT bins of the grid, signed with m > 0
    sign = 1.0 if m > 0 else -1.0
    bins = (1 / (X.size * 25.0), 1 / (Y.size * 25.0), 1 / (Z.size * 1.0))
    for name, value, step in (("wavenumber_x", k, bins[0]),
                              ("wavenumber_y", l, bins[1]),
                              ("wavenumber_level", m, bins[2])):
        got = np.median(interior(r[name]))
        assert abs(got - sign * value) <= step / 2, name
    np.testing.assert_allclose(np.median(interior(r.frequency)), sign * f,
                               rtol=0.01)
    np.testing.assert_allclose(np.median(interior(r.amplitude_covarying)), 2.0,
                               rtol=0.05)
    assert not np.any(interior(r.wave_flag))
    p = gw.wave_parameters(r, d)
    np.testing.assert_allclose(np.median(interior(p.period)),
                               1 / abs(f) / 3600, rtol=0.01)
    # ground-based phase speed: |f| / |k_h|, the sign relative to direction
    kh = np.hypot(k, l)
    np.testing.assert_allclose(np.median(np.abs(interior(p.phase_speed))),
                               abs(f) / kh * 1e3, rtol=0.05)


def test_intrinsic_frequency_with_background_wind():
    k, l, m, f = 1 / 200, 1 / 600, 1 / 6.5, 1 / (8 * 3600)
    g = plane_wave(k, l, m, f)
    d = gw.detrend(g, steps=[("polynomial", {"order": 0, "dim": "x"})])
    r = gw.analyse_waves(d, "grid_3dp1", n_scales=50)
    for name, value in (("eastward_wind_background", 10.0),
                        ("northward_wind_background", 0.0)):
        d[name] = (d.temperature.dims, np.full(d.temperature.shape, value,
                                               np.float32))
    p = gw.wave_parameters(r, d)
    # after the upward flip the wavevector is -(k, l, m), frequency -f
    k_east = np.median(interior(p.wavenumber_zonal))
    expected = 2 * np.pi * (-f - k_east * 10.0 / 1e3)
    np.testing.assert_allclose(np.median(interior(p.intrinsic_frequency)),
                               expected, rtol=0.02)
    # intrinsic > 0 after the flip: upward energy, not flagged
    assert expected > 0 and not np.any(interior(p.wave_flag) & 2048)
    # with no wind the same wave has intrinsic -f < 0: flagged (bit 2048)
    d["eastward_wind_background"][:] = 0.0
    q = gw.wave_parameters(r, d)
    assert np.all(interior(q.wave_flag) & 2048)
    assert "frequency_not_upward" in q.wave_flag.attrs["flag_meanings"]


@pytest.mark.parametrize("k, l", [
    (1 / 200, 0.0),                          # along x, exactly
    (0.0, 1 / 200),                          # along y, exactly
    pytest.param(np.cos(np.radians(3)) / 200, np.sin(np.radians(3)) / 200,
                 marks=pytest.mark.slow),    # 3 deg off x
])
def test_axis_aligned_wave(k, l):
    # ndst drops scales with a zero component; grid_3dp1 allows horizontal zeros
    # (before: amplitude 0.08-0.4 of truth, direction 15-18 deg off)
    m, f = 4 / 26, 1 / (8 * 3600)
    g = plane_wave(k, l, m, f)
    d = gw.detrend(g, steps=[("polynomial", {"order": 0, "dim": "level"})])
    r = gw.analyse_waves(d, "grid_3dp1", n_scales=200)
    np.testing.assert_allclose(np.median(interior(r.amplitude_covarying)), 2.0,
                               rtol=0.05)
    bins = (1 / (X.size * 25.0), 1 / (Y.size * 25.0))
    for name, value, step in (("wavenumber_x", k, bins[0]),
                              ("wavenumber_y", l, bins[1])):
        assert abs(np.median(interior(r[name])) - value) <= step / 2, name


@pytest.mark.slow
def test_axis_aligned_packet_is_localised():
    # a packet along x, Gaussian across it (sigma 100 km). The zero-l window is as
    # wide as scale 1's (ndst 'zeroscales'), so the packet is found where it is but
    # only coarsely localised across x, as near-axis packets always were. A window
    # sized from |k_h| localised it well (0.9 of the peak) but won on noise.
    k, m, f, sigma = 1 / 200, 4 / 26, 1 / (8 * 3600), 100.0
    g = plane_wave(k, 0.0, m, f)
    env = np.exp(-((Y - Y.mean()) ** 2) / (2 * sigma ** 2))
    g["temperature"] = 240 + (g.temperature - 240) * xr.DataArray(env, dims="y")
    d = gw.detrend(g, steps=[("polynomial", {"order": 0, "dim": "level"})])
    r = gw.analyse_waves(d, "grid_3dp1", n_scales=200)
    profile = r.amplitude_covarying.isel(time=12, x=16, level=13).values
    # observed: peak 0.56 of truth at the centre, FWHM 22 points (truth 10),
    # 0.28 at the edges, l = 0 (direction right); old rule: plane wave 0.08
    assert abs(np.argmax(profile) - np.argmax(env)) <= 1
    assert 0.45 < profile.max() / 2.0 < 0.7
    assert np.median(np.abs(interior(r.wavenumber_y))) == 0


def test_zero_scales_not_favoured_on_noise():
    rng = np.random.default_rng(3)
    shape = (5, X.size, Y.size, Z.size)
    ds = xr.Dataset({"temperature": (("time", "x", "y", "level"),
                                     240 + rng.standard_normal(shape))},
                    coords={"time": T0 + np.arange(5) * np.timedelta64(1, "h"),
                            "x": X, "y": Y, "level": Z})
    d = gw.detrend(gw.grid_4d(ds, centre=(-50.0, -60.0)),
                   steps=[("polynomial", {"order": 0, "dim": "level"})])
    r = gw.analyse_waves(d, "grid_3dp1", n_scales=300)
    zero = (r.wavenumber_x.values == 0) | (r.wavenumber_y.values == 0)
    assert zero.mean() < 0.01  # observed 4e-5


def test_grid_centred_on_a_pole_keeps_its_shape():
    # the tangent-plane nodes are congruent wherever the centre is: at a pole
    # as at the equator (2026-12-11: reckon's 0/0 there, errors of ~400 km)
    from atmosgw.curate.geodesy import haversine
    from atmosgw.curate.grid.grid_4d import _plane_to_earth
    x = y = np.arange(-600.0, 601.0, 200.0)

    def pairwise(lat0):
        lat, lon = (np.ravel(v) for v in _plane_to_earth((lat0, 10.0), x, y))
        return haversine(lat[:, None], lon[:, None], lat[None, :], lon[None, :])

    for pole in (90.0, -90.0):
        np.testing.assert_allclose(pairwise(pole), pairwise(0.0), rtol=0, atol=1e-6)


def test_missing_time_step_does_not_attenuate_its_neighbours():
    # a step with no value (a missing model output time) used to pull the
    # neighbours' covarying amplitude down to 0.77x, unflagged
    g = plane_wave(1 / 200, -1 / 300, 1 / 6.5, 1 / (8 * 3600), n_t=13)
    d = gw.detrend(g, steps=[("polynomial", {"order": 0, "dim": "x"})])
    d["temperature_perturbation"][dict(time=6)] = np.nan
    r = gw.analyse_waves(d, "grid_3dp1", n_scales=50)
    for t in (4, 5, 7, 8):
        step = r.isel(time=t, x=slice(6, -6), y=slice(6, -6), level=slice(4, -4))
        np.testing.assert_allclose(np.median(step.amplitude_covarying.values), 2.0,
                                   rtol=0.02)
        assert not np.any(step.wave_flag.values)
    assert np.all(r.wave_flag.isel(time=6).values
                  & r.wave_flag.attrs["flag_masks"][3])


@pytest.mark.parametrize("option", [
    {"c": 0}, {"c": -0.25}, {"c": np.nan}, {"c": [0.25, 0.25, 0.25, 0]},
    {"n_scales": 0}, {"n_scales": -5}, {"n_scales": 2.7},
    {"min_wavelength_km": 500, "max_wavelength_km": 100},
    {"min_wavelength_km": -1}, {"max_wavelength_km": 0},
    {"zero_horizontal_wavenumbers": "no"}, {"link": "z"}, {"link": 3}, {"boost": 1},
])
def test_invalid_options_are_refused(option):
    g = plane_wave(1 / 200, -1 / 300, 1 / 6.5, 1 / (8 * 3600), n_t=3)
    d = gw.detrend(g, steps=[("polynomial", {"order": 0, "dim": "x"})])
    with pytest.raises(ValueError):
        gw.analyse_waves(d, "grid_3dp1", **{"n_scales": 20, **option})


# link: the dimension linked by adjacent-step cospectra (time by default)
STEP = {"time": 3600.0, "x": 25.0, "y": 25.0, "level": 1.0}
SLOT = {"x": 0, "y": 1, "level": 2, "time": 3}
NAMES = ("wavenumber_x", "wavenumber_y", "wavenumber_level", "frequency")
ON_BINS = (1 / 200, -1 / 300, 4 / 26, 1 / (5 * 3600))  # (k, l, m, f) on the bins


def _linked_wave(link, value):
    """(k, l, m, f) on the Fourier bins but for the linked component, value."""
    truth = list(ON_BINS)
    truth[SLOT[link]] = value
    return truth


def _medians(r):
    return np.array([np.median(interior(r[n])) for n in NAMES])


@pytest.mark.parametrize("link, value", [
    ("level", 1 / 15), ("level", -1 / 15),            # off the 1/26 km-1 bins
    ("x", 1 / 170), ("x", -1 / 170), ("y", 1 / 230), ("y", -1 / 230),
    ("time", 1 / (7 * 3600)), ("time", -1 / (7 * 3600)),
])
def test_link_recovers_plane_wave(link, value):
    # truth by construction; the linked component is not quantised to the bins
    truth = np.array(_linked_wave(link, value))
    g = plane_wave(*truth)
    d = gw.detrend(g, steps=[("polynomial", {"order": 0, "dim": "x"})])
    r = gw.analyse_waves(d, "grid_3dp1", n_scales=50, link=link)
    # reported with m > 0: the whole wave's sign follows m
    expected = truth * np.sign(truth[2])
    np.testing.assert_allclose(_medians(r), expected, rtol=1e-3)
    np.testing.assert_allclose(np.median(interior(r.amplitude_covarying)), 2.0,
                               rtol=0.05)
    assert not np.any(interior(r.wave_flag))
    assert json.loads(r.attrs["analysis"])["options"]["link"] == link
    linked = NAMES[SLOT[link]]
    assert "adjacent-step cospectra" in r[linked].attrs["comment"]
    assert r[linked].attrs["units"] == ("s-1" if link == "time" else "km-1")
    p = gw.wave_parameters(r, d)
    np.testing.assert_allclose(np.median(interior(p.period)),
                               1 / abs(truth[3]) / 3600, rtol=1e-3)
    np.testing.assert_allclose(np.median(interior(p.vertical_wavelength)),
                               1 / abs(truth[2]), rtol=1e-3)


@pytest.mark.parametrize("link", ["time", "level", "x", "y"])
def test_link_ambiguous_above_half_step(link):
    # the linked component is unambiguous below 1 / (2 step); above it the grid
    # holds the same wave as value - 1 / step
    limit = 1 / (2 * STEP[link])
    below = np.array(_linked_wave(link, 0.9 * limit))
    r = gw.analyse_waves(gw.detrend(plane_wave(*below), steps=[(
        "polynomial", {"order": 0, "dim": "x"})]), "grid_3dp1", n_scales=50,
        link=link)
    np.testing.assert_allclose(_medians(r), below * np.sign(below[2]), rtol=1e-3)
    above = np.array(_linked_wave(link, 1.2 * limit))
    alias = above.copy()
    alias[SLOT[link]] -= 1 / STEP[link]
    r = gw.analyse_waves(gw.detrend(plane_wave(*above), steps=[(
        "polynomial", {"order": 0, "dim": "x"})]), "grid_3dp1", n_scales=50,
        link=link)
    np.testing.assert_allclose(_medians(r), alias * np.sign(alias[2]), rtol=1e-3)


def test_link_level_thin_layer():
    # airglow-like: 5 levels 1 km apart; the vertical wavelength (15 km) is not
    # quantised to the box depth, as it is when time is linked
    z = np.arange(85.0, 90.0)
    g = plane_wave(1 / 200, -1 / 300, 1 / 15, 1 / (5 * 3600), z=z)
    d = gw.detrend(g, steps=[("polynomial", {"order": 0, "dim": "x"})])
    r = gw.analyse_waves(d, "grid_3dp1", n_scales=50, link="level")
    inner = r.isel(time=slice(4, -4), x=slice(6, -6), y=slice(6, -6))
    np.testing.assert_allclose(np.median(inner.wavenumber_level), 1 / 15, rtol=1e-3)
    np.testing.assert_allclose(np.median(inner.frequency), 1 / (5 * 3600),
                               rtol=1e-3)
    t = gw.analyse_waves(d, "grid_3dp1", n_scales=50)
    assert abs(np.median(t.wavenumber_level.isel(time=slice(4, -4)).values)
               - 1 / 15) > 0.05


def _packets(n_a, n_b):
    """Two packets on (n_a, X, Y, n_b) samples; phase in cycles per sample along
    the first and last axes (a field with no role for either)."""
    i = np.arange(n_a)[:, None, None, None]
    j = np.arange(n_b)[None, None, None, :]
    x, y = X[None, :, None, None], Y[None, None, :, None]
    one = np.exp(-((x - 400) ** 2 + (y - 300) ** 2) / (2 * 150 ** 2)) * np.cos(
        2 * np.pi * (x / 200 - y / 300 + 0.13 * j - 0.21 * i))
    two = np.exp(-((x - 200) ** 2) / (2 * 200 ** 2)) * np.cos(
        2 * np.pi * (-x / 160 + 0.31 * j + 0.11 * i))
    return 2 * one + two


def _on_grid(values):
    n_t, n_z = values.shape[0], values.shape[3]
    ds = xr.Dataset({"temperature": (("time", "x", "y", "level"), 240 + values)},
                    coords={"time": T0 + np.arange(n_t) * np.timedelta64(1, "h"),
                            "x": X, "y": Y, "level": 20 + np.arange(n_z) * 1.0})
    return gw.detrend(gw.grid_4d(ds, centre=(-50.0, -60.0)),
                      steps=[("polynomial", {"order": 0, "dim": "x"})])


@pytest.mark.slow
def test_link_metamorphic_time_level_swap():
    # the same samples with the time and level axes exchanged, linked along
    # level, give the default's answer with the two roles exchanged (per
    # sample: m dz <-> -f dt), up to the sign of the whole wave
    v = _packets(21, 26)
    a = gw.analyse_waves(_on_grid(v), "grid_3dp1", n_scales=100)
    b = gw.analyse_waves(_on_grid(np.swapaxes(v, 0, 3)), "grid_3dp1",
                         n_scales=100, link="level")

    def swap(da):
        return np.swapaxes(da.values, 0, 3)

    for name in ("amplitude_covarying", "amplitude_voice"):
        np.testing.assert_allclose(swap(b[name]), a[name].values, rtol=1e-5,
                                   atol=1e-6)
    np.testing.assert_array_equal(swap(b.wave_flag), a.wave_flag.values)
    sign = np.sign(-a.frequency.values)  # b has m' = -f dt / dz' >= 0
    for got, want in ((swap(b.wavenumber_x), a.wavenumber_x.values),
                      (swap(b.wavenumber_y), a.wavenumber_y.values),
                      (swap(b.wavenumber_level) * 1.0, -a.frequency.values * 3600),
                      (-swap(b.frequency) * 3600, a.wavenumber_level.values)):
        np.testing.assert_allclose(got, sign * want, rtol=1e-5, atol=1e-8)


def test_link_gap_in_linked_dimension():
    # a level with no value at all does not attenuate its neighbours
    g = plane_wave(1 / 200, -1 / 300, 1 / 6.5, 1 / (5 * 3600))
    d = gw.detrend(g, steps=[("polynomial", {"order": 0, "dim": "x"})])
    d["temperature_perturbation"][dict(level=13)] = np.nan
    r = gw.analyse_waves(d, "grid_3dp1", n_scales=50, link="level")
    for z in (11, 12, 14, 15):
        step = r.isel(level=z, time=slice(4, -4), x=slice(6, -6), y=slice(6, -6))
        np.testing.assert_allclose(np.median(step.amplitude_covarying.values), 2.0,
                                   rtol=0.02)
        assert not np.any(step.wave_flag.values)
    assert np.all(r.wave_flag.isel(level=13).values
                  & r.wave_flag.attrs["flag_masks"][3])


def test_link_wavelength_limit_on_linked_dimension_warns():
    g = plane_wave(1 / 200, -1 / 300, 1 / 6.5, 1 / (5 * 3600), n_t=4)
    d = gw.detrend(g, steps=[("polynomial", {"order": 0, "dim": "x"})])
    with pytest.warns(UserWarning, match="not applied along level"):
        gw.analyse_waves(d, "grid_3dp1", n_scales=20, link="level",
                         min_wavelength_km=3)


def _source(times=None):
    t = T0 + np.arange(3).astype("timedelta64[h]") if times is None else times
    return xr.Dataset({"temperature": (("time", "x", "y", "level"),
                                       np.full((3, X.size, Y.size, Z.size), 240.0))},
                      coords={"time": t, "x": X, "y": Y, "level": Z})


@pytest.mark.parametrize("drop", ["x", "y", "level", "time"])
def test_dataset_dimension_without_coordinates_is_refused(drop):
    # an index 0, 1, 2 ... is not a distance in km (nor a time)
    gw.grid_4d(_source(), centre=(-50.0, -60.0))  # (accepted with them)
    with pytest.raises(ValueError, match="no coordinate values"):
        gw.grid_4d(_source().drop_vars(drop), centre=(-50.0, -60.0))


def test_dataset_integer_times_are_refused():
    with pytest.raises(ValueError, match="not datetime64"):
        gw.grid_4d(_source(np.array([0, 3600, 7200])), centre=(-50.0, -60.0))


def test_dataset_x_y_units_metres_converted_others_refused():
    # (units "m" on x and y were taken as km)
    km = gw.grid_4d(_source(), centre=(-50.0, -60.0))
    src = _source().assign_coords(x=("x", X * 1000, {"units": "m"}),
                                  y=("y", Y * 1000, {"units": "m"}))
    m = gw.grid_4d(src, centre=(-50.0, -60.0))
    np.testing.assert_allclose(m.distance_x.values, km.distance_x.values)
    np.testing.assert_allclose(m.latitude.values, km.latitude.values)
    with pytest.raises(ValueError, match="units 'degrees'"):
        gw.grid_4d(_source().assign_coords(x=("x", X, {"units": "degrees"})),
                   centre=(-50.0, -60.0))


def test_detrend_none_keeps_the_values_and_analysis_runs():
    # data already detrended: preset "none" passes the variable through
    k, l, m, f = 1 / 200, -1 / 300, 1 / 6.5, 1 / (8 * 3600)
    g = plane_wave(k, l, m, f)
    g["temperature"] = g.temperature - 240.0
    d = gw.detrend(g, preset="none")
    np.testing.assert_array_equal(d.temperature_perturbation.values,
                                  g.temperature.values)
    assert np.all(np.isnan(d.temperature_background.values))
    assert json.loads(d.temperature_perturbation.attrs["detrending"])["steps"][0][
        "preset"] == "none"
    r = gw.analyse_waves(d, "grid_3dp1", n_scales=50)
    np.testing.assert_allclose(np.median(interior(r.amplitude_covarying)), 2.0,
                               rtol=0.05)
    p = gw.wave_parameters(r, d, buoyancy_frequency=0.02)
    np.testing.assert_allclose(np.median(interior(p.period)),
                               1 / abs(f) / 3600, rtol=0.01)
    assert np.all(np.isnan(p.potential_energy.values))
    with pytest.raises(ValueError, match="only step"):
        gw.detrend(g, steps=["none", "savgol"])
