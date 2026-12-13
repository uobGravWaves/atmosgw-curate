"""parameters.wave_parameters on synthetic records with known answers.

Tolerances: hand-computed numbers to 1e-6 relative (float32 output);
rotations on a sphere from grids built with ``reckon`` over ~200 km, where the
grid bearing varies by up to ~0.02 degrees, to 1e-3 relative.
"""

import json

import numpy as np
import pytest
import xarray as xr

from atmosgw.curate.atmosphere import height_to_pressure
from atmosgw.curate.geodesy import km2deg, reckon
from atmosgw.curate.parameters import air_density
from atmosgw.curate.parameters import wave_parameters as _wave_parameters


def wave_parameters(*args, **kw):
    """These tests check everything but N, so they fix it (N from the
    background: tests/test_buoyancy.py)."""
    kw.setdefault("buoyancy_frequency", 0.02)
    return _wave_parameters(*args, **kw)

P3 = ("along_track", "cross_track", "level")
RTOL = 1e-6
RTOL_SPHERE = 1e-3


def _swath(f_along, f_cross, m, *, bearing_along=0.0, bearing_cross=90.0,
           preset="swath_3d", n_along=9, n_cross=7, n_level=3, step_km=20.0,
           lat0=0.0, lon0=0.0, segment=None, amp=2.0):
    """Records of one plane wave on a straight grid whose along- and cross-track
    directions have the given bearings (degrees clockwise from north)."""
    lat = np.empty((n_along, n_cross))
    lon = np.empty((n_along, n_cross))
    for i in range(n_along):
        la, lo = reckon(lat0, lon0, km2deg(i * step_km), bearing_along)
        for j in range(n_cross):
            lat[i, j], lon[i, j] = reckon(la, lo, km2deg(j * step_km), bearing_cross)
    shape = (n_along, n_cross, n_level)
    ds = xr.Dataset({
        "amplitude_voice": (P3, np.full(shape, amp, np.float32)),
        "amplitude_boosted": (P3, np.full(shape, 1.5 * amp, np.float32)),
        "wavenumber_along_track": (P3, np.full(shape, f_along, np.float32)),
        "wavenumber_cross_track": (P3, np.full(shape, f_cross, np.float32)),
        "latitude": (P3[:2], lat),
        "longitude": (P3[:2], lon),
        "altitude": (("level",), np.linspace(30, 40, n_level)),
        "segment": (("along_track",), np.ones(n_along) if segment is None else segment),
        "wave_flag": (P3, np.zeros(shape, np.uint16)),
    }, attrs={"format": "wave_record_swath", "preset": preset})
    if preset != "swath_2d":
        ds["wavenumber_level"] = (P3, np.full(shape, m, np.float32))
    return ds


def _pairs():
    """Three profiles, two pairs, two levels; backgrounds differ by profile."""
    t_bg = np.array([[240.0, 250.0], [260.0, 270.0], [250.0, 230.0]])
    p_bg = np.array([[10.0, 5.0], [12.0, 6.0], [8.0, 4.0]])
    background = xr.Dataset({
        "temperature_background": (("profile", "level"), t_bg),
        "pressure": (("profile", "level"), p_bg),
        "altitude": (("profile", "level"), np.array([[30.0, 35.0]] * 3)),
    })
    rec = xr.Dataset({
        "amplitude_covarying": (("pair", "level"), np.full((2, 2), 2.0, np.float32)),
        "wavenumber_level": (("pair", "level"), np.full((2, 2), 0.1, np.float32)),
        "wavenumber_link": (("pair", "level"),
                            np.array([[0.01, -0.01], [0.002, 0.005]], np.float32)),
        "profile_a": (("pair",), np.array([1, 2])),
        "profile_b": (("pair",), np.array([2, 3])),
        "altitude": (("pair", "level"), np.array([[30.0, 35.0]] * 2)),
        "wave_flag": (("pair", "level"), np.zeros((2, 2), np.uint16)),
    }, attrs={"format": "wave_record", "preset": "limb_pairs"})
    return rec, background


def test_hand_computed_energy_and_flux():
    # A 2 K, T 250 K, N 0.02, g 9.81: Ep = 0.5 (490.5)^2 (0.008)^2 = 7.698888 J/kg;
    # rho(10 hPa, 250 K) = 1000 / (287.05 * 250) = 0.01393486; kh/|m| = 0.01/0.1;
    # MF = rho Ep 0.1 x 1000 = 10.72829 mPa.
    rec = _swath(0.01, 0.0, -0.1)
    out = wave_parameters(rec, background_temperature=250.0, pressure=10.0)
    assert np.allclose(out["potential_energy"], 7.698888, rtol=RTOL)
    assert np.allclose(out["background_density"], 0.01393486, rtol=RTOL)
    assert np.allclose(out["momentum_flux"], 10.72829, rtol=1e-4)
    # wave along track on a northward grid: all northward flux, direction 0
    assert np.allclose(out["momentum_flux_meridional"], 10.72829, rtol=1e-4)
    assert np.allclose(out["momentum_flux_zonal"], 0, atol=10.72829 * RTOL_SPHERE)
    assert np.allclose(np.cos(np.radians(out["direction"])), 1, atol=1e-6)
    assert np.allclose(out["horizontal_wavelength"], 100, rtol=RTOL)
    assert np.allclose(out["vertical_wavelength"], 10, rtol=RTOL)


def test_air_density_ideal_gas():
    assert np.isclose(air_density(1013.25, 288.15), 101325 / (287.05 * 288.15))
    assert np.isclose(air_density(1013.25, 288.15, 286.9), 101325 / (286.9 * 288.15))


def test_upward_flip():
    """m > 0 flips the whole vector; flux is unchanged by the overall sign."""
    state = dict(background_temperature=250.0, pressure=10.0)
    up = wave_parameters(_swath(0.01, 0.005, 0.1), **state)
    down = wave_parameters(_swath(-0.01, -0.005, -0.1), **state)
    for name in ("wavenumber_zonal", "wavenumber_meridional", "wavenumber_vertical",
                 "momentum_flux_zonal", "momentum_flux_meridional", "direction"):
        assert np.allclose(up[name], down[name], rtol=RTOL, atol=1e-7), name
    assert (up["wavenumber_vertical"] < 0).all()
    assert np.allclose(up["wavenumber_zonal"], -0.005, rtol=RTOL_SPHERE)
    assert json.loads(up.attrs["parameters"])["upward_propagation_assumed"] is True


@pytest.mark.parametrize("bearings", [(30.0, 120.0), (200.0, 290.0), (30.0, 100.0)],
                         ids=["rotated", "southward", "not_orthogonal"])
def test_rotation_recovers_east_north(bearings):
    """(k, l) known; the grid components are its projections on the grid
    directions; the rotation must recover (k, l), also on a non-orthogonal grid."""
    k_east, k_north = 0.004, -0.007
    a, x = np.radians(bearings)
    f_along = k_east * np.sin(a) + k_north * np.cos(a)
    f_cross = k_east * np.sin(x) + k_north * np.cos(x)
    rec = _swath(f_along, f_cross, -0.1, bearing_along=bearings[0],
                 bearing_cross=bearings[1])
    out = wave_parameters(rec, background_temperature=250.0, pressure=10.0)
    assert np.allclose(out["wavenumber_zonal"], k_east, rtol=RTOL_SPHERE)
    assert np.allclose(out["wavenumber_meridional"], k_north, rtol=RTOL_SPHERE)
    expected = np.degrees(np.arctan2(k_east, k_north)) % 360
    assert np.allclose(out["direction"], expected, atol=0.05)
    if bearings[1] - bearings[0] == 90:  # MATLAB's rotation assumes right angles
        legacy = wave_parameters(rec, background_temperature=250.0, pressure=10.0,
                                 matlab_compat=True)
        assert np.allclose(legacy["wavenumber_zonal"], k_east, rtol=RTOL_SPHERE)
        assert np.allclose(legacy["wavenumber_meridional"], k_north, rtol=RTOL_SPHERE)


def test_bearing_is_local_at_high_latitude():
    """Along a great circle the true direction at a point is the bearing from
    it to any later point of the circle. At 75 N with 20 km steps the bearing
    turns by ~0.5 degree per step, so a bearing taken from the previous point
    would be off by about that much; the one used must agree to 0.01 degree."""
    from atmosgw.curate.geodesy import azimuth
    from atmosgw.curate.parameters.engine import _centred_bearing
    n = 9
    lat = np.empty((n, 1))
    lon = np.empty((n, 1))
    for i in range(n):
        lat[i, 0], lon[i, 0] = reckon(75.0, 10.0, km2deg(20.0 * i), 30.0)
    got = _centred_bearing(lat, lon, 0, None)[:-1, 0]
    want = np.array([azimuth(lat[i, 0], lon[i, 0], lat[-1, 0], lon[-1, 0])
                     for i in range(n - 1)])
    assert np.abs(got - want).max() < 0.01
    turn = np.abs(np.diff(want)).max()
    assert turn > 0.3  # (the test would catch a start-point bearing)
    across = _centred_bearing(lat.T, lon.T, 1, None)[0, :-1]  # the other axis
    assert np.abs(across - want).max() < 0.01


def test_parallel_grid_directions_give_nan():
    """A degenerate grid (cross track along the along-track direction) gives
    NaN wavenumbers, not inf."""
    rec = _swath(0.01, 0.0, -0.1, bearing_along=0.0, bearing_cross=0.0)
    out = wave_parameters(rec, background_temperature=250.0, pressure=10.0)
    assert not np.isinf(out["wavenumber_zonal"].values).any()
    assert np.isnan(out["wavenumber_zonal"].values).all()


def test_segments_do_not_bridge():
    """A jump between two along-track segments must not enter the bearing."""
    rec = _swath(0.01, 0.0, -0.1, n_along=8, segment=np.repeat([1, 2], 4))
    lat = rec["latitude"].values.copy()
    lon = rec["longitude"].values.copy()
    lon[4:] += 5.0  # segment 2 sits 5 degrees east: the jump is eastward
    rec["longitude"] = (P3[:2], lon)
    rec["latitude"] = (P3[:2], lat)
    for options in (False, True):
        out = wave_parameters(rec, background_temperature=250.0, pressure=10.0,
                              matlab_compat=options)
        assert np.allclose(out["wavenumber_meridional"], 0.01,
                           rtol=RTOL_SPHERE), options
        assert np.allclose(out["wavenumber_zonal"], 0,
                           atol=0.01 * RTOL_SPHERE), options


def test_end_to_end_from_analyse_waves():
    """A plane wave cos(2 pi (KA a + KC c + KZ z)) on test_waves.make_swath's grid
    (along track due north, cross track due east). analyse_waves reports
    (KA, KC, +KZ); upward propagation flips it to l = -KA (north), k = -KC (east),
    m = -KZ. Interior points; directions from the geolocation to 1e-3."""
    from test_waves import INTERIOR, KA, KC, KZ, make_swath, plane

    from atmosgw.curate.analysis import analyse_waves
    ds = make_swath(plane(1))
    rec = analyse_waves(ds, "swath_3d", n_scales=50)
    shape = ds["temperature_perturbation"].shape
    background = ds.assign(temperature_background=(P3, np.full(shape, 240.0)))
    out = wave_parameters(rec, background)
    inner = {name: out[name].values[INTERIOR].astype(float) for name in (
        "wavenumber_zonal", "wavenumber_meridional", "wavenumber_vertical",
        "momentum_flux_zonal", "momentum_flux_meridional", "momentum_flux",
        "potential_energy", "background_density")}
    assert np.allclose(inner["wavenumber_zonal"], -KC, rtol=RTOL_SPHERE)
    assert np.allclose(inner["wavenumber_meridional"], -KA, rtol=RTOL_SPHERE)
    assert np.allclose(inner["wavenumber_vertical"], -KZ, rtol=RTOL_SPHERE)
    assert (np.sign(inner["momentum_flux_zonal"]) == np.sign(-KC)).all()
    assert (np.sign(inner["momentum_flux_meridional"]) == np.sign(-KA)).all()
    want = (inner["background_density"] * inner["potential_energy"]
            * np.hypot(KA, KC) / KZ * 1e3)
    assert np.allclose(inner["momentum_flux"], want, rtol=RTOL_SPHERE)
    assert out["momentum_flux"].dims == P3
    assert "amplitude_voice" in out and out.attrs["format"] == rec.attrs["format"]


def test_swath_2d_has_no_energy_flux_or_vertical():
    with pytest.warns(UserWarning, match="potential energy"):
        out = wave_parameters(_swath(0.01, 0.0, None, preset="swath_2d"),
                              background_temperature=250.0, pressure=10.0)
    for name in ("potential_energy", "momentum_flux", "wavenumber_vertical",
                 "vertical_wavelength"):
        assert name not in out
    assert "180 degrees" in out["direction"].attrs["comment"]
    assert json.loads(out.attrs["parameters"])["upward_propagation_assumed"] is False


def test_pairs_clean_and_legacy():
    rec, background = _pairs()
    clean = wave_parameters(rec, background)
    legacy = wave_parameters(rec, background, matlab_compat=True)
    t = background["temperature_background"].values
    p = background["pressure"].values
    assert np.allclose(clean["background_temperature"], 0.5 * (t[:2] + t[1:]),
                       rtol=RTOL)
    assert np.allclose(clean["background_pressure"], np.sqrt(p[:2] * p[1:]),
                       rtol=RTOL)
    assert np.allclose(legacy["background_temperature"], t[:2], rtol=RTOL)
    assert np.allclose(legacy["background_pressure"], p[:2], rtol=RTOL)
    # MF = 1/2 rho (kh/m) (g/N)^2 (A/T)^2, kh = |wavenumber_link|, x1000
    clean_t, clean_p = 0.5 * (t[:2] + t[1:]), np.sqrt(p[:2] * p[1:])
    for out, tt, pp, rd in ((clean, clean_t, clean_p, 287.05),
                            (legacy, t[:2], p[:2], 286.9)):
        rho = pp * 100 / (rd * tt)
        kh = np.abs(rec["wavenumber_link"].values.astype(float))
        want = 0.5 * rho * (kh / 0.1) * (9.81 / 0.02) ** 2 * (2 / tt) ** 2 * 1000
        assert np.allclose(out["momentum_flux"], want, rtol=RTOL)
    assert (clean["momentum_flux"] > 0).all()
    assert np.allclose(clean["horizontal_wavelength"],
                       1 / np.abs(rec["wavenumber_link"]), rtol=RTOL)


def test_pairs_pressure_from_height_when_absent():
    rec, background = _pairs()
    background = background.drop_vars("pressure")
    out = wave_parameters(rec, background)
    assert np.allclose(out["background_pressure"],
                       height_to_pressure(rec["altitude"].values), rtol=RTOL)


def test_limb_1d_energy_only_and_amplitude_choice():
    shape = (2, 3)
    rec = xr.Dataset({
        "amplitude_voice": (("profile", "level"), np.full(shape, 1.0, np.float32)),
        "amplitude_boosted": (("profile", "level"), np.full(shape, 3.0, np.float32)),
        "wavenumber_level": (("profile", "level"), np.full(shape, 0.1, np.float32)),
        "altitude": (("profile", "level"), np.full(shape, 30.0)),
    }, attrs={"format": "wave_record", "preset": "limb_1d"})
    background = xr.Dataset({"temperature_background": (("profile", "level"),
                                                        np.full(shape, 250.0))})
    plain = wave_parameters(rec, background)
    boosted = wave_parameters(rec, background, amplitude="boosted")
    assert "momentum_flux" not in plain and "horizontal_wavelength" not in plain
    assert np.allclose(boosted["potential_energy"], 9 * plain["potential_energy"],
                       rtol=RTOL)
    record = json.loads(plain.attrs["parameters"])
    assert record["amplitude_variable"] == "amplitude_voice"


def test_replaceable_inputs_and_record():
    rec = _swath(0.01, 0.0, -0.1)
    base = wave_parameters(rec, background_temperature=250.0, pressure=10.0)
    n_field = np.full((9, 7, 3), 0.01)
    half_n = wave_parameters(rec, background_temperature=250.0, pressure=10.0,
                             buoyancy_frequency=n_field)
    assert np.allclose(half_n["potential_energy"], 4 * base["potential_energy"],
                       rtol=RTOL)
    given_rho = wave_parameters(rec, background_temperature=250.0, pressure=10.0,
                                density=1.0)
    assert np.allclose(given_rho["momentum_flux"],
                       base["momentum_flux"] / base["background_density"], rtol=1e-5)
    record = json.loads(half_n.attrs["parameters"])
    assert record["buoyancy_frequency"] == "array"
    assert record["temperature"] == "given" and record["pressure"] == "given"
    assert record["corrections"].startswith("none")
    assert json.loads(given_rho.attrs["parameters"])["density"] == "given"


def test_background_from_dataset_and_pass_through():
    rec = _swath(0.01, 0.0, -0.1)
    rec["packet_extent"] = (P3, np.ones((9, 7, 3), np.float32))  # rides along
    background = xr.Dataset({"temperature_background": (P3, np.full((9, 7, 3), 220.0))})
    before = rec.copy(deep=True)
    out = wave_parameters(rec, background)
    xr.testing.assert_identical(rec, before)  # input not altered
    assert "packet_extent" in out and "wave_flag" in out
    assert np.allclose(out["background_temperature"], 220.0)
    assert np.allclose(out["background_pressure"].values[0, 0],
                       height_to_pressure(rec["altitude"].values), rtol=RTOL)


def test_errors():
    rec, background = _pairs()
    with pytest.raises(ValueError, match="no boosted amplitude"):
        wave_parameters(rec, background, amplitude="boosted")
    with pytest.raises(ValueError, match="amplitude must be"):
        wave_parameters(rec, background, amplitude="biggest")
    with pytest.raises(TypeError, match="matlab_compat"):
        wave_parameters(rec, background, matlab_compat="yes")
    with pytest.raises(ValueError, match="temperature_background not found"):
        wave_parameters(rec)
    with pytest.raises(ValueError, match="known preset"):
        wave_parameters(xr.Dataset(attrs={"preset": "other"}))
    swath = _swath(0.01, 0.0, -0.1)
    swath["amplitude_voice"] = swath["amplitude_voice"].expand_dims(wave=[1], axis=-1)
    with pytest.raises(ValueError, match="dominant wave"):
        wave_parameters(swath, background_temperature=250.0, pressure=10.0,
                        amplitude="boosted")


@pytest.mark.parametrize("given, hint", [
    ({"buoyancy_frequency": 0.02 ** 2}, "N\\^2"),
    ({"buoyancy_frequency": 0.011 / (2 * np.pi)}, "angular"),  # tropospheric N, cyclic
    ({"gravity": 9.81e-3}, "m s-2"),
    ({"background_temperature": 250.0 - 273.15}, "degC"),
    ({"pressure": 30.0 * 100}, "not Pa"),  # (1-11 hPa in Pa pass)
    ({"density": 13.9}, "g m-3"),
    ({"density": -0.01}, "g m-3"),
])
def test_values_in_a_wrong_unit_are_refused(given, hint):
    # each of these gave energies or fluxes off by x1e-6 to x2500 without a message
    rec = _swath(0.01, 0.0, -0.1)
    kw = {"background_temperature": 250.0, "pressure": 10.0, **given}
    with pytest.raises(ValueError, match=hint):
        wave_parameters(rec, **kw)
    rec, background = _pairs()
    background["temperature_background"] = background["temperature_background"] - 273.15
    with pytest.raises(ValueError, match="degC"):
        wave_parameters(rec, background)
    # the extremes of a real atmosphere pass (polar summer mesopause, thermosphere,
    # 1e-5 hPa near 125 km, a weakly stable layer, the surface)
    for edge in ({"background_temperature": 105.0, "pressure": 1e-5,
                  "buoyancy_frequency": 0.006},
                 {"background_temperature": 450.0, "pressure": 1085.0, "density": 1.4}):
        wave_parameters(_swath(0.01, 0.0, -0.1), **edge)
    # an N profile with a near-neutral layer passes on its median; cyclic
    # stratospheric N (0.02 / 2 pi) does not
    rec, background = _pairs()
    n = np.full(background["temperature_background"].shape, 0.02)
    n.flat[0] = 0.0005
    wave_parameters(rec, background, buoyancy_frequency=background[
        "temperature_background"].copy(data=n))
    with pytest.raises(ValueError, match="cyclic"):
        wave_parameters(rec, background, buoyancy_frequency=0.02 / (2 * np.pi))


def test_check_units_false_takes_another_planet():
    # Mars-like values (g 3.71 m s-2, T 150 K, p 5 hPa) are refused by default
    # (Earth bounds) and pass with check_units=False
    mars = {"gravity": 3.71, "background_temperature": 150.0, "pressure": 5.0}
    with pytest.raises(ValueError, match="gravity"):
        wave_parameters(_swath(0.01, 0.0, -0.1), **mars)
    out = wave_parameters(_swath(0.01, 0.0, -0.1), check_units=False, **mars)
    assert np.isfinite(out["potential_energy"].values).any()


def test_unit_errors_name_the_override():
    with pytest.raises(ValueError, match="check_units=False"):
        wave_parameters(_swath(0.01, 0.0, -0.1), background_temperature=250.0,
                        pressure=10.0,
                        gravity=3.71)


def test_old_temperature_name_is_refused():
    # renamed background_temperature (the background, not the raw profile)
    with pytest.raises(TypeError, match="temperature"):
        wave_parameters(_swath(0.01, 0.0, -0.1), temperature=250.0, pressure=10.0)
