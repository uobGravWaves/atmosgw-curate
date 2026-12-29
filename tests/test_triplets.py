"""limb_triplets (analysis/_groups.py): known answers on synthetic plane waves.

Setup as tests/test_waves.py: 101 levels every 0.5 km, Lz on scale 12 exactly.
Profiles sit at given latitudes/longitudes; the wave is A cos(2 pi (k x + l y
+ m z) + 0.3) with x, y the local east/north distances (km).

Tolerances (measured 2026-12-14, then rounded up): the fitted (k, l) of a clean
plane wave are within 1e-3 relative on levels 30-70 (observed 5.4e-4: the
transform's phase errors near the ends, as PHASE_ATOL in test_waves.py, and the
flat x-y used to make the wave against the centroid's tangent plane); the
covarying amplitude within RETAIN of test_waves.py.
"""

import json
import warnings

import numpy as np
import pytest
import xarray as xr
from test_limb_gnss_ace import _ace_netcdf

import atmosgw as gw
from atmosgw.curate.analysis._groups import (
    ILL_CONDITIONED,
    INCONSISTENT,
    find_profile_groups,
    schmidt16_min_separation,
)
from atmosgw.curate.data import states, validate

PL = ("profile", "level")
N_LEV = 101
DZ = 0.5
Z = 15 + DZ * np.arange(N_LEV)
LZ = (N_LEV + 40) * DZ / 12
KM_PER_DEG = 6371.0 * np.pi / 180
MID = slice(30, 70)
RTOL = 1e-3
RETAIN = (0.985, 1.0001)
K, L = 1 / 400, -1 / 600
TRIANGLE = dict(lat=[0, 1.0, 0.3], lon=[0, 0.2, 1.2], t=[0, 100, 200])


def make(lat, lon, t, k=K, l=L,  # noqa: E741
         tilt=1, amplitude=2.0, noise=0.0, instrument=None,
         seed=0, shift=0.0):
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    n = lat.size
    x = lon * KM_PER_DEG * np.cos(np.deg2rad(lat.mean()))
    y = lat * KM_PER_DEG
    rng = np.random.default_rng(seed)
    pert = amplitude * np.cos(2 * np.pi * (k * x[:, None] + l * y[:, None]
                                           + tilt * Z[None] / LZ) + 0.3
                           + np.asarray(shift, float).reshape(-1, 1))
    pert = pert + noise * rng.standard_normal(pert.shape)
    flag = states.new_flags(pert.shape)
    t0 = np.datetime64("2007-01-01T00:00:00", "us")
    times = t0 + (np.asarray(t, float) * 1e6).astype("timedelta64[us]")
    ds = xr.Dataset({
        "latitude": (PL, np.repeat(lat[:, None], N_LEV, 1)),
        "longitude": (PL, np.repeat(lon[:, None], N_LEV, 1)),
        "time": (PL, np.repeat(times[:, None], N_LEV, 1)),
        "altitude": (PL, np.broadcast_to(Z, (n, N_LEV)).copy()),
        "temperature_perturbation": (PL, pert, {
            "units": "K", "detrending": json.dumps({"variable": "temperature"})}),
        "temperature_perturbation_flag": (PL, flag, states.flag_attrs()),
    })
    ds.attrs["format"] = "profile"
    if instrument is not None:
        ds["instrument"] = ("profile", np.asarray(instrument))
    return ds


def run(ds, **options):
    options.setdefault("min_separation_km", 0)
    return gw.analyse_waves(ds, "limb_triplets", **options)


def test_plane_wave_vector_amplitude_and_flags():
    w = run(make(**TRIANGLE))
    assert w.sizes["group"] == 1 and w.sizes["member"] == 3
    assert np.allclose(w["wavenumber_east"].values[0, MID], K, rtol=RTOL)
    assert np.allclose(w["wavenumber_north"].values[0, MID], L, rtol=RTOL)
    a = w["amplitude_covarying"].values[0, MID] / 2.0
    assert RETAIN[0] < a.min() and a.max() < RETAIN[1]
    assert w["wave_flag"].values[0, MID].max() == 0
    assert w["profile_index"].values.tolist() == [[1, 2, 3]]
    sigma = w["wavenumber_horizontal_uncertainty"].values[0, MID]
    assert np.all(sigma > 0) and np.all(sigma < np.hypot(K, L))


@pytest.mark.parametrize("tilt", [1, -1])
def test_upward_assumption_sets_the_direction(tilt):
    """Phase rising with height (tilt 1) is a wave with m > 0 as measured; the
    upward assumption flips it to m < 0, so the horizontal vector flips too."""
    ds = make(**TRIANGLE, tilt=tilt)
    w = run(ds)
    bg = ds.assign(temperature_background=(PL, np.full(ds["altitude"].shape, 220.)))
    p = gw.wave_parameters(w, bg)
    kz = p["wavenumber_zonal"].values[0, MID]
    assert np.allclose(kz, -tilt * K, rtol=RTOL)
    assert np.all(p["wavenumber_vertical"].values[0, MID] < 0)
    assert np.allclose(p["horizontal_wavelength"].values[0, MID],
                       1 / np.hypot(K, L), rtol=RTOL)
    assert np.all(np.sign(p["momentum_flux_zonal"].values[0, MID]) == -tilt)


def test_group_of_four_fit_residual_and_subsets():
    ds = make([0, 1.0, 0.3, 0.8], [0, 0.2, 1.2, 1.0], [0, 100, 200, 300])
    w = run(ds, group_size=4)
    assert np.allclose(w["wavenumber_east"].values[0, MID], K, rtol=RTOL)
    assert np.nanmax(w["fit_residual"].values[0, MID]) < 1.0  # degrees
    assert w.sizes["subset"] == 4
    # (skinnier triangles: observed 2.7e-3)
    assert np.allclose(w["wavenumber_east_subsets"].values[0, MID], K, rtol=5e-3)
    # a fourth profile 90 degrees out of phase with the plane wave: a residual
    # (observed 53 degrees; 52 from the leverage of a least-squares plane), flagged
    bad = make([0, 1.0, 0.3, 0.8], [0, 0.2, 1.2, 1.0], [0, 100, 200, 300],
               shift=[0, 0, 0, np.pi / 2])
    wb = run(bad, group_size=4, max_residual_deg=10)
    assert np.nanmin(wb["fit_residual"].values[0, MID]) > 10
    assert np.all(wb["wave_flag"].values[0, MID] & INCONSISTENT)


def test_obtuse_triangle_takes_the_unwrapped_solution():
    """Phases wrapped on one baseline (lambda_h 300 km, baseline 200 km): of the
    solutions that fit, the smallest |k| is the true wave (Faber et al. 2013
    discard the inconsistent one); the baseline is counted."""
    lat = np.array([0.0, 0.0, 0.27])
    lon = np.array([0.0, 200 / KM_PER_DEG, 100 / KM_PER_DEG])
    w = run(make(lat, lon, [0, 60, 120], k=1 / 300, l=0.0), min_angle_deg=0)
    assert np.allclose(w["wavenumber_east"].values[0, MID], 1 / 300, rtol=RTOL)
    assert np.allclose(w["wavenumber_north"].values[0, MID], 0, atol=1e-5)
    assert np.all(w["unwrapped_baselines"].values[0, MID] == 1)


def test_collinear_and_small_angle_groups():
    ds = make([0, 0.5, 1.0], [0, 0.5, 1.0], [0, 60, 120])
    assert find_profile_groups(ds, min_separation_km=0).sizes["group"] == 0
    w = run(ds, groups=[[1, 2, 3]])
    assert np.all(w["wave_flag"].values[0] & ILL_CONDITIONED)  # flagged, kept


def test_cluster_selection_limits_and_reuse():
    # two triangles sharing no profile, a far profile, a late profile
    lat = [0, 1.0, 0.3, 10, 11, 10.3, 40, 0.5]
    lon = [0, 0.2, 1.2, 0, 0.2, 1.2, 0, 0.5]
    t = [0, 100, 200, 0, 100, 200, 0, 5000]
    ds = make(lat, lon, t)
    g = find_profile_groups(ds, min_separation_km=0)
    assert sorted(map(sorted, g.values.tolist())) == [[1, 2, 3], [4, 5, 6]]
    # within the time limit the 8th profile adds triangles; reuse keeps them all
    g2 = find_profile_groups(ds, min_separation_km=0, max_time_s=6000)
    g3 = find_profile_groups(ds, min_separation_km=0, max_time_s=6000, reuse=True)
    assert g3.sizes["group"] > g2.sizes["group"]
    used = g2.values.ravel()
    assert used.size == np.unique(used).size  # disjoint by default
    # Schmidt's spacing removes members closer than 70 + 30 cos(2 lat) km
    assert schmidt16_min_separation(0) == pytest.approx(100.0)
    near = make([0, 0.5, 0.15], [0, 0.1, 0.6], [0, 60, 120])
    assert find_profile_groups(near).sizes["group"] == 0
    assert find_profile_groups(near, min_separation_km=0).sizes["group"] == 1


def test_anchor_mode_two_triplets_or_one_group_of_four():
    """Track profiles along a meridian 1 deg apart, one RO profile beside the
    middle one: two triplets (before, after) or one group of four."""
    lat = [0, 1, 2, 3, 4, 2.1]
    lon = [0, 0, 0, 0, 0, 1.5]
    t = [0, 15, 30, 45, 60, 600]
    inst = ["HIRDLS"] * 5 + ["GNSS"]
    ds = make(lat, lon, t, instrument=inst)
    g3 = find_profile_groups(ds, select="anchor")
    assert sorted(map(sorted, g3.values.tolist())) == [[2, 3, 6], [3, 4, 6]]
    g4 = find_profile_groups(ds, select="anchor", group_size=4)
    assert sorted(g4.values[0].tolist()) == [2, 3, 4, 6]
    w = gw.analyse_waves(ds, "limb_triplets", select="anchor")
    assert np.allclose(w["wavenumber_east"].values[:, MID], K, rtol=RTOL)
    assert w["instruments"].values.tolist() == ["GNSS+HIRDLS+HIRDLS"] * 2
    with pytest.raises(ValueError, match="instrument"):
        find_profile_groups(make(lat, lon, t), select="anchor")


def test_per_profile_wave_match():
    w = run(make(**TRIANGLE), wave_match="per_profile")
    assert np.allclose(w["wavenumber_east"].values[0, MID], K, rtol=RTOL)
    assert np.nanmax(w["wavelength_spread"].values[0, MID]) == 0
    # members on different vertical wavelengths: flagged inconsistent
    ds = make(**TRIANGLE)
    ds["temperature_perturbation"][2] = 2.0 * np.cos(2 * np.pi * Z / (LZ * 2))
    wm = run(ds, wave_match="per_profile")
    assert np.all(wm["wave_flag"].values[0, MID] & INCONSISTENT)


def test_combine_profiles():
    a = make([0, 1.0], [0, 0.2], [0, 100])
    a.attrs["instrument"] = "HIRDLS"
    b = make([0.3], [1.2], [200])
    b.attrs["instrument"] = "GNSS"
    b["extra"] = (PL, np.zeros((1, N_LEV)))
    c = gw.combine_profiles([a, b])
    assert c.sizes["profile"] == 3
    assert c["instrument"].values.tolist() == ["HIRDLS", "HIRDLS", "GNSS"]
    assert "extra" not in c and c.attrs["dropped_variables"] == "extra"
    assert set(json.loads(c["temperature_perturbation"].attrs["detrending"])) == {
        "HIRDLS", "GNSS"}
    w = run(c)
    assert np.allclose(w["wavenumber_east"].values[0, MID], K, rtol=RTOL)
    bad = b.assign(altitude=b["altitude"] + 0.25)
    with pytest.raises(ValueError, match="one height grid"):
        gw.combine_profiles([a, bad])


def test_combine_profiles_keeps_each_instruments_provenance(syn, tmp_path):
    """Two loads (synthetic Misc files over two days and an ACE file), each with
    file_source: attributes of one are not passed off as the whole's, and every
    profile maps back to its own file."""
    _ace_netcdf(tmp_path / "ACEFTS_L2_v5p3_GLC.nc", hours=(23.5, 12.0, 1.0))
    heights = np.arange(20, 40.5, 0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = [gw.load_limb_sounders(["2007-01-01", "2007-01-02"], "Misc",
                                     misc_path=syn, misc_identifier="synlin",
                                     file_source=True),
               gw.load_limb_sounders("2007-01-01", "ACE", file_path=tmp_path,
                                     file_source=True)]
        ins = [gw.detrend(gw.grid_limb_sounders(d, height_scale=heights))
               for d in raw]
    c = gw.combine_profiles(ins)
    validate(c, "profile")
    assert c["instrument"].values.tolist() == ["Misc"] * 16 + ["ACE"] * 2
    # files: one list, each profile's index pointing to its own file
    assert c.original_files.values.tolist() == [
        "synlin_2007d001.mat", "synlin_2007d002.mat", "ACEFTS_L2_v5p3_GLC.nc"]
    assert c.original_file_version.values.tolist() == [
        *ins[0].original_file_version.values, *ins[1].original_file_version.values]
    mine = np.concatenate([d.original_files.values[
        d.source_file.values[:, 0].astype(int) - 1] for d in ins])
    assert c.original_files.values[c.source_file.values[:, 0].astype(int) - 1
                                   ].tolist() == mine.tolist()
    assert c.source_file.values[:, 0].tolist() == [1] * 8 + [2] * 8 + [3] * 2
    np.testing.assert_array_equal(c.source_profile.values, np.concatenate(
        [d.source_profile.values for d in ins]))
    # attributes: shared ones kept, the rest per instrument
    assert c.attrs["instrument"] == "Misc+ACE"
    assert c.attrs["source"] == ins[0].attrs["source"]
    assert c.attrs["characterisation"] == "combined/0"
    for name in ("files_read", "options", "source_versions"):
        assert ins[0].attrs[name] != ins[1].attrs[name]
        assert name not in c.attrs or "differs" in c.attrs[name]
    assert c.attrs["time_range"] == (ins[0].attrs["time_range"].split(" to ")[0]
                                     + " to "
                                     + ins[0].attrs["time_range"].split(" to ")[1])
    per = json.loads(c.attrs["instrument_attributes"])
    assert list(per) == ["Misc", "ACE"]
    for key, d in zip(per, ins):
        for name in ("characterisation", "files_read", "options", "gridding",
                     "time_range", "state_counts"):
            assert per[key][name] == d.attrs[name]
    assert json.loads(c.attrs["gridding"])["native"]["combined_from"] == [
        "Misc", "ACE"]
    # variables' own attributes (Misc pressure estimated, ACE's from the file)
    assert c.pressure.attrs["origin"] == "mixed"
    assert c.pressure.attrs["units"] == "hPa"
    per = json.loads(c.pressure.attrs["instrument_attributes"])
    assert [per[k]["origin"] for k in per] == ["derived", "retrieved"]
    # the same instrument twice: kept apart, files not confused
    twice = gw.combine_profiles([ins[1], ins[1]])
    assert list(json.loads(twice.attrs["instrument_attributes"])) == [
        "ACE", "ACE (input 2)"]
    assert twice.source_file.values[:, 0].tolist() == [1, 1, 2, 2]
    assert twice.original_files.size == 2
    # without file_source in one input: no source indices at all
    plain = gw.detrend(gw.grid_limb_sounders(
        raw[1].drop_vars(["source_file", "source_profile",
                          "original_files", "original_file_version"]),
        height_scale=heights))
    mixed = gw.combine_profiles([ins[0], plain])
    assert "source_file" not in mixed and "original_files" not in mixed.coords


def test_groups_keep_the_options_that_made_them():
    """Groups handed back as find_profile_groups returned them are checked with the
    options that selected them (they were checked with the cluster defaults: every
    level ILL_CONDITIONED here), unless the call gives its own."""
    ds = make([0, 1, 2, 3, 4, 2.1], [0, 0, 0, 0, 0, 0.7], [0, 15, 30, 45, 60, 1000],
              instrument=["HIRDLS"] * 5 + ["GNSS"])
    options = dict(select="anchor", group_size=4)
    groups = find_profile_groups(ds, **options)
    assert groups.sizes["group"] == 1
    inside = gw.analyse_waves(ds, "limb_triplets", **options)
    given = gw.analyse_waves(ds, "limb_triplets", groups=groups)
    assert inside["wave_flag"].values[0, MID].max() == 0
    np.testing.assert_array_equal(given["wave_flag"], inside["wave_flag"])
    strict = gw.analyse_waves(ds, "limb_triplets", groups=groups,
                              min_separation_km=150)
    assert np.all(strict["wave_flag"].values[0, MID] & ILL_CONDITIONED)
    # a function cannot be read back from the attribute: ask for it
    by_function = find_profile_groups(ds, min_separation_km=lambda lat: 0 * lat,
                                      **options)
    with pytest.raises(ValueError, match="min_separation_km"):
        gw.analyse_waves(ds, "limb_triplets", groups=by_function)


@pytest.mark.parametrize("wavelength, direction", [(260, 60), (300, 120), (340, 240)])
def test_group_of_four_rejects_an_alias_that_misfits(wavelength, direction):
    """Three track profiles and one beside them, a clean wave whose phase changes by
    more than half a cycle across a pair: a solution of the nearly collinear track
    profiles wraps fewer pairs but misfits the fourth profile by about 100 degrees.
    It used to win (eastward wavenumber -0.8 to -1.4 times the true one, no flag)."""
    k = np.cos(np.deg2rad(direction)) / wavelength
    l = np.sin(np.deg2rad(direction)) / wavelength  # noqa: E741
    ds = make([-1.0, 0, 1.0, 0.1], [0, 0, 0, 1.5], [0, 15, 30, 600], k=k, l=l)
    w = run(ds, group_size=4, max_distance_km=400)
    assert np.allclose(w["wavenumber_east"].values[0, MID], k, rtol=5e-3)
    assert np.allclose(w["wavenumber_north"].values[0, MID], l, rtol=5e-3)
    assert np.nanmax(w["fit_residual"].values[0, MID]) < 1.0


def test_collinear_subset_not_reported():
    """Anchor group of 4: the three track profiles lie on a line, so that subset
    has no wavevector; the group's own is unchanged."""
    lat = [0, 1, 2, 3, 4, 2.1]
    lon = [0, 0, 0, 0, 0, 1.5]
    # (a 440 km group: a wave longer than twice that, so nothing aliases)
    k, l = 1 / 1500, 1 / 3000  # noqa: E741
    ds = make(lat, lon, [0, 15, 30, 45, 60, 600], k=k, l=l,
              instrument=["HIRDLS"] * 5 + ["GNSS"])
    w = run(ds, select="anchor", group_size=4)
    sub = w["wavenumber_east_subsets"].values[0, MID]
    track_only = [s for s, m in enumerate([(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)])
                  if 0 not in m]
    assert np.isnan(sub[:, track_only]).all()
    assert np.isfinite(np.delete(sub, track_only, axis=1)).all()
    assert np.allclose(w["wavenumber_east"].values[0, MID], k, rtol=5e-3)


def test_mixed_instrument_phase_error():
    """Groups of more than one instrument add mixed_phase_error_deg (8) to the
    pair phase error (24) in quadrature; the wavevector itself is unchanged."""
    one = run(make(**TRIANGLE, instrument=["GNSS"] * 3))
    mix = run(make(**TRIANGLE, instrument=["GNSS", "GNSS", "HIRDLS"]))
    s1 = one["wavenumber_horizontal_uncertainty"].values[0, MID]
    s2 = mix["wavenumber_horizontal_uncertainty"].values[0, MID]
    assert np.allclose(s2 / s1, np.hypot(24, 8) / 24, rtol=1e-6)
    # the uncertainty scales with the phase error (Schmidt et al. 2016: 17)
    lit = run(make(**TRIANGLE, instrument=["GNSS"] * 3), phase_error_deg=17)
    assert np.allclose(lit["wavenumber_horizontal_uncertainty"].values[0, MID] / s1,
                       17 / 24, rtol=1e-6)
    assert np.array_equal(one["wavenumber_east"].values, mix["wavenumber_east"].values)
    off = run(make(**TRIANGLE, instrument=["GNSS", "GNSS", "HIRDLS"]),
              mixed_phase_error_deg=0)
    assert np.allclose(off["wavenumber_horizontal_uncertainty"].values[0, MID], s1,
                       rtol=1e-6)
    with pytest.raises(ValueError, match="mixed_phase_error_deg"):
        run(make(**TRIANGLE), mixed_phase_error_deg=-1)


def test_amplitude_choice_in_wave_parameters():
    ds = make(**TRIANGLE)
    bg = ds.assign(temperature_background=(PL, np.full(ds["altitude"].shape, 220.)))
    w = run(ds)
    p = gw.wave_parameters(w, bg, amplitude="amplitude_voice_max")
    q = gw.wave_parameters(w, bg)
    assert np.all(p["potential_energy"].values[0, MID]
                  >= q["potential_energy"].values[0, MID])


def test_options_and_errors():
    ds = make(**TRIANGLE)
    with pytest.raises(ValueError, match="MATLAB"):
        gw.analyse_waves(ds, "limb_triplets", matlab_compat=True)
    with pytest.raises(ValueError, match="select"):
        run(ds, select="nearest")
    with pytest.raises(ValueError, match="group_size"):
        run(ds, group_size=2)
    with pytest.raises(ValueError, match="unknown option"):
        run(ds, banana=1)
    with pytest.raises(ValueError, match="groups"):
        run(ds, groups=[[1, 2, 9]])
    info = json.loads(run(ds).attrs["analysis"])
    assert info["options"]["max_distance_km"] == 250.0
    assert info["options"]["min_separation_km"] == 0
    info = json.loads(gw.analyse_waves(make(**TRIANGLE, instrument=["A", "A", "GNSS"]),
                                       "limb_triplets", select="anchor",
                                       min_angle_deg=0).attrs["analysis"])
    assert info["options"]["max_distance_km"] == 300.0
    assert info["options"]["max_time_s"] == 1200.0
