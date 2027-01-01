"""Noise floor of the limb_pairs amplitudes (analysis.noise_floor): synthetic data
only. Every tolerance is stated where it is used."""

import json

import numpy as np
import pytest
import xarray as xr
from scipy.optimize import brentq
from scipy.special import k1

from atmosgw.curate.analysis import analyse_waves, apply_noise_floor, make_noise_floor
from atmosgw.curate.analysis import noise_floor as nf
from atmosgw.curate.data import states
from atmosgw.curate.parameters import wave_parameters

PL = ("profile", "level")
N_LEV = 61
DZ = 0.5
Z = 15 + DZ * np.arange(N_LEV)
LZ = (N_LEV + 40) * DZ / 12  # km, scale 12 of the padded profile
K_SCALE_12 = 12 / ((N_LEV + 40) * DZ)  # km^-1
P99 = list(nf.PERCENTILES).index(99.0)
# one window holding every profile (cyclic day: 183 days either side of day 1)
ONE_CELL = dict(lat_centres=[0.0], lon_centres=[0.0], day_centres=[1.0],
                lat_half_width=90, lon_half_width=180, day_half_width=183)
INTERIOR = (slice(10, 50), slice(5, 40))  # levels and scales away from the ends


def make(pert, dlat=0.0, dt_s=3600.0, t0="2007-01-01T00:00:00", lat0=0.0, lon0=0.0,
         extra=None):
    """A detrended profile Dataset [profile x level], profiles dlat degrees of
    latitude and dt_s seconds apart, starting at (lat0, lon0, t0)."""
    pert = np.asarray(pert, dtype=float)
    n_prof, n_lev = pert.shape
    t = np.datetime64(t0, "us") + (np.arange(n_prof)[:, None] * dt_s * 1e6).astype(
        "timedelta64[us]")
    flag = states.new_flags(pert.shape)
    states.set_state(flag, np.isnan(pert), "missing")
    ds = xr.Dataset({
        "latitude": (PL, np.broadcast_to(lat0 + dlat * np.arange(n_prof)[:, None],
                                         pert.shape).copy()),
        "longitude": (PL, np.full(pert.shape, lon0)),
        "time": (PL, t + np.zeros((1, n_lev), "timedelta64[us]")),
        "altitude": (PL, np.broadcast_to(Z[:n_lev], pert.shape).copy()),
        "temperature_perturbation": (PL, pert, {
            "units": "K", "detrending": json.dumps({"variable": "temperature"})}),
        "temperature_perturbation_flag": (PL, flag, states.flag_attrs()),
    })
    for name, values in (extra or {}).items():
        ds[name] = (("profile",), np.asarray(values))
    ds.attrs["format"] = "profile"
    return ds


def noise(n, seed, sigma=1.0):
    return sigma * np.random.default_rng(seed).normal(size=(n, N_LEV))


def pool(floor, null, key=None):
    """The 99th percentile [level x scale] of a one-window floor (key: its index)."""
    cell = floor["noise_amplitude"].sel(null=null).values[0, 0, 0]
    return (cell if key is None else cell[key])[..., P99]


def bit(w, mask):
    """Where wave_flag has a bit of mask."""
    return (w["wave_flag"].values & mask) > 0


@pytest.fixture(scope="module")
def null_floor():
    """The floor of 400 independent white-noise profiles (1 h apart), one window."""
    return make_noise_floor(make(noise(400, 1)), partners=25, min_tail=2, bootstrap=5,
                            **ONE_CELL)


@pytest.fixture(scope="module")
def track():
    """Independent noise profiles 5.5 km and 60 s apart, and their pairs."""
    records = make(noise(400, 2), dlat=0.05, dt_s=60.0)
    return records, analyse_waves(records, "limb_pairs", full_spectrum=True)


@pytest.mark.slow
def test_values_pool_matches_the_analytic_99th_percentile(null_floor):
    """For independent circular Gaussian voices the 99th percentile of
    amplitude_covarying is sqrt(u99 P / 2), u99 K1(u99) = 0.01, P = E|S|^2 of a
    (level, scale) (module docstring). P is the mean over the same 400 profiles."""
    spectra = analyse_waves(make(noise(400, 1)), "limb_pairs", full_spectrum=True)
    s = spectra["spectrum_real"].values + 1j * spectra["spectrum_imag"].values
    power = (np.abs(s) ** 2).mean(axis=0)  # level x scale
    u99 = brentq(lambda u: u * k1(u) - 0.01, 1, 20)
    assert u99 == pytest.approx(5.767, abs=1e-3)
    empirical = pool(null_floor, "values")
    ratio = (empirical / np.sqrt(u99 * power / 2))[INTERIOR]
    print("empirical / analytic 99th percentile: median", np.median(ratio),
          "min", ratio.min(), "max", ratio.max())
    # sampling: 99th percentile of 10000 pairs of 400 profiles; 1.9 % (2500
    # independent pairs) is the lower bound of the error of one (level, scale), P
    # itself has 3 % (5.8 % of 400 profiles, halved by the square root). The median
    # over 1400 cells averages that: 2 %; single cells: 12 % (about 4 sigma)
    assert np.median(ratio) == pytest.approx(1.0, abs=0.02)
    assert np.abs(ratio - 1).max() < 0.12
    assert null_floor["sample_count"].sel(null="values").min() == 10000
    assert null_floor["pair_count"].item() == 10000
    assert null_floor["profile_count"].item() == 400


def test_bootstrap_error_is_of_the_size_of_the_sampling_error(null_floor):
    se = null_floor["noise_amplitude_se"].sel(null="values").values[0, 0, 0][..., P99]
    relative = np.median((se / pool(null_floor, "values"))[INTERIOR])
    print("median bootstrap error of the 99th percentile:", relative)
    # 5 replicates of a cluster bootstrap: of the order of 1-5 %, not 0 or 50 %
    assert 0.003 < relative < 0.1


def test_false_positive_rates(null_floor, track):
    """Independent noise analysed as adjacent pairs: values above the "values" 99th
    percentile are about 1 %; the picked waves are maxima over scale, so more;
    above the "peaks" 99th percentile they are about 1 % again."""
    records, w = track
    s = w["spectrum_real"].values + 1j * w["spectrum_imag"].values
    cospectrum_amp = np.sqrt(np.abs(s[:-1] * np.conj(s[1:])))  # pair x level x scale
    values99, peaks99 = pool(null_floor, "values"), pool(null_floor, "peaks")
    rate_values = (cospectrum_amp > values99[None]).mean()
    scale = np.abs(w["wavenumber_level"].values[..., None]
                   - null_floor["wavenumber"].values).argmin(-1)
    level = np.arange(N_LEV)[None, :]
    picks = w["amplitude_covarying"].values
    rate_picks = (picks > values99[level, scale]).mean()
    threshold = peaks99[level, scale]
    finite = np.isfinite(threshold)
    rate_peaks = (picks[finite] > threshold[finite]).mean()
    print("false positives: values", rate_values, "picks above values 99th", rate_picks,
          "picks above peaks 99th", rate_peaks, "(picks with a peaks floor:",
          finite.mean(), ")")
    # 1.2 million values: binomial error 0.01 %, but the floor's thresholds come from
    # 400 profiles, which biases the rate up (the tail probability is convex in the
    # threshold error): 1 % +- 0.3 %
    assert rate_values == pytest.approx(0.01, abs=0.003)
    # maxima over 50 correlated scales: far more than 1 % (6-8 % found)
    assert rate_picks > 0.03
    # about 20000 picks, but 2-6 pool samples above each cell's 99th percentile: the
    # threshold errors bias it up; 1 % + 1.5 %, and well below the values pool's rate
    assert 0.005 < rate_peaks < 0.025
    assert rate_peaks < rate_picks / 2
    # apply_noise_floor says the same
    applied = apply_noise_floor(w, null_floor)
    assert not bit(applied, 128).any()
    assert np.array_equal(bit(applied, 64), picks < values99[level, scale])  # (no ties)


@pytest.mark.slow
def test_coherent_wave_is_far_above_the_floor_and_noise_is_not():
    floor = make_noise_floor(make(noise(300, 4, 0.1)), partners=10, min_tail=2,
                             bootstrap=0, **ONE_CELL)
    rng = np.random.default_rng(3)
    phases = 0.3 * np.arange(8)
    wave = np.stack([1.0 * np.cos(2 * np.pi * Z / LZ + p) for p in phases])
    coherent = make(wave + 0.1 * rng.normal(size=wave.shape), dlat=0.05, dt_s=60.0)
    w = apply_noise_floor(analyse_waves(coherent, "limb_pairs"), floor)
    mid = slice(15, 45)
    assert np.allclose(w["wavenumber_level"].values[:, mid], K_SCALE_12, rtol=1e-6)
    assert (w["noise_percentile"].values[:, mid] == 100).all()
    peaks = apply_noise_floor(analyse_waves(coherent, "limb_pairs"), floor,
                              null="peaks", floor_percentile=95.0)
    # (noise rarely picks this scale, so the peaks pool often has no floor there)
    found = peaks["noise_percentile"].values[:, mid]
    assert (found[np.isfinite(found)] == 100).all()
    # no wave: the noise's picks sit in the middle of the "peaks" distribution
    quiet = make(0.1 * rng.normal(size=(60, N_LEV)), dlat=0.05, dt_s=60.0)
    q = apply_noise_floor(analyse_waves(quiet, "limb_pairs"), floor, null="peaks",
                          floor_percentile=95.0)
    median = np.nanmedian(q["noise_percentile"].values)
    print("zero amplitude: median peaks percentile", median)
    assert 30 < median < 70  # 50 expected; 1100 picks, sd of the median about 3
    assert np.nanmean(q["noise_percentile"].values >= 95) < 0.15  # 5 % expected


def test_pairs_drawn_follow_the_rules():
    hours = np.random.default_rng(0).uniform(0, 60, 40)
    a, b = nf._draw_pairs(hours, 10, 24.0, np.random.default_rng(5))
    assert not (a == b).any()
    assert (np.abs(hours[a] - hours[b]) >= 24.0).all()
    short = full = 0
    for i in range(hours.size):
        partners = b[a == i]
        available = (np.abs(hours - hours[i]) >= 24.0).sum()
        assert partners.size == min(10, available)
        assert np.unique(partners).size == partners.size  # without replacement
        short += available < 10
        full += available >= 10
    assert short > 0 and full > 0  # both cases were exercised
    again = nf._draw_pairs(hours, 10, 24.0, np.random.default_rng(5))
    other = nf._draw_pairs(hours, 10, 24.0, np.random.default_rng(6))
    assert np.array_equal(again[0], a) and np.array_equal(again[1], b)
    assert not np.array_equal(other[1], b)


def test_disjoint_pairs_follow_the_rules():
    hours = np.random.default_rng(0).uniform(0, 200, 100)
    a, b = nf._draw_disjoint_pairs(hours, 24.0, 30, np.random.default_rng(1))
    assert a.size == 30 and np.array_equal(a, np.sort(a))
    members = np.concatenate([a, b])
    assert np.unique(members).size == members.size  # each profile in at most one pair
    assert (np.abs(hours[a] - hours[b]) >= 24.0).all()
    a2, b2 = nf._draw_disjoint_pairs(hours, 24.0, 1000, np.random.default_rng(1))
    assert a2.size <= 50 and np.unique(np.concatenate([a2, b2])).size == 2 * a2.size


def test_floor_is_reproducible_with_the_seed():
    records = make(noise(40, 7))
    kwargs = dict(partners=4, bootstrap=3, min_tail=1, **ONE_CELL)
    one, two = (make_noise_floor(records, seed=3, **kwargs) for _ in range(2))
    other = make_noise_floor(records, seed=4, **kwargs)
    for name in ("noise_amplitude", "noise_amplitude_se"):
        assert np.array_equal(one[name].values, two[name].values, equal_nan=True)
    assert not np.array_equal(one["noise_amplitude"].values,
                              other["noise_amplitude"].values, equal_nan=True)


def test_windows_are_cyclic_in_longitude_and_day_of_year_and_paper_boxes():
    # 10 profiles either side of the dateline and the year end, 3 days apart
    east = make(noise(10, 1), lon0=179.9, t0="2007-12-31T00:00:00")
    west = make(noise(10, 2), lon0=-179.9, t0="2008-01-02T00:00:00")
    both = xr.concat([east, west], "profile")
    both.attrs["format"] = "profile"
    kwargs = dict(lat_centres=[0.0], day_centres=[1.0], partners=2, bootstrap=0,
                  min_tail=1)
    near = make_noise_floor(both, lon_centres=[180.0], **kwargs)
    far = make_noise_floor(both, lon_centres=[0.0], **kwargs)
    assert near["profile_count"].item() == 20 and far["profile_count"].item() == 0
    # per_year: windows in absolute time, the year is not pooled
    years = xr.concat([make(noise(10, 1), t0="2007-06-10T00:00:00"),
                       make(noise(10, 2), t0="2008-06-10T00:00:00")], "profile")
    years.attrs["format"] = "profile"
    pooled = make_noise_floor(years, lon_centres=[0.0], lat_centres=[0.0],
                              day_centres=[160.0], partners=2, bootstrap=0, min_tail=1)
    single = make_noise_floor(years, lon_centres=[0.0], lat_centres=[0.0],
                              per_year=True, partners=2, bootstrap=0, min_tail=1,
                              day_centres=np.array(["2007-06-10"], "datetime64[us]"))
    assert pooled["profile_count"].item() == 20 and single["profile_count"].item() == 10
    assert single["day"].dtype.kind == "M" and pooled["day"].dtype.kind == "f"
    # paper layout: one 10 x 60 degree box, January, at most paper_pairs disjoint pairs
    box = make(noise(120, 3), lat0=3.0, lon0=10.0, t0="2007-01-01T00:00:00")
    paper = make_noise_floor(box, layout="paper", paper_pairs=20, bootstrap=0,
                             min_tail=1)
    assert paper.attrs["layout"] == "paper" and paper["day"].size == 12
    assert paper["day"].values[0] == 16.0 and paper["profile_count"].sum() == 120
    assert paper["profile_count"].values[0, 9, 3] == 120  # 0..10 N, 0..60 E, January
    assert paper["pair_count"].values.max() == 20


def test_default_sliding_centres():
    """The default window centres (a whole floor of them is too large to build here)."""
    lat, lon = np.zeros(2), np.zeros(2)
    time = np.array(["2007-06-10", "2007-06-11"], "datetime64[us]")
    (lat_c, lon_c, day_c), (in_lat, in_lon, in_day) = nf._windows(
        "sliding", lat, lon, nf._day_of_year(time), time, np.ones(2, bool),
        None, None, None, 5.0, 30.0, 15.5, False)
    assert (lat_c[0], lat_c[-1], lat_c.size) == (-87.5, 87.5, 36)
    assert (lon_c[0], lon_c[-1], lon_c.size) == (-180.0, 150.0, 12)
    assert (day_c[0], day_c[1], day_c[-1], day_c.size) == (1.0, 16.0, 361.0, 25)
    assert in_lat[:, 0].sum() == 2 and in_lon[:, 0].sum() == 3  # 0 deg: two and three
    assert in_day[:, 0].sum() == 2  # day 161: centres 151 and 166 (|d| <= 15.5)


@pytest.mark.slow
def test_normalise_makes_the_percentile_independent_of_a_profile_scale():
    sigma = 2.0
    records = make(noise(200, 20, sigma))
    options = dict(partners=10, bootstrap=0, min_tail=1, **ONE_CELL)
    kelvin = make_noise_floor(records, **options)
    unit = make_noise_floor(records, normalise=True, **options)
    assert unit.attrs["normalised"] == 1
    assert unit["noise_amplitude"].attrs["units"] == "1"
    assert kelvin.attrs["normalised"] == 0
    assert kelvin.attrs["null_source"] == "records"
    # white noise: normalised floor times sigma is the kelvin floor. Each profile's
    # own std scatters by 1/sqrt(2 * 61) = 9 %, so cells differ; the median over
    # 1,400 interior cells is within 5 % (the 99th percentile of 4,000 pairs, 2 %)
    ratio = (pool(unit, "values") * sigma / pool(kelvin, "values"))[INTERIOR]
    print("normalised floor x sigma / kelvin floor: median", np.median(ratio))
    assert np.median(ratio) == pytest.approx(1.0, abs=0.05)
    # multiplying one profile by a constant leaves its waves' percentiles unchanged
    track_records = make(noise(8, 21, sigma), dlat=0.05, dt_s=60.0)
    scaled = track_records.copy(deep=True)
    scaled["temperature_perturbation"].values[3] *= 5.0
    w = apply_noise_floor(analyse_waves(track_records, "limb_pairs"), unit,
                          records=track_records)
    w5 = apply_noise_floor(analyse_waves(scaled, "limb_pairs"), unit, records=scaled)
    assert np.isfinite(w["noise_percentile"].values).all()
    # float32 amplitudes: 1e-3 percent
    assert np.allclose(w["noise_percentile"].values, w5["noise_percentile"].values,
                       atol=1e-3)
    # the floor in the waves' units follows sqrt(sigma_a sigma_b): x sqrt(5) at pairs
    # 2 and 3 (profiles 3 and 4, 1-based), unchanged elsewhere
    factor = w5["noise_floor"].values / w["noise_floor"].values
    assert np.allclose(factor[[2, 3]], np.sqrt(5.0), rtol=1e-4)
    assert np.allclose(factor[[0, 1, 4, 5, 6]], 1.0, rtol=1e-4)
    with pytest.raises(ValueError, match="normalised.*pass records"):
        apply_noise_floor(w, unit)
    with pytest.raises(ValueError, match="cannot be used together"):
        make_noise_floor(records, normalise=True, noise_std=1.0, **options)


@pytest.fixture(scope="module")
def white_floor():
    """Floor of synthetic white noise (std 1) for records that hold a strong wave."""
    wave = 5 * np.cos(2 * np.pi * Z / LZ)
    records = make(noise(400, 22, 3.0) + wave)  # std 3 + a wave: not what the null uses
    return make_noise_floor(records, noise_std=1.0, partners=25, min_tail=2,
                            bootstrap=0, **ONE_CELL)


@pytest.mark.slow
def test_noise_std_gives_the_white_noise_floor(white_floor):
    assert white_floor.attrs["null_source"] == "white_noise"
    assert white_floor.attrs["noise_std"] == 1.0
    # the first draw of the generator (seed 0) is the synthetic noise
    white = np.random.default_rng(0).normal(0.0, 1.0, (400, N_LEV))
    spectra = analyse_waves(make(white), "limb_pairs", full_spectrum=True)
    s = spectra["spectrum_real"].values + 1j * spectra["spectrum_imag"].values
    power = (np.abs(s) ** 2).mean(axis=0)
    u99 = brentq(lambda u: u * k1(u) - 0.01, 1, 20)
    ratio = (pool(white_floor, "values") / np.sqrt(u99 * power / 2))[INTERIOR]
    print("noise_std: empirical / analytic 99th percentile: median", np.median(ratio),
          "min", ratio.min(), "max", ratio.max())
    # as the records-based test: 10,000 pairs of 400 profiles
    assert np.median(ratio) == pytest.approx(1.0, abs=0.02)
    assert np.abs(ratio - 1).max() < 0.12
    # independent noise of the same std: its picks pass the "peaks" 99th at about 1 %
    w = analyse_waves(make(noise(400, 23), dlat=0.05, dt_s=60.0), "limb_pairs")
    scale = np.abs(w["wavenumber_level"].values[..., None]
                   - white_floor["wavenumber"].values).argmin(-1)
    threshold = pool(white_floor, "peaks")[np.arange(N_LEV)[None, :], scale]
    finite = np.isfinite(threshold)
    picks = w["amplitude_covarying"].values
    rate = (picks[finite] > threshold[finite]).mean()
    print("noise_std: picks above the peaks 99th:", rate, "n", finite.sum())
    # as in the false-positive test: 0.5-2.5 % (thresholds from 2-6 samples)
    assert 0.005 < rate < 0.025


def test_defaults_are_unchanged_by_the_new_options():
    records = make(noise(40, 24))
    options = dict(partners=4, bootstrap=2, min_tail=1, **ONE_CELL)
    default = make_noise_floor(records, **options)
    explicit = make_noise_floor(records, normalise=False, noise_std=None, **options)
    for name in default.data_vars:
        assert np.array_equal(default[name].values, explicit[name].values,
                              equal_nan=True), name
    assert default["noise_amplitude"].attrs["units"] == "K"
    assert default.attrs["normalised"] == 0
    assert default.attrs["null_source"] == "records"
    assert "noise_std" not in default.attrs


def test_levels_without_data_are_left_out_of_the_pools():
    pert = noise(40, 25)
    pert[1::2, -5:] = np.nan  # odd profiles: no data at the top 5 levels
    pert[:, -2:] = np.nan  # no profile: the top 2
    records = make(pert)
    filled = np.zeros(pert.shape, bool)
    filled[:, 10] = True  # level 10 filled in every profile
    states.set_state(records["temperature_perturbation_flag"].values, filled, "filled")
    floor = make_noise_floor(records, partners=4, bootstrap=2, min_tail=1, **ONE_CELL)
    count = floor["sample_count"].sel(null="values").values[0, 0, 0]  # [level x scale]
    pairs = floor["pair_count"].item()
    assert (count[:10] == pairs).all() and (count[11:-5] == pairs).all()
    assert (count[10] == 0).all() and (count[-2:] == 0).all()
    assert (0 < count[-5:-2]).all() and (count[-5:-2] < pairs).all()
    amplitude = floor["noise_amplitude"].sel(null="values").values[0, 0, 0]
    assert np.isnan(amplitude[-2:]).all()
    assert (floor["sample_count"].sel(null="peaks").values[0, 0, 0][-2:] == 0).all()


def test_keys_split_the_pairs_and_the_floor():
    orbit = np.arange(120) % 2
    records = make(noise(120, 8) * (1 + 2 * orbit)[:, None], extra={"orbit": orbit})
    floor = make_noise_floor(records, keys=["orbit"], partners=5, bootstrap=0,
                             min_tail=1, **ONE_CELL)
    assert floor["noise_amplitude"].dims[-4:-1] == ("orbit", "altitude", "wavenumber")
    assert list(floor["orbit"].values) == [0, 1]
    assert floor["profile_count"].values.ravel().tolist() == [60, 60]
    assert floor["pair_count"].values.ravel().tolist() == [300, 300]
    ratio = np.median((pool(floor, "values", 1) / pool(floor, "values", 0))[INTERIOR])
    assert ratio == pytest.approx(3.0, rel=0.1)  # sigma 3 against 1; 300 pairs each
    # apply: the key of member a selects the floor
    track_records = make(noise(30, 9) * (1 + 2 * (np.arange(30) % 2))[:, None],
                         dlat=0.05, dt_s=60.0, extra={"orbit": np.arange(30) % 2})
    w = apply_noise_floor(analyse_waves(track_records, "limb_pairs"), floor,
                          records=track_records)
    member_a = w["profile_a"].values - 1
    odd = (np.arange(w.sizes["pair"]) % 2 == 1)
    floor_here = w["noise_floor"].values[:, 10:50]
    ratio = np.median(floor_here[odd]) / np.median(floor_here[~odd])
    assert ratio == pytest.approx(3.0, rel=0.1) and member_a[1] == 1
    with pytest.raises(ValueError, match="pass records"):
        apply_noise_floor(w, floor)


# apply: a floor with a table that is known, so that interpolation is exact

LON_CENTRES = np.arange(-180.0, 180.0, 60.0)
DAY_CENTRES = np.arange(1.0, 365.25, 15.0)


def lon_scale(lon):
    return 1 + 0.5 * np.cos(np.deg2rad(lon))


def day_scale(day):
    return 2 + np.cos(2 * np.pi * (day - 1) / 365.25)


@pytest.fixture(scope="module")
def known_floor():
    """Floor with amplitude(p) = lon_scale(lon) day_scale(day) p at its centres
    (latitude: one centre, 0, half-width 5)."""
    floor = make_noise_floor(make(noise(30, 5)), lat_centres=[0.0], lat_half_width=5.0,
                             lon_centres=LON_CENTRES, day_centres=DAY_CENTRES,
                             partners=3, bootstrap=0, min_tail=1)
    scale = (day_scale(DAY_CENTRES)[None, :, None, None, None, None, None]
             * lon_scale(LON_CENTRES)[None, None, None, :, None, None, None])
    amplitude = floor["noise_amplitude"]
    table = np.broadcast_to(scale * np.array(nf.PERCENTILES), amplitude.shape)
    floor["noise_amplitude"] = amplitude.copy(data=table.astype(np.float32))
    return floor


@pytest.fixture(scope="module")
def pair_waves():
    return analyse_waves(make(noise(12, 6), dlat=0.05, dt_s=60.0), "limb_pairs")


def at(waves, amplitude=None, lat=0.0, lon=0.0, doy=1.0, year=2007):
    """A copy of waves with every point moved to (lat, lon, day of year) and
    amplitude_covarying set (all points)."""
    out = waves.copy(deep=True)
    shape = out["latitude"].shape
    out["latitude"][:] = lat
    out["longitude"][:] = lon
    elapsed = np.timedelta64(round((doy - 1) * 86400e6), "us")
    out["time"][:] = np.datetime64(f"{year}-01-01", "us") + elapsed
    if amplitude is not None:
        out["amplitude_covarying"][:] = np.broadcast_to(amplitude, shape)
    return out


def test_apply_interpolates_cyclically_across_the_dateline_and_the_year_end(
        known_floor, pair_waves):
    for lon, doy in ((179.9, 1.0), (-179.9, 1.0), (0.0, 363.625), (0.0, 3.0),
                     (179.9, 363.625), (25.0, 100.0)):
        w = apply_noise_floor(at(pair_waves, 1.0, lon=lon, doy=doy), known_floor)
        by_lon = np.interp(lon, LON_CENTRES, lon_scale(LON_CENTRES), period=360)
        by_day = np.interp(doy, DAY_CENTRES, day_scale(DAY_CENTRES), period=365.25)
        # float32 table, float64 weights: 1e-5
        assert np.allclose(w["noise_floor"].values, 99.0 * by_lon * by_day,
                           rtol=1e-5), (lon, doy)
        assert not bit(w, 128).any()
    # the two sides of the dateline get nearly the same floor (the table is smooth)
    east = apply_noise_floor(at(pair_waves, 1.0, lon=179.9), known_floor)
    west = apply_noise_floor(at(pair_waves, 1.0, lon=-179.9), known_floor)
    assert np.allclose(east["noise_floor"].values, west["noise_floor"].values,
                       rtol=1e-3)


def test_apply_percentile_caps_interpolation_and_coverage(known_floor, pair_waves):
    scale = lon_scale(0.0) * day_scale(1.0)  # the table at a centre: scale * p
    values = {"below": 0.5 * scale, "p98": 98.0 * scale, "p50": 50.0 * scale,
              "above": 1000.0 * scale}
    for name, amplitude in values.items():
        w = apply_noise_floor(at(pair_waves, amplitude), known_floor)
        got = np.unique(w["noise_percentile"].values)
        expected = {"below": 0.0, "p98": 98.0, "p50": 50.0, "above": 100.0}[name]
        assert np.allclose(got, expected, atol=1e-4), name
    # the first stored value is the 1st percentile: exactly 1
    w = apply_noise_floor(at(pair_waves, 1.0 * scale), known_floor)
    assert np.allclose(w["noise_percentile"].values, 1.0, atol=1e-4)
    # outside the floor (latitude 40, half-width 5): NaN, no_noise_floor, and never
    # below_noise_floor
    w = apply_noise_floor(at(pair_waves, 0.5 * scale, lat=40.0), known_floor)
    assert np.isnan(w["noise_percentile"].values).all()
    assert np.isnan(w["noise_floor"].values).all()
    assert bit(w, 128).all() and not bit(w, 64).any()
    # an amplitude of NaN has no percentile and is not flagged as lacking a floor
    nan_waves = at(pair_waves, np.nan)
    w = apply_noise_floor(nan_waves, known_floor)
    assert np.isnan(w["noise_percentile"].values).all()
    assert not bit(w, 192).any()
    assert np.isfinite(w["noise_floor"].values).all()
    # nearest: the table value of the nearest centre
    w = apply_noise_floor(at(pair_waves, 1.0, lon=25.0), known_floor, method="nearest")
    assert np.allclose(w["noise_floor"].values, 99.0 * lon_scale(0.0) * day_scale(1.0),
                       rtol=1e-5)


def test_apply_gives_no_floor_in_gaps_between_given_centres(pair_waves):
    """Latitude centres -50, 50 and days 1, 181 (half-widths 5 and 15.5): no window
    covers the equator or day 90."""
    floor = make_noise_floor(make(noise(30, 5)), lat_centres=[-50.0, 50.0],
                             lon_centres=[0.0], lon_half_width=180,
                             day_centres=[1.0, 181.0], partners=3, bootstrap=0,
                             min_tail=1)
    amplitude = floor["noise_amplitude"]
    table = np.broadcast_to(np.array(nf.PERCENTILES), amplitude.shape)
    floor["noise_amplitude"] = amplitude.copy(data=table.astype(np.float32))
    for lat, doy, covered in ((0.0, 1.0, False), (44.0, 1.0, False),
                              (46.0, 1.0, True), (-54.0, 1.0, True),
                              (-55.0, 181.0, True), (50.0, 90.0, False),
                              (50.0, 196.0, True), (50.0, 355.0, True)):
        for method in ("linear", "nearest"):
            w = apply_noise_floor(at(pair_waves, 1.0, lat=lat, doy=doy), floor,
                                  method=method)
            assert bit(w, 128).all() != covered, (lat, doy, method)
            assert np.isfinite(w["noise_floor"].values).all() == covered

def test_apply_mask_changes_only_what_it_should(known_floor, pair_waves):
    scale = lon_scale(0.0) * day_scale(1.0)
    waves = at(pair_waves, 200.0 * scale)  # above the 99th percentile everywhere
    waves["amplitude_covarying"].values[:, ::2] = 10.0 * scale  # below it: even levels
    waves["latitude"].values[:3] = 40.0  # no floor for the first three pairs
    plain = apply_noise_floor(waves, known_floor)
    below, none = bit(plain, 64), bit(plain, 128)
    assert below[3:, ::2].all() and not below[3:, 1::2].any() and not below[:3].any()
    assert none[:3].all() and not none[3:].any()
    # mask=None: every existing variable is bit-identical, the flag only gains bits
    for name in waves.variables:
        a, b = waves[name].values, plain[name].values
        if name == "wave_flag":
            assert np.array_equal(b & 63, a)
        else:
            assert np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")
    added = set(plain.variables) - set(waves.variables)
    assert added == {"noise_percentile", "noise_floor"}
    assert plain["wave_flag"].attrs["flag_meanings"].split()[-2:] == [
        "below_noise_floor", "no_noise_floor"]
    assert list(plain["wave_flag"].attrs["flag_masks"])[-2:] == [64, 128]
    assert json.loads(plain.attrs["noise_floor"])["floor_percentile"] == 99.0
    # mask=False is the same as mask=None
    off = apply_noise_floor(waves, known_floor, mask=False)
    for name in plain.variables:
        a, b = plain[name].values, off[name].values
        assert np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"), name
    # mask=99: the wave quantities are NaN where below, nothing else changes
    for mask in (99, True):
        masked = apply_noise_floor(waves, known_floor, mask=mask)
        wave_quantities = ("amplitude_voice", "amplitude_voice_b",
                           "amplitude_covarying", "wavenumber_level",
                           "phase_difference", "wavenumber_link")
        for name in plain.variables:
            a, b = plain[name].values, masked[name].values
            if name in wave_quantities:
                assert np.isnan(b[below]).all()
                # (points without a floor are kept)
                assert np.array_equal(a[~below], b[~below], equal_nan=True)
            else:
                assert np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"), name


def test_apply_mask_threshold_and_wave_parameters(known_floor, pair_waves):
    scale = lon_scale(0.0) * day_scale(1.0)
    waves = at(pair_waves, 60.0 * scale)  # the 60th percentile
    # the threshold is the mask percentile if a number, else floor_percentile (99)
    assert bit(apply_noise_floor(waves, known_floor, mask=75.0), 64).all()
    assert not bit(apply_noise_floor(waves, known_floor, mask=50.0), 64).any()
    assert bit(apply_noise_floor(waves, known_floor), 64).all()
    # wave_parameters output: wave quantities masked, backgrounds not
    physical = wave_parameters(waves, background_temperature=250.0,
                               buoyancy_frequency=0.02)
    masked = apply_noise_floor(physical, known_floor, mask=True)
    for name in ("momentum_flux", "potential_energy", "vertical_wavelength",
                 "horizontal_wavelength", "amplitude_covarying"):
        assert np.isnan(masked[name].values).all(), name
    for name in ("background_temperature", "background_pressure", "background_density",
                 "latitude", "separation"):
        assert np.array_equal(masked[name].values, physical[name].values,
                              equal_nan=True)
    kept = apply_noise_floor(physical, known_floor)
    assert np.array_equal(kept["momentum_flux"].values,
                          physical["momentum_flux"].values, equal_nan=True)


@pytest.mark.slow
def test_apply_with_several_waves_and_other_options_raises():
    records = make(noise(80, 10))
    floor = make_noise_floor(records, partners=5, bootstrap=0, min_tail=1, n_waves=2,
                             **ONE_CELL)
    pairs = make(noise(10, 11), dlat=0.05, dt_s=60.0)
    w = apply_noise_floor(analyse_waves(pairs, "limb_pairs", n_waves=2), floor)
    assert w["noise_percentile"].dims == w["amplitude_covarying"].dims == (
        "pair", "level", "wave")
    assert np.isfinite(w["noise_percentile"].values[..., 0]).all()
    for options in ({}, {"n_waves": 2, "c": 2.0}, {"n_waves": 2, "pad": 10},
                    {"n_waves": 2, "peak_rule": "findpeaks"},
                    {"n_waves": 2, "drop_first_scale": True},
                    {"n_waves": 2, "min_wavelength_km": 2.0}):
        with pytest.raises(ValueError, match="other wave options"):
            apply_noise_floor(analyse_waves(pairs, "limb_pairs", **options), floor)
    with pytest.raises(ValueError, match="for 'limb_pairs' waves"):
        apply_noise_floor(analyse_waves(pairs, "limb_1d", n_waves=2), floor)


def test_floor_saves_to_netcdf_and_the_pools_use_the_detector_picks(tmp_path):
    floor = make_noise_floor(make(noise(40, 12)), partners=4, bootstrap=2, min_tail=1,
                             **ONE_CELL)
    file = tmp_path / "floor.nc"
    floor.to_netcdf(file, engine="netcdf4")
    back = xr.load_dataset(file, engine="netcdf4")
    assert np.array_equal(back["noise_amplitude"].values,
                          floor["noise_amplitude"].values, equal_nan=True)
    assert back["noise_amplitude"].dtype == np.float32
    pairs = analyse_waves(make(noise(5, 13), dlat=0.05, dt_s=60.0), "limb_pairs")
    assert apply_noise_floor(pairs, back)["noise_percentile"].notnull().all()
    # the peaks pool holds exactly one pick per pair and level (n_waves 1, no no_peak)
    picks = floor["sample_count"].sel(null="peaks").sum().item()
    assert picks == floor["pair_count"].item() * N_LEV


def test_apply_again_replaces_the_earlier_noise_flags(known_floor, pair_waves):
    """A second flag-only call flags as a fresh call would; other bits kept."""
    scale = lon_scale(0.0) * day_scale(1.0)
    waves = at(pair_waves, 98.0 * scale)  # the 98th percentile everywhere
    first = apply_noise_floor(waves, known_floor)  # floor 99: all below
    assert bit(first, 64).all()
    again = apply_noise_floor(first, known_floor, floor_percentile=95.0)
    fresh = apply_noise_floor(waves, known_floor, floor_percentile=95.0)
    assert not bit(fresh, 64).any()
    assert np.array_equal(again["wave_flag"].values, fresh["wave_flag"].values)
    assert np.array_equal(again["wave_flag"].values & 63,
                          waves["wave_flag"].values & 63)
    # masked waves again (as documented): bits kept, percentile and floor NaN
    masked = apply_noise_floor(waves, known_floor, mask=True)
    rerun = apply_noise_floor(masked, known_floor, mask=True)
    assert np.array_equal(rerun["wave_flag"].values, masked["wave_flag"].values)
    assert np.isfinite(masked["noise_percentile"].values).all()
    assert np.isnan(rerun["noise_percentile"].values).all()
    assert np.isnan(rerun["noise_floor"].values).all()


def _as_wind(records):
    r = records.rename({"temperature_perturbation": "eastward_wind_perturbation",
                        "temperature_perturbation_flag":
                            "eastward_wind_perturbation_flag"})
    r["eastward_wind_perturbation"].attrs["units"] = "m s-1"
    return r


@pytest.mark.parametrize("normalise", [False, True])
def test_a_floor_of_another_variable_is_refused(normalise):
    # a temperature floor (K) used to be applied to wind waves, relabelled m s-1
    options = dict(partners=3, bootstrap=0, min_tail=1, **ONE_CELL)
    floor = make_noise_floor(make(noise(30, 5)), normalise=normalise, **options)
    wind = _as_wind(make(noise(12, 6), dlat=0.05, dt_s=60.0))
    waves = analyse_waves(wind, "limb_pairs", "eastward_wind")
    with pytest.raises(ValueError, match="made for 'temperature'"):
        apply_noise_floor(waves, floor, records=wind)


def test_units_must_match_only_for_an_unnormalised_floor():
    options = dict(partners=3, bootstrap=0, min_tail=1, **ONE_CELL)
    records = make(noise(30, 5))
    track = make(noise(12, 6), dlat=0.05, dt_s=60.0)
    track["temperature_perturbation"].attrs["units"] = "mK"
    waves = analyse_waves(track, "limb_pairs")
    assert waves["amplitude_covarying"].attrs["units"] == "mK"
    with pytest.raises(ValueError, match="floor is in 'K'"):
        apply_noise_floor(waves, make_noise_floor(records, **options))
    unit = make_noise_floor(records, normalise=True, **options)
    w = apply_noise_floor(waves, unit, records=track)  # dimensionless: accepted
    assert w["noise_floor"].attrs["units"] == "mK"
