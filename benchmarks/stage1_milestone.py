"""Stage 1 milestone: one HIRDLS day sampled from a global model by all routes.

Run from the repository root with the package's environment:

    python benchmarks/stage1_milestone.py [--out DIR] [--synthetic]

``--out DIR``: where the JSON record is written (default: a new temporary
directory; use a folder outside the repository and any data directory).
``--synthetic``: force the synthetic HIRDLS-like day instead of the real one.

Steps: (1) the geometry of 2007-01-01 from ``load_limb_sounders`` (if the data
are not available, a synthetic day of about 5,500 profiles is used and the
report says so); (2) a global 1.5 degree model with levels about 1 km apart
from the surface to 80 km, built from analytic plane waves; (3) timing, peak
memory (``tracemalloc``, whose overhead is included in the times), table size
and the differences between the routes; (4) the response to an oblique wave on
the real geometry against its analytic value, with the wrong-geometry
predictions for comparison; (5) a 10 km vertical wave through ``sample_model``,
``detrend`` and ``analyse_waves``. A compact report is printed and the same
numbers are written as ``stage1_milestone.json``.
"""

import argparse
import json
import sys
import tempfile
import time
import tracemalloc
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
try:
    import atmosgw.sample  # noqa: F401
except ImportError:
    # run from a source checkout without installing the package
    sys.path.insert(0, str(REPO / "src"))

from atmosgw.curate.analysis import analyse_waves, detrend  # noqa: E402
from atmosgw.curate.atmosphere import (  # noqa: E402
    height_to_pressure,
    pressure_to_height,
)
from atmosgw.curate.data import validate  # noqa: E402
from atmosgw.curate.geodesy import azimuth  # noqa: E402

from atmosgw.sample import (  # noqa: E402
    PlaneWave,
    apply_weights,
    build_weights,
    field_on_grid,
    gaussian_response,
    make_plan,
    read_characterisation,
    sample_direct,
    sample_factored,
    sample_model,
    synthetic_field,
)

DAY = "2007-01-01"
LOS_VARIABLE = "ViewDirectionAtNominalAltitude"
BACKGROUND_KM = (0, 11, 20, 32, 47, 51, 71, 80)  # US Standard Atmosphere shape
BACKGROUND_K = (288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65, 196.65)


def main():
    args = parse_args()
    out_dir = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="stage1_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"python": sys.version.split()[0], "numpy": np.__version__}
    char = read_characterisation(REPO / "characterisations" / "hirdls.toml")
    report["characterisation"] = char["id"]

    obs, real = load_geometry(args.synthetic, report)
    plan = make_plan(obs, char)
    n_valid = int(plan["valid"].values.sum())
    report["measurements"] = {"profiles": int(obs.sizes["profile"]),
                              "levels": int(obs.sizes["level"]), "sampled": n_valid}
    say(f"geometry: {'REAL HIRDLS ' + DAY if real else 'SYNTHETIC (not real data)'}: "
        f"{obs.sizes['profile']} profiles x {obs.sizes['level']} levels, "
        f"{n_valid} measurements sampled")

    field_one, field_two = build_fields(report)
    compare_routes(plan, field_one, field_two, report)
    oblique_wave(plan, report)
    pipeline(obs, char, field_one.longitude, report)

    path = out_dir / "stage1_milestone.json"
    path.write_text(json.dumps(report, indent=2, default=float))
    say(f"\nJSON written to {path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", help="directory for the JSON record")
    parser.add_argument("--synthetic", action="store_true",
                        help="force the synthetic HIRDLS-like day")
    return parser.parse_args()


def say(text):
    print(text, flush=True)


def measure(label, report, function, *args, **kwargs):
    """Run a function; record wall time (s) and peak traced memory (MB)."""
    tracemalloc.start()
    start = time.perf_counter()
    result = function(*args, **kwargs)
    seconds = time.perf_counter() - start
    peak = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    report.setdefault("timing", {})[label] = {"seconds": seconds, "peak_MB": peak}
    say(f"  {label:<28s} {seconds:9.1f} s   peak {peak:8.0f} MB")
    return result


# step 1: geometry


def load_geometry(force_synthetic, report):
    if not force_synthetic:
        try:
            from atmosgw.curate.obs import load_limb_sounders
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                obs = load_limb_sounders(DAY, "HIRDLS", additional_vars=[LOS_VARIABLE])
            report["geometry"] = f"real HIRDLS {DAY}"
            return obs, True
        except Exception as error:  # data folder not configured or day absent
            say(f"real HIRDLS data not available ({type(error).__name__}: "
                f"{str(error)[:120]}); using a synthetic day instead")
    report["geometry"] = "SYNTHETIC HIRDLS-like day (not real data)"
    return synthetic_day(), False


def synthetic_day(n_profiles=5553, n_orbits=14):
    """About 5,500 profiles on 14 inclined great-circle orbits, 85 levels
    (18-60 km every 0.5 km); the look direction is the track bearing - 133."""
    sys.path.insert(0, str(REPO / "tests"))
    from builders import LOS_NAME, make_obs  # noqa: PLC0415

    obs = make_obs(n_profiles=n_profiles)
    per_orbit = int(np.ceil(n_profiles / n_orbits))
    index = np.arange(n_profiles)
    orbit, step = index // per_orbit, index % per_orbit
    u = 2 * np.pi * step / per_orbit
    node = -180.0 + 360.0 * orbit / n_orbits
    inc = np.deg2rad(80.0)
    lat = np.rad2deg(np.arcsin(np.sin(inc) * np.sin(u)))
    lon = node + np.rad2deg(np.arctan2(np.cos(inc) * np.sin(u), np.cos(u)))
    lon = (lon + 180.0) % 360.0 - 180.0
    heading = np.full(n_profiles, np.nan)
    heading[1:] = azimuth(lat[:-1], lon[:-1], lat[1:], lon[1:])
    heading[0] = heading[1]
    n_lev = obs.sizes["level"]
    shape = (n_profiles, n_lev)
    obs["latitude"] = (("profile", "level"), np.repeat(lat[:, None], n_lev, axis=1),
                       obs["latitude"].attrs)
    obs["longitude"] = (("profile", "level"), np.repeat(lon[:, None], n_lev, axis=1),
                        obs["longitude"].attrs)
    seconds = (86400.0 * index / n_profiles * 1e6).astype("timedelta64[us]")
    obs["time"] = (("profile", "level"), np.repeat(
        (np.datetime64("2007-01-01T00:00:00", "us") + seconds)[:, None], n_lev, axis=1))
    obs[LOS_NAME] = (("profile", "level"),
                     np.broadcast_to(((heading - 133.0)[:, None] + 180) % 360 - 180,
                                     shape).copy(), {"units": "degree"})
    return obs


# step 2: the model grid


def background(z):
    return np.interp(z, BACKGROUND_KM, BACKGROUND_K)


def build_fields(report):
    lon = np.arange(0.0, 360.0, 1.5)
    lat = np.arange(-90.0, 90.0 + 0.1, 1.5)
    heights = np.arange(0.0, 80.1, 1.0)
    pressure = height_to_pressure(heights)
    time_step = np.array([np.datetime64("2007-01-01T12:00:00", "us")])
    k1 = 2 * np.pi / 500.0
    wave_one = PlaneWave(3.0, k1 * np.sin(np.deg2rad(30)), k1 * np.cos(np.deg2rad(30)),
                         2 * np.pi / 10.0, 0.3, 0.0, 0.0, 40.0)
    k2 = 2 * np.pi / 800.0
    direction = np.deg2rad(120)
    wave_two = PlaneWave(2.0, k2 * np.sin(direction), k2 * np.cos(direction),
                         2 * np.pi / 7.0, 1.1, 20.0, 60.0, 40.0)
    fields = []
    for wave in (wave_one, wave_two):
        exact = synthetic_field([wave], background=background)
        fields.append(field_on_grid(exact, lon, lat, pressure, time_step))
    report["model"] = {
        "grid_degrees": 1.5, "longitudes": lon.size, "latitudes": lat.size,
        "levels": pressure.size, "levels_km": [0.0, 80.0],
        "wave_one": "500 km horizontal (30 deg from north), 10 km vertical, 3 K",
        "wave_two": "800 km horizontal (120 deg from north), 7 km vertical, 2 K"}
    say(f"model: {lon.size} x {lat.size} x {pressure.size} grid, two fields")
    return fields


# step 3: routes


def compare_routes(plan, field_one, field_two, report):
    say("routes (default nodes (33, 9, 13)); times include tracemalloc overhead:")
    direct = measure("direct, field one", report, sample_direct, plan, field_one)
    factored = measure("factored, field one", report, sample_factored, plan, field_one)
    table = measure("table build", report, build_weights, plan, field_one)
    applied = measure("table apply, field one", report, apply_weights, table, field_one)
    applied_two = measure("table apply, field two", report, apply_weights, table,
                          field_two)
    report["table"] = {"counts": table.counts, "nnz": table.nnz, "bytes": table.nbytes,
                       "MB": table.nbytes / 1e6}
    say(f"  table: {table.counts}, {table.nnz} non-zeros, {table.nbytes / 1e6:.1f} MB")
    report["differences_K"] = {}
    for label, other in (("direct-factored", factored), ("direct-table", applied)):
        diff = (direct["temperature"] - other["temperature"]).ravel()
        diff = diff[np.isfinite(diff)]
        both_nan = (np.isnan(direct["temperature"]) != np.isnan(other["temperature"]))
        report["differences_K"][label] = {
            "max_abs": float(np.abs(diff).max()),
            "rms": float(np.sqrt(np.mean(diff**2))),
            "n_compared": int(diff.size), "nan_mismatches": int(both_nan.sum())}
        for name in ("on_grid_fraction", "valid_weight_fraction"):
            d = np.nanmax(np.abs(direct[name] - other[name]))
            report["differences_K"][label][f"max_abs_{name}"] = float(d)
        say(f"  {label}: max |diff| {report['differences_K'][label]['max_abs']:.2e} K, "
            f"rms {report['differences_K'][label]['rms']:.2e} K "
            f"({diff.size} values, {int(both_nan.sum())} NaN mismatches)")
    # field two through the same table, against the direct route on a subset
    subset = np.arange(0, plan.sizes["profile"], 20)
    sub_plan = plan.isel(profile=subset)
    direct_two = measure("direct, field two (1/20)", report, sample_direct, sub_plan,
                         field_two)
    diff = (direct_two["temperature"] - applied_two["temperature"][subset]).ravel()
    diff = diff[np.isfinite(diff)]
    report["differences_K"]["direct-table, field two, every 20th profile"] = {
        "max_abs": float(np.abs(diff).max()), "rms": float(np.sqrt(np.mean(diff**2))),
        "n_compared": int(diff.size)}
    say(f"  direct-table, field two (every 20th profile): max |diff| "
        f"{np.abs(diff).max():.2e} K, rms {np.sqrt(np.mean(diff**2)):.2e} K "
        f"({diff.size} values)")


# step 4: the oblique wave on the real geometry


def oblique_wave(plan, report, n_sample=2000, seed=7):
    """Sampled perturbation of a plane wave defined about each measurement's own
    position (exact there) against amplitude * response * cos(phase)."""
    rng = np.random.default_rng(seed)
    valid = np.argwhere(plan["valid"].values)
    chosen = valid[rng.choice(len(valid), size=n_sample, replace=False)]
    k = 2 * np.pi / 300.0
    heading = np.deg2rad(35.0)
    kx, ky, m = k * np.sin(heading), k * np.cos(heading), 2 * np.pi / 10.0
    phases = rng.uniform(0, 2 * np.pi, n_sample)
    sampled = np.empty(n_sample)
    predicted, mirrored, swapped = (np.empty(n_sample) for _ in range(3))
    start = time.perf_counter()
    for n, ((i_profile, i_level), phase) in enumerate(zip(chosen, phases)):
        mini = plan.isel(profile=[int(i_profile)], level=[int(i_level)])
        lat0 = float(mini["latitude"].values[0, 0])
        lon0 = float(mini["longitude"].values[0, 0])
        z0 = float(pressure_to_height(mini["pressure"].values[0, 0]))
        wave = PlaneWave(1.0, kx, ky, m, phase, lat0, lon0, z0)
        sampled[n] = sample_direct(mini, synthetic_field([wave]))["temperature"][0, 0]
        sx, sy, sz = (float(mini[s].values[0, 0]) for s in
                      ("sigma_along", "sigma_across", "sigma_vertical"))
        az = float(mini["line_of_sight_azimuth"].values[0, 0])
        c = np.cos(phase)
        predicted[n] = gaussian_response(wave, sx, sy, sz, az) * c
        mirrored[n] = gaussian_response(wave, sx, sy, sz, -az) * c
        swapped[n] = gaussian_response(wave, sy, sx, sz, az) * c
    err = sampled - predicted
    result = {
        "n_measurements": n_sample, "amplitude_K": 1.0,
        "horizontal_wavelength_km": 300.0, "vertical_wavelength_km": 10.0,
        "max_abs_error_over_amplitude": float(np.abs(err).max()),
        "rms_error_over_amplitude": float(np.sqrt(np.mean(err**2))),
        "rms_prediction_mirrored_azimuth_minus_true": float(
            np.sqrt(np.mean((mirrored - predicted) ** 2))),
        "rms_prediction_swapped_axes_minus_true": float(
            np.sqrt(np.mean((swapped - predicted) ** 2))),
        "rms_sampled_minus_mirrored_prediction": float(
            np.sqrt(np.mean((sampled - mirrored) ** 2))),
        "rms_sampled_minus_swapped_prediction": float(
            np.sqrt(np.mean((sampled - swapped) ** 2))),
        "seconds": time.perf_counter() - start,
        "note": ("the wave is defined about each measurement's own position, so "
                 "the plane-wave geometry is exact at the blob centre; the "
                 "remaining error is the 4-sigma truncation (about 6e-5 of the "
                 "amplitude), node spacing, and the sphere-versus-plane "
                 "difference over the blob (k L^2 / 2R with L up to 250 km)")}
    report["oblique_wave"] = result
    say("oblique wave (analytic field, direct route, "
        f"{n_sample} measurements, wave about each measurement):")
    for key in ("max_abs_error_over_amplitude", "rms_error_over_amplitude",
                "rms_prediction_mirrored_azimuth_minus_true",
                "rms_prediction_swapped_axes_minus_true",
                "rms_sampled_minus_mirrored_prediction",
                "rms_sampled_minus_swapped_prediction"):
        say(f"  {key}: {result[key]:.3e}")


# step 5: the pipeline


def pipeline(obs, char, longitude, report, every=10):
    """A 10 km vertical wave through sample_model (auto), detrend and the
    Stockwell analysis; amplitude ratio against the predicted response."""
    sub = obs.isel(profile=slice(0, None, every))
    lon = longitude
    lat = np.arange(-90.0, 90.0 + 0.1, 1.5)
    heights = np.arange(0.0, 80.1, 1.0)
    pressure = height_to_pressure(heights)
    wavelength = 10.0
    m = 2 * np.pi / wavelength
    wave = PlaneWave(3.0, 0.0, 0.0, m, 0.4, 0.0, 0.0, 40.0)  # no horizontal phase
    field = field_on_grid(synthetic_field([wave], background=background), lon, lat,
                          pressure, np.array([np.datetime64("2007-01-01T12:00:00",
                                                            "us")]))
    start = time.perf_counter()
    sampled = sample_model(sub, field, char, route="auto")
    seconds_sample = time.perf_counter() - start
    validate(sampled, "profile")
    control = sampled.copy()
    control["temperature"] = (control["temperature"].dims,
                              control["temperature_point"].values,
                              control["temperature"].attrs)
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w_sampled = analyse_waves(detrend(sampled, fill_nan="zero", fill_ends=True),
                                  "limb_1d")
        w_control = analyse_waves(detrend(control, fill_nan="zero", fill_ends=True),
                                  "limb_1d")
    seconds_analysis = time.perf_counter() - start
    altitude = sampled["altitude"].values
    a_s = w_sampled["amplitude_voice"].values.astype(float)
    a_c = w_control["amplitude_voice"].values.astype(float)
    use = (altitude >= 25) & (altitude <= 50) & np.isfinite(a_s) & (a_c > 0.3)
    ratio = a_s[use] / a_c[use]
    sigma_z = float(char["widths_fwhm_km"]["vertical"]) / (2 * np.sqrt(2 * np.log(2)))
    predicted = float(np.exp(-0.5 * (m * sigma_z) ** 2))
    report["pipeline"] = {
        "profiles": int(sub.sizes["profile"]), "route_used": json.loads(
            sampled.attrs["options"])["route_used"],
        "vertical_wavelength_km": wavelength, "predicted_response": predicted,
        "ratio_median": float(np.median(ratio)), "ratio_mean": float(ratio.mean()),
        "ratio_std": float(ratio.std()),
        "ratio_p05_p95": [float(np.percentile(ratio, 5)),
                          float(np.percentile(ratio, 95))],
        "n_values": int(ratio.size), "seconds_sample_model": seconds_sample,
        "seconds_detrend_and_analysis": seconds_analysis,
        "note": ("the model field is a horizontally uniform wave on a grid with 1 "
                 "km levels, interpolated linearly in log pressure; that "
                 "interpolation (a few percent for a 10 km wave) is part of the "
                 "spread, which the Gaussian response does not include")}
    route_used = report["pipeline"]["route_used"]
    say(f"pipeline ({sub.sizes['profile']} profiles, route {route_used}): "
        f"predicted response {predicted:.4f}; ratio median "
        f"{report['pipeline']['ratio_median']:.4f}, std {ratio.std():.4f}, "
        f"5-95% {report['pipeline']['ratio_p05_p95'][0]:.4f}-"
        f"{report['pipeline']['ratio_p05_p95'][1]:.4f} over {ratio.size} values")


if __name__ == "__main__":
    main()
