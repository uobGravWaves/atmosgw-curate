"""Profile Datasets changed in MATLAB and sent back (matlab/gw_dataset.m:
data.from_matlab), profile selection (select_profiles) and to_netcdf's drop.

The MATLAB side is mimicked here as gw_struct and gw_dataset do it: values in
column-major order, times as datenums, attributes through JSON."""

import json

import numpy as np
import pytest
import xarray as xr
from test_pw_detrend import START, orbit_profiles

import atmosgw as gw
from atmosgw.curate.data import FormatError, load_netcdf, states, to_netcdf
from atmosgw.curate.data.from_matlab import profile_from_matlab
from atmosgw.curate.matlab_time import datetime_to_datenum


def detrended(n_days=3):
    ds, _ = orbit_profiles(n_days=n_days, step_minutes=10.0)
    return gw.detrend(ds, "savgol", var="temperature", window=5)


def to_struct(ds):
    """As gw_struct: {name: values as MATLAB holds them}, dims, attrs."""
    values = {}
    for name, v in ds.variables.items():
        x = v.values
        if x.dtype.kind == "M":
            x = datetime_to_datenum(x)
        elif x.dtype.kind == "f":
            x = x.astype(np.float64)
        values[name] = x
    dims = {name: list(v.dims) for name, v in ds.variables.items()}
    var_attrs = {name: v.attrs for name, v in ds.variables.items()}
    return values, dims, ds.attrs, var_attrs


def from_struct(values, dims, attrs, var_attrs, note=""):
    """As gw_dataset: flatten column-major, send shapes, attributes as JSON."""
    def default(o):
        return o.tolist() if hasattr(o, "tolist") else str(o)
    variables = {}
    for name, x in values.items():
        x = np.asarray(x)
        flat = (list(x.ravel(order="F")) if x.dtype.kind in "OUS"
                else x.ravel(order="F"))
        variables[name] = {"values": flat, "shape": list(x.shape),
                           "dims": dims[name]}
    # (MATLAB's jsondecode then jsonencode: numbers lose their int/float type)
    attrs_json = json.dumps(json.loads(json.dumps(attrs, default=default)))
    var_attrs_json = json.dumps(
        {k: var_attrs[k] for k in values if k in var_attrs}, default=default)
    return profile_from_matlab(variables, attrs_json, var_attrs_json, note)


# ------------------------------------------------------------- gw_dataset


def test_unchanged_round_trip_is_the_same_dataset():
    ds = detrended()
    back = from_struct(*to_struct(ds))
    assert list(back.variables) == list(ds.variables)
    for name, v in ds.variables.items():
        assert back[name].dims == v.dims
        assert back[name].dtype == v.dtype, name
        if v.dtype.kind == "M":
            gap = np.abs((back[name].values - v.values) / np.timedelta64(1, "us"))
            assert np.nanmax(gap) <= 10  # (a float64 datenum: about 10 us)
        else:
            np.testing.assert_array_equal(back[name].values, v.values)
        assert back[name].attrs.keys() == v.attrs.keys()
    changed = {k for k in ds.attrs if back.attrs[k] != ds.attrs[k]}
    assert changed <= {"data", "preprocessing", "state_counts"}
    # (recounted for every flagged variable: the test data list only some)
    for part in ds.attrs["state_counts"].split("; "):
        assert part in back.attrs["state_counts"].split("; ")
    assert back.attrs["preprocessing"].endswith("rebuilt with gw_dataset")


def test_changed_profiles_go_on_through_the_analysis():
    """Profiles dropped and a convolution that spreads NaN: the new NaN are
    not_computed, the result validates and detrends."""
    ds, _ = orbit_profiles(n_days=3, step_minutes=10.0)
    values, dims, attrs, var_attrs = to_struct(ds.assign_attrs(data="raw"))
    keep = np.arange(0, ds.sizes["profile"], 2)
    values = {k: v[keep] if dims[k][:1] == ["profile"] else v
              for k, v in values.items()}
    temperature = values["temperature"].copy()
    temperature[3, 4] = np.nan  # (a gap; then a 3-point kernel spreads it)
    values["temperature_flag"][3, 4] = states.state("missing").bit
    kernel = np.ones(3) / 3
    smoothed = np.array([np.convolve(row, kernel, mode="same") for row in temperature])
    values["temperature"] = smoothed
    back = from_struct(values, dims, attrs, var_attrs, note="3-point mean")

    flags = back["temperature_flag"].values
    assert states.has_state(flags[3, 4], "missing")
    assert not states.has_state(flags[3, 4], "not_computed")
    # (the gap's neighbours, and both ends of every profile: mode="same" pads 0)
    assert states.has_state(flags[3, [3, 5]], "not_computed").all()
    assert back.sizes["profile"] == keep.size
    assert back.attrs["data"] == "preprocessed"
    assert "3-point mean" in back.attrs["preprocessing"]
    assert "not_computed" in back.attrs["state_counts"]
    out = gw.detrend(back, "savgol", var="temperature", window=5)
    assert np.isfinite(out.temperature_perturbation.values).any()


def test_uncertainty_set_nan_where_the_value_became_nan():
    """conv2 or pair means make NaN values whose uncertainty is still finite:
    the uncertainty becomes NaN there, finite values are untouched."""
    ds, _ = orbit_profiles(n_days=1, step_minutes=10.0)
    ds["temperature_uncertainty"] = (ds.temperature.dims,
                                     np.full(ds.temperature.shape, 0.5),
                                     {"units": "K", "comment": "test"})
    ds["temperature"].attrs["ancillary_variables"] += " temperature_uncertainty"
    ds.attrs["availability"] = ds.attrs["availability"].replace(
        "temperature_uncertainty: not_provided; ", "")
    values, dims, attrs, var_attrs = to_struct(ds)
    values["temperature"] = values["temperature"].copy()
    values["temperature"][2, 3] = np.nan
    back = from_struct(values, dims, attrs, var_attrs)
    u = back["temperature_uncertainty"].values
    assert np.isnan(u[2, 3])
    assert np.isnan(u).sum() == np.isnan(back["temperature"].values).sum()
    assert (u[np.isfinite(u)] == 0.5).all()


def test_refuses_what_the_format_refuses():
    values, dims, attrs, var_attrs = to_struct(detrended())
    del values["pressure"]
    with pytest.raises(FormatError, match="pressure"):
        from_struct(values, dims, attrs, var_attrs)


def test_profile_format_only():
    values, dims, attrs, var_attrs = to_struct(detrended())
    with pytest.raises(ValueError, match="profile"):
        from_struct(values, dims, {**attrs, "format": "swath"}, var_attrs)


def test_wrong_size_refused():
    values, dims, attrs, var_attrs = to_struct(detrended())
    variables = {k: {"values": np.asarray(v).ravel(order="F"), "shape": list(v.shape),
                     "dims": dims[k]} for k, v in values.items()}
    variables["temperature"]["shape"][0] += 1
    with pytest.raises(ValueError, match="values for shape"):
        profile_from_matlab(variables, json.dumps(attrs, default=str), "{}")


# ------------------------------------------------------------- select_profiles


def test_select_by_time_range_cuts_padding_days():
    ds = detrended(n_days=3)
    day = START.astype("datetime64[D]") + np.timedelta64(1, "D")
    out = gw.select_profiles(ds, time_range=str(day))
    mean_day = out.time.values.astype("datetime64[D]")
    assert np.all(mean_day == day)
    assert 0 < out.sizes["profile"] < ds.sizes["profile"]
    assert "of" in out.attrs["profile_selection"]
    # (two dates: both whole days, as load_limb_sounders)
    next_day = str(day + np.timedelta64(1, "D"))
    two = gw.select_profiles(ds, time_range=(str(day), next_day))
    assert two.sizes["profile"] == 2 * out.sizes["profile"]
    early = gw.select_profiles(ds, time_range=(str(day), f"{day}T12:00"))
    assert early.sizes["profile"] == out.sizes["profile"] // 2 + 1  # (12:00 itself)


def test_select_by_positions_and_mask():
    ds = detrended(n_days=1)
    by_index = gw.select_profiles(ds, profiles=[5, 1, 5, 3])
    xr.testing.assert_identical(by_index.drop_attrs(),
                                ds.isel(profile=[0, 2, 4]).drop_attrs())
    mask = np.zeros(ds.sizes["profile"], dtype=bool)
    mask[[0, 2, 4]] = True
    by_mask = gw.select_profiles(ds, profiles=list(mask))
    xr.testing.assert_identical(by_mask, by_index.assign_attrs(
        profile_selection=by_mask.attrs["profile_selection"]))
    with pytest.raises(IndexError):
        gw.select_profiles(ds, profiles=[0])
    with pytest.raises(ValueError, match="one value per profile"):
        gw.select_profiles(ds, profiles=[True, False])


def test_select_recounts_states():
    ds = detrended(n_days=1)
    flags = ds["temperature_flag"].values.copy()
    flags[0, :] = states.state("missing").bit
    ds["temperature_flag"] = (ds["temperature_flag"].dims, flags,
                              ds["temperature_flag"].attrs)
    ds["temperature"].values[0, :] = np.nan
    out = gw.select_profiles(ds, profiles=list(range(2, ds.sizes["profile"] + 1)))
    assert "missing" not in out.attrs["state_counts"].split(";")[0]


# ------------------------------------------------------------- to_netcdf drop


def test_to_netcdf_drop(tmp_path):
    ds = detrended(n_days=1)
    to_netcdf(ds, tmp_path / "a.nc", drop=["temperature_background",
                                            "temperature_background_flag",
                                            "not_there"])
    back = load_netcdf(tmp_path / "a.nc")
    assert "temperature_background" not in back.variables
    assert "temperature_perturbation" in back.variables
    with pytest.raises(FormatError):
        to_netcdf(ds, tmp_path / "b.nc", drop="pressure")
    assert not (tmp_path / "b.nc").exists()
