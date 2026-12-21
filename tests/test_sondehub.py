"""SondeHub: fetch_sondehub with a stand-in for the sondehub package (no network),
the per-frame de-duplication, and the "SondeHub" trajectory reader.

Synthetic frames in the archive's layout (field names as in the SondeHub
telemetry format). Tolerances: converted values to 1e-9; times to 1 ms.
"""

import os
import sys
import types

import numpy as np
import pytest

import atmosgw as gw
from atmosgw.curate.obs import _traj_sondehub as sh

LAUNCH = "2026-12-20T11:00:00.000Z"


def frames(serial="S1", site="03808", n=40, start_min=0, copies=2, ground=3):
    """A flight of n 1 s frames: `ground` frames on the ground, then rising at
    5 m/s to the top at frame n - 6, then falling; each frame `copies` times, the
    first copy without temperature (as some decoders send)."""
    out = []
    for k in range(n):
        top = n - 6
        rising = ground <= k <= top
        alt = 100.0 + 5 * max(0, min(k, top) - ground) - 20 * max(0, k - top)
        base = {"serial": serial, "frame": 1000 + k, "type": "RS41",
                "subtype": "RS41-SG", "manufacturer": "Vaisala",
                "launch_site": site,
                "datetime": f"2026-12-20T11:{start_min:02d}:{k:02d}.000Z",
                "lat": 50.0 + 0.001 * k, "lon": -5.0 + 0.002 * k, "alt": alt,
                "vel_h": 10.0, "heading": 90.0,
                "vel_v": 5.0 if rising and k > ground else 0.0 if k <= ground
                else -20.0,
                "sats": 9, "humidity": 50.0}
        for c in range(copies):
            frame = dict(base, uploader_callsign=f"R{c}")
            if c > 0:
                frame["temp"] = 10.0 - 0.0065 * alt
            out.append(frame)
    return out


@pytest.fixture
def fake_sondehub(monkeypatch):
    """A stand-in sondehub module serving two flights on 2026-12-20."""
    flights = {"S1": frames("S1", "03808"), "S2": frames("S2", "10393")}
    calls = []

    def download(serial=None, datetime_prefix=None):
        calls.append((serial, datetime_prefix))
        if serial:
            return flights[serial]
        if datetime_prefix == "2026/12/20/":
            # summaries: first, highest and last frame of each flight; the
            # launch site often only on a later one
            first = {k: v for k, v in flights["S1"][0].items() if k != "launch_site"}
            return [first, flights["S1"][-12], flights["S1"][-1],
                    *(flights["S2"][k] for k in (0, -12, -1))]
        return []

    module = types.SimpleNamespace(download=download, __version__="0.3.3")
    monkeypatch.setitem(sys.modules, "sondehub", module)
    return calls


def test_deduplicate_keeps_most_complete_copy():
    flight = sh.deduplicate(frames(n=20, copies=3))
    assert flight["time"].size == 20
    assert np.all(np.diff(flight["time"]) > 0)
    assert np.all(np.isfinite(flight["temp"]))
    assert np.all(flight["n_copies"] == 3)
    assert np.all(np.isnan(flight["pressure"]))
    assert flight["launch_site"] == "03808" and flight["serial"] == "S1"
    assert flight["ref_position"] == "not stated"
    assert sh.deduplicate(frames(n=5)) is None


def test_fetch_and_load(tmp_path, fake_sondehub):
    written = gw.fetch_sondehub("2026-12-20", stations=3808, file_path=tmp_path)
    assert [os.path.basename(p) for p in written] == ["20261220_S1.nc"]
    assert (tmp_path / "2026" / "20261220_S1.nc").exists()
    # already there: not fetched again
    n_calls = len(fake_sondehub)
    assert gw.fetch_sondehub("2026-12-20", stations=3808, file_path=tmp_path) == []
    # (only the listings of the day and the day before)
    assert all(serial is None for serial, _ in fake_sondehub[n_calls:])

    ds = gw.load_trajectories("2026-12-20", "SondeHub", file_path=tmp_path,
                              additional_vars=["n_copies", "GPS_HEIGHT"])
    assert ds.sizes["flight"] == 1
    n = 40
    top, ground = n - 6, 3
    # ground frames before the first rising frame and the descent dropped
    count = int(np.isfinite(ds.altitude[0]).sum())
    assert count == top - (ground + 1) + 1
    gps = ds.GPS_HEIGHT[0, :count].values
    assert gps[0] == pytest.approx(100.0 + 5 * 1)
    assert gps[-1] == pytest.approx(100.0 + 5 * (top - ground))
    r0 = 6356.766
    np.testing.assert_allclose(ds.altitude[0, :count], r0 * (gps / 1e3)
                               / (r0 + gps / 1e3), atol=1e-9)
    np.testing.assert_allclose(ds.temperature[0, :count],
                               10.0 - 0.0065 * gps + 273.15, atol=1e-9)
    # heading 90 degrees (travelling east) at 10 m/s
    np.testing.assert_allclose(ds.eastward_wind[0, :count], 10.0, atol=1e-9)
    np.testing.assert_allclose(ds.northward_wind[0, :count], 0.0, atol=1e-9)
    assert np.all(np.isnan(ds.pressure[0, :count]))
    assert str(ds.platform_id[0].values) == "03808"
    assert str(ds.platform_type[0].values) == "RS41-SG S1"
    assert str(ds.start_time[0].values)[:19] == "2026-12-20T11:00:04"

    # station filter in the reader; nothing found -> files_not_found hint
    with pytest.warns(UserWarning):
        none = gw.load_trajectories("2026-12-20", "SondeHub", file_path=tmp_path,
                                    stations="10393")
    assert none.sizes["flight"] == 0
    assert "fetch_sondehub" in none.attrs["files_not_found"]


def test_fetch_region(tmp_path, fake_sondehub):
    assert gw.fetch_sondehub("2026-12-20", lat_range=(0, 10),
                             file_path=tmp_path) == []
    assert len(gw.fetch_sondehub("2026-12-20", file_path=tmp_path)) == 2


def test_fetch_needs_package(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "sondehub", None)
    with pytest.raises(ImportError, match="sondehub"):
        gw.fetch_sondehub("2026-12-20", file_path=tmp_path)


def test_reused_serial_keeps_the_flight_asked_for():
    old = [dict(f, datetime=f["datetime"].replace("2026-12-20", "2026-07-01"))
           for f in frames(n=30)]
    new = frames(n=20)
    flight = sh.deduplicate(old + new, near=sh._datenum(LAUNCH))
    assert flight["time"].size == 20
    assert flight["time"][0] == pytest.approx(sh._datenum(LAUNCH), abs=1e-8)
    assert sh.deduplicate(old + new)["time"].size == 20  # default: the last


def test_not_in_allsondes():
    from atmosgw.curate.obs import _traj_all_sondes
    assert "SondeHub" not in _traj_all_sondes.SETS
