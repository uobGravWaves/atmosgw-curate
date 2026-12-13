"""Characterisation files: reading, checking, finding and widths.

Tolerances: widths come out exactly as stored or by linear interpolation
(np.interp), so 1e-12 km (float64 rounding) is used.
"""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from atmosgw.sample.characterisation import (
    find_characterisation,
    read_characterisation,
    widths_at,
)

DATA = Path(__file__).parent / "data"
TOL = 1e-12  # km, float64 rounding of an interpolation


def test_read_scalars_and_sha256():
    char = read_characterisation(DATA / "test-scalar.toml")
    assert char["id"] == "TESTSCALAR-temperature-gaussian/1"
    assert char["widths_fwhm_km"]["along"] == 150.0
    assert char["line_of_sight"]["variable"] == "ViewDirectionAtNominalAltitude"
    expected = hashlib.sha256((DATA / "test-scalar.toml").read_bytes()).hexdigest()
    assert char["sha256"] == expected
    along, across, vertical = widths_at(char, np.array([[20.0, 40.0], [np.nan, 60.0]]))
    assert along.shape == across.shape == vertical.shape == (2, 2)
    assert np.all(along == 150.0) and np.all(across == 20.0) and np.all(vertical == 1.0)


def test_table_interpolated_with_end_values_held():
    char = read_characterisation(DATA / "test-table.toml")
    _, _, vertical = widths_at(char, np.array([10.0, 20.0, 30.0, 50.0, 60.0, 80.0]))
    # linear between rows (2, 4, 8 km at 20, 40, 60 km), ends held
    np.testing.assert_allclose(vertical, [2.0, 2.0, 3.0, 6.0, 8.0, 8.0],
                               rtol=0, atol=TOL)
    along, across, _ = widths_at(char, 33.0)
    assert float(along) == 300.0 and float(across) == 100.0


def test_find_by_name_id_and_folder():
    by_stem = find_characterisation("test-table", folder=DATA)
    assert by_stem == DATA / "test-table.toml"
    # an id is matched by the id inside the files
    assert find_characterisation("TESTTRACK-temperature-gaussian/1",
                                 folder=DATA) == DATA / "test-track.toml"
    assert find_characterisation(str(DATA / "test-scalar.toml")).name == \
        "test-scalar.toml"
    with pytest.raises(FileNotFoundError):
        find_characterisation("no-such-instrument", folder=DATA)


def test_mapping_accepted_and_checked():
    char = read_characterisation(DATA / "test-track.toml")
    again = read_characterisation(dict(char))
    assert again["id"] == char["id"]
    assert widths_at(again, 30.0)[0] == 200.0


@pytest.mark.parametrize("old, new, message", [
    ('id = "TESTSCALAR-temperature-gaussian/1"', 'id = "no-version"', "not '<name>/"),
    ('id = "TESTSCALAR-temperature-gaussian/1"', 'id = "bad id/1"', "not '<name>/"),
    ('kernel = "gaussian"', 'kernel = "boxcar"', "kernel"),
    ("along = 150.0\n", "", "has no 'along'"),
    ("vertical = 1.0", "vertical = -1.0", "positive"),
    ('rule = "file_variable"', 'rule = "magic"', "rule"),
    ('variable = "ViewDirectionAtNominalAltitude"\n', "", "needs 'variable'"),
    ('line_of_sight = "test value"', "", "no 'line_of_sight'"),
])
def test_bad_files_are_refused(tmp_path, old, new, message):
    text = (DATA / "test-scalar.toml").read_text().replace(old, new)
    assert text != (DATA / "test-scalar.toml").read_text()
    path = tmp_path / "bad.toml"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        read_characterisation(path)


def test_bad_table_and_missing_table(tmp_path):
    text = (DATA / "test-table.toml").read_text()
    path = tmp_path / "bad.toml"
    path.write_text(text.replace("[20.0, 40.0, 60.0]", "[60.0, 40.0, 20.0]"))
    with pytest.raises(ValueError, match="ascending"):
        read_characterisation(path)
    path.write_text(text.replace("[2.0, 4.0, 8.0]", "[2.0, 4.0]"))
    with pytest.raises(ValueError, match="equal-length"):
        read_characterisation(path)
    path.write_text(text.split("[widths_fwhm_km]")[0])
    with pytest.raises(ValueError, match="widths_fwhm_km"):
        read_characterisation(path)


def test_track_offset_needs_offset(tmp_path):
    text = (DATA / "test-track.toml").read_text().replace(
        "offset_degrees = 90.0\n", "")
    path = tmp_path / "bad.toml"
    path.write_text(text)
    with pytest.raises(ValueError, match="offset_degrees"):
        read_characterisation(path)


@pytest.mark.parametrize("name", ["hirdls", "saber", "mls", "gnss", "mipas"])
def test_shipped_instrument_files_parse_and_give_finite_widths(name):
    path = Path(__file__).parents[2] / "characterisations" / f"{name}.toml"
    char = read_characterisation(path)
    assert char["id"].startswith(char["instrument"] + "-")
    # the same file is found by its stem in the repository folder
    assert find_characterisation(name, folder=path.parent) == path
    altitude = np.linspace(0.0, 110.0, 221)
    for widths in widths_at(char, altitude):
        assert widths.shape == altitude.shape
        assert np.isfinite(widths).all() and (widths > 0).all()


@pytest.mark.parametrize("old, new", [
    ("along = 150.0", "along = nan"), ("across = 20.0", "across = inf"),
    ("vertical = 1.0", "vertical = -inf"), ("vertical = 1.0", "vertical = 0.0"),
])
def test_scalar_widths_must_be_finite_and_positive(tmp_path, old, new):
    path = tmp_path / "bad.toml"
    path.write_text((DATA / "test-scalar.toml").read_text().replace(old, new))
    with pytest.raises(ValueError, match="widths_fwhm_km"):
        read_characterisation(path)


@pytest.mark.parametrize("old, new", [
    ("[2.0, 4.0, 8.0]", "[2.0, nan, 8.0]"), ("[2.0, 4.0, 8.0]", "[2.0, inf, 8.0]"),
    ("[20.0, 40.0, 60.0]", "[20.0, nan, 60.0]"),
    ("[20.0, 40.0, 60.0]", "[20.0, 40.0, inf]"),
    ("[20.0, 40.0, 60.0]", "[20.0, 40.0, 40.0]"),
])
def test_table_widths_must_be_finite_and_altitudes_strictly_ascending(tmp_path, old,
                                                                      new):
    path = tmp_path / "bad.toml"
    path.write_text((DATA / "test-table.toml").read_text().replace(old, new))
    with pytest.raises(ValueError, match="width table"):
        read_characterisation(path)


def test_lookup_ignores_case_and_checks_a_full_id(tmp_path):
    repo = Path(__file__).parents[2] / "characterisations"
    assert find_characterisation("HIRDLS", folder=repo).name == "hirdls.toml"
    assert find_characterisation("Hirdls.TOML", folder=repo).name == "hirdls.toml"
    # a full id is found by the id inside the file whatever the file is called
    assert find_characterisation("HIRDLS-TEMPERATURE-gaussian/3",
                                 folder=repo).name == "hirdls.toml"
    # a file whose name matches but whose id does not is an error naming both
    text = (DATA / "test-scalar.toml").read_text()
    (tmp_path / "mine.toml").write_text(text)  # id TESTSCALAR-temperature-gaussian/1
    with pytest.raises(ValueError) as error:
        find_characterisation("mine/2", folder=tmp_path)
    assert "TESTSCALAR-temperature-gaussian/1" in str(error.value)
    assert "mine/2" in str(error.value)
    # an id that exists nowhere is a FileNotFoundError, not a wrong file
    with pytest.raises(FileNotFoundError):
        find_characterisation("TESTSCALAR-temperature-gaussian/9", folder=tmp_path)
    # the right id, whatever the file name, is accepted
    assert find_characterisation("TESTSCALAR-temperature-gaussian/1",
                                 folder=tmp_path).name == "mine.toml"
