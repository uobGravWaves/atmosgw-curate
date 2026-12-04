"""Known-answer tests: the IASI file search chain (synthetic folder trees).

A temporary folder tree (pytest tmp_path), with the whole-tree walk watched
(run only for a requested day without a file, not a padding day). The gap
filling and centred dx_cross axis tests that were here moved to
tests/test_grid_nadir.py with the gridding (2026-12-04).

Tolerances: exact (file lists).
"""

import pytest
from test_nadir_iasi import DAY_SECONDS, write_orbit

from atmosgw.curate import readers
from atmosgw.curate.matlab_time import datenum
from atmosgw.curate.obs import load_nadir_sounders
from atmosgw.curate.obs._nadir_iasi import list_files


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


DAY = datenum(2007, 11, 7)  # (day 311)


@pytest.fixture
def watched(monkeypatch):
    """Counts calls of readers.list_tree (the whole-tree walk)."""
    calls = []
    real = readers.list_tree

    def spy(root):
        calls.append(root)
        return real(root)

    monkeypatch.setattr(readers, "list_tree", spy)
    return calls


def names(out):
    return [str(p) for _, p, _ in out]


def test_search_chain_finds_every_layout_without_the_whole_walk(tmp_path, watched):
    usual = touch(tmp_path / "2007" / "311" / "iasi_20071107000000.nc")
    flat = touch(tmp_path / "flat" / "iasi_20071107010000.nc")
    nested = touch(tmp_path / "copy" / "2007" / "311" / "iasi_20071107020000.nc")
    touch(tmp_path / "2007" / "312" / "iasi_20071107030000.nc")  # (misfiled)
    touch(tmp_path / "2007" / "311" / "iasi_20071106230000.nc")  # (misfiled)
    copy = touch(tmp_path / "flat" / "iasi_20071107000000.nc")
    out = list_files(tmp_path, DAY, DAY, {})
    assert names(out) == [str(usual), str(flat), str(nested)]
    assert out[0][2] == [str(usual), str(copy)]
    assert watched == []


def test_search_chain_file_below_a_day_folder_only_as_backup(tmp_path, watched):
    touch(tmp_path / "2007" / "311" / "iasi_20071107000000.nc")
    deep = touch(tmp_path / "2007" / "311" / "sub" / "iasi_20071107050000.nc")
    out = list_files(tmp_path, DAY, DAY, {})
    assert str(deep) not in names(out) and watched == []  # (the accepted difference)
    # a day with no other file: found by the whole walk
    lone = touch(tmp_path / "2007" / "312" / "sub" / "iasi_20071108050000.nc")
    out = list_files(tmp_path, DAY, DAY + 1, {})
    assert str(lone) in names(out) and str(deep) in names(out)
    assert len(watched) == 1


def test_search_backup_only_for_a_requested_day(tmp_path, watched):
    # as the loader calls it: the requested day, padded by a day each side
    usual = touch(tmp_path / "2007" / "311" / "iasi_20071107000000.nc")
    deep = touch(tmp_path / "2007" / "311" / "sub" / "iasi_20071107120000.nc")
    out = list_files(tmp_path, DAY - 1, DAY + 1, {}, (DAY, DAY))
    assert names(out) == [str(usual)] and watched == []  # (padding days absent)
    # padding days present or not: the same files
    touch(tmp_path / "2007" / "310" / "iasi_20071106000000.nc")
    touch(tmp_path / "2007" / "312" / "iasi_20071108000000.nc")
    out = list_files(tmp_path, DAY - 1, DAY + 1, {}, (DAY, DAY))
    assert str(usual) in names(out) and str(deep) not in names(out) and watched == []
    # the requested day with no file of its own: the whole walk
    usual.unlink()
    out = list_files(tmp_path, DAY - 1, DAY + 1, {}, (DAY, DAY))
    assert str(deep) in names(out) and len(watched) == 1


def test_loader_passes_the_requested_days(tmp_path, watched):
    write_orbit(tmp_path, DAY_SECONDS, 90)  # (no file the day before or after)
    load_nadir_sounders(None, "IASI", granules=[("2007-11-07", 1)], file_path=tmp_path,
                        screen="none")
    load_nadir_sounders(["2007-11-07T00:00", "2007-11-07T00:06"], "IASI",
                        file_path=tmp_path, screen="none")
    assert watched == []
