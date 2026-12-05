"""Packaging: atmosgw is one package (atmosgw.curate and atmosgw.sample)."""

import atmosgw
import atmosgw.curate
import atmosgw.sample


def test_version_is_set():
    assert atmosgw.__version__ == atmosgw.curate.__version__
    assert atmosgw.sample.__version__ == atmosgw.curate.__version__
    assert atmosgw.curate.__version__ != "0.0.0+unknown"
