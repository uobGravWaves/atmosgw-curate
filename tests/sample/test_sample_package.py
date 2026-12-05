"""Package layout: atmosgw.sample lives in the atmosgw package with atmosgw.curate."""

import atmosgw.sample


def test_version_is_a_string():
    assert isinstance(atmosgw.sample.__version__, str) and atmosgw.sample.__version__
