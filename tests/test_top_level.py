"""The main functions, imported from atmosgw (the one public route)."""

import atmosgw


def test_every_public_name_is_defined_on_import():
    """MATLAB's Python interface only sees names defined when the module loads."""
    assert set(atmosgw.__all__) <= set(vars(atmosgw))


def test_no_second_route_through_the_subpackages():
    import atmosgw.curate
    import atmosgw.sample
    assert not hasattr(atmosgw.curate, "detrend")
    assert set(atmosgw.sample.__all__) == {"__version__"}
