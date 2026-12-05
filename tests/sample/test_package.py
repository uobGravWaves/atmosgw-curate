"""Package layout: atmosgw is a PEP 420 namespace shared with atmosgw-curate."""

from pathlib import Path

import atmosgw.curate

import atmosgw.sample


def test_no_atmosgw_init_file():
    src = Path(atmosgw.sample.__file__).resolve().parents[1]
    assert src.name == "atmosgw"
    assert not (src / "__init__.py").exists()


def test_namespace_is_shared_with_curate():
    import atmosgw

    assert not hasattr(atmosgw, "__file__") or atmosgw.__file__ is None
    assert len(list(atmosgw.__path__)) >= 1
    assert atmosgw.curate.__name__ == "atmosgw.curate"


def test_version_is_a_string():
    assert isinstance(atmosgw.sample.__version__, str) and atmosgw.sample.__version__
