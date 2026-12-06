"""docs/reference.md lists exactly the public functions and their arguments."""

import inspect
import re
from pathlib import Path

import atmosgw as gw

REFERENCE = Path(__file__).resolve().parents[1] / "docs" / "reference.md"


def _documented():
    out, name = {}, None
    for line in REFERENCE.read_text(encoding="utf-8").splitlines():
        heading = re.match(r"### `(\w+)`", line)
        if heading:
            name = heading.group(1)
            out[name] = []
            continue
        row = re.match(r"\| `(\*\*)?(\w+)` \|", line)
        if name and row:
            out[name].append(row.group(2))
    return out


def test_reference_matches_signatures():
    documented = _documented()
    public = [n for n in gw.__all__ if n != "__version__"]
    assert sorted(documented) == sorted(public)
    for name in public:
        params = [p for p in inspect.signature(getattr(gw, name)).parameters
                  if not p.startswith("_")]
        assert documented[name] == params, name
