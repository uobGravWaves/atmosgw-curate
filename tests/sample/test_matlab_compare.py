"""The helpers of ``matlab_compare`` that guard long comparisons, and the hygiene of
the comparison script ``validation/compare_default_with_matlab.py`` (which is not
run here: it needs a large reference file).

``limit_memory`` changes the address-space limit of the process, so its cases run
in a child process (one at a time; each takes well under a second).
"""

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).parent
SCRIPT = TESTS.parents[1] / "validation" / "compare_default_with_matlab.py"
GB = 1024 ** 3


def _run(code):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [str(TESTS.parents[1] / "src"), str(TESTS), os.environ.get("PYTHONPATH", "")])}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=str(TESTS), env=env)
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout.split()


needs_limits = pytest.mark.skipif(sys.platform.startswith("win"),
                                  reason="no address-space limit on Windows")


@needs_limits
def test_limit_memory_never_raises_an_existing_limit():
    # a soft limit of 3 GB stays 3 GB when 8 GB is asked for; no limit becomes the cap;
    # and restore_memory puts the previous limits back
    code = f"""
import resource, matlab_compare as mc
limit = resource.RLIMIT_AS
hard = resource.getrlimit(limit)[1]
resource.setrlimit(limit, (3 * {GB}, hard))
previous = mc.limit_memory(8.0)
print(resource.getrlimit(limit)[0] // {GB}, previous[0] // {GB})
mc.restore_memory(previous)
print(resource.getrlimit(limit)[0] // {GB})
resource.setrlimit(limit, (resource.RLIM_INFINITY, hard))
previous = mc.limit_memory(8.0)
print(resource.getrlimit(limit)[0] // {GB}, previous[0] == resource.RLIM_INFINITY)
mc.restore_memory(previous)
print(resource.getrlimit(limit)[0] == resource.RLIM_INFINITY)
"""
    capped, previous, restored, cap, was_infinite, back = _run(code)
    assert (capped, previous, restored) == ("3", "3", "3")  # not raised to 8
    assert (cap, was_infinite, back) == ("8", "True", "True")


@needs_limits
def test_limit_memory_lowers_a_larger_limit():
    code = f"""
import resource, matlab_compare as mc
limit = resource.RLIMIT_AS
hard = resource.getrlimit(limit)[1]
if hard != resource.RLIM_INFINITY and hard < 20 * {GB}:
    print("skip")
else:
    resource.setrlimit(limit, (20 * {GB}, hard))
    mc.limit_memory(8.0)
    print(resource.getrlimit(limit)[0] // {GB})
"""
    result = _run(code)
    if result == ["skip"]:
        pytest.skip("the hard limit is below 20 GB")
    assert result == ["8"]


def test_comparison_script_is_clean():
    text = SCRIPT.read_text()
    ast.parse(text)
    for fragment in ("/u/", "/home/", "/tmp", "C:\\", "Dropbox", "scratchpad"):
        assert fragment not in text, f"{fragment!r} in the comparison script"
    # it caps threads and address space before NumPy is imported
    assert text.index("OMP_NUM_THREADS") < text.index("import numpy")
    assert text.index("RLIMIT_AS") < text.index("import numpy")
    assert '] = "4"' in text and "8 * 1024 ** 3" in text
    # the height measure is a keyword, not a monkey patch
    assert "vertical_measure" in text and "ml.blob =" not in text
