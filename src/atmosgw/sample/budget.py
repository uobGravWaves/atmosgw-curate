"""
The memory budget: how much working memory a sampling call may use.

Inputs and outputs
------------------
``DEFAULT_MEMORY_BUDGET`` (1 GiB, in bytes) is the default ``memory_budget`` of
``sample_direct``, ``sample_factored``, ``build_weights``, ``apply_weights`` and
``sample_model``. ``MemoryBudgetError`` (a ``RuntimeError``) is raised when
one measurement cannot be handled within the budget; the message names the
budget, the quantity that exceeded its share and its size. ``Shares(budget)``
gives the three shares below; ``direct_bytes``, ``factored_bytes``,
``slant_bytes``, ``column_bytes`` and ``apply_bytes`` estimate the working
memory of a batch.

Science
-------
No science. Accounting: ``memory_budget`` bounds the sampler's INCREMENTAL
working memory, the arrays it holds at once while sampling: the node arrays and
stencils of a batch of measurements, the model blocks it reads and the block
cache. It does not count what the caller already holds (the plan, the model's
own backing array, the results, a weight table being built or applied, a
``fixed_mask``) nor Python and library overhead (a few tens of MB).

The budget is divided into three shares: the block cache (``cache``, 1/4), one
model block (``block``, 1/8; reading a block transiently holds the stored hull
as well, so a read can use twice that) and the batch's working arrays
(``work``, 1/2); 1/8 is left unassigned as a margin. A batch is a run of
consecutive measurements of one model time step and one set of blob widths. Its
size starts from ``work`` divided by the estimated bytes of one measurement and
is halved, recursively, down to a single measurement, whenever the estimate of
the actual batch exceeds ``work`` or the model block its stencils touch exceeds
``block``. A single measurement that does not fit raises
``MemoryBudgetError``. ``batch_points`` (optional) replaces the starting size
by the number of nodes (direct) or stencil entries (factored) it allows; the
shares still apply.

The estimates are bytes per element of the arrays held at once, measured as the
peak traced allocation (``tests/sample/test_lazy.py::test_estimates_cover_the_traced_
peak``) and rounded up; nh = nx ny horizontal nodes, nz vertical nodes, m
measurements, u the number of distinct (measurement, column) pairs of a batch
on a column-dependent field:

========================  ===================================================
direct (fixed levels)     m (H_BYTES nh + N_BYTES nh nz + Z_BYTES nz)
direct (column-dependent) the same, plus U_BYTES u nz
factored (fixed levels)   m (S_BYTES nh + Z_FACTORED_BYTES nz)
factored (column-dep.)    m S_BYTES nh + U_BYTES u nz
table apply, per pair     P_BYTES per (horizontal, vertical) entry pair
node level (fixed mask)   NODE_LEVEL_BYTES nh nz per row decided node by node
slanted (nadir plans)     m SLANT_BYTES nh nz (every node placed and
                          interpolated on its own)
slant column (nadir)      f SLANT_BYTES nh nz + m Z_COLUMN_BYTES nz, for f
                          columns (footprints) of nz nodes serving m
                          measurements
========================  ===================================================

The entry-pair sums of the factored method and the table build use what is
left of ``work`` after the batch's own estimate (at least one row, which must
fit); a factored measurement that falls back to the direct method is redone in
runs sized by the direct estimate.

Origin
------
New code.

Validation
----------
``tests/sample/test_lazy.py``.

Status
------
New and preliminary. AI-written (Claude); not yet reviewed line by line.

Usage
-----
>>> from atmosgw.sample.budget import Shares
>>> Shares(1 << 30).work
536870912

Change log
----------
2026/12/02 [Claude] first version
2026/12/02 [Claude] NODE_LEVEL_BYTES for rows decided node by node
2026/12/04 [Claude] SLANT_BYTES for the slanted blobs of nadir plans
2026/12/04 [Claude] column_bytes for the slant-column method
"""

DEFAULT_MEMORY_BUDGET = 1 << 30

H_BYTES = 250  # per horizontal node: placement, stencil and temporaries
N_BYTES = 56  # per (horizontal, vertical) node: values, flags, sums
Z_BYTES = 200  # per vertical node
U_BYTES = 120  # per (pair, vertical node) on a column-dependent field
S_BYTES = 300  # per horizontal node of the factored method (stencils, CSR)
P_BYTES = 200  # per entry pair in the table apply
Z_FACTORED_BYTES = 400  # per vertical node of the factored method
NODE_LEVEL_BYTES = 150  # per node of a row decided node by node (fixed mask)
C_BYTES = 120  # per stored cell of an exception or centre row in the table apply
SLANT_BYTES = 400  # per node of a slanted blob (placement, point stencil, values)
Z_COLUMN_BYTES = 64  # per (measurement, column node): weights, gathered column sums


class MemoryBudgetError(RuntimeError):
    """A measurement does not fit in ``memory_budget``."""


class Shares:
    """The shares of a budget in bytes: ``cache``, ``block``, ``work``."""

    def __init__(self, budget):
        budget = int(budget)
        if budget <= 0:
            raise ValueError(f"memory_budget must be positive, not {budget}.")
        self.budget = budget
        self.cache, self.block, self.work = budget // 4, budget // 8, budget // 2


def direct_bytes(m, nh, nz, pairs=0):
    """Estimated working bytes of a direct-method batch of m measurements."""
    return int(m * (H_BYTES * nh + N_BYTES * nh * nz + Z_BYTES * nz)
               + U_BYTES * pairs * nz)


def factored_bytes(m, nh, nz, pairs=0, column=False):
    """Estimated working bytes of a factored-method batch."""
    if column:
        return int(m * S_BYTES * nh + U_BYTES * pairs * nz)
    return int(m * (S_BYTES * nh + Z_FACTORED_BYTES * nz))


def slant_bytes(m, nh, nz):
    """Estimated working bytes of a batch of slanted blobs (nadir plans)."""
    return int(m * SLANT_BYTES * nh * nz)


def column_bytes(f, nh, nz, m):
    """Estimated working bytes of a batch of f slant columns (nadir plans)
    serving m measurements."""
    return int(f * SLANT_BYTES * nh * nz + m * Z_COLUMN_BYTES * nz)


def apply_bytes(pairs):
    """Estimated working bytes of applying separable rows with ``pairs``
    entry pairs at once."""
    return int(P_BYTES * pairs)


def too_big(what, size, share, budget):
    """The error for a quantity of ``size`` bytes above its ``share``."""
    return MemoryBudgetError(
        f"{what} needs {size:,} bytes, above its share of {share:,} bytes of "
        f"memory_budget={budget:,} bytes, even for a single measurement: raise "
        "memory_budget, or sample with a smaller blob (fewer nodes) or a "
        "smaller model block.")
