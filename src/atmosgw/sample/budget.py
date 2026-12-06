"""
The memory budget of a sampling call (``memory_budget``, default
``DEFAULT_MEMORY_BUDGET`` = 1 GiB).

It bounds the sampler's incremental working memory (batch node arrays and
stencils, model blocks, block cache), not what the caller holds (plan, model
backing array, results, weight table, ``fixed_mask``) nor Python overhead.
Shares: block cache 1/4, one model block 1/8 (a read may briefly hold twice
that), batch working arrays 1/2; 1/8 margin. Batches (one time step, one set
of widths) start at ``work`` / per-measurement estimate and are halved down
to one measurement, then ``MemoryBudgetError``. The ``*_bytes`` estimates are
traced peak allocations per array element (constants below), rounded up.

>>> from atmosgw.sample.budget import Shares
>>> Shares(1 << 30).work
536870912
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


def too_big(what, size, share, budget):
    """The error for a quantity of ``size`` bytes above its ``share``."""
    return MemoryBudgetError(
        f"{what} needs {size:,} bytes, above its share of {share:,} bytes of "
        f"memory_budget={budget:,} bytes, even for a single measurement: raise "
        "memory_budget, or sample with a smaller blob (fewer nodes) or a "
        "smaller model block.")
