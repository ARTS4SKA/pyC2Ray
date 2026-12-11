import math
from collections.abc import Callable

import pytest

from pyc2ray.domain.cost_model import _HEURISTIC, ASORACostModel
from pyc2ray.load_extensions import libasora


@pytest.mark.skipif(libasora is None, reason="ASORA library not loaded")
def test_num_column_density_banks_defaults_to_asora() -> None:
    from pyc2ray.asora_core import num_column_density_banks

    cost_model = ASORACostModel(
        available_memory=10,
        max_resident_blocks=1,
        is_periodic_mode_active=True,
    )
    assert cost_model.num_column_density_banks == num_column_density_banks()


NUM_BANKS = 4
R = 2.0
N_CELLS_PER_SIDE = 8
BANK_SIZE = int(_HEURISTIC * R**2)
SPHERE = 4 / 3 * math.pi * R**3

N_SRC = 10
MAX_RESIDENT_BLOCKS = 4

ModelFactory = Callable[..., ASORACostModel]


@pytest.fixture
def make_model() -> ModelFactory:
    def _make(
        available_memory: int,
        budget: float = 1.0,
        max_resident_blocks: int = MAX_RESIDENT_BLOCKS,
    ) -> ASORACostModel:
        return ASORACostModel(
            available_memory=available_memory,
            max_resident_blocks=max_resident_blocks,
            is_periodic_mode_active=True,
            budget=budget,
        )

    return _make


@pytest.fixture
def footprints(make_model: ModelFactory) -> tuple[int, int]:
    """Bytes of the local fields and sources, and of one column density ring buffer."""
    baseline = 8 * 3 * N_CELLS_PER_SIDE**3 + 20 * N_SRC
    return baseline, 8 * NUM_BANKS * BANK_SIZE


def test_group_at_full_concurrency(
    make_model: ModelFactory, footprints: tuple[int, int]
) -> None:
    """With enough memory, every resident block gets a source and a buffer."""
    baseline, buffer = footprints
    full_concurrency = baseline + MAX_RESIDENT_BLOCKS * buffer
    model = make_model(10 * full_concurrency)

    mem_cost, comp_cost = model.compute_group_costs(R, N_CELLS_PER_SIDE, N_SRC)

    assert mem_cost == full_concurrency
    assert comp_cost == math.ceil(SPHERE * N_SRC / MAX_RESIDENT_BLOCKS)


def test_group_below_full_concurrency_uses_the_blocks_that_fit(
    make_model: ModelFactory, footprints: tuple[int, int]
) -> None:
    """When only part of the resident blocks get a buffer, the group runs with those."""
    baseline, buffer = footprints
    model = make_model(baseline + 2 * buffer)

    mem_cost, comp_cost = model.compute_group_costs(R, N_CELLS_PER_SIDE, N_SRC)

    assert mem_cost == baseline + 2 * buffer
    assert mem_cost <= model.max_memory_cost_per_group
    assert comp_cost == math.ceil(SPHERE * N_SRC / 2)


def test_budget_limits_the_memory_cost(
    make_model: ModelFactory, footprints: tuple[int, int]
) -> None:
    """Only a fraction of the available memory is used for the group."""
    baseline, buffer = footprints
    available = baseline + MAX_RESIDENT_BLOCKS * buffer
    model = make_model(available, budget=0.9)
    fitting_blocks = math.floor((0.9 * available - baseline) / buffer)

    mem_cost, _ = model.compute_group_costs(R, N_CELLS_PER_SIDE, N_SRC)

    # All the buffers fit in the available memory, but not in the budget.
    assert fitting_blocks < MAX_RESIDENT_BLOCKS
    assert mem_cost == baseline + fitting_blocks * buffer
    assert mem_cost <= 0.9 * available


def test_nrsc_limits_the_memory_cost(
    make_model: ModelFactory, footprints: tuple[int, int]
) -> None:
    """Only a fraction of the available memory is used for the group."""
    baseline, buffer = footprints
    available = baseline + 10 * N_SRC * buffer
    model = make_model(available, max_resident_blocks=10 * N_SRC)

    mem_cost, _ = model.compute_group_costs(R, N_CELLS_PER_SIDE, N_SRC)

    # There are a few sources and they can all be done in parallel.
    assert mem_cost == baseline + N_SRC * buffer


def test_group_that_does_not_fit_is_rejected_without_raising(
    make_model: ModelFactory, footprints: tuple[int, int]
) -> None:
    """A group without room for a single buffer is reported, not raised.

    The grouping evaluates trial merges, so a merge that does not fit has to come back
    with a memory cost above the cap for the grouping to reject it.
    """
    baseline, buffer = footprints
    model = make_model(baseline + buffer - 1)

    mem_cost, _ = model.compute_group_costs(R, N_CELLS_PER_SIDE, N_SRC)

    assert mem_cost > model.max_memory_cost_per_group
