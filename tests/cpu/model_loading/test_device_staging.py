"""The ordered read-ahead the lazy loaders stage checkpoint reads through:
- results come back in item order however the work finishes,
- the work held ahead of the consumer stays within the budget, callable budgets included,
- an item over the budget (or a zero budget under tight headroom) still runs alone,
- a raise drawing the items surfaces after every earlier result, and a raise in the work at its own item,
- closing the stream early cancels what has not started and awaits what has,
- off CUDA ``read_fn`` runs inline and its host tensors pass through untouched."""

from __future__ import annotations

import threading
import time

import pytest
import torch

from halo.model_loading.lazy_safetensors.device_staging import prefetch_ordered, stream_reads_to_device

THREADS = 4


def test_results_keep_the_item_order_however_the_work_finishes():
    def work(item: int) -> int:
        time.sleep(0.002 * (8 - item % 8))
        return item * 10

    results = list(prefetch_ordered(range(32), work, cost=lambda _: 1, budget=8, threads=THREADS))
    assert results == [(item, item * 10) for item in range(32)]


def test_the_work_held_ahead_of_the_consumer_stays_within_the_budget():
    submitted, consumed, peak = [0], [0], [0]

    def cost(_item: int) -> int:
        submitted[0] += 1
        peak[0] = max(peak[0], submitted[0] - consumed[0])
        return 1

    for _ in prefetch_ordered(range(40), lambda item: item, cost=cost, budget=lambda: 3, threads=THREADS):
        consumed[0] += 1
    assert consumed[0] == 40
    assert peak[0] == 3


@pytest.mark.parametrize("budget", [0, 10])
def test_an_item_over_the_budget_or_a_zero_budget_runs_alone(budget: int):
    held: list[int] = []
    running = [0]
    lock = threading.Lock()

    def work(item: int) -> int:
        with lock:
            running[0] += 1
            held.append(running[0])
        time.sleep(0.002)
        with lock:
            running[0] -= 1
        return item

    results = [
        item for item, _ in prefetch_ordered(range(6), work, cost=lambda _: 100, budget=budget, threads=THREADS)
    ]
    assert results == list(range(6))
    assert max(held) == 1


def test_a_raise_drawing_the_items_surfaces_after_every_earlier_result():
    def items():
        yield from range(3)
        raise ValueError("unreadable key")

    seen = []
    with pytest.raises(ValueError, match="unreadable key"):
        for item, result in prefetch_ordered(items(), lambda item: item + 1, cost=lambda _: 1, budget=8, threads=2):
            seen.append((item, result))
    assert seen == [(0, 1), (1, 2), (2, 3)]


def test_a_raise_in_the_work_surfaces_at_its_own_item_and_cancels_the_rest():
    ran: list[int] = []

    def work(item: int) -> int:
        ran.append(item)
        if item == 2:
            raise RuntimeError("bad shard")
        time.sleep(0.001)
        return item

    seen = []
    with pytest.raises(RuntimeError, match="bad shard"):
        for item, _ in prefetch_ordered(range(100), work, cost=lambda _: 1, budget=4, threads=2):
            seen.append(item)
    assert seen == [0, 1]
    assert len(ran) < 100


def test_closing_early_cancels_the_pending_and_awaits_the_running_work():
    running = [0]
    started = [0]
    lock = threading.Lock()

    def work(item: int) -> int:
        with lock:
            running[0] += 1
            started[0] += 1
        time.sleep(0.01)
        with lock:
            running[0] -= 1
        return item

    stream = prefetch_ordered(range(100), work, cost=lambda _: 1, budget=8, threads=THREADS)
    assert next(stream) == (0, 0)
    stream.close()
    assert running[0] == 0
    assert started[0] <= 1 + 8


def test_off_cuda_the_host_tensors_pass_through_untouched():
    host = {"w": torch.arange(6, dtype=torch.bfloat16).view(2, 3), "flag": torch.tensor(True)}
    [(tag, staged)] = list(stream_reads_to_device(["plan"], lambda _: host, torch.device("cpu"), cost=lambda _: 1))
    assert tag == "plan"
    assert staged is host


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
