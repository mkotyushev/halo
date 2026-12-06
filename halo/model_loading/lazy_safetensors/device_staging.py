"""Host-to-CUDA staging of checkpoint reads: worker threads read safetensors slices into reusable pinned chunks and copy
them asynchronously onto per-worker CUDA copy streams (casting >=2-byte floats chunk by chunk when requested), handing
each tensor back to the caller's stream in plan order."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from typing import TypeVar

import torch

# Threads per rank faulting mmap pages in and feeding the copy engine.
STAGING_THREADS = 4
# Maximum unconsumed device bytes queued ahead of the consumer; throttled down automatically when VRAM is tight.
STAGING_WINDOW_BYTES = 1024 * 2**20
# Below this free-memory margin on the target GPU, disable multi-tensor lookahead so tight loads never OOM.
_LOW_HEADROOM_BYTES = 2 * 2**30
# One reusable pinned/device chunk; each staging thread alternates two.
_PINNED_CHUNK_BYTES = 16 * 2**20

_Item = TypeVar("_Item")
_Result = TypeVar("_Result")


def prefetch_ordered(
    items: Iterable[_Item],
    work: Callable[[_Item], _Result],
    *,
    cost: Callable[[_Item], int],
    budget: int | Callable[[], int],
    threads: int,
    initializer: Callable[[], object] | None = None,
) -> Iterator[tuple[_Item, _Result]]:
    """Yield ``(item, work(item))`` in ``items`` order while ``work`` runs ahead on ``threads`` workers, submitting while
    the unconsumed ``cost`` is under ``budget``. A raise drawing ``items`` surfaces after every earlier result, as a
    sequential loop would order it; on exit the pending work is cancelled and the running work awaited."""
    source = iter(items)
    pending: deque[tuple[_Item, Future[_Result], int]] = deque()
    held = 0
    exhausted = False
    failure: Exception | None = None
    fixed_budget = budget if isinstance(budget, int) else None
    with ThreadPoolExecutor(max_workers=threads, initializer=initializer) as pool:
        try:
            while True:
                limit = fixed_budget if fixed_budget is not None else budget()
                while not exhausted and failure is None and (not pending or held < limit):
                    try:
                        item = next(source)
                    except StopIteration:
                        exhausted = True
                        break
                    except Exception as error:  # surfaced in order, after the results drawn before it
                        failure = error
                        break
                    size = cost(item)
                    pending.append((item, pool.submit(work, item), size))
                    held += size
                if not pending:
                    break
                item, future, size = pending.popleft()
                held -= size
                yield item, future.result()
        finally:
            for _, future, _ in pending:
                future.cancel()
    if failure is not None:
        raise failure


class _PinnedCopier:
    """One staging thread's dedicated CUDA copy stream and double-buffered pinned/device chunks."""

    def __init__(self, device: torch.device, start_event: torch.cuda.Event):
        self.stream = torch.cuda.Stream(device=device)
        self.stream.wait_event(start_event)
        self._host_chunks = [torch.empty(_PINNED_CHUNK_BYTES, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        self._dev_chunks: list[torch.Tensor] | None = None
        self._copied = [torch.cuda.Event() for _ in range(2)]
        self._turn = 0

    def copy(self, host: torch.Tensor, target_dtype: torch.dtype | None = None) -> torch.Tensor:
        """Copy ``host`` onto ``self.stream``'s device, casting >=2-byte floats to ``target_dtype`` chunk by chunk so
        full-size intermediate dtype copies never coexist on the GPU."""
        cast = (
            target_dtype is not None
            and target_dtype != host.dtype
            and host.is_floating_point()
            and host.element_size() > 1
        )
        out_dtype = target_dtype if cast else host.dtype
        with torch.cuda.stream(self.stream):
            out = torch.empty(host.shape, dtype=out_dtype, device=self.stream.device)
            if host.numel() == 0:
                return out
            if not cast:
                source = host.contiguous().reshape(-1).view(torch.uint8)
                target = out.view(-1).view(torch.uint8)
                for start in range(0, source.numel(), _PINNED_CHUNK_BYTES):
                    piece = source[start : start + _PINNED_CHUNK_BYTES]
                    chunk, copied = self._host_chunks[self._turn][: piece.numel()], self._copied[self._turn]
                    self._turn ^= 1
                    copied.synchronize()
                    chunk.copy_(piece)
                    target[start : start + piece.numel()].copy_(chunk, non_blocking=True)
                    copied.record(self.stream)
                return out

            if self._dev_chunks is None:
                self._dev_chunks = [
                    torch.empty(_PINNED_CHUNK_BYTES, dtype=torch.uint8, device=self.stream.device) for _ in range(2)
                ]
            itemsize = host.element_size()
            step = _PINNED_CHUNK_BYTES // itemsize
            source = host.contiguous().reshape(-1)
            target = out.view(-1)
            for start in range(0, source.numel(), step):
                piece = source[start : start + step]
                nbytes = piece.numel() * itemsize
                host_bytes = self._host_chunks[self._turn][:nbytes]
                dev_bytes = self._dev_chunks[self._turn][:nbytes]
                copied = self._copied[self._turn]
                self._turn ^= 1
                copied.synchronize()
                host_bytes.view(host.dtype).copy_(piece)
                dev_bytes.copy_(host_bytes, non_blocking=True)
                target[start : start + piece.numel()].copy_(dev_bytes.view(host.dtype), non_blocking=True)
                copied.record(self.stream)
            return out


def stream_reads_to_device(
    items: Iterable[_Item],
    read_fn: Callable[[_Item], dict[str, torch.Tensor]],
    device: torch.device,
    *,
    cost: Callable[[_Item], int],
    dtype_of: Callable[[_Item], torch.dtype | None] | None = None,
) -> Iterator[tuple[_Item, dict[str, torch.Tensor]]]:
    """Read each item's host tensors and stage them onto CUDA ``device`` in item order on dedicated copy streams,
    synchronized back to the caller's stream; on non-CUDA devices ``read_fn`` runs inline and its views pass through."""
    if device.type != "cuda":
        for item in items:
            yield item, read_fn(item)
        return
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    caller_stream = torch.cuda.current_stream(device)
    start_event = torch.cuda.Event()
    start_event.record(caller_stream)
    local = threading.local()
    copiers: list[_PinnedCopier] = []
    copiers_lock = threading.Lock()

    def start_thread() -> None:
        torch.cuda.set_device(device)
        copier = _PinnedCopier(device, start_event)
        local.copier = copier
        with copiers_lock:
            copiers.append(copier)

    def stage(item: _Item) -> tuple[dict[str, torch.Tensor], torch.cuda.Event]:
        copier: _PinnedCopier = local.copier
        target_dtype = None if dtype_of is None else dtype_of(item)
        staged = {key: copier.copy(host, target_dtype) for key, host in read_fn(item).items()}
        done = torch.cuda.Event()
        done.record(copier.stream)
        return staged, done

    def available_window() -> int:
        free_bytes, _ = torch.cuda.mem_get_info(device)
        headroom = free_bytes + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        return 0 if headroom <= _LOW_HEADROOM_BYTES else min(STAGING_WINDOW_BYTES, headroom // 4)

    try:
        with closing(
            prefetch_ordered(
                items,
                stage,
                cost=cost,
                budget=available_window,
                threads=STAGING_THREADS,
                initializer=start_thread,
            )
        ) as prefetched:
            for item, (staged, done) in prefetched:
                caller_stream.wait_event(done)
                for tensor in staged.values():
                    tensor.record_stream(caller_stream)
                yield item, staged
    finally:
        for copier in copiers:
            caller_stream.wait_stream(copier.stream)
