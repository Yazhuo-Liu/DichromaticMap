"""Qt-free worker entry points and executor ownership.

Workers are module-level functions so a spawned process imports numerical
modules only. The UI coordinates operations and polls completed futures.
"""

from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
import multiprocessing
import os
import threading
import numpy as np
from .crystal import ProjectedGrain, projected_columns
from .cells import count_cell_atoms
from .matching import (
    local_near_pairs, projected_coincidence_sites, projected_near_pairs,
    same_layer_coincidence_sites,
)


# Small interactive buffers avoid process startup and full-array transfers.
PROCESS_MATCH_POINTS = 100_000
PROCESS_MATCH_LAYERS = 4


def _blas_controller():
    try:
        from threadpoolctl import ThreadpoolController
    except ImportError:
        return None  # The numerical package still supports NumPy-only installs.
    return ThreadpoolController()


def _release_blas_control(controller):
    """Let any thread adjust OpenBLAS's shared pool again.

    threadpoolctl 3.8 hands OpenBLAS's process-wide thread count to the first
    live thread that sets a limit and silently ignores every other thread. The
    shared limit is set and restored by whichever pooled task thread runs
    first or last, and an embedding program must stay able to configure NumPy
    from its own thread afterwards, so no task thread keeps that ownership.
    """
    for library in getattr(controller, "lib_controllers", ()):
        clear = getattr(type(library), "clear_controlling_thread", None)
        if clear is not None:
            clear(force=True)
            return


def _adjust_blas(controller, adjust):
    """Apply a process-wide BLAS change from whichever task thread needs it."""
    _release_blas_control(controller)
    try:
        return adjust()
    finally:
        _release_blas_control(controller)


class _SharedBlasLimit:
    """Coordinate the process-wide BLAS setting across numerical tasks.

    Per-thread limits contexts can restore another task's setting. Instead,
    overlapping tasks share one limit, and the last task restores the setting
    captured before the first. Idle viewers and importing this module leave
    an embedding program's NumPy configuration alone.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._users = 0
        self._controller = None
        self._loaded = False
        self._limit = None

    @contextmanager
    def active(self):
        with self._lock:
            if not self._loaded:
                self._controller = _blas_controller()
                self._loaded = True
            if self._users == 0 and self._controller is not None:
                # Cache library discovery; short solve chunks only adjust the
                # already loaded BLAS libraries, rather than scanning each time.
                self._limit = _adjust_blas(
                    self._controller,
                    lambda: self._controller.limit(limits=1, user_api="blas"),
                )
            self._users += 1
        try:
            yield
        finally:
            with self._lock:
                self._users -= 1
                if self._users == 0 and self._limit is not None:
                    limit, self._limit = self._limit, None
                    _adjust_blas(self._controller, limit.restore_original_limits)


_thread_blas_limit = _SharedBlasLimit()


def run_numerical_task(function, /, *args, **kwargs):
    """Run an owned background task under the shared, temporary BLAS limit."""
    with _thread_blas_limit.active():
        return function(*args, **kwargs)


class _NumericalThreadPoolExecutor(ThreadPoolExecutor):
    def submit(self, function, /, *args, **kwargs):
        return super().submit(run_numerical_task, function, *args, **kwargs)


def worker_initializer():
    """Avoid each process starting its own BLAS thread team when available."""
    global _blas_limit
    controller = _blas_controller()
    if controller is not None:
        # A spawned numerical process owns this setting until it exits.
        _blas_limit = controller.limit(limits=1, user_api="blas")


def worker_ready():
    """Start a numerical worker without transferring projected grains."""
    return os.getpid()


def local_match_layers_worker(grain1, grain2, distance, layers):
    return os.getpid(), local_near_pairs(grain1, grain2, distance, layers)


def projected_local_match_worker(grain1, grain2, distance):
    """Mutual-nearest columns across all layers of two different grains."""
    return os.getpid(), projected_near_pairs(grain1, grain2, distance)


def projected_coincidence_worker(grain_1, grain_2, tolerance):
    """Coincident columns across all layers of two different grains."""
    return os.getpid(), projected_coincidence_sites(grain_1, grain_2, tolerance)


def cell_count_worker(*args):
    return os.getpid(), count_cell_atoms(*args)


def generate_grain_worker(
    width: float,
    height: float,
    rotation_deg: float,
    center: tuple[float, float],
    deformation: np.ndarray | None = None,
    lattice: str = "FCC",
    axis: str = "110",
    translation: np.ndarray | None = None,
    displacements=None,
    scale: float = 1.0,
) -> tuple[int, ProjectedGrain]:
    """Process-pool entry point for one projected grain."""

    return (
        os.getpid(),
        projected_columns(
            width, height, rotation_deg, center, deformation, lattice, axis, translation,
            displacements=displacements, scale=scale,
        ),
    )


def coincidence_layer_worker(
    grain_1: ProjectedGrain,
    grain_2: ProjectedGrain,
    tolerance: float,
    layer: int,
) -> tuple[int, np.ndarray]:
    """Process-pool entry point for one stacking-layer coincidence search."""

    only_first = grain_1.layer_selections().get(layer, slice(0, 0))
    only_second = grain_2.layer_selections().get(layer, slice(0, 0))
    return os.getpid(), _coincidence_selection(
        grain_1, grain_2, tolerance, only_first, only_second,
    )


def _coincidence_selection(grain_1, grain_2, tolerance, only_first, only_second):
    first_positions = grain_1.positions[only_first]
    second_positions = grain_2.positions[only_second]
    first = ProjectedGrain(
        first_positions,
        np.zeros(len(first_positions), dtype=np.int16),
        grain_1.half_indices[only_first], 1,
    )
    second = ProjectedGrain(
        second_positions,
        np.zeros(len(second_positions), dtype=np.int16),
        grain_2.half_indices[only_second], 1,
    )
    return same_layer_coincidence_sites(first, second, tolerance)[0]


def coincidence_layers_worker(grain_1, grain_2, tolerance, layers):
    """A bounded batch of phases, avoiding one full-array transfer per layer."""
    first = grain_1.layer_selections()
    second = grain_2.layer_selections()
    return os.getpid(), tuple(
        (
            int(layer),
            _coincidence_selection(
                grain_1, grain_2, tolerance,
                first.get(int(layer), slice(0, 0)),
                second.get(int(layer), slice(0, 0)),
            ),
        )
        for layer in layers
    )


def grain_layer_subset(grain, layers, selections=None):
    """Transfer only requested phases, preserving physical IDs and row order."""
    selections = grain.layer_selections() if selections is None else selections
    layers = set(map(int, layers))
    if selections.keys() <= layers:
        return grain
    selected = [selection for layer, selection in selections.items() if layer in layers]
    if not selected:
        selected = [slice(0, 0)]
    if len(selected) == 1:
        indices = selected[0]
    elif all(isinstance(selection, slice) for selection in selected):
        selected.sort(key=lambda selection: selection.start)
        if all(first.stop == second.start for first, second in zip(selected, selected[1:])):
            indices = slice(selected[0].start, selected[-1].stop)
        else:
            indices = np.concatenate([
                np.arange(selection.start, selection.stop) for selection in selected
            ])
    else:
        indices = np.sort(np.concatenate([
            np.arange(selection.start, selection.stop)
            if isinstance(selection, slice) else selection
            for selection in selected
        ]))
    return ProjectedGrain(
        grain.positions[indices], grain.layers[indices], grain.half_indices[indices],
        grain.layer_count,
    )


class ComputeSession:
    """Own the shared executors and pending work for one viewer session."""

    def __init__(self):
        self.worker_count = 1
        self.executor = None
        self.local_thread_executor = None
        self.parallel_stage = None
        self.parallel_futures = []
        self.parallel_retired = []
        self.regeneration_pending = None
        self.parallel_payload = {}
        self.parallel_generation = 0
        self.worker_process_ids = set()
        self.manual_count_future = None
        self.manual_count_pending = None
        self.manual_count_running_key = None
        self.matching_warmup_futures = []
        self.matching_warmup_failed = False

    def configure(self, worker_count):
        for future in self.matching_warmup_futures:
            future.cancel()
        self.matching_warmup_futures = []
        self.matching_warmup_failed = False
        old_executor, self.executor = self.executor, None
        if old_executor is not None:
            old_executor.shutdown(wait=False, cancel_futures=True)
        self.worker_count = int(worker_count)
        if self.local_thread_executor is not None:
            self.local_thread_executor.shutdown(wait=False, cancel_futures=True)
            self.local_thread_executor = None
        if self.worker_count > 1:
            self.executor = ProcessPoolExecutor(
                max_workers=min(4, self.worker_count),
                mp_context=multiprocessing.get_context("spawn"),
                initializer=worker_initializer,
            )

    def background_executor(self):
        return self.thread_executor()

    def thread_executor(self):
        if self.local_thread_executor is None:
            self.local_thread_executor = _NumericalThreadPoolExecutor(
                max_workers=min(2, self.worker_count),
            )
        return self.local_thread_executor

    def _large_multilayer_match(self, point_count, layer_count):
        return (
            self.executor is not None
            and point_count >= PROCESS_MATCH_POINTS
            and layer_count >= PROCESS_MATCH_LAYERS
        )

    def warm_matching_pool(self, point_count, layer_count):
        """Warm after the first substantial match has already been published.

        Even a 300k-point match is slower with cold spawned workers. Starting
        them after publication keeps the first result responsive; repeated
        large, many-layer searches can then amortize startup and transfers.
        """
        if (
            not self._large_multilayer_match(point_count, layer_count)
            or self.matching_warmup_futures or self.matching_warmup_failed
        ):
            return
        try:
            for _ in range(min(4, self.worker_count)):
                self.matching_warmup_futures.append(self.executor.submit(worker_ready))
        except Exception:
            self.matching_warmup_failed = True
            for future in self.matching_warmup_futures:
                future.cancel()

    def matching_executor(self, point_count, layer_count):
        if (
            self._large_multilayer_match(point_count, layer_count)
            and self.matching_warmup_futures and not self.matching_warmup_failed
            and all(future.done() for future in self.matching_warmup_futures)
        ):
            if all(
                not future.cancelled() and future.exception() is None
                for future in self.matching_warmup_futures
            ):
                return self.executor, min(4, self.worker_count)
            self.matching_warmup_failed = True
        return self.thread_executor(), 1

    def cancel_parallel(self):
        self.parallel_generation += 1
        for future in self.parallel_futures:
            if not future.cancel() and not future.done():
                self.parallel_retired.append(future)
        self.parallel_futures = []
        self.parallel_retired = [
            future for future in self.parallel_retired if not future.done()
        ]
        self.regeneration_pending = None
        self.parallel_stage = None
        self.parallel_payload = {}

    def retire_matching_pool(self):
        """Disable a failed process pool while keeping healthy threads available."""
        executor, self.executor = self.executor, None
        self.matching_warmup_failed = True
        for future in self.matching_warmup_futures:
            future.cancel()
        self.matching_warmup_futures = []
        if executor is None:
            return False
        executor.shutdown(wait=False, cancel_futures=True)
        return True

    def close(self):
        for future in self.matching_warmup_futures:
            future.cancel()
        self.matching_warmup_futures = []
        self.manual_count_pending = None
        if self.manual_count_future is not None:
            self.manual_count_future.cancel()
        self.cancel_parallel()
        executor, self.executor = self.executor, None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        if self.local_thread_executor is not None:
            self.local_thread_executor.shutdown(wait=False, cancel_futures=True)
            self.local_thread_executor = None
