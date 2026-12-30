"""Layer packets and process-pool scheduling for coincidence and local matching."""

from concurrent.futures import Future

import numpy as np
import pytest

from dichromatic_map import compute
from dichromatic_map.crystal import ProjectedGrain, projected_columns


def test_layer_packets_preserve_phase_ids_order_and_contiguous_views():
    grain = ProjectedGrain(
        np.arange(20).reshape(10, 2), np.repeat(np.arange(5), 2),
        np.arange(30).reshape(10, 3), 5,
    )
    adjacent = compute.grain_layer_subset(grain, [1, 2])
    assert adjacent.layer_count == 5
    assert np.shares_memory(adjacent.positions, grain.positions)
    np.testing.assert_array_equal(adjacent.layers, [1, 1, 2, 2])
    assert compute.grain_layer_subset(grain, range(5)) is grain
    disjoint = compute.grain_layer_subset(grain, [4, 0])
    np.testing.assert_array_equal(disjoint.half_indices, grain.half_indices[[0, 1, 8, 9]])
    shuffled = np.array([9, 0, 4, 1, 7, 2, 6, 5, 3, 8])
    unordered = ProjectedGrain(
        grain.positions[shuffled], grain.layers[shuffled], grain.half_indices[shuffled], 5,
    )
    selected = compute.grain_layer_subset(unordered, [3, 0])
    expected = np.isin(unordered.layers, [3, 0])
    np.testing.assert_array_equal(selected.positions, unordered.positions[expected])
    np.testing.assert_array_equal(selected.half_indices, unordered.half_indices[expected])
    assert len(compute.grain_layer_subset(unordered, [99]).positions) == 0


def test_layer_packets_match_full_grains_and_index_each_batch_once(monkeypatch):
    grains = [projected_columns(10, 8, angle, lattice="SC", axis="2 3 5") for angle in (7.5, 7.5)]
    layers = np.array([1, 3, 5])
    packets = [compute.grain_layer_subset(grain, layers) for grain in grains]
    _, full = compute.coincidence_layers_worker(*grains, 1e-6, layers)
    _, partial = compute.coincidence_layers_worker(*packets, 1e-6, layers)
    assert all(len(points) > 0 for _layer, points in full)
    for (layer, reference), (actual_layer, points) in zip(full, partial):
        assert actual_layer == layer
        np.testing.assert_array_equal(points, reference)
    shifted = ProjectedGrain(
        grains[1].positions + [0.025, 0], grains[1].layers,
        grains[1].half_indices, grains[1].layer_count,
    )
    _, full_pairs = compute.local_match_layers_worker(grains[0], shifted, 0.1, layers)
    _, packet_pairs = compute.local_match_layers_worker(
        packets[0], compute.grain_layer_subset(shifted, layers), 0.1, layers,
    )
    assert len(full_pairs.layers) > 0
    for field in ("first", "second", "layers"):
        np.testing.assert_array_equal(getattr(packet_pairs, field), getattr(full_pairs, field))
    original = ProjectedGrain.layer_selections
    calls = []

    def selections(grain):
        calls.append(id(grain))
        return original(grain)

    monkeypatch.setattr(ProjectedGrain, "layer_selections", selections)
    compute.coincidence_layers_worker(*grains, 1e-6, layers)
    assert calls.count(id(grains[0])) == calls.count(id(grains[1])) == 1


class ControlledPool:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.futures = []
        self.shutdown_calls = []

    def submit(self, function):
        assert function is compute.worker_ready
        future = Future()
        self.futures.append(future)
        return future

    def shutdown(self, **kwargs):
        self.shutdown_calls.append(kwargs)


def test_matching_threads_first_then_warm_multilayer_processes(monkeypatch):
    monkeypatch.setattr(compute, "ProcessPoolExecutor", ControlledPool)
    session = compute.ComputeSession()
    session.configure(8)
    pool = session.executor
    try:
        assert pool.kwargs["max_workers"] == 4
        assert session.matching_executor(300_000, 38) == (session.thread_executor(), 1)
        session.warm_matching_pool(30_000, 38)
        session.warm_matching_pool(300_000, 2)
        assert not pool.futures
        session.warm_matching_pool(300_000, 38)
        assert len(pool.futures) == 4
        session.warm_matching_pool(300_000, 38)
        assert len(pool.futures) == 4  # A pending warmup is never duplicated.
        assert session.matching_executor(300_000, 38)[1] == 1
        for future in pool.futures:
            future.set_result(123)
        assert session.matching_executor(300_000, 38) == (pool, 4)
        assert session.matching_executor(300_000, 2)[1] == 1
        assert session.matching_executor(30_000, 38)[1] == 1
    finally:
        session.close()
    assert pool.shutdown_calls == [{"wait": False, "cancel_futures": True}]
    session.warm_matching_pool(300_000, 38)
    assert len(pool.futures) == 4


@pytest.mark.parametrize("failure", ["error", "cancelled", "submit"])
def test_matching_warmup_failure_falls_back_and_configure_cancels(monkeypatch, failure):
    monkeypatch.setattr(compute, "ProcessPoolExecutor", ControlledPool)
    session = compute.ComputeSession()
    session.configure(4)
    pool = session.executor
    try:
        if failure == "submit":
            monkeypatch.setattr(pool, "submit", lambda *_args: (_ for _ in ()).throw(RuntimeError("closed")))
        session.warm_matching_pool(300_000, 38)
        for index, future in enumerate(pool.futures):
            if index == 0 and failure == "error":
                future.set_exception(RuntimeError("startup failed"))
            elif index == 0 and failure == "cancelled":
                future.cancel()
            else:
                future.set_result(123)
        assert session.matching_executor(300_000, 38)[1] == 1
        session.configure(2)
        assert session.matching_warmup_futures == []
        assert not session.matching_warmup_failed
        assert pool.shutdown_calls
        next_pool = session.executor
        session.warm_matching_pool(300_000, 38)
        assert len(next_pool.futures) == 2
        session.close()
        assert all(future.cancelled() for future in next_pool.futures)
    finally:
        session.close()
