import numpy as np
import pytest

from experiments.v21img_learn import (
    _TokenBatchPrefetcher,
    _draw_training_plan,
    _nested_tensor_tree_equal,
    _ordered_token_rows,
)


def test_ordered_token_rows_preserves_random_order_with_duplicate_rows():
    tokens = np.arange(9 * 3, dtype=np.float16).reshape(9, 3)
    indices = np.asarray([7, 1, 7, 3, 0, 1], dtype=np.int64)
    output = np.empty((len(indices), *tokens.shape[1:]), dtype=tokens.dtype)
    result = _ordered_token_rows(tokens, indices, out=output)
    assert result is output
    np.testing.assert_array_equal(result, tokens[indices])


def test_prefetcher_returns_batches_in_submission_order(tmp_path):
    torch = pytest.importorskip("torch")
    tokens = np.arange(8 * 2 * 3, dtype=np.float16).reshape(8, 2, 3)
    path = tmp_path / "tokens.npy"
    np.save(path, tokens, allow_pickle=False)
    mapped = np.load(path, mmap_mode="r", allow_pickle=False)
    prefetch = _TokenBatchPrefetcher(mapped, depth=2, pin_memory=False)
    try:
        prefetch.submit(4, [6, 1, 6])
        prefetch.submit(5, [0, 7])
        first = prefetch.get(4)
        second = prefetch.get(5)
    finally:
        prefetch.close()
    assert first.device.type == "cpu"
    assert second.device.type == "cpu"
    torch.testing.assert_close(first, torch.from_numpy(tokens[[6, 1, 6]]))
    torch.testing.assert_close(second, torch.from_numpy(tokens[[0, 7]]))


def test_training_plan_keeps_original_explicit_rng_draw_order():
    torch = pytest.importorskip("torch")
    expected_generator = torch.Generator(device="cpu").manual_seed(19)
    expected_picks = torch.randint(17, (5,), generator=expected_generator)
    expected_scale = 0.85 + 0.15 * torch.rand(5, generator=expected_generator)
    span = 1.0 - expected_scale
    expected_cx = (2 * torch.rand(5, generator=expected_generator) - 1) * span
    expected_cy = (2 * torch.rand(5, generator=expected_generator) - 1) * span
    expected_unit = torch.rand((5, 1), generator=expected_generator)
    expected_noise = torch.randn((5, 8), generator=expected_generator)
    expected_state = expected_generator.get_state()

    actual_generator = torch.Generator(device="cpu").manual_seed(19)
    plan = _draw_training_plan(torch, actual_generator, rows=17, device="cpu",
                               policy="final", noise_dim=8, batch=5)
    torch.testing.assert_close(plan["picks"], expected_picks)
    torch.testing.assert_close(plan["crop"], torch.stack((expected_scale, expected_cx, expected_cy), dim=1))
    torch.testing.assert_close(plan["map_unit"], expected_unit)
    torch.testing.assert_close(plan["noise"], expected_noise)
    torch.testing.assert_close(plan["generator_state_after"], expected_state)


def test_nested_checkpoint_state_comparison_checks_inner_tensors():
    torch = pytest.importorskip("torch")
    left = {"pool": {"weight": torch.tensor([1.0, 2.0])},
            "flow": {"bias": torch.tensor([3.0])}}
    same = {"pool": {"weight": torch.tensor([1.0, 2.0])},
            "flow": {"bias": torch.tensor([3.0])}}
    changed = {"pool": {"weight": torch.tensor([1.0, 2.1])},
               "flow": {"bias": torch.tensor([3.0])}}
    assert _nested_tensor_tree_equal(torch, left, same)
    assert not _nested_tensor_tree_equal(torch, left, changed)
    if torch.cuda.is_available():
        on_gpu = {key: {name: value.cuda() for name, value in group.items()}
                  for key, group in same.items()}
        assert _nested_tensor_tree_equal(torch, left, on_gpu)
