"""Contract test for MultiTaskRefWorker.compute_analysis_signals (strong-teacher path).

Note: this test imports verl, which transitively imports ray/tensordict. In an
environment without those installed it cannot be collected (the repo's own
cpu_tests fail identically). The test asserts the per-task routing and the
4-key return contract (log_probs, entropys, topk_indices, topk_logprobs) by
mocking the ref_policy's compute_analysis_signals. Real-forward verification
requires the GPU/ray env.
"""
import torch
from unittest.mock import MagicMock


def test_ref_compute_analysis_signals_routes_by_task():
    from verl import DataProto
    from verl.workers import multitask_ref_worker as m

    bs, L, K = 1, 2, 3
    ref_policy = MagicMock()
    ref_policy.compute_analysis_signals.return_value = (
        torch.zeros(bs, L), torch.ones(bs, L),
        torch.zeros(bs, L, K, dtype=torch.long), torch.zeros(bs, L, K),
    )

    worker = m.MultiTaskRefWorker.__new__(m.MultiTaskRefWorker)
    worker.task_ref_models = {"math": ref_policy}
    worker.world_size = 1
    worker.config = MagicMock()
    worker.config.ref.log_prob_micro_batch_size_per_gpu = 1
    worker.config.ref.log_prob_max_token_len_per_gpu = 128
    worker.config.ref.log_prob_use_dynamic_bsz = False
    worker.config.rollout.temperature = 1.0
    worker.ulysses_sharding_manager = MagicMock()
    sm = worker.ulysses_sharding_manager
    sm.preprocess_data.side_effect = lambda x: x
    sm.postprocess_data.side_effect = lambda x: x

    batch = {
        "input_ids": torch.zeros(bs, 5, dtype=torch.long),
        "attention_mask": torch.ones(bs, 5, dtype=torch.long),
        "position_ids": torch.arange(5).unsqueeze(0).repeat(bs, 1),
        "responses": torch.zeros(bs, L, dtype=torch.long),
    }
    data = DataProto.from_dict(
        tensors=batch,
        non_tensor_batch={"task_type": ["math"]},
        meta_info={"kl_topk_k": K},
    )
    out = worker.compute_analysis_signals(data)
    assert "entropys" in out.batch
    assert "topk_logprobs" in out.batch
    assert "topk_indices" in out.batch
    assert "log_probs" in out.batch
    assert out.batch["topk_logprobs"].shape == (bs, L, K)
    ref_policy.compute_analysis_signals.assert_called_once()
