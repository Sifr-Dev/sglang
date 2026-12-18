import os
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
from sglang.srt.distributed import parallel_state
from sglang.srt.hardware_backend.npu import deepep_hccl
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

ENV = {
    "DEEPEP_HCCL_BUFFSIZE",
    "HCCL_BUFFSIZE",
    "DEEP_USE_MODE",
    "DEEPEP_NORMAL_LONG_SEQ_ROUND",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS",
    "DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ",
}


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)


def size(mode="normal", chunk=8192, max_prefill=32768, hidden=4096, topk=8):
    with (
        patch.object(
            deepep_hccl,
            "get_exec",
            return_value=SimpleNamespace(
                moe=SimpleNamespace(moe_a2a_backend="deepep", deepep_mode=mode)
            ),
        ),
        patch.object(
            deepep_hccl,
            "get_schedule",
            return_value=SimpleNamespace(
                max_prefill_tokens=max_prefill, chunked_prefill_size=chunk
            ),
        ),
        patch.object(
            deepep_hccl, "get_parallel", return_value=SimpleNamespace(moe_ep_size=8)
        ),
        patch.object(
            deepep_hccl,
            "model_config_of",
            return_value=SimpleNamespace(
                hf_text_config=SimpleNamespace(
                    hidden_size=hidden, num_experts_per_tok=topk
                )
            ),
        ),
    ):
        return deepep_hccl.get_deepep_hccl_buffer_size(None)


@pytest.mark.parametrize("mode", ["normal", "auto"])
def test_explicit_override_and_no_process_mutation(monkeypatch, mode):
    assert size(mode=mode) == 1280
    assert "DEEPEP_HCCL_BUFFSIZE" not in os.environ
    for name in ("DEEPEP_HCCL_BUFFSIZE", "HCCL_BUFFSIZE"):
        with monkeypatch.context() as scoped:
            scoped.setenv(name, "256")
            assert size(mode=mode) is None


def test_long_prefill_and_streaming(monkeypatch):
    with pytest.raises(ValueError, match="4352 MiB"):
        size(chunk=32768)
    monkeypatch.setenv("DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS", "8192")
    with pytest.raises(ValueError, match="both"):
        size()
    monkeypatch.setenv("DEEPEP_NORMAL_LONG_SEQ_ROUND", "257")
    with pytest.raises(ValueError, match="Invalid DeepEP"):
        size()
    monkeypatch.setenv("DEEPEP_NORMAL_LONG_SEQ_ROUND", "4")
    monkeypatch.setenv("DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ", "1")
    assert size(chunk=32768) == 1792


def test_automatic_size_is_applied_to_the_requested_group_only(monkeypatch):
    torch_npu = ModuleType("torch_npu")
    torch_npu._C = SimpleNamespace(
        _distributed_c10d=SimpleNamespace(
            ProcessGroupHCCL=SimpleNamespace(Options=SimpleNamespace)
        )
    )
    with (
        patch.dict("sys.modules", {"torch_npu": torch_npu}),
        patch.object(parallel_state, "_is_npu", True),
    ):
        options = parallel_state.get_torch_distributed_pg_options(
            "moe_ep", hccl_buffer_size=1280
        )
        assert options.hccl_config["hccl_buffer_size"] == 1280
        assert parallel_state.get_torch_distributed_pg_options().hccl_config == {
            "hccl_buffer_size": 200
        }
        assert parallel_state.get_torch_distributed_pg_options("attn_tp") is None
        monkeypatch.setenv("HCCL_BUFFSIZE", "512")
        assert (
            parallel_state.get_torch_distributed_pg_options(
                "moe_ep", hccl_buffer_size=1280
            ).hccl_config["hccl_buffer_size"]
            == 512
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
