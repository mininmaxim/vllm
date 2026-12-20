# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP8 block-quantized experts on an R9700 (gfx1201) through the ESDMAX extension.

At decode every routed (token, expert) pair is its own matrix-vector product, so
the fused kernel streams exactly the selected expert weights in two launches.
Larger batches, where tokens share experts, stay on the grouped Triton path.
"""

import os
from functools import lru_cache

import torch

import vllm.envs as envs
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
)

# Above this many tokens the per-pair weight stream costs more than one grouped
# pass over the experts.
_MAX_TOKENS = int(os.getenv("ESDMAX_MOE_MAX_TOKENS", "32"))


@lru_cache(maxsize=1)
def esdmax_moe_kernel_available() -> bool:
    from vllm.model_executor.kernels.linear.fp8.esdmax import (
        _is_gfx1201_r9700,
        _load_extension,
    )

    return (
        envs.VLLM_ROCM_USE_ESDMAX_FP8_GEMM
        and _is_gfx1201_r9700()
        and _load_extension()[0]
        and hasattr(torch.ops, "r9700_moe")
    )


class EsdmaxFp8Experts(TritonExperts):
    @staticmethod
    def _supports_current_device() -> bool:
        return esdmax_moe_kernel_available()

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return (weight_key, activation_key) == (
            kFp8Static128BlockSym,
            kFp8Dynamic128Sym,
        )

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        if (
            hidden_states.size(0) > _MAX_TOKENS
            or activation != MoEActivation.SILU
            or self.activation_config.clamp_limit is not None
            or expert_map is not None
            or a1q_scale is None
            or a2_scale is not None
            or apply_router_weight_on_input
            or self.defer_finalize
            or self._uses_post_gemm2_hook(hidden_states.size(0))
            or self.w1_bias is not None
            or self._lora_context is not None
        ):
            return super().apply(
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                a2_scale,
                workspace13,
                workspace2,
                expert_tokens_meta,
                apply_router_weight_on_input,
            )
        torch.ops.r9700_moe.moe_fp8_decode(
            hidden_states,
            a1q_scale,
            w1,
            self.w1_scale,
            w2,
            self.w2_scale,
            topk_ids,
            topk_weights,
            output,
        )
        return None
