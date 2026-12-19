# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.model_executor.kernels.linear import (
    _POSSIBLE_FP8_BLOCK_KERNELS,
    choose_scaled_mm_linear_kernel,
)
from vllm.model_executor.kernels.linear.fp8.base import Fp8LinearLayerConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
    ScaleDesc,
)


def main() -> None:
    activation_group_shape = GroupShape(1, 128)
    weight_group_shape = GroupShape(128, 128)
    activation_key = QuantKey(
        torch.float8_e4m3fn,
        ScaleDesc(torch.float32, static=False, group_shape=activation_group_shape),
        symmetric=True,
    )
    weight_key = QuantKey(
        torch.float8_e4m3fn,
        ScaleDesc(torch.float32, static=True, group_shape=weight_group_shape),
        symmetric=True,
    )

    for shape in [(5120, 3072), (17408, 5120), (5120, 8704), (7168, 5120)]:
        config = Fp8LinearLayerConfig(
            weight_quant_key=weight_key,
            activation_quant_key=activation_key,
            input_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
            weight_shape=shape,
        )
        kernel = choose_scaled_mm_linear_kernel(
            config=config,
            possible_kernels=_POSSIBLE_FP8_BLOCK_KERNELS,
            quantization="fp8_block_w8a8",
        )
        print(f"N={shape[0]},K={shape[1]} -> {kernel.__name__}")


if __name__ == "__main__":
    main()
