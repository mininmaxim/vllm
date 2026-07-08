# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Microbenchmark for the experimental R9700 flat GDN decode op."""

import argparse
import importlib.util
from pathlib import Path

import torch

from aiter.ops.triton.causal_conv1d_update_single_token import (
    fused_reshape_causal_conv1d_update_single_token,
)
from aiter.ops.triton.gated_delta_net.fused_rearrange_sigmoid_gdr import (
    fused_rearrange_sigmoid_gated_delta_rule,
)


H = 8
HV = 24
K = 128
V = 128
CONV_WIDTH = 4
QKVZ_DIM = 8192
BA_DIM = 48
CONV_DIM = 5120
LAYERS = 48


def load_extension(path: Path) -> None:
    spec = importlib.util.spec_from_file_location("r9700_fp8_gfx1201", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load extension spec from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


def make_inputs(device: torch.device, dt_bias_dtype: torch.dtype):
    torch.manual_seed(0)
    qkvz = torch.randn((1, QKVZ_DIM), device=device, dtype=torch.bfloat16)
    ba = torch.randn((1, BA_DIM), device=device, dtype=torch.bfloat16)
    z = torch.empty((1, HV, V), device=device, dtype=torch.bfloat16)
    core = torch.empty((1, HV, V), device=device, dtype=torch.bfloat16)
    conv_base = torch.randn(
        (4, CONV_WIDTH - 1, CONV_DIM), device=device, dtype=torch.bfloat16
    ).transpose(1, 2)
    weight = torch.randn((CONV_DIM, CONV_WIDTH), device=device, dtype=torch.bfloat16)
    ssm_base = torch.randn((4, HV, V, K), device=device, dtype=torch.float32)
    a_log = torch.randn((HV,), device=device, dtype=torch.float32)
    dt_bias = torch.randn((HV,), device=device, dtype=dt_bias_dtype)
    state_indices = torch.ones((1,), device=device, dtype=torch.int32)
    cu_seqlens = torch.tensor([0, 1], device=device, dtype=torch.int32)
    return qkvz, ba, z, core, conv_base, weight, ssm_base, a_log, dt_bias, (
        state_indices
    ), cu_seqlens


def run_aiter(
    qkvz,
    ba,
    z,
    core,
    conv_state,
    weight,
    ssm_state,
    a_log,
    dt_bias,
    state_indices,
    cu_seqlens,
):
    qkv, b, a = fused_reshape_causal_conv1d_update_single_token(
        qkvz,
        1,
        H,
        HV,
        K,
        V,
        ba,
        z,
        core,
        conv_state,
        weight,
        None,
        "silu",
        conv_state_indices=state_indices,
        validate_data=True,
        qkvz_layout="flat",
    )
    fused_rearrange_sigmoid_gated_delta_rule(
        A_log=a_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        qkv=qkv,
        key_dim=H * K,
        value_dim=HV * V,
        head_k_dim=K,
        head_v_dim=V,
        initial_state=ssm_state,
        inplace_final_state=True,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=state_indices,
        use_qk_l2norm_in_kernel=True,
        core_attn_out=core.reshape(-1),
    )


def run_native(
    qkvz,
    ba,
    z,
    core,
    conv_state,
    weight,
    ssm_state,
    a_log,
    dt_bias,
    state_indices,
):
    torch.ops.r9700_gdn.flat_gdn_decode(
        qkvz,
        ba,
        z,
        core,
        conv_state,
        weight,
        ssm_state,
        a_log,
        dt_bias,
        state_indices,
        1,
        H,
        HV,
        K,
        V,
    )


def time_ms(fn, iters: int) -> float:
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lib",
        type=Path,
        default=Path(
            "/opt/ai/tests/kernels/gfx1201/"
            "r9700_fp8_gfx1201.cpython-312-x86_64-linux-gnu.so"
        ),
    )
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument(
        "--dt-bias-dtype", choices=("float32", "bfloat16", "float16"),
        default="bfloat16",
    )
    args = parser.parse_args()

    load_extension(args.lib)
    device = torch.device("cuda")
    dt_bias_dtype = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[args.dt_bias_dtype]
    (
        qkvz,
        ba,
        z,
        core,
        conv_base,
        weight,
        ssm_base,
        a_log,
        dt_bias,
        state_indices,
        cu_seqlens,
    ) = make_inputs(device, dt_bias_dtype)

    conv_a = conv_base.clone()
    conv_n = conv_base.clone()
    ssm_a = ssm_base.clone()
    ssm_n = ssm_base.clone()
    z_a = torch.empty_like(z)
    z_n = torch.empty_like(z)
    core_a = torch.empty_like(core)
    core_n = torch.empty_like(core)

    run_aiter(
        qkvz,
        ba,
        z_a,
        core_a,
        conv_a,
        weight,
        ssm_a,
        a_log,
        dt_bias,
        state_indices,
        cu_seqlens,
    )
    run_native(
        qkvz,
        ba,
        z_n,
        core_n,
        conv_n,
        weight,
        ssm_n,
        a_log,
        dt_bias,
        state_indices,
    )
    torch.cuda.synchronize()
    max_error_z = float((z_a - z_n).abs().max())
    max_error_core = float((core_a - core_n).abs().max())
    max_error_conv = float((conv_a - conv_n).abs().max())
    max_error_ssm = float((ssm_a - ssm_n).abs().max())

    aiter_ms = time_ms(
        lambda: run_aiter(
            qkvz,
            ba,
            z_a,
            core_a,
            conv_a,
            weight,
            ssm_a,
            a_log,
            dt_bias,
            state_indices,
            cu_seqlens,
        ),
        args.iters,
    )
    native_ms = time_ms(
        lambda: run_native(
            qkvz,
            ba,
            z_n,
            core_n,
            conv_n,
            weight,
            ssm_n,
            a_log,
            dt_bias,
            state_indices,
        ),
        args.iters,
    )

    print(f"dt_bias_dtype={dt_bias.dtype}")
    print(f"dt_bias_shape={tuple(dt_bias.shape)}")
    print(f"dt_bias_stride={dt_bias.stride()}")
    print(f"max_error_z={max_error_z}")
    print(f"max_error_core={max_error_core}")
    print(f"max_error_conv={max_error_conv}")
    print(f"max_error_ssm={max_error_ssm}")
    print(f"aiter_avg_ms={aiter_ms:.6f}")
    print(f"native_avg_ms={native_ms:.6f}")
    print(f"projected_48_layer_aiter_ms={aiter_ms * LAYERS:.6f}")
    print(f"projected_48_layer_native_ms={native_ms * LAYERS:.6f}")


if __name__ == "__main__":
    main()
