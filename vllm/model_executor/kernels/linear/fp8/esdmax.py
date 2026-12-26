# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import os
import time
from functools import lru_cache
from pathlib import Path

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.platforms import current_platform

from .base import Fp8LinearLayerConfig
from .block_base import Fp8BlockLinearKernel

logger = init_logger(__name__)

_DEFAULT_WEIGHT_GROUP_SHAPE = (128, 128)
_DISPATCH_LOGGED_KEYS: set[tuple[int, int, int, tuple[int, ...]]] = set()
_FALLBACK_LOGGED_KEYS: set[tuple[str, int, int, int, tuple[int, ...]]] = set()


def _is_gfx1201_r9700() -> bool:
    try:
        device_name = current_platform.get_device_name().replace(" ", "_")
    except Exception:
        device_name = ""

    try:
        props = torch.cuda.get_device_properties(0)
        gcn_arch = getattr(props, "gcnArchName", "")
    except Exception:
        gcn_arch = ""

    return "R9700" in device_name and "gfx1201" in gcn_arch


def _resolve_extension_path() -> Path | None:
    lib_path = os.getenv("ESDMAX_FP8_KERNEL_LIB")
    if lib_path:
        return Path(lib_path)

    kernel_dir_env = os.getenv("ESDMAX_FP8_KERNEL_DIR")
    if not kernel_dir_env:
        return None

    kernel_dir = Path(kernel_dir_env)
    so_files = sorted(kernel_dir.glob("r9700_fp8_gfx1201*.so"))
    return so_files[-1] if so_files else None


def _register_fake_impls() -> None:
    """Meta/fake kernels so Dynamo can trace through the extension.

    The GEMM ops write into `C` and return it, so the fake impl returns the same
    tensor (the schema declares `Tensor(a!) C -> Tensor(a!)`).
    """
    reg = torch.library.register_fake

    def _try(name, fn):
        try:
            reg(name, fn)
        except RuntimeError:  # already registered in this process
            pass

    _try(
        "r9700_fp8::gemm_fp8",
        lambda A, B, M, N, K: A.new_empty((M, N), dtype=torch.float32),
    )
    # The block ops mutate C in place and return nothing (schema `-> ()`).
    _try("r9700_fp8::block_scaled_gemm_fp8", lambda *args: None)
    _try("r9700_fp8::block_scaled_gemm_fp8_prefill", lambda *args: None)
    _try("r9700_fp8::block_scaled_quant_gemm_fp8", lambda *args: None)
    if hasattr(torch.ops, "r9700_gdn"):
        _try("r9700_gdn::flat_gdn_decode", lambda *args: None)


@lru_cache(maxsize=1)
def _load_extension() -> tuple[bool, str | None]:
    path = _resolve_extension_path()
    if path is None:
        return False, "ESDMAX_FP8_KERNEL_LIB/ESDMAX_FP8_KERNEL_DIR is not set"
    if not path.exists():
        return False, f"extension path does not exist: {path}"

    try:
        spec = importlib.util.spec_from_file_location("r9700_fp8_gfx1201", path)
        if spec is None or spec.loader is None:
            return False, f"failed to create import spec for {path}"
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as exc:
        return False, f"failed to load {path}: {exc}"

    if not hasattr(torch.ops, "r9700_fp8") or not hasattr(
        torch.ops.r9700_fp8, "gemm_fp8"
    ):
        return False, "torch.ops.r9700_fp8.gemm_fp8 is unavailable"

    _register_fake_impls()
    return True, None


# Host-side shape predicates. These mirror supports_*() in binding.cpp exactly.
# They must NOT be the torch ops: those return bool, and Dynamo cannot trace a
# torch.* op with a non-Tensor return. test_fp8_decode_smoke.py asserts they stay
# in agreement with the C++.
_DECODE16_MAX_K = 128 * 128


def _supports_decode(M, N, K, agm, agk, bgn, bgk) -> bool:
    return (
        0 < M <= 32
        and N > 0
        and K > 0
        and N % 64 == 0
        and K % 64 == 0
        and agm > 0
        and agk > 0
        and bgn > 0
        and bgk > 0
        and agk % 64 == 0
        and bgk % 64 == 0
    )


def _supports_prefill(M, N, K, agm, agk, bgn, bgk) -> bool:
    # M need not be a multiple of 64: the kernel guards the ragged final m-tile.
    return (
        M > 32
        and N > 0
        and K > 0
        and N % 64 == 0
        and K % 64 == 0
        and agm > 0
        and agk > 0
        and bgn > 0
        and bgk > 0
        and agk % 64 == 0
        and bgk % 64 == 0
    )


def _supports_fused_quant(M, N, K, agm, agk, bgn, bgk) -> bool:
    return (
        0 < M <= 32
        and N > 0
        and K > 0
        and N % 64 == 0
        and K % 64 == 0
        and (M > 16 or K <= _DECODE16_MAX_K)
        and agm == 1
        and agk == 128
        and bgn == 128
        and bgk == 128
    )


def _fallback_triton(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    output_dtype: torch.dtype,
    weight_group_shape: object,
) -> torch.Tensor:
    block_shape = [weight_group_shape.row, weight_group_shape.col]
    return torch.ops.vllm.w8a8_triton_block_scaled_mm_func(
        A, B, As, Bs, block_shape, output_dtype
    )


def _debug_enabled() -> bool:
    return os.getenv("ESDMAX_FP8_DEBUG", "0") in ("1", "true", "True")


def _sync_debug_enabled() -> bool:
    return os.getenv("ESDMAX_FP8_SYNC_DEBUG", "0") in ("1", "true", "True")


def _strict_native_enabled() -> bool:
    return os.getenv("ESDMAX_STRICT_NATIVE", "0") in ("1", "true", "True")


def _fused_quant_enabled() -> bool:
    """Gate the fused quant+GEMM decode path, for A/B against quant + GEMM."""
    return os.getenv("ESDMAX_FP8_FUSED_QUANT", "1") in ("1", "true", "True")


def _maybe_sync() -> None:
    if _sync_debug_enabled():
        torch.cuda.synchronize()


def _tensor_bytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def _fallback_with_reason(
    reason: str,
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    output_dtype: torch.dtype,
    weight_group_shape: object,
    M: int,
    N: int,
    K: int,
) -> torch.Tensor:
    if _strict_native_enabled():
        raise RuntimeError(
            "ESDMAX strict native failure: "
            f"reason={reason} M={M} N={N} K={K} "
            f"A.shape={tuple(A.shape)} A.stride={tuple(A.stride())} "
            f"B.shape={tuple(B.shape)} B.stride={tuple(B.stride())} "
            f"As.shape={tuple(As.shape)} As.stride={tuple(As.stride())} "
            f"Bs.shape={tuple(Bs.shape)} Bs.stride={tuple(Bs.stride())}"
        )

    key = (reason, M, N, K, tuple(B.stride()))
    if key not in _FALLBACK_LOGGED_KEYS:
        _FALLBACK_LOGGED_KEYS.add(key)
        logger.warning(
            "ESDMAX fallback: backend=triton_fallback reason=%s "
            "shape=(%s,%s,%s) B.stride=%s",
            reason,
            M,
            N,
            K,
            tuple(B.stride()),
        )
    return _fallback_triton(A, B, As, Bs, output_dtype, weight_group_shape)


def _native_supports(
    M: int,
    N: int,
    K: int,
    activation_group_shape: object,
    weight_group_shape: object,
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
) -> tuple[bool, str | None]:
    return True, None


# Per-shape decode grid.x cap (ESDMAX_FP8_XBLOCKS), keyed by (N, K) weight shape.
# Hardcoded for TP=2 shapes on THIS card (R9700, gfx1201): each value is the
# cap that minimised that shape's cold-DRAM GEMV time in the sweep. No single
# constant suits every shape (the K=5120 shapes want ~10, the ntiles_n=40 shapes
# want ~14), so the backend passes the per-shape value into the fused decode op.
# 0 (the default for unlisted shapes) lets the kernel pick its own fallback (10).
_ESDMAX_XBLOCKS: dict[tuple[int, int], int] = {
    (17408, 5120): 10,  # gate_up_proj
    (8192, 5120): 10,   # gdn_in_proj
    (7168, 5120): 8,    # attn_qkv
    (5120, 8704): 14,   # down_proj
    (5120, 3072): 14,   # out_proj
    # Muse-Glimmer-1.5-30B-fp8 TP=2. attn_qkv (2304, 6656) is insensitive.
    (19968, 6656): 16,  # gate_up_proj
    (6656, 9984): 14,  # down_proj
    (6656, 2048): 18,  # o_proj
    (2048, 6656): 16,  # attn gate_proj
}


# Per-layer activation quantizers, addressed by an integer handle so the opaque
# custom op below can reach them without taking an nn.Module in its signature
# (custom-op args must be plain types for Dynamo).
_QUANT_HANDLES: list[tuple] = []


@torch.library.custom_op("esdmax::block_scaled_apply", mutates_args=())
def _esdmax_block_scaled_apply(
    a_raw: torch.Tensor,
    input_scale: torch.Tensor | None,
    scale_up: torch.Tensor | None,
    b: torch.Tensor,
    b_s: torch.Tensor,
    agm: int,
    agk: int,
    bgn: int,
    bgk: int,
    out_dtype: torch.dtype,
    fused_enabled: bool,
    xblocks: int,
    qhandle: int,
) -> torch.Tensor:
    """Opaque FP8 block-scaled dispatch: fused decode -> native decode/prefill ->
    triton fallback. Wrapped as a custom op so Dynamo does not trace the
    M-dependent control flow (which would specialize the symbolic token dim to a
    constant). Runs only on the torch.compile path; eager uses the methods below.

    Activation quant happens *here*, lazily: the fused decode kernel quantizes
    from a_raw internally, so on that path (every decode call) no separate quant
    kernel runs at all. Only the fallback branches need q_input, and they pay for
    it themselves. Hoisting the quant to the caller instead cost a measured
    0.54 ms/token -- 256 wasted per_token_group_quant launches whose output the
    fused kernel then ignored.
    """
    ops = torch.ops.r9700_fp8
    n = int(b.shape[0])
    k = int(b.shape[1])
    m = a_raw.numel() // k
    s0, s1 = b.stride(0), b.stride(1)

    if (
        fused_enabled
        and m <= 32
        and a_raw.dtype in (torch.bfloat16, torch.float16)
        and a_raw.is_contiguous()
        and _supports_fused_quant(m, n, k, agm, agk, bgn, bgk)
    ):
        fused_op = getattr(ops, "block_scaled_quant_gemm_fp8", None)
        if fused_op is not None:
            out = torch.empty((m, n), device=a_raw.device, dtype=out_dtype)
            try:
                fused_op(a_raw, b, b_s, out, m, n, k, agm, agk, bgn, bgk, s0, s1,
                         xblocks)
                return out
            except (NotImplementedError, RuntimeError, ValueError):
                pass

    quant_fp8, use_triton = _QUANT_HANDLES[qhandle]
    a_q, a_s = quant_fp8(a_raw, input_scale, scale_up, use_triton=use_triton)

    if m <= 32 and _supports_decode(m, n, k, agm, agk, bgn, bgk):
        dec = getattr(ops, "block_scaled_gemm_fp8", None)
        if dec is not None:
            out = torch.empty((m, n), device=a_q.device, dtype=out_dtype)
            try:
                dec(a_q, b, a_s, b_s, out, m, n, k, agm, agk, bgn, bgk, s0, s1)
                return out
            except (NotImplementedError, RuntimeError, ValueError):
                pass
    elif m > 32 and _supports_prefill(m, n, k, agm, agk, bgn, bgk):
        pre = getattr(ops, "block_scaled_gemm_fp8_prefill", None)
        if pre is not None:
            out = torch.empty((m, n), device=a_q.device, dtype=out_dtype)
            try:
                pre(a_q, b, a_s, b_s, out, m, n, k, agm, agk, bgn, bgk, s0, s1)
                return out
            except (NotImplementedError, RuntimeError, ValueError):
                pass

    return torch.ops.vllm.w8a8_triton_block_scaled_mm_func(
        a_q, b, a_s, b_s, [bgn, bgk], out_dtype
    )


@_esdmax_block_scaled_apply.register_fake
def _esdmax_block_scaled_apply_fake(
    a_raw, input_scale, scale_up, b, b_s, agm, agk, bgn, bgk, out_dtype,
    fused_enabled, xblocks, qhandle
):
    n = b.shape[0]
    k = b.shape[1]
    m = a_raw.numel() // k
    return a_raw.new_empty((m, n), dtype=out_dtype)


class EsdmaxRocmFp8BlockScaledMMKernel(Fp8BlockLinearKernel):
    backend = "triton"
    apply_input_quant = True

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not envs.VLLM_ROCM_USE_ESDMAX_FP8_GEMM:
            return False, "requires VLLM_ROCM_USE_ESDMAX_FP8_GEMM=1"
        if not current_platform.is_rocm():
            return False, "requires ROCm"
        if not _is_gfx1201_r9700():
            return False, "requires AMD Radeon AI PRO R9700 gfx1201"

        loaded, reason = _load_extension()
        if not loaded:
            logger.warning_once(
                "EsdmaxRocmFp8BlockScaledMMKernel unavailable: %s. "
                "Falling back to the next FP8 block-scaled kernel.",
                reason,
            )
            return False, reason

        return True, None

    @classmethod
    def can_implement(
        cls, config: Fp8LinearLayerConfig
    ) -> tuple[bool, str | None]:
        can_implement, reason = super().can_implement(config)
        if not can_implement:
            return False, reason

        if config.activation_scale_ue8m0:
            # The fused quant+GEMM kernel computes plain (non power-of-two)
            # activation scales itself.
            return False, "UE8M0 activation scales are not supported"

        fp8_dtypes = {torch.float8_e4m3fn, current_platform.fp8_dtype()}
        if config.weight_quant_key.dtype not in fp8_dtypes:
            return False, f"unsupported weight dtype {config.weight_quant_key.dtype}"
        if config.activation_quant_key.dtype not in fp8_dtypes:
            return (
                False,
                f"unsupported activation dtype {config.activation_quant_key.dtype}",
            )

        if _debug_enabled():
            N, K = config.weight_shape
            activation_group_shape = config.activation_quant_key.scale.group_shape
            weight_group_shape = config.weight_quant_key.scale.group_shape
            logger.info(
                "ESDMAX candidate accepted by coarse gate "
                "N=%s,K=%s,activation_group_shape=%s,weight_group_shape=%s",
                N,
                K,
                activation_group_shape,
                weight_group_shape,
            )
        return True, None

    def __init__(self, config: Fp8LinearLayerConfig) -> None:
        super().__init__(config)
        self.use_triton = False
        self._fused_quant = _fused_quant_enabled()
        self._native_support_cache = {}
        self._debug_logged_shapes = set()
        N, K = config.weight_shape
        # Resolve the per-shape decode grid.x cap once, here, so the hot path
        # never does a dict lookup (host overhead gates single-stream decode).
        self._xb = _ESDMAX_XBLOCKS.get((int(N), int(K)), 0)
        # Handle for the opaque op to reach this layer's activation quantizer.
        self._qh = len(_QUANT_HANDLES)
        _QUANT_HANDLES.append((self.quant_fp8, self.use_triton))
        logger.debug(
            "Selected EsdmaxRocmFp8BlockScaledMMKernel for shape N=%s,K=%s xblocks=%s",
            N,
            K,
            self._xb,
        )

    _logged_layout_keys: set[tuple] = set()

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        params = self._get_layer_params(layer)
        weight_scale = params.block_scale
        activation_group_shape = self.config.activation_quant_key.scale.group_shape
        weight_group_shape = self.config.weight_quant_key.scale.group_shape
        key = (
            tuple(params.weight.shape),
            tuple(params.weight.stride()),
            params.weight.dtype,
            tuple(weight_scale.shape),
            tuple(weight_scale.stride()),
            activation_group_shape,
            weight_group_shape,
        )
        if key not in type(self)._logged_layout_keys:
            type(self)._logged_layout_keys.add(key)
            logger.info(
                "ESDMAX original vLLM FP8 weight layout "
                "B.shape=%s B.stride=%s B.is_contiguous=%s "
                "B.storage_offset=%s weight_scale.shape=%s "
                "weight_scale.stride=%s activation_group_shape=%s "
                "weight_group_shape=%s",
                tuple(params.weight.shape),
                tuple(params.weight.stride()),
                params.weight.is_contiguous(),
                params.weight.storage_offset(),
                tuple(weight_scale.shape),
                tuple(weight_scale.stride()),
                activation_group_shape,
                weight_group_shape,
            )
            logger.info(
                "ESDMAX FP8 cache initialized cached weight tensors: 0 "
                "packed blocks: 0 original_weight_bytes=%s "
                "packed_weight_bytes=0 scale_bytes=0 total_extra_cache_bytes=0",
                _tensor_bytes(params.weight),
            )
            if (
                params.weight.dim() == 2
                and params.weight.stride(1) == 1
                and params.weight.stride(0) >= params.weight.shape[1]
                and params.weight.stride(0) % 4 == 0
            ):
                logger.info(
                    "ESDMAX accepted padded row-major B layout "
                    "B.shape=%s B.stride=%s B.is_contiguous=%s",
                    tuple(params.weight.shape),
                    tuple(params.weight.stride()),
                    params.weight.is_contiguous(),
                )

    def _native_decode_op(self):
        return getattr(torch.ops.r9700_fp8, "block_scaled_gemm_fp8", None)

    def _native_prefill_op(self):
        return getattr(torch.ops.r9700_fp8, "block_scaled_gemm_fp8_prefill", None)

    def _native_fused_quant_op(self):
        return getattr(torch.ops.r9700_fp8, "block_scaled_quant_gemm_fp8", None)

    def _native_fused_quant_supports_op(self):
        return getattr(
            torch.ops.r9700_fp8, "supports_block_scaled_quant_gemm_fp8", None
        )

    def _native_supports_op(self, call_type: str):
        if call_type == "native_prefill":
            return getattr(
                torch.ops.r9700_fp8, "supports_block_scaled_gemm_fp8_prefill", None
            )
        return getattr(torch.ops.r9700_fp8, "supports_block_scaled_gemm_fp8", None)

    def _apply_fused_quant_gemm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        Bs: torch.Tensor,
        M: int,
        N: int,
        K: int,
        activation_group_shape: object,
        weight_group_shape: object,
    ) -> torch.Tensor | None:
        debug = _debug_enabled()
        dispatch_start = time.perf_counter() if debug else 0.0
        call_type = "native_fused_quant_gemm"
        if not _fused_quant_enabled():
            return None
        if M > 32:
            return None
        if A.dtype not in (torch.bfloat16, torch.float16):
            return None
        if not A.is_contiguous():
            return None
        fused_op = self._native_fused_quant_op()
        if fused_op is None:
            return None

        support_key = (
            "native_fused_quant_gemm",
            M,
            N,
            K,
            activation_group_shape.row,
            activation_group_shape.col,
            weight_group_shape.row,
            weight_group_shape.col,
            tuple(A.stride()),
            tuple(B.stride()),
            tuple(Bs.stride()),
            A.dtype,
        )
        support_result = self._native_support_cache.get(support_key)
        if support_result is None:
            supported = _supports_fused_quant(
                M,
                N,
                K,
                activation_group_shape.row,
                activation_group_shape.col,
                weight_group_shape.row,
                weight_group_shape.col,
            )
            support_result = (
                supported,
                None
                if supported
                else "native_fused_quant_gemm support predicate returned false",
            )
            self._native_support_cache[support_key] = support_result
        supported, unsupported_reason = support_result
        if not supported:
            if _debug_enabled():
                logger.info(
                    "ESDMAX fused quant GEMM unsupported M=%s,N=%s,K=%s: %s",
                    M,
                    N,
                    K,
                    unsupported_reason,
                )
            return None

        dispatch_log_key = (call_type, M, N, K, tuple(B.stride()))
        if debug and dispatch_log_key not in _DISPATCH_LOGGED_KEYS:
            _DISPATCH_LOGGED_KEYS.add(dispatch_log_key)
            logger.info(
                "ESDMAX DISPATCH shape=(%s,%s,%s) W_shape=%s B.stride=%s "
                "backend=%s",
                M,
                N,
                K,
                tuple(B.shape),
                tuple(B.stride()),
                call_type,
            )

        output = torch.empty((M, N), device=A.device, dtype=self.config.out_dtype)
        try:
            native_start = time.perf_counter() if debug else 0.0
            # Mutates `output` in place; returns nothing (schema `-> ()`).
            fused_op(
                A,
                B,
                Bs,
                output,
                M,
                N,
                K,
                activation_group_shape.row,
                activation_group_shape.col,
                weight_group_shape.row,
                weight_group_shape.col,
                B.stride(0),
                B.stride(1),
                self._xb,
            )
            _maybe_sync()
            native_elapsed_ms = (
                (time.perf_counter() - native_start) * 1000.0 if debug else 0.0
            )
        except (NotImplementedError, RuntimeError, ValueError) as exc:
            if _strict_native_enabled():
                raise RuntimeError(
                    "ESDMAX strict native fused quant failure: "
                    f"reason={exc} M={M} N={N} K={K} "
                    f"A.shape={tuple(A.shape)} A.stride={tuple(A.stride())} "
                    f"A.dtype={A.dtype} B.shape={tuple(B.shape)} "
                    f"B.stride={tuple(B.stride())} Bs.shape={tuple(Bs.shape)} "
                    f"Bs.stride={tuple(Bs.stride())}"
                ) from exc
            key = ("native_fused_quant_gemm", M, N, K, tuple(B.stride()))
            if key not in _FALLBACK_LOGGED_KEYS:
                _FALLBACK_LOGGED_KEYS.add(key)
                logger.warning(
                    "ESDMAX fallback: backend=fallback_quant_plus_gemm "
                    "reason=fused quant GEMM runtime exception: %s "
                    "shape=(%s,%s,%s) B.stride=%s",
                    exc,
                    M,
                    N,
                    K,
                    tuple(B.stride()),
                )
            return None

        debug_shape_key = (call_type, M, N, K, activation_group_shape, weight_group_shape)
        if debug and debug_shape_key not in self._debug_logged_shapes:
            self._debug_logged_shapes.add(debug_shape_key)
            dispatch_us = (time.perf_counter() - dispatch_start) * 1_000_000.0
            logger.info(
                "ESDMAX dispatch M=%s,N=%s,K=%s W_shape=%s backend=%s "
                "dispatch_us=%.1f native_launch=True native_launch_elapsed_ms=%.3f "
                "cache_hit=True",
                M,
                N,
                K,
                tuple(B.shape),
                call_type,
                dispatch_us,
                native_elapsed_ms,
            )
        return output

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: "torch.Tensor | QuantizedActivation",
        bias: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            # Pre-quantized activation from a fused producer: the generic
            # block path handles it (ESDMAX itself never requests one, see
            # input_quant_key).
            return super().apply_weights(layer, x, bias, **kwargs)

        out_dtype = self.config.out_dtype
        params = self._get_layer_params(layer)
        weight = params.weight
        weight_scale = params.block_scale
        input_scale = params.input_scale
        scale_up = params.input_scale_ub

        input_2d = x.view(-1, x.shape[-1])
        M = input_2d.shape[0]
        N, K = weight.shape
        output_shape = [*x.shape[:-1], N]

        activation_group_shape = self.config.activation_quant_key.scale.group_shape
        weight_group_shape = self.config.weight_quant_key.scale.group_shape

        if torch.compiler.is_compiling():
            # torch.compile-safe path: the M-dependent kernel dispatch lives in an
            # opaque custom op so Dynamo does not specialize the symbolic token
            # dim. Activation quant now happens inside that op, lazily -- the fused
            # decode kernel quantizes from input_2d itself, so decode runs no
            # separate quant kernel at all.
            output = torch.ops.esdmax.block_scaled_apply(
                input_2d,
                input_scale,
                scale_up,
                weight,
                weight_scale,
                activation_group_shape.row,
                activation_group_shape.col,
                weight_group_shape.row,
                weight_group_shape.col,
                out_dtype,
                self._fused_quant,
                self._xb,
                self._qh,
            )
        else:
            output = self._apply_fused_quant_gemm(
                input_2d,
                weight,
                weight_scale,
                M,
                N,
                K,
                activation_group_shape,
                weight_group_shape,
            )
            if output is None:
                q_input, input_scale = self.quant_fp8(
                    input_2d, input_scale, scale_up, use_triton=self.use_triton
                )
                output = self.apply_block_scaled_mm(
                    A=q_input,
                    B=weight,
                    As=input_scale,
                    Bs=weight_scale,
                )

        if bias is not None:
            output = output + bias

        return output.to(dtype=out_dtype).view(*output_shape)

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        debug = _debug_enabled()
        dispatch_start = time.perf_counter() if debug else 0.0
        N, K = B.shape
        M = A.numel() // K
        activation_group_shape = self.config.activation_quant_key.scale.group_shape
        weight_group_shape = self.config.weight_quant_key.scale.group_shape

        def fallback(reason: str) -> torch.Tensor:
            return _fallback_with_reason(
                reason,
                A,
                B,
                As,
                Bs,
                self.config.out_dtype,
                weight_group_shape,
                M,
                N,
                K,
            )

        if B.dim() != 2 or B.shape[0] != N or B.shape[1] != K:
            return fallback(f"unsupported B shape {tuple(B.shape)} for N={N},K={K}")
        if B.stride(1) != 1:
            return fallback(f"unsupported stride: B.stride(1)={B.stride(1)}")
        if B.stride(0) < K:
            return fallback(f"unsupported stride: B.stride(0)={B.stride(0)} < K={K}")
        if B.stride(0) % 4 != 0:
            return fallback(
                f"unsupported stride: B.stride(0)={B.stride(0)} not divisible by 4"
            )

        fp8_input_dtypes = {torch.uint8, torch.float8_e4m3fn}
        if A.dtype not in fp8_input_dtypes:
            return fallback(f"unsupported quantized A dtype {A.dtype}")

        call_type = "native_decode" if M <= 32 else "native_prefill"
        block_scaled_op = (
            self._native_decode_op() if call_type == "native_decode"
            else self._native_prefill_op()
        )
        if block_scaled_op is None:
            return fallback(f"{call_type} op unavailable")

        support_key = (
            call_type,
            M,
            N,
            K,
            activation_group_shape.row,
            activation_group_shape.col,
            weight_group_shape.row,
            weight_group_shape.col,
            tuple(A.stride()),
            tuple(B.stride()),
            tuple(As.stride()),
            tuple(Bs.stride()),
        )
        support_result = self._native_support_cache.get(support_key)
        if support_result is None:
            predicate = (
                _supports_prefill if call_type == "native_prefill" else _supports_decode
            )
            supported = predicate(
                M,
                N,
                K,
                activation_group_shape.row,
                activation_group_shape.col,
                weight_group_shape.row,
                weight_group_shape.col,
            )
            support_result = (
                supported,
                None if supported else f"{call_type} support predicate returned false",
            )
            self._native_support_cache[support_key] = support_result
        native_supported, unsupported_reason = support_result
        if not native_supported:
            return fallback(f"unsupported shape: {unsupported_reason}")

        dispatch_log_key = (call_type, M, N, K, tuple(B.stride()))
        if debug and dispatch_log_key not in _DISPATCH_LOGGED_KEYS:
            _DISPATCH_LOGGED_KEYS.add(dispatch_log_key)
            logger.info(
                "ESDMAX DISPATCH shape=(%s,%s,%s) W_shape=%s B.stride=%s "
                "backend=%s",
                M,
                N,
                K,
                tuple(B.shape),
                tuple(B.stride()),
                call_type,
            )

        try:
            native_start = time.perf_counter() if debug else 0.0
            output = torch.empty((M, N), device=A.device, dtype=self.config.out_dtype)
            # Mutates `output` in place; returns nothing (schema `-> ()`).
            block_scaled_op(
                A,
                B,
                As,
                Bs,
                output,
                M,
                N,
                K,
                activation_group_shape.row,
                activation_group_shape.col,
                weight_group_shape.row,
                weight_group_shape.col,
                B.stride(0),
                B.stride(1),
            )
            _maybe_sync()
            native_elapsed_ms = (
                (time.perf_counter() - native_start) * 1000.0 if debug else 0.0
            )
        except (NotImplementedError, RuntimeError, ValueError) as exc:
            return fallback(f"{call_type} runtime exception: {exc}")

        debug_shape_key = (call_type, M, N, K, activation_group_shape, weight_group_shape)
        if debug and debug_shape_key not in self._debug_logged_shapes:
            self._debug_logged_shapes.add(debug_shape_key)
            dispatch_us = (time.perf_counter() - dispatch_start) * 1_000_000.0
            logger.info(
                "ESDMAX dispatch M=%s,N=%s,K=%s W_shape=%s backend=%s "
                "dispatch_us=%.1f native_launch=True native_launch_elapsed_ms=%.3f "
                "cache_hit=True",
                M,
                N,
                K,
                tuple(B.shape),
                call_type,
                dispatch_us,
                native_elapsed_ms,
            )
        return output
