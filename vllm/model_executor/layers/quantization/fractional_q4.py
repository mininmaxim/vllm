# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed INT4 weights with a fractional zero point (Muse Glimmer 1.5 INT4).

Per module the checkpoint stores `weight_packed` (uint8 `[N, K/2]`, low nibble
= even column), and fp16 `weight_scale` / `weight_offset` (`[N, K/group]`):
`w = (q + offset) * scale`. The language model is trained with dynamic
per-token symmetric INT8 activations (W4A8); its drafter is W4A16.

On an R9700 (gfx1201) with the ESDMAX extension the W4A8 linears run on the
integer WMMA straight from the packed codes. Anywhere else, and for W4A16, the
weights are dequantized once at load.
"""

import os
from collections.abc import Iterable
from functools import lru_cache
from typing import Any

import torch
import torch.nn.functional as F

from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)
from vllm.model_executor.utils import replace_parameter, set_weight_attrs
from vllm.platforms import current_platform

logger = init_logger(__name__)

# Vision encoder groups (post-training quantized, see packed_quant_config.json).
_VISION_GROUP = 32
# Linears a fractional_q4 checkpoint keeps in bf16.
_UNQUANTIZED = ("vision", "kernel_projection", "hidden_projection")
# One wave of the native kernel owns 16 output rows; it is built for groups of 256.
_TILE_N = 16
_NATIVE_GROUP = 256
# Rows dequantized at once when a whole weight is expanded at load.
_DEQUANT_ROWS = 2048
# Run W4A16 modules (the drafter) with INT8 activations too, so they also use
# the integer kernel instead of dequantized weights.
_W4A16_ON_INT8 = os.getenv("ESDMAX_FQ4_W4A16_ON_INT8", "0") == "1"


def _unpack(packed: torch.Tensor) -> torch.Tensor:
    return torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(-2)


def _dequantize(
    packed: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    group: int,
    dtype: torch.dtype,
    shift_is_offset: bool = True,
) -> torch.Tensor:
    """`(q + shift) * scale` (zero point) or `q * scale + shift` (minimum)."""
    q = _unpack(packed).float().unflatten(-1, (-1, group))
    scale, shift = scale.float().unsqueeze(-1), shift.float().unsqueeze(-1)
    w = (q + shift) * scale if shift_is_offset else q * scale + shift
    return w.flatten(-2).to(dtype)


def _dequantize_weight(
    packed: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    group: int,
    dtype: torch.dtype,
    shift_is_offset: bool = True,
) -> torch.Tensor:
    """`_dequantize` of a whole `[N, K/2]` weight, a slab of rows at a time so
    the fp32 intermediates stay small next to an almost full device."""
    out = packed.new_empty((packed.shape[0], packed.shape[1] * 2), dtype=dtype)
    for i in range(0, packed.shape[0], _DEQUANT_ROWS):
        rows = slice(i, i + _DEQUANT_ROWS)
        out[rows] = _dequantize(
            packed[rows], scale[rows], shift[rows], group, dtype, shift_is_offset
        )
    return out


def _quantize_act(x: torch.Tensor) -> torch.Tensor:
    """Dynamic per-token symmetric INT8, returned dequantized."""
    xf = x.float()
    scale = (xf.abs().amax(-1, keepdim=True) / 127.0).clamp_min(2.0**-24)
    scale = scale.to(torch.float16).float()
    return (torch.round(xf / scale).clamp_(-127, 127) * scale).to(x.dtype)


@lru_cache(maxsize=1)
def _native_available() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.model_executor.kernels.linear.fp8.esdmax import (
        _is_gfx1201_r9700,
        _load_extension,
    )

    if not (_is_gfx1201_r9700() and _load_extension()[0]):
        return False
    return hasattr(torch.ops, "r9700_int4")


@torch.library.custom_op("esdmax::fractional_q4_linear", mutates_args=())
def _native_linear(
    x: torch.Tensor, w: torch.Tensor, so: torch.Tensor, n: int
) -> torch.Tensor:
    k = x.shape[-1]
    x2 = x.reshape(-1, k).contiguous()
    out = x2.new_empty((x2.shape[0], n))
    torch.ops.r9700_int4.fq4_linear(x2, w, so, out, n, k, 0)
    return out.view(*x.shape[:-1], n)


@_native_linear.register_fake
def _(x: torch.Tensor, w: torch.Tensor, so: torch.Tensor, n: int) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], n))


def _to_tile_layout(
    packed: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-major tensors to the layout the native kernel streams: per 16-row
    tile and 32-column chunk, the 8 bytes each of the 32 lanes loads."""
    n, half_k = packed.shape
    w = packed.view(n // _TILE_N, _TILE_N, half_k // 16, 2, 8).permute(0, 2, 3, 1, 4)
    so = torch.stack((scale, offset), dim=-1).view(n // _TILE_N, _TILE_N, -1, 2)
    return w.reshape(n, half_k), so.permute(0, 2, 3, 1).contiguous()


def _packed_params(
    layer: torch.nn.Module, rows: int, cols: int, group: int, loader: Any
) -> None:
    layer.register_parameter(
        "weight_packed",
        PackedvLLMParameter(
            data=torch.empty(rows, cols // 2, dtype=torch.uint8),
            input_dim=1,
            output_dim=0,
            packed_dim=1,
            packed_factor=2,
            weight_loader=loader,
        ),
    )
    for name in ("weight_scale", "weight_offset"):
        param = GroupQuantScaleParameter(
            data=torch.empty(rows, cols // group, dtype=torch.float16),
            input_dim=1,
            output_dim=0,
            weight_loader=loader,
        )
        layer.register_parameter(name, param)


@register_weight_loader_v2_supported_method
class FractionalQ4LinearMethod(LinearMethodBase):
    def __init__(self, quant_config: "FractionalQ4Config"):
        self.quant_config = quant_config
        native = quant_config.group_size == _NATIVE_GROUP and _native_available()
        self.act_int8 = quant_config.act_int8 or (_W4A16_ON_INT8 and native)
        self.native = self.act_int8 and native
        logger.info_once(
            "fractional_q4 linears (INT8 activations: %s): %s",
            self.act_int8,
            "R9700 integer WMMA kernel" if self.native else "dequantized weights",
        )

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        group = self.quant_config.group_size
        rows = sum(output_partition_sizes)
        if input_size_per_partition % group:
            raise ValueError(
                f"fractional_q4 needs the per-rank input size "
                f"({input_size_per_partition}) to be a multiple of {group}"
            )
        self.native = self.native and rows % _TILE_N == 0
        layer.params_dtype = params_dtype
        _packed_params(
            layer,
            rows,
            input_size_per_partition,
            group,
            extra_weight_attrs.get("weight_loader"),
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        packed, scale, offset = (
            layer.weight_packed.data,
            layer.weight_scale.data,
            layer.weight_offset.data,
        )
        if self.native:
            tiles, so = _to_tile_layout(packed, scale, offset)
            replace_parameter(layer, "weight_packed", tiles)
            replace_parameter(layer, "weight_scale", so)
        else:
            weight = _dequantize_weight(
                packed, scale, offset, self.quant_config.group_size, layer.params_dtype
            )
            layer.weight = torch.nn.Parameter(weight, requires_grad=False)
            del layer.weight_packed, layer.weight_scale
        del layer.weight_offset

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.native:
            if self.act_int8:
                x = _quantize_act(x)
            return F.linear(x, layer.weight, bias)
        out = _native_linear(
            x, layer.weight_packed, layer.weight_scale, layer.weight_packed.shape[0]
        )
        return out if bias is None else out + bias


class FractionalQ4EmbeddingMethod(QuantizeMethodBase):
    """Gathers the packed rows and dequantizes only those."""

    def __init__(self, quant_config: "FractionalQ4Config"):
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        group = self.quant_config.group_size
        rows = sum(output_partition_sizes)
        shapes = {
            "weight_packed": ((rows, input_size_per_partition // 2), torch.uint8),
            "weight_scale": ((rows, input_size_per_partition // group), torch.float16),
            "weight_offset": ((rows, input_size_per_partition // group), torch.float16),
        }
        for name, (shape, dtype) in shapes.items():
            param = torch.nn.Parameter(
                torch.empty(shape, dtype=dtype), requires_grad=False
            )
            set_weight_attrs(param, {"output_dim": 0, **extra_weight_attrs})
            layer.register_parameter(name, param)
        layer.output_dtype = params_dtype

    def apply(self, layer, x, bias=None):
        raise NotImplementedError("fractional_q4 embeddings cannot be an LM head")

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return _dequantize(
            layer.weight_packed[input_],
            layer.weight_scale[input_],
            layer.weight_offset[input_],
            self.quant_config.group_size,
            layer.output_dtype,
        )


class FractionalQ4Config(QuantizationConfig):
    def __init__(self, group_size: int = 256):
        super().__init__()
        self.group_size = group_size
        # Only the Muse Glimmer language model is trained with INT8 activations.
        self.act_int8 = False

    def __repr__(self) -> str:
        return (
            f"FractionalQ4Config(group_size={self.group_size}, "
            f"act_int8={self.act_int8})"
        )

    def get_name(self) -> str:
        return "fractional_q4"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 60

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FractionalQ4Config":
        if config.get("bits", 4) != 4 or config.get("format", "packed") != "packed":
            raise ValueError(f"Unsupported fractional_q4 config: {config}")
        return cls(group_size=config.get("group_size", 256))

    def maybe_update_config(self, model_name, hf_config=None, revision=None):
        self.act_int8 = getattr(hf_config, "model_type", None) == "muse_glimmer"

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase) and any(n in prefix for n in _UNQUANTIZED):
            return UnquantizedLinearMethod()
        if isinstance(layer, (LinearBase, ParallelLMHead)):
            return FractionalQ4LinearMethod(self)
        if isinstance(layer, VocabParallelEmbedding):
            return FractionalQ4EmbeddingMethod(self)
        return None

    @staticmethod
    def dense_vision_weights(
        weights: Iterable[tuple[str, torch.Tensor]], dtype: torch.dtype
    ) -> Iterable[tuple[str, torch.Tensor]]:
        """Dequantize the vision encoder (INT4 affine and INT8 symmetric, group
        32) on the fly, so it loads as an unquantized tower."""
        pending: dict[str, dict[str, torch.Tensor]] = {}
        for name, tensor in weights:
            module, _, leaf = name.rpartition(".")
            quantized = leaf.startswith("weight_") or tensor.dtype == torch.int8
            if "vision_tower" not in name or not quantized:
                yield name, tensor
                continue
            parts = pending.setdefault(module, {})
            parts[leaf] = tensor
            if {"weight_packed", "weight_scale", "weight_min"} <= parts.keys():
                weight = _dequantize_weight(
                    parts["weight_packed"],
                    parts["weight_scale"],
                    parts["weight_min"],
                    _VISION_GROUP,
                    dtype,
                    shift_is_offset=False,
                )
            elif {"weight", "weight_scale"} <= parts.keys():
                q = parts["weight"].float().unflatten(-1, (-1, _VISION_GROUP))
                weight = q * parts["weight_scale"].float().unsqueeze(-1)
                weight = weight.flatten(-2).to(dtype)
            else:
                continue
            del pending[module]
            yield f"{module}.weight", weight
        if pending:
            raise ValueError(f"Incomplete quantized vision modules: {list(pending)}")
