#!/usr/bin/env bash
# Start the vLLM OpenAI server for Qwen3.6-27B-FP8 on 2x AMD R9700 (gfx1201)
# with the ESDMAX FP8 kernels + MTP speculative decoding.
# Verified: ~55 tok/s single stream (MTP), ~188 tok/s aggregate at 8 concurrent.
#
# Usage:
#   ./start_vllm.sh                 # run with defaults (MTP on)
#   PORT=8001 ./start_vllm.sh       # override any KNOB below via env
#   SPEC_TOKENS=0 ./start_vllm.sh   # disable MTP (plain decode, 26.5 tok/s)
#   ./start_vllm.sh --max-model-len 4096   # extra args are appended to vllm serve
#
# Overridable knobs (env):
#   MODEL, PORT, TP, MAX_MODEL_LEN, MAX_NUM_SEQS, MAX_BATCHED_TOKENS,
#   GPU_MEM_UTIL, SPEC_TOKENS, KERNEL_DIR, VENV
set -euo pipefail

# ---- knobs -----------------------------------------------------------------
MODEL="${MODEL:-Qwen/Qwen3.6-27B-FP8}"
PORT="${PORT:-8000}"
TP="${TP:-2}"
# Model's full context (256K). vLLM allocates KV cache on demand per actual
# sequence length, so a large cap costs nothing for short requests -- they still
# batch normally (verified: 4 concurrent short reqs = 150 tok/s at this setting).
# The box fits it (366k-token KV cache, 1.4x concurrency at full length). Lower it
# if your GPUs have less memory and vLLM reports the max seq len exceeds the cache.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
# MTP multi-token prediction: draft this many tokens/step. The checkpoint ships
# one MTP layer; k=3 measured best single-stream (55 tok/s, ~98% acceptance).
# It is lossless at temperature 0 -- the target model verifies every token.
# Set SPEC_TOKENS=0 to disable.
SPEC_TOKENS="${SPEC_TOKENS:-3}"
# Give the scheduler headroom for the extra draft-token slots (silences the
# max_num_scheduled_tokens warning and helps prefill chunks).
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-8192}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"
KERNEL_DIR="${KERNEL_DIR:-/opt/ai/tests/kernels/gfx1201}"
VENV="${VENV:-/opt/ai/pvenv}"

PY="$VENV/bin/python3"
[ -x "$PY" ] || { echo "error: python not found at $PY (set VENV=...)" >&2; exit 1; }
[ -d "$KERNEL_DIR" ] || { echo "error: kernel dir not found: $KERNEL_DIR" >&2; exit 1; }
if ! ls "$KERNEL_DIR"/r9700_fp8_gfx1201*.so >/dev/null 2>&1; then
    echo "error: no built kernel (.so) in $KERNEL_DIR." >&2
    echo "       build it: (cd $KERNEL_DIR && $PY setup.py build_ext --inplace)" >&2
    exit 1
fi

# ---- device / ROCm ---------------------------------------------------------
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1}"
export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0,1}"
export GPU_MAX_HW_QUEUES=1        # serialize HW queues (deadlock avoidance)
export NCCL_PROTO=Simple          # avoids the TP all-reduce deadlock on this box

# Zero-risk ROCm launch/load tweaks. Measured to NOT change decode throughput
# here (the decode path is a captured cudagraph, so there is no per-op launch
# left to accelerate), but they help prefill / uncaptured ops and model load,
# with no downside. Do NOT add PYTORCH_TUNABLEOP or HSA_OVERRIDE_GFX_VERSION --
# see notes at the bottom of this file.
export HIP_FORCE_DEV_KERNARG="${HIP_FORCE_DEV_KERNARG:-1}"
export SAFETENSORS_FAST_GPU="${SAFETENSORS_FAST_GPU:-1}"

# ---- AITER: keep unified attention OFF -------------------------------------
# gfx1201's AITER unified-attention Triton kernel needs 66048 B LDS vs the
# 65536 B hardware limit at head_dim=256; it survives eager but crashes under
# cudagraph capture. Measured to cost nothing at decode, so leave it off.
export VLLM_ROCM_USE_AITER=1
export VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION="${VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION:-0}"
export VLLM_USE_AITER_SAMPLER=0
export VLLM_ROCM_USE_SIMPLE_DEADLOCK_AVOIDANCE=1
unset  VLLM_ROCM_USE_AITER_DEADLOCK_AVOIDANCE 2>/dev/null || true
export VLLM_ROCM_USE_AITER_LINEAR=0
export VLLM_ROCM_USE_AITER_MOE=0
export VLLM_ROCM_USE_AITER_MHA=0
export VLLM_ROCM_USE_AITER_MLA=0
export VLLM_ROCM_USE_AITER_FP8BMM=0
export VLLM_ROCM_USE_AITER_FP4BMM=0
export VLLM_ROCM_USE_AITER_TRITON_GEMM=0
export VLLM_ROCM_USE_AITER_RMSNORM=0
export VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT=0

# ---- ESDMAX FP8 kernels ----------------------------------------------------
export VLLM_ROCM_USE_ESDMAX_FP8_GEMM=1
export ESDMAX_FP8_KERNEL_DIR="$KERNEL_DIR"
export ESDMAX_FP8_FUSED_QUANT="${ESDMAX_FP8_FUSED_QUANT:-1}"  # fused quant+GEMM decode
# ESDMAX_FP8_XBLOCKS (default 32) and ESDMAX_FP8_SPLITK_WGS (default 256) are the
# GEMM occupancy knobs; leave unset to use the tuned defaults baked into the .so.
export ESDMAX_FP8_DEBUG=0
export ESDMAX_FP8_SYNC_DEBUG=0
export ESDMAX_PROFILE=0

# MTP speculative decoding (lossless at temp 0). Off when SPEC_TOKENS=0.
SPEC_ARGS=()
if [ "$SPEC_TOKENS" -gt 0 ] 2>/dev/null; then
    SPEC_ARGS=(--speculative-config "{\"method\":\"qwen3_5_mtp\",\"num_speculative_tokens\":$SPEC_TOKENS}")
    echo "MTP speculative decoding ON: num_speculative_tokens=$SPEC_TOKENS"
fi

echo "starting vLLM: model=$MODEL port=$PORT tp=$TP max_len=$MAX_MODEL_LEN kernels=$KERNEL_DIR"

# Compilation mode. COMPILE=1 (default) runs full torch.compile + piecewise/full
# cudagraphs; the ESDMAX backend is now compile-traceable (M-dependent dispatch is
# behind an opaque custom op), which fuses the eager glue around the GEMM and lifts
# single-stream decode 26.5 -> 30.3 (no MTP) / 55 -> ~67 (MTP). First start pays a
# one-time ~5 min compile; it is cached under ~/.cache/vllm/torch_compile_cache, so
# later starts with the same shapes are fast. Set COMPILE=0 to fall back to the old
# eager path (-cc.mode=none + FULL_DECODE_ONLY) if a config ever fails to compile.
COMPILE="${COMPILE:-1}"
if [ "$COMPILE" = "1" ]; then
    CC_ARGS=(-cc.mode=3 -cc.cudagraph_mode=FULL_AND_PIECEWISE)
else
    CC_ARGS=(-cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY)
fi
echo "compilation: COMPILE=$COMPILE (${CC_ARGS[*]})"

exec "$PY" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --port "$PORT" \
    --tensor-parallel-size "$TP" \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    "${CC_ARGS[@]}" \
    "${SPEC_ARGS[@]}" \
    "$@"

# ---------------------------------------------------------------------------
# RDNA4 / gfx1201 tweaks intentionally NOT set here, and why:
#
#   PYTORCH_TUNABLEOP_ENABLED=1 -- community guides push this for RDNA4, but it
#     tunes torch/hipBLAS GEMMs. Our decode linear path is entirely ESDMAX
#     custom kernels, which bypass hipBLAS, so TunableOp has almost nothing to
#     tune here. It also adds large startup tuning cost and allocates during
#     capture, which risks the decode cudagraph. The reason others need it --
#     the silent FP8->FP32 fallback on gfx1201 -- is exactly what the ESDMAX
#     kernels already fix.
#
#   HSA_OVERRIDE_GFX_VERSION=12.0.1 -- forces ROCm to treat the card as gfx1201
#     when it is not natively detected. This ROCm (7.2) detects the R9700
#     natively; overriding it can BREAK the ESDMAX is_gfx1201_r9700() gate and
#     silently drop us to the Triton fallback. Leave unset.
#
#   NCCL_MIN_NCHANNELS=112 -- an MI300X/MI325X recommendation. Our TP=2
#     all-reduces are ~10 KB and already only ~3 ms/token; more channels do not
#     help two GPUs and can hurt under NCCL_PROTO=Simple.
#
#   TORCH_BLAS_PREFER_HIPBLASLT=1 -- harmless but measured neutral, same reason
#     as TunableOp (we bypass BLAS in the hot path). Add it if you later run a
#     non-ESDMAX / BLAS-heavy config.
# ---------------------------------------------------------------------------
