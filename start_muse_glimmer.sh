#!/usr/bin/env bash
# Muse Glimmer 1.5 30B INT4 (fractional_q4, W4A8) on 2x R9700 through the ESDMAX
# integer-WMMA kernels. Thin wrapper over start_vllm.sh: same ROCm/RCCL setup,
# model-specific defaults here. Every variable can be overridden from the env.
#   DRAFT_TOKENS=N   DFlash-2 draft length. The target verifies N+1 tokens per
#                    step while about 3 are accepted, so short drafts win:
#                    5 (default) is within 2% of the best single stream, 3 is
#                    the fastest for 8 streams, 0 turns the drafter off.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODEL="${MODEL:-meta-models/Muse-Glimmer-1.5-30B-INT4}"
export REASONING_PARSER="${REASONING_PARSER:-muse_glimmer}"
export TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-muse_glimmer}"
# Model card: temperature 1.0, top_p 0.95, top_k 64; reasoning effort is one of
# low / medium / high / xhigh.
export GEN_CONFIG_OVERRIDE="${GEN_CONFIG_OVERRIDE:-{\"temperature\":1.0,\"top_p\":0.95,\"top_k\":64}}"
export REASONING_EFFORT="${REASONING_EFFORT:-medium}"
export SPEC_TOKENS=0   # the Qwen MTP head does not apply; DFlash-2 is set below
# The drafter is W4A16. Feeding it INT8 activations as well moves it onto the
# integer kernel (107 -> 122 tok/s single stream, acceptance unchanged); drafts
# are verified by the target either way. Set to 0 for the exact W4A16 drafter.
export ESDMAX_FQ4_W4A16_ON_INT8="${ESDMAX_FQ4_W4A16_ON_INT8:-1}"

DRAFT_MODEL="${DRAFT_MODEL:-meta-models/Muse-Glimmer-1.5-30B-INT4-assistant}"
DRAFT_TOKENS="${DRAFT_TOKENS:-5}"
EXTRA=()
if [ "$DRAFT_TOKENS" -gt 0 ]; then
    EXTRA+=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT_MODEL\",\"num_speculative_tokens\":$DRAFT_TOKENS}")
fi
# Capture a decode graph for every request count. vLLM's default grid skips 5, which
# pads 5 requests to 6: 36 tokens, past the 32 the fast FP8 decode kernel takes.
DECODE_SIZES="${DECODE_SIZES:-$(seq -s, "${MAX_NUM_SEQS:-8}")}"
EXTRA+=("-cc.decode_cudagraph_capture_request_sizes=[$DECODE_SIZES]")

exec "$HERE/start_vllm.sh" "${EXTRA[@]}" "$@"
