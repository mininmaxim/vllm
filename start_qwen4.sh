#!/usr/bin/env bash
# Qwen4-35B-A3B FP8 (MoE) on 2x R9700. Thin wrapper over start_vllm.sh: same
# ROCm/RCCL setup and ESDMAX kernels, model-specific defaults here. Every
# variable can be overridden from the env.
#   MTP_TOKENS=0   disable MTP speculative decoding
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODEL="${MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
export REASONING_PARSER="${REASONING_PARSER:-qwen4}"
export TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-qwen4}"
# Model card, thinking mode: temperature 1.0, top_p 0.95, top_k 20; reasoning
# effort xhigh / high / low / off (start_vllm.sh's default, medium, is not valid here).
export GEN_CONFIG_OVERRIDE="${GEN_CONFIG_OVERRIDE:-{\"temperature\":1.0,\"top_p\":0.95,\"top_k\":20}}"
export REASONING_EFFORT="${REASONING_EFFORT:-high}"
export SPEC_TOKENS=0   # start_vllm.sh's flag selects the Qwen3.5 MTP method

MTP_TOKENS="${MTP_TOKENS:-3}"
# DFlash-2 drafter instead of the built-in MTP head, e.g.
#   DRAFT_MODEL=RadixArk/Qwen4-35B-A3B-Dflash2   (block size 8 -> DRAFT_TOKENS=7)
DRAFT_MODEL="${DRAFT_MODEL:-}"
DRAFT_TOKENS="${DRAFT_TOKENS:-7}"
# Which target hidden state the drafter taps (hc_mean / hc_mix); the checkpoint's
# config does not say, and vLLM refuses to guess.
DRAFT_AUX="${DRAFT_AUX:-hc_mean}"
# The chat encoder (tokenization_qwen4.py / encoding_qwen4.py) ships with the
# checkpoint; without it /v1/chat/completions is rejected.
EXTRA=(--trust-remote-code)
if [ -n "$DRAFT_MODEL" ]; then
    EXTRA+=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT_MODEL\",\"num_speculative_tokens\":$DRAFT_TOKENS}")
    EXTRA+=(--hf-overrides "{\"aux_hidden_state\":\"$DRAFT_AUX\"}")
elif [ "$MTP_TOKENS" -gt 0 ]; then
    EXTRA+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP_TOKENS}")
fi
exec "$HERE/start_vllm.sh" "${EXTRA[@]}" "$@"
