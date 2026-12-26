#!/usr/bin/env bash
# Muse Glimmer 1.5 30B FP8 on 2x R9700, the closest of our builds to the BF16
# original. Thin wrapper over start_muse_glimmer.sh: same drafter, parsers and
# sampling. Every variable can be overridden from the env.
#   MAX_MODEL_LEN    at most about 495,000 tokens fit next to the weights; 400,000
#                    leaves room for a second, shorter conversation.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MODEL="${MODEL:-Firworks/Muse-Glimmer-1.5-30B-fp8}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-400000}"
export REASONING_EFFORT="${REASONING_EFFORT:-xhigh}"
exec "$HERE/start_muse_glimmer.sh" "$@"
