# Models we run on 2x Radeon AI PRO R9700

One launch script per model. All of them go through `start_vllm.sh`, which holds the
ROCm / RCCL settings this machine needs and turns on the ESDMAX kernels.

| Model | Script | Use it for | Default context |
|---|---|---|---|
| [Muse Glimmer 1.5 30B FP8](https://huggingface.co/Firworks/Muse-Glimmer-1.5-30B-fp8) | `./start_muse_glimmer_fp8.sh` | best accuracy of the two Muse builds | 400,000 |
| [Muse Glimmer 1.5 30B INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) | `./start_muse_glimmer.sh` | speed, or the full 1M context | 262,144 |
| [Qwen3.8 27B FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) | `./start_vllm.sh` | dense Qwen, tool calling | 262,144 |
| [Qwen4 35B-A3B FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (MoE) | `./start_qwen4.sh` | the fastest of the four | 262,144 |

Each server takes both cards, so run one at a time.

## Speed

Total tok/s over all streams, both cards, speculative decoding on.

| Model | 1 stream | 4 streams | 8 streams | Measured |
|---|---|---|---|---|
| Muse FP8 | 70 | 228 | 276 | 2026-12-26 |
| Muse INT4 | 124 | 394 | 526 | 2026-12-19/20 |
| Qwen3.8 FP8 | 66 | 191 | 218 | 2026-12-19 |
| Qwen4 MoE FP8 | 153 | 453 | 686 | 2026-12-19/20 |

- Speed depends on the text, because it sets how many drafted tokens are accepted. Muse
  FP8 was measured with a different set of prompts from the other three.
- The December 19/20 rows predate the low-CPU settings, which may cost a few percent,
  and the faster FP8 kernel for 17-32 tokens per step, which should help Qwen3.8 at 5-8
  streams. Neither has been re-measured on those models.
- The raw output of the INT4 and Qwen4 runs was not kept, only these totals.
- Muse FP8 at 3 and 5 streams: 180 and 272.

## Muse: FP8 or INT4

Loss against the BF16 original, predicting the next token on the same texts:

| Build | Extra loss, nats per token | Same top token as BF16 |
|---|---|---|
| FP8 | 0.003 | 97.8% |
| INT4 | 0.019 | 92.9% |

| Build | KV cache, both cards | Longest single request |
|---|---|---|
| FP8 | about 496,000 tokens | about 495,000 |
| INT4 | about 1,740,000 tokens | 1,048,576 (the model's limit) |

A first read of a long text is slow: 385,000 tokens took 5 min 19 s on FP8. Follow-up
questions on the same text start in about half a second while it stays in the cache.

## Setup

Tested with Ubuntu 26.04, ROCm 10.2, Python 3.14 and torch 2.16+rocm10.2. The scripts
default to our paths; set `VENV` and `KERNEL_DIR` to yours.

1. Build the kernels from [esdmax-r9700-fp8](https://github.com/mininmaxim/esdmax-r9700-fp8)
   (its README has the ROCm variables the build needs):

   ```bash
   git clone https://github.com/mininmaxim/esdmax-r9700-fp8
   cd esdmax-r9700-fp8
   python setup.py build_ext --build-lib py314 --build-temp build/temp-py314
   ```

2. Install this fork into a venv that already has the ROCm build of torch:

   ```bash
   git clone https://github.com/mininmaxim/vllm -b main
   cd vllm
   VLLM_TARGET_DEVICE=rocm pip install --no-build-isolation --no-deps -e .
   ```

   `--no-deps` leaves vLLM's Python requirements to you. If you install them from the
   requirements files, reinstall `triton-rocm` with `--no-deps` afterwards: they pull in
   the CUDA `triton` over it.

3. Start a model:

   ```bash
   VENV=/path/to/venv KERNEL_DIR=/path/to/esdmax-r9700-fp8/py314 ./start_muse_glimmer_fp8.sh
   ```

The first start downloads the model and takes several minutes. Later
starts of Muse reuse the compile cache in `~/.cache/vllm`.

## Common launches

```bash
# Muse FP8, lighter reasoning, shorter context
REASONING_EFFORT=medium MAX_MODEL_LEN=200000 ./start_muse_glimmer_fp8.sh

# Muse INT4 with the full 1M context
MAX_MODEL_LEN=1048576 ./start_muse_glimmer.sh

# Muse INT4 for 8 parallel streams: a shorter draft gives 662 tok/s instead of 526
DRAFT_TOKENS=3 ./start_muse_glimmer.sh

# Qwen4 with a 400K context
MAX_MODEL_LEN=400000 ./start_qwen4.sh

# Model already downloaded: do not contact Hugging Face
HF_HUB_OFFLINE=1 ./start_muse_glimmer_fp8.sh

# Keep it running after the terminal closes
setsid nohup ./start_muse_glimmer_fp8.sh > vllm.log 2>&1 < /dev/null &
```

## Settings

Environment variables; anything after the script name goes to vLLM unchanged.

| Variable | Default | Meaning |
|---|---|---|
| `MODEL` | per script | Hugging Face id or local path |
| `PORT` | 8000 | |
| `MAX_MODEL_LEN` | see the first table | context limit per request |
| `MAX_NUM_SEQS` | 8 | requests processed at once |
| `REASONING_EFFORT` | Muse FP8 `xhigh`, Muse INT4 and Qwen3.8 `medium`, Qwen4 `high` | default for requests that do not set it |
| `DRAFT_TOKENS` | 5 (Muse) | DFlash-2 draft length, 0 turns it off |
| `SPEC_TOKENS` | 3 (Qwen3.8) | MTP draft length, 0 turns it off |
| `MTP_TOKENS` | 3 (Qwen4) | the same for Qwen4 |
| `GPU_MEM_UTIL` | 0.92 | share of each card's memory vLLM may use |
| `COMPILE` | 1 | 0 skips `torch.compile`. Muse only: vLLM itself turns it off for both Qwen models |
| `HSA_TOOLS_DISABLE_REGISTER` | 1 | set 0 to profile with rocprofv3; costs a busy core per card |

Reasoning levels a request may ask for: Muse `low`, `medium`, `high`, `xhigh` (`none` and
`minimal` return HTTP 400); Qwen4 `off`, `low`, `high`, `xhigh`.

`start_qwen4.sh` passes `--trust-remote-code`, because the chat encoder ships with the
model: that runs Python code from the model repository.

## Connecting a client

| | |
|---|---|
| Base URL | `http://<server address>:8000/v1` |
| API | OpenAI Chat Completions |
| Model name | the Hugging Face id, e.g. `Firworks/Muse-Glimmer-1.5-30B-fp8` |

```bash
curl http://localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "Firworks/Muse-Glimmer-1.5-30B-fp8",
  "messages": [{"role": "user", "content": "Compute 17*23."}],
  "reasoning_effort": "low"
}'
```

The server listens on every network interface and has no password. Add `--api-key <key>`
after the script name if others can reach the machine.

## When something is wrong

- **Is it up?** `curl http://localhost:8000/health` returns 200 once the model is loaded.
- **Slow?** Look for `ESDMAX fallback` in the log. In compiled mode some fallbacks are
  silent, so also try `COMPILE=0 ESDMAX_STRICT_NATIVE=1`, which stops on the first one.
- **Out of memory at start?** Lower `MAX_MODEL_LEN`, and check that no other server is
  holding the cards.

How the kernels work and how they were tuned: [`ESDMAX_KERNEL_README.md`](ESDMAX_KERNEL_README.md)
and the [kernel repository](https://github.com/mininmaxim/esdmax-r9700-fp8).
