# ESDMAX — FP8 inference for AMD Radeon AI PRO R9700 (RDNA4 / gfx1201)

> **Running a model?** Launch scripts, settings and current speeds are in
> [`ESDMAX_MODELS.md`](ESDMAX_MODELS.md). The figures below are from the first version
> of the kernel.

This fork of vLLM adds a working **FP8
block-scaled GEMM backend** for the AMD Radeon AI PRO R9700 (gfx1201, RDNA4).
Stock vLLM has no FP8 kernel for this card and silently falls back to Triton /
FP32, giving ~6–7 tok/s. With the custom kernels + MTP + batching this reaches
**55 tok/s single stream** and **~188 tok/s aggregate** on 2× R9700.

The GPU kernels themselves live in a separate repo:

> **Kernels + build + tests:** https://github.com/mininmaxim/esdmax-r9700-fp8

This vLLM fork provides the integration (`EsdmaxRocmFp8BlockScaledMMKernel`),
which loads the compiled kernel from `ESDMAX_FP8_KERNEL_DIR` at runtime.

---

## Results (Qwen3.6-27B-FP8, 2× R9700, ROCm 7.2)

| stage | tok/s |
|---|---:|
| Stock vLLM (FP8 → Triton/FP32 fallback) | 6–7 |
| + wave-parallel scale reduction | 11.4 |
| + decode CUDA graphs | 15.2 |
| + split-K | 21.2 |
| + hoisted scales / continuous K pipeline / N grid-stride | **26.5** |
| + torch.compile (fuses the eager glue around the GEMM) | **30.3** |
| + MTP speculative decoding (single stream, eager) | **55** |
| + torch.compile **and** MTP (single stream) | **~67** |
| + 8 concurrent requests (with MTP) | **~188 agg** |
| bandwidth roofline (13.44 GB/GPU/token @ 580 GB/s) | 43.2 |
| for reference: llama.cpp Q8 on the same box | 16 |

torch.compile is now the default (`COMPILE=1` in `start_vllm.sh`). The backend's
M-dependent dispatch lives behind an opaque custom op, so Dynamo no longer
specializes the token dim; the win is fusing the ~9.7 ms/token of eager glue
*outside* the GEMM, not the kernel. Single-stream decode is memory-bandwidth
bound, so this is close to the practical wall — the remaining gains are MTP and
batching, not the linear kernel.

- **Prefill:** a 570-token prompt went 404 → 1242 tok/s (ragged-M fix).
- **Concurrency** scales near-linearly (memory-bound: weights read once per
  batch): 1×→26, 2×→51, 4×→96, 8×→164 tok/s aggregate (base, no MTP).
- **MTP is lossless** at temperature 0 — the target model verifies every drafted
  token. ~98% draft acceptance.

Full write-up of the engineering (including the wrong turns): see
[`summary.md`](summary.md).

---

## What this branch changes

| file | change |
|---|---|
| `vllm/model_executor/kernels/linear/fp8/esdmax.py` | the FP8 backend; M-dependent dispatch wrapped in the opaque `esdmax::block_scaled_apply` custom op so it is torch.compile-traceable (eager path unchanged, gated on `torch.compiler.is_compiling()`) |
| `vllm/compilation/backends.py` | fix `_decompose_size_nodes` for `x.size(dim)` / nested size uses (independent bug, upstreamable) |
| `vllm/platforms/rocm.py`, `vllm/_aiter_ops.py`, GDN / warmup / sampler | in-progress ROCm plumbing |

Enabled with `VLLM_ROCM_USE_ESDMAX_FP8_GEMM=1` and gated to the R9700 (gfx1201);
anything unsupported falls back to vLLM's Triton block-scaled kernel.

---

## Quick start

### 1. Build the kernel

```bash
git clone https://github.com/mininmaxim/esdmax-r9700-fp8
cd esdmax-r9700-fp8
python3 setup.py build_ext --inplace   # produces r9700_fp8_gfx1201*.so
export ESDMAX_FP8_KERNEL_DIR=$PWD
```

### 2. Install this vLLM fork

```bash
git clone -b main https://github.com/mininmaxim/vllm
cd vllm
# in a venv that already has the ROCm build of torch
VLLM_TARGET_DEVICE=rocm pip install --no-build-isolation --no-deps -e .
```

### 3. Start the server

```bash
# edit the KERNEL_DIR / VENV paths at the top of the script if needed
./start_vllm.sh
```

`start_vllm.sh` runs the verified config: decode CUDA graphs, MTP speculative
decoding (k=3, lossless), full 256K context, and the ROCm/AITER workarounds this
card needs. Override anything via env:

```bash
SPEC_TOKENS=0 ./start_vllm.sh          # disable MTP (plain 26.5 tok/s decode)
PORT=8001 MAX_NUM_SEQS=16 ./start_vllm.sh
KERNEL_DIR=/path/to/kernels ./start_vllm.sh
```

---

## Card-specific notes (RDNA4 / gfx1201)

- **AITER has no tuning for this card** — 0 tuned configs and no prebuilt ASM for
  gfx1201 (vs dozens for the MI300/MI350 parts). Its unified-attention Triton
  kernel also needs 66 KB LDS > gfx1201's 64 KB limit and crashes under CUDA-graph
  capture. So `VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION=0` and the custom FP8 path.
- **TP=2 needs** `NCCL_PROTO=Simple` + `GPU_MAX_HW_QUEUES=1` to avoid a
  [known deadlock](https://github.com/vllm-project/vllm/issues/40980).
- **Do not set** `PYTORCH_TUNABLEOP_ENABLED` (tunes hipBLAS, which the custom
  kernels bypass) or `HSA_OVERRIDE_GFX_VERSION` (can break native gfx1201
  detection). See `start_vllm.sh` for the full rationale.
- **torch.compile works** (`COMPILE=1`, the default): the M-dependent kernel
  dispatch is behind an opaque custom op (`esdmax::block_scaled_apply`) so Dynamo
  does not specialize the token dim. First start pays a one-time ~5 min compile,
  cached under `~/.cache/vllm/torch_compile_cache`. Set `COMPILE=0` to fall back
  to eager (`-cc.mode=none` + `FULL_DECODE_ONLY`) if a config fails to compile.

---

*AI assistance (Claude) was used for the kernel profiling and optimization. This
fork is not intended for upstream as-is.*
