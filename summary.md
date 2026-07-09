# Getting Qwen3.6-27B-FP8 to 26.5 tok/s on 2× AMD Radeon AI PRO R9700 (RDNA4)

A write-up of taking a dual **R9700 (gfx1201, RDNA4, 64 CU, 32 GB, ~580 GB/s
achievable each)** box from **6–7 tok/s** on stock vLLM to **26.5 tok/s** decode
with custom FP8 kernels — including every wrong turn, the profiling that
corrected each guess, and where the time actually goes.

Model: `Qwen/Qwen3.6-27B-FP8` (64-layer hybrid: 48 GDN linear-attention + 16 full
attention), tensor-parallel across 2 GPUs, single stream, ROCm 7.2.

---

## TL;DR results

| stage | decode tok/s | note |
|---|---:|---|
| Stock vLLM (FP8 → silent FP32 fallback) | **6–7** | RDNA4 not in the FP8 arch table |
| Codex custom FP8 WMMA kernel | **~10** | worked, but activation quant was expensive |
| Codex "optimization" (fused quant) | **7** | a regression — see below |
| + wave-parallel scale reduction | 11.4 | |
| + decode CUDA graphs | 15.2 | |
| + split-K | 21.2 | |
| + hoisted scales / continuous K pipeline / N grid-stride | **26.5** | single stream, 1 token/step |
| **bandwidth roofline** | **43.2** | 13.44 GB/GPU/token @ 580 GB/s |
| + MTP speculative decoding (single stream) | **55** | lossless, ~98% draft acceptance |
| + 8 concurrent requests (with MTP) | **188 agg** | batching amortizes weight reads |
| for reference: our own llama.cpp Q8 on the same box | 16 | |

**Prefill** (separate fix): a 570-token prompt went **404 → 1242 tok/s (3.1×)**.

Net: from **6–7 tok/s** on stock vLLM to **55 tok/s** single-stream and
**188 tok/s aggregate** under load — on a pair of "consumer-ish" 32 GB cards.
The kernel work (→26.5) is what unlocked FP8 at all; MTP and batching are the
two multipliers on top, and both are things llama.cpp does poorly or not at all.

---

## The core problem: RDNA4 FP8 is a second-class citizen

Two independent facts set the whole thing up:

1. **Stock vLLM/ROCm silently dequantizes FP8 → FP32 on gfx1201** because RDNA4
   isn't in the FP8 architecture table. You get correct output at ~6–7 tok/s and
   no warning that you're running the model in 4× the bytes it should take.

2. **RDNA4 WMMA only supports fp8×fp8 → f32**, not bf16×fp8 mixed operands. So
   you cannot feed bf16 activations straight into the FP8 matrix cores; you must
   quantize activations to fp8 first. Codex got this ISA fact right.

The catch nobody states: **at batch-1 decode the GEMV is ~2 FLOP/byte and 100%
memory-bound. The matrix cores are idle regardless.** WMMA vs not-WMMA is a
rounding error; the entire game is *bytes read from VRAM*. (Proof: llama.cpp hits
comparable roofline efficiency on gfx1100, which has **no** FP8 WMMA at all,
using integer dot products.) This reframing is what made everything after it work.

---

## The journey, with the measurement that drove each step

Discipline throughout: **profile first, don't trust intuition, verify end-to-end.**
Several of my own guesses were wrong and only measurement caught them.

### 1. The "optimization" that was a 30% regression (10 → 7 tok/s)

Codex's fused quantize+GEMM kernel recomputed per-row activation scales **with a
single thread scanning all of K serially**, inside the K-group loop, in every
workgroup. At M=1 one lane did thousands of dependent loads while 255 threads sat
at a `__syncthreads()`.

Fingerprint in the data: the overhead was proportional to **K and independent of
N** (~68 ns per K element) — the signature of a serial scan. Replaced with a
butterfly `__shfl_xor` reduction across a wave. **7.0 → 11.4 tok/s.**

### 2. CUDA graphs (11.4 → 15.2)

`--enforce-eager` cost ~22 ms/token in pure Python dispatch + per-op HIP launches
across 64 layers. Capturing the decode path as a graph (`-cc.mode=none
-cc.cudagraph_mode=FULL_DECODE_ONLY`) collapses ~1600 launches/token into one
replay. **Blocker found along the way:** AITER's unified-attention Triton kernel
needs **66048 B of LDS vs gfx1201's 65536 B limit** at head_dim=256 — it survives
eager but crashes under capture. Had to run with
`VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION=0` (measured to cost nothing at decode).

### 3. Split-K (15.2 → 21.2)

`grid.x = N/128` gives only **40 workgroups on 64 CUs** for the N=5120 shapes —
1 WG/CU, far too few waves in flight to hide GDDR6 latency on a bandwidth-bound
GEMV. Splitting the K loop across `grid.y` multiplies workgroup count; each split
writes an fp32 partial and a reduce kernel sums them (no atomics → deterministic).
`down_proj` went **27% → 85%** of roofline.

### 4. The benchmark that was lying (and the real fix, 21.2 → 26.5)

I set out to fix `gate_up` (the biggest shape, stuck at ~47% of roofline). My
microbench said the inner-loop rewrite didn't help it — but the microbench was
reporting **>100% of the DRAM roofline**, which is physically impossible.

**Navi 48 has a 64 MB Infinity Cache.** My bench re-timed the *same* weight
tensor in a loop, so 4 of 5 decode shapes (all < 64 MB) were being served from
LLC, not VRAM. `gate_up` (85 MB) was the *only* shape measured honestly, which is
why it looked uniquely broken. Fixed the bench to rotate over ~280 MB of cold
buffers. Every per-shape number before that was wrong.

With honest numbers, the real cause of `gate_up`'s stall was **DRAM row-stream
thrash**: each workgroup keeps 128 strided row-streams open, and efficiency
collapses as *distinct rows in flight* grows (81% at 5120 rows → 47% at 16384).
Split-K can't help (it adds workgroups, not distinct rows). Capping `grid.x` and
walking several N-tiles per workgroup took `gate_up` **47% → 72%**. Plus hoisting
all activation scales into LDS once and running one continuous K pipeline (−13%).
**Combined: 21.2 → 26.5 tok/s.**

### 5. Prefill: killing a 3× cliff (404 → 1242 tok/s)

The prefill GEMM required `M % 64 == 0` (it read full 64-row tiles). **Every
short prompt** (single sub-2048 chunk) and the ragged remainder of every long one
fell back to a slow Triton kernel — a 570-token prompt ran at **404 tok/s**.
Guarded the ragged final tile's out-of-bounds read (templated on a compile-time
flag so the aligned fast path is byte-identical: 17.10 → 17.12 ms, verified).
**570-token prompt: 404 → 1242 tok/s (3.1×), zero fallbacks.**

---

## Where the time actually goes now (GPU profile, per decode token)

| bucket | ms/token | note |
|---|---:|---|
| ESDMAX FP8 GEMM (+split-K reduce) | **23.9** | **87% of the 20.9 ms roofline** — nearly done |
| ~2,300 tiny elementwise/reduce kernels | ~6.5 | fusable, but needs torch.compile |
| lm_head (still bf16, not FP8) | 2.0 | 9.5% of all byte traffic |
| GDN linear-attention decode | 1.1 | |
| real TP all-reduce | ~3 | small; NCCL "102 ms" in traces is spin-wait, not work |
| attention + KV | 0.15 | irrelevant at this context depth |

Key takeaways:
- **The GEMM is 87% of roofline in situ.** Not much left there.
- `NCCL_PROTO=Simple` is **not** your bottleneck — the real reduce is ~3 ms. (We
  set it, plus `GPU_MAX_HW_QUEUES=1`, to work around a
  [TP=2 deadlock on dual R9700](https://github.com/vllm-project/vllm/issues/40980).)
- The remaining fusable overhead (~6.5 ms) needs full `torch.compile`, which hits
  a model-level dynamic-shape constraint on this hybrid model — a separate effort.

**Fundamental floor:** 43.2 tok/s from 580 GB/s and 13.44 GB/GPU/token. FP8 is
already 8.06 bits/weight; you can't read fewer bytes without going to 4-bit.
Realistic asymptote ~30–33 tok/s once collectives/GDN/sampling stop overlapping
perfectly. Everything between 26.5 and there is implementation, not physics.

---

## The AITER situation (why it doesn't help on R9700)

AITER is AMD's optimized inference kernel library. On gfx1201 the reality is
**"imports and detects the arch, but has no tuning for it"**:

- **Prebuilt ASM kernel dirs** (`hsa/`) exist only for `gfx942`, `gfx950`,
  `gfx1250` — **no `gfx1201`**. AITER's hand-tuned assembly fast paths simply
  don't exist for RDNA4.
- **Tuned config tables**: `gfx1201` appears in **0** tuned-config CSVs, vs 20
  for gfx942 and 41 for gfx950. So even the JIT/Composable-Kernel paths have no
  launch configs to select and fall back to defaults.
- Running AITER's `gemm_a8w8_blockscale` on the R9700 **works** (it JIT-compiles a
  CK kernel), but untuned. Measured vs our ESDMAX kernel:

  | shape | M | AITER (untuned) | ESDMAX | winner |
  |---|---:|---:|---:|---|
  | (5120,3072) | 1 | 238 µs | 111 µs | ESDMAX **2.1×** |
  | (5120,3072) | 128 | 204 µs | 117 µs | ESDMAX **1.7×** |
  | (17408,5120) | 1 | 317 µs | 319 µs | ~tie |
  | (17408,5120) | 128 | 369 µs | 589 µs | AITER **1.6×** |

  So untuned AITER is ~2× slower than ESDMAX on the memory-bound decode shapes,
  but actually *beats* our current prefill kernel on the largest shape — a clear
  sign our prefill GEMM still has headroom.

In practice every `VLLM_ROCM_USE_AITER_*` flag (linear, MoE, MHA, MLA, FP8BMM,
GEMM, RMSNorm) had to be **disabled** on this box; only unified attention
(Triton) engaged — and even that crashes under CUDA-graph capture (the 66 KB LDS
issue above), so it's eager-only.

**Bottom line for the community:** on RDNA4/gfx1201 today, AITER gives you correct
results but no tuning, and its attention path fights CUDA graphs. Hand-written
kernels tuned for the actual memory-access pattern beat it on the paths that
matter for decode.

---

## Config that works (dual R9700, gfx1201, ROCm 7.2)

```bash
# device / collectives (TP=2 deadlock workaround)
GPU_MAX_HW_QUEUES=1
NCCL_PROTO=Simple
# AITER: master on, but unified-attention OFF (66KB LDS > 64KB limit under capture)
VLLM_ROCM_USE_AITER=1
VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION=0
# custom FP8 kernels
VLLM_ROCM_USE_ESDMAX_FP8_GEMM=1
ESDMAX_FP8_KERNEL_DIR=/path/to/kernels/gfx1201
# zero-risk launch/load tweaks (help prefill / model load, neutral for decode)
HIP_FORCE_DEV_KERNARG=1
SAFETENSORS_FAST_GPU=1

vllm serve Qwen/Qwen3.6-27B-FP8 --tensor-parallel-size 2 \
  --max-model-len 262144 --max-num-seqs 8 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.92 \
  -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3}'
```

Full 256K context fits (366k-token KV cache). A large `--max-model-len` costs
nothing for short requests — vLLM allocates KV on demand, so they still batch
normally (4 concurrent short requests = 150 tok/s aggregate even at this setting).

**RDNA4 tweaks people recommend that you should NOT set here, and why:**
- `PYTORCH_TUNABLEOP_ENABLED=1` — tunes torch/hipBLAS GEMMs, but our linear path
  is custom kernels that bypass hipBLAS. It's the standard fix for the FP8→FP32
  fallback, which the custom kernels already solve. Adds startup cost and risks
  the CUDA graph.
- `HSA_OVERRIDE_GFX_VERSION=12.0.1` — forces detection when ROCm doesn't recognize
  the card; ROCm 7.2 detects the R9700 natively, and overriding it can *break* the
  kernel's arch gate and silently drop you to Triton.
- `NCCL_MIN_NCHANNELS=112` — an MI300X/MI325X setting; useless for 2 GPUs with
  ~10 KB all-reduces.

---

## The two multipliers on top of the kernel

Once decode was memory-bound and healthy at 26.5 tok/s, two orthogonal levers
paid off — and both are things vLLM does well and llama.cpp does not.

### MTP (multi-token prediction) — 26.5 → 55 tok/s single stream

The Qwen3.6 checkpoint ships a 1-layer MTP head (also FP8, so it runs through the
same custom kernels). Enabled as a self-speculative draft:
`--speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":k}'`.

| k | tok/s | mean accepted / step |
|---:|---:|---:|
| 1 | 44.4 | 1.99 / 2 |
| 2 | 51.9 | 2.52 / 3 |
| 3 | 55.3 | 2.94 / 4 |
| 4 | 57.3 | 3.36 / 5 |

**~98% per-position acceptance** — the draft is almost always right. It is
**lossless at temperature 0**: the target model verifies every drafted token, so
the output is identical to non-speculative decode. Verified: burying a fact in a
17,652-token context and asking for it back still recalls it correctly.

### Concurrency — near-linear aggregate scaling

Decode is memory-bound, so reading the weights once serves the whole batch.
Aggregate throughput (no MTP):

| concurrency | aggregate tok/s | per-request | speedup |
|---:|---:|---:|---:|
| 1 | 26.2 | 26.2 | 1.0× |
| 2 | 51.3 | 25.7 | 1.96× |
| 4 | 96.1 | 24.1 | 3.67× |
| 8 | 164.1 | 20.5 | 6.3× |

Per-request barely drops. With MTP **and** 8 concurrent requests: **~188 tok/s
aggregate**. Correctness under load verified — 4 concurrent distinct prompts each
returned their own correct answer, no cross-contamination.

This is the real gap vs llama.cpp: single-stream we're comparable, but llama.cpp
batches poorly, so on any multi-request workload vLLM on the *same hardware* is
3–4× ahead.

The box holds a **293k-token KV cache** (12.3 GiB free after weights), so long
context and high concurrency are both on the table.

## torch.compile (done — the biggest remaining decode lever)

The backend now compiles. The blocker was our own dispatch: it branched on the
symbolic token count `M` (`if M <= 32`) and built a dict key from it, which forced
Dynamo to specialize num_tokens to a constant (`ConstraintViolationError` on
`inputs_embeds`/`positions`). Fix: the whole M-dependent waterfall (fused decode →
native decode/prefill → triton fallback) now lives in one opaque custom op
(`esdmax::block_scaled_apply`) with a `register_fake`, and `apply_weights` uses it
only under `torch.compiler.is_compiling()` — so the eager path is byte-for-byte
unchanged and all 76 tests still pass. Fusing the eager glue *around* the GEMM:

| config (single stream) | eager | **compiled** |
| --- | --- | --- |
| no MTP | 26.5 | **30.3** |
| + MTP | 55 | **~67** |

`COMPILE=1` is now the `start_vllm.sh` default (one-time ~5 min compile, cached).

## What's still on the table

1. **A faster prefill kernel** — AITER's untuned CK GEMM beats ours on the big
   shape, so bigger tiles / better WMMA scheduling should help pp.
2. **FP8 lm_head** — currently bf16, 9.5% of byte traffic (~1 ms/token).

Per-op kernel tuning has hit diminishing returns: retuning `XBLOCKS` 32 → 10
lifts the isolated GEMM 33.9 → 39.2 tok/s (gate_up now beats the Triton fallback),
but end-to-end decode does **not** move — the captured decode already saturates
DRAM across overlapping kernels. The real levers are torch.compile, MTP, and
batching, not the linear kernel.

---

*Kernels + benchmarks + tests, and the vLLM integration branch, are on GitHub.
All numbers here are measured end-to-end on the actual hardware; the kernel work
is behind a 76-test correctness suite (every path checked against a dequantized
reference, plus a timing guard that once caught a "correct but 3.6× slower"
regression).*
