# Performance roadmap

Goal: make contio faster step by step on this machine (Ryzen AI 9 HX 370, Radeon 890M, 64 GB VRAM
carve-out). Every item is **measured** before it ships and lands as a setting in an **Expert ·
Performance** section (per model in the model editor, daemon-wide under Settings), with a short
explanation of what it does and its upsides and downsides. Defaults change only when a setting is a
clear win with no real downside. Measured negative results stay here so they aren't retried blindly.

Reference model: Qwen3.6 35B-A3B UD-Q4_K_M (MoE, 3B active), `performance` power profile.

| # | Item | Speeds up | Status |
|---|---|---|---|
| 1a | Speculative decoding: n-gram | writing (edits) | **shipped** v0.3.7 |
| 1b | Speculative decoding: MTP | writing | **shipped** v0.3.7 |
| 1c | Speculative decoding: draft model | writing (dense models) | **shipped** v0.3.8 |
| 2a | Prompt cache across turns | time to first token | measured: works; agent sessions are limited by 2d |
| 2b | Larger prompt micro-batch | reading | **shipped** for Vulkan (2048, b13005): +5–20% at every depth |
| 2c | KV cache precision | memory, writing on Vulkan | **shipped** v0.3.8 |
| 2d | ROCm for long contexts | reading deep in the context | shipped v0.3.6; **re-measured at depth: +30–59%** |
| 2e | Power while serving | reading | **shipped** v0.3.8 |
| 3 | Mixed backends (ROCm reads, Vulkan writes) | – | measured: **not built** (ROCm alone gets the gain) |
| 4a | MoE offload to system memory | bigger models fit | **shipped** v0.3.8 |
| 4b | Preload pinned models | first request | **shipped** v0.3.8 |
| 4c | Benchmarks show these effects | – | **shipped** v0.3.8 (agentic workloads, follow-up turn) |
| 4d | Parallel slots | several clients | already on (llama.cpp default: 4 slots, unified KV) |
| 4e | NPU for side work | GPU stays free | available (put embeddings/Whisper on the NPU) |

## What coding agents need (OpenCode)

A day of OpenCode through contio (2026-11-07): 202 requests, **10.7 M prompt tokens, 89 k generated**.
Agents resend the whole conversation every turn; the prompt cache serves most of it, but the new part
(tool output, file contents) is read **deep in a 50–100k context**, where prompt reading on Vulkan falls
from ~580 to ~125 tok/s. So for agents: **2d (ROCm) matters most, then 1a/1b.**

## 1. Speculative decoding

A cheap guesser proposes the next few tokens; the model checks them all in one pass and keeps the ones
it agrees with. Output is unchanged, only faster when guesses are right. Three workloads, 700 tokens
each, thinking off: *edit* returns a 140-line file with a rename, *code* writes a new program, *prose*
explains a topic.

**35B-A3B (MoE), Vulkan, tok/s:**

| Method | edit | code | prose | Notes |
|---|---|---|---|---|
| none | 22.8 | 22.7 | 22.7 | |
| n-gram (`ngram-simple`) | **106.7 (4.7×)** | ±0 | ±0 | copies spans from the context; idle otherwise |
| MTP (`draft-mtp`) | 39.4 | 34.1 (+50%) | 24.9 | needs a `-MTP` GGUF (+0.5 GB) |
| **n-gram + MTP** | **111 (4.8×)** | **32.8 (+44%)** | 24.6 | best for this model |
| draft Qwen3.5 0.8B | 26.9 | 20.4 (−10%) | 13.4 (−41%) | **loses**: checking drafts wakes many experts |

**Qwen3.5 4B (dense), Vulkan, tok/s:**

| Method | edit | code | prose |
|---|---|---|---|
| none | 21.1 | 15.3 | 14.8 |
| **draft Qwen3.5 0.8B** | **30.9 (+46%)** | **22.2 (+45%)** | 16.3 (+10%) |
| draft + n-gram | 150–189 (8×) | 23.6 | 16.3 |

**Not allowed: n-gram together with a draft model.** With llama.cpp b12068 the pair hangs on some
prompts: reproducible with the perf suite's third 512-token prompt (temperature 0, slot reuse), one
thread spins and the request never finishes. Each method alone and n-gram + MTP (14 requests, same
prompts) are fine. The API refuses the pair; re-test with newer llama.cpp releases.

**Cost on prompt reading** (30k-token prompt of real code, 35B): none 374, n-gram 377 (±0), n-gram +
MTP 350 (−6%) tok/s on Vulkan; ROCm 453 → 431 (−5%) with both. A draft model costs ~20% on short prompts.

Settings: per model `speculative = { ngram, mtp, draft }`; MTP only when the GGUF has
`<arch>.nextn_predict_layers` > 0; a draft must be another installed GGUF with the same vocabulary and
less than half the size. The catalog's Qwen3.6 entries point to the `-MTP-GGUF` repos. Catalog
entries turn on what was measured best at install (`speculative` in `registry/catalog.toml`): MTP for
Qwen4, MTP + n-gram for Qwen3.6 35B-A3B; MTP only when the downloaded GGUF has the layers.

**MTP drafts 2 tokens, not llama.cpp's default 3.** Qwen4 35B-A3B (unsloth UD-Q4_K_XL, MTP layer in
the main file), Vulkan b12969, through contio, 500 tokens per prompt, thinking off, 2 rounds in
mirrored order, AC (2026-12-05), tok/s:

| Method | mean | code | prose | JSON | drafts accepted |
|---|---|---|---|---|---|
| none | 18.4 | 18.4 | 18.5 | 18.4 | – |
| n-gram + MTP, 3 | 20.6 (+12%) | 21.7 | 17.8 | 22.4 | 41% |
| MTP, 3 | 21.3 (+16%) | 21.8 | 17.8 | 24.4 | 46% |
| **MTP, 2** | **24.0 (+30%)** | **24.2** | **20.6** | **27.2** | **63%** |
| n-gram + MTP, 2 | 23.1 (+26%) | 24.2 | 20.5 | 24.5 | 53% |

The third drafted token is mostly rejected, and checking it is not free on this bandwidth-bound iGPU
(each extra token can pull other experts). contio passes `--spec-draft-n-max 2` whenever MTP is on;
`extra_args` overrides it. n-gram costs ~10% on repetitive JSON here, but these prompts have no edit
task, where n-gram is the big win (table above).

Re-checked on b13005 (with the Qwen4 MTP fixes #33702/#33778), same method, tok/s mean of code / prose / JSON:
Qwen4 MTP 24.5 (2 tokens, 64% accepted) vs 22.2 (3 tokens, 49%); Qwen3.6 n-gram + MTP 32.0 (2, 74%) vs
31.2 (3, 62%), where 2 wins on prose (28.7 vs 25.3) and ties on code and JSON.

## 2. Faster long prompts

**2a Prompt cache across turns.** Works: llama-server picks the slot with the longest common prefix
(`LCP similarity` in the log) and reads only the new tokens; 8 GiB of host-RAM prompt cache (default)
keeps idle slots. Hybrid models (Qwen3.5/3.6) can only resume from context checkpoints (default 32
per slot, every ≥ 8k tokens). A full re-read seen in a real session was a new conversation (an agent
subagent with its own system prompt), not a cache miss. The benchmark's *follow-up* turn now shows the
effect (`cached_tokens`). Nothing to tune; what's left is the speed of reading the *new* tokens (2d).

**2b Prompt micro-batch (`-ub`).** Measured and **not shipped**:

| tok/s reading 2k tokens at depth | 0 | 32k | 64k | 96k |
|---|---|---|---|---|
| Vulkan ub 512 (default) | 584 | 261 | 189 | 125 |
| Vulkan ub 2048 | 642 | – | 134 | **GPU crash** (device lost, kernel reset) |
| ROCm ub 512 (default) | 573 | 352 | 253 | 197 |
| ROCm ub 2048 | – | 262 | 134 | stopped |

Larger batches only help an empty context and hurt where agents work.

**Re-measured with b13005 (2026-12-05): shipped for Vulkan.** The numbers above were b12068, before
the RDNA3 flash-attention rewrite (#31323). Now 2048 wins at every depth and ran to 128k without a GPU
reset (the kernel's compute timeout is also longer now, `amdgpu.lockup_timeout=10000,60000`).
llama-bench, 2048 read per depth, tok/s, single runs:

| Model | ub | 0 | 32k | 64k | 96k | 128k |
|---|---|---|---|---|---|---|
| Qwen3.6 35B-A3B Q4_K_M | 512 | 512 | 317 | 229 | 185 | 150 |
| Qwen3.6 35B-A3B Q4_K_M | **2048** | **617** | **376** | **274** | **194** | **158** |
| Qwen4 35B-A3B UD-Q4_K_XL (b12969) | 512 | 426 | 256 | 207 | – | – |
| Qwen4 35B-A3B UD-Q4_K_XL (b12969) | 1024 | 456 | 268 | 231 | – | – |
| Qwen4 35B-A3B UD-Q4_K_XL (b12969) | **2048** | **469** | 263 | **234** | – | – |

Memory: Qwen4 at 128k context needs +1.2 GB (1024) / +4.3 GB (2048) more GTT than 512. contio passes
`--ubatch-size 2048` for GPU chat models on Vulkan; `extra_args` overrides it. ROCm stays at 512.

**2c KV cache precision** (at 64k depth, 35B):

| | reading | writing |
|---|---|---|
| Vulkan f16 → q8_0 | 195 → 182 (−7%) | 16.8 → **18.9 (+12%)** |
| ROCm f16 → q8_0 | 254 → 250 (−2%) | 15.8 → **10.5 (−34%)** |

Halves KV memory. Worth it on Vulkan and for dense models with large KV caches (Qwen3.6 27B: 64 KiB per
token, 8 GiB at 128k); never with ROCm. The 35B's KV is small (20 KiB per token).

**2d ROCm for long contexts.** v0.3.6 measured up to 16k (+3–9%). At agent depths the gap is large,
because Vulkan's flash attention kernel is slow at depth (7a profile: 73% of reading time at 64k):

| 35B, tok/s | depth 0 | 32k | 64k | 96k | writing at 64k |
|---|---|---|---|---|---|
| Vulkan | 584 | 261 | 195 | 125 | **16.8** |
| ROCm | 573 | **352 (+35%)** | **254 (+30%)** | **197 (+59%)** | 15.8 (−6%) |

**Recommendation for coding agents: ROCm.** Vulkan stays the default (it writes faster on short
conversations and needs no extra install).

**2e Power while serving.** Daemon setting `serve_power` = off / on AC / always: holds the `performance`
profile while any model works and releases it 10 s after the last request (power-profiles-daemon drops
the hold if contiod dies). Pauses during benchmarks, which pick their own profile. Earlier measurement:
power saver → balanced +42% reading, balanced → performance +6%.

## 3. Mixed backends

ROCm reads prompts 30–59% faster at depth and writes only 6% slower. Running both (two instances of the
model, KV cache moved between them after reading) could win back those 6% of the writing time, at **twice
the model memory** (44 of 64 GB for the 35B) and a cache transfer every turn. Not built: ROCm alone takes
the gain. Revisit if Vulkan's flash attention gets fixed and the two trade places.

## 4. More

- **4a MoE offload** (`--n-cpu-moe N`): the experts of the first N layers stay in system memory.
  Exact sizes come from the GGUF tensor table (35B: 18.2 of 20.6 GiB are experts, 40 layers + MTP),
  both pools are budgeted. Cost on the 35B: 10 layers (4.5 GiB moved) −13% reading and writing,
  20 layers ~−20%. Use: MoE models larger than the GPU pool (~120B class at 4 bits).
- **4b Preload pinned models** at daemon start, one after the other.
- **4c Benchmarks**: the standard/full perf suite adds the three workloads (with draft acceptance) and a
  follow-up turn on an 8k conversation.
- **4d Parallel slots**: llama.cpp's default (4 slots, unified KV) already serves several clients; no setting.
- **4e NPU**: embeddings and Whisper on the NPU keep the GPU for the agent model (FastFlowLM, M2).

## Phase 2

Where the time goes (35B, ROCm): reading a prompt at depth 0 uses ~15% of the GPU's FP16 peak, and
attention cuts it to a third by 96k (584 → 197 tok/s). Writing (23 tok/s, ~2 GB read per token) runs
at about half of the 89.6 GB/s the memory can deliver (DDR5-5600 SO-DIMMs, 2 × 64 bit; the best
GPU kernels reach ~82 GB/s). An agent session
unloaded after its idle TTL costs a full re-read: ~8 min for 100k tokens. Gains below marked *est.* are
guesses until measured.

| # | Item | Speeds up | Effort | Status |
|---|---|---|---|---|
| **Tier 1** | | | | |
| 5a | Newer llama.cpp + regression bench per release | everything | low | measured b12233: **no gain**, stay on b12068 |
| 5b | ROCm build: rocWMMA flash attention, hipBLASLt, newer ROCm | reading at depth | low | checked: **moot** |
| 5c | Keep the KV cache across unloads (slot save/restore) | first turn after idle | low–med | open |
| 5d | Prompt-cache hit rate per request (Statistics), find cache busters | diagnosis | low | open |
| 5e | Route side requests (titles, summaries) away from the agent model | slots stay warm | low | open |
| 5f | GPU clocks pinned high, APU power limits on AC (polkit helper) | reading | med | open |
| 5g | Quant ladder by reading speed (Q4_0/Q8_0 vs K/IQ quants) | reading | low | open |
| **Tier 2** | | | | |
| 6a | Pin each conversation to a slot (`id_slot` from a prefix hash) | cache hits with subagents | med | open |
| 6b | Shared-prefix disk cache (system prompt + tools, ~10–15k tokens) | first turn of every session | med | open |
| 6c | Mixed-precision quants (low-bit experts) + imatrix from own traffic | writing | med | open |
| 6d | CPU threads on the Zen 5 cores (not Zen 5c) | MoE offload, CPU models | low | open |
| 6e | EAGLE-3 when llama.cpp has it; draft length from acceptance rate | writing | med | open |
| **Tier 3** | | | | |
| 7a | Per-op profiling in `contio bench` (rocprofv3, Vulkan perf logger) | basis for 7b–7d | med | Vulkan + ROCm profiled, kernel bench |
| 7b | Flash-attention kernel for gfx1150 (Vulkan coopmat / HIP WMMA), upstream | reading at depth | high | Vulkan: done, upstream PR #31323 in b12864 (+53% at 64k); ROCm open |
| 7c | MoE decode kernels: fused routing + expert matmuls, fewer launches | writing | high | open |
| 7d | NPU reads, GPU writes (or NPU drafts) | reading / GPU free | very high | open |
| 7e | Expert usage from own traffic: prune or quantize cold experts | writing, memory | high | open |
| 7f | Opt-in context hygiene (collapse superseded tool outputs) | tokens per turn | med | open |
| 7g | Vulkan sparse flash attention for prompt reading (Qwen4 QSA) | reading at depth | med | superseded by upstream K/V row lists (#34421, b13305) and 7i; the patch is retired from b13305 |
| 7h | Qwen4 indexer kernel: flat key tile + matrix cores (Vulkan) | reading at depth | med | flat key tile upstream (#33937, b13171); matrix cores **patched**, ported to b13404: +3% / +6% at 64k / 128k |
| 7i | Qwen4 K/V row lists: 2 prompt tokens per list instead of 8 (Vulkan) | reading at depth | low | **patched** in contio's source builds (b13404): +10–24% at 8k–128k over the b13005 build; upstream draft #34959 |
| 7j | Medium matmul tile for quantized weights with short k (Vulkan, AMD) | reading | low | **patched** (b13404): +2% at 0–64k |
| 8a | Decode-tuned quant: dense projections q8_0 → q6_K (Qwen4) | writing | low | **in the catalog**: +7.6% writing, KLD +0.001 |
| 8b | Matrix–vector kernel tuning and fusion (ggml-vulkan) | writing | med | measured: **≤ 1.5%**, the kernels already reach > 90% of the memory bandwidth |

Order: 5a–5c with 5d to see the effect, then 6a/6b for agent sessions, then 7a → 7b.

**5a** `scripts/bench/depth.sh <build> <gguf>` (llama-bench, 2048 read / 128 written per depth, ~12 min
per build for the 35B). b12068 → b12233 (2026-11-09):

| tok/s | read 0 | 32k | 64k | 96k | write 0 | 64k | 96k |
|---|---|---|---|---|---|---|---|
| ROCm b12068 | **592** | **346** | **245** | **191** | 21.9 | 15.6 | 13.7 |
| ROCm b12233 | 561 (−5%) | 330 (−5%) | 238 (−3%) | 187 (−2%) | 22.2 | 15.5 | 13.7 |
| Vulkan b12068 | 560 | 286 | 193 | 141 | 23.6 | 16.7 | 14.7 |
| Vulkan b12233 | 557 | 287 | 192 | 142 | 23.6 | 16.7 | 14.7 |

The ROCm drop at depth 0 holds over 3×2 alternating runs (561 vs 592, ±3). Vulkan is unchanged; the RDNA3
split-K change (#30280) doesn't show on this GPU. llama-bench doesn't speculate, so MTP fixes in b12233
are untested. Vulkan writes ~7% faster than ROCm at every depth; ROCm reads 21–35% faster from 32k on.

**5b** Moot. llama.cpp no longer has a rocWMMA option: RDNA 3/3.5 use its own WMMA flash-attention kernel
(`amd_wmma_available`), and Fedora's rocWMMA 7.1 only knows gfx1151 anyway. The experts and Q4_K/Q5_K
weights go through llama.cpp's MMQ kernels, so hipBLASLt or a newer rocBLAS would only reach the few
Q6_K matmuls (batch > 256). HIP graphs are on by default. A newer ROCm is **worse**: llama.cpp built
against ROCm 10.1 (TheRock stable tarball) runs the same flash-attention kernel at half the speed
(2.3 vs 4.8 TFLOPS reading at 64k; writing unchanged). Stay on Fedora's ROCm 7.1. Building against the
tarball needs `-DCMAKE_HIP_FLAGS="--rocm-path=<r> -isystem <r>/include"`, because clang searches the
ROCm headers after `/usr/include`.
**5c** Hybrid models (Qwen3.5/3.6) keep recurrent state; verify a restored slot really skips the re-read.
**7a** First profile (Vulkan b12068, `GGML_VK_PERF_LOGGER=1`, 35B, reading 2048 tokens; ms per 512-token
batch, logger overhead included):

| | depth 0 | depth 64k |
|---|---|---|
| total | 899 | 3566 |
| flash attention (10 layers) | 24 (3%) | **2612 (73%)** |
| expert matmuls (q4_K, q5_K) | 375 | 420 |
| other matmuls (q8_0) | 200 | 222 |
| Gated Delta Net (30 layers) | 35 | 38 |

Attention runs on the GPU (`KHR_coopmat`) at 2.3–3.3 TFLOPS, ~10–15% of the 890M's FP16 peak (~24),
and gets slower per FLOP as the context grows (4.7 TFLOPS at 1k → 2.3 at 66k). Everything else is
nearly flat with depth. ROCm has no profiler on Fedora (`rocprofiler-sdk` isn't packaged); its
reading speed suggests attention dominates there too.

The "Flash Attention over K/V rows not supported" warning does **not** mean a CPU fallback. Neither
Vulkan nor ROCm (both b12068, gfx1150) can restrict attention to one sequence's cells of the unified
cache (`ggml_flash_attn_ext_rows`, `src[5]`), so both attend over the whole cache with a mask. That
costs little, because fully masked blocks are cheap. Measured with llama-server (`-np 2 -kvu`), slot 1
reading 2.4k fresh tokens while slot 0 is empty vs. holding 71k tokens:

| tok/s | neighbour empty | neighbour holds 71k |
|---|---|---|
| Vulkan | 503 | 472 (−6%) |
| ROCm | 539 | 526 (−2%) |

So row-list support is not worth building for speed.

**Attention kernel in isolation** (`test-backend-ops perf`, our shapes added on the `contio-fa`
branch of the spike llama.cpp checkout: head size 256, 2 K/V heads × GQA 8, f16 K/V), TFLOPS:

| reading 512 tokens | 1k | 4k | 16k | 64k | 96k |
|---|---|---|---|---|---|
| Vulkan | 3.56 | 3.22 | 1.91 | 1.46 | 1.44 |
| ROCm 7.1 | 3.34 | 4.55 | 4.84 | 4.81 | 4.94 |
| ROCm 7.1, same work without GQA | – | 1.85 | 1.84 | 1.83 | – |
| Vulkan, same work without GQA | – | 3.34 | 1.89 | 1.49 | – |

Writing one token: both ~590 GFLOPS at depth (~74 GB/s, memory-bound). Vulkan doesn't exploit GQA when
reading: it packs the 8 query heads of a group into one tile only for ≤ 8 query tokens
(`ggml-vulkan.cpp:8244`), so for 512 tokens it re-reads K/V per head, 8× the traffic; fine while K/V
fits in cache (4k), 3.3× slower than ROCm at 64k.

`rocprofv3` (ROCm 10.1 tarball; works on the Fedora-built binaries too): the HIP kernel is
`flash_attn_ext_f16<256,256,8,8>` (tile = 8 tokens × 8 heads of one GQA group), 128 workgroups ×
256 threads, **256 VGPRs and 1.1–1.3 KB scratch spills per thread**: register-bound.

**Vulkan tile height** (spike branch `contio-fa`, env `GGML_VK_FA_BR`). The coopmat1 path uses 16 query
rows per workgroup, so K/V is streamed once per 16 rows (~34 GB per layer at 64k; ROCm's 64-row GQA
tiles ~8.6 GB). Taller tiles, correctness test passing:

| | Br 16 (default) | Br 32 | Br 48 | Br 64 |
|---|---|---|---|---|
| kernel alone, TFLOPS at 64k | 1.49 | 3.13 | **3.43** | 1.57 (> 64 KB shared memory → scalar fallback) |
| in the model, attention per layer at 33k | 100 ms | – | **52.6 ms** | – |
| whole model, reading 2048 at 32k (3× alternating, AC) | 257.1 | – | **329.1 (+28%)** | – |

The model's KV cache interleaves the 2 heads per cell, so Vulkan copies K/V into a reordered scratch
first (`dequant_kv`) and accumulates in f32; micro-benchmarks must take that path to be meaningful.

**Upstream PR #31323** (Vulkan maintainer, open; head `9731be4`, built in the worktree
`llama.cpp-pr31323`) does this properly: a new "flipped" coopmat1 shader in which each subgroup owns 16
query rows across the whole head and keeps Q and O in coopmat registers, giving 64-row tiles. It is
enabled for UMA RDNA3/4 and our model takes it (`flip=1 block_rows=64`, through `dequant_kv`). All
5368 FLASH_ATTN_EXT tests pass on gfx1150 (RADV, Mesa 26.2.5).

| | 4k | 16k | 32k | 64k | 96k |
|---|---|---|---|---|---|
| kernel alone, TFLOPS, master b12068 | 3.42 | 2.01 | 1.32 | 1.51 | 1.39 |
| kernel alone, TFLOPS, PR | **5.41** | **5.65** | **6.07** | **6.20** | **6.19** |

Whole model, reading 2048 tokens, 3 alternating pairs on AC, each run started below 60 °C:

| tok/s | 32k | 64k | writing at 64k (1 run) |
|---|---|---|---|
| Vulkan master b12068 | 260.9 / 253.7 / 252.9 (mean 255.8) | 161.3 / 167.2 / 163.5 (mean 164.0) | 15.2 |
| Vulkan PR #31323 | 352.2 / 352.0 / 286.6 (mean 330.3, **+29%**) | 266.8 / 268.4 / 250.0 (mean 261.7, **+60%**) | 15.8 |
| ROCm b12068 (5a, other session) | 346 | 245 | 15.6 |

The PR's third 32k run (286.6) has no visible cause in the logged state; its third 64k run started at
80 °C because the cooldown timed out. Excluding those, the PR gives +38% at 32k and +63% at 64k.
With the PR, Vulkan reads as fast as ROCm at 32k and faster at 64k, and it still writes ~7% faster.

**7b** Attention at depth is ~3/4 of reading time: the biggest lever by far. Two concrete targets:
- **Vulkan: taller tiles**: done. Upstream PR #31323 merged 2026-11-14 (first release b12398). contio
  installs b12864 for Vulkan since 0.3.10; ROCm installs stay on b12068 (newer ROCm builds were slower, 5a).
  Our Br 48 hack and the experimental setting are gone. Measured 2026-11-30 with GTT memory (512 MB
  carve-out, 96 GB GTT), 35B MTP GGUF, AC, performance profile, 2 alternating rounds, each started
  below 62 °C (both values shown); all 5901 FLASH_ATTN_EXT tests pass:

  | tok/s | read 0 | 32k | 64k | write 0 | 32k | 64k |
  |---|---|---|---|---|---|---|
  | Vulkan b12068 | 506 / 536 | 242 / 240 | 157 / 154 | 21.8 / 21.7 | 17.9 / 18.0 | 15.5 / 15.5 |
  | Vulkan b12864 | 556 / 555 | **326 / 330** (+36%) | **236 / 239** (+53%) | 23.0 / 22.9 | 18.9 / 18.9 | 16.1 / 16.1 |
  | ROCm b12068 | 516 / 523 | 208 / 203 | 128 / 126 | 19.0 / 19.0 | 15.3 / 15.2 | 13.0 / 13.0 |

  ROCm b12068 read 346 / 245 at 32k / 64k in 5a, with a 64 GB carve-out; here it reads about 40–48%
  less. The memory setup changed in between, but so may the kernel and ROCm packages: cause not
  isolated. On this setup Vulkan b12864 beats ROCm at every depth, reading and writing. Through contio
  with n-gram + MTP (3 prompts, 500 tokens each, 2 alternating rounds): 27.6 / 27.7 → 29.4 / 29.4 tok/s (+6%).
  **b12969** (Qwen4 support, Vulkan default since then), 2026-12-04, same setup, ABBA order, 0/32k/64k:
  b12864 read 531 / 513, 323 / 322, 239 / 238, write 22.8 / 22.5, 18.4 / 18.5, 16.0 / 15.8;
  b12969 read 509 / 488, 318 / 314, 256 / 237, write 22.7 / 22.7, 18.6 / 18.7, 16.2 / 16.1.
  At depth it's within noise (−2% at 32k, 64k even apart from one fast run); reading at depth 0 is
  ~4% slower in both runs, which agent sessions barely feel. No regression worth staying on b12864.
- **ROCm: get under the register limit** (Q in LDS, split the 256-wide output across waves), check the
  ISA for spills in the K/V loop, then larger query tiles to cut K/V re-reads (rough estimate: the
  current tiling moves ~8.6 GB per layer at 64k, ~72 ms of the measured 114 ms at full bandwidth).
K/V row lists are not needed (see 7a). ROCm's q8_0 KV cache costs 34%
writing (2c); the HIP WMMA kernel is the same kind of work.
**7f** Changes what the model sees: off by default, measured with the agentic workloads.

**7g Vulkan sparse prompt reading for Qwen4 (2026-12-05).** Qwen4's QSA picks ~2050 cells per token
(top 512 blocks of 4 + tail) and passes llama.cpp a sparse hint. Vulkan's sparse flash attention
(upstream #28105) uses it only in the GQA layout, which llama.cpp takes for <= 8 tokens: decode and
drafts. Prompt batches ran dense over the whole cache. Profile at 64k (b13004, ub 2048, per 2048-token
batch): flash attention 64 ms at depth 0 -> 3503 ms at 64k, 80% of the slowdown.

The patch (`crates/contio-install/patches/llama.cpp/vulkan-sparse-prefill.patch`, ~20 lines, no shader
change) lets a large batch take the GQA layout when the sparse path applies (f16 K/V, cache >= 6x the
hint; below that dense is faster). The shader already handles one token's heads per workgroup with
its own index list. `GGML_VK_FA_SPARSE_PREFILL_DISABLE=1` turns it off,
`GGML_VK_FA_SPARSE_PREFILL_RATIO` sets the threshold. Source builds from b13005 apply it.

| Qwen4 reading, tok/s (b13005 `0a069810e`, ub 2048, `-r 3`) | 0 | 32k | 64k | 128k |
|---|---|---|---|---|
| dense | 490.5 ± 1.6 | 270.6 ± 2.3 | 238.0 ± 3.2 | 176.0 ± 0.9 |
| **+ patch** | 487.3 ± 3.3 | **344.3 ± 0.7 (+27%)** | **317.5 ± 2.2 (+33%)** | **275.2 ± 0.6 (+56%)** |
| (contio before: b12969, ub 512) | 432 | 249 | 205 | 166 |

`llama-bench -ngl 999 -fa 1 -r 3 -p 2048 -n 128 -ub 2048 -d 0,32768,65536,131072`, dense with
`GGML_VK_FA_SPARSE_PREFILL_DISABLE=1`; raw output in `target/bench-depth/qwen4-r3-{dense,sparse}.md`.
The first single runs (`-r 1`, tg 32) gave 477/267/233/177 vs 473/346/320/277 (+30/+37/+57%).
Writing (tg128) 18.8/17.1/16.1/14.5 dense vs 18.7/17.0/16.0/14.4 patched: within run-to-run drift
(the gap shows at depth 0 too, where the patch is inactive).

Writing is unchanged (decode already took the sparse path). Break-even (forced sparse vs dense):
−6% at a 4k cache, −2% at 10k, +15% at 18k, hence the 6x threshold (~12k cells).

Correctness: KL divergence vs dense over 8k positions at 8k–16k context (sparse forced from 4k):
mean 0.0058, same top token 98.4%. Dense with ub 1024 instead of 2048 differs as much (0.0062,
98.2%): QSA's selection depends on the batch shape. Perplexity at 32k: 2.2509 dense, 2.2487 sparse.
Retrieval of 6 facts spread over a 61k-token code file: 6/6 both ways, identical answers.

At 128k the remaining depth cost is split between the gather (1.45 s per batch: each token reads its
own ~2050 K/V rows) and `LIGHTNING_INDEXER` (1.35 s, a scalar kernel at ~0.5 TFLOPS that could use
the matrix cores). Next targets.


**7h Qwen4 indexer on Vulkan (2026-12-07).** At 128k the `LIGHTNING_INDEXER` (QSA's key scoring) took
1.35 s of a 7.7 s prompt batch. Two patches on top of 7g, both in contio's source builds:

- `vulkan-indexer-1d`: the scalar kernel declares its key tile as a flat array with the row stride
  spelled out instead of `k_tile[BK][HEAD_SIZE / 4 + 1]`. Same memory layout, but RADV compiles the
  2D indexing much worse: the kernel runs ~1.7–2x faster (64k keys × 2048 tokens: 242 → 141 ms).
  Decode and devices without matrix cores use this kernel too.
- `vulkan-indexer-cm1`: a coopmat (KHR cooperative matrix, 16×16×16 f16 → f32) variant for prompt
  batches of 32+ tokens, 64 tokens × 64 keys per workgroup, ~52 KiB shared memory; the scalar kernel
  stays for decode. `GGML_VK_DISABLE_LIGHTNING_INDEXER_CM1=1` turns it off.

Split in two so the small one keeps applying when upstream changes the shader (#33937 touches the
same lines). Reading, tok/s (b13005 + 7g, ub 2048, pp2048, mean of 2 interleaved runs; the original
indexer column is the 7g `-r 3` run):

| depth | original indexer | + 1d | **+ 1d + cm1** |
|---|---|---|---|
| 32k | 344.3 | 350.9 (+1.9%) | **357.7 (+3.9%)** |
| 64k | 317.5 | 328.1 (+3.3%) | **338.0 (+6.4%)** |
| 128k | 275.2 | 297.2 (+8.0%) | **309.1 (+12.3%)** |

Correctness (cm1 vs scalar, same binary): `test-backend-ops -o LIGHTNING_INDEXER` 264/264 both ways;
KLD over 2 × 16k tokens 0.0061 code / 0.0077 prose, same top token 98.2 / 97.5% (a micro-batch change
alone: 0.0067 / 0.0068, 98.1 / 97.6%); retrieval of 6 facts at 61k: 6/6, identical answers. With the
indexer down to ~5% of a 128k batch, the rest is weight matmuls and the sparse gather (7g).

**7h on b13404 (2026-12-17).** Upstream's rework for GPUs without f16 (#33937) builds the indexer in an
f16 and an f32 variant, so the matrix-core patch no longer applied. `vulkan-indexer-cm1-fp16` adds it as a
variant of the f16 one (releases from b13171; `vulkan-indexer-cm1` stays for older ones). Same binary with
and without `GGML_VK_DISABLE_LIGHTNING_INDEXER_CM1=1`, b13404 with upstream's 8 tokens per row list, ub 2048,
f16, `-r 3`, RAM cooled to 60 °C (128k: 50 °C) before each run:

| depth | scalar indexer | **matrix cores** |
|---|---|---|
| 32k | 365.3 | **370.0 (+1.3%)** |
| 64k | 329.9 | **340.9 (+3.3%)** |
| 128k | 302.1 | **320.7 (+6.2%)** |

In contio's own build (b13404 with 7i's 2 tokens per list), the same comparison gives 381.0 → **392.0 (+2.9%)** at 64k and 346.6 → **366.9 (+5.9%)** at 128k. The indexer itself at 64k: 35.4 → 18.4 ms per layer. Kernel alone (`test-backend-ops perf`, 682 shapes):
1.2–1.5x median for batches of 32+ tokens, up to 1.7x with large caches; decode unchanged. Correctness:
`test-backend-ops -o LIGHTNING_INDEXER` 295/295 both ways, KLD vs the scalar kernel 0.0061 (same top token
98.2%). No Vulkan matrix-core indexer upstream yet; CUDA (mma) and SYCL (XMX, #31313) have one.

**7i Qwen4 row lists, 2 prompt tokens per list (2026-12-17).** Upstream now reads Qwen4's QSA
selection through K/V row lists on Vulkan too (#34421, b13305), which replaces 7g. A prompt shares one
list per 8 tokens, and flash attention computes every token over the union of the group's picks: at
64k that is ~2.9x one token's selection, so most of the work is masked out again. One list per token
is limited by memory instead; 2 per list balances the two and was the fastest size at every depth on
the 890M (sweep, profile and correctness in upstream issue #34958 and draft PR #34959). The patch
`qwen4exp-rows-group-2` changes that constant; decode keeps one list per token.

contio's default Vulkan build moves to b13404 with this patch (the 7h matrix-core patch no longer
applies there and is skipped). Against the installed b13005 + 7g build, llama-bench, ub 2048, f16 K/V,
`-r 3`, same session, tok/s:

| test | b13005 + 7g | **b13404 + 7i** |
|---|---|---|
| fresh 4k prompt | 481.5 | **502.6 (+4.4%)** |
| fresh 16k prompt | 415.6 | **459.2 (+10.5%)** |
| 2048 read at 8k | 411.8 | **453.5 (+10.1%)** |
| 2048 read at 32k | 350.0 | **410.6 (+17.3%)** |
| 2048 read at 64k | 320.3 | **383.9 (+19.8%)** |
| 2048 read at 128k | 281.2 | **349.2 (+24.2%)** |
| writing at 32k (tg128, `-r 1`) | 17.12 | **17.82 (+4.1%)** |

The patch alone is +4% at 8k and +11–14% at 32k–128k over b13404 (same with a q8_0 cache); the rest is
upstream since b13005 (row lists on Vulkan, the flat indexer tile, epilogue fusion #33412). Output vs
upstream: KLD 0.0066 (1 sequence) / 0.0074 (2 sequences, `-kvu`), the same as two correct paths;
identical across runs.

**7j Matmul tile for short k (2026-12-17).** After 7h/7i, a 2048-token batch at 64k spends 24% in dense
matmuls. Two of them run at ~3 TFLOPS instead of the ~7 of the big projections: Qwen4's hyper-connection
down/inject (q8_0, 260 × 8192) and up (q8_0, 8192 × 256) projections, 79 times each per batch. The
Vulkan backend picks the matmul tile from m and n only; its selector has a `k` parameter, but it was
always passed 0 and no selector reads it. For 2048 tokens that is the large 128 × 128 tile, which is
slow for a short k (few loop iterations to hide the loads).

A sweep over q8_0 / q4_K / q6_K / f16 weights, m 2048 and 8192, n 512 and 2048, k 128–4096 (in-model
timing via `GGML_VK_PERF_LOGGER`; `test-backend-ops perf` overlaps repeated runs and flatters these
shapes by 35–60%): on the integer-dot path the medium tile is faster up to k = 512 (−2 to −28% for
q8_0 and q4_K, q6_K about even) and slower from k = 1024; f16 wants the large tile. The patch
`vulkan-mmq-small-k` passes k to the selector for the integer-dot matmul and picks the medium tile at
k ≤ 512 on AMD. `test-backend-ops` MUL_MAT 3013/3013, MUL_MAT_ID 1663/1663. contio's b13404 build
(with 7h and 7i), llama-bench, 2048 read per depth, alternating runs, tok/s:

| depth | before | **with 7j** |
|---|---|---|
| 0 | 530.4 / 535.7 | **542.1 / 546.6 (+2.1%)** |
| 32k | 416.0 | **422.2 (+1.5%)** |
| 64k | 396.1 | **402.5 (+1.6%)** |

Tried and dropped: splitting the 260-row matmul into 256 + 4 rows (−1.5%: the small one reads the
whole input again), and ub 4096 instead of 2048 (+0.7–0.8% at 32k/64k, nothing at 0, for more memory).

**8a Decode-tuned Qwen4 quant (2026-12-07).** Writing one token on the 890M takes 54 ms and reads
3.10 GB of weights (~57 GB/s; DDR5-5600 gives 89.6 GB/s in theory, ~82 GB/s to the best kernels). Qwen4 reads 8 of 256 experts
per token but every dense projection in full, and UD-Q4_K_XL keeps those at q8_0: ~7% of the file,
~60% of the bytes per token. Unsloth's whole ladder does this (UD-Q4_K_M too, with a q8_0 output
layer on top): it optimizes quality per file size, where the dense part is cheap.

Requantizing groups of dense tensors to q6_K one at a time (KLD vs Unsloth's Q8_0 over 2 × 16k
tokens of code and of prose; the original UD-Q4_K_XL is at 0.0122 / 0.0142, a micro-batch change
alone gives ~0.0068):

| group → q6_K | saved per token | ΔKLD code | ΔKLD prose |
|---|---|---|---|
| `attn_qkv_gate` | 0.183 GB | +0.0009 | +0.0007 |
| `ssm_out`, `ssm_beta_alpha` | 0.062 GB | +0.0005 | +0.0003 |
| shared experts | 0.030 GB | +0.0006 | +0.0006 |
| attention q/k/v/o | 0.066 GB | +0.0012 | +0.0020 |
| hyper-connections `hc_*` | 0.083 GB | +0.0019 | +0.0022 |
| all of them | 0.424 GB | +0.0030 | +0.0048 |

The catalog variant takes the first two groups (90 tensors, everything else byte-identical):

| | UD-Q4_K_XL | decode-tuned | all dense q6_K |
|---|---|---|---|
| writing (tg128, b13005, `-r 3`) | 18.49 | **19.90 (+7.6%)** | 20.97 (+13.4%) |
| with MTP (2 drafts, one code prompt) | 25.8–26.0 | 26.6–27.3 | – |
| KLD vs Q8_0, code / prose | 0.0122 / 0.0142 | 0.0134 / 0.0151 | 0.0152 / 0.0190 |
| same top token, code / prose | 97.64 / 96.17% | 97.57 / 96.19% | 97.20 / 95.73% |
| retrieval, 6 facts at 61k | 6/6 | 6/6, identical answer | 6/6 |

Published as `f0ld-dev/Qwen4-35B-A3B-UD-Q4_K_XL-qkvssm-Q6K-GGUF` (Apache-2.0, model card with the
method and `tensor-types.txt` to reproduce it with `llama-quantize --allow-requantize
--tensor-type-file`). Next for writing: the matrix–vector kernels themselves reach only 60–80 GB/s
on several of these shapes (ggml-vulkan tuning, upstream), and ~10 ms per token go to ~2200 small
dispatches (fusion, #33745/#33412/#33710 open upstream).

**8b Matrix–vector kernels and fusion (2026-12-07): nothing left to gain.** The memory is 2 × 64 GB
DDR5-5600 SO-DIMM: 89.6 GB/s in theory. Measured on Qwen4's decode shapes (`test-backend-ops perf`,
one token), the matrix–vector kernels already read at 72–80 GB/s, the large ones at ~82 GB/s
(> 90% of the theoretical rate). A grid over ggml-vulkan's tuning knobs (rows per workgroup for
q8_0 / K-quants / MUL_MAT_ID, larger workgroups as on NVIDIA and Intel, the integer-dot path for
q8_0), two passes in reversed order: no setting beats the default by more than the run-to-run noise
(median 2.3% per shape); larger workgroups cost 4–9%. The only candidate, the integer-dot path for
q8_0 (`GGML_VK_FORCE_MMVQ=1`), gives +0.9% in the model (tg128 18.68 vs 18.52, 4 interleaved rounds).

The open fusion PRs #33710 (Qwen4 hc_post) and #33745 (fused MoE expert kernels) cut the dispatches
per token from 2207 to 1927 and pass all tests, but writing speed moves by at most +1.5% (tg128, 3
interleaved rounds, both Qwen4 files): launch overhead is not the bottleneck here.

Where a token's 54 ms go (UD-Q4_K_XL): 3.10 GB of weights at the theoretical 89.6 GB/s would be
34.6 ms (28.9 tok/s); at the ~82 GB/s the best kernels reach, 37.8 ms; the matrix–vector kernels
as they run take 44.5 ms (many are short, 15–30 µs, and don't reach full speed); ~10 ms go to the
serial chain of small operations per layer (GDN, norms, routing, copies). Writing speed now comes
from fewer bytes per token (8a), more tokens per weight read (MTP, several slots) and, longer term,
fewer small dependent steps per layer.
