# Changelog

## Unreleased

### Rebase onto 2026-12-19.11 and SM70 vision attention (R1219)

`0001`–`0005` now apply to `iamwavecut/ninfer-all` release `2026-12-19.11`
(`474a055c`). The main adjustments are in `0001`: Volta quant layouts renumbered
after upstream's new `RowBlocks`, hyper-connection products ordered ahead of
upstream's `sm70::bf16_product`, the QSA lookup tile re-applied on the paged
indexer, and the two-stage GDN kernel publishing upstream's stop states.
`qualification/scoring.patch` follows upstream's new `score()` while keeping
2,048-token prompt calls and head tiles of at most 512 rows.

`0006`–`0012` add a tensor-core path for the Qwen vision tower on SM70: packed
vision attention on WMMA FP16 with FP32 accumulation in a single pass with K/V
prefetch, a wide FP16 route for the BF16 `fc2` weight (K = 4,304), an FP32
score-scale fix for large logits, and (`0012`) a tensor-core correction pass for
softmax probabilities below 2^-23 of the row offset plus a safe-mode recompute
(power-of-two restaging) for finite BF16 values beyond 65,504. `NINFER_VOLTA_PACKED_ATTN=0` and
`NINFER_VOLTA_Q45_GEMM=0` restore the generic kernels.

On the 35B Q4_K_M server, a cold 2,560 px image fell from `11.65 s` to
`3.28 s` and a 1,920 px image from `4.66 s` to `1.71 s`; with both switches off
the times return to stock (`11.33 s`, `4.49 s`). Prefill at the 4K / 16K / 64K
targets measured `2,856` / `3,004` / `2,910` tok/s against stock `1,231` /
`1,473` / `1,980`. Greedy text is byte-identical across stock, patched and
switches-off. Teacher-forced perplexity over 8,191 targets: 35B `38.0394` →
`38.0438`, 27B `43.5217` → `43.5356`, top token agreed at all sampled positions.
All 22 operation tests pass.
[R1219 measurements](results/sm70-rebase-20261219/README.md)

### 35B Q6_K routed MoE prefill (P2)

`patches/0005-sm70-q6k-moe-prefill.patch` adds a native SM70 matrix schedule
for the resident 2,048 × 512 Q6_K routed down projection in expert calls of
2,048 through 32,768 tokens. Two warps decode the existing GGUF records
in place and one stages activations while four issue HMMA. The kernel uses the
existing scaled FP16 activation plane and accumulates in FP32.
[P2 measurements](results/sm70-p2/README.md)

### 35B sparse QSA BlockUnion prefill (P1)

`patches/0004-sm70-qsa-block-union.patch` ports the 8-query `BlockUnion`
shared-KV prefill path from `drcain1/ninfer-volta` (`ccad49ba`) to
`ninfer-all`'s `Q16/KV2` FP8 row-scaled sparse attention route (`tokens >= 64`)
on SM70. `classify_tiles_volta` groups eight consecutive queries into dense
prefix, sparse block union (up to `1,280` unique 4-token blocks), or fallback
tiles using the existing `WorkspaceArena` (`0 MiB` peak VRAM change).
`qsa_volta_hmma_union_kernel` shares one vectorized 16-byte FP8 dequantization
and transposed `V_t` tile across all eight warps under 96 KiB SMEM carveout
while preserving per-head power-of-two query scaling, `pv_scale = 2^15`, and
exact FP32 subnormal-probability accumulation without stack spills (`STACK:0
LOCAL:0` on all four kernels, eliminating the prior `STACK:256` spill).

In the 35B 8K Nsight prefill trace, QSA kernel time fell from `526.0 ms` to
`270.7 ms` (`1.94×` faster; total CUDA time `2,754.4 → 2,496.9 ms`). Paired
warm-cache chunk-2048 NVFP4 prefill rose `+9.9%` at 8K (`2,955.37 → 3,248.27
tok/s`) and `+7.1%` at 32K (`2,938.70 → 3,148.65 tok/s`). Matched Q4 chunk-4096
cold prefill rose to `3,219.18` (+8.2%), `3,142.07` (+8.4%), and `3,000.69`
(+10.3%) tok/s at 32K, 64K, and 128K. `ninfer_sparse_attention_test`,
`compute-sanitizer` `memcheck` and `racecheck`, and 35B 8,191-token perplexity
(`38.8114` vs stock `38.8504`) all pass. [P1 results](results/sm70-p1/README.md)

### 35B BF16 n-gram table with disk residency baseline

Switched Qwen4-35B-A3B from the RAM-resident `IQ4_NL` n-gram table to the
external `BF16` table (`Qwen4-35B-A3B-ngram-table-BF16-ninfer-v3.ninfer`,
`2dae8282…`) with `--ngram-residency disk` (default buffered I/O) in
`qualification/measure.py` and the live `qwen4-35b-a3b-q4-1m-nvp` llama-swap
profile (freeing RAM for a 40.9 GiB auto-sized host KV cache).

Refreshed all matched Q4 35B README benchmark tables (32K, 64K, and 128K cold
prose, 512-token copy, warm prompt-cache replay, and 64K 2,000-token FP8/INT8
indexed/full proposal-head sweeps) using the verified stock build
(`.work/stock-v5`, `4a901daf…`) and the current patched build
(`.work/main-535a04a-build`, `6fd61b0b…`, including `0001`–`0003`) on the warm
OS page cache (`< 3 ms` total table stall per run). Cold prose measured
`2,974.71 / 113.71`, `2,899.09 / 116.56`, and `2,720.22 / 109.01` tok/s
(prefill / client decode) at 32K, 64K, and 128K; warm replay reached `118.96`,
`117.50`, and `115.60` sustained client tok/s; and 64K 2,000-token FP8 indexed
reached `117.47` client tok/s with byte-identical text between indexed and full
heads within each KV dtype. [Matched Q4 evidence](results/sm70-decode/q4-matched.json)

### 27B proposal top-k loads (D8a, partial)

`patches/0003-sm70-q4-topk-paired.patch` has `q4_quad_topk` load two groups of
the Q4 proposal head before their products. The kernel fell from 1,384 µs to
1,032 µs a call, and 27B DFlash2 decode rose 0.2–0.4% with identical text.
`NINFER_VOLTA_Q4_TOPK_PAIRED=0` restores the release kernel. A trial of the
35B routed MoE decode (D5) is recorded in the same results without a patch.
[D8a and D5 trials](results/sm70-d8a-d5/README.md)

### 35B DFlash2 drafter sliding-window attention (D1)

`patches/0002-sm70-swa-hmma.patch` adds a tensor-core kernel for the causal
window-2048 split route with 16 query heads over 2 KV heads at 1–8 query
tokens and any ring occupancy. It replaces the scalar full-ring kernel and the
release split kernel on that route. Q, K and V go to FP16 after exact
power-of-two shifts, the running P × V accumulator stays in the original
unscaled FP32 range, nonzero BF16 probabilities below `2^-31` accumulate in FP32
from the staged V tile, and any non-representable tile replays in FP32 from the
BF16 operands. `NINFER_VOLTA_SWA_HMMA=0` restores the previous routing.

On full rings the kernel ran 2.0–4.3 times faster than the scalar kernel in
paired op-test launches. In 35B DFlash2 decode (`HMMA=1` vs `HMMA=0`), tokens/s
rose 1.3–3.7% across the 8K, 32K, short-reasoning, 58-token and 1,894-token
prompts with identical generated text. On the matched `UD-Q4_K_M` benchmark,
D1 raised client decode by 2.91–4.17% in single-binary `HMMA=1` vs `HMMA=0`
cold prose (32K–128K) and 64K 2,000-token FP8 indexed runs, and by 3.71–4.22%
in 32K–128K warm replay vs the `0001`-patched baseline (copy neutral within
0.10%), with byte-identical streamed text across all `HMMA=1`, `HMMA=0`, and
`0001`-patched runs. The sliding-window test gained 121 cases, including
mixed-binade, probability-underflow, replay-range-overflow, and
wide-V-frame-jump profiles, and the graph-crossing probe now recognizes the
kernel. [D1 results](results/sm70-d1/README.md) ·
[Matched Q4 A/B evidence](results/sm70-d1/q4-matched-ab.json)

### 27B copy verification

Eligible packed NVFP4 and FP8 projections now use two prepared eight-column
tiles inside the 16-column verifier. Each tile applies the existing BF16
corrections and accumulates in FP32. At 32K, the NVFP4 down and gate/up
projections fell from 1,479 ms to 29 ms per traced round.

Copy decode reached 172.63, 151.15, and 119.94 tokens/s at 32K, 64K, and 128K.
Each request copied 512 tokens exactly and accepted 479 of 479 drafts in
32 rounds. The NVFP4 and FP8 projection tests and the two-lane MTP n-gram test
passed. The six cold and warm 27B prose runs reproduced the prior output
and verification round counts.

The archived donor's Messages copy run now uses the release's zero presence
penalty. The 32K donor completed the exact 512-token copy with standard
model stop handling. The earlier run's `<|im_end|>` token and sampling
settings are preserved in the evidence. [Copy measurements](results/sm70-decode/long-context-copy.json)

### 27B DFlash2 context K/V

Added native SM70 Q8 projection for single-sequence context commits with 9–16
columns. The kernel reuses each Q8 weight group across two eight-token tiles,
applies group scales in FP32, and uses the existing activation corrections for
BF16 values that require FP32. It reads the existing row-split weights and
preserves the BF16 cache layout, ring indexing, and validity checks. Callers
with only the original scratch capacity continue through the existing path.

| PG500-216 measurement | v14 | Candidate |
| --- | ---: | ---: |
| Width-16 context operation, median of three CUDA Graph timings | 559.36 µs | 339.89 µs |
| 8K trace, context projection, staging, and key postprocessing | 0.615 ms/round | 0.370 ms/round |
| Mean client decode across two cold 8K prompts, 300 output tokens each | 45.90 tok/s | 46.05 tok/s |

The FP64 operation suite passed, including high-range BF16 input, wrapped cache
positions, and graph replay. The native projection and staging kernels both
reported `STACK:0 LOCAL:0`. The matched requests returned identical text and
had identical round and acceptance counts. The regenerated mail patch applied
to a fresh checkout of `b38f0019` and built for native SM70 there.

The qualification logs and trace are under `.work/runs/wave1-recheck`.
The matched v14 request control is under `.work/runs/wave1-http/conv-v14`.

### 27B drafter convolution preparation audit

Closed the convolution preparation investigation after matching the donor's
activation staging, control projection, and reduction to the v14 trace.
Including RMSNorm on both sides, the preparation cost was 0.691 ms per round
on v14 and 0.505 ms on the donor. The 0.186 ms gap is below the roadmap's
0.2 ms cutoff.

The two native MMA trials were slower in isolated width-eight tests. The
FP32 row-reduction trial passed the operation suite and saved 0.013 ms per
round in the projection and reduction, with effectively identical total GPU
time per traced round. The release keeps its existing convolution route.
Trial evidence is under `.work/runs/wave1-{conv-micro,http,recheck,conv-rows}`.

### Prefill chunk and 35B proposal-head benchmarks

Completed Wave 0. Chunk 4096 improved cold prefill by about 5.1% on 27B and
by 3.4–5.6% on 35B across the tested 8K and 32K prompts. Peak VRAM increased
by 310 MiB and 3,276 MiB, respectively. The 35B indexed DFlash2 head improved
client decode by 0.9% at 8K, 4.4% at 32K, and 3.2% on the short reasoning
prompt. Each of the four matched request pairs returned identical text.
[Configuration benchmarks](results/configuration-parity.md)

### README long-context benchmarks

Refreshed the primary cold and warm tables at 32K, 65K, and 128K with the
current native SM70 build. The new patched runs used chunk 4096 on both models
and the indexed adaptive DFlash2 head on 35B. The tables label the earlier
stock and donor controls, and the linked data retains the previous patched
runs for comparison. [Long-context benchmarks](README.md#long-context-benchmark)

Added a copy-decode column for the patched build at all three context depths.
The cold source-copy requests require 512 tokens matching the source and
accepted n-gram drafts. The results record the client decode rate and draft
counts for the 27B copy drafter and 35B context lookup.
[Copy-decode measurements](results/sm70-decode/long-context-copy.json)

Measured the stock and archived donor copy workloads at the same three depths
and included copy speed in each engine's README cell. The 27B donor uses its
adaptive MTP path for this workload, and its 32K request stopped after an exact
310-token prefix. The 35B donor uses context lookup.

### 35B Q8 projections during eight-token verification

Added a native SM70 tensor-core route for the 35B model's eligible Q8
projections in eight-token greedy lookup verification. A separate CUDA
graph covers the lookup pass, including projections that share an input.
The route keeps the stored Q8 layouts and FP32 accumulation, restores BF16
values that cannot be represented exactly in the prepared FP16 plane, and
uses the warp reduction when the input needs a full replay.

| Prompt tokens | Previous copy tok/s | Current copy tok/s | Donor copy tok/s |
| ---: | ---: | ---: | ---: |
| 32,768 | 327.18 | 348.00 | 451.52 |
| 65,536 | 320.56 | 339.86 | 437.74 |
| 131,072 | 306.07 | 327.01 | 422.35 |

All three runs copied 512 tokens exactly and accepted 447 of 447 lookup
drafts in 64 rounds. The Q8 linear and SwiGLU tests passed. The prepared
projection passed FP64 comparisons for ordinary inputs, inputs requiring
corrections, and inputs requiring a full replay. All touched kernel variants
reported zero stack and local memory use. The 32K cold and warm prose checks
both returned the same text as the preceding build. [Benchmark evidence](results/sm70-decode/long-context-copy.json)

### 35B lookup verification on Volta

The eight-column verifier uses split-K tensor cores for BF16
hyper-connections. It packs the combined Q8 GDN input weight in device
memory and shares one prepared activation across QKV and z. The fused
GDN launch also computes causal convolution and controls and saves raw QKV
for prefix commit. The sparse indexer prepares each query once per layer
and scores block tiles in FP32.

The 32K and 128K traces copied 512 tokens exactly and accepted all 447
proposals in 64 rounds. At those depths, verification averaged 21.47 and
21.97 ms per round, down from 23.32 and 24.84 ms. The 144-CTA MoE schedule
and separately staged Q6 head increased latency in the trial.
[Verification traces](results/sm70-decode/copy-35b-verification.json)

### 35B prose verification dispatch

Restricted the eight-column Volta hyper-connection and sparse-indexer
routes to context lookup. The indexer workspace estimate includes the
alignment padding before the prepared queries. Cold 32K prose recovered
from 101.53 to 108.82 tokens/s as
DFlash2 rounds fell from 573 to 527. All six 1,000-token
cold and warm prose continuations match the pre-fusion build. Copy decode
measured 377.84, 375.62, and 369.35 tokens/s at 32K, 64K, and 128K, with
447 accepted drafts in 64 rounds at every depth.
[Prose recovery](results/sm70-decode/35b-prose-recovery.json)
