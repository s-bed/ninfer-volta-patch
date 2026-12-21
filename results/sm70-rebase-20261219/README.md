# Rebase onto 2026-12-19.11 and SM70 vision attention (0006–0012)

This qualification covers the series on `iamwavecut/ninfer-all` release `2026-12-19.11`
(`474a055cb43a3327ef132fbf3a3e3333b9585fa7`): `0001`–`0005` rebased from `2026-12-09.1`
(`b38f0019`), plus six new patches for the Qwen vision tower on SM70. All eleven patches apply
with `git am` on a clean checkout (tree `f0b984b8a`). Both arms were built with
`qualification/build.sh` (CUDA 12.9.86, GCC 13, native SM70, PTX off, CUTLASS v4.4.2 headers).
Hardware: Tesla PG500-216 32 GB, 150 W power limit, driver 580.178.04. One run per arm unless
stated; decode varies by about ±5% between runs on this host.

## Rebase decisions

`0002`–`0004` needed context changes only. The substantive ones:

- `0001`: upstream added `QuantLayout::RowBlocks = 7`, so `VoltaQpn` / `VoltaFp8Qpn` move to 8 / 9.
  Hyper-connection prompt products keep the prepared FP16 planes first and fall back to upstream's
  new `sm70::bf16_product`; `hyper_connection` read/write take both `HyperConnectionOrder` and
  `lookup_verification`. The QSA Volta lookup tile is re-applied on upstream's key-format / paged
  indexer (all four key formats); the earlier done-zeroing / layout-order fix is dropped because
  upstream's `select_workspace` and split state now cover it. The two-stage GDN kernel also
  publishes upstream's `GatedDeltaNetStop` states (templated `Stops`, as upstream's recurrence),
  so calls with and without stops match bit for bit (upstream test `gated_delta_net_stops`).
  DFlash2 full-ring graphs are greedy-only; `verify(exact, context_lookup)` follows upstream.
- `0005`: test order only (the Volta Q6_K case runs before upstream's `kTopK` loop).
- `qualification/scoring.patch`: upstream replaced the per-core scoring loop with
  `runtime/engine/score_window.h` and an executor `score()` that, for `qwen4_exp`, makes prompt
  calls of `min(prefill_chunk, 512)` tokens. The overlay now keeps full `prefill_chunk` (2,048)
  prompt calls in `qwen4_exp`'s `score()` and lets `run_head` hand head tiles of at most
  `max_logit_rows` (512) to upstream's `LogitRows` callback, so `measure.py`'s geometry checks
  hold unchanged. The `model_instance` (2,048-token chunk) and `qwen3_5` (`QUAL_FORWARD`) hunks are
  unchanged; the perplexity report drops `score_tile_tokens`.

## New patches

| Patch | What | Default | Switch |
|---|---|---|---|
| `0006-sm70-vision-packed-attn-hmma` | Packed vision attention (head dim 72) on WMMA 16×16×16 FP16 tensor cores with FP32 accumulation, instead of the generic kernel's emulated SM80 BF16 MMA / `ldmatrix` | on (SM70) | `NINFER_VOLTA_PACKED_ATTN=0` |
| `0007-sm70-vision-attn-single-pass` | One pass with a lazily moved softmax offset (moves only when a key block's max exceeds it by > 2^8); adds a `LargeLogits` test profile | on | same |
| `0008-sm70-vision-attn-kv-prefetch` | Next K/V block loaded into registers during the current block's compute; 247 registers, `STACK:0 LOCAL:0`, 2 blocks/SM | on | same |
| `0009-sm70-bf16-wide-route-odd-k` | BF16 weights with K % 8 == 0 and K % 64 != 0 (vision `fc2`, K = 4,304) take the wide FP16 CUTLASS route from 65 columns instead of cuBLAS SIMT `magma_sgemmEx` | on | `NINFER_VOLTA_Q45_GEMM=0` |
| `0010-tests-softmax-plain-packed-only` | `ninfer_softmax_attention_test --plain-packed-only` runs only the plain / packed suite | test only | — |
| `0011-sm70-vision-attn-fp32-score-scale` | Q staged unscaled (BF16→FP16 exact), scale applied to FP32 scores: removes ~2^-11 relative error on large logits; adds `LargeLogitsHigh` profile | on | revert patch |
| `0012-sm70-vision-attn-tail-and-range` | P staged ×2^7 (P ≥ 2^-23 keep ≥ 8 significant bits); a warp holding smaller P first runs a tensor-core correction pass with what FP16 loses (×2^22). Finite BF16 beyond 65,504 shows up as a non-finite score or output and the tile is recomputed with Q/K/V restaged ×2^-e. Adds `ProbabilityTail` and `WideRange` profiles | on | revert patch |

## Operation tests

All 22 tests pass on the patched build ([logs](raw/logs/)): the 20 that `build_checks.py --tests`
selects for this tree, plus `ninfer_qsa_indexer_test` (touched by `0004`) and
`ninfer_moe_experts_gguf_test` (`0005`). Also passing: `ninfer_softmax_attention_test
--plain-packed-only` (`0006`–`0008`, `0010`–`0012`) and `ninfer_linear_bf16_a16_test` with
`NINFER_VOLTA_Q45_GEMM=0` (`0009` off).

## Teacher-forced quality (`measure.py` `quality()`)

Same procedure as `measure.py`: depth-32,768 prose fixture, one disjoint 8,192-token window,
`pg500.json` device profile, `NINFER_PREFILL_ALIGN=0`. Both models produced prompt-call widths
2,048, 2,048, 2,048, 2,047, head tiles summing to 8,191 with a 512-row maximum, and identical
target streams on both arms ([reports](raw/ppl/)).

| Model | KV | Stock perplexity | Patched perplexity | Top token agreed | Max abs logit difference (positions 127 / 2047 / 4095 / 8189) |
|---|---|---|---|---|---|
| 35B Qwen4-35B-A3B UD-Q4_K_M (+MTP, DFlash2 Q8 drafter), BF16 n-gram table on disk | fp8 | 38.0394 | 38.0438 | 4 of 4 | 1.562 / 0.848 / 0.875 / 0.633 |
| 27B Qwen3.8-27B mixed Q4/Q5/Q6 g64 | int8 | 43.5217 | 43.5356 | 4 of 4 | 0.115 / 0.079 / 0.101 / 0.068 |

## Serving (35B Q4_K_M, DFlash2, fp8 KV, `--max-concurrency 4`, chunk 4,096)

One server per arm. Greedy parity (3 prompts, temperature 0, seed 1, 300 tokens): patched,
patched with both vision switches off and stock are byte-identical.

| Workload | Stock | Patched | Patched, vision switches off |
|---|---|---|---|
| Prefill 4K / 16K / 64K target, tok/s | 1,231 / 1,473 / 1,980 | 2,856 / 3,004 / 2,910 | 2,861 / 2,987 / 2,908 |
| 32K prompt: TTFT s / decode tok/s | 11.21 / 97.1 | 9.17 / 106.1 | 9.24 / 99.5 |
| Decode code / prose / JSON, tok/s (2 runs) | 169, 171 / 91, 108 / 283, 252 | 173, 187 / 109, 112 / 299, 298 | 180, 181 / 110, 106 / 291, 290 |
| Concurrency 1 / 2 / 4 / 8, aggregate tok/s | 167 / 195 / 210 / 215 | 180 / 196 / 213 / 211 | 182 / 189 / 214 / 211 |

### Images (first request per size = cold vision tower)

Same server, three synthetic PNGs (1024, 1920, 2560 px wide; `sha256` prefixes `0696765c`,
`160ef1b6`, `da02ba77`). A 1024 px warm-up runs first, then 4 requests per size; repeats of the
same image reuse cached vision embeddings, so the cold (first) request is the vision-tower cost.

| Width | Stock cold / repeat s | Patched cold / repeat s | Vision switches off cold / repeat s |
|---|---|---|---|
| 1920 | 4.66 / 0.90 | 1.71 / 0.78 | 4.49 / 0.79 |
| 2560 | 11.65 / 1.52 | 3.28 / 1.25 | 11.33 / 1.25 |

The xbench image pass (one cold request each, different prompt) agrees: 1024 / 1920 / 2560 px take
0.84 / 4.64 / 11.67 s on stock, 0.55 / 1.70 / 3.30 s patched and 0.83 / 4.52 / 11.38 s with the
switches off. The 2560 px log-reading check (IP on line 12, status on line 27) is correct on all
arms.

## Artifacts

Same files in every arm; SHA-256 and sizes in [artifacts.sha256](artifacts.sha256). They are local conversions, not the
release files in `results/artifacts.sha256`, so the numbers here compare arms on identical weights rather than reproduce
the ledger's runs.

## Review follow-up (after the first push)

Rebuilt with the three review fixes (0007 message, 0007 shared-memory term, 0011 comments; tree `c661979b3`).
`ninfer_softmax_attention_test` (full and `--plain-packed-only`) passes, greedy parity is still byte-identical to stock,
and image times are unchanged (1,920 / 2,560 px cold 1.72 / 3.28 s). Logs: [raw/followup-log.txt](raw/followup-log.txt).

### Cache checks (`cache_checks.py`)

All seven checks pass on both models: cold miss, exact reuse with identical text, branch reuse, restore after pressure
with identical text, host tier used, evictions, host-to-device restore traffic. [checks](raw/cache/)

| Model | Host capacity | Host occupied | Restore H2D | Evictions |
|---|---|---|---|---|
| 35B | 110.1 GB | 1.06 GB | 160 MB | 1 |
| 27B | 110.7 GB | 1.77 GB | 431 MB | 325 |

### Long context (`long_context.py`, chunk 2,048, 1,000-token prose output, 512-token copy)

35B runs use `--full-draft-head` (our artifact stores no separate proposal head, so the default indexed head refuses
to load). With this artifact the stock binary reports `mtp` as its speculative backend while the patched binary runs
`dflash2`, so the 35B decode column compares different drafters; prefill and TTFT compare the same work.
[measurements](raw/long/)

| Model | Depth | Stock prefill tok/s / TTFT s | Patched prefill tok/s / TTFT s | Stock decode | Patched decode |
|---|---|---|---|---|---|
| 35B | 32,768 | 2,341 / 14.01 | 2,809 / 11.68 | 93.3 (mtp) | 105.6 (dflash2) |
| 35B | 65,536 | 2,329 / 28.16 | 2,774 / 23.65 | 100.5 (mtp) | 112.7 (dflash2) |
| 35B | 131,072 | 2,050 / 63.99 | 2,694 / 48.71 | 96.2 (mtp) | 104.4 (dflash2) |
| 27B | 32,768 | 583 / 56.23 | 714 / 45.88 | 30.5 | 31.5 |
| 27B | 65,536 | 479 / 136.95 | 630 / 104.03 | 29.9 | 30.1 |
| 27B | 131,072 | 355 / 369.77 | 510 / 257.01 | 25.5 | 26.8 |

Patched copy (512 tokens, every draft accepted): 35B 338 / 336 / 332 tok/s and 27B 143 / 127 / 103 tok/s at
32K / 64K / 128K. Patched warm replay: the repeat reuses 32,767 / 65,535 / 131,071 of the prompt tokens on 27B
(TTFT 0.08 / 0.10 / 0.36 s) and 32,512 / 65,280 / 130,560 on 35B (TTFT 0.40 / 0.38 / 0.71 s).

## Review follow-up 2: probability tail and BF16 range (`0012`)

`0012` (tree `ea17cf337`, all twelve patches apply with `git am` on `474a055c`; `6102d16e5` before the comment-only review fix, same code) keeps the two FP16 staging limits
from the automated review out of the results:

- **Probability tail.** P is staged times 2^7 (at most 2^15), so every P ≥ 2^-23 of the row offset keeps at least
  8 significant bits, the precision of the generic kernel's BF16 P. A warp holding a smaller P first runs a
  tensor-core correction pass over the 16-key steps that hold one: what the FP16 rounding of P × 2^7 loses, staged
  times 2^22 into the same O (scaled to that unit around the pass). Only P below 2^-53 of the offset are dropped.
- **BF16 beyond 65,504.** Staging is unchanged. A finite value beyond FP16's range shows up as a non-finite score
  (an FP32 sum per key block) or output, and only then the block recomputes the tile in safe mode: each Q tile and
  K/V block restaged times 2^-e, Q's and K's exponents folded into the FP32 score scale, V's only growing across
  key blocks (O rescaled when it does). Safe-mode staging is out of line.

Kernel: 255 registers, `STACK:0 LOCAL:0`, still 2 blocks/SM.

**Regression cases** (`--plain-packed-only`, [logs](raw/p2fix/)). On `0011` all four fail: the review's case
returns 0 instead of 0.108509, the wide-range cases return non-finite values. On `0012` all pass:

| Case | Reference max | Max abs error | Relative L2 / limit |
|---|---|---|---|
| Probability tail, T = 4,096 (the review's case) | 0.10851 | 0.00011 | 0.41 |
| Probability tail, 2 segments, dominant key in block 2 | 13.31 | 0.00055 | 0.016 |
| Wide range, 3 segments (cu-arena) | 131,072 | 411 | 0.32 |
| Wide range, 3 segments (uniform) | 131,988 | 455 | 0.29 |

`ninfer_softmax_attention_test` (full, run with llama-swap unloaded: its causal-cache case needs more memory than is
free next to a loaded model) and `--plain-packed-only` pass.

**Speed.** Isolated kernel ([kernel-bench.cu](raw/p2fix/kernel-bench.cu), [numbers](raw/p2fix/kernel-bench.txt)):
within 3% of `0011` on ordinary logits; when most blocks need the tail pass (wide logit spreads) up to +55%.
Same server and images as above, `0011` and `0012` built from the same tree and measured in the same window
(cold / repeat s; [logs](raw/p2fix/)):

| Width | `0011` | `0012` | `0012` without the tail pass (diagnostic build) |
|---|---|---|---|
| 1024 | 0.37 / 0.37 | 0.37 / 0.37 | 0.36 / 0.36 |
| 1920 | 1.73 / 0.78 | 1.79 / 0.78 | 1.72 / 0.78 |
| 2560 | 3.28 / 1.24 | 3.58 / 1.25 | 3.36 / 1.24 |

The cold vision tower costs 0.5–9% more than `0011` (+0.5 / +3 / +9% at 1024 / 1920 / 2560 px; still 2.6–3.3× faster than stock), nearly all of it the tail
pass: real vision activations hold P below 2^-23 of the offset in many blocks. Greedy parity with stock is still
byte-identical and the 2,560 px log-reading check is correct.

## Not covered

- Donor (`ninfer-volta`) arms and the README's historical long-context tables were not re-measured; the tables above are
  the current-base comparison.
- No Nsight profiles or `memcheck` runs on this base.
- The FP16 probability tail and the BF16 range (automated review, P2) are handled by `0012`; see
  [Review follow-up 2](#review-follow-up-2-probability-tail-and-bf16-range-0012).
