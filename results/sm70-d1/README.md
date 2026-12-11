# D1: SM70 tensor-core sliding-window split partials

`patches/0002-sm70-swa-hmma.patch` applies on top of `0001-volta-prefill.patch`
(v14). It adds `sm70_swa_hmma_partial<T>` for the causal window-2048 route with
16 query heads over 2 KV heads (the 35B DFlash2 drafter) at `T = 1..8` and any
ring occupancy. It replaces `sm70_causal_window_partial` (`T <= 6`, full ring
only) and the release split kernel on that route. `NINFER_VOLTA_SWA_HMMA=0`
restores the v14 routing in the same binary, which is how every A/B below was
run.

Measured on another Tesla PG500-216 (32 GB, VBIOS 88.00.9C.00.01) in a
Proxmox VM, held at a 150 W power limit, CUDA 12.9, on release `2026-12-09.1` +
v14 + this patch. Host, cooling and power limit differ from the qualification
host, so compare the HMMA=1 and HMMA=0 columns rather than the absolute numbers
against the README.

## Kernel

- One block per KV head and release split. All 8 warps stage each 32-key K/V
  tile and prefetch the next tile into registers. Warps `0..T-1` own the query
  tokens; each warp's 8 rows are its token's 8 query heads, so every staged tile
  serves `8 x T` rows. QK^T and P x V use `mma.m8n8k4` with FP32 accumulation,
  following the donor's GQA kernel (`third_party/volta/NOTICE`).
- Operands are converted to FP16 after exact power-of-two shifts: one per warp
  for Q, one per tile for K and V, chosen from the largest BF16 exponent. The
  tensor-core products therefore equal the BF16 products. Any tile (or Q block)
  that still does not round-trip, because of a binade spread beyond FP16's
  33-binade window, a shift beyond +-60, Inf or NaN, replays its scores and
  P x V in FP32 from the original BF16 operands. The P x V accumulator carries
  the V tile's shift as its frame; frame changes fold into the softmax rescale.
- Statistics and partials keep the release layout, units, split ownership and
  BF16 rounding of P for P x V.
- `cuobjdump --dump-resource-usage`: `REG:156-160 STACK:0 LOCAL:0` for
  `T = 1..8` (dynamic shared memory up to 44.5 KB at `T = 8`).

A first version used `T` warps per block and required exactly
FP16-representable values (no shifts). It was 1.6-3.3x slower than
`sm70_causal_window_partial` on full rings: with uniform data, about one tile in
eight held a value below `2^-17`, sending that tile to FP32 replay, and the
slowest split sets the kernel time. The shifts remove that dependence on the
data.

## Op test

`test_sliding_window_attention` gains 112 cases: `T = 1..8` over contexts
0, 1, 31, 33, 700, 2047, 2048, 2049 and 4133, partial valid columns, the
`WideBf16PaddedLane` profile, and a new `MixedBinades` profile. `MixedBinades`
steps V by `2^10` every 32 ring slots (accumulator frame changes) and places
K/V values `2^-40` below the rest in every 97th slot (FP32-replayed tiles mixed
with tensor-core tiles). All cases pass with HMMA=1 and HMMA=0.

Paired launch times from the op test (Nsight Systems, same case order in both
runs, production model resident on the GPU, so absolute times are noisy):

| T | full ring, v14 `sm70_causal_window_partial` | full ring, D1 | partial ring, release split kernel | partial ring, D1 |
|---|---|---|---|---|
| 1 | 31.3 us | 16.1 us | 131.6 us | 17.0 us |
| 2 | 45.4 us | 17.2 us | 130.1 us | 19.0 us |
| 3 | 46.6 us | 14.3 us | 122.7 us | 19.8 us |
| 4 | 66.7 us | 17.8 us | 126.2 us | 18.8 us |
| 5 | 82.4 us | 20.1 us | 126.3 us | 20.5 us |
| 6 | 90.7 us | 21.3 us | 116.9 us | 23.3 us |
| 7 | - | - | 134.1 us | 23.1 us |
| 8 | - | - | 139.3 us | 25.9 us |

`T = 7, 8` always took the release kernel in v14. The `MixedBinades` cases
replay tiles in FP32 by design and are excluded from this table (70-190 us).

## 35B DFlash2 decode

Target and configuration follow `results/configuration-parity.json`: the
WaveCut base at `da0baf45…` (WaveCut revision `dc483b89`; the repository tip
since 2026-12-07 carries a different MTP block), the IQ4_NL table `3e80ff27…`,
and the RadixArk DFlash2 drafter (weights commit `cb9d9b21`, attached with
`attach_dflash2.py --matrix-format q8_0`; composed artifact
`5c9cd769…`, not byte-identical to `00a342b1…`). Server flags:
`--prefill-chunk 4096 --spec dflash2 --cuda-graph --kv-dtype fp8 --draft-tokens 7
--full-draft-head --adaptive-mtp --draft-min-p 0.5 --no-prefix-reuse`.
`qualification/decode.py --cases 35b-patched-dflash2 --adaptive --draft-tokens 7
--draft-min-p 0.5`, four passes ordered HMMA=1, 0, 0, 1.

Decode tokens/s (engine), mean of two passes each:

| Prompt | HMMA=0 (v14 routing) | HMMA=1 (D1) | Change |
|---|---|---|---|
| 8K prose 1 | 98.58 | 100.39 | +1.8% |
| 8K prose 2 | 102.38 | 106.17 | +3.7% |
| 32K prose (`--long`) | 94.12 | 97.17 | +3.2% |
| Short reasoning | 207.46 | 210.08 | +1.3% |
| Short prose, 58 tokens (`--shorter-prose-only`) | 104.05 | 106.44 | +2.3% |
| Medium prose, 1,894 tokens (`--shorter-prose-only`) | 115.34 | 119.14 | +3.3% |

The generated text was byte-identical in all four passes for every prompt in
the first set (every request ran to 300 tokens). D1 changes some draft
proposals (8K-1: 172 vs 169 rounds, acceptance 0.105 vs 0.110), and a
repeated HMMA=0 pass also varied on short reasoning, so the proposals have some
run-to-run jitter of their own. TTFT is unchanged (within 0.2%).

Per-pass results: `pass{1..4}-hmma{1,0}/` and `d1sp-pass{1..4}-hmma{1,0}/`.

## Graph crossing

`qualification/swa_graph_probe.cpp` now labels `sm70_swa_hmma_partial` as
`hmma`. With D1, `swa_graph_crossing.py` requires that kernel on both sides of
the 2048-token ring and keeps the per-width handle and cold-reuse checks; it
only drops the requirement that handles differ across the boundary, since one
kernel serves both ring states. The engine still captured separate graphs at
the boundary.

| Run | Result | Replays short / full | Last short / first full |
|---|---|---|---|
| HMMA=1 | PASS | 76 / 67 | 2047 / 2051 |
| HMMA=0 (unchanged check) | PASS | 74 / 67 | 2044 / 2052 |

Evidence: `crossing3-hmma1/`, `crossing3-hmma0/`.

## Matched `UD-Q4_K_M` verification (review revision)

After fixing the unscaled FP32 running accumulator and sparse FP32 accumulation
for BF16 probabilities below `2^-31` (`REG:178 STACK:0 LOCAL:0` for `T = 1..8`,
`+9` focused regression cases in `test_sliding_window_attention` for `+121`
total), the qualification host PG500-216 (150 W) ran the matched non-abliterated
WaveCut `UD-Q4_K_M` artifact (`01dd7838…`) with the RAM-resident `IQ4_NL` table
(`3e80ff27…`), chunk 4096, FP8 KV, indexed-head adaptive DFlash2 K7
(`--draft-min-p 0.5`), and eight-token context lookup.

- Op tests: `test_sliding_window_attention` (`HMMA=1` and `0`) PASS;
  `test_linear_topk` (`PAIRED=1` and `0`) PASS.
- Graph crossing on `UD-Q4_K_M`: `swa_graph_crossing.py` PASS for `HMMA=1`
  (`kernel=hmma`, 70/70 and 72/74 replays) and `HMMA=0` (`kernel=split`).

Single-binary `HMMA=1` vs `HMMA=0` (`56a7b092…`), client decode tok/s:

| Workload | Depth | `HMMA=0` | `HMMA=1` | Change |
|---|---:|---:|---:|---:|
| Cold prose (1,000 tok) | 32K | 118.95 | **123.48** | **+3.81%** |
| Cold prose (1,000 tok) | 64K | 107.51 | **111.46** | **+3.68%** |
| Cold prose (1,000 tok) | 128K | 111.47 | **114.71** | **+2.91%** |
| 64K FP8 indexed (2,000 tok) | 64K | 108.22 | **112.74** | **+4.17%** |

Fixed `HMMA=1` (`56a7b092…`) vs the committed `0001`-patched baseline
(`369cbb7b…` in [q4-matched.json](../sm70-decode/q4-matched.json)), client
decode tok/s:

| Workload | Depth | `0001` patched | Fixed `HMMA=1` | Change |
|---|---:|---:|---:|---:|
| Warm prose (sust. / peak) | 32K | 115.39 / 133.00 | **120.25** / 137.00 | **+4.22%** |
| Warm prose (sust. / peak) | 64K | 110.42 / 135.00 | **114.52** / 127.01 | **+3.71%** |
| Warm prose (sust. / peak) | 128K | 105.58 / 113.00 | **109.99** / 120.00 | **+4.18%** |
| Exact copy (512 tok, 447/447) | 32K / 64K / 128K | 346.72 / 343.72 / 338.56 | **346.98 / 343.90 / 338.91** | +0.05% to +0.10% |

Every matched `UD-Q4_K_M` request produced byte-identical `output_text_sha256`
between `HMMA=1`, `HMMA=0`, and the `0001`-patched baseline in
[q4-matched.json](../sm70-decode/q4-matched.json) (not stock vs patched).
Full digests, launch flags, counters, and op-test records:
[q4-matched-ab.json](q4-matched-ab.json).

## Not covered

- The 27B DFlash2 drafter (the TODO's scope extension) was not run here: the
  route is restricted to 16 query / 2 KV heads at window 2048, and the 27B
  drafter's geometry was not checked.
- `qwen4_exp/executor.cpp` still keeps the `w <= 6` / full-ring proposal graph
  split. D1 no longer needs it, so that split can be removed in a follow-up.
