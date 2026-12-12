# Volta SM70 Speed-Parity Roadmap (`TODO.md`)

Target: close the remaining prefill and decode throughput gaps between `ninfer-volta-patch` (v14 on `iamwavecut/ninfer-all` `2026-12-09.1`, `b38f0019`) and the donor (`drcain1/ninfer-volta`, `ccad49ba`) on the 150 W Tesla PG500-216 (32 GiB V100, native `sm_70`, PTX disabled).

---

## 0. Token-Budget & Session Discipline (Read First Every Session)

Previous high-effort sessions hit account/context quota mid-run when reading large JSON artifacts or testing multi-kernel bundles at once. Every future agent session executing an item from this file **must** obey these rules:

1. **One item, one commit, one checkpoint**: Execute **at most one** numbered task (`D1`, `D2`, `P1`, …) per session. Write findings and microbenchmark numbers to disk before starting anything else.
2. **Never read large JSONs or full patches raw**:
   - Do **not** call `read_file` on `results/sm70-decode/decode-300.json` (524 KB), `diagnostics.json` (1.1 MB), `carbon-review/measurements.json`, or the full `patches/0001-volta-prefill.patch` (5,200+ lines).
   - Extract specific fields via a 10-line `python3 -c` query, and read source files with bounded `StartLine`/`EndLine` ranges (`<= 160` lines).
3. **Avoid redundant subagent fan-out**: All hot file paths, kernel symbols, and measured baselines are already indexed below. Go straight to the listed target and donor files.
4. **30-second microbench + `STACK:0` gate before any HTTP GPU window**:
   - Build incrementally into a dedicated `.work/<task-id>` build dir.
   - Audit compiled cubins first: `cuobjdump --dump-resource-usage` must show **`STACK:0 LOCAL:0`** on every touched `sm_70` kernel.
   - Run only the isolated op test (`--mode tests --ops <suite>`) or standalone microbenchmark (`qualification/build_qpn_microbench.py`) inside `qualification/window.py`.
   - Only if the isolated kernel wins and passes FP64/reference checks, run **one** targeted 300-token case (e.g. `--cases 27b-patched-dflash2`), not the full sweep.
5. **Defer full qualification to milestone releases (`v15`, `v16`)**: Run the full `tests/memcheck/profile/quality/cache/smoke/speed` + 48-step forced-logit + suspend/resume matrix only after 2–3 individually verified kernel wins are stacked in a clean clone.

---

## 1. Current Baseline vs. Donor Scoreboard (v14)

> **Provenance note**: 27B compares **matched source weights** (90% gate already cleared on prefill, ordinary decode, and MTP; **27B DFlash2 at 77.5–80.7% is the largest matched-weight gap**). 35B compares our upstream WaveCut artifact (`Q6_G64_FP16` public head + external RAM `IQ4_NL` PLE table + attached Q8 DFlash2 drafter) against the archived donor's different Neroued pack (`FP8` head + embedded `NF4` table), so 35B per-round latency (`ms/rnd`) is the primary kernel metric alongside adaptive proposal efficiency.

| Workload | Metric | Patched (v14) | Donor (`ccad49ba`) | Parity / Gap |
| --- | --- | ---: | ---: | --- |
| **27B Prefill** (8K cold) | prompt tok/s | `876.4` (`9.35 s`) | `956.0` (`8.57 s`) | **91.7%** (`-0.78 s` at 8K) |
| **27B Prefill** (32K / 65K / 128K cold) | prompt tok/s | `780.2 / 688.1 / 560.9` | `836.4 / 741.1 / 603.2` | **92.8–93.3%** (`-16.35 s` at 128K) |
| **27B Decode — DFlash2 K7** (8K prose) | client tok/s (`ms/rnd`) | `45.86` (`48.01 ms`) | `59.16` (`38.40 ms`) | **77.5%** (**`+9.61 ms/rnd`**) |
| **27B Decode — DFlash2 K7** (short reasoning) | client tok/s | `100.42` | `124.50` | **80.7%** |
| **27B Decode — MTP K3** (8K prose) | client tok/s (`ms/rnd`) | `49.06` (`~43.0 ms`) | `53.92` (`~39.7 ms`) | **91.0%** (**`+3.3 ms/rnd`**) |
| **27B Decode — MTP K3** (32K / 65K / 128K cold) | client tok/s (`ms/rnd`) | `48.33 / 48.52 / 43.55` | `51.66 / 51.32 / 42.72` | **93.6% / 94.5% / 101.9%** (`+3.5–6.4 ms/rnd` kernel gap offset by higher acceptance at 128K) |
| **27B Decode — Ordinary `T=1`** (8K prose) | client tok/s (`ms/tok`) | `29.09` (`34.38 ms`) | `32.07` (`31.18 ms`) | **90.7%** (**`+3.20 ms/tok`**) |
| **35B Prefill** (8K cold, chunk 2048) | prompt tok/s | `2,963.1` (`2.754 s`) | `3,885.5`* (chunk 4096) | Unmatched weights (`2.75 s` CUDA time) |
| **35B Prefill** (32K / 65K / 128K cold, chunk 2048) | prompt tok/s | `2,898.5 / 2,841.5 / 2,689.0` | `3,308.4 / 3,115.9 / 2,889.7`* | **87.6–93.1%** ref (`-1.7 s` at 32K) |
| **35B Decode — Adaptive DFlash2 K7** (8K prose) | client tok/s (`ms/rnd`) | `103.89` (`17.45 ms`) | `115.51`* (`16.11 ms`) | **`+1.34 ms/rnd`** + 9 extra rounds (note: patched MTP K2 indexed reaches `114.68`) |
| **35B Decode — Adaptive DFlash2 K7** (32K / 65K / 128K) | client tok/s (`ms/rnd`) | `107.9 / 102.9 / 101.2` | `125.8 / 117.9 / 113.5`* | **`+1.17–1.81 ms/rnd`** + `K=1` window conservatism |
| **35B Decode — Ordinary `T=1`** (8K prose) | client tok/s (`ms/tok`) | `96.28` (`10.39 ms`) | `105.46`* (`9.48 ms`) | **`+0.91 ms/tok`** |

*\*Unmatched 35B artifact weights/head/PLE table; used as architectural latency reference.*

### `[x]` Investigate 27B copy decode

The first 32K donor run emitted `<|im_end|>` after copying 310 tokens with a
presence penalty of 1.5. With the release's zero penalty, it copied all 512
tokens using adaptive MTP and standard stop handling. The patched verifier
now uses two prepared tiles for eligible packed projections in a 16-column
round. At 32K, NVFP4 down and gate/up fell from 1,479 ms to 29 ms per traced
round. [Matched copy measurements](results/sm70-decode/long-context-copy.json)

### `[ ]` Support and benchmark the neroued Qwen4-35B-A3B artifact

Load the original neroued `qwen4_35b_a3b.ninfer` in the patched engine with
its NVFP4 weights and embedded `nf4_g16_e4m3fn` PLE table. The patched server
currently routes the donor's `Qwen4MoeForCausalLM` artifact to the Qwen3.5 loader,
which rejects `attention_bias` during startup. The Qwen4 table reader also
lacks the embedded NF4 format. The failed startup is recorded in
`.work/runs/neroued-patched-gpu/ordinary-loader.log`. [Artifact provenance](results/artifact-provenance.json) · [Loader probe](results/sm70-decode/q4-matched.json)

1. Add dispatch and tensor binding for the donor artifact, including its
   DFlash2 head bindings. Read the embedded NF4 table from the original artifact
   and support RAM residency. Preserve the quantized weights and table bytes.
2. Verify ordinary decode and DFlash2 on native SM70. Check prompt token IDs and
   fixed-prefix target logits against the donor, and verify the 512-token copy
   fixture before timing it.
3. Run the 65,536-token prompt with a 2,000-token output limit, then collect the
   README's cold prefill, decode, copy and warm replay at 32K, 64K and 128K.
   Compare patched and `ninfer-volta` using the same artifact, FP8 KV,
   full-head adaptive DFlash2 K7 and matched prompt IDs and output lengths.
   Record effective settings, artifact and binary digests, speculation counts
   and peak VRAM alongside the timings. [Benchmark procedure](README.md#reproduce-the-long-context-benchmark)

---

## 1b. Trace-Verified Per-Round Gap Ledger (added 2026-12-10 — supersedes per-item estimates)

Derived directly from the retained Nsight SQLite files (`CUPTI_ACTIVITY_KIND_KERNEL` grouped by `shortName`, divided by rounds counted from the once-per-round fold kernel). Reproduce with a 15-line `sqlite3` query; **do not** open the `.nsys-rep` files.

- 27B patched v14: `.work/runs/carbon-release-final/trace-27/27b-patched-dflash2` (63 rounds, `48.3 ms/rnd` busy).
- 27B donor: `.work/runs/carbon-v13-profiles/27b-donor-dflash/27b-volta-dflash2` (81 rounds, `37.6 ms/rnd` busy).
- 35B patched v14: `.work/runs/carbon-release-final/trace-35/35b-patched-dflash2-adaptive-minp0.5` (148 rounds). 35B donor: `.work/runs/decode300-followup/traces/35b-volta-dflash2` (139 rounds).

**Key finding — the GPU is saturated in both builds.** Kernel-busy vs span differs by only ~`0.7 ms/rnd` in both 27B traces (bubbles < 200 µs total ≈ 1%). Host/graph/stream-sync work cannot close the gap; **only per-kernel time can.** (De-prioritises the graph-commit audit in D6.)

### 27B DFlash2 (`~10.7 ms/rnd` total gap)

| Area | Patched kernel(s) | ms/rnd | Donor kernel(s) | ms/rnd | Gap | Item |
| --- | --- | ---: | --- | ---: | ---: | --- |
| Target QPN projections | `qpn_projection_kernel` (256/rnd) | 28.77 | `volta_gm_qpn` (254/rnd) | 26.34 | **2.4** | D3 + D6 (per-call 3–5% slower on *every* shape, see below) |
| Activation prepare / norms | `qpn_prepare` 3.19 + rmsnorm/gdn_norm 1.42 | 4.6 | `*_to_gm` fused norms + `stage_bf16_to_gm` | ~1.9 | **~2.7** | D3 |
| Drafter Q8 MLP | `q8_row_projection` 2.86 + `q8_qpn_swiglu` 2.28 | 5.14 | `volta_q8_qpn_kernel` | 2.61 | **2.5** | D2 (was underestimated at 1.9) |
| Causal INT8 attention | `small_t_sm70_i8` + reduce | 3.13 | `staged_i8` + merge + `write_i8` + prep | 2.19 | **0.95** | D4 |
| Drafter SWA | `sliding_window_attention_split_partial` (5/rnd, 196 µs) | 1.05 | `sliding_window_attention_volta_gqa` (62 µs) | 0.31 | **0.74** | **D1 (27B scope — new)** |
| Q4 proposal top-k | `q4_quad_topk` (1,267 µs) | 1.27 | `q4_mapped_volta_qpn_topk` (575 µs) | 0.58 | **0.69** | **D8a (new)** |
| Drafter context K/V | `context_kv_grouped_kernel` (608 µs) | 0.61 | `context_kv_volta_qpn_kernel` (79 µs) | 0.08 | **0.53** | [Completed](CHANGELOG.md#27b-dflash2-context-kv) |
| Drafter conv prepare | `dynamic_grouped_conv_prepare_{partial,reduce}` (10/rnd) | 0.62 | `stage_bf16_to_gm` + `volta_control_projection_impl` + `reduce_kernel` | 0.44 | **0.18** | [Trace audit](CHANGELOG.md#27b-drafter-convolution-preparation-audit) |
| GDN record + fold | `recurrent_record` + `recurrent_fold` | 1.55 | `recurrent_record_v100_sub8` + `linear_fold` | 1.16 | **0.4** | D8d (new, low) |

The Wave 1 context K/V path reduced the 27B projection from `607.87` to
`334.16 µs` per traced round. Including activation preparation and key
postprocessing, the path fell from `0.615` to `0.370 ms/rnd`. The donor
projection is `79 µs`, so further work can target the remaining
`0.255 ms/rnd` projection gap. [Qualification](CHANGELOG.md#27b-dflash2-context-kv)

QPN per-call (patched vs donor, same grid): gate/up `1088×512` `148.8 vs 141.7 µs`; down `160×512` `113.3 vs 110.3`; FP8 GDN in `512×256 vs 512×128` `106.2 vs 103.1`; `T=8` gate/up `1088×256` `206.9 vs 201.1`; `448×256` `94.5 vs 97.1`. Donor's 256-thread variants use `REG:81` (we cap at 62). Hypothesis to test in D6: the gap is the activation-operand layout (donor consumes group-major `_to_gm` activations written by the producer), not warp count — so measure D6 *after* D3.

### 35B Adaptive DFlash2 (per round, patched vs donor)

| Area | Patched | ms/rnd | Donor | ms/rnd | Gap | Item |
| --- | --- | ---: | --- | ---: | ---: | --- |
| Routed MoE + route/prep | `moe_decode_{up,down_rows,down}` + `route_logits` + `prep` | 6.84 | `grouped_{gate_up,down}_decode_v100` + shared/select/finish | 5.38 | **1.46** | D5 |
| Head | `small_project<Q6Decoder>` `7760×256`, **2 calls/rnd** × 1,085 µs | 2.16 | `volta_prepared_qpn` + `fp8_volta_qpn_topk` | 1.10 | **~1.1** (artifact differs) | D7b + **D7d (new)** |
| Stock GGUF Q8_0 vec matvec | `gguf::detail::vec::kernel<ggml_type 8>` (32/rnd, 27 µs) | 0.86 | — (all Q8 via `volta_*_qpn`) | 0 | **~0.5–0.86** | **D8e (new)** |
| SWA | `split_partial` 158.5 µs | 0.79 | `causal_sliding_window_attention_volta_gqa` 24.8 µs | 0.12 | **0.67** | D1 |
| Hyper-connections | `hc_down_narrow` + `hc_up_mix` + `hc_norm` | 2.13 | `hc_*_v100` | 2.21 | **≈0** | none — already at parity |
| QSA sparse attention | `sparse_attention_kernel` + select/score/append | **0.82** | `sparse_gqa_volta_hmma` + indexer score/select/prepare | **1.90** | **patched faster** | **D7c retracted** |
| Rounds per 300 tok | 148 | | 139 | | +6.5% rounds | D7a |

> [!IMPORTANT]
> Re-derive this ledger after every landed item (same query on the new single-case trace). Stop working an area once its gap is < 0.2 ms/rnd.

---

## 2. Priority Tier 1 — High-ROI Decode Optimizations

Ordered by `(expected ms/round saved) / (implementation & token cost)`.

### `[ ]` D1. Fix 35B DFlash2 `w=7` SWA Fallback & Port GQA-Shared `HMMA.884` Drafter SWA (35B **and 27B drafter**)
- **Status (2026-12-11, 35B complete / 27B open)**: `patches/0002-sm70-swa-hmma.patch` adds `sm70_swa_hmma_partial<T>` (`T = 1..8`, any ring occupancy, `STACK:0 LOCAL:0`) for the 35B drafter's q16/kv2 window-2048 route, with exact power-of-two operand shifts, an unscaled FP32 running accumulator, sparse FP32 accumulation for BF16 probabilities below `2^-31`, and FP32 replay of non-representable tiles. Op test covers `+121` cases (incl. `MixedBinades`, `ProbabilityUnderflow`, `ReplayRangeOverflow`, and `WideVFrameJump`), and `swa_graph_crossing.py` PASSes with the probe taught the new kernel. Open: the 27B drafter geometry (`Q32/KV8`) and removing the executor's `w <= 6` / full-ring graph split. [Results](results/sm70-d1/README.md)
- **Scope extension (2026-12-10)**: the 27B DFlash2 drafter also runs the emulated `sliding_window_attention_split_partial_kernel` (5 calls/rnd × `196 µs`) vs donor `sliding_window_attention_volta_gqa_kernel` (`62 µs`) → **extra `-0.74 ms/rnd` on 27B DFlash2**. Check the 27B drafter head geometry (`q/kv` heads, `D`) against donor `volta.cuh` instantiations; make the one kernel serve both models.
- **Budget**: Low (~15–25K context tokens; 3 files).
- **Expected gain**: **`-0.65 to -0.75 ms/rnd` on 35B DFlash2** (+4–7% decode on 8K+, and **major speedup on `< 2,048` short prompts / reasoning** where `sm70_causal.cuh` currently never runs).
- **Evidence & root cause**:
  - In `src/models/qwen4_exp/executor.cpp` (`full_ring` check) and `src/ops/softmax_attention/sliding_window/sm70_causal.cuh`, our SM70 route requires **`w <= 6` and `position >= 2048`** and uses a scalar SIMT `fmaf` loop without GQA head sharing.
  - The proposal includes the anchor, so under `--draft-tokens 7` its maximum width is **`w = 8`**. Both `w=7` and `w=8` miss the existing `w <= 6` route. In the final v14 35B 8K trace, `sliding_window_attention_split_partial_kernel` (`reg=192`) is the **#4 heaviest kernel overall** at `735` calls × `158.5 µs` (**4.07%** of total GPU time, `~0.79 ms/rnd`). Short prompts (`58`, `92`, `1,894` tokens) and fixed-width fused graphs also use the fallback.
  - Donor's `.work/donor/src/ops/softmax_attention/sliding_window/volta.cuh` uses `HMMA.884` across `q16/kv2` GQA heads (`REG:122 STACK:0`) for context tiles + exact FP32 on the live causal query tile, running in **`16.1 µs/call` (short) and `25.3 µs/call` (full 2K ring)**.
- **Implementation steps**:
  1. Inspect `.work/donor/src/ops/softmax_attention/sliding_window/volta.cuh` vs `src/ops/softmax_attention/sliding_window/{launch.cu,sm70_causal.cuh}`, keeping `ninfer-all`'s BF16 history K/V ring layout, wrapped ring indexing, and `valid_columns` padding contract.
  2. Support `Tokens` `1..8` and any ring occupancy `0..2048` in one `HMMA.884` kernel so `qwen4_exp/executor.cpp` no longer needs `w <= 6`, `position >= 2048`, or separate `dflash2_full_ring_proposals` graphs (and fused fixed-width graphs get accelerated automatically).
  3. **Gate**: `cuobjdump` `STACK:0`, pass `test_sliding_window_attention` (wrapped ring, partial tiles, `Tokens=1..8`) + `qualification/swa_graph_crossing.py`, then benchmark `--cases 35b-patched-dflash2` (8K + `--shorter-prose-only`).

### `[ ]` D2. Prepack 27B DFlash2 Q8 `down` & Port `HMMA.884` `volta_q8_qpn_kernel` for Drafter MLP
- **Budget**: Low–Medium (~25K context tokens; loader + Q8 QPN kernel).
- **Expected gain**: **`-2.3 to -2.5 ms/rnd` on 27B DFlash2** (ledger §1b: `5.14 → 2.61 ms/rnd`; note `q8_row_projection` runs **15 calls/rnd**, not 5 — include every drafter Q8 projection, not just `down`).
- **Evidence & root cause**:
  - In v14 `27b-patched-dflash2`, each of the five drafter layers runs `q8_qpn_swiglu_kernel` at `455.7 µs` and three row-major `q8_row_projection` calls at `T=8`: down (`K=17408`, `333.8 µs`), attention output (`K=4096`, `94.9 µs`), and joined Q/K/V (`K=5120`, `143.3 µs`). Together they account for `5.14 ms/rnd`.
  - In `27b-volta-dflash2`, donor's prepacked `volta_q8_qpn_kernel` (`.work/donor/src/ops/linear/kernels/volta/q8_qpn.cuh`) runs `gate_up` in **`225.7 µs`** (`grid=1088, blk=128, reg=63`) and `down` in **`172.1 µs`** (`grid=160, blk=512, reg=64`) = **`397.8 µs/layer` (`1.99 ms/rnd`)** — **2.0× faster**.
- **Implementation steps**:
  1. Compare `src/ops/linear/sm70/{sm70_q8_swiglu.cu,sm70_narrow_rows.cu}` and `src/models/qwen3_5/load/storage_trades.cpp` against `.work/donor/src/ops/linear/kernels/volta/q8_qpn.cuh`.
  2. Pack distinct, device-resident 27B DFlash2 Q8 `down` weights into 32-row QPN panels on upload/restore (preserving raw artifact bytes on disk and suspend/resume compatibility), and port donor's `HMMA.884` Q8 QPN `gate_up` + split-K `down` tile loops (`STACK:0`).
  3. *35B trace check*: All `20,580` calls to `q8_row_projection` in the retained adaptive 8K trace used `T >= 2`. There were `11,060 / 5,180 / 3,220 / 700 / 280 / 140` calls at `T=2/3/4/5/6/8`. The demangled kernels use `K=2048` or `4096`. Benchmark those shapes separately before selecting a packed route.
  4. **Gate**: `test_q8_a16` + `linear_swiglu/test_q8_a16` (including width-8 high-finite-input FP64 sentinel checks), `model_suspend.py`, and `--cases 27b-patched-dflash2`.

### `[ ]` D3. Fuse Fixed-8-Column `qpn_prepare` into Upstream Norm & Activation Epilogues (27B All Modes)
- **Budget**: Medium (~30–35K context tokens; carefully scoped to 1–2 producer ops first).
- **Expected gain**: **`-1.8 to -2.5 ms/rnd` across 27B Ordinary, MTP, and DFlash2** (pushes 27B MTP from `49.1 → ~52+ tok/s` [~97–99% of donor] and 27B ordinary decode from `29.1 → ~31.3 tok/s`).
- **Evidence & root cause**:
  - `qpn_prepare_kernel` consumes **6.6% of 27B DFlash2** (`16,517` calls × `12.2 µs`) and **7.0% of 27B MTP** (`17,990` calls × `11.7 µs`) ≈ **`2.6–2.7 ms/rnd`** plus ~220 extra CUDA-graph kernel nodes per round.
  - Earlier active-column-only `qpn_prepare` regressed MTP (`49.26 → 46.22 tok/s`) because changing the scratch layout hurt consumer `qpn_projection_kernel` memory access. Donor avoids standalone prepare kernels completely by writing the **exact GroupMajor/fixed-panel FP16 + power-of-two scale/correction struct directly in the preceding RMSNorm, SiLU-gated RMSNorm, and GDN norm+control epilogues**.
- **Implementation steps**:
  1. **Do NOT change the `Qpn` scratch layout or `QpnCorrections` contract** — keep all consumer projection kernels untouched.
  2. Start with the two highest-call-count producers in 27B decode (`RMSNorm` before attention/GDN and `RMSNorm` before NVFP4 `gate_up` = 128 launches/target pass, then SwiGLU output before NVFP4 `down` = 56 launches/pass) when `T <= 8`, SM70, and preferred workspace is present.
  3. **Gate**: Verify bit-identical `qpn_prepare` buffer + `QpnCorrections` output in unit test, check 48-step teacher-forced decode logits (expect 48/48 match with v14), then time `--cases 27b-patched-mtp 27b-patched-dflash2`.

### `[ ]` D4. Port Donor's Staged INT8 Causal Decode Attention (`180.8 µs → 106.8 µs` at 8K)
- **Budget**: Medium (~25–30K context tokens; 1 kernel family).
- **Expected gain**: **`-1.15 ms/rnd` at 8K** and **`-3.0 to -5.0 ms/rnd` at 32K–128K** on 27B (DFlash2, MTP, and ordinary decode).
- **Evidence & root cause**:
  - At 8K `T=8` (`27b-patched-dflash2`), `causal_attention_small_t_sm70_i8_kernel` takes **`180.8 µs/call`** (`reg=152`, `grid=[4,36,1], blk=192`, 6.0% of trace) vs donor's `causal_attention_staged_i8_kernel` at **`106.8 µs/call`** (`reg=168`, `grid=[4,36,1], blk=192`, 4.5% of trace) — `74 µs/layer × 16 layers = 1.18 ms/rnd`.
  - At 128K (`long-context.json`), this gap widens and explains most of patched 27B MTP's `57.55 vs 51.12 ms/rnd` round-time deficit.
- **Implementation steps**:
  1. Diff `.work/donor/src/ops/softmax_attention/dense/causal_cache/volta` against `ninfer-all`'s `src/ops/softmax_attention/dense/causal_cache/sm70` small-T INT8 kernel (`Q24/KV4`, `D=256`).
  2. Port donor's `HMMA.884` / staged INT8 dequantization & split-K reduction while keeping `ninfer-all`'s `PagedKVBatchMetadata` and `Int8Group64` scale addressing (`STACK:0`).
  3. **Gate**: `softmax_attention/causal_cache` test suite (all widths `T=1..8`, paged & split-K boundaries) + `--cases 27b-patched-dflash2 27b-patched-mtp`.

### `[ ]` D5. Port 35B Routed NVFP4 MoE Decode (`128-Thread / 4-Warp, 8-CTA/SM, Default Carveout`)
- **Finding (2026-12-11)**: the donor kernels need a load-time repack of the 256 experts (fused gate/up rows, codes separate from 128×4-swizzled scales, per-matrix divisor) and combine experts with float atomics. A cheaper trial, two `moe_decode_down_rows_kernel` blocks per SM where they fit, cut that kernel 24–26% and the traced GPU total 3.5%, but lowered decode 1.7–1.8% at 8K/32K with identical text, likely by crowding the work overlapped on the other streams. Not contributed. [Trials](results/sm70-d8a-d5/README.md)
- **Budget**: Medium (~30–35K context tokens; already queued in `measurements.json` `remaining_decode_costs.35b`).
- **Expected gain**: **`-0.8 to -1.3 ms/rnd` on 35B** (+6–9% across 35B DFlash2, MTP, and ordinary decode).
- **Evidence & root cause**:
  - Counting elapsed time across overlapping streams, the Q8 projection build spent 8.78 ms per 32K copy round in routed and shared MoE, compared with 8.05 ms for the donor. At 128K the elapsed times were 8.85 ms and 8.24 ms. The 144-CTA trial increased the patched times to 9.16 ms and 9.25 ms. [Copy measurements](results/sm70-decode/long-context-copy.json)
  - 35B decode still runs stock `gguf::detail::vec::moe_decode_{up,down_rows,down}_kernel` (`reg=128` on `up`, `blk=512` on `down_rows`), consuming **~26–29% of all 35B GPU kernel time** across ~14,000+ launches per trace slice.
  - Donor's `.work/donor/src/ops/moe/routed_swiglu/cuda/nvfp4/v100` (`h2048_i512_e256_k8`) uses non-persistent 1-tile-per-CTA `grouped_gate_up_decode_v100` (`8,808 B` SMEM) and 64-row `grouped_down_decode_v100` (`9,320 B` SMEM) at **`REG:64 STACK:0`, `__launch_bounds__(128, 8)` (8 CTAs/SM)** with **default L1/SMEM carveout** (avoiding costly SMEM carveout transitions between MoE and 32 KB layers), plus fused router/shared-expert prep with zero `cudaMemsetAsync`.
- **Implementation steps**:
  1. Phase D5a (kernels only): Build a standalone microbench pinning 8 expert IDs, real `h2048_i512_e256_k8` NVFP4 weights, and BF16 activations at `T=1, 2, 4, 8`; port the 4-warp `REG:64` default-carveout `gate_up` and `down` kernels (`__noinline__` overflow fallback to hold `REG <= 64, STACK:0`).
  2. Phase D5b (dispatch/prep): Eliminate redundant `moe_decode_prep_kernel` (`1.58%`) / `cudaMemsetAsync` overhead if safe under CUDA Graph capture.
  3. **Gate**: FP64 reference check on all widths `T=1..8`, `STACK:0`, standalone microbench win at `T=2` and `T=4`, then `--cases 35b-patched-dflash2`.

### `[ ]` D6. Per-Shape Warp Tuning on 27B `qpn_projection_kernel` (`T=8` 8-Warp Gate/Up) + Q4 Top-K & Graph Commit Audit
- **Budget**: Low (~15–20K context tokens; template dispatch + microbench).
- **Expected gain**: **`-0.8 to -1.4 ms/rnd` on 27B DFlash2** (`-0.4 to -0.6 ms/rnd` on 27B MTP).
- **Evidence & root cause**:
  - `qpn_projection_kernel` is **59.6%** of 27B DFlash2 GPU time. In `measurements.json` (`remaining_decode_costs.27b`), switching NVFP4 `gate/up` (`K=5120, N=17408`) from 16 warps (`blk=512`) to **8 warps (`blk=256`) at `T=8` only** cut median latency from `195.39 → 178.88 µs` (`-8.5%`, worth `~0.9 ms/rnd` over 56 layers), whereas applying 8 warps globally regressed `T < 8` and `down`.
  - **Graph-commit audit de-prioritised**: §1b shows < 1% GPU idle in both builds; skip step 2 below unless a new trace shows bubbles > 0.3 ms/rnd.
  - **Run D6 after D3**: per-call QPN is 3–5% slower on *all* shapes including ones with identical block size, which points at activation layout (D3) rather than warp count.
  - Also check `FP8 GDN input` (`grid=512`: patched uses `blk=256` at `106.2 µs` vs donor `blk=128` 4-warp single-wave at `103.1 µs`), `q4_proposal_head` (`656.6 µs/call` × 3 in MTP = `1.97 ms/rnd`), and check host/stream sync overhead between DFlash2 draft graph, target verify graph, and GDN state commit (donor fuses draft+verify into one CUDA graph with async side-stream `replay_fold` at `0.04 ms/rnd`, and uses `--linear-state-dtype bf16` for `+0.84 tok/s`).
- **Implementation steps**:
  1. Specialize `qpn_projection_kernel` launch bounds to `Warps=8` **strictly when `Tokens == 8` and `Epilogue == QpnGateUp` (NVFP4)** in the fixed activation layout, and test `Warps=4` on `grid=512` FP8 GDN input projection via `build_qpn_microbench.py`.
  2. Measure DFlash2 inter-graph gap + GDN fold time in the existing Nsight SQLite/JSON trace before touching graph structure.
  3. **Gate**: `test_volta_nvfp4_qpn`, `test_volta_fp8_qpn`, `build_qpn_microbench.py`, then `--cases 27b-patched-dflash2 27b-patched-mtp`.

### `[ ]` D7. 35B Adaptive Verification Window Floor (`K_min`) + Zero-Spill `Q6` Fused Top-K Head + Decode QSA
- **Budget**: Low for `D7a` (~10K tokens); Medium for `D7b` (~25K tokens, separate sub-commit). `D7c` retracted.
- **Expected gain**: **`+5–8%` 35B long-context decode (`D7a`)**, **`-0.45 to -1.1 ms/rnd` (`D7b` + `D7d`, head is `2.16 ms/rnd` today)**.
- **Sub-tracks**:
  - **D7a — 35B SM70 Minimum Verification Width (`K_min`)**: The unconditional two-draft verification floor at confidence 0.5 dropped 8K prose from **103.70 to 97.55 client tok/s** in matched 300-token requests. It saved two rounds across both prompts (330 to 328). Reasoning ran at 214.76 versus 213.93 tok/s. Keep the current policy while testing confidence-conditional floors or long-context cases. The request metric `rounds_per_window` counts the proposal steps before the confidence limit and width planner. Instrument actual verification widths before using this histogram to justify a floor. Evidence is in `.work/runs/wave1-http/floor-{v14,candidate}`.
  - **D7b — Zero-Spill (`STACK:0`) `Q6_G64_FP16` Panel Head + Fused Proposal Top-K**: `small_project_kernel<Q6Decoder>` is the **#1 single 35B kernel (11.14%, `1,085.4 µs/call`**, ~366 GB/s = 41% of HBM2). The earlier Q6 32-row panel trial hit `STACK:160` when outlining overflow correction and still wrote all 248,320 logits before sorting during full-head proposals. Fix `STACK:0` with 4-warp `__ldcs` streaming (guarded for full-head / non-gather mode per `review.md`) and fuse register bitonic top-16 (like donor's `567 µs` FP8 top-k head) to save `~0.45–0.50 ms/rnd`.
  - **D7d — Remove the second full Q6 head pass in full-head mode**: The v14 35B trace runs `small_project<Q6Decoder>` (`7760×256`) twice per round for `2.16 ms/rnd`. Determine whether the target's head pass can also produce proposal top-k when the proposal input row is part of the verification batch. The indexed-head configuration comparison is complete. [Benchmarks](results/configuration-parity.md#35b-adaptive-dflash2-proposal-head)
  - **~~D7c~~ — RETRACTED (2026-12-10)**: the v14 35B trace shows patched decode QSA (`sparse_attention_kernel` 42.7 µs + select/score/append) totals **`0.82 ms/rnd`** vs donor's `sparse_gqa_volta_hmma_kernel` 108.6 µs + indexer **`1.90 ms/rnd`**. The `149 → 43 µs` claim below was from an older trace. Do **not** port donor decode QSA; keep `P1` prefill-only. Original note kept for history:
  - *(historical)* **D7c — Enable SM70 `HMMA.884` QSA Sparse Attention on Decode (`tokens < 64`)**: `src/ops/sparse_attention/sparse_attention.cu` currently gates `sparse_attention_volta_fp8` on `tokens >= 64`! All 35B decode calls (`tokens = 1..8`) fall back to upstream scalar/split `sparse_attention_kernel`. Donor's split-K `HMMA.884` QSA decode cuts latency `149 → 43 µs/call` (`-1.06 ms/rnd` across 10 QSA layers). Pair directly with `P1` below.

### `[ ]` D8. Small Drafter/Glue Kernels Missed by the First Plan (27B DFlash2 `~1.1 ms/rnd`, 35B `~0.5–0.9 ms/rnd`)
- **Budget**: Low each (~10–15K tokens per sub-item; one kernel, one commit).
- **Evidence**: §1b ledger. None of these were in D1–D7.
- **Sub-tracks** (ordered by gain/effort):
  - **D8a — 27B Q4 proposal top-k** (`-0.69 ms/rnd`) — **partial (2026-12-11)**: `patches/0003` issues two groups' loads per step, `q4_quad_topk` `1,384 → 1,032 µs` on the PG500, decode +0.2–0.4%, identical text. Eight blocks/SM at 64 registers was slower. The rest of the gap needs the donor's load-time panel-packed head. [Trials](results/sm70-d8a-d5/README.md)
    `q4_quad_topk` 1,267 µs vs donor `q4_mapped_volta_qpn_topk` 575 µs (fused QPN projection + register top-k on panel-packed Q4). Must keep the global-ID tie ordering required by `AGENTS.md` at every verification width.
  - **D8d — GDN `recurrent_record` / fold** (`-0.4 ms/rnd` 27B): compare with donor `recurrent_record_v100_sub8_kernel` (sub-8-token specialisation) and `linear_fold_kernel`.
  - **D8e — 35B residual stock GGUF Q8_0 vec matvec** (`-0.5 to -0.86 ms/rnd`): `gguf::detail::vec::kernel<ggml_type 8, T=1|2>` still launches 32×/rnd at 27 µs (`grid 256`, `blk 128`, plus `T=2` variant). Identify the tensors (`--mode tests` with `NINFER_LOG` or a breakpoint on dispatch) and route them through the existing packed Q8 narrow path.
    - **Finding (2026-12-11)**: the 35B GGUF Q8_0 objects are the shared expert (41 × gate/up `1024×2048` + down `2048×512`) plus the drafter's attached `q8_0` matrices. Routing them through the existing SM70 small-T projection (a GGUF Q8_0 decoder over `small_project_kernel`) passed `ninfer_linear_gguf_test` but ran **41 µs/launch vs 14.5–33 µs** for the stock vec kernel and cost **−6% decode** end to end, so it was not contributed. A gain here needs a dedicated aligned-block kernel (the stock kernel reaches only ~150 GB/s on `1024×2048`), not the generic small-T route.
- **Gate**: per-op unit test + FP64 reference, `STACK:0`, then single `--cases` run; re-derive §1b.

---

## 3. Priority Tier 2 — High-ROI Prefill Optimizations

### `[x]` P1. 35B Sparse QSA `BlockUnion` (8-Query KV Sharing) + Transposed `V_t` (`526 ms → 270.7 ms` at 8K)
- **Status (2026-12-12, complete)**: `patches/0004-sm70-qsa-block-union.patch` ports `classify_tiles_volta` (`REG:23 STACK:0`), `qsa_volta_hmma_union_kernel<Dense>` (`REG:134–135 STACK:0 LOCAL:0`, 8 queries sharing vectorized 16-byte FP8 `dequant_fp8_16` K/V loads and transposed `V_t` under 96 KiB SMEM carveout), and a `STACK:0` 128-thread 3-CTA/SM fallback (`REG:127`) while preserving `pv_scale = 2^15`, per-head power-of-two `qscale`, and exact FP32 accumulation of subnormal FP16 probabilities. 8K QSA dropped `526.0 → 270.7 ms` (`1.94×` faster; total 8K CUDA time `2,754.4 → 2,496.9 ms`). Paired chunk-2048 NVFP4 prefill rose `+9.9%` at 8K (`2,955 → 3,248 tok/s`) and `+7.1%` at 32K (`2,939 → 3,149 tok/s`) with `0 MiB` extra VRAM. Matched Q4 chunk-4096 prefill rose `+8.2% / +8.4% / +10.3%` at 32K/64K/128K (`3,219 / 3,142 / 3,001 tok/s`, surpassing the archived donor at 64K and 128K). `ninfer_sparse_attention_test` (+dense/sparse/empty-tile/fallback/sparse-tail cases), `memcheck` (0 errors), `racecheck` (0 hazards), and 35B 8,191-token perplexity (`38.8114` vs stock `38.8504`) all pass. [Results](results/sm70-p1/README.md)
- **Budget**: Medium (~30K context tokens; `src/ops/sparse_attention/volta.cu`).
- **Expected gain**: **`-300 to -325 ms` on 35B 8K prefill (+11–13% total 35B prefill throughput, `2,963 → ~3,350+ tok/s`)**, scaling linearly to `-1.3 s` at 32K and `-5.2 s` at 128K.
- **Evidence & root cause**:
  - `sparse_volta_q16` in `src/ops/sparse_attention/volta.cu` launches **1 query token per CTA** (`token = blockIdx.x`), re-fetching and dequantizing FP8 KV rows independently per token (`526 ms` at 8K, **19.1% of 35B prefill**, up from `430 ms` after adding the tiny-weight FP32 correction).
  - Donor's `.work/donor/src/ops/softmax_attention/qsa/sparse_gqa` groups 8 consecutive queries via `BlockUnion` shared KV tiles + bank-conflict-free transposed `V_t[256][N+8]` (`LDS.128`), running 8K QSA in **`201 ms`** (`REG:144–147 STACK:0`).
- **Implementation steps**:
  1. Port donor's `BlockUnion` unioned tile planner + 8-query `HMMA.884` CTA + transposed `V_t` SMEM layout into `src/ops/sparse_attention/volta.cu`.
  2. Preserve our `pv_scale = 0x1p15f` + `tiny` subnormal FP32 correction (and two-byte output alignment handling) so the logit-gap 18/32 regression cases continue to pass with zero Compute Sanitizer errors.
  3. ~~Add split-K `HMMA.884` support for `tokens < 64`~~ — **skip**: D7c retracted (patched decode QSA already beats donor, §1b). Keep the `tokens >= 64` gate.
  4. **Gate**: `test_sparse_attention` (cold, resumed, logit-gap 18 & 32, unaligned output under Compute Sanitizer), `STACK:0`, then `--mode profile --arms patched` on 35B.

### `[ ]` P2. 35B Routed NVFP4 MoE Prefill (`moe_matrix_kernel` = `676 ms` / 25.9% of 35B Prefill)
- **Budget**: Medium (~30K context tokens; untouched in v14!).
- **Expected gain**: **`-200 to -300 ms` on 35B 8K prefill (+8–12% total 35B prefill)**.
- **Evidence & root cause**:
  - In `results/sm70-fixes/profiles.json`, 35B routed experts consume **`0.714 s` (25.9%)** in `35b-patched-1` vs **`0.715 s`** in `35b-stock-1` — completely unoptimized (`gguf::detail::sm70::moe_matrix_kernel` takes `532 ms + 144 ms = 676 ms`).
  - Donor implements a 96 KiB SMEM dual-tile (`BM=128, BN=32/64, BK=64`) Volta `HMMA.884` NVFP4 grouped MoE prefill kernel with `__ldg` L2 weight reuse and exact FP32 dynamic-range fallback (`.work/donor/src/ops/moe/routed_swiglu/cuda/nvfp4/v100`).
- **Implementation steps**:
  1. Inspect donor's `h2048_i512_e256_k8` V100 prefill kernel (`T > 128`) and adapt to `ninfer-all`'s resident NVFP4 expert tensor pointers and grouped token permutation buffers.
  2. Ensure exact FP32 fallback/residual handling for any BF16 activation outside normal FP16 dynamic range so 35B 8,191-token perplexity (`38.7509`) does not drift.
  3. **Gate**: `STACK:0`, MoE op FP64 test, 35B `quality` perplexity check, and `--mode profile --arms patched`.

### `[ ]` P3. 27B Prefill Epilogue/Dequant Vectorization, GDN `HMMA.884` Prepare/Gating, & Long-Context Gather K/V
- **Budget**: Medium (~25–30K context tokens; split into `P3a` 8K compute/epilogue and `P3b` 65K–128K attention).
- **Expected gain**: **`-400 to -650 ms` at 8K (+5–7% 27B prefill, closing on donor's `956 tok/s`)** and **`-6 to -10 s` at 128K**.
- **Evidence & root cause** (from `27b-patched-1` 8K trace, `9.346 s` total vs donor `8.57 s`):
  - Outside CUTLASS GEMM (`6.568 s`), 27B prefill spends **`1.73 s` (18.5%)** in auxiliary kernels:
    1. Weight dequantization to FP16 workspace: `nvfp4_kernel` (`671 ms`, 7.2%) + `fp8_row_kernel` (`338 ms`, 3.6%) = **`1,009 ms`**.
    2. Post-GEMM epilogues: `swiglu_epilogue_kernel` (`267 ms`) + `epilogue_kernel` (`147 + 132 = 279 ms`) = **`546 ms` (5.8%)**. Donor uses vectorized `float4`/`bf16x4` `volta_finish_gemm_vec4` (`REG:38–55 STACK:0`) plus hybrid CUTLASS **`128×128×32` (`N >= 12288` or `M < 1024`) / `128×256×32`** tile selection (`85.4 TFLOPS`).
    3. Unported GDN prefill kernels: `bf16_gdn_gating_proj_gemm_mma_kernel` (**`100 ms`**, 1.1%, software-emulated MMA!) + GDN two-stage `prepare` (donor has a 4-warp `HMMA.884` `prepare_kernel` cutting `47 → 4.8 ms/chunk`!) + `small_swiglu_kernel` (`71 ms`, 0.8%).
  - At 65K–128K (`233.66 s` vs donor `217.31 s`), `volta_prefill::prefill_kernel` scales $O(L^2)$: our `prefill_int8.cuh` dequantizes paged INT8 K/V inline inside every query CTA, whereas donor proved **staging FP16 K/V once per layer via `gather` beats inline paged-INT8 dequantization inside every CTA** (halving redundant dequant work across query blocks at 64K–192K).
- **Implementation steps**:
  1. **P3a (8K–128K linear/GDN)**: Audit `sm70_gemm.cu` tile dispatch (`128×128×32` vs `128×256×32` on every 27B shape), vectorize `sm70_dequantize.cu` (`nvfp4_kernel`/`fp8_row_kernel`) and `epilogue_kernel`/`swiglu_epilogue_kernel` to `float4`/`bf16x4` (`volta_finish_gemm_vec4`), route `bf16_gdn_gating_proj` through Volta `HMMA.884`, and check `two_stage/volta.cu` for donor's 4-warp `HMMA.884` `prepare_kernel`.
  2. **P3b (64K–128K attention & chunking)**: Test one-pass FP16 K/V gather staging vs inline paged INT8 dequant in `prefill_int8.cuh` at 64K/128K, and test `--prefill-chunk 4096` (used in donor's `volta-27-mtp` and `volta-qwen4` configs).
  3. **Gate**: `test_gdn_input_proj`, `test_gated_delta_net_two_stage`, `softmax_attention/causal_cache`, and `--mode profile --arms patched` on 27B.

### `[ ]` P4. 35B Hyper-Connections Prefill Fusion (`~300 ms`) & Warm-Cache 512-Token Recompute Check
- **Budget**: Low–Medium (~20K context tokens).
- **Expected gain**: **`-120 to -180 ms` on 35B 8K prefill**; **`0.69 s → < 0.15 s` warm 128K TTFT on 35B**.
- **Evidence & root cause**:
  - 35B 8K prefill spends **10.8% (`299 ms`)** in hyper-connection prep/epilogues (`prepare_scaled_rows_kernel` `95 ms`, `accumulate_fixed_kernel` `86 ms`, `hc_finish_volta` `82 ms`, `hc_down_kernel` `80 ms`). Compare against `.work/donor/src/ops` `SplitK=4` `hc_down_prefill` + fused `hc::mix` (preserving exact FP64 oracle compliance for non-finite/lossy rows).
  - In `results/sm70-decode/long-context-warm.json`, 35B warm replay recomputes the last **`512` prompt tokens** (`0.69 s` TTFT at 128K) while `ninfer-volta` recomputes only **`7` tokens** (`0.05 s` TTFT). Check whether GDN/recurrent snapshot stride on 35B is configurable or deliberately owned by upstream cache eviction (`AGENTS.md`: *"The release owns KV pages, cache eviction, FP16/FP32 state conversion and server configuration"* — only adjust if a clean server flag or Volta-specific non-invasive hook exists; otherwise document as upstream-owned).

---

## 4. Recommended Execution Order (Best Gain-per-Token-Spent)

The chunk-size and indexed-head configuration probes are complete. [Wave 0 benchmarks](results/configuration-parity.md)

| Wave | Tasks | Target Milestone | Validation Scope |
| --- | --- | --- | --- |
| **Wave 1** *(Fastest wins, minimal files)* | **`D2`** (27B drafter Q8, `-2.5 ms`) → **`D1`** (SWA for 35B **and** 27B drafter, `-0.7 ms` each) → **`D8a`** (27B Q4 top-k) → **`D7a`** (35B `K_min` window floor) | **27B DFlash2 `45.9 → ~53 tok/s`** (gap `10.7 → ~5.8 ms/rnd`); **35B DFlash2 `103.9 → ~110 tok/s`** | Op unit tests + single-case `decode.py` per task |
| **Wave 2** *(Core decode & prefill parity)* | **`D3`** (27B fused `qpn_prepare` in RMSNorm/SwiGLU) → **`D6`** (re-measure QPN per-call gap after D3) → **`D4`** (27B staged INT8 decode attn) → **`D8e`** (35B stock Q8_0 vec) → **`P1`** (35B `BlockUnion` QSA prefill only; D7c retracted) | **27B MTP `~52–53 tok/s` (~98% donor)**, **27B DFlash2 `~55–57 tok/s` (>93% donor)**, **35B 8K prefill `~3,350+ tok/s`** | Op tests + 48-step forced logits + single-arm Nsight trace |
| **Wave 3** *(MoE & long-context ceiling)* | **`D5`** (35B 4-warp 8-CTA/SM NVFP4 MoE decode) → **`P2`** (35B `HMMA.884` NVFP4 MoE prefill) → **`P3`** (27B `vec4` epilogue, GDN HMMA gating/prepare, gather prefill) → **`D7b`** (35B `Q6` `STACK:0` top-k head) | **Full donor parity across 27B & 35B prefill + decode (`v15` mail patch)** | Clean-clone `0001-volta-prefill.patch` build + full `AGENTS.md` qualification matrix |
