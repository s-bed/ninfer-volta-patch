# P1: SM70 BlockUnion 8-Query Shared-KV QSA Prefill

`patches/0004-sm70-qsa-block-union.patch` applies on top of `0001`–`0003`. It ports the 8-query `BlockUnion` shared-KV prefill path from `drcain1/ninfer-volta` (`ccad49ba`, `softmax_attention/qsa/sparse_gqa/v100/volta_hmma_q16.cu`) to `ninfer-all`'s `Q16/KV2` FP8 row-scaled sparse attention route (`tokens >= 64`) on native SM70.

## Kernel design

- **`classify_tiles_volta`** (`256` threads, `REG:23 STACK:0 SHARED:16400`): classifies each 8-query group into dense prefix (`count == complete && size <= 2048`), sparse block union (up to `kCapacity = 1280` unique 4-token blocks in a 2,048-slot shared hash table with per-token 8-query membership bitmasks), or fallback.
- **`qsa_volta_hmma_union_kernel<Dense>`** (`256` threads / 8 warps, `REG:134–135 STACK:0 LOCAL:0`, `66,944 B` dynamic SMEM under 96 KiB carveout): 1 query per warp sharing one 16-byte vectorized FP8 `dequant_fp8_16` K/V load and transposed `V_t[256][40]` tile per 32-key step. Launches groups in reversed (LPT) order to balance dense prefix waves across SMs.
- **Exact FP32 subnormal tail & zero stack spills**: preserves per-head power-of-two query scaling, `pv_scale = 2^15`, NaN-safe online softmax across empty warp tiles, and exact FP32 accumulation for subnormal FP16 probabilities (`scaled < 2^-14`) using fully unrolled register accumulation (`STACK:0`, fixing the prior `STACK:256` register-array spill on `acc[8][8]`).
- **`sparse_volta_q16_fallback`** (`128` threads, `REG:127 STACK:0 LOCAL:0`, `SHARED:26528`, 96 KiB carveout → 3 CTAs/SM = 384 threads/SM): handles groups whose 8-query union exceeds `kCapacity = 1280` using vectorized 16-byte FP8 dequantization and `STACK:0` accumulation. (A 64-thread `N=64` 2-warp fallback trial regressed fallback latency from `26.4 ms` to `37.8 ms` at 8K and cost ~`200 tok/s` at 32K–128K due to fewer threads/SM hiding scattered KV latency, so the 128-thread `N=32` 3-CTA/SM fallback was kept.)
- **Workspace & VRAM**: `VoltaUnionTile` array is suballocated from the existing `sparse_softmax_attention` `WorkspaceArena` (`<= 5.0 MiB` at `tokens = 4096`, fitting inside the existing `6.24 MiB` split-partial workspace → **0 MiB** peak VRAM increase).

## Verification

Measured on the Tesla PG500-216 (32 GiB, 150 W, CUDA 12.9) in `.work/runs/p1-release` (quality in `.work/runs/p1-final`). [Structured summary](summary.json)

- **Clean-clone patch apply**: `0001`–`0004` apply cleanly onto `b38f0019` (`tree 7768c031…`).
- **Operation tests**: `ninfer_sparse_attention_test` PASS (including new cases for sparse `probability_tail` at `pos=2052`, disjoint empty-first-tile union, dense→sparse transition `p=2040, T=72`, and union-overflow fallback `p=10000, T=64`).
- **Compute Sanitizer** (`NINFER_TEST_VOLTA_REGRESSIONS=1`):
  - `memcheck`: `0 errors`
  - `racecheck`: `0 hazards (0 errors, 0 warnings)`
- **35B 8,191-token quality/perplexity** (`.work/stock-v5` vs `.work/p1-build`):
  - Stock: perplexity `38.8504` (`mean_nll 3.6597`)
  - Patched (P1): perplexity `38.8114` (`mean_nll 3.6587`); top-1 matches at positions `127`, `2047`, `8189` and ties at `4095`.

## Benchmarks

### 35B 8K Nsight prefill profile (`chunk 2048`, NVFP4)

| Kernel / Total | Baseline (`main-535a04a` / v14) | P1 (`0004`) | Change |
|---|---:|---:|---:|
| QSA sparse attention total | `525.96 ms` | **`270.65 ms`** (`222.78` union sparse + `26.38` fallback + `20.74` union dense + `0.75` classify) | **`-255.31 ms` (1.94× faster)** |
| Total 8K CUDA kernel time | `2,754.43 ms` | **`2,496.89 ms`** | **`-257.54 ms`** |

### Paired warm-cache 35B prefill (`chunk 2048`, NVFP4, BF16 disk table)

| Prompt tokens | `main-535a04a` (`6fd61b0b…`) | P1 (`3980a457…`) | Gain | Peak VRAM |
|---:|---:|---:|---:|---:|
| 8,192 | `2,955.37 tok/s` (`2.772 s`) | **`3,248.27 tok/s` (`2.522 s`)** | **+9.91%** (`-0.250 s`) | `24,868 / 24,868 MiB` |
| 32,768 | `2,938.70 tok/s` (`11.151 s`) | **`3,148.65 tok/s` (`10.408 s`)** | **+7.14%** (`-0.743 s`) | `24,868 / 24,868 MiB` |

### Matched Q4 35B long-context cold prose (`chunk 4096`, FP8 KV, indexed DFlash2 K7, BF16 disk table)

| Prompt tokens | Stock (`4a901daf…`) | Previous Patched (`6fd61b0b…`) | P1 (`3980a457…`) | Gain vs Previous | Donor Ref (`ninfer-volta` †) |
|---:|---:|---:|---:|---:|---:|
| 32,768 | `2,229.39` / `105.69` | `2,974.71` / `113.71` | **`3,219.18`** / `123.22` | **+8.22%** (`-0.84 s`) | `3,308.36` / `125.79` |
| 65,536 | `2,198.56` / `105.72` | `2,899.09` / `116.56` | **`3,142.07`** / `107.09` | **+8.38%** (`-1.75 s`) | `3,115.85` / `117.86` |
| 131,072 | `2,128.50` / `100.69` | `2,720.22` / `109.01` | **`3,000.69`** / `117.66` | **+10.31%** (`-4.51 s`) | `2,889.66` / `113.49` |

Peak VRAM was `31,066 MiB` at all three depths (identical to `main-535a04a`).
† Historical donor uses neroued NVFP4 weights, embedded NF4 table, chunk 2048, and full-head DFlash2 K7.
