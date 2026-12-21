# ninfer-volta-patch

This repository carries a Git mail patch for running `ninfer-all` on the Tesla PG500-216 (Volta, SM70). It targets `iamwavecut/ninfer-all` release `2026-12-19.11` at `474a055cb43a3327ef132fbf3a3e3333b9585fa7`. The benchmark tables below were measured on the previous base, release `2026-12-09.1` (`b38f0019`); the [2026-12-19.11 rebase qualification](results/sm70-rebase-20261219/README.md) covers the current base. The kernel donor is `drcain1/ninfer-volta` at `ccad49ba1236aeff0fc82e5d806bde1aa9250775`. The build uses the donor's vendored CUTLASS v4.4.2 headers at `da5e086dab31d63815acafdac9a9c5893b1c69e2`. Source attributions and license notices are included in the patch. [Mail patch](patches/0001-volta-prefill.patch)

The patch adds dense INT8 prefill for Qwen3.8-27B, sparse FP8 prefill for Qwen4-35B-A3B, two-stage gated delta net kernels, and CUTLASS FP16 projections with FP32 accumulation. It also adds packed projections for narrow decode and specialized kernels for MTP and DFlash2. Eligible weight tiles are packed as the engine loads or restores them on the device. Both models use the upstream `ninfer-all` artifact format. [Native build and decode qualification](results/sm70-decode/carbon-review/README.md)

## Long-context benchmark

Each cell reports **prefill / decode / copy** in tokens per second on one 32 GiB Tesla PG500-216 at 150 W. Prefill and decode come from a cold 1,000-token prose generation with one active sequence, CUDA Graphs, and a 133,120-token context limit. Prefill uses engine compute time. Decode and copy measure the client interval from first streamed text to completion.

For 35B, stock and patched use the same non-abliterated WaveCut `UD-Q4_K_M` artifact with its attached Q8_0 DFlash2 drafter and the external BF16 n-gram table with disk residency (`--ngram-residency disk`, default buffered I/O, warm OS page cache). Both use 4,096-token chunks, FP8 KV on device, indexed-head adaptive DFlash2 K7, a 0.5 confidence floor, and eight-token context lookup with up to seven drafts. The patched Qwen4 llama-swap profile also uses the external BF16 table with disk residency, FP8 KV, and the indexed proposal head. [P2 cold prose measurements](results/sm70-p2/summary.json) · [Q4 stock controls](results/sm70-decode/q4-matched.json)

The 27B controls use the same NVFP4 weights, including the donor's Volta-layout repack. Stock and donor use chunk 2048. The patch uses chunk 4096 and optimized-head adaptive MTP K3. [Weight provenance](results/artifact-provenance.json) · [27B launch flags and measurements](results/sm70-decode/long-context.json)

| Model | Prompt tokens | `ninfer-volta` donor | `ninfer-all` stock | `ninfer-volta-patch` |
|---|---:|---:|---:|---:|
| 27B | 32,768 | 836.42 / 51.66 / 93.70 | 292.14 / 14.12 / 64.66 | 829.58 / 48.23 / 172.63 |
| 27B | 65,536 | 741.14 / 51.32 / 87.09 | 264.67 / 14.21 / 61.68 | 730.71 / 48.21 / 151.15 |
| 27B | 131,072 | 603.17 / 42.72 / 76.82 | 224.16 / 12.31 / 56.30 | 591.26 / 43.22 / 119.94 |
| 35B | 32,768 | 3,308.36 / 125.79 / 451.52 † | 2,229.39 / 105.69 / 339.90 | 3,222.09 / 117.18 / 342.18 |
| 35B | 65,536 | 3,115.85 / 117.86 / 437.74 † | 2,198.56 / 105.72 / 331.28 | 3,129.09 / 116.49 / 340.85 |
| 35B | 131,072 | 2,889.66 / 113.49 / 422.35 † | 2,128.50 / 100.69 / 318.82 | 3,007.99 / 115.35 / 334.46 |

In the patched 35B rows, prefill and decode use the P2 stack (`0001`–`0005`). Copy uses the pre-P1 build (`0001`–`0003`). [35B copy measurements](results/sm70-decode/q4-matched.json)

† The 35B donor uses neroued NVFP4 weights, an embedded NF4 table in RAM, 2,048-token chunks, FP8 KV and full-head adaptive DFlash2 K7. Its prompt token IDs and output lengths match the Q4 runs. The pinned donor loader rejects the WaveCut Q4 artifact during startup, and its optimized proposal mode requires a full-vocabulary head. [Donor prose](results/sm70-decode/long-context.json) · [Donor copy](results/sm70-decode/long-context-copy.json) · [Compatibility probe](results/sm70-decode/q4-matched.json)

At 128K, the Q4 stock prose run accepted 434 of 3,955 drafts in 565 rounds. The patched P2 run accepted 491 of 3,549 drafts in 507 rounds. [P2 kernel and model results](results/sm70-p2/README.md) · [Earlier P1 cold measurements](results/sm70-p1/README.md)

**Copy** seeds the assistant with the opening of a Python file and asks it to continue the copy. Each comparison uses identical input token IDs and a 512-token output limit. The 27B stock and patched builds use a 12-token minimum match and draft up to 15 tokens. The 27B donor uses adaptive MTP and zero presence penalty. [27B copy measurements](results/sm70-decode/long-context-copy.json)

The 27B Volta verifier projects the 16 columns in two eight-column tiles for eligible packed NVFP4 and FP8 weights. Both tiles participate in the same verification round. At 32K, the NVFP4 down and gate/up projections dropped from 1,479 ms to 29 ms per traced round. [27B copy verification traces](results/sm70-decode/long-context-copy.json)

### 35B copy verification

On the matched `UD-Q4_K_M` artifact, stock and the pre-P1 patched build copied all 512 tokens exactly and accepted 447 of 447 proposals at each depth. The table gives engine decode time divided by the 64 reported rounds. The patch adds specialized hyper-connection, GDN and indexer paths for eligible eight-column lookup verification. [Matched Q4 counters and timings](results/sm70-decode/q4-matched.json) · [Historical kernel traces](results/sm70-decode/copy-35b-verification.json)

| Prompt tokens | Stock ms/round | Patched ms/round |
|---:|---:|---:|
| 32,768 | 23.49 | 23.33 |
| 131,072 | 25.03 | 23.86 |

### Warm prompt-cache replay

Each engine primes the prompt with eight generated tokens, then repeats it for 1,000 output tokens. The runner verifies that the engine recomputes at most 512 prompt tokens. The 35B patched rows use the pre-P1 build. Each cell reports **sustained / peak decode** in tokens per second. Sustained decode uses the client interval, and peak decode is the highest engine rate over a complete one-second reporting interval during the request.

| Model | Prompt tokens | `ninfer-volta` donor | `ninfer-all` stock | `ninfer-volta-patch` |
|---|---:|---:|---:|---:|
| 27B | 32,768 | 52.80 / 62.00 | 14.06 / 22.00 | 51.64 / 61.00 |
| 27B | 65,536 | 46.00 / 57.00 | 13.77 / 20.00 | 46.24 / 59.00 |
| 27B | 131,072 | 43.11 / 55.00 | 12.73 / 20.00 | 44.53 / 54.00 |
| 35B | 32,768 | 121.38 / 133.00 † | 103.27 / 109.00 | 118.96 / 137.00 |
| 35B | 65,536 | 117.40 / 129.00 † | 105.39 / 119.00 | 117.50 / 128.00 |
| 35B | 131,072 | 114.78 / 129.00 † | 99.50 / 109.00 | 115.60 / 134.00 |

At 128K, patched warm replay reduced time to first text from 221.73 s to 0.15 s on 27B and from 48.21 s to 0.76 s on 35B. [27B cache replay](results/sm70-decode/long-context-warm.json) · [Matched Q4 cache replay](results/sm70-decode/q4-matched.json)

† The 35B donor warm runs use the same NVFP4 weights and full-head profile as the cold donor runs. [Donor warm runs](results/sm70-decode/long-context-warm.json)

### 35B 64K proposal head and KV storage

Each run used the same 65,536-token prompt, 2,000 output tokens and patched `UD-Q4_K_M` profile on the pre-P1 build. Prefill and decode are in tokens per second. VRAM is the peak sampled during the request. [Launch flags, output fingerprints and speculation counts](results/sm70-decode/q4-matched.json)

| KV | Proposal head | Prefill | Decode | Peak VRAM (MiB) | Verification rounds |
|---|---|---:|---:|---:|---:|
| FP8 | Indexed | 2,903.19 | 117.47 | 31,066 | 1,025 |
| FP8 | Full | 2,903.70 | 115.49 | 30,790 | 1,022 |
| INT8 | Indexed | 2,694.66 | 116.73 | 31,136 | 1,039 |
| INT8 | Full | 2,695.59 | 114.09 | 30,860 | 1,037 |

Both heads streamed identical text within each KV format. FP8 and INT8 produced different continuations. With the full head, FP8 completed in 39.89 s and INT8 in 41.85 s.

## Apply and build

Run these commands from the root of this repository in Bash. Install Git, CUDA Toolkit 12.9, GCC and G++ 13, CMake, Ninja, Meson, Nasm, pkg-config, and the zlib and libzstd development packages first. Set `CMAKE_PREFIX_PATH` if those packages live under a local prefix.

```bash
patch_repo=$PWD
mkdir -p .work

git clone --branch 2026-12-19.11 https://github.com/iamwavecut/ninfer-all.git .work/ninfer-all
git -C .work/ninfer-all switch -c volta-sm70 474a055cb43a3327ef132fbf3a3e3333b9585fa7
git -C .work/ninfer-all am "$patch_repo/patches/0001-volta-prefill.patch"
git -C .work/ninfer-all am "$patch_repo/patches/0002-sm70-swa-hmma.patch"
git -C .work/ninfer-all am "$patch_repo/patches/0003-sm70-q4-topk-paired.patch"
git -C .work/ninfer-all am "$patch_repo/patches/0004-sm70-qsa-block-union.patch"
git -C .work/ninfer-all am "$patch_repo/patches/0005-sm70-q6k-moe-prefill.patch"
git -C .work/ninfer-all am "$patch_repo/patches/0006-sm70-vision-packed-attn-hmma.patch"
git -C .work/ninfer-all am "$patch_repo/patches/0007-sm70-vision-attn-single-pass.patch"
git -C .work/ninfer-all am "$patch_repo/patches/0008-sm70-vision-attn-kv-prefetch.patch"
git -C .work/ninfer-all am "$patch_repo/patches/0009-sm70-bf16-wide-route-odd-k.patch"
git -C .work/ninfer-all am "$patch_repo/patches/0010-tests-softmax-plain-packed-only.patch"
git -C .work/ninfer-all am "$patch_repo/patches/0011-sm70-vision-attn-fp32-score-scale.patch"
git -C .work/ninfer-all am "$patch_repo/patches/0012-sm70-vision-attn-tail-and-range.patch"

git clone https://github.com/drcain1/ninfer-volta.git .work/ninfer-volta
git -C .work/ninfer-volta checkout --detach ccad49ba1236aeff0fc82e5d806bde1aa9250775

export CUDA_ROOT=/usr/local/cuda-12.9
export MEDIA_DIR="$patch_repo/.work/media"
export CUTLASS_DIR="$patch_repo/.work/ninfer-volta/third_party/cutlass"
.work/ninfer-all/scripts/fetch-media-sources.sh "$MEDIA_DIR"

qualification/build.sh .work/ninfer-all .work/ninfer-all-sm70
```

The build targets native SM70 with PTX disabled. The server binary is `.work/ninfer-all-sm70/apps/ninfer-serve`. The upstream media fetch script verifies its dependency archives by digest. To build the scoring probe and operation test executables, install Python 3 and `patch` and run `python3 qualification/build_checks.py .work/ninfer-all .work/ninfer-all-sm70 --tests`. [Full build and reproduction instructions](AGENTS.md) · [Earlier qualification results](results/README.md)

## Reproduce the long-context benchmark

The recorded 35B tables ran the verified stock build `.work/stock-v5` (`4a901daf…`, [build manifest](results/sm70-decode/carbon-review/build.json)), `.work/p1-build` (`3980a457…`, applying `0001`–`0004`, [P1 evidence](results/sm70-p1/summary.json)) for the 35B cold prose rows, and `.work/main-535a04a-build` (`6fd61b0b…`, applying `0001`–`0003`, [matched Q4 evidence](results/sm70-decode/q4-matched.json)) for the unchanged 35B copy, warm-replay, and 64K head/KV sweep tables. The recorded 27B patched tables ran `.work/copy27-trial-build` (`f4f31365…`, [27B build ledger](results/sm70-decode/long-context.json)). When reproducing from fresh builds created with [AGENTS.md](AGENTS.md) or the build commands above, substitute `.work/baseline` for `--stock` and `.work/patched` (or `.work/ninfer-all-sm70`) for `--patched`. The 35B runs load the same non-abliterated Q4 artifact through `--dflash35`, which defaults to the host's WaveCut `UD-Q4_K_M` with DFlash2 attached, and the external BF16 table with `--ngram-residency disk`. Warm the BF16 table into the Linux page cache before timing the first arm so both arms run without cold-drive stalls (`< 3 ms` total table stall per run). Use the pinned [prompt token fixtures](qualification/long-context-prompts.json.gz).

```bash
for mode in cold copy warm; do
  mode_args=()
  if [[ $mode == copy ]]; then mode_args+=(--copy); fi
  if [[ $mode == warm ]]; then mode_args+=(--warm-cache); fi
  python3 qualification/window.py ".work/runs/q4-$mode" -- \
    python3 qualification/long_context.py --stock .work/stock-v5 --patched .work/main-535a04a-build \
      --cases 35b-stock 35b-patched --depths 32768 65536 131072 \
      --prefill-chunk 4096 --indexed-draft-head --draft-min-p 0.5 --kv-dtype fp8 "${mode_args[@]}" || break
done
```

FP8 with the indexed head is the runner default for 35B. For the 64K head and KV experiments, use `--patched .work/main-535a04a-build --cases 35b-patched --depths 65536 --output-tokens 2000` with the same profile. Use `--full-draft-head` for full-head runs and `--kv-dtype int8` for INT8 runs. Use a new evidence directory for each run.

For 27B, use `--patched .work/copy27-trial-build --cases 27b-patched --prefill-chunk 4096` or `--stock .work/stock-v5 --cases 27b-stock 27b-volta --prefill-chunk 2048`. Pass the [prepared donor Messages fixtures](AGENTS.md#refresh-the-readme-benchmarks) for donor copy runs. Use a new evidence directory and add `--copy` or `--warm-cache` for each workload.

The wrapper takes an idle PG500 window and verifies the original llama-swap profile with a generation check after the run.
