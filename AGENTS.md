# Volta prefill and decode qualification

This repository carries a mail patch for the Tesla PG500-216. The target is
`iamwavecut/ninfer-all` release `2026-12-19.11`, commit
`474a055cb43a3327ef132fbf3a3e3333b9585fa7` (rebased from `2026-12-09.1`, `b38f0019`;
see [rebase qualification](results/sm70-rebase-20261219/README.md)). The donor is
`drcain1/ninfer-volta` at `ccad49ba1236aeff0fc82e5d806bde1aa9250775`.
The donor vendors the CUTLASS v4.4.2 headers at
`da5e086dab31d63815acafdac9a9c5893b1c69e2`. Original license notices are
included in the patch. The historical donor binary's local K8V4 modification
does not occur in the patch.

The 35B README cold prefill/decode benchmarks on this host use
`.work/p2-wide-build/apps/ninfer-serve` (applying `0001`–`0005`); the 35B copy,
warm-replay, and 64K head/KV sweep tables use
`.work/main-535a04a-build/apps/ninfer-serve`. The 27B README benchmarks
use `.work/copy27-trial-build/apps/ninfer-serve`. The earlier
[decode qualification](results/sm70-decode/carbon-review/README.md) records cold
300-token generations on stock, v14 and ninfer-volta. The v14 executable is
`.work/decode-v14-final/apps/ninfer-serve`. The
[build manifest](results/sm70-decode/carbon-review/build.json) and
[binary hashes](results/sm70-decode/carbon-review/binaries.sha256) identify the
verified native images. The [Carbon High review](results/sm70-decode/carbon-review/review.md)
and [v13 report](results/sm70-decode/README.md) document the starting revision.
The [previous SM70 report](results/sm70-fixes/README.md) describes the earlier
prefill patch at `.work/patched-sm70/apps/ninfer-serve`.
The [v4 results](results/README.md) cover `.work/patched-v4/apps/ninfer-serve`.

## Apply and build

Run these commands from this repository in Bash. Use a new build directory for
each revision. Install CUDA Toolkit 12.9, GCC and G++ 13, CMake, Ninja, Meson,
Nasm, pkg-config, zlib and libzstd development packages. The upstream media
script verifies FFmpeg, dav1d and Mbed TLS archives by digest. Set
`CMAKE_PREFIX_PATH` when using a local development package prefix.

```bash
repo=$PWD
mkdir -p .work
git clone --branch 2026-12-19.11 https://github.com/iamwavecut/ninfer-all.git .work/baseline-src
git clone https://github.com/drcain1/ninfer-volta.git .work/donor
git -C .work/donor checkout --detach ccad49ba1236aeff0fc82e5d806bde1aa9250775
git clone --no-hardlinks .work/baseline-src .work/verified
git -C .work/verified checkout --detach 474a055cb43a3327ef132fbf3a3e3333b9585fa7
git -C .work/verified am "$repo/patches/0001-volta-prefill.patch"
git -C .work/verified am "$repo/patches/0002-sm70-swa-hmma.patch"
git -C .work/verified am "$repo/patches/0003-sm70-q4-topk-paired.patch"
git -C .work/verified am "$repo/patches/0004-sm70-qsa-block-union.patch"
git -C .work/verified am "$repo/patches/0005-sm70-q6k-moe-prefill.patch"
git -C .work/verified am "$repo/patches/0006-sm70-vision-packed-attn-hmma.patch"
git -C .work/verified am "$repo/patches/0007-sm70-vision-attn-single-pass.patch"
git -C .work/verified am "$repo/patches/0008-sm70-vision-attn-kv-prefetch.patch"
git -C .work/verified am "$repo/patches/0009-sm70-bf16-wide-route-odd-k.patch"
git -C .work/verified am "$repo/patches/0010-tests-softmax-plain-packed-only.patch"
git -C .work/verified am "$repo/patches/0011-sm70-vision-attn-fp32-score-scale.patch"
git -C .work/verified am "$repo/patches/0012-sm70-vision-attn-tail-and-range.patch"
export MEDIA_DIR="$repo/.work/media"
export CUDA_ROOT=/usr/local/cuda-12.9
.work/baseline-src/scripts/fetch-media-sources.sh "$MEDIA_DIR"
qualification/build.sh .work/baseline-src .work/baseline
python3 qualification/build_checks.py .work/baseline-src .work/baseline
export CUTLASS_DIR="$repo/.work/donor/third_party/cutlass"
qualification/build.sh .work/verified .work/patched
python3 qualification/build_checks.py .work/verified .work/patched --tests
```

The release owns KV pages, cache eviction, FP16/FP32 state conversion and server
configuration. The patch adds dense INT8 prefill for
Q24/KV4, row-FP8 sparse prefill for Q16/KV2, two-stage GDN for 32/48 value
heads, and CUTLASS for eligible prepared FP16 projections with FP32 accumulation.
The 27B wide FP8 GDN input applies the weight row scale to both output planes.
On 35B, the wide hyper-connection down and up projections scale each BF16 weight
and activation row by a power of two before the prepared GEMM and undo that
scaling on the FP32 output. Non-finite rows use the original operands for their
dot products. Both wide paths record the positions of finite inputs that FP16
cannot represent exactly after scaling. The GEMM omits those elements, then the
FP32 epilogue restores each affected product once. The 27B A16 caller can supply the
public workspace minimum or reserve the engine's preferred workspace for the prepared path.
The builds target native SM70 with PTX disabled. See [SM70 fix qualification](results/sm70-fixes/README.md).

The 35B resident Q6_K routed down projection uses a separate SM70 schedule
for 2,048 to 32,768 tokens per expert call. The serving executor can group
several prefill chunks into one expert call. [P2 qualification](results/sm70-p2/README.md)

For 27B decode, the loader rearranges eligible device-resident NVFP4 and FP8
weights into 32-row panels on upload and on restoration. Each data file stays
in its original format. The narrow projection kernels stage BF16 inputs using
a per-token power-of-two scale, accumulate in FP32, and account for values
outside the exact FP16 representation. The indexed Q4 head and Q8 MTP
projections use dedicated single-token reductions. For ordinary and MTP decode,
the distinct, device-resident 27B FP8 output head uses a packed projection with
FP32 output.
Verification with nine through sixteen columns uses two prepared activation
tiles for eligible packed NVFP4 and FP8 projections. Each tile keeps its own
FP16 correction metadata and writes its original columns in the shared verifier.
The 27B MTP benchmark uses `--spec mtp --draft-tokens 3
--lm-head-draft`. The 35B adaptive benchmark uses `--spec dflash2 --draft-tokens 7
--adaptive-mtp --full-draft-head` with the attached drafter. The decode report
also measures the indexed head under `--lm-head-draft`. On 35B, narrow Q8
projections and the small BF16 GDN controls have separate row reductions.
Single-sequence DFlash2 uses the width selected by its controller on the
single-device, 40-layer, top-8, 256-expert configuration with resident experts.
The route checks include compute capability 7.0. Inspect the width, layout,
stride and capability predicates before extending them.

On the indexed 27B DFlash2 path, the release also packs the separate FP8
target head and the joined Q8 drafter gate/up projections. The Q4 proposal
operation retains global-ID tie ordering at every verification width. The 35B
loader can pack a dedicated full vocabulary head. Indexed proposal modes retain
the row layout needed to gather tokens mentioned in the prompt. On 35B the
SM70 DFlash2 attention kernel requires a full 2048-token ring and standalone
proposal widths from one through six. Adaptive decoding uses this route. Fused
fixed-width proposals use original attention. Separate CUDA Graphs cover short and full rings. The benchmark
report gives the matched arguments, confidence floors and rates separately for
8K prose and the shorter prompts. [300-token results](results/sm70-decode/carbon-review/README.md)

The single-device 35B model reserves a prepared FP16 activation plane for its
eligible Q8 projections when a greedy lookup round verifies seven drafts
plus the anchor. The lookup pass has its own CUDA graph. The tensor-core
route accumulates in FP32 and restores input values that could not be
represented exactly in the plane. Inputs needing a full replay use a BF16
warp reduction. The loader packs the eligible combined GDN input weight into
row panels in device memory. QKV and z share one prepared input. The fused
projection writes raw QKV for prefix commit and produces convolution outputs
and BF16-derived controls for the recurrence.

In eight-column context-lookup verification, 35B BF16 hyper-connections use
split-K Volta tensor-core
products with FP32 accumulation and retain the FP32 residual stack. Their
normalized and low-rank inputs use a pair of FP16 values, with FP32 replay
for tiles outside that range. The short sparse-indexer route normalizes and
rotates each query once, then scores tiles of blocks in FP32. Ordinary DFlash2
verification keeps the earlier hyper-connection and indexer arithmetic.
[Prose recovery](results/sm70-decode/35b-prose-recovery.json)
[Copy-decode results](results/sm70-decode/long-context-copy.json)

## Reproduce on the PG500

The 300-token decode comparison uses two disjoint 8K prose prompts and a
short reasoning prompt on both models. Use `--short-reasoning` for the 27B
short-prompt comparison. The runner verifies that each request reached its
output limit, missed the prefix cache and used the selected speculative backend. It
records the engine rate and the client interval between first output and
stream completion. Use the attached 35B drafter for the release comparison.
The [v13 decode report](results/sm70-decode/README.md) gives the matched commands
and [35B replay instructions](qualification/dflash-replay.md) specify the
artifact and fixed-prefix controls.

The runner uses the local artifact paths in `qualification/measure.py`. Check
`results/artifacts.sha256` against the corresponding files, including the 35B
BF16 external table (and the archived IQ4_NL table for earlier runs). The dense donor pack is derived from the same dense
weights. The historical 35B donor used the neroued weight pack and an embedded
table. Its numbers in `results/donor-reference.json` are reference measurements.

The GPU window is specific to the llama-swap service in `/home/simon/llama`
on port 8082. Build both binaries and test programs first. The wrapper records
the active model and backend command, checks scheduler gauges and GPU activity,
stops the compose service, and restores the same profile with a generation
check when its child exits. Give each window a new evidence directory on the
models volume. Use Python 3, PyYAML, patch, Docker Compose, Nsight Systems, and
`nvidia-smi` from a shell with access to that service and the device.

```bash
mkdir -p .work/runs
for mode in tests memcheck profile quality cache smoke speed; do
  python3 qualification/window.py ".work/runs/$mode" -- \
    python3 qualification/measure.py --mode "$mode" \
    --stock .work/baseline --patched .work/patched || break
done
python3 qualification/report.py speed .work/runs/speed/speed --reference-speed results/speed.json --require-gates
python3 qualification/report.py quality .work/runs/quality/quality
```

Both speed arms use the bundled prompt fixture, private copies of the same
device profile, chunk 2048 (`NINFER_PREFILL_ALIGN=0`), one active sequence, CUDA Graphs, no speculation and cold
prefixes. The 35B table uses disk residency (`--ngram-residency disk`) and its speed and scoring runs keep all sparse KV positions on device. Each round switches the starting
arm. Request logs supply prefill and decode time, the SSE reader timestamps
first output, and a 100 ms sampler records peak GPU memory. The default three
rounds produce per-arm ranges and sample standard deviations. The speed gate
compares the slowest patched run with the fastest stock run at each depth.
The dense donor token digests in `qualification/donor-27b-tokens.json` come
from its own request parser and host frontend. Regenerate them using the donor
build used to package the serving binary and its loader bundle.

```bash
python3 qualification/donor_tokens.py \
  /models/ninfer-all/bench-runs/ninfer-volta-20261208/build \
  /models/engine/drcain1-ninfer-volta/runtime/ccad49b-no-k8v4 \
  /models/engine/drcain1-ninfer-volta/artifacts/qwen3_8_27b_nvfp4.volta.ninfer \
  --ids qualification/donor-27b-ids.json.gz
```

For a matched donor comparison report the candidate/donor mean ratio and
check it against 0.90. Record unmatched inputs explicitly.

The selected release's 300-token comparisons, operation tests, scoring, cache
and suspend/resume evidence are in `.work/runs/decode-release-final`.
The initial clean decode build was tested in `.work/runs/decode-native-final`
and the isolated head and workspace corrections in `.work/runs/decode-head-final`.
A final operation recheck in `.work/runs/decode-release-op-recheck` ran the tests
whose executables changed when the qualification linker refreshed a stale test
helper archive. All four windows restored the original serving profile.
The [release checks](results/sm70-decode/qualification.json) include the final per-model
48-step forced decode and 8,191-token scoring comparisons. Reproduction uses
the shared fixed inputs under `.work/runs/decode-v8-checks/incremental`.
The earlier SM70 qualification window is `.work/runs/sm70-fixes`. It contains both clean-build
arms, all three speed rounds, the matched 27B donor runs and the service restoration probe.
The retained v4 GPU window is `.work/runs/dense-v2`. Its
`candidate-v4` subdirectory contains the timed requests, scoring reports and
sampled logits, cache telemetry, smoke responses and final Nsight traces.
The original stock traces are under `.work/runs/profile-2` (27B) and
`.work/runs/profile35-v1` (35B).

The profiling mode traces one 8192-token prefill with one generated token.
Inspect the CUDA kernel summary and request log alongside end-to-end time.
To trace only an updated candidate, add `--arms patched` to the profiling command.
To select one numerical suite, use `--mode tests --ops hyper_connection`.
Scoring compares public vocabulary logits before the upstream scoring reduction
at four positions, plus perplexity over matched disjoint windows of 8192 tokens.
The scoring overlay links only into the measurement executable in both arms. It requests
2,048-token backbone chunks, projects the 35B head in tiles of at most 512 rows, and
records actual backbone widths, head widths, target-token and device-profile digests. The cache runs
request automatic host cache with a 4096 MiB reserve, record observed occupancy
and transfers, and replay a branch after disjoint prompts displace it.
Archived smoke profiles preserve their own KV, speculation and table settings.

## Refresh the README benchmarks

Compare engines on the same target checkpoint, quantized weights and auxiliary
model inputs. Prefer the identical model file in every arm and record its
SHA-256. When an engine needs a different container or tensor layout, record
each file's digest and verify that the repack preserves the quantized tensors
and their scales. Verify weight identity independently of model names,
tokenizers and prompt fingerprints. Label results from different target or
drafter weights, quantization recipes or lookup tables when displaying them
alongside matched results. Use matched runs for engine speedup ratios and
qualification gates.

For the Qwen4-35B-A3B README benchmarks, use the non-abliterated WaveCut
`Qwen4-35B-A3B-UD-Q4_K_M-DFlash2-Q8_0-ninfer-v3.ninfer` artifact and the
same external BF16 table with disk residency (`--ngram-residency disk`, warm OS
page cache) in both `ninfer-all` arms. Use FP8 KV and
the indexed DFlash2 proposal head for these benchmarks and for the patched
Qwen4 llama-swap startup profile `qwen4-35b-a3b-q4-1m-nvp`. The historical 35B donor
results use the donor's neroued weights, embedded table and full proposal head.
The current Q4 artifact and table digests are in [the artifact ledger](results/artifacts.sha256).
For a launch-setting experiment, hold the engine build, weights, prompt token
IDs, output limit, cache state and other launch settings fixed. Record the
effective settings, speculation counts and peak GPU memory alongside rates.

When a change affects prefill, decode, cache behavior, or the benchmark
serving profile, remeasure the affected rows in the README's main benchmark
tables with the current build. Update the table values, launch settings, and
linked measurement files together. When retaining earlier stock or donor
controls, label their settings and preserve the matched prompt token IDs
and output lengths.

For changes to decode or speculative drafting, also refresh the affected copy
rates with `qualification/long_context.py --copy` using the same prompt depths.
Retain prompt and output fingerprints, accepted n-gram counters where exposed,
and the timings. Prepare the archived donor's Messages requests on the host
using the donor build, bundle and corresponding same-weight artifact. Run
`python3 qualification/donor_tokens.py BUILD BUNDLE ARTIFACT --long-context-copy 27b --ids .work/copy-27b.json.gz`.
The fixture probe uses the donor request parser and frontend to verify the
token sequence before streaming the benchmark. The 27B donor copy runner sets
`--presence-penalty 0` to match the release requests and requires an exact
512-token copy with the model's normal stop handling.

## Refresh against a later release

Start from its exact upstream commit, read the current attention and GDN
contracts, then apply the patch with `git am -3`. Resolve layout or dispatch
changes in the checkout and rerun the operation tests, model scores, cache
cases, traces and paired cold measurements. Record the new source and donor
SHAs, artifact digests, table placement and hardware state. After committing
the refreshed source change, regenerate the mail patch and build it in another
clean clone before recording results.

```bash
git -C .work/verified format-patch -1 --stdout --full-index --base="$new_base" \
  > patches/0001-volta-prefill.patch
```

`patches/0002-sm70-swa-hmma.patch` (D1), `0003-sm70-q4-topk-paired.patch`
(D8a), `0004-sm70-qsa-block-union.patch` (P1), and `0005-sm70-q6k-moe-prefill.patch`
(P2) apply on top of 0001 in that order, followed by `0006`–`0012` (R1219: SM70 vision attention,
the BF16 odd-K wide route, the large-logit score-scale fix and the softmax-tail / BF16-range fix; `0010` is test-only). Regenerate them from their own commits
after refreshing 0001, or fold them into 0001 for the next mail-patch version.
