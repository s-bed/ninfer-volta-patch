# D8a and D5 trials (2026-12-11)

Same host, power limit and method as [D1](../sm70-d1/README.md): one binary
built from 0001 + 0002 + 0003, with an environment switch for each trial and
passes ordered on, off, off, on. Kernel times come from one `--trace` pass per
variant (Nsight Systems, 300-token 8K request).

## D8a: 27B Q4 proposal top-k (`patches/0003-sm70-q4-topk-paired.patch`)

`q4_quad_topk` reads the 131,072-row proposal head (about 356 MB of codes and
scales) once per call at well under the PG500's bandwidth. Each lane reads 32
bytes of a row per group, with rows 2,560 bytes apart. Four variants were
traced on `27b-patched-dflash2`:

| Variant | Blocks/SM (`__launch_bounds__`) | Groups loaded per step | REG | Mean per call |
|---|---|---|---|---|
| release | 4 | 1 | 85 | 1,383.9 us |
| 0003 | 4 | 2 | 101 | **1,031.9 us** |
| | 8 | 2 | 64 | 1,798.6 us |
| | 8 | 1 | 64 | 2,013.0 us |

All variants: `STACK:0 LOCAL:0`, 57 calls. Capping registers at 64 for eight
blocks per multiprocessor cost more than the extra occupancy returned. Issuing
two groups' loads before their products cut the kernel by 25%. The FP32 group
scaling, the correction path and the global-ID tie order are unchanged.
`NINFER_VOLTA_Q4_TOPK_PAIRED=0` restores the release kernel.

`ninfer_linear_topk_test` passes in both modes. End to end, decode tokens/s
(engine), mean of two passes:

| Prompt | Release | 0003 | Change |
|---|---|---|---|
| 8K prose 1 | 40.30 | 40.40 | +0.2% |
| 8K prose 2 | 44.06 | 44.24 | +0.4% |
| Short reasoning | 91.19 | 91.51 | +0.4% |

Generated text was identical in all four passes. The kernel gain (about
0.35 ms a call) is small next to a 27B round. The donor reaches 575 us with a
load-time panel-packed head (`Prepacked`, one contiguous 512-byte load per
warp and group). Its row-major path reads the head the same way this kernel
does. Closing the rest of the gap needs that repack (or a resident copy of the
head in that layout) and a matching layout for the widths below 5 that use
the generic route.

Evidence: `y-d8a-pass*`, traces `x-q4v{0,1,2,3}-trace/`.

## D5: 35B routed NVFP4 MoE decode (not contributed)

The release decode runs `moe_decode_up_kernel` (REG 128, 4 blocks/SM) and
`moe_decode_down_rows_kernel` (one 512-thread block per SM, REG 55-92). The
donor's `grouped_gate_up_decode_v100` / `grouped_down_decode_v100` expect a
different expert layout: fused gate/up rows, codes separate from 128x4-swizzled
UE4M3 scales, and a per-matrix FP32 divisor. They use FP16 HMMA and combine
experts with float `atomicAdd`. A port needs a load-time repack of all 256
experts, new workspace, and gives up the release's order-independent
fixed-point sum.

Trial: launch two `down_rows` blocks per SM where the occupancy query allows
it, leaving the kernel and its fixed-point sum unchanged.

| `down_rows` | One block/SM | Two blocks/SM |
|---|---|---|
| `T=2` | 36.7 us | 28.0 us |
| `T=4` | 49.4 us | 36.6 us |
| Traced GPU kernel total | 2,877 ms | 2,776 ms |

End to end, decode fell by 1.7-1.8% at 8K and 32K (8K-1 98.8 vs 100.4, 8K-2
104.5 vs 106.3, 32K 95.5 vs 97.2) and 0.2% on short reasoning, with identical
text, also after caching the occupancy query.
The trace total shows that GPU kernel time per run did not grow. A likely
cause is that the routed down product overlaps the work on the other streams
and a second block per SM takes their room, but this was not traced per
stream. The trial is not in the patches. Evidence: `y-d5-pass*` (`b2` = two
blocks), traces `x-d5-b{1,2}-trace/`.
