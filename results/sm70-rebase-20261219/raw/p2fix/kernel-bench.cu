// Standalone timing of packed_attention_volta_wmma_kernel (one header variant per binary).
// bench <seg_len> <segments> <qk_amp> <iters>
#include KHDR
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <cstdint>
using namespace ninfer::ops;

int main(int argc, char** argv) {
    const int L = argc > 1 ? atoi(argv[1]) : 4096, S = argc > 2 ? atoi(argv[2]) : 4;
    const float amp = argc > 3 ? atof(argv[3]) : 1.0f;
    const int iters = argc > 4 ? atoi(argv[4]) : 20;
    const int T = L * S, H = kPackedAttentionHeads, D = kVoltaPackedHeadDim;
    const size_t n = (size_t)T * H * D;
    std::vector<__nv_bfloat16> q(n), k(n), v(n);
    uint32_t st = 12345u;
    auto rnd = [&]() { st = st * 1664525u + 1013904223u; return (st >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f; };
    for (size_t i = 0; i < n; ++i) {
        q[i] = __float2bfloat16(rnd() * amp);
        k[i] = __float2bfloat16(rnd() * amp);
        v[i] = __float2bfloat16(rnd() * 2.0f);
    }
    __nv_bfloat16 *dq, *dk, *dv, *dout;
    cudaMalloc(&dq, n * 2); cudaMalloc(&dk, n * 2); cudaMalloc(&dv, n * 2); cudaMalloc(&dout, n * 2);
    cudaMemcpy(dq, q.data(), n * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, k.data(), n * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, v.data(), n * 2, cudaMemcpyHostToDevice);
    const int tiles = S * ((L + kVoltaPackedBr - 1) / kVoltaPackedBr);
    const dim3 grid(tiles, H, 1);
    const int64_t sd = 1, sh = D, stt = (int64_t)H * D;
    auto run = [&]() {
        packed_attention_volta_wmma_kernel<<<grid, kVoltaPackedThreads, kVoltaPackedSmemBytes>>>(
            dq, dk, dv, nullptr, T, L, dout, sd, sh, stt, sd, sh, stt, sd, sh, stt);
    };
    for (int i = 0; i < 3; ++i) run();
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    float best = 1e30f, sum = 0;
    for (int i = 0; i < iters; ++i) {
        cudaEventRecord(a); run(); cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); best = fminf(best, ms); sum += ms;
    }
    cudaError_t e = cudaGetLastError();
    std::vector<__nv_bfloat16> o(n);
    cudaMemcpy(o.data(), dout, n * 2, cudaMemcpyDeviceToHost);
    double cs = 0; for (size_t i = 0; i < n; i += 97) cs += (double)__bfloat162float(o[i]);
    printf("L=%d S=%d amp=%.1f best=%.3f ms mean=%.3f ms checksum=%.6f %s\n", L, S, amp, best, sum / iters, cs,
           e == cudaSuccess ? "" : cudaGetErrorString(e));
    return 0;
}
