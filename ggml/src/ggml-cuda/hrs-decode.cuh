#pragma once

#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "hrs-cuda.cuh"

// Plain HRS decode has very few blocks per launch. Parallelize over the
// legacy scale candidates, not the 32 values: each lane preserves the scalar
// encoder's accumulation order, including the first-scale tie break.
template<int bits, typename block_t, typename idx_t>
static __global__ void hrs_decode_row(const float * src, const idx_t * ids, block_t * dst, int64_t dst_stride) {
    static_assert(HRS_SS_COUNT == 32 && HRS_SS_SPARSE_COUNT == 16 && bits >= 4 && bits <= 6,
                  "expected RAT, VER or ORI scale grid");
    const int lane = threadIdx.x;
    const float * cb = hrs_dev_cb(bits);
    constexpr int levels = 1 << bits;
    constexpr float gain = bits == 6 ? HRS_GAIN_ori : bits == 5 ? HRS_GAIN_ver : HRS_GAIN_rat;
    ggml_cuda_pdl_sync();
    const float * x = src + blockIdx.x*QK_HRS;
    block_t * out = dst + int64_t(ids[0])*dst_stride + blockIdx.x;
    float norm_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < QK_HRS; ++j) {
        norm_sq += x[j]*x[j];
    }
    const float norm = sqrtf(norm_sq);
    if (!(norm > 1e-10f)) {
        if (lane == 0) out->d = __float2half(0.0f);
        if (lane < 4*bits) out->qs[lane] = 0;
        return;
    }
    const float inv = 1.0f/norm;
    // Duplicate RAT's 16 trials so the pack phase still has a complete warp.
    const float is = 1.0f/(bits == 4 ? hrs_ss_at_sp(lane%HRS_SS_SPARSE_COUNT) : hrs_dev_ss_at(lane));
    float dot = 0.0f, sq = 0.0f;
    #pragma unroll 4
    for (int j = 0; j < QK_HRS; ++j) {
        const float r = cb[hrs_dev_nearest(cb, levels, x[j]*inv*is)];
        dot += r*x[j]*inv;
        sq += r*r;
    }
    const float score = dot/sqrtf(sq > 1e-20f ? sq : 1e-20f);
    const float best = warp_reduce_max<32>(score);
    const int winner = __ffs(ggml_cuda_ballot(score == best)) - 1;
    const float winning_is = ggml_cuda_shfl(is, winner, 32);
    if (lane == winner) {
        const float alpha = dot/(sq > 1e-20f ? sq : 1e-20f);
        out->d = __float2half(norm*alpha*gain);
    }
    const int code = hrs_dev_nearest(cb, levels, x[lane]*inv*winning_is);
    const int first = lane*8/bits;
    unsigned packed = 0;
    #pragma unroll
    for (int j = 0; j < (bits+6)/bits + 1; ++j) {
        packed |= unsigned(ggml_cuda_shfl(code, (first+j)%32, 32)) << (bits*j);
    }
    if (lane < 4*bits) out->qs[lane] = uint8_t(packed >> ((lane*8)%bits));
}
