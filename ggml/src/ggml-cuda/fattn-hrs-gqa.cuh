#pragma once

// Dense one-token HRS attention, two or four neighboring queries per CTA. The same
// warp owns the same 32 rows as in flash_attn_ext_vec<128, 1, ...>.
template<int bits>
static __device__ __forceinline__ float4 hrs_gqa_read(const char * row, float & d, const float entry) {
    const int lane = threadIdx.x;
    const char * block = row + (lane >> 3)*(2 + 4*bits);
    d = __half2float(*(const half *) block);
    const int bit = (lane & 7)*4*bits;
    const auto * p = (const uint8_t *) block + 2 + bit/8;
    unsigned codes = p[0];
    if constexpr (bits >= 3) codes |= unsigned(p[1]) << 8;
    if constexpr (bits >= 5) codes |= unsigned(p[2]) << 16;
    if constexpr (bits & 1) codes >>= bit & 7;
    constexpr int mask = (1 << bits) - 1;
    if constexpr (bits == 4) {
        // The RAT table fits twice in a warp. All lanes execute each lookup.
        return make_float4(__shfl_sync(0xffffffff, entry, codes & mask),
                           __shfl_sync(0xffffffff, entry, (codes >> 4) & mask),
                           __shfl_sync(0xffffffff, entry, (codes >> 8) & mask),
                           __shfl_sync(0xffffffff, entry, (codes >> 12) & mask));
    }
    const float * cb = hrs_dev_cb(bits);
    return make_float4(cb[codes & mask], cb[(codes >> bits) & mask],
                       cb[(codes >> (2*bits)) & mask], cb[(codes >> (3*bits)) & mask]);
}

template<int bk, int bv, int heads>
static __global__ void __launch_bounds__(128) hrs_gqa_decode(
        const float * q, const char * k, const char * v, const half * mask, float * out, float2 * meta,
        const float scale, const int rows, const int sq, const int sk, const int sv, const int hk, const int hv) {
    ggml_cuda_pdl_lc();
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int head = blockIdx.z*heads;
    const int kv = head/16;
    const float entry = bk == 4 ? hrs_dev_cb(4)[lane & 15] : 0.0f;
    float4 query[heads], acc[heads] = {};
    float mx[heads], sum[heads] = {};
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int j = 0; j < heads; ++j) {
        float4 x = *(const float4 *)(q + (head+j)*sq + lane*4);
        query[j] = make_float4(scale*x.x, scale*x.y, scale*x.z, scale*x.w);
        mx[j] = -FLT_MAX/2.0f;
    }
    k += kv*hk;
    v += kv*hv;
    for (int base = blockIdx.y*128 + warp*32; base < rows; base += gridDim.y*128) {
        float score[heads] = {};
        // Keep a score in its owning lane, then broadcast the softmax weights.
#pragma unroll 4
        for (int i = 0; i < 32; ++i) {
            float d;
            const float4 x = hrs_gqa_read<bk>(k + size_t(base+i)*sk, d, entry);
#pragma unroll
            for (int j = 0; j < heads; ++j) {
                const float4 a = query[j];
                // Without an explicit first FMA nvcc can round y first, unlike vec.
                float dot = __fmaf_rn(x.x, a.x, 0.0f);
                dot = __fmaf_rn(x.y, a.y, dot);
                dot = __fmaf_rn(x.z, a.z, dot);
                dot = __fmaf_rn(x.w, a.w, dot);
                const float s = warp_reduce_sum(d*dot);
                if (lane == i) score[j] = s;
            }
        }
        const float bias = __half2float(mask[base+lane]);
        [[maybe_unused]] float factors[heads] = {};
#pragma unroll
        for (int j = 0; j < heads; ++j) {
            const float s = score[j] + bias;
            const float next = fmaxf(mx[j], warp_reduce_max(s + FATTN_KQ_MAX_OFFSET));
            const float adjust = expf(mx[j] - next);
            mx[j] = next;
            score[j] = expf(s-next);
            sum[j] = sum[j]*adjust + score[j];
            // Match nvcc's contraction choices for the existing vector kernels on sm_120a.
            if constexpr (bv % 2 != 0) {
                acc[j].x = __fmul_rn(acc[j].x, adjust);
                acc[j].y = __fmul_rn(acc[j].y, adjust);
                acc[j].z = __fmul_rn(acc[j].z, adjust);
                acc[j].w = __fmul_rn(acc[j].w, adjust);
            } else {
                factors[j] = adjust;
            }
        }
        // Peel the first value for even widths so the remaining loop has no
        // rescaling branch, while retaining the vector path's FMA order.
        if constexpr (bv % 2 == 0) {
            float d;
            const float4 x = hrs_gqa_read<bv>(v + size_t(base)*sv, d, entry);
#pragma unroll
            for (int j = 0; j < heads; ++j) {
                const float w = __shfl_sync(0xffffffff, score[j], 0);
                acc[j].x = __fmaf_rn(acc[j].x, factors[j], (x.x*d)*w);
                acc[j].y = __fmaf_rn(acc[j].y, factors[j], (x.y*d)*w);
                acc[j].z = __fmaf_rn(acc[j].z, factors[j], (x.z*d)*w);
                acc[j].w = __fmaf_rn(acc[j].w, factors[j], (x.w*d)*w);
            }
        }
#pragma unroll 4
        for (int i = bv % 2 == 0 ? 1 : 0; i < 32; ++i) {
            float d;
            float4 x = hrs_gqa_read<bv>(v + size_t(base+i)*sv, d, entry);
            x.x *= d;
            x.y *= d;
            x.z *= d;
            x.w *= d;
#pragma unroll
            for (int j = 0; j < heads; ++j) {
                const float w = __shfl_sync(0xffffffff, score[j], i);
                acc[j].x = __fmaf_rn(x.x, w, acc[j].x);
                acc[j].y = __fmaf_rn(x.y, w, acc[j].y);
                acc[j].z = __fmaf_rn(x.z, w, acc[j].z);
                acc[j].w = __fmaf_rn(x.w, w, acc[j].w);
            }
        }
    }

    __shared__ float maxima[heads][4], sums[heads][4];
    __shared__ float4 values[heads][4][32];
#pragma unroll
    for (int j = 0; j < heads; ++j) {
        if (!lane) maxima[j][warp] = mx[j];
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < heads; ++j) {
        const float peak = warp_reduce_max(lane < 4 ? maxima[j][lane] : -FLT_MAX/2.0f);
        const float factor = expf(mx[j]-peak);
        values[j][warp][lane] = make_float4(acc[j].x*factor, acc[j].y*factor, acc[j].z*factor, acc[j].w*factor);
        // The denominator is rescaled before its warp reduction in the vector kernel.
        const float scaled = warp_reduce_sum(sum[j]*factor);
        if (!lane) sums[j][warp] = scaled;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < heads; ++j) {
        const int part = (head+j)*gridDim.y + blockIdx.y;
        const int t = warp*32 + lane;
        float result = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) result += ((const float *) values[j][w])[t];
        out[part*128+t] = result;
        if (!warp) {
            const float peak = warp_reduce_max(lane < 4 ? maxima[j][lane] : -FLT_MAX/2.0f);
            const float total = warp_reduce_sum(lane < 4 ? sums[j][lane] : 0.0f);
            if (!lane) meta[part] = make_float2(peak, total);
        }
    }
}

template<int bk, int bv, ggml_type tk, ggml_type tv>
static void hrs_gqa_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const int n = int(k->ne[1]);
    // Match the reference's split count. Changing this changes the FP32 summation order.
    int active = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,
        flash_attn_ext_vec<128, 1, tk, tv, false, false, false>, 128, 0));
    const int wave = ggml_cuda_info().devices[ctx.device].nsm*active;
    int parts = active, best = 0, waves_best = 0;
    for (int p = active; p <= n/128; ++p) {
        const int waves = (32*p + wave-1)/wave;
        if (best >= 95 && waves > waves_best) break;
        const int efficiency = 100*32*p/(waves*wave);
        if (efficiency > best) {
            best = efficiency;
            parts = p;
            waves_best = waves;
        }
    }
    ggml_cuda_pool_alloc<float> tmp(ctx.pool(), parts*32*128);
    ggml_cuda_pool_alloc<float2> meta(ctx.pool(), parts*32);
    float scale;
    memcpy(&scale, dst->op_params, sizeof(scale));
    // More CTAs for ORI/RAT, but keep the original split count per head.
    constexpr int heads = bk == 3 ? 4 : 2;
    const ggml_cuda_kernel_launch_params params(dim3(1, parts, 32/heads), dim3(32,4), 0, ctx.stream());
    ggml_cuda_kernel_launch(hrs_gqa_decode<bk,bv,heads>, params,
        (const float *) q->data, (const char *) k->data, (const char *) v->data, (const half *) dst->src[3]->data,
        tmp.ptr, meta.ptr, scale, n, int(q->nb[2]/sizeof(float)), int(k->nb[1]), int(v->nb[1]), int(k->nb[2]), int(v->nb[2]));
    const ggml_cuda_kernel_launch_params combine(dim3(1,32), dim3(128), parts*sizeof(float2), ctx.stream());
    launch_fattn_combine_results<128>(combine, tmp.ptr, meta.ptr, (float *) dst->data, parts);
}

static bool hrs_gqa_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const auto * mask = dst->src[3];
    static const bool enabled = [] { const char * s = getenv("GGML_CUDA_HRS_GQA"); return s && !strcmp(s,"1"); }();
    if (!enabled || ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_BLACKWELL ||
        q->ne[0]!=128 || q->ne[1]!=1 || q->ne[2]!=32 || q->ne[3]!=1 || q->type!=GGML_TYPE_F32 ||
        q->nb[0]!=sizeof(float) || q->nb[2]%16 || uintptr_t(q->data)%16 ||
        k->ne[0]!=128 || v->ne[0]!=128 || k->ne[2]!=2 || v->ne[2]!=2 || k->ne[3]!=1 || v->ne[3]!=1 ||
        k->ne[1]<8192 || k->ne[1]>524288 || k->ne[1]%256 || v->ne[1]!=k->ne[1] ||
        !mask || mask->type!=GGML_TYPE_F16 || mask->ne[2]!=1 || mask->ne[0]<k->ne[1] || mask->nb[0]!=2 ||
        dst->src[4] || dst->src[5] || ggml_flash_attn_ext_has_bias(dst) || dst->op_params[1] || dst->op_params[2]) return false;
    for (const auto * t : {k,v}) {
        if (t->nb[0]!=ggml_type_size(t->type) || t->nb[1]>INT_MAX || t->nb[2]>INT_MAX ||
            (t->nb[1] | t->nb[2] | uintptr_t(t->data)) & 1) return false;
    }
#define HRS_GQA_PAIR(K,V,BK,BV) \
    if (k->type==GGML_TYPE_HRS_##K && v->type==GGML_TYPE_HRS_##V) { \
        hrs_gqa_launch<BK,BV,GGML_TYPE_HRS_##K,GGML_TYPE_HRS_##V>(ctx, dst); return true; \
    }
    HRS_GQA_PAIR(ORI,ORI,6,6)
    HRS_GQA_PAIR(ORI,VER,6,5)
    HRS_GQA_PAIR(RAT,RAT,4,4)
    HRS_GQA_PAIR(RAT,INA,4,3)
    HRS_GQA_PAIR(INA,INA,3,3)
    HRS_GQA_PAIR(INA,VEM,3,2)
#undef HRS_GQA_PAIR
    return false;
}
