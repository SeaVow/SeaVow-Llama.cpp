// [TAG_HERRSCHER_KV]
//
// Herrscher KV codecs - CUDA device side.
//
// Codebooks are per-translation-unit static device arrays (the CPU copies live in
// ggml-herrscher.h; the two must stay in sync - they come from the same fit run).
// The scale search mirrors the CPU implementation: the candidate scales the codebook
// for the assignment, the final scale is folded into d as the least-squares alpha.

#pragma once

#include "ggml-common.h"

#include <math.h>
#include <cstring>

#define QK_HRS 32

#define HRS_SS_COUNT 32

static __device__ __forceinline__ float hrs_dev_ss_at(const int i) {
    return 0.36f + 0.04967742f*(float)i;
}

#define HRS_SS_SPARSE_COUNT 16
static __device__ __forceinline__ float hrs_ss_at_sp(const int i) {
    return 0.36f + 0.08266667f*(float)i;
}


#define HRS_LEVELS(bits) (1 << (bits))
#define HRS_ANC_N 6
#define HRS_ANC_F0 0.80f
#define HRS_ANC_F1 0.90f
#define HRS_ANC_F2 1.00f
#define HRS_ANC_F3 1.10f
#define HRS_ANC_F4 1.25f
#define HRS_ANC_F5 1.45f

// per-tier output-gain calibration (see ggml-herrscher.h)
#define HRS_GAIN_ori 1.0064f
#define HRS_GAIN_ver 1.0096f
#define HRS_GAIN_rat 1.0000f
#define HRS_GAIN_ina 1.0328f
#define HRS_GAIN_vem 1.0811f
#define HRS_GAIN_fin 1.1229f
#define HRS_GAIN_bll 1.0030f
#define HRS_GAIN_kia 1.0043f
#define HRS_GAIN_hrs_ori HRS_GAIN_ori
#define HRS_GAIN_hrs_ver HRS_GAIN_ver
#define HRS_GAIN_hrs_rat HRS_GAIN_rat
#define HRS_GAIN_hrs_ina HRS_GAIN_ina
#define HRS_GAIN_hrs_vem HRS_GAIN_vem
#define HRS_GAIN_hrs_fin HRS_GAIN_fin
#define HRS_GAIN_hrs_bll HRS_GAIN_bll
#define HRS_GAIN_hrs_kia HRS_GAIN_kia

// fp16 handled as raw uint16_t bits on the device (ggml_fp16_t is uint16_t, NOT __half)
static __device__ __forceinline__ uint16_t hrs_f32_to_f16_bits(float f) {
    return __half_as_ushort(__float2half(f));
}
static __device__ __forceinline__ float hrs_f16_bits_to_f32(uint16_t b) {
    return __half2float(__ushort_as_half(b));
}

static __device__ __forceinline__ int hrs_dev_unpack_idx(const uint8_t * qs, const int bits, const int j) {
    const int bit   = bits*j;
    const int byte  = bit >> 3;
    const int shift = bit & 7;
    const int mask  = (1 << bits) - 1;
    int v = qs[byte] >> shift;
    if (shift + bits > 8) {
        v |= qs[byte + 1] << (8 - shift);
    }
    return v & mask;
}

static __device__ __forceinline__ void hrs_dev_pack_idx(uint8_t * qs, const int bits, const int j, const int idx) {
    const int bit   = bits*j;
    const int byte  = bit >> 3;
    const int shift = bit & 7;
    qs[byte] |= (uint8_t)((idx << shift) & 0xFF);
    if (shift + bits > 8) {
        qs[byte + 1] |= (uint8_t)(idx >> (8 - shift));
    }
}

static __device__ __forceinline__ int hrs_dev_nearest(const float * cb, const int L, const float t) {
    int lo = 0, hi = L - 1;
    if (t <= cb[0])     return 0;
    if (t >= cb[L - 1]) return L - 1;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (cb[mid] <= t) lo = mid; else hi = mid;
    }
    return fabsf(t - cb[lo]) <= fabsf(cb[hi] - t) ? lo : hi;
}

static __device__ const float hrs_cb_dev_1bit[2] = { -0.141675f, 0.141684f };

static __device__ const float hrs_cb_dev_2bit[4] = { -0.262337f, -0.079511f, 0.078752f, 0.261367f };

static __device__ const float hrs_cb_dev_3bit[8] = { -0.359978f, -0.228762f, -0.130094f, -0.042101f, 0.042657f, 0.131210f, 0.231317f, 0.366466f };

static __device__ const float hrs_cb_dev_4bit[16] = { -0.427665f, -0.322754f, -0.249091f, -0.189961f, -0.140000f, -0.096434f, -0.056544f, -0.018556f, 0.018644f, 0.056903f, 0.097787f, 0.142931f, 0.194561f, 0.255191f, 0.332310f, 0.441322f };

static __device__ const float hrs_cb_dev_5bit[32] = { -0.476360f, -0.384500f, -0.320040f, -0.270621f, -0.231259f, -0.198090f, -0.169990f, -0.145549f, -0.123371f, -0.103655f, -0.085590f, -0.068794f, -0.053094f, -0.037664f, -0.022702f, -0.007585f, 0.007329f, 0.022219f, 0.037532f, 0.053119f, 0.069491f, 0.086592f, 0.104563f, 0.123792f, 0.145384f, 0.170028f, 0.198328f, 0.232034f, 0.272077f, 0.322312f, 0.387065f, 0.488167f };

static __device__ const float hrs_cb_dev_6bit[64] = { -0.510262f, -0.424223f, -0.370478f, -0.328031f, -0.295877f, -0.268140f, -0.245634f, -0.226354f, -0.209322f, -0.194398f, -0.181688f, -0.169796f, -0.158746f, -0.148503f, -0.138594f, -0.128920f, -0.119671f, -0.110860f, -0.102211f, -0.093555f, -0.085116f, -0.076983f, -0.069118f, -0.061590f, -0.053969f, -0.046136f, -0.038594f, -0.031320f, -0.024215f, -0.017015f, -0.010143f, -0.003141f, 0.003947f, 0.011089f, 0.018502f, 0.025687f, 0.032914f, 0.039996f, 0.047212f, 0.054640f, 0.062404f, 0.070256f, 0.078355f, 0.086511f, 0.094674f, 0.103212f, 0.111783f, 0.120435f, 0.129741f, 0.139356f, 0.149857f, 0.160430f, 0.171664f, 0.183311f, 0.196052f, 0.210600f, 0.227297f, 0.246598f, 0.269922f, 0.298099f, 0.332262f, 0.375549f, 0.434186f, 0.525409f };

static __device__ const float hrs_cb_dev_7bit[128] = { -0.548305f, -0.469283f, -0.417735f, -0.380377f, -0.350500f, -0.326816f, -0.307944f, -0.291853f, -0.278457f, -0.266813f, -0.256176f, -0.246749f, -0.237869f, -0.229433f, -0.221636f, -0.214258f, -0.207248f, -0.200569f, -0.194046f, -0.187846f, -0.181965f, -0.176279f, -0.170835f, -0.165551f, -0.160452f, -0.155274f, -0.150208f, -0.145215f, -0.140404f, -0.135724f, -0.131039f, -0.126405f, -0.121719f, -0.117266f, -0.112850f, -0.108386f, -0.104082f, -0.099827f, -0.095731f, -0.091639f, -0.087623f, -0.083624f, -0.079533f, -0.075582f, -0.071603f, -0.067771f, -0.063997f, -0.060284f, -0.056538f, -0.052750f, -0.049042f, -0.045328f, -0.041857f, -0.038154f, -0.034535f, -0.031007f, -0.027395f, -0.023687f, -0.020137f, -0.016499f, -0.012858f, -0.009293f, -0.005725f, -0.002155f, 0.001326f, 0.004942f, 0.008484f, 0.012041f, 0.015752f, 0.019379f, 0.023056f, 0.026809f, 0.030571f, 0.034230f, 0.037963f, 0.041626f, 0.045382f, 0.048874f, 0.052400f, 0.056088f, 0.059935f, 0.063761f, 0.067468f, 0.071186f, 0.074955f, 0.078889f, 0.082863f, 0.086848f, 0.090903f, 0.094867f, 0.099065f, 0.103192f, 0.107432f, 0.111707f, 0.116005f, 0.120619f, 0.125209f, 0.129599f, 0.134006f, 0.138427f, 0.143185f, 0.148153f, 0.153255f, 0.158553f, 0.163909f, 0.169461f, 0.175129f, 0.180767f, 0.186553f, 0.192348f, 0.198532f, 0.205088f, 0.211457f, 0.218272f, 0.225846f, 0.233979f, 0.242847f, 0.252761f, 0.263552f, 0.275358f, 0.289547f, 0.306257f, 0.326507f, 0.351044f, 0.380312f, 0.419646f, 0.470722f, 0.553824f };

static __device__ const float hrs_cb_dev_8bit[256] = { -0.583028f, -0.506543f, -0.458956f, -0.423807f, -0.396395f, -0.375260f, -0.357897f, -0.344202f, -0.332725f, -0.322928f, -0.314173f, -0.306209f, -0.298941f, -0.291797f, -0.285577f, -0.279629f, -0.273956f, -0.268519f, -0.263129f, -0.258135f, -0.253546f, -0.248932f, -0.244419f, -0.239824f, -0.235529f, -0.231386f, -0.227643f, -0.223884f, -0.220244f, -0.216593f, -0.213028f, -0.209508f, -0.206058f, -0.202584f, -0.199341f, -0.196166f, -0.193135f, -0.190149f, -0.187162f, -0.184373f, -0.181674f, -0.178930f, -0.176135f, -0.173389f, -0.170700f, -0.168081f, -0.165534f, -0.162979f, -0.160359f, -0.157654f, -0.155149f, -0.152549f, -0.150000f, -0.147540f, -0.145137f, -0.142778f, -0.140483f, -0.138213f, -0.135798f, -0.133463f, -0.131223f, -0.128873f, -0.126610f, -0.124356f, -0.121994f, -0.119674f, -0.117497f, -0.115328f, -0.113216f, -0.111008f, -0.108732f, -0.106620f, -0.104524f, -0.102411f, -0.100288f, -0.098184f, -0.096161f, -0.094009f, -0.091820f, -0.089639f, -0.087605f, -0.085524f, -0.083523f, -0.081534f, -0.079515f, -0.077561f, -0.075653f, -0.073775f, -0.071817f, -0.069871f, -0.068001f, -0.066136f, -0.064291f, -0.062534f, -0.060717f, -0.058905f, -0.057041f, -0.055135f, -0.053282f, -0.051387f, -0.049545f, -0.047767f, -0.045981f, -0.044204f, -0.042475f, -0.040663f, -0.038788f, -0.036975f, -0.035171f, -0.033354f, -0.031614f, -0.029799f, -0.028111f, -0.026365f, -0.024516f, -0.022783f, -0.020956f, -0.019043f, -0.017243f, -0.015387f, -0.013546f, -0.011728f, -0.009998f, -0.008251f, -0.006466f, -0.004719f, -0.002897f, -0.001134f, 0.000712f, 0.002455f, 0.004233f, 0.005992f, 0.007788f, 0.009596f, 0.011301f, 0.013081f, 0.014901f, 0.016671f, 0.018461f, 0.020312f, 0.022190f, 0.024076f, 0.025909f, 0.027735f, 0.029639f, 0.031453f, 0.033226f, 0.034989f, 0.036842f, 0.038682f, 0.040405f, 0.042086f, 0.043878f, 0.045747f, 0.047498f, 0.049341f, 0.051166f, 0.053038f, 0.054926f, 0.056698f, 0.058458f, 0.060217f, 0.062060f, 0.064004f, 0.065917f, 0.067827f, 0.069764f, 0.071747f, 0.073716f, 0.075679f, 0.077729f, 0.079654f, 0.081512f, 0.083453f, 0.085409f, 0.087297f, 0.089191f, 0.091145f, 0.093091f, 0.095123f, 0.097217f, 0.099426f, 0.101448f, 0.103526f, 0.105743f, 0.107910f, 0.110000f, 0.112098f, 0.114237f, 0.116195f, 0.118403f, 0.120562f, 0.122708f, 0.124945f, 0.127087f, 0.129445f, 0.131780f, 0.134058f, 0.136342f, 0.138624f, 0.140923f, 0.143281f, 0.145814f, 0.148272f, 0.150783f, 0.153354f, 0.156003f, 0.158649f, 0.161261f, 0.164003f, 0.166661f, 0.169319f, 0.171883f, 0.174540f, 0.177233f, 0.179958f, 0.182711f, 0.185466f, 0.188329f, 0.191367f, 0.194339f, 0.197637f, 0.201064f, 0.204504f, 0.207702f, 0.211021f, 0.214595f, 0.218154f, 0.221969f, 0.225814f, 0.229646f, 0.233392f, 0.237474f, 0.241712f, 0.246366f, 0.251053f, 0.255899f, 0.260873f, 0.265884f, 0.271036f, 0.276677f, 0.282725f, 0.289264f, 0.296149f, 0.303365f, 0.311510f, 0.321005f, 0.331353f, 0.343557f, 0.358198f, 0.375493f, 0.397230f, 0.424727f, 0.458973f, 0.505581f, 0.581418f };


static __device__ __forceinline__ const float * hrs_dev_cb(const int bits) {
    switch (bits) {
        case 1: return hrs_cb_dev_1bit;
        case 2: return hrs_cb_dev_2bit;
        case 3: return hrs_cb_dev_3bit;
        case 4: return hrs_cb_dev_4bit;
        case 5: return hrs_cb_dev_5bit;
        case 6: return hrs_cb_dev_6bit;
        case 7: return hrs_cb_dev_7bit;
        default: return hrs_cb_dev_8bit;
    }
}

// device dequant: one 32-value block
static __device__ __forceinline__ void hrs_dev_dequant_block(const uint8_t * qs, float d, float ov, int oi, int bits, float * y) {
    const float * cb = hrs_dev_cb(bits);
    for (int j = 0; j < QK_HRS; ++j) {
        y[j] = d*cb[hrs_dev_unpack_idx(qs, bits, j)];
    }
    if (oi >= 0) {
        y[oi] = ov;
    }
}


static __device__ __forceinline__ void hrs_dev_quantize_block(const float * x, uint8_t * qs, ggml_fp16_t * d_out, int bits, float gain) {
    const int L = 1 << bits;
    const float * cb = hrs_dev_cb(bits);
    const int qbytes = QK_HRS*bits/8;

    float norm_sq = 0.0f;
    for (int j = 0; j < QK_HRS; ++j) {
        norm_sq += x[j]*x[j];
    }
    const float norm = sqrtf(norm_sq);
    memset(qs, 0, qbytes);
    if (!(norm > 1e-10f)) {
        *d_out = hrs_f32_to_f16_bits(0.0f);
        return;
    }
    const float inv = 1.0f/norm;

    // pass 1: scale search with scalar accumulators only (no local arrays)
    float best_cos = -2.0f;
    float best_dot = 0.0f;
    float best_rsq = 1.0f;
    float best_s   = 1.0f;
    for (int c = 0; c < HRS_SS_COUNT; ++c) {
        const float s  = hrs_dev_ss_at(c);
        const float is = 1.0f/s;
        float dot = 0.0f, r_sq = 0.0f;
        for (int j = 0; j < QK_HRS; ++j) {
            const float r = cb[hrs_dev_nearest(cb, L, x[j]*inv*is)];
            dot  += r*x[j]*inv;
            r_sq += r*r;
        }
        const float cos = dot / sqrtf(r_sq > 1e-20f ? r_sq : 1e-20f);
        if (cos > best_cos) {
            best_cos = cos;
            best_dot = dot;
            best_rsq = r_sq;
            best_s   = s;
        }
    }

    // pass 2: repack with the winning scale directly into the output (bit-identical)
    {
        const float is = 1.0f/best_s;
        for (int j = 0; j < QK_HRS; ++j) {
            hrs_dev_pack_idx(qs, bits, j, hrs_dev_nearest(cb, L, x[j]*inv*is));
        }
    }
    const float alpha = best_dot / (best_rsq > 1e-20f ? best_rsq : 1e-20f);
    *d_out = hrs_f32_to_f16_bits(norm*alpha*gain);
}

// FIN v2: ternary {-c, 0, +c} (Lloyd-Max on real rotated KV, zero pinned).
// 32 digits packed 5 per byte (3^5 = 243 < 256) into qs[7] + fp16 d = 9 B block.
static __device__ const float hrs_cb_dev_fin[3] = { -0.21517419f, 0.0f, 0.21536052f };

static __device__ __forceinline__ int hrs_dev_ter_get(const uint8_t * qs, const int j) {
    const int p3 = (j % 5 == 0) ? 1 : (j % 5 == 1) ? 3 : (j % 5 == 2) ? 9 : (j % 5 == 3) ? 27 : 81;
    return (qs[j/5] / p3) % 3;
}

static __device__ __forceinline__ void hrs_dev_quantize_block_fin(const float * x, block_hrs_fin * y) {
    const float * cb = hrs_cb_dev_fin;

    float norm_sq = 0.0f;
    for (int j = 0; j < QK_HRS; ++j) {
        norm_sq += x[j]*x[j];
    }
    const float norm = sqrtf(norm_sq);
    memset(y->qs, 0, 7);
    if (!(norm > 1e-10f)) {
        { const uint16_t h = hrs_f32_to_f16_bits(0.0f); memcpy(y->d, &h, 2); }
        return;
    }
    const float inv = 1.0f/norm;

    float best_cos = -2.0f;
    float best_dot = 0.0f;
    float best_rsq = 1.0f;
    float best_s   = 1.0f;

    for (int c = 0; c < HRS_SS_SPARSE_COUNT; ++c) {
        const float s  = hrs_ss_at_sp(c);
        const float is = 1.0f/s;
        float dot = 0.0f, r_sq = 0.0f;
        for (int j = 0; j < QK_HRS; ++j) {
            const float t = x[j]*inv*is;
            const float r = cb[(t < -0.10758710f) ? 0 : (t > 0.10768026f ? 2 : 1)];
            dot  += r*x[j]*inv;
            r_sq += r*r;
        }
        const float cos = dot / sqrtf(r_sq > 1e-20f ? r_sq : 1e-20f);
        if (cos > best_cos) {
            best_cos = cos;
            best_dot = dot;
            best_rsq = r_sq;
            best_s   = s;
        }
    }

    {
        const float is = 1.0f/best_s;
        for (int j = 0; j < QK_HRS; ++j) {
            const float t = x[j]*inv*is;
            const int dig = (t < -0.10758710f) ? 0 : (t > 0.10768026f ? 2 : 1);
            const int p3 = (j % 5 == 0) ? 1 : (j % 5 == 1) ? 3 : (j % 5 == 2) ? 9 : (j % 5 == 3) ? 27 : 81;
            y->qs[j/5] += (uint8_t)(dig * p3);
        }
    }
    const float alpha = best_dot / (best_rsq > 1e-20f ? best_rsq : 1e-20f);
    { const uint16_t h = hrs_f32_to_f16_bits(norm*alpha*HRS_GAIN_fin); memcpy(y->d, &h, 2); }
}

// ---- set_rows entry points: quantize an f32 row-block into the packed types ----

#define HRS_DEFINE_DEV_QUANTIZE(NAME, BITS, BLOCK)                              \
    static __device__ void quantize_f32_##NAME##_block(                          \
            const float * __restrict__ x, block_##BLOCK * __restrict__ y) {     \
        ggml_fp16_t d;                                                          \
        hrs_dev_quantize_block(x, y->qs, &d, BITS, HRS_GAIN_##NAME);            \
        y->d = __ushort_as_half(d);                                             \
    }

HRS_DEFINE_DEV_QUANTIZE(hrs_ori, 6, hrs_ori)
HRS_DEFINE_DEV_QUANTIZE(hrs_ver, 5, hrs_ver)
// rat/ina/vem v2: per-block anchored candidates (see ggml-herrscher.h)
#define HRS_DEFINE_DEV_QUANTIZE_ANCHORED(NAME, BITS, BLOCK)                              \
    static __device__ void quantize_f32_##NAME##_block(                                  \
            const float * __restrict__ x, block_##BLOCK * __restrict__ y) {              \
        const int bits = BITS;                                                           \
        const int L    = HRS_LEVELS(bits);                                               \
        const float * cb = hrs_dev_cb(bits);                                             \
        const int qbytes = QK_HRS*bits/8;                                                \
        const float cbmax = cb[L-1] < -cb[0] ? -cb[0] : cb[L-1];                         \
        float amax = 0.0f;                                                               \
        float norm_sq = 0.0f;                                                            \
        for (int j = 0; j < QK_HRS; ++j) {                                               \
            const float a = fabsf(x[j]);                                                 \
            amax = amax > a ? amax : a;                                                  \
            norm_sq += x[j]*x[j];                                                        \
        }                                                                                \
        const float norm = sqrtf(norm_sq);                                               \
        memset(y, 0, sizeof(*y));                                                        \
        if (!(norm > 1e-10f)) {                                                          \
            y->d = __ushort_as_half(hrs_f32_to_f16_bits(0.0f));                          \
            return;                                                                      \
        }                                                                                \
        const float inv = 1.0f/norm;                                                     \
        const float s0 = cbmax*norm / amax;                \
        float best_cos = -2.0f;                                                          \
        float best_dot = 0.0f;                                                           \
        float best_rsq = 1.0f;                                                           \
        float best_s   = s0;                                                             \
        for (int c = 0; c < HRS_ANC_N; ++c) {                                            \
            const float s  = s0*(c == 0 ? HRS_ANC_F0 : c == 1 ? HRS_ANC_F1 :             \
                              c == 2 ? HRS_ANC_F2 : c == 3 ? HRS_ANC_F3 :               \
                              c == 4 ? HRS_ANC_F4 : HRS_ANC_F5);                        \
            const float is = 1.0f/s;                                                     \
            float dot = 0.0f, r_sq = 0.0f;                                               \
            for (int j = 0; j < QK_HRS; ++j) {                                           \
                const int k = hrs_dev_nearest(cb, L, x[j]*inv*is);                       \
                const float r = cb[k];                                                   \
                dot  += r*x[j]*inv;                                                      \
                r_sq += r*r;                                                             \
            }                                                                            \
            const float cos = dot / sqrtf(r_sq > 1e-20f ? r_sq : 1e-20f);                \
            if (cos > best_cos) {                                                        \
                best_cos = cos;                                                          \
                best_dot = dot;                                                          \
                best_rsq = r_sq;                                                         \
                best_s   = s;                                                            \
            }                                                                            \
        }                                                                                \
        {                                                                                \
            const float is = 1.0f/best_s;                                                \
            for (int j = 0; j < QK_HRS; ++j) {                                           \
                hrs_dev_pack_idx(y->qs, bits, j, hrs_dev_nearest(cb, L, x[j]*inv*is));   \
            }                                                                            \
        }                                                                                \
        const float alpha = best_dot / (best_rsq > 1e-20f ? best_rsq : 1e-20f);          \
        y->d = __ushort_as_half(hrs_f32_to_f16_bits(norm*alpha*HRS_GAIN_##NAME));        \
    }

#define HRS_DEFINE_DEV_QUANTIZE_SPARSE(NAME, BITS, BLOCK)                                \
    static __device__ void quantize_f32_##NAME##_block(                                  \
            const float * __restrict__ x, block_##BLOCK * __restrict__ y) {              \
        const int bits = BITS;                                                           \
        const int L    = HRS_LEVELS(bits);                                               \
        const float * cb = hrs_dev_cb(bits);                                             \
        const int qbytes = QK_HRS*bits/8;                                                \
        float norm_sq = 0.0f;                                                            \
        for (int j = 0; j < QK_HRS; ++j) {                                               \
            norm_sq += x[j]*x[j];                                                        \
        }                                                                                \
        const float norm = sqrtf(norm_sq);                                               \
        memset(y, 0, sizeof(*y));                                                        \
        if (!(norm > 1e-10f)) {                                                          \
            y->d = __ushort_as_half(hrs_f32_to_f16_bits(0.0f));                          \
            return;                                                                      \
        }                                                                                \
        const float inv = 1.0f/norm;                                                     \
        float best_cos = -2.0f;                                                          \
        float best_dot = 0.0f;                                                           \
        float best_rsq = 1.0f;                                                           \
        float best_s   = 1.0f;                                                           \
        for (int c = 0; c < HRS_SS_SPARSE_COUNT; ++c) {                                  \
            const float s  = hrs_ss_at_sp(c);                                            \
            const float is = 1.0f/s;                                                     \
            float dot = 0.0f, r_sq = 0.0f;                                               \
            for (int j = 0; j < QK_HRS; ++j) {                                           \
                const int k = hrs_dev_nearest(cb, L, x[j]*inv*is);                       \
                const float r = cb[k];                                                   \
                dot  += r*x[j]*inv;                                                      \
                r_sq += r*r;                                                             \
            }                                                                            \
            const float cos = dot / sqrtf(r_sq > 1e-20f ? r_sq : 1e-20f);                \
            if (cos > best_cos) {                                                        \
                best_cos = cos;                                                          \
                best_dot = dot;                                                          \
                best_rsq = r_sq;                                                         \
                best_s   = s;                                                            \
            }                                                                            \
        }                                                                                \
        {                                                                                \
            const float is = 1.0f/best_s;                                                \
            for (int j = 0; j < QK_HRS; ++j) {                                           \
                hrs_dev_pack_idx(y->qs, bits, j, hrs_dev_nearest(cb, L, x[j]*inv*is));   \
            }                                                                            \
        }                                                                                \
        const float alpha = best_dot / (best_rsq > 1e-20f ? best_rsq : 1e-20f);          \
        y->d = __ushort_as_half(hrs_f32_to_f16_bits(norm*alpha*HRS_GAIN_##NAME));        \
    }

HRS_DEFINE_DEV_QUANTIZE_SPARSE(hrs_rat, 4, hrs_rat)

HRS_DEFINE_DEV_QUANTIZE_ANCHORED(hrs_ina, 3, hrs_ina)
HRS_DEFINE_DEV_QUANTIZE(hrs_vem, 2, hrs_vem)


HRS_DEFINE_DEV_QUANTIZE_SPARSE(hrs_kia, 7, hrs_kia)
HRS_DEFINE_DEV_QUANTIZE_SPARSE(hrs_bll, 8, hrs_bll)

static __device__ void quantize_f32_hrs_fin_block(
        const float * __restrict__ x, block_hrs_fin * __restrict__ y) {
    hrs_dev_quantize_block_fin(x, y);
}
