// [TAG_HERRSCHER_KV]
//
// Shared core of the Herrscher KV cache codecs.
//
// Included by
//   - ggml/src/ggml-herrscher.c  : reference implementations in ggml-base
//   - ggml/src/ggml-cpu/quants.c : CPU backend from_float / vec_dot
//   - ggml/src/ggml-cuda/...     : CUDA backend (P2)
//
// ggml-common.h has to be included before this header so that block_hrs* are visible.
//
// Like SVQ, the cache stores values in the Hadamard-rotated domain (the graph-level
// attention rotation runs before the cache write), which makes every 32-value block
// approximately Gaussian. Herrscher improves on SVQ in two ways:
//
//   1. signed Lloyd-Max codebooks fitted on real rotated KV samples (K+V pooled)
//      instead of analytic magnitude-only levels;
//   2. a per-block scale search: the quantized levels are tried at 16 scales and the
//      candidate whose reconstruction has the smallest angle to the input wins.
//      Measured on Spark-X2.6-4B: +4.0 dB SQNR at 6 bit, +1.5 dB at 4 bit.
//
// The FIN tier adds one exact fp16 outlier (the largest-|x| element of the block) so
// that a 1-bit codebook stays usable at 2.25 bpw.
//
// Tier map (bpw = block bytes * 8 / 32):
//   ori 6.5 | ver 5.5 | rat 4.5 | ina 3.5 | vem 2.5 | fin 2.25
//
// NOTE for the CUDA port (P2): the codebooks are const arrays here. Namespace-scope
// const arrays cannot be referenced from CUDA device code (SVQ lesson), so the CUDA
// port must go through the hrs_cb_at() accessors or inline tables.

#ifndef GGML_HERRSCHER_H
#define GGML_HERRSCHER_H

#include "ggml.h"
#include "ggml-impl.h"

#include <math.h>
#include <string.h>

#if defined(__CUDACC__)
#define HRS_HD __host__ __device__
#else
#define HRS_HD
#endif

#define QK_HRS 32

#define HRS_BITS_ORI 6
#define HRS_BITS_VER 5
#define HRS_BITS_RAT 4
#define HRS_BITS_INA 3
#define HRS_BITS_VEM 2
#define HRS_BITS_FIN 1
#define HRS_BITS_BLL 8
#define HRS_BITS_KIA 7

#define HRS_LEVELS(bits) (1 << (bits))

// per-tier output-gain calibration (LS alpha systematically under-scales coarse
// codebooks; measured as mean ||x_hat||/||x|| on real rotated KV, corrected to 1.0)
#define HRS_GAIN_ori 1.0064f
#define HRS_GAIN_ver 1.0096f
#define HRS_GAIN_rat 1.0000f
#define HRS_GAIN_ina 1.0328f
#define HRS_GAIN_vem 1.0811f
#define HRS_GAIN_fin 1.1229f
#define HRS_GAIN_bll 1.0030f
#define HRS_GAIN_kia 1.0043f

//
// scale-search candidates (16 values, 0.36 .. 1.60)
//

#define HRS_SS_COUNT 32

HRS_HD static inline float hrs_ss_at(const int i) {
    // 0.36 + i * (1.60 - 0.36) / 15
    return 0.36f + 0.04967742f*(float)i;
}

// 16-point sparse grid: empirically better for kia/rat/bll (the 32-point dense
// grid shifts the alpha distribution and breaks those tiers' gain calibration)
#define HRS_SS_SPARSE_COUNT 16
static inline float hrs_ss_at_sp(const int i) {
    return 0.36f + 0.08266667f*(float)i;
}

//
// signed Lloyd-Max codebooks fitted on real rotated KV samples
// (Spark-X2.6-4B, all layers, K+V pooled, unit-L2 32-blocks; 2026-12-05)
//

#define HRS_CB_1BIT_COUNT 2
#define HRS_CB_2BIT_COUNT 4
#define HRS_CB_3BIT_COUNT 8
#define HRS_CB_4BIT_COUNT 16
#define HRS_CB_5BIT_COUNT 32
#define HRS_CB_6BIT_COUNT 64

HRS_HD static inline float hrs_cb_1bit_at(const int i) {
    return i == 0 ? -0.14167548f : 0.14168434f;
}

HRS_HD static inline float hrs_cb_2bit_at(const int i) {
    static const float cb[4] = {
        -0.26233745f, -0.07951067f, 0.07875173f, 0.26136731f,
    };
    return cb[i];
}

HRS_HD static inline float hrs_cb_3bit_at(const int i) {
    static const float cb[8] = {
        -0.35997763f, -0.22876179f, -0.13009418f, -0.04210087f,
         0.04265696f,  0.13120962f,  0.23131705f,  0.36646551f,
    };
    return cb[i];
}

HRS_HD static inline float hrs_cb_4bit_at(const int i) {
    static const float cb[16] = {
        -0.42766479f, -0.32275432f, -0.24909149f, -0.18996081f,
        -0.14000014f, -0.09643434f, -0.05654441f, -0.01855563f,
         0.01864389f,  0.05690252f,  0.09778679f,  0.14293101f,
         0.19456137f,  0.25519118f,  0.33230987f,  0.44132211f,
    };
    return cb[i];
}

HRS_HD static inline float hrs_cb_5bit_at(const int i) {
    static const float cb[32] = {
        -0.47636007f, -0.38449983f, -0.32003957f, -0.27062109f,
        -0.23125905f, -0.19808962f, -0.16999025f, -0.14554924f,
        -0.12337097f, -0.10365534f, -0.08559035f, -0.06879370f,
        -0.05309408f, -0.03766367f, -0.02270221f, -0.00758455f,
         0.00732933f,  0.02221945f,  0.03753195f,  0.05311856f,
         0.06949129f,  0.08659155f,  0.10456349f,  0.12379227f,
         0.14538414f,  0.17002850f,  0.19832773f,  0.23203417f,
         0.27207721f,  0.32231188f,  0.38706483f,  0.48816689f,
    };
    return cb[i];
}

HRS_HD static inline float hrs_cb_6bit_at(const int i) {
    static const float cb[64] = {
        -0.51026243f, -0.42422286f, -0.37047754f, -0.32803135f,
        -0.29587731f, -0.26813979f, -0.24563350f, -0.22635387f,
        -0.20932225f, -0.19439840f, -0.18168764f, -0.16979637f,
        -0.15874633f, -0.14850319f, -0.13859446f, -0.12892042f,
        -0.11967065f, -0.11086045f, -0.10221105f, -0.09355460f,
        -0.08511554f, -0.07698283f, -0.06911773f, -0.06158959f,
        -0.05396897f, -0.04613645f, -0.03859374f, -0.03131960f,
        -0.02421454f, -0.01701525f, -0.01014265f, -0.00314069f,
         0.00394722f,  0.01108853f,  0.01850204f,  0.02568743f,
         0.03291377f,  0.03999591f,  0.04721162f,  0.05464031f,
         0.06240412f,  0.07025632f,  0.07835513f,  0.08651089f,
         0.09467352f,  0.10321156f,  0.11178254f,  0.12043550f,
         0.12974134f,  0.13935584f,  0.14985749f,  0.16042951f,
         0.17166355f,  0.18331123f,  0.19605156f,  0.21059968f,
         0.22729677f,  0.24659815f,  0.26992169f,  0.29809857f,
         0.33226218f,  0.37554891f,  0.43418629f,  0.52540932f,
    };
    return cb[i];
}

HRS_HD static inline const float * hrs_cb(const int bits) {
    switch (bits) {
        case 7: {
            static const float cb[128] = {
        -0.548305f, -0.469283f, -0.417735f, -0.380377f,
        -0.350500f, -0.326816f, -0.307944f, -0.291853f,
        -0.278457f, -0.266813f, -0.256176f, -0.246749f,
        -0.237869f, -0.229433f, -0.221636f, -0.214258f,
        -0.207248f, -0.200569f, -0.194046f, -0.187846f,
        -0.181965f, -0.176279f, -0.170835f, -0.165551f,
        -0.160452f, -0.155274f, -0.150208f, -0.145215f,
        -0.140404f, -0.135724f, -0.131039f, -0.126405f,
        -0.121719f, -0.117266f, -0.112850f, -0.108386f,
        -0.104082f, -0.099827f, -0.095731f, -0.091639f,
        -0.087623f, -0.083624f, -0.079533f, -0.075582f,
        -0.071603f, -0.067771f, -0.063997f, -0.060284f,
        -0.056538f, -0.052750f, -0.049042f, -0.045328f,
        -0.041857f, -0.038154f, -0.034535f, -0.031007f,
        -0.027395f, -0.023687f, -0.020137f, -0.016499f,
        -0.012858f, -0.009293f, -0.005725f, -0.002155f,
        0.001326f, 0.004942f, 0.008484f, 0.012041f,
        0.015752f, 0.019379f, 0.023056f, 0.026809f,
        0.030571f, 0.034230f, 0.037963f, 0.041626f,
        0.045382f, 0.048874f, 0.052400f, 0.056088f,
        0.059935f, 0.063761f, 0.067468f, 0.071186f,
        0.074955f, 0.078889f, 0.082863f, 0.086848f,
        0.090903f, 0.094867f, 0.099065f, 0.103192f,
        0.107432f, 0.111707f, 0.116005f, 0.120619f,
        0.125209f, 0.129599f, 0.134006f, 0.138427f,
        0.143185f, 0.148153f, 0.153255f, 0.158553f,
        0.163909f, 0.169461f, 0.175129f, 0.180767f,
        0.186553f, 0.192348f, 0.198532f, 0.205088f,
        0.211457f, 0.218272f, 0.225846f, 0.233979f,
        0.242847f, 0.252761f, 0.263552f, 0.275358f,
        0.289547f, 0.306257f, 0.326507f, 0.351044f,
        0.380312f, 0.419646f, 0.470722f, 0.553824f
            };
            return cb;
        }
        case 8: {
            static const float cb[256] = {
        -0.583028f, -0.506543f, -0.458956f, -0.423807f,
        -0.396395f, -0.375260f, -0.357897f, -0.344202f,
        -0.332725f, -0.322928f, -0.314173f, -0.306209f,
        -0.298941f, -0.291797f, -0.285577f, -0.279629f,
        -0.273956f, -0.268519f, -0.263129f, -0.258135f,
        -0.253546f, -0.248932f, -0.244419f, -0.239824f,
        -0.235529f, -0.231386f, -0.227643f, -0.223884f,
        -0.220244f, -0.216593f, -0.213028f, -0.209508f,
        -0.206058f, -0.202584f, -0.199341f, -0.196166f,
        -0.193135f, -0.190149f, -0.187162f, -0.184373f,
        -0.181674f, -0.178930f, -0.176135f, -0.173389f,
        -0.170700f, -0.168081f, -0.165534f, -0.162979f,
        -0.160359f, -0.157654f, -0.155149f, -0.152549f,
        -0.150000f, -0.147540f, -0.145137f, -0.142778f,
        -0.140483f, -0.138213f, -0.135798f, -0.133463f,
        -0.131223f, -0.128873f, -0.126610f, -0.124356f,
        -0.121994f, -0.119674f, -0.117497f, -0.115328f,
        -0.113216f, -0.111008f, -0.108732f, -0.106620f,
        -0.104524f, -0.102411f, -0.100288f, -0.098184f,
        -0.096161f, -0.094009f, -0.091820f, -0.089639f,
        -0.087605f, -0.085524f, -0.083523f, -0.081534f,
        -0.079515f, -0.077561f, -0.075653f, -0.073775f,
        -0.071817f, -0.069871f, -0.068001f, -0.066136f,
        -0.064291f, -0.062534f, -0.060717f, -0.058905f,
        -0.057041f, -0.055135f, -0.053282f, -0.051387f,
        -0.049545f, -0.047767f, -0.045981f, -0.044204f,
        -0.042475f, -0.040663f, -0.038788f, -0.036975f,
        -0.035171f, -0.033354f, -0.031614f, -0.029799f,
        -0.028111f, -0.026365f, -0.024516f, -0.022783f,
        -0.020956f, -0.019043f, -0.017243f, -0.015387f,
        -0.013546f, -0.011728f, -0.009998f, -0.008251f,
        -0.006466f, -0.004719f, -0.002897f, -0.001134f,
        0.000712f, 0.002455f, 0.004233f, 0.005992f,
        0.007788f, 0.009596f, 0.011301f, 0.013081f,
        0.014901f, 0.016671f, 0.018461f, 0.020312f,
        0.022190f, 0.024076f, 0.025909f, 0.027735f,
        0.029639f, 0.031453f, 0.033226f, 0.034989f,
        0.036842f, 0.038682f, 0.040405f, 0.042086f,
        0.043878f, 0.045747f, 0.047498f, 0.049341f,
        0.051166f, 0.053038f, 0.054926f, 0.056698f,
        0.058458f, 0.060217f, 0.062060f, 0.064004f,
        0.065917f, 0.067827f, 0.069764f, 0.071747f,
        0.073716f, 0.075679f, 0.077729f, 0.079654f,
        0.081512f, 0.083453f, 0.085409f, 0.087297f,
        0.089191f, 0.091145f, 0.093091f, 0.095123f,
        0.097217f, 0.099426f, 0.101448f, 0.103526f,
        0.105743f, 0.107910f, 0.110000f, 0.112098f,
        0.114237f, 0.116195f, 0.118403f, 0.120562f,
        0.122708f, 0.124945f, 0.127087f, 0.129445f,
        0.131780f, 0.134058f, 0.136342f, 0.138624f,
        0.140923f, 0.143281f, 0.145814f, 0.148272f,
        0.150783f, 0.153354f, 0.156003f, 0.158649f,
        0.161261f, 0.164003f, 0.166661f, 0.169319f,
        0.171883f, 0.174540f, 0.177233f, 0.179958f,
        0.182711f, 0.185466f, 0.188329f, 0.191367f,
        0.194339f, 0.197637f, 0.201064f, 0.204504f,
        0.207702f, 0.211021f, 0.214595f, 0.218154f,
        0.221969f, 0.225814f, 0.229646f, 0.233392f,
        0.237474f, 0.241712f, 0.246366f, 0.251053f,
        0.255899f, 0.260873f, 0.265884f, 0.271036f,
        0.276677f, 0.282725f, 0.289264f, 0.296149f,
        0.303365f, 0.311510f, 0.321005f, 0.331353f,
        0.343557f, 0.358198f, 0.375493f, 0.397230f,
        0.424727f, 0.458973f, 0.505581f, 0.581418f
            };
            return cb;
        }
        case 1: {
            static const float cb[2]  = { -0.14167548f,  0.14168434f };
            return cb;
        }
        case 2: {
            static const float cb[4]  = { -0.26233745f, -0.07951067f, 0.07875173f, 0.26136731f };
            return cb;
        }
        case 3: {
            static const float cb[8]  = { -0.35997763f, -0.22876179f, -0.13009418f, -0.04210087f,
                                           0.04265696f,  0.13120962f,  0.23131705f,  0.36646551f };
            return cb;
        }
        case 4: {
            static const float cb[16] = { -0.42766479f, -0.32275432f, -0.24909149f, -0.18996081f,
                                          -0.14000014f, -0.09643434f, -0.05654441f, -0.01855563f,
                                           0.01864389f,  0.05690252f,  0.09778679f,  0.14293101f,
                                           0.19456137f,  0.25519118f,  0.33230987f,  0.44132211f };
            return cb;
        }
        case 5: {
            static const float cb[32] = { -0.47636007f, -0.38449983f, -0.32003957f, -0.27062109f,
                                          -0.23125905f, -0.19808962f, -0.16999025f, -0.14554924f,
                                          -0.12337097f, -0.10365534f, -0.08559035f, -0.06879370f,
                                          -0.05309408f, -0.03766367f, -0.02270221f, -0.00758455f,
                                           0.00732933f,  0.02221945f,  0.03753195f,  0.05311856f,
                                           0.06949129f,  0.08659155f,  0.10456349f,  0.12379227f,
                                           0.14538414f,  0.17002850f,  0.19832773f,  0.23203417f,
                                           0.27207721f,  0.32231188f,  0.38706483f,  0.48816689f };
            return cb;
        }
        default: {
            static const float cb[64] = { -0.51026243f, -0.42422286f, -0.37047754f, -0.32803135f,
                                          -0.29587731f, -0.26813979f, -0.24563350f, -0.22635387f,
                                          -0.20932225f, -0.19439840f, -0.18168764f, -0.16979637f,
                                          -0.15874633f, -0.14850319f, -0.13859446f, -0.12892042f,
                                          -0.11967065f, -0.11086045f, -0.10221105f, -0.09355460f,
                                          -0.08511554f, -0.07698283f, -0.06911773f, -0.06158959f,
                                          -0.05396897f, -0.04613645f, -0.03859374f, -0.03131960f,
                                          -0.02421454f, -0.01701525f, -0.01014265f, -0.00314069f,
                                           0.00394722f,  0.01108853f,  0.01850204f,  0.02568743f,
                                           0.03291377f,  0.03999591f,  0.04721162f,  0.05464031f,
                                           0.06240412f,  0.07025632f,  0.07835513f,  0.08651089f,
                                           0.09467352f,  0.10321156f,  0.11178254f,  0.12043550f,
                                           0.12974134f,  0.13935584f,  0.14985749f,  0.16042951f,
                                           0.17166355f,  0.18331123f,  0.19605156f,  0.21059968f,
                                           0.22729677f,  0.24659815f,  0.26992169f,  0.29809857f,
                                           0.33226218f,  0.37554891f,  0.43418629f,  0.52540932f };
            return cb;
        }
    }
}

//
// generic sub-byte index packing: element j occupies bits [bits*j, bits*j + bits), LSB first
//

HRS_HD static inline void hrs_pack_idx(uint8_t * GGML_RESTRICT qs, const int bits, const int j, const int idx) {
    const int bit   = bits*j;
    const int byte  = bit >> 3;
    const int shift = bit & 7;
    qs[byte] |= (uint8_t)((idx << shift) & 0xFF);
    if (shift + bits > 8) {
        qs[byte + 1] |= (uint8_t)(idx >> (8 - shift));
    }
}

HRS_HD static inline int hrs_unpack_idx(const uint8_t * GGML_RESTRICT qs, const int bits, const int j) {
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

//
// nearest level via binary search (codebooks are sorted ascending)
//

HRS_HD static inline int hrs_nearest(const float * GGML_RESTRICT cb, const int L, const float t) {
    int lo = 0, hi = L - 1;
    if (t <= cb[0])     return 0;
    if (t >= cb[L - 1]) return L - 1;
    // invariant: cb[lo] <= t < cb[hi]
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if (cb[mid] <= t) lo = mid; else hi = mid;
    }
    return fabsf(t - cb[lo]) <= fabsf(cb[hi] - t) ? lo : hi;
}

//
// block quantization with per-block scale search
//
// recon = d * s * cb[idx];  d chosen so that || recon || == || x ||
// (the norm-matching "unbiased" scale - the angle error is minimized by the search)
//

#define HRS_DEFINE_QUANTIZE_BLOCK(NAME, BITS, BLOCK)                                     \
    static inline void hrs_quantize_block_##NAME(const float * GGML_RESTRICT x,          \
                                                 block_##BLOCK * GGML_RESTRICT y) {      \
        const int bits = BITS;                                                           \
        const int L    = HRS_LEVELS(bits);                                               \
        const float * cb = hrs_cb(bits);                                                 \
        const int qbytes = QK_HRS*bits/8;                                                \
                                                                                         \
        float norm_sq = 0.0f;                                                            \
        for (int j = 0; j < QK_HRS; ++j) {                                               \
            norm_sq += x[j]*x[j];                                                        \
        }                                                                                \
        const float norm = sqrtf(norm_sq);                                               \
        if (!(norm > 1e-10f)) {                                                          \
            memset(y, 0, sizeof(*y));                                                    \
            return;                                                                      \
        }                                                                                \
        const float inv = 1.0f/norm;                                                     \
                                                                                         \
        /* Scale search: the candidate scales the codebook for the ASSIGNMENT only;      \
           the final scale is folded into d as the least-squares alpha of the chosen     \
           (unscaled) levels, so the decoder stays d * cb[idx]. */                       \
        uint8_t best_qs[QK_HRS];                                                     \
        memset(best_qs, 0, qbytes);                                                      \
        float best_cos = -2.0f;                                                          \
        float best_dot = 0.0f;                                                           \
        float best_rsq = 1.0f;                                                           \
                                                                                         \
        for (int c = 0; c < HRS_SS_COUNT; ++c) {                                         \
            const float s  = hrs_ss_at(c);                                               \
            const float is = 1.0f/s;                                                     \
            float dot = 0.0f, r_sq = 0.0f;                                               \
            uint8_t tmp[QK_HRS];                                                     \
            memset(tmp, 0, qbytes);                                                      \
            for (int j = 0; j < QK_HRS; ++j) {                                           \
                const int k = hrs_nearest(cb, L, x[j]*inv*is);                           \
                const float r = cb[k];                                                   \
                dot  += r*x[j]*inv;                                                      \
                r_sq += r*r;                                                             \
                hrs_pack_idx(tmp, bits, j, k);                                           \
            }                                                                            \
            const float cos = dot / sqrtf(r_sq > 1e-20f ? r_sq : 1e-20f);                \
            if (cos > best_cos) {                                                        \
                best_cos = cos;                                                          \
                best_dot  = dot;                                                         \
                best_rsq  = r_sq;                                                        \
                memcpy(best_qs, tmp, qbytes);                                            \
            }                                                                            \
        }                                                                                \
                                                                                         \
        const float alpha = best_dot / (best_rsq > 1e-20f ? best_rsq : 1e-20f);          \
        memcpy(y->qs, best_qs, qbytes);                                                  \
        y->d = GGML_FP32_TO_FP16(norm*alpha*HRS_GAIN_##NAME);                            \
    }

HRS_DEFINE_QUANTIZE_BLOCK(ori, HRS_BITS_ORI, hrs_ori)
HRS_DEFINE_QUANTIZE_BLOCK(ver, HRS_BITS_VER, hrs_ver)
// rat/ina/vem v2: per-block ANCHORED scale candidates (s0 = cbmax/amax maps each
// block's own max onto the codebook edge, q4_0-style adaptivity on top of the
// non-uniform Lloyd-Max shape). The global 0.36..1.60 grid left typical blocks
// (amax/sigma ~ 2.3) at the grid edge and lost to q4_0 at 4-bit end-to-end.
#define HRS_ANC_N 6
#define HRS_ANC_F0 0.80f
#define HRS_ANC_F1 0.90f
#define HRS_ANC_F2 1.00f
#define HRS_ANC_F3 1.10f
#define HRS_ANC_F4 1.25f
#define HRS_ANC_F5 1.45f

#define HRS_DEFINE_QUANTIZE_BLOCK_SPARSE(NAME, BITS, BLOCK)                              \
    static inline void hrs_quantize_block_##NAME(const float * GGML_RESTRICT x,          \
                                                 block_##BLOCK * GGML_RESTRICT y) {      \
        const int bits = BITS;                                                           \
        const int L    = HRS_LEVELS(bits);                                               \
        const float * cb = hrs_cb(bits);                                                 \
        const int qbytes = QK_HRS*bits/8;                                                \
        float norm_sq = 0.0f;                                                            \
        for (int j = 0; j < QK_HRS; ++j) {                                               \
            norm_sq += x[j]*x[j];                                                        \
        }                                                                                \
        const float norm = sqrtf(norm_sq);                                               \
        memset(y, 0, sizeof(*y));                                                        \
        if (!(norm > 1e-10f)) {                                                          \
            return;                                                                      \
        }                                                                                \
        const float inv = 1.0f/norm;                                                     \
        uint8_t best_qs[QK_HRS];                                                         \
        memset(best_qs, 0, qbytes);                                                      \
        float best_cos = -2.0f;                                                          \
        float best_dot = 0.0f;                                                           \
        float best_rsq = 1.0f;                                                           \
        float best_s   = 1.0f;                                                           \
        for (int c = 0; c < HRS_SS_SPARSE_COUNT; ++c) {                                  \
            const float s  = hrs_ss_at_sp(c);                                           \
            const float is = 1.0f/s;                                                     \
            float dot = 0.0f, r_sq = 0.0f;                                               \
            uint8_t tmp[QK_HRS];                                                         \
            memset(tmp, 0, qbytes);                                                      \
            for (int j = 0; j < QK_HRS; ++j) {                                           \
                const int k = hrs_nearest(cb, L, x[j]*inv*is);                           \
                const float r = cb[k];                                                   \
                dot  += r*x[j]*inv;                                                      \
                r_sq += r*r;                                                             \
                hrs_pack_idx(tmp, bits, j, k);                                           \
            }                                                                            \
            const float cos = dot / sqrtf(r_sq > 1e-20f ? r_sq : 1e-20f);                \
            if (cos > best_cos) {                                                        \
                best_cos = cos;                                                          \
                best_dot = dot;                                                          \
                best_rsq = r_sq;                                                         \
                best_s   = s;                                                            \
                memcpy(best_qs, tmp, qbytes);                                            \
            }                                                                            \
        }                                                                                \
        const float alpha = best_dot / (best_rsq > 1e-20f ? best_rsq : 1e-20f);          \
        memcpy(y->qs, best_qs, qbytes);                                                  \
        y->d = GGML_FP32_TO_FP16(norm*alpha*HRS_GAIN_##NAME);                            \
    }

HRS_DEFINE_QUANTIZE_BLOCK_SPARSE(rat, HRS_BITS_RAT, hrs_rat)

#define HRS_DEFINE_QUANTIZE_BLOCK_ANCHORED(NAME, BITS, BLOCK)                            \
    static inline void hrs_quantize_block_##NAME(const float * GGML_RESTRICT x,          \
                                                 block_##BLOCK * GGML_RESTRICT y) {      \
        const int bits = BITS;                                                           \
        const int L    = HRS_LEVELS(bits);                                               \
        const float * cb = hrs_cb(bits);                                                 \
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
            return;                                                                      \
        }                                                                                \
        const float inv = 1.0f/norm;                                                     \
        const float s0 = cbmax*norm / amax;                                              \
        uint8_t best_qs[QK_HRS];                                                         \
        memset(best_qs, 0, qbytes);                                                      \
        float best_cos = -2.0f;                                                          \
        float best_dot = 0.0f;                                                           \
        float best_rsq = 1.0f;                                                           \
        for (int c = 0; c < HRS_ANC_N; ++c) {                                            \
            const float s  = s0*(c == 0 ? HRS_ANC_F0 : c == 1 ? HRS_ANC_F1 :             \
                              c == 2 ? HRS_ANC_F2 : c == 3 ? HRS_ANC_F3 :               \
                              c == 4 ? HRS_ANC_F4 : HRS_ANC_F5);                        \
            const float is = 1.0f/s;                                                     \
            float dot = 0.0f, r_sq = 0.0f;                                               \
            uint8_t tmp[QK_HRS];                                                         \
            memset(tmp, 0, qbytes);                                                      \
            for (int j = 0; j < QK_HRS; ++j) {                                           \
                const int k = hrs_nearest(cb, L, x[j]*inv*is);                           \
                const float r = cb[k];                                                   \
                dot  += r*x[j]*inv;                                                      \
                r_sq += r*r;                                                             \
                hrs_pack_idx(tmp, bits, j, k);                                           \
            }                                                                            \
            const float cos = dot / sqrtf(r_sq > 1e-20f ? r_sq : 1e-20f);                \
            if (cos > best_cos) {                                                        \
                best_cos = cos;                                                          \
                best_dot = dot;                                                          \
                best_rsq = r_sq;                                                         \
                memcpy(best_qs, tmp, qbytes);                                            \
            }                                                                            \
        }                                                                                \
        const float alpha = best_dot / (best_rsq > 1e-20f ? best_rsq : 1e-20f);          \
        memcpy(y->qs, best_qs, qbytes);                                                  \
        y->d = GGML_FP32_TO_FP16(norm*alpha*HRS_GAIN_##NAME);                            \
    }

HRS_DEFINE_QUANTIZE_BLOCK_ANCHORED(ina, HRS_BITS_INA, hrs_ina)
HRS_DEFINE_QUANTIZE_BLOCK(vem, HRS_BITS_VEM, hrs_vem)

HRS_DEFINE_QUANTIZE_BLOCK_SPARSE(bll, HRS_BITS_BLL, hrs_bll)
HRS_DEFINE_QUANTIZE_BLOCK_SPARSE(kia, HRS_BITS_KIA, hrs_kia)

// FIN helpers: the 9-byte block is byte-aligned, so fp16 fields go through memcpy
HRS_HD static inline ggml_fp16_t hrs_get_fp16(const uint8_t * p) {
    ggml_fp16_t h;
    memcpy(&h, p, sizeof(h));
    return h;
}

HRS_HD static inline void hrs_set_fp16(uint8_t * p, const ggml_fp16_t h) {
    memcpy(p, &h, sizeof(h));
}

// FIN v2: ternary {-c, 0, +c} codebook fitted on real rotated KV (Lloyd-Max, zero
// pinned). 32 digits packed 5 per byte (3^5 = 243 < 256) into 7 bytes + fp16 d = 9 B.
// The zero level absorbs the dense near-zero mass that made the binary tier useless.
#define HRS_FIN_CB0 (-0.21517419f)
#define HRS_FIN_CB2 (+0.21536052f)

HRS_HD static inline const float * hrs_cb_fin(void) {
    static const float cb[3] = { HRS_FIN_CB0, 0.0f, HRS_FIN_CB2 };
    return cb;
}

HRS_HD static inline void hrs_ter_set(uint8_t * qs, const int j, const int dig) {
    static const uint8_t p3[5] = { 1, 3, 9, 27, 81 };
    qs[j/5] += (uint8_t)(dig * p3[j%5]);   // buffer pre-zeroed; each digit written once
}

HRS_HD static inline int hrs_ter_get(const uint8_t * qs, const int j) {
    static const uint8_t p3[5] = { 1, 3, 9, 27, 81 };
    return (qs[j/5] / p3[j%5]) % 3;
}

static inline void hrs_quantize_block_fin(const float * GGML_RESTRICT x,
                                          block_hrs_fin * GGML_RESTRICT y) {
    const float * cb = hrs_cb_fin();

    float norm_sq = 0.0f;
    for (int j = 0; j < QK_HRS; ++j) {
        norm_sq += x[j]*x[j];
    }
    const float norm = sqrtf(norm_sq);
    memset(y, 0, sizeof(*y));
    if (!(norm > 1e-10f)) {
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
            const int k = (t < -0.10758710f) ? 0 : (t > 0.10768026f ? 2 : 1);
            const float r = cb[k];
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

    const float is = 1.0f/best_s;
    for (int j = 0; j < QK_HRS; ++j) {
        const float t = x[j]*inv*is;
        hrs_ter_set(y->qs, j, (t < -0.10758710f) ? 0 : (t > 0.10768026f ? 2 : 1));
    }
    const float alpha = best_dot / (best_rsq > 1e-20f ? best_rsq : 1e-20f);
    hrs_set_fp16(y->d, GGML_FP32_TO_FP16(norm*alpha*HRS_GAIN_fin));
}

//
// element dequantization
//

#define HRS_DEQUANT_BLOCK(NAME, BITS, BLOCK)                                            \
    HRS_HD static inline void hrs_dequant_block_##NAME(const block_##BLOCK * GGML_RESTRICT b, \
                                                       float * GGML_RESTRICT y) {          \
        const float * cb = hrs_cb(BITS);                                                   \
        const float d = GGML_FP16_TO_FP32(b->d);                                           \
        for (int j = 0; j < QK_HRS; ++j) {                                                 \
            y[j] = d*cb[hrs_unpack_idx(b->qs, BITS, j)];                                   \
        }                                                                                  \
    }

HRS_DEQUANT_BLOCK(ori, HRS_BITS_ORI, hrs_ori)
HRS_DEQUANT_BLOCK(ver, HRS_BITS_VER, hrs_ver)
HRS_DEQUANT_BLOCK(rat, HRS_BITS_RAT, hrs_rat)
HRS_DEQUANT_BLOCK(ina, HRS_BITS_INA, hrs_ina)
HRS_DEQUANT_BLOCK(vem, HRS_BITS_VEM, hrs_vem)
HRS_DEQUANT_BLOCK(bll, HRS_BITS_BLL, hrs_bll)
HRS_DEQUANT_BLOCK(kia, HRS_BITS_KIA, hrs_kia)

HRS_HD static inline void hrs_dequant_block_fin(const block_hrs_fin * GGML_RESTRICT b,
                                                float * GGML_RESTRICT y) {
    const float * cb = hrs_cb_fin();
    const float d = GGML_FP16_TO_FP32(hrs_get_fp16(b->d));
    for (int j = 0; j < QK_HRS; ++j) {
        y[j] = d*cb[hrs_ter_get(b->qs, j)];
    }
}

#endif // GGML_HERRSCHER_H
