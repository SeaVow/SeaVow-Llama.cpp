// [TAG_SEA_VOW_KV]
//
// Shared core of the SeaVow (SVQ) KV cache codecs.
//
// This header is included by
//   - ggml/src/ggml-svq-quant.c   : reference implementations exported by ggml-base
//   - ggml/src/ggml-cpu/quants.c   : CPU backend from_float / vec_dot
//   - ggml/src/ggml-cuda/...       : CUDA backend
//
// ggml-common.h has to be included before this header (with the matching
// GGML_COMMON_DECL_* macro) so that block_svq*_0 are visible.
//
// The KV cache is written after the attention rotation (llama_kv_cache +
// llama_mul_mat_hadamard), so the values that reach the quantizer are already
// Hadamard-rotated and therefore approximately Gaussian. Every block of 32
// elements is L2-normalized and each element is mapped to the nearest
// Lloyd-Max centroid of the requested bit depth. The stored fp16 scale
// compensates the norm shrinkage introduced by the quantization, so the
// reconstruction preserves the L2 norm of the original block.
//
// Block size is 32 so that the codecs divide every common head dimension
// (64, 96, 128, 256) and can be used with most models.
//
//   svq2_0: 2 bits/element + 1 fp16 scale -> 2.5 bpw
//   svq3_0: 3 bits/element + 1 fp16 scale -> 3.5 bpw
//   svq4_0: 4 bits/element + 1 fp16 scale -> 4.5 bpw
//
// The codebooks are accessed through inline functions instead of arrays:
// namespace scope arrays with internal linkage cannot be referenced from CUDA
// device code, and divergent __constant__ memory lookups would be slow.

#ifndef GGML_SVQ_QUANT_H
#define GGML_SVQ_QUANT_H

#include "ggml.h"

#include <math.h>
#include <string.h>

#if defined(__CUDACC__)
#define SVQ_HD __host__ __device__
#else
#define SVQ_HD
#endif

//
// Lloyd-Max magnitude levels for the unit-L2 normalized block distribution.
//
// The levels were obtained by running Lloyd's algorithm directly on the
// distribution of the elements of a unit-L2-normalized block of 32 iid
// standard normal samples, then symmetrized. The sign of an element is stored
// separately from its magnitude index.
//

#define SVQ_MAG_2BIT_COUNT 2
#define SVQ_MAG_3BIT_COUNT 4
#define SVQ_MAG_4BIT_COUNT 8

SVQ_HD static inline float svq_mag_2bit_at(const int i) {
    return i == 0 ? 0.079790360f : 0.263338615f;
}

// The lookups below are branch-free binary selections: a switch would be compiled into a
// jump table in CUDA device code, which is slow because the index is divergent within a warp.
SVQ_HD static inline float svq_mag_3bit_at(const int i) {
    const float lo = (i & 1) ? 0.131805839f : 0.042869422f;
    const float hi = (i & 1) ? 0.366364340f : 0.232516915f;
    return (i & 2) ? hi : lo;
}

SVQ_HD static inline float svq_mag_4bit_at(const int i) {
    const float p0 = (i & 1) ? 0.067419803f : 0.022315114f;
    const float p1 = (i & 1) ? 0.162958037f : 0.113936448f;
    const float q0 = (i & 1) ? 0.276607272f : 0.216252643f;
    const float q1 = (i & 1) ? 0.453391348f : 0.349909431f;

    const float lo = (i & 2) ? p1 : p0;
    const float hi = (i & 2) ? q1 : q0;

    return (i & 4) ? hi : lo;
}

SVQ_HD static inline int svq_nearest_mag_2bit(const float a) {
    return a <= 0.5f*(svq_mag_2bit_at(0) + svq_mag_2bit_at(1)) ? 0 : 1;
}

SVQ_HD static inline int svq_nearest_mag_3bit(const float a) {
    if (a <= 0.5f*(svq_mag_3bit_at(0) + svq_mag_3bit_at(1))) return 0;
    if (a <= 0.5f*(svq_mag_3bit_at(1) + svq_mag_3bit_at(2))) return 1;
    if (a <= 0.5f*(svq_mag_3bit_at(2) + svq_mag_3bit_at(3))) return 2;
    return 3;
}

SVQ_HD static inline int svq_nearest_mag_4bit(const float a) {
    if (a <= 0.5f*(svq_mag_4bit_at(0) + svq_mag_4bit_at(1))) return 0;
    if (a <= 0.5f*(svq_mag_4bit_at(1) + svq_mag_4bit_at(2))) return 1;
    if (a <= 0.5f*(svq_mag_4bit_at(2) + svq_mag_4bit_at(3))) return 2;
    if (a <= 0.5f*(svq_mag_4bit_at(3) + svq_mag_4bit_at(4))) return 3;
    if (a <= 0.5f*(svq_mag_4bit_at(4) + svq_mag_4bit_at(5))) return 4;
    if (a <= 0.5f*(svq_mag_4bit_at(5) + svq_mag_4bit_at(6))) return 5;
    if (a <= 0.5f*(svq_mag_4bit_at(6) + svq_mag_4bit_at(7))) return 6;
    return 7;
}

//
// bit packing
//
// svq2_0: 2 bits per element, [sign | magnitude index]
// svq3_0: 2 bits magnitude index in qs, 1 bit sign in qh
// svq4_0: 4 bits per element, [sign | magnitude index]
//

#define SVQ_PACK_2(yb, j, m, neg) \
    (yb)->qs[(j)/4] |= (uint8_t)(((neg) ? 0u : 2u) + (uint8_t)(m)) << (2*((j) % 4))

#define SVQ_PACK_3(yb, j, m, neg) \
    do { \
        (yb)->qs[(j)/4] |= (uint8_t)(m) << (2*((j) % 4)); \
        (yb)->qh[(j)/8] |= (uint8_t)((neg) ? 0u : 1u) << ((j) % 8); \
    } while (0)

#define SVQ_PACK_4(yb, j, m, neg) \
    (yb)->qs[(j)/2] |= (uint8_t)(((neg) ? 0u : 8u) + (uint8_t)(m)) << (4*((j) % 2))

#define SVQ_CLEAR_2(yb) memset((yb)->qs, 0, sizeof((yb)->qs))
#define SVQ_CLEAR_3(yb) do { memset((yb)->qs, 0, sizeof((yb)->qs)); memset((yb)->qh, 0, sizeof((yb)->qh)); } while (0)
#define SVQ_CLEAR_4(yb) memset((yb)->qs, 0, sizeof((yb)->qs))

//
// element access
//

SVQ_HD static inline float svq_dequant_elem_2bit(const block_svq2_0 * b, const int j) {
    const uint8_t code = (uint8_t)((b->qs[j/4] >> (2*(j % 4))) & 3u);
    const float   mag  = svq_mag_2bit_at(code & 1u);
    return (code & 2u) ? mag : -mag;
}

SVQ_HD static inline float svq_dequant_elem_3bit(const block_svq3_0 * b, const int j) {
    const uint8_t midx = (uint8_t)((b->qs[j/4] >> (2*(j % 4))) & 3u);
    const uint8_t sign = (uint8_t)((b->qh[j/8] >> (j % 8)) & 1u);
    const float   mag  = svq_mag_3bit_at(midx);
    return sign ? mag : -mag;
}

SVQ_HD static inline float svq_dequant_elem_4bit(const block_svq4_0 * b, const int j) {
    const uint8_t code = (uint8_t)((b->qs[j/2] >> (4*(j % 2))) & 15u);
    const float   mag  = svq_mag_4bit_at(code & 7u);
    return (code & 8u) ? mag : -mag;
}

//
// block level quantization
//

#define SVQ_DEFINE_QUANTIZE_BLOCK(NAME, BLOCK, MAG_AT, NEAREST, PACK, CLEAR) \
    static inline void svq_quantize_block_##NAME(const float * x, block_##BLOCK * y) { \
        float norm_sq = 0.0f;                                    \
        for (int j = 0; j < QK_SVQ; ++j) {                       \
            norm_sq += x[j]*x[j];                                \
        }                                                        \
        const float norm = sqrtf(norm_sq);                       \
        CLEAR(y);                                                \
        if (!(norm > 1e-10f)) {                                  \
            y->d = GGML_FP32_TO_FP16(0.0f);                      \
            return;                                              \
        }                                                        \
        const float inv = 1.0f/norm;                             \
        float recon_sq = 0.0f;                                   \
        for (int j = 0; j < QK_SVQ; ++j) {                       \
            const float u = x[j]*inv;                            \
            const int   m = NEAREST(fabsf(u));                   \
            const float r = (u < 0.0f ? -1.0f : 1.0f)*MAG_AT(m); \
            recon_sq += r*r;                                     \
            PACK(y, j, m, u < 0.0f);                             \
        }                                                        \
        const float recon = sqrtf(recon_sq);                     \
        y->d = GGML_FP32_TO_FP16(recon > 1e-10f ? norm/recon : norm); \
    }

SVQ_DEFINE_QUANTIZE_BLOCK(2bit, svq2_0, svq_mag_2bit_at, svq_nearest_mag_2bit, SVQ_PACK_2, SVQ_CLEAR_2)
SVQ_DEFINE_QUANTIZE_BLOCK(3bit, svq3_0, svq_mag_3bit_at, svq_nearest_mag_3bit, SVQ_PACK_3, SVQ_CLEAR_3)
SVQ_DEFINE_QUANTIZE_BLOCK(4bit, svq4_0, svq_mag_4bit_at, svq_nearest_mag_4bit, SVQ_PACK_4, SVQ_CLEAR_4)

#endif // GGML_SVQ_QUANT_H
