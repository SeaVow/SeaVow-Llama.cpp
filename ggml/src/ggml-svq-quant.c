// [TAG_SEA_VOW_KV]
//
// SeaVow KV cache codecs - reference implementations.
//
// The codec core lives in ggml-svq-quant.h so that the CPU backend and the
// CUDA backend can share the exact same codebook and packing rules.

#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#include "ggml-quants.h"
#include "ggml-impl.h"
#include "ggml-svq-quant.h"

#include <assert.h>

#define SVQ_DEFINE_QUANTIZE_ROW_REF(NAME, BLOCK, QUANT_BLOCK)                  \
    void quantize_row_##NAME##_ref(const float * GGML_RESTRICT x,              \
                                   block_##BLOCK * GGML_RESTRICT y, int64_t k) { \
        assert(k % QK_SVQ == 0);                                               \
        const int64_t nb = k / QK_SVQ;                                        \
        for (int64_t i = 0; i < nb; ++i) {                                    \
            QUANT_BLOCK(x + i*QK_SVQ, &y[i]);                                 \
        }                                                                       \
    }

SVQ_DEFINE_QUANTIZE_ROW_REF(svq2_0, svq2_0, svq_quantize_block_2bit)
SVQ_DEFINE_QUANTIZE_ROW_REF(svq3_0, svq3_0, svq_quantize_block_3bit)
SVQ_DEFINE_QUANTIZE_ROW_REF(svq4_0, svq4_0, svq_quantize_block_4bit)

#define SVQ_DEFINE_DEQUANTIZE_ROW(NAME, BLOCK, DEQUANT_ELEM)                   \
    void dequantize_row_##NAME(const block_##BLOCK * GGML_RESTRICT x,         \
                               float * GGML_RESTRICT y, int64_t k) {           \
        assert(k % QK_SVQ == 0);                                              \
        const int64_t nb = k / QK_SVQ;                                       \
        for (int64_t i = 0; i < nb; ++i) {                                   \
            const float d = GGML_FP16_TO_FP32(x[i].d);                        \
            for (int j = 0; j < QK_SVQ; ++j) {                               \
                y[i*QK_SVQ + j] = d*DEQUANT_ELEM(&x[i], j);                   \
            }                                                                 \
        }                                                                     \
    }

SVQ_DEFINE_DEQUANTIZE_ROW(svq2_0, svq2_0, svq_dequant_elem_2bit)
SVQ_DEFINE_DEQUANTIZE_ROW(svq3_0, svq3_0, svq_dequant_elem_3bit)
SVQ_DEFINE_DEQUANTIZE_ROW(svq4_0, svq4_0, svq_dequant_elem_4bit)

#define SVQ_DEFINE_QUANTIZE(NAME, BLOCK)                                             \
    size_t quantize_##NAME(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, \
                           int64_t nrows, int64_t n_per_row, const float * imatrix) { \
        GGML_UNUSED(imatrix);                                                        \
        assert(n_per_row % QK_SVQ == 0);                                             \
        const size_t row_size = (n_per_row / QK_SVQ) * sizeof(block_##BLOCK);       \
        for (int64_t row = 0; row < nrows; ++row) {                                  \
            quantize_row_##NAME##_ref(src + row*n_per_row,                           \
                (block_##BLOCK *)((char *)dst + row*row_size), n_per_row);           \
        }                                                                            \
        return nrows*row_size;                                                       \
    }

SVQ_DEFINE_QUANTIZE(svq2_0, svq2_0)
SVQ_DEFINE_QUANTIZE(svq3_0, svq3_0)
SVQ_DEFINE_QUANTIZE(svq4_0, svq4_0)
