// [TAG_HERRSCHER_KV]
//
// Herrscher KV cache codecs - reference implementations.
//
// The codec core lives in ggml-herrscher.h so that the CPU backend and the
// CUDA backend can share the exact same codebooks and packing rules.

#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#include "ggml-quants.h"
#include "ggml-impl.h"
#include "ggml-herrscher.h"

#include <assert.h>

#define HRS_DEFINE_QUANTIZE_ROW_REF(NAME, BLOCK, QUANT_BLOCK)                     \
    GGML_API void quantize_row_##NAME##_ref(const float * GGML_RESTRICT x,        \
                                            block_##BLOCK * GGML_RESTRICT y,      \
                                            int64_t k) {                          \
        assert(k % QK_HRS == 0);                                                  \
        const int64_t nb = k / QK_HRS;                                            \
        for (int64_t i = 0; i < nb; ++i) {                                        \
            QUANT_BLOCK(x + i*QK_HRS, &y[i]);                                     \
        }                                                                         \
    }

HRS_DEFINE_QUANTIZE_ROW_REF(hrs_ori, hrs_ori, hrs_quantize_block_ori)
HRS_DEFINE_QUANTIZE_ROW_REF(hrs_ver, hrs_ver, hrs_quantize_block_ver)
HRS_DEFINE_QUANTIZE_ROW_REF(hrs_rat, hrs_rat, hrs_quantize_block_rat)
HRS_DEFINE_QUANTIZE_ROW_REF(hrs_ina, hrs_ina, hrs_quantize_block_ina)
HRS_DEFINE_QUANTIZE_ROW_REF(hrs_vem, hrs_vem, hrs_quantize_block_vem)
HRS_DEFINE_QUANTIZE_ROW_REF(hrs_fin, hrs_fin, hrs_quantize_block_fin)
HRS_DEFINE_QUANTIZE_ROW_REF(hrs_bll, hrs_bll, hrs_quantize_block_bll)
HRS_DEFINE_QUANTIZE_ROW_REF(hrs_kia, hrs_kia, hrs_quantize_block_kia)

#define HRS_DEFINE_DEQUANTIZE_ROW(NAME, BLOCK, DEQUANT_BLOCK)                     \
    GGML_API void dequantize_row_##NAME(const block_##BLOCK * GGML_RESTRICT x,    \
                                        float * GGML_RESTRICT y, int64_t k) {     \
        assert(k % QK_HRS == 0);                                                  \
        const int64_t nb = k / QK_HRS;                                            \
        for (int64_t i = 0; i < nb; ++i) {                                        \
            DEQUANT_BLOCK(&x[i], y + i*QK_HRS);                                   \
        }                                                                         \
    }

HRS_DEFINE_DEQUANTIZE_ROW(hrs_ori, hrs_ori, hrs_dequant_block_ori)
HRS_DEFINE_DEQUANTIZE_ROW(hrs_ver, hrs_ver, hrs_dequant_block_ver)
HRS_DEFINE_DEQUANTIZE_ROW(hrs_rat, hrs_rat, hrs_dequant_block_rat)
HRS_DEFINE_DEQUANTIZE_ROW(hrs_ina, hrs_ina, hrs_dequant_block_ina)
HRS_DEFINE_DEQUANTIZE_ROW(hrs_vem, hrs_vem, hrs_dequant_block_vem)
HRS_DEFINE_DEQUANTIZE_ROW(hrs_fin, hrs_fin, hrs_dequant_block_fin)
HRS_DEFINE_DEQUANTIZE_ROW(hrs_bll, hrs_bll, hrs_dequant_block_bll)
HRS_DEFINE_DEQUANTIZE_ROW(hrs_kia, hrs_kia, hrs_dequant_block_kia)

#define HRS_DEFINE_QUANTIZE(NAME, BLOCK, QUANT_BLOCK)                             \
    GGML_API size_t quantize_##NAME(const float * GGML_RESTRICT src,              \
                                    void * GGML_RESTRICT dst, int64_t nrows,      \
                                    int64_t n_per_row, const float * imatrix) {   \
        GGML_UNUSED(imatrix);                                                     \
        if (n_per_row % QK_HRS != 0) {                                            \
            return 0;                                                             \
        }                                                                         \
        const int64_t nb = n_per_row / QK_HRS;                                    \
        block_##BLOCK * y = (block_##BLOCK *) dst;                                \
        for (int64_t r = 0; r < nrows; ++r) {                                     \
            const float * x = src + r*n_per_row;                                  \
            for (int64_t i = 0; i < nb; ++i) {                                    \
                QUANT_BLOCK(x + i*QK_HRS, &y[i]);                                 \
            }                                                                     \
            y += nb;                                                              \
        }                                                                         \
        return nrows*nb*sizeof(block_##BLOCK);                                    \
    }

HRS_DEFINE_QUANTIZE(hrs_ori, hrs_ori, hrs_quantize_block_ori)
HRS_DEFINE_QUANTIZE(hrs_ver, hrs_ver, hrs_quantize_block_ver)
HRS_DEFINE_QUANTIZE(hrs_rat, hrs_rat, hrs_quantize_block_rat)
HRS_DEFINE_QUANTIZE(hrs_ina, hrs_ina, hrs_quantize_block_ina)
HRS_DEFINE_QUANTIZE(hrs_vem, hrs_vem, hrs_quantize_block_vem)
HRS_DEFINE_QUANTIZE(hrs_fin, hrs_fin, hrs_quantize_block_fin)
HRS_DEFINE_QUANTIZE(hrs_bll, hrs_bll, hrs_quantize_block_bll)
HRS_DEFINE_QUANTIZE(hrs_kia, hrs_kia, hrs_quantize_block_kia)
