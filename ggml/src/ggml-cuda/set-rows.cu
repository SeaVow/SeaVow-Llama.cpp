#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-fastdiv.cuh"
#include "common-reduce.cuh"
#include "set-rows.cuh"
#include "cpy-utils.cuh"
#include "hrs-cuda.cuh"
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "hrs-decode.cuh"
#endif

// Score the actual fp16 reconstruction, including scale rounding. The constant
// sum(x*x) cancels when comparing alternate code assignments for a block.
static __device__ __forceinline__ float ap_score(float dot, float energy, float norm, bool key) {
    const float d = __half2float(__float2half(key ? norm/sqrtf(energy) : dot/energy));
    return d*(2.0f*dot - d*energy);
}

// Unnormalized H32. A 32-coordinate slice of H64/H128 repeats this transform
// up to sign; for the squared gated error the signs cancel across the repeats.
static __device__ __forceinline__ float ap_h32(float x, int lane) {
    #pragma unroll
    for (int bit = 1; bit < 32; bit *= 2) {
        const float peer = ggml_cuda_shfl_xor(x, bit, 32);
        x = (lane & bit) ? peer - x : x + peer;
    }
    return x;
}

// Per-token metric M = (1-w) I + w A / mean(diag(A)). For K, A = Q^T Q
// over the 16 query heads sharing this key. For V, A = H^T diag(gate^2) H.
// Only the diagonal block acting on this warp is used; no attention matrix is stored.
struct ap_metric {
    float q[16];
    float gate, diag, isotropic, factor;

    __device__ void init(const float * aux, int col, int lane, bool key, int rotation, float weight,
                         float peak_scale, float residual) {
        const int offset = (col%4)*32;
        aux += (col/4)*16*128;
        float d = 0.0f;
        if (key) {
            #pragma unroll
            for (int h = 0; h < 16; ++h) {
                q[h] = aux[h*128 + offset + lane];
            }
            if (peak_scale > 1.0f) {
                // Freeze the worst current-query direction before the first move.
                // Reweight the entire row so diag, trace and both products agree.
                int worst = -1;
                float peak = 0.0f;
                #pragma unroll
                for (int h = 0; h < 16; ++h) {
                    const float err = fabsf(warp_reduce_sum<32>(q[h]*residual));
                    if (err > peak) {
                        worst = h;
                        peak = err;
                    }
                }
                #pragma unroll
                for (int h = 0; h < 16; ++h) {
                    if (h == worst) q[h] *= peak_scale;
                }
            }
            #pragma unroll
            for (int h = 0; h < 16; ++h) {
                d += q[h]*q[h];
            }
        } else {
            const int start = offset - offset%rotation;
            gate = 0.0f;
            for (int h = 0; h < 16; ++h) {
                for (int j = start; j < start + rotation; j += 32) {
                    const float g = 1.0f/(1.0f + expf(-aux[h*128 + j + lane]));
                    gate += g*g;
                }
            }
            d = warp_reduce_sum<32>(gate)/32.0f;
        }
        const float mean = key ? warp_reduce_sum<32>(d)/32.0f : d;
        isotropic = mean > 1e-12f ? 1.0f - weight : 1.0f;
        factor = mean > 1e-12f ? weight/mean : 0.0f;
        diag = isotropic + factor*d;
    }

    __device__ float apply(float x, int lane, bool key) const {
        float y = 0.0f;
        if (key) {
            #pragma unroll
            for (int h = 0; h < 16; ++h) {
                y += q[h]*warp_reduce_sum<32>(q[h]*x);
            }
        } else {
            y = ap_h32(gate*ap_h32(x, lane), lane)/32.0f;
        }
        return isotropic*x + factor*y;
    }
};

static __device__ __forceinline__ float ap_metric_scale(bool key, float norm, float energy, float dot, float sq) {
    return key ? norm/sqrtf(energy) : fmaxf(0.0f, dot/fmaxf(sq, 1e-12f));
}

// Start from the base encoder. A single-coordinate proposal changes c^T M c
// by 2 delta (M c)_i + delta^2 M_ii. Compare at the stored fp16 scale.
static __device__ __noinline__ float ap_refine_metric(const float * aux, int col, int lane, bool key,
        int rotation, float weight, float x, float norm, const float * cb, int levels, int & code, int guard,
        float peak_scale, float base_scale) {
    ap_metric metric;
    const float residual = peak_scale > 1.0f ? x - __half2float(__float2half(base_scale))*cb[code] : 0.0f;
    metric.init(aux, col, lane, key, rotation, weight, peak_scale, residual);
    const float mx = metric.apply(x, lane, key);
    // The current query is a proxy for future queries. Bound the cost under an
    // isotropic query distribution relative to the *initial* code, not each step.
    float limit = 0.0f;
    const int initial = code;
    for (int pass = 0; ; ++pass) {
        const float c = cb[code];
        const float energy = warp_reduce_sum<32>(c*c);
        if (key && pass == 3 && !guard) return norm/sqrtf(energy);
        float xd = 0.0f;
        if (guard) {
            const float dk = __half2float(__float2half(norm/sqrtf(energy)));
            const float err = x - dk*c;
            const float mse = warp_reduce_sum<32>(err*err);
            if (pass == 0) {
                limit = mse*(1.0f + 0.01f*(guard-1));
            } else if (mse > limit) {
                // Recheck the actual rounded reconstruction in case of cancellation in the trial score.
                code = initial;
                return norm/sqrtf(warp_reduce_sum<32>(cb[code]*cb[code]));
            }
            if (pass == 3) return dk;
            xd = warp_reduce_sum<32>(x*c);
        }
        const float mc = metric.apply(c, lane, key);
        const float dot = warp_reduce_sum<32>(c*mx);
        const float sq = warp_reduce_sum<32>(c*mc);
        const float d = __half2float(__float2half(ap_metric_scale(key, norm, energy, dot, sq)));
        if (pass == 3) return d;
        const float current = d*(2.0f*dot - d*sq);
        float score = current;
        int next = code;
        for (int dir = -1; dir <= 1; dir += 2) {
            const int trial = code + dir;
            if (trial < 0 || trial >= levels) continue;
            const float t = cb[trial];
            const float delta = t - c;
            const float dot1 = dot + delta*mx;
            const float sq1 = sq + delta*(2.0f*mc + delta*metric.diag);
            const float energy1 = energy + delta*(t+c);
            const float d1 = __half2float(__float2half(ap_metric_scale(key, norm, energy1, dot1, sq1)));
            if (guard && norm*norm + d1*(d1*energy1 - 2.0f*(xd + delta*x)) > limit) continue;
            const float value = d1*(2.0f*dot1 - d1*sq1);
            if (value > score) {
                score = value;
                next = trial;
            }
        }
        const float best = warp_reduce_max<32>(score);
        if (best <= current) return d;
        const int winner = -int(warp_reduce_max<32>(score == best ? -float(lane) : -32.0f));
        if (lane == winner) code = next;
    }
}

// Hold up to 64 AP centroids in warp registers across all scale trials. Every
// lane must participate even for saturated inputs. Compare actual distances
// (lower code wins ties), since pre-rounded midpoints can change assignments.
template<int bits>
static __device__ __forceinline__ int ap_nearest_small(float entry, float high, float t, float & value) {
    static_assert(bits >= 2 && bits <= 6, "one or two warp banks required");
    constexpr int last = (1 << bits) - 1;
    int lo = 0;
    float lower = ggml_cuda_shfl(entry, 0, 32);
    float upper = ggml_cuda_shfl(bits == 6 ? high : entry, last & 31, 32);
    #pragma unroll
    for (int step = 1 << (bits - 1); step; step >>= 1) {
        const int mid = lo + step;
        float pivot = ggml_cuda_shfl(entry, mid & 31, 32);
        if constexpr (bits == 6) {
            // Lanes can request different halves; select *after* both shuffles.
            const float other = ggml_cuda_shfl(high, mid & 31, 32);
            pivot = mid < 32 ? pivot : other;
        }
        const bool right = pivot <= t;
        lo    = right ? mid   : lo;
        lower = right ? pivot : lower;
        upper = right ? upper : pivot;
    }
    const bool take_lo = fabsf(t - lower) <= fabsf(upper - t);
    value = take_lo ? lower : upper;
    return take_lo ? lo : lo + 1;
}

// Prefill assigns one warp per block. At decode, distribute independent grid
// trials over multiple warps and refit the winning scale in the first warp.
template<int bits, int warps, typename idx_t, typename block_t>
static __global__ void ap_set_rows_ls(const float * src, const idx_t * ids, block_t * dst,
        int64_t blocks, int64_t per_row, int64_t src_stride, int64_t id_stride, int encoder,
        const float * aux, int rotation, float weight, int guard, float peak_scale, int steps, float v_norm) {
    const int64_t b = warps == 1 ? (int64_t(blockIdx.x)*blockDim.x + threadIdx.x)/32 : blockIdx.x;
    if (b >= blocks) return;
    const int lane = threadIdx.x % 32;
    const int warp = warps == 1 ? 0 : threadIdx.x/32;
    const bool key = (encoder & 1) != 0;
    const int64_t row = b / per_row;
    const int64_t col = b % per_row;
    const float x = src[row*src_stride + col*32 + lane];
    const float norm2 = warp_reduce_sum<32>(x*x);
    const float norm = sqrtf(norm2);
    const float peak = warp_reduce_max<32>(fabsf(x));
    constexpr int levels = 1 << bits;
    const float * cb = hrs_dev_cb(bits);
    [[maybe_unused]] const float entry = bits <= 6 ? cb[lane % levels] : 0.0f;
    [[maybe_unused]] const float high = bits == 6 ? cb[lane + 32] : 0.0f;
    const float edge = peak / fmaxf(-cb[0], cb[levels-1]);
    float best_score = -1.0f, scale = 0.0f, energy = 0.0f;
    int code = 0;
    // Refit the winning assignments twice. dot^2 / energy is the reduction in squared error.
    constexpr int full_grid = bits == 4 || bits == 7 ? HRS_SS_SPARSE_COUNT : HRS_SS_COUNT;
    const int grid = steps ? steps : full_grid;
    // The compact grid concentrates around the block norm. Keep all peak anchors
    // for outlier blocks, and the two data-dependent assignment/refit passes.
    const float spacing = steps ? 0.84f/(steps - 1) : 0.0f;
    int best_index = 0;
    for (int i = warp; i < grid + (warps == 1 ? 8 : 6); i += warps) {
        float d;
        if (i < grid) {
            const float s = full_grid == HRS_SS_COUNT ? hrs_dev_ss_at(i) : hrs_ss_at_sp(i);
            d = norm*(steps ? 0.58f + spacing*i : s);
        } else if (i < grid + 6) {
            // x/d hits the edge code at d = max(abs(x))/max(abs(cb)).
            d = edge*(0.8f + 0.1f*(i-grid));
        } else {
            d = scale;
        }
        const float t = x/fmaxf(d, 1e-20f);
        int candidate;
        float c;
        if constexpr (bits <= 6) {
            candidate = ap_nearest_small<bits>(entry, high, t, c);
        } else {
            candidate = hrs_dev_nearest(cb, levels, t);
            c = cb[candidate];
        }
        const float dot = warp_reduce_sum<32>(x*c);
        const float sq = warp_reduce_sum<32>(c*c);
        const float alpha = dot / sq;
        if (alpha*dot > best_score) {
            best_score = alpha*dot;
            best_index = i;
            scale = alpha;
            energy = sq;
            code = candidate;
        }
    }
    if constexpr (warps > 1) {
        struct trial { float score, scale, energy; int index; };
        __shared__ trial results[warps];
        __shared__ uint8_t codes[warps][32];
        if (!lane) results[warp] = {best_score, scale, energy, best_index};
        codes[warp][lane] = uint8_t(code);
        __syncthreads();
        if (warp) return;
        // Strict score comparison in the sequential encoder retains the
        // earliest equal-scoring trial, irrespective of its owning warp.
        int winner = 0;
        #pragma unroll
        for (int w = 1; w < warps; ++w) {
            const trial a = results[w], b0 = results[winner];
            if (a.score > b0.score || (a.score == b0.score && a.index < b0.index)) winner = w;
        }
        best_score = results[winner].score;
        scale = results[winner].scale;
        energy = results[winner].energy;
        code = codes[winner][lane];
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            float c;
            const int candidate = ap_nearest_small<bits>(entry, high, x/fmaxf(scale, 1e-20f), c);
            const float dot = warp_reduce_sum<32>(x*c);
            const float sq = warp_reduce_sum<32>(c*c);
            const float alpha = dot/sq;
            if (alpha*dot > best_score) {
                best_score = alpha*dot;
                scale = alpha;
                energy = sq;
                code = candidate;
            }
        }
    }
    if (encoder >= 3 && norm > 0.0f) {
        // Parallel proposals, one accepted coordinate per round. Recompute the
        // block statistics after a move rather than accumulating cancellation error.
        for (int pass = 0; pass < 4; ++pass) {
            const float c = cb[code];
            const float dot = warp_reduce_sum<32>(x*c);
            const float sq  = warp_reduce_sum<32>(c*c);
            const float current = ap_score(dot, sq, norm, key);
            float score = current;
            int next = code;
            #pragma unroll
            for (int delta = -1; delta <= 1; delta += 2) {
                const int trial = code + delta;
                if (trial < 0 || trial >= levels) continue;
                const float t = cb[trial];
                const float value = ap_score(dot + x*(t-c), sq + (t-c)*(t+c), norm, key);
                if (value > score) {
                    score = value;
                    next = trial;
                }
            }
            const float best = warp_reduce_max<32>(score);
            if (best <= current) break;
            const int winner = -int(warp_reduce_max<32>(score == best ? -float(lane) : -32.0f));
            if (lane == winner) code = next;
        }
        energy = warp_reduce_sum<32>(cb[code]*cb[code]);
        scale = warp_reduce_sum<32>(x*cb[code])/energy;
    }
    float d = key ? norm/sqrtf(energy) : scale;
    if (aux && norm > 0.0f) {
        d = ap_refine_metric(aux + row*4096, int(col), lane, key, rotation, weight, x, norm, cb, levels, code, guard,
                             peak_scale, d);
    }
    if (v_norm > 0.0f && norm > 0.0f) {
        // Correct attenuation without changing the V codeword or storing extra state.
        d += v_norm*(norm/sqrtf(energy) - d);
    }
    block_t * out = dst + int64_t(ids[row*id_stride])*per_row + col;
    if (lane == 0) {
        // Preserve key norm for attention logits; minimize squared error for values.
        out->d = __float2half(d);
    }
    // Each output byte has a single writer. All lanes participate in the shuffles.
    const int first = (lane*8/bits) % 32;
    unsigned packed = 0;
    #pragma unroll
    for (int i = 0; i < (bits+6)/bits + 1; ++i) {
        packed |= unsigned(ggml_cuda_shfl(code, (first+i)%32, 32)) << (bits*i);
    }
    if (lane < 4*bits) out->qs[lane] = uint8_t(packed >> ((lane*8)%bits));
}

template<int bits, typename block_t, typename idx_t>
static void launch_ap_ls(const ggml_tensor * src, const ggml_tensor * ids, ggml_tensor * dst, cudaStream_t stream) {
    const int64_t per_row = src->ne[0]/32;
    const int64_t blocks = per_row*src->ne[1];
    GGML_ASSERT(src->type == GGML_TYPE_F32 && src->ne[0]%32 == 0 && ggml_is_matrix(src));
    GGML_ASSERT(ggml_is_matrix(dst) && dst->nb[1] == per_row*sizeof(block_t));
    if (blocks == 0) return;
    const int pct = dst->op_params[1];
    const int rotation = dst->op_params[2];
    const int guard = dst->op_params[3];
    const int peak_pct = dst->op_params[4];
    const int steps = dst->op_params[5];
    const int v_norm = dst->op_params[6];
    GGML_ASSERT(!steps || (steps >= 4 && steps <= 16));
    GGML_ASSERT(!v_norm || (!(dst->op_params[0] & 1) && !pct && v_norm > 0 && v_norm <= 100));
    GGML_ASSERT(!peak_pct || ((dst->op_params[0] & 1) && pct > 0 && peak_pct > 0 && peak_pct <= 100));
    const float * aux = nullptr;
    if (pct || guard) {
        const ggml_tensor * input = dst->src[3];
        const bool key = (dst->op_params[0] & 1) != 0;
        GGML_ASSERT(!guard || (key && guard > 0 && guard <= 101));
        GGML_ASSERT(input && input->type == GGML_TYPE_F32 && ggml_is_contiguous(input));
        GGML_ASSERT(per_row == 8 && ggml_nelements(input) == src->ne[1]*4096);
        GGML_ASSERT(key ? (input->ne[0] == 128 && input->ne[1] == 32) :
                (input->ne[0] == 4096 && (rotation == 64 || rotation == 128)));
        aux = (const float *) input->data;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr (bits <= 6) {
        if (src->ne[1] == 1 && blocks <= 32) {
            ap_set_rows_ls<bits, 4><<<blocks,128,0,stream>>>((const float *)src->data, (const idx_t *)ids->data,
                    (block_t *)dst->data, blocks, per_row, src->nb[1]/sizeof(float), ids->nb[0]/sizeof(idx_t), dst->op_params[0],
                    aux, rotation, 0.01f*pct, guard, sqrtf(1.0f + 0.03f*peak_pct), steps, 0.01f*v_norm);
            return;
        }
    }
#endif
    ap_set_rows_ls<bits, 1><<<(blocks+3)/4,128,0,stream>>>((const float *)src->data, (const idx_t *)ids->data,
            (block_t *)dst->data, blocks, per_row, src->nb[1]/sizeof(float), ids->nb[0]/sizeof(idx_t), dst->op_params[0],
            aux, rotation, 0.01f*pct, guard, sqrtf(1.0f + 0.03f*peak_pct), steps, 0.01f*v_norm);
}

// Generic quantized set_rows kernel template
template <typename src_t, typename idx_t, typename block_type, int qk, void (*quantize_func)(const float *, block_type *)>
static __global__ void k_set_rows_quant(const src_t * __restrict__ src0,
                                        const idx_t * __restrict__ src1,
                                        block_type * __restrict__ dst,
                                        const int64_t ne_total,
                                        const int64_t ne10,
                                        const int64_t ne11,
                                        const int64_t ne12,
                                        const int64_t ne13,
                                        const int64_t s01,
                                        const int64_t s02,
                                        const int64_t s03,
                                        const int64_t s10,
                                        const int64_t s11,
                                        const int64_t s12,
                                        const int64_t s1,
                                        const int64_t s2,
                                        const int64_t s3,
                                        const uint3   ne00,
                                        const uint3   ne01,
                                        const uint3   ne02,
                                        const uint3   ne11_fd,
                                        const uint3   ne12_fd) {
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= ne_total) {
        return;
    }

    const int64_t i_base = i * qk;
    uint32_t      tmp    = (uint32_t) i_base;
    uint2         div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);

    const src_t * src0_row = src0 + i01*s01 + i02*s02 + i03*s03;
    block_type * dst_row_ptr = dst + (dst_row*s1 + i02*s2 + i03*s3) / sizeof(block_type);

    const src_t * src_block = src0_row + i00;
    block_type * dst_block = dst_row_ptr + i00 / qk;

    if constexpr (std::is_same_v<src_t, float>) {
        quantize_func(src_block, dst_block);
    } else {
        // the quantize functions take F32 input: widen the block first
        float src_block_f32[qk];
#pragma unroll
        for (int j = 0; j < qk; ++j) {
            src_block_f32[j] = ggml_cuda_cast<float>(src_block[j]);
        }
        quantize_func(src_block_f32, dst_block);
    }

    GGML_UNUSED(ne10);
    GGML_UNUSED(ne11);
    GGML_UNUSED(ne12);
    GGML_UNUSED(ne13);
}

// Template dispatch function for quantized set_rows
template<typename src_t, typename idx_t, typename block_type, int qk, void (*quantize_func)(const float*, block_type*)>
static void set_rows_cuda_quant(
        const src_t * src0_d, const idx_t * src1_d, block_type * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {

    GGML_ASSERT(ne00 % qk == 0);
    const int64_t ne_total = (ne00 * ne01 * ne02 * ne03) / qk;
    const int num_blocks = (ne_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    const dim3 block_size(CUDA_SET_ROWS_BLOCK_SIZE);
    const dim3 grid_size(num_blocks);

    const int64_t s01 = nb01/sizeof(src_t);
    const int64_t s02 = nb02/sizeof(src_t);
    const int64_t s03 = nb03/sizeof(src_t);
    const int64_t s10 = nb10/sizeof(idx_t);
    const int64_t s11 = nb11/sizeof(idx_t);
    const int64_t s12 = nb12/sizeof(idx_t);
    const int64_t s1  = nb1;
    const int64_t s2  = nb2;
    const int64_t s3  = nb3;

    if (ne_total > 0 && ne00 > 0 && ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0) {
        const uint3 ne00_fd = init_fastdiv_values((uint32_t) ne00);
        const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
        const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
        const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
        const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);

        k_set_rows_quant<src_t, idx_t, block_type, qk, quantize_func><<<grid_size, block_size, 0, stream>>>(
            src0_d, src1_d, dst_d, ne_total, ne10, ne11, ne12, ne13, s01, s02, s03, s10, s11, s12, s1, s2, s3, ne00_fd,
            ne01_fd, ne02_fd, ne11_fd, ne12_fd);
    }
}

template <typename src_t, typename idx_t, typename dst_t>
static __global__ void k_set_rows(const src_t * src0_ptr,
                                  const idx_t * src1_ptr,
                                  dst_t * dst_ptr,
                                  const int64_t ne_total,
                                  const int64_t ne10,
                                  const int64_t ne11,
                                  const int64_t ne12,
                                  const int64_t ne13,
                                  const int64_t s01,
                                  const int64_t s02,
                                  const int64_t s03,
                                  const int64_t s10,
                                  const int64_t s11,
                                  const int64_t s12,
                                  const int64_t s1,
                                  const int64_t s2,
                                  const int64_t s3,
                                  const uint3   ne00,
                                  const uint3   ne01,
                                  const uint3   ne02,
                                  const uint3   ne11_fd,
                                  const uint3   ne12_fd) {
    const src_t * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const idx_t * GGML_CUDA_RESTRICT src1 = src1_ptr;
    dst_t       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= ne_total) {
        return;
    }

    uint32_t tmp = (uint32_t) i;
    uint2    div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);
    ggml_cuda_pdl_lc();

    const src_t * src0_row = src0 + i01*s01 + i02*s02 + i03*s03;
    dst_t * dst_row_ptr    = dst + dst_row*s1 + i02*s2 + i03*s3;

    dst_row_ptr[i00] = ggml_cuda_cast<dst_t>(src0_row[i00]);

    GGML_UNUSED(ne10);
    GGML_UNUSED(ne11);
    GGML_UNUSED(ne12);
    GGML_UNUSED(ne13);
}

template<typename src_t, typename idx_t, typename dst_t>
static void set_rows_cuda(
        const src_t * src0_d, const idx_t * src1_d, dst_t * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {

    const int64_t ne_total = ne00 * ne01 * ne02 * ne03;
    const int num_blocks = (ne_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    const dim3 block_size(CUDA_SET_ROWS_BLOCK_SIZE);
    const dim3 grid_size(num_blocks);


    const int64_t s01 = nb01/sizeof(src_t);
    const int64_t s02 = nb02/sizeof(src_t);
    const int64_t s03 = nb03/sizeof(src_t);
    const int64_t s10 = nb10/sizeof(idx_t);
    const int64_t s11 = nb11/sizeof(idx_t);
    const int64_t s12 = nb12/sizeof(idx_t);
    const int64_t s1  = nb1/sizeof(dst_t);
    const int64_t s2  = nb2/sizeof(dst_t);
    const int64_t s3  = nb3/sizeof(dst_t);

    if (ne_total > 0 && ne00 > 0 && ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0) {
        const uint3 ne00_fd = init_fastdiv_values((uint32_t) ne00);
        const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
        const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
        const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
        const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);

        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_size, block_size, 0, stream);
        ggml_cuda_kernel_launch(k_set_rows<src_t, idx_t, dst_t>, launch_params,
            src0_d, src1_d, dst_d, ne_total, ne10, ne11, ne12, ne13, s01,
            s02, s03, s10, s11, s12, s1, s2, s3, ne00_fd, ne01_fd, ne02_fd,
            ne11_fd, ne12_fd);
    }
}

template<typename src_t, typename idx_t>
static void set_rows_cuda(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const src_t * src0_d = (const src_t *)src0->data;
    const idx_t * src1_d = (const idx_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();

    if (dst->op_params[0] != 0 && ggml_is_type_hrs(dst->type)) {
        switch (dst->type) {
            case GGML_TYPE_HRS_KIA: return launch_ap_ls<7, block_hrs_kia, idx_t>(src0, src1, dst, stream);
            case GGML_TYPE_HRS_ORI: return launch_ap_ls<6, block_hrs_ori, idx_t>(src0, src1, dst, stream);
            case GGML_TYPE_HRS_VER: return launch_ap_ls<5, block_hrs_ver, idx_t>(src0, src1, dst, stream);
            case GGML_TYPE_HRS_RAT: return launch_ap_ls<4, block_hrs_rat, idx_t>(src0, src1, dst, stream);
            case GGML_TYPE_HRS_INA: return launch_ap_ls<3, block_hrs_ina, idx_t>(src0, src1, dst, stream);
            case GGML_TYPE_HRS_VEM: return launch_ap_ls<2, block_hrs_vem, idx_t>(src0, src1, dst, stream);
            default: GGML_ABORT("unsupported AP encoder type");
        }
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // One F32 source row and one destination index. Batched writes keep the
    // higher-throughput scalar kernel. AP writes were dispatched above.
    if constexpr (std::is_same_v<src_t, float>) {
        if ((dst->type == GGML_TYPE_HRS_ORI || dst->type == GGML_TYPE_HRS_VER || dst->type == GGML_TYPE_HRS_RAT) &&
                ne01 == 1 && ne02 == 1 && ne03 == 1 && ne00 > 0 && ne00 % QK_HRS == 0 &&
                nb00 == sizeof(float) && nb1 % ggml_type_size(dst->type) == 0 && ggml_is_matrix(dst)) {
            const ggml_cuda_kernel_launch_params launch(ne00/QK_HRS, 32, 0, stream);
            if (dst->type == GGML_TYPE_HRS_ORI) {
                ggml_cuda_kernel_launch(hrs_decode_row<6, block_hrs_ori, idx_t>, launch, src0_d, src1_d,
                                        (block_hrs_ori *) dst->data, int64_t(nb1/sizeof(block_hrs_ori)));
            } else if (dst->type == GGML_TYPE_HRS_VER) {
                ggml_cuda_kernel_launch(hrs_decode_row<5, block_hrs_ver, idx_t>, launch, src0_d, src1_d,
                                        (block_hrs_ver *) dst->data, int64_t(nb1/sizeof(block_hrs_ver)));
            } else {
                ggml_cuda_kernel_launch(hrs_decode_row<4, block_hrs_rat, idx_t>, launch, src0_d, src1_d,
                                        (block_hrs_rat *) dst->data, int64_t(nb1/sizeof(block_hrs_rat)));
            }
            return;
        }
    }
#endif

    if (dst->type == GGML_TYPE_F32) {
        set_rows_cuda(
            src0_d, src1_d, (float*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_BF16) {
        set_rows_cuda(
            src0_d, src1_d, (nv_bfloat16*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_F8_E4M3) {
        set_rows_cuda(
            src0_d, src1_d, (ggml_fp8_e4m3_t *) dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q4_0) {
        set_rows_cuda_quant<src_t, idx_t, block_q4_0, QK4_0, quantize_f32_q4_0_block>(
            src0_d, src1_d, (block_q4_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q4_1) {
        set_rows_cuda_quant<src_t, idx_t, block_q4_1, QK4_1, quantize_f32_q4_1_block>(
            src0_d, src1_d, (block_q4_1*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q5_0) {
        set_rows_cuda_quant<src_t, idx_t, block_q5_0, QK5_0, quantize_f32_q5_0_block>(
            src0_d, src1_d, (block_q5_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q5_1) {
        set_rows_cuda_quant<src_t, idx_t, block_q5_1, QK5_1, quantize_f32_q5_1_block>(
            src0_d, src1_d, (block_q5_1*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q8_0) {
        set_rows_cuda_quant<src_t, idx_t, block_q8_0, QK8_0, quantize_f32_q8_0_block>(
            src0_d, src1_d, (block_q8_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_IQ4_NL) {
        set_rows_cuda_quant<src_t, idx_t, block_iq4_nl, QK4_NL, quantize_f32_iq4_nl_block>(
            src0_d, src1_d, (block_iq4_nl*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    // [TAG_SEA_VOW_KV] SeaVow KV codecs
    } else if (dst->type == GGML_TYPE_HRS_BLL) {
        set_rows_cuda_quant<src_t, idx_t, block_hrs_bll, QK_HRS, quantize_f32_hrs_bll_block>(
            src0_d, src1_d, (block_hrs_bll*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_HRS_KIA) {
        set_rows_cuda_quant<src_t, idx_t, block_hrs_kia, QK_HRS, quantize_f32_hrs_kia_block>(
            src0_d, src1_d, (block_hrs_kia*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_HRS_ORI) {
        set_rows_cuda_quant<src_t, idx_t, block_hrs_ori, QK_HRS, quantize_f32_hrs_ori_block>(
            src0_d, src1_d, (block_hrs_ori*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_HRS_VER) {
        set_rows_cuda_quant<src_t, idx_t, block_hrs_ver, QK_HRS, quantize_f32_hrs_ver_block>(
            src0_d, src1_d, (block_hrs_ver*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_HRS_RAT) {
        set_rows_cuda_quant<src_t, idx_t, block_hrs_rat, QK_HRS, quantize_f32_hrs_rat_block>(
            src0_d, src1_d, (block_hrs_rat*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_HRS_INA) {
        set_rows_cuda_quant<src_t, idx_t, block_hrs_ina, QK_HRS, quantize_f32_hrs_ina_block>(
            src0_d, src1_d, (block_hrs_ina*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_HRS_VEM) {
        set_rows_cuda_quant<src_t, idx_t, block_hrs_vem, QK_HRS, quantize_f32_hrs_vem_block>(
            src0_d, src1_d, (block_hrs_vem*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_HRS_FIN) {
        set_rows_cuda_quant<src_t, idx_t, block_hrs_fin, QK_HRS, quantize_f32_hrs_fin_block>(
            src0_d, src1_d, (block_hrs_fin*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_SVQ2_0) {
        set_rows_cuda_quant<src_t, idx_t, block_svq2_0, QK_SVQ, quantize_f32_svq2_0_block>(
            src0_d, src1_d, (block_svq2_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_SVQ3_0) {
        set_rows_cuda_quant<src_t, idx_t, block_svq3_0, QK_SVQ, quantize_f32_svq3_0_block>(
            src0_d, src1_d, (block_svq3_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_SVQ4_0) {
        set_rows_cuda_quant<src_t, idx_t, block_svq4_0, QK_SVQ, quantize_f32_svq4_0_block>(
            src0_d, src1_d, (block_svq4_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

template<>
void set_rows_cuda<half, int32_t>(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const half    * src0_d = (const half *)src0->data;
    const int32_t * src1_d = (const int32_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

template<>
void set_rows_cuda<half, int64_t>(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const half    * src0_d = (const half *)src0->data;
    const int64_t * src1_d = (const int64_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16 || (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16));
    GGML_ASSERT(src1->type == GGML_TYPE_I64 || src1->type == GGML_TYPE_I32);

    if (src0->type == GGML_TYPE_F32) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<float, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<float, int32_t>(ctx, src0, src1, dst);
        }
    } else if (src0->type == GGML_TYPE_F16) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<half, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<half, int32_t>(ctx, src0, src1, dst);
        }
    } else if (src0->type == GGML_TYPE_BF16) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<nv_bfloat16, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<nv_bfloat16, int32_t>(ctx, src0, src1, dst);
        }
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(src0->type));
    }
}
