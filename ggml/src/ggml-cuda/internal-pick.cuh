#pragma once

// Z6 (L69): the cells that the attention reads, from the queries of the indexer to their list, in two kernels:
//   pick_score  scores of 1 to 4 tokens against the whole cache and their histogram, the next keys are always on their way to shared memory
//   pick_rows   from the histogram to the k best cells of each token, in ascending order (or the mask of the attention)
// The result is that of lightning_indexer_kernel_tile (same sums in the same order), top_k_radix_* (order of the keys, the lowest cells win the ties),
// top_k_mask_kernel and flash_attn_mask_to_sparse_indices. The visible cells of a token are the first last[t] + 1 of the cache.

#include "common-reduce.cuh"
#include "cp-async.cuh"
#include "mma.cuh"

#include <cstdlib>

constexpr int PICK_DIM        = 128;
constexpr int PICK_HEADS      = 4;
constexpr int PICK_MAX_TOKENS = 4;
constexpr int PICK_BINS       = 4096; // first 12 bits of the ordered score: sign, exponent, 3 bits of the mantissa
constexpr int PICK_MAX_CELLS  = 393216; // pick_rows has a bit for each cell in shared memory: 84 KiB of the 99 that a block can have, it takes only those of the cells in use
constexpr int PICK_MMA_TOKENS = 16;
constexpr int PICK_MMA_KEYS   = 64;
constexpr int PICK_MMA_GROUP  = 128;
constexpr int PICK_MAX_TOKENS_MMA = 1024;

static __device__ __forceinline__ uint32_t pick_ordered(const float value) {
    const uint32_t bits = __float_as_uint(value);
    return bits ^ ((uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U);
}

// both kernels want more shared memory than a kernel can declare
extern __shared__ __align__(16) char pick_shared[];

// T tokens, WT warps for each of them, KL keys for each lane, NB tiles of 32*KL*WT keys
template <int T, int WT, int KL, int NB>
struct pick_tiles {
    static constexpr int KT = 32*KL*WT; // keys of a tile
    static constexpr int KW = 17;       // words of 16 bytes from a key to the next: odd, so that 8 lanes in a row read 8 different groups of 4 banks
    static constexpr int NT = 32*WT*T;  // threads
    uint4  k[NB][KT*KW];
    float4 q[T][PICK_HEADS][PICK_DIM/4];
    float  w[T][PICK_HEADS];
};

// the blocks share the cells, step for each. A block goes through its own a tile at a time, while the next NB - 1 are on their way
template <int T, int WT, int KL, int NB>
static __global__ void pick_score(
        const float * GGML_CUDA_RESTRICT q, const half * GGML_CUDA_RESTRICT k, const float * GGML_CUDA_RESTRICT w, const int32_t * GGML_CUDA_RESTRICT last,
        float * GGML_CUDA_RESTRICT score, uint32_t * GGML_CUDA_RESTRICT hist, const int n_kv, const int step) {
    using tiles = pick_tiles<T, WT, KL, NB>;
    constexpr int KT = tiles::KT;
    constexpr int KW = tiles::KW;
    constexpr int NT = tiles::NT;
    tiles * sh = (tiles *) pick_shared;

    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int t    = tid / (32*WT);
    const int r0   = lane + 32*KL*((tid/32) % WT); // first key of the lane in a tile, the others are 32 further

    const int begin = blockIdx.x*step;
    const int end   = min(begin + step, n_kv);

    const unsigned int dst = ggml_cuda_cvta_generic_to_shared(sh->k[0]);

    auto load = [&](const int c0, const int buf) {
        for (int i = tid; i < KT*16; i += NT) {
            const int r = i >> 4;
            const int c = i & 15;
            if (c0 + r < end) {
                cp_async_cg_16<0>(dst + ((buf*KT + r)*KW + c)*16, k + size_t(c0 + r)*PICK_DIM + c*8);
            }
        }
        cp_async_commit_group();
    };

#pragma unroll 1
    for (int b = 0; b < NB; ++b) {
        load(begin + b*KT, b);
    }

    for (int i = tid; i < T*PICK_HEADS*PICK_DIM/4; i += NT) {
        sh->q[i/(PICK_HEADS*PICK_DIM/4)][(i/(PICK_DIM/4)) % PICK_HEADS][i % (PICK_DIM/4)] = ((const float4 *) q)[i];
    }
    if (tid < T*PICK_HEADS) {
        sh->w[tid/PICK_HEADS][tid % PICK_HEADS] = w[tid];
    }
    const int seen = last[t];

    int buf = 0;
    for (int c0 = begin; c0 < end; c0 += KT) {
        cp_async_wait_group<NB - 1>(); // the tile of this pass is here
        __syncthreads();

        float acc[PICK_HEADS][KL] = {};
#pragma unroll 4
        for (int c = 0; c < PICK_DIM/8; ++c) {
            float kv[KL][8];
#pragma unroll
            for (int j = 0; j < KL; ++j) {
                const uint4 x = sh->k[buf][(r0 + 32*j)*KW + c];
                const uint32_t v[4] = { x.x, x.y, x.z, x.w };
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 f = __half22float2(*(const half2 *) &v[e]);
                    kv[j][2*e + 0] = f.x;
                    kv[j][2*e + 1] = f.y;
                }
            }
#pragma unroll
            for (int h = 0; h < PICK_HEADS; ++h) {
                const float4 a = sh->q[t][h][2*c + 0];
                const float4 b = sh->q[t][h][2*c + 1];
                const float  v[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
#pragma unroll
                for (int e = 0; e < 8; ++e) {
#pragma unroll
                    for (int j = 0; j < KL; ++j) {
                        acc[h][j] = __fmaf_rn(kv[j][e], v[e], acc[h][j]);
                    }
                }
            }
        }

        float s[KL] = {};
#pragma unroll
        for (int h = 0; h < PICK_HEADS; ++h) {
            const float v = sh->w[t][h];
#pragma unroll
            for (int j = 0; j < KL; ++j) {
                s[j] = __fmaf_rn(fmaxf(acc[h][j], 0.0f), v, s[j]);
            }
        }

        __syncthreads(); // nobody reads this buffer any more
        load(c0 + NB*KT, buf);
        buf = buf + 1 < NB ? buf + 1 : 0;

#pragma unroll
        for (int j = 0; j < KL; ++j) {
            const int i = c0 + r0 + 32*j;
            if (i < end) {
                const bool visible = i <= seen;
                score[int64_t(t)*n_kv + i] = visible ? s[j] : -INFINITY;
                if (visible) {
                    atomicAdd(&hist[t*PICK_BINS + (pick_ordered(s[j]) >> 20)], 1u);
                }
            }
        }
    }
}

constexpr int PICK_IN     = 4096; // scores of the bin of the last one kept in shared memory, with more of them the refinement reads the row again
constexpr int PICK_DIGITS = 1024; // values of 10 bits

struct pick_row {
    int      sums[64];
    uint32_t found[2];
    int      n_in;
    uint32_t count[PICK_DIGITS];
    uint2    in[PICK_IN]; // key, cell
    uint32_t sel[1]; // a bit for each cell
};
static constexpr __host__ __device__ size_t pick_row_size(const int n_kv) { return sizeof(pick_row) + size_t(n_kv)/8; }

// sums of x over the threads up to this one, for a block of NT <= 1024 threads; total over all of them
template <int NT>
static __device__ __forceinline__ int pick_prefix(const int x, int * sums, int & total) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int s = warp_prefix_inclusive_sum<int, 32>(x);
    if (lane == 31) {
        sums[warp] = s;
    }
    __syncthreads();
    if (warp == 0) {
        const int v = warp_prefix_inclusive_sum<int, 32>(lane < NT/32 ? sums[lane] : 0);
        sums[32 + lane] = v;
    }
    __syncthreads();
    total = sums[32 + 31];
    return s + (warp > 0 ? sums[32 + warp - 1] : 0);
}

// one block for each token
template <int NT>
static __global__ void pick_rows(
        const float * GGML_CUDA_RESTRICT score, const uint32_t * GGML_CUDA_RESTRICT hist, int32_t * GGML_CUDA_RESTRICT list, half * GGML_CUDA_RESTRICT mask,
        const int n_kv, const int n_top, const int n_tok, int32_t * GGML_CUDA_RESTRICT counts) {
    pick_row * sh = (pick_row *) pick_shared;
    int      * sums   = sh->sums;
    uint32_t * found  = sh->found;
    uint32_t * count  = sh->count;
    uint2    * in_bin = sh->in;
    uint32_t * sel    = sh->sel;

    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    const float * src = score + int64_t(row)*n_kv;

    // the bin of the last score to take, from the highest one down
    uint32_t prefix;
    int rank;
    {
        constexpr int NV = PICK_BINS/4/NT;
        uint4 h[NV];
        int own = 0;
#pragma unroll
        for (int j = 0; j < NV; ++j) {
            h[j] = ((const uint4 *) (hist + row*PICK_BINS))[NV*(NT - 1 - tid) + j];
            own += h[j].x + h[j].y + h[j].z + h[j].w;
        }
        if (tid == 0) {
            sh->n_in = 0;
        }
        int total;
        const int incl = pick_prefix<NT>(own, sums, total);
        const int want = min(n_top, total);
        int left = want - (incl - own);
        if (left > 0 && left <= own) {
            const uint32_t * v = (const uint32_t *) h;
            int e = 4*NV - 1;
            while (left > (int) v[e]) {
                left -= v[e--];
            }
            found[0] = uint32_t(4*NV*(NT - 1 - tid) + e) << 20;
            found[1] = left;
        }
        __syncthreads();
        prefix = found[0];
        rank   = (int) found[1];
    }

    // sure cells: a bit each. The ones in the bin of the last score are listed. Only integers: the floats of these kernels flush the denormals to zero
    const int n_bytes = n_kv/8;
    uint8_t * bytes = (uint8_t *) sel;
    const uint32_t bin = prefix >> 20;
    for (int i = tid; i < GGML_PAD(n_bytes, 32); i += NT) {
        uint32_t v[8] = {};
        uint32_t in = 0;
        if (i < n_bytes) {
            const float4 a = ((const float4 *) src)[2*i + 0];
            const float4 b = ((const float4 *) src)[2*i + 1];
            const float  f[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
            uint32_t above = 0;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[e] = pick_ordered(f[e]);
                in    |= v[e] >> 20 == bin ? 1u << e : 0u;
                above |= v[e] >> 20 >  bin ? 1u << e : 0u;
            }
            bytes[i] = (uint8_t) above;
        }
        // places for the whole warp with one atomic
        const int n_own = __popc(in);
        const int upto  = warp_prefix_inclusive_sum<int, 32>(n_own);
        int at = 0;
        if (tid % 32 == 31 && upto > 0) {
            at = atomicAdd(&sh->n_in, upto);
        }
        at = __shfl_sync(0xffffffff, at, 31, 32) + upto - n_own;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            if ((in >> e) & 1) {
                if (at < PICK_IN) {
                    in_bin[at] = make_uint2(v[e], 8*i + e);
                }
                ++at;
            }
        }
    }
    __syncthreads();
    const int  m      = sh->n_in;
    const bool listed = m <= PICK_IN;

    // the 20 bits left of the last score
    int ties = 0;
#pragma unroll 1
    for (int shift = 10; shift >= 0; shift -= 10) {
        constexpr int ND = PICK_DIGITS/NT;
#pragma unroll
        for (int j = 0; j < ND; ++j) {
            count[ND*tid + j] = 0;
        }
        __syncthreads();
        const uint32_t known = ~((1u << (shift + 10)) - 1);
        for (int i = tid; i < (listed ? m : n_kv); i += NT) {
            const uint32_t key = listed ? in_bin[i].x : pick_ordered(src[i]);
            if ((key & known) == prefix) {
                atomicAdd(&count[(key >> shift) & (PICK_DIGITS - 1)], 1u);
            }
        }
        __syncthreads();
        int own = 0;
#pragma unroll
        for (int j = 0; j < ND; ++j) {
            own += (int) count[ND*(NT - 1 - tid) + j];
        }
        int total;
        const int incl = pick_prefix<NT>(own, sums, total);
        int left = rank - (incl - own);
        if (left > 0 && left <= own) {
            int d = ND*(NT - 1 - tid) + ND - 1;
            while (left > (int) count[d]) {
                left -= count[d--];
            }
            found[0] = prefix | (uint32_t(d) << shift);
            found[1] = left;
            sums[0]  = count[d];
        }
        __syncthreads();
        prefix = found[0];
        rank   = (int) found[1];
        ties   = sums[0];
        __syncthreads();
    }

    // the cells of the bin above the last score, and the cells equal to it if all of them fit
    const bool all = ties <= rank;
    for (int i = tid; i < (listed ? m : n_kv); i += NT) {
        const uint2    x   = listed ? in_bin[i] : make_uint2(pick_ordered(src[i]), i);
        const uint32_t key = x.x;
        const int      col = x.y;
        if (key > prefix || (all && key == prefix)) {
            atomicOr(&sel[col/32], 1u << (col % 32));
        }
    }
    __syncthreads();

    const int n_words = n_kv/32;
    const int per     = (n_words + NT - 1)/NT; // words in a row of a thread
    const int w0      = tid*per;
    const int w1      = min(w0 + per, n_words);

    // more equal cells than places: the lowest ones
    if (!all) {
        int own = 0;
        for (int i = w0; i < w1; ++i) {
            for (int e = 0; e < 32; ++e) {
                own += pick_ordered(src[32*i + e]) == prefix;
            }
        }
        int total;
        int left = rank - (pick_prefix<NT>(own, sums, total) - own);
        for (int i = w0; i < w1 && left > 0; ++i) {
            uint32_t bits = 0;
            for (int e = 0; e < 32 && left > 0; ++e) {
                if (pick_ordered(src[32*i + e]) == prefix) {
                    bits |= 1u << e;
                    --left;
                }
            }
            sel[i] |= bits;
        }
        __syncthreads();
    }

    if (mask) {
        half * dst = mask + int64_t(row)*n_kv;
        for (int i = tid; i < n_bytes; i += NT) {
            const uint32_t b = bytes[i];
            auto two = [&](const int e) { return ((b >> e) & 1 ? 0u : 0xfc00u) | ((b >> (e + 1)) & 1 ? 0u : 0xfc000000u); };
            ((uint4 *) dst)[i] = make_uint4(two(0), two(2), two(4), two(6));
        }
    }
    if (list) {
        // the cells of a thread: some words in a row, or a byte if there are not enough words
        const bool narrow = n_bytes <= NT;
        const int  c0     = narrow ? (tid < n_bytes ? tid : 0) : w0;
        const int  c1     = narrow ? (tid < n_bytes ? tid + 1 : 0) : w1;
        int own = 0;
        for (int i = c0; i < c1; ++i) {
            own += __popc(narrow ? bytes[i] : sel[i]);
        }
        int total;
        int at = pick_prefix<NT>(own, sums, total) - own;
        int32_t * dst = list + int64_t(row)*n_top;
        for (int i = c0; i < c1; ++i) {
            for (uint32_t bits = narrow ? bytes[i] : sel[i]; bits != 0; bits &= bits - 1) {
                dst[at++] = (narrow ? 8 : 32)*i + __ffs(bits) - 1;
            }
        }
        for (int i = total + tid; i < n_top; i += NT) {
            dst[i] = -1;
        }
        if (tid == 0) {
            counts[row] = total;
        }
    }
}

// Z6 (L95): tensor-core scores for a group of tokens. Each block handles 16 tokens and 64 cells.
// The queries are split into two F16 parts, so the F32 queries keep their precision in the F32 accumulators.
struct pick_mma_shared {
    half  k[PICK_MMA_KEYS][PICK_DIM + 8];
    half  q_hi[PICK_MMA_TOKENS*PICK_HEADS][PICK_DIM + 8];
    half  q_lo[PICK_MMA_TOKENS*PICK_HEADS][PICK_DIM + 8];
    float qk[16][16][8];
    float w[PICK_MMA_TOKENS*PICK_HEADS];
};

static __global__ void pick_score_mma(
        const float * GGML_CUDA_RESTRICT q, const half * GGML_CUDA_RESTRICT k, const float * GGML_CUDA_RESTRICT w, const int32_t * GGML_CUDA_RESTRICT last,
        float * GGML_CUDA_RESTRICT score, uint32_t * GGML_CUDA_RESTRICT hist, const int n_kv, const int n_tok) {
    pick_mma_shared * sh = (pick_mma_shared *) pick_shared;

    const int tid = threadIdx.y*32 + threadIdx.x;
    const int warp = threadIdx.y;
    const int token0 = blockIdx.x*PICK_MMA_TOKENS; // the blocks that run together read the same keys, once from memory
    const int cell0 = blockIdx.y*PICK_MMA_KEYS;

    constexpr int THREADS = 512;
    constexpr int VEC = PICK_DIM/4;
    constexpr int ROWS = PICK_MMA_TOKENS*PICK_HEADS;
    for (int i = tid; i < ROWS*VEC; i += THREADS) {
        const int row = i/VEC;
        const int c = i%VEC;
        const int token = token0 + row/PICK_HEADS;
        if (token < n_tok) {
            const int head = row%PICK_HEADS;
            const float4 v = ((const float4 *) q)[(token*PICK_HEADS + head)*VEC + c];
            const float x[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const half hi = __float2half_rn(x[e]);
                const half lo = __float2half_rn(x[e] - __half2float(hi));
                sh->q_hi[row][4*c + e] = hi;
                sh->q_lo[row][4*c + e] = lo;
            }
        } else {
            *(uint2 *) &sh->q_hi[row][4*c] = make_uint2(0, 0);
            *(uint2 *) &sh->q_lo[row][4*c] = make_uint2(0, 0);
        }
    }
    for (int i = tid; i < ROWS; i += THREADS) {
        const int token = token0 + i/PICK_HEADS;
        sh->w[i] = token < n_tok ? w[token*PICK_HEADS + i%PICK_HEADS] : 0.0f;
    }
    for (int i = tid; i < PICK_MMA_KEYS*VEC; i += THREADS) {
        const int row = i/VEC;
        const int c = i%VEC;
        const int cell = cell0 + row;
        if (cell < n_kv) {
            *(uint2 *) &sh->k[row][4*c] = ((const uint2 *) k)[cell*VEC + c];
        } else {
            *(uint2 *) &sh->k[row][4*c] = make_uint2(0, 0);
        }
    }
    __syncthreads();

    const int mt = warp%4;
    const int nt = warp/4;

    // Four M tiles and four N tiles per warp; each warp walks two N tiles.
    for (int iter = 0; iter < 2; ++iter) {
        const int n = nt + 4*iter;
        ggml_cuda_mma::tile<16, 8, float> d_hi;
        ggml_cuda_mma::tile<16, 8, float> d_lo;
#pragma unroll
        for (int et = 0; et < PICK_DIM/16; ++et) {
            ggml_cuda_mma::tile<16, 8, half2> a_hi;
            ggml_cuda_mma::tile<16, 8, half2> a_lo;
            ggml_cuda_mma::tile<8, 8, half2> b;
            ggml_cuda_mma::load_ldmatrix(a_hi, (const half2 *) &sh->q_hi[mt*16][et*16], (PICK_DIM + 8)/2);
            ggml_cuda_mma::load_ldmatrix(a_lo, (const half2 *) &sh->q_lo[mt*16][et*16], (PICK_DIM + 8)/2);
            ggml_cuda_mma::load_ldmatrix(b, (const half2 *) &sh->k[n*8][et*16], (PICK_DIM + 8)/2);
            ggml_cuda_mma::mma(d_hi, a_hi, b);
            ggml_cuda_mma::mma(d_lo, a_lo, b);
        }
#pragma unroll
        for (int l = 0; l < d_hi.ne; ++l) {
            sh->qk[warp][d_hi.get_i(l)][d_hi.get_j(l)] = d_hi.x[l] + d_lo.x[l];
        }
        __syncthreads();
        for (int i = tid; i < 16*4*8; i += THREADS) {
            const int iw = i/(4*8);
            const int r = i%(4*8);
            const int token_in_mt = r/8;
            const int key = r%8;
            const int tl = (iw%4)*4 + token_in_mt;
            const int token = token0 + tl;
            const int cell = cell0 + (iw/4 + 4*iter)*8 + key;
            if (token < n_tok && cell < n_kv) {
                float s = 0.0f;
#pragma unroll
                for (int h = 0; h < PICK_HEADS; ++h) {
                    const float v = sh->qk[iw][4*token_in_mt + h][key];
                    s = __fmaf_rn(fmaxf(v, 0.0f), sh->w[tl*PICK_HEADS + h], s);
                }
                const bool visible = cell <= last[token];
                score[token*n_kv + cell] = visible ? s : -INFINITY;
                if (visible) {
                    atomicAdd(&hist[token*PICK_BINS + (pick_ordered(s) >> 20)], 1u);
                }
            }
        }
        __syncthreads();
    }
}

static bool ggml_cuda_internal_indexer_pick_mma_enabled() {
    const char * value = getenv("LLAMA_Z6_INDICE_LETTURA");
    return value && value[0] == '1' && value[1] == '\0';
}

static bool ggml_cuda_internal_indexer_pick_supported(const ggml_tensor * op) {
    const ggml_tensor * q    = op->src[0];
    const ggml_tensor * k    = op->src[1];
    const ggml_tensor * w    = op->src[2];
    const ggml_tensor * last = op->src[3];
    if (q == nullptr || k == nullptr || w == nullptr || last == nullptr) {
        return false;
    }
    const int64_t n_kv  = op->ne[0];
    const int64_t n_tok = op->ne[1];
    const int64_t n_top = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS);
    const bool    list  = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 1) != 0;
    const bool    mma   = n_tok > PICK_MAX_TOKENS && n_tok <= PICK_MAX_TOKENS_MMA && ggml_cuda_internal_indexer_pick_mma_enabled();
    const bool    tokens = n_tok <= PICK_MAX_TOKENS || mma;
    return op->type == GGML_TYPE_F16 && ggml_is_contiguous(op) && ggml_nelements(op) == n_kv*n_tok && n_tok >= 1 && tokens &&
        n_kv % 32 == 0 && n_kv <= PICK_MAX_CELLS && n_top > 0 && n_top <= n_kv && (!list || size_t(n_tok*(n_top + 1))*sizeof(int32_t) <= ggml_nbytes(op)) &&
        q->type == GGML_TYPE_F32 && ggml_is_contiguous(q) && q->ne[0] == PICK_DIM && q->ne[1] == PICK_HEADS && ggml_nelements(q) == PICK_DIM*PICK_HEADS*n_tok &&
        k->type == GGML_TYPE_F16 && ggml_is_contiguous(k) && k->ne[0] == PICK_DIM && ggml_nelements(k) == PICK_DIM*n_kv &&
        w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && w->ne[0] == PICK_HEADS && ggml_nelements(w) == PICK_HEADS*n_tok &&
        last->type == GGML_TYPE_I32 && ggml_is_contiguous(last) && ggml_nelements(last) == n_tok;
}

template <int T, int WT, int KL, int NB, int PER>
static void launch_pick_score(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, float * score, uint32_t * hist) {
    using tiles = pick_tiles<T, WT, KL, NB>;
    constexpr auto kernel = pick_score<T, WT, KL, NB>;
    CUDA_SET_SHARED_MEMORY_LIMIT(kernel, sizeof(tiles));
    const int n_kv = dst->ne[0];
    const int nb   = ggml_cuda_info().devices[ctx.device].nsm*PER; // blocks for each SM
    const int step = GGML_PAD((n_kv + nb - 1)/nb, 32);
    const ggml_cuda_kernel_launch_params launch(dim3((n_kv + step - 1)/step, 1, 1), dim3(tiles::NT, 1, 1), sizeof(tiles), ctx.stream());
    ggml_cuda_kernel_launch(kernel, launch, (const float *) dst->src[0]->data, (const half *) dst->src[1]->data, (const float *) dst->src[2]->data,
        (const int32_t *) dst->src[3]->data, score, hist, n_kv, step);
}

static void launch_pick_score_mma(
        ggml_backend_cuda_context & ctx, const ggml_tensor * dst, float * score, uint32_t * hist, const int start, const int group) {
    constexpr auto kernel = pick_score_mma;
    CUDA_SET_SHARED_MEMORY_LIMIT(kernel, sizeof(pick_mma_shared));
    const int n_kv = dst->ne[0];
    const float * q = (const float *) dst->src[0]->data + size_t(start)*PICK_HEADS*PICK_DIM;
    const float * w = (const float *) dst->src[2]->data + size_t(start)*PICK_HEADS;
    const int32_t * last = (const int32_t *) dst->src[3]->data + start;
    const dim3 grid((group + PICK_MMA_TOKENS - 1)/PICK_MMA_TOKENS, (n_kv + PICK_MMA_KEYS - 1)/PICK_MMA_KEYS);
    const ggml_cuda_kernel_launch_params launch(grid, dim3(32, 16, 1), sizeof(pick_mma_shared), ctx.stream());
    ggml_cuda_kernel_launch(kernel, launch, q, (const half *) dst->src[1]->data, w, last, score, hist, n_kv, group);
}

static void ggml_cuda_internal_indexer_pick_mma(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int n_kv = dst->ne[0];
    const int n_tok = dst->ne[1];
    const int n_top = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS);
    const bool list = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1) != 0;
    const int group_max = min(n_tok, PICK_MMA_GROUP);

    ggml_cuda_pool_alloc<float>    score(ctx.pool(), size_t(group_max)*n_kv);
    ggml_cuda_pool_alloc<uint32_t> hist (ctx.pool(), size_t(group_max)*PICK_BINS);

    for (int start = 0; start < n_tok; start += group_max) {
        const int group = min(group_max, n_tok - start);
        CUDA_CHECK(cudaMemsetAsync(hist.ptr, 0, size_t(group)*PICK_BINS*sizeof(uint32_t), ctx.stream()));
        launch_pick_score_mma(ctx, dst, score.ptr, hist.ptr, start, group);

        constexpr auto kernel = pick_rows<1024>;
        CUDA_SET_SHARED_MEMORY_LIMIT(kernel, pick_row_size(PICK_MAX_CELLS));
        const ggml_cuda_kernel_launch_params launch(dim3(group, 1, 1), dim3(1024, 1, 1), pick_row_size(n_kv), ctx.stream());
        ggml_cuda_kernel_launch(kernel, launch, score.ptr, hist.ptr,
            list ? (int32_t *) dst->data + size_t(start)*n_top : nullptr,
            list ? nullptr : (half *) dst->data + size_t(start)*n_kv,
            n_kv, n_top, group,
            list ? (int32_t *) dst->data + size_t(n_tok)*n_top + start : nullptr);
        CUDA_CHECK(cudaGetLastError());
    }
}

static void ggml_cuda_internal_indexer_pick(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int  n_kv  = dst->ne[0];
    const int  n_tok = dst->ne[1];
    const int  n_top = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS);
    const bool list  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1) != 0;
    GGML_ASSERT(((uintptr_t) dst->data | (uintptr_t) dst->src[0]->data | (uintptr_t) dst->src[1]->data) % 16 == 0);

    if (n_tok > PICK_MAX_TOKENS) {
        GGML_ASSERT(ggml_cuda_internal_indexer_pick_mma_enabled());
        ggml_cuda_internal_indexer_pick_mma(ctx, dst);
        return;
    }

    ggml_cuda_pool_alloc<float>    score(ctx.pool(), size_t(n_tok)*n_kv);
    ggml_cuda_pool_alloc<uint32_t> hist (ctx.pool(), size_t(n_tok)*PICK_BINS);
    CUDA_CHECK(cudaMemsetAsync(hist.ptr, 0, size_t(n_tok)*PICK_BINS*sizeof(uint32_t), ctx.stream()));

    switch (n_tok) {
        case 1: launch_pick_score<1, 4, 1, 2, 1>(ctx, dst, score.ptr, hist.ptr); break;
        case 2: launch_pick_score<2, 1, 2, 2, 2>(ctx, dst, score.ptr, hist.ptr); break;
        case 3: launch_pick_score<3, 1, 2, 2, 2>(ctx, dst, score.ptr, hist.ptr); break;
        case 4: launch_pick_score<4, 1, 2, 2, 2>(ctx, dst, score.ptr, hist.ptr); break;
        default: GGML_ABORT("fatal error");
    }

    constexpr auto kernel = pick_rows<1024>;
    CUDA_SET_SHARED_MEMORY_LIMIT(kernel, pick_row_size(PICK_MAX_CELLS));
    const ggml_cuda_kernel_launch_params launch(dim3(n_tok, 1, 1), dim3(1024, 1, 1), pick_row_size(n_kv), ctx.stream());
    ggml_cuda_kernel_launch(kernel, launch, score.ptr, hist.ptr, list ? (int32_t *) dst->data : nullptr, list ? nullptr : (half *) dst->data, n_kv, n_top, n_tok,
        list ? (int32_t *) dst->data + size_t(n_tok)*n_top : nullptr);
    CUDA_CHECK(cudaGetLastError());
}
