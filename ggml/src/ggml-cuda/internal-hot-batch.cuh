#pragma once

// Hot expert batches use the same weight format as internal-hot.cuh.
// The call structure is in host memory. The input and result are mapped host
// memory; pairs and jobs are copied to the device before the kernels start.

#include "common.cuh"
#include "internal-hot.cuh"
#include "mma.cuh"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#define HOT_BATCH_PASS_PAIRS  4096
#define HOT_BATCH_GROUP_PAIRS 64
#define HOT_BATCH_WARPS       4
#define HOT_BATCH_SCRATCH_MAX (60u*1024u*1024u)

struct ggml_internal_hot_batch_call {
    const float   * x;      // [HOT_N_EMBD, n_tokens], mapped host memory
    const int32_t * pairs;  // [n_pairs], token of each pair, grouped by expert
    const int32_t * jobs;   // [3, n_jobs]: slot, first pair, number of pairs
    float         * y;      // [HOT_N_EMBD, n_pairs], mapped host memory
    int32_t n_tokens, n_pairs, n_jobs;
    float   limit;
};

// Z6 (L101): 4x4 byte transpose of the registers: out byte c of row j is byte j of a_c.
// Two prmt steps, no mask needed: every selector nibble is below 8.
static __device__ __forceinline__ void hot_batch_transpose4(uint32_t & o0, uint32_t & o1, uint32_t & o2, uint32_t & o3,
        const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3) {
    uint32_t t0, t1, t2, t3;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(t0) : "r"(a0), "r"(a1), "r"(0x00005140u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(t1) : "r"(a2), "r"(a3), "r"(0x00005140u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(t2) : "r"(a0), "r"(a1), "r"(0x00007362u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(t3) : "r"(a2), "r"(a3), "r"(0x00007362u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(o0) : "r"(t0), "r"(t1), "r"(0x00005410u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(o1) : "r"(t0), "r"(t1), "r"(0x00007632u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(o2) : "r"(t2), "r"(t3), "r"(0x00005410u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(o3) : "r"(t2), "r"(t3), "r"(0x00007632u));
}

struct hot_batch_workspace {
    int8_t  * x_q;
    float   * x_d;
    int32_t * pairs;
    int32_t * jobs;
    int8_t  * h_q;
    float   * h_d;
    float   * out[2];
};

static inline size_t hot_batch_align_size(size_t n) {
    return (n + 255) & ~(size_t) 255;
}

static size_t hot_batch_workspace_size(const int32_t n_tokens, const int32_t n_pairs, const int32_t n_jobs) {
    if (n_tokens <= 0 || n_tokens > 2048 || n_pairs <= 0 || n_jobs <= 0 ||
            (size_t) n_pairs > HOT_BATCH_SCRATCH_MAX/sizeof(int32_t) ||
            (size_t) n_jobs > HOT_BATCH_SCRATCH_MAX/(3*sizeof(int32_t))) {
        return 0;
    }
    const size_t pass = n_pairs < HOT_BATCH_PASS_PAIRS ? (size_t) n_pairs : (size_t) HOT_BATCH_PASS_PAIRS;
    size_t size = 0;
    auto add = [&](size_t n) { size += hot_batch_align_size(n); };
    add((size_t) n_tokens*HOT_N_EMBD);
    add((size_t) n_tokens*(HOT_N_EMBD/32)*sizeof(float));
    add((size_t) n_pairs*sizeof(int32_t));
    add((size_t) 3*n_jobs*sizeof(int32_t));
    add(pass*HOT_N_FF);
    add(pass*(HOT_N_FF/32)*sizeof(float));
    add(2*pass*HOT_N_EMBD*sizeof(float));
    return size <= HOT_BATCH_SCRATCH_MAX ? size : 0;
}

static void hot_batch_workspace_init(void * data, const int32_t n_tokens, const int32_t n_pairs, const int32_t n_jobs,
        hot_batch_workspace & w) {
    char * p = (char *) data;
    auto take = [&](size_t n) {
        void * res = p;
        p += hot_batch_align_size(n);
        return res;
    };
    const size_t pass = n_pairs < HOT_BATCH_PASS_PAIRS ? (size_t) n_pairs : (size_t) HOT_BATCH_PASS_PAIRS;
    w.x_q   = (int8_t  *) take((size_t) n_tokens*HOT_N_EMBD);
    w.x_d   = (float   *) take((size_t) n_tokens*(HOT_N_EMBD/32)*sizeof(float));
    w.pairs = (int32_t *) take((size_t) n_pairs*sizeof(int32_t));
    w.jobs  = (int32_t *) take((size_t) 3*n_jobs*sizeof(int32_t));
    w.h_q   = (int8_t  *) take(pass*HOT_N_FF);
    w.h_d   = (float   *) take(pass*(HOT_N_FF/32)*sizeof(float));
    w.out[0]= (float   *) take(pass*HOT_N_EMBD*sizeof(float));
    w.out[1]= (float   *) take(pass*HOT_N_EMBD*sizeof(float));
}

struct hot_batch_kernel_args {
    const uint8_t * up;
    const uint8_t * down;
    const int32_t * pairs;
    const int32_t * jobs;
    const int8_t  * x_q;
    const float   * x_d;
    int8_t        * h_q;
    float         * h_d;
    float         * out;
    int32_t         pass_start;
    int32_t         pass_count;
    int32_t         n_jobs;
    float           limit;
};

static __global__ void hot_batch_quantize_x(const float * x, int8_t * x_q, float * x_d) {
    const int token = blockIdx.x;
    const int i     = threadIdx.x;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i < HOT_N_EMBD/4) {
        v = ((const float4 *) x)[(size_t) token*(HOT_N_EMBD/4) + i];
    }
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    }
    if (i < HOT_N_EMBD/4) {
        const float d = __fdiv_rn(m, 127.0f);
        const float r = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
        ((int32_t *) x_q)[(size_t) token*(HOT_N_EMBD/4) + i] =
            (hot_round(v.x, r) & 0xff) | (hot_round(v.y, r) & 0xff) << 8 |
            (hot_round(v.z, r) & 0xff) << 16 | hot_round(v.w, r) << 24;
        if (i % 8 == 0) {
            x_d[token*(HOT_N_EMBD/32) + i/8] = d;
        }
    }
}

struct hot_batch_up_shared {
    float acc[HOT_BATCH_WARPS][8][32];
    uint32_t wsh[HOT_BATCH_WARPS][32][8] __align__(16);
};

static __device__ __forceinline__ bool hot_batch_job_range(const int32_t * jobs, const int j, const int pass_start,
        const int pass_count, int & begin, int & end) {
    const int first = jobs[3*j + 1];
    const int count = jobs[3*j + 2];
    begin = first > pass_start ? first : pass_start;
    end   = first + count;
    const int pass_end = pass_start + pass_count;
    if (end > pass_end) {
        end = pass_end;
    }
    return begin < end;
}

// One warp per 32 rows of up. Weights are decoded once per block and reused by all token chunks.
static __global__ void __launch_bounds__(32*HOT_BATCH_WARPS, 4) hot_batch_up(const hot_batch_kernel_args a) {
    __shared__ hot_batch_up_shared sh;
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int job   = blockIdx.y;
    int begin, end;
    if (!hot_batch_job_range(a.jobs, job, a.pass_start, a.pass_count, begin, end)) {
        return;
    }
    const int row_group = blockIdx.x*HOT_BATCH_WARPS + warp;
    const int row0      = row_group*32;
    const int slot      = a.jobs[3*job];
    const uint8_t * w   = a.up + (size_t) slot*HOT_UP_SIZE + row_group*HOT_UP_GROUP;

    for (int first = begin; first < end; first += HOT_BATCH_GROUP_PAIRS) {
        const int n = end - first < HOT_BATCH_GROUP_PAIRS ? end - first : HOT_BATCH_GROUP_PAIRS;
        float acc[2][8][4] = {};
        const int t = lane/4;
        const int k = lane%4;
        // Z6 (L101): the token of each piece is read once per group. The two columns of a piece that this
        // thread scales are taken from the lanes that hold them; the shuffle runs on all the lanes of the
        // warp, even where the column is not there (then the scale is 0).
        int tok[8], tok_lo[8], tok_hi[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            tok[c] = c*8 + t < n ? a.pairs[first + c*8 + t] : -1;
            tok_lo[c] = __shfl_sync(0xffffffff, tok[c], 8*k);
            tok_hi[c] = __shfl_sync(0xffffffff, tok[c], 8*k + 4);
        }

        for (int b = 0; b < HOT_N_EMBD/32; ++b) {
            ggml_cuda_mma::tile<16, 8, int> aa[2];
            // Z6 (L101): the 16 bytes of the row are read with one uint4 and decoded 4 codes at a time with
            // hot_lookup; the values go to shared memory by rows and are loaded with ldmatrix.
            const uint4 v = *(const uint4 *) (w + b*32*16 + lane*16);
            const uint32_t cw[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t s  = cw[j];
                const uint32_t s1 = s >> 16;
                const uint32_t p0 = hot_lookup(s);
                const uint32_t q0 = hot_lookup(s ^ 0x8888u);
                const uint32_t p1 = hot_lookup(s1);
                const uint32_t q1 = hot_lookup(s1 ^ 0x8888u);
                sh.wsh[warp][lane][2*j]     = p0 | ((0x80808080u - q0) ^ 0x80808080u);
                sh.wsh[warp][lane][2*j + 1] = p1 | ((0x80808080u - q1) ^ 0x80808080u);
            }
            __syncwarp();
            ggml_cuda_mma::load_ldmatrix(aa[0], (const int *) &sh.wsh[warp][0][0], 8);
            ggml_cuda_mma::load_ldmatrix(aa[1], (const int *) &sh.wsh[warp][16][0], 8);
            // Z6 (L101): the scales of the rows of the fragment are taken once per b, with a shuffle.
            const int e = w[(HOT_N_EMBD/32)*32*16 + b*32 + lane];
            const float s = __int_as_float((int) (e << 23));
            float scl[2][2];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int lr = 0; lr < 2; ++lr) {
                    scl[m][lr] = __shfl_sync(0xffffffff, s, m*16 + lr*8 + t);
                }
            }

#pragma unroll
            for (int chunk = 0; chunk < 8; ++chunk) {
                const int c0 = chunk*8;
                if (c0 >= n) {
                    break;
                }
                ggml_cuda_mma::tile<16, 8, int> cc[2];
                ggml_cuda_mma::tile<8, 8, int> bb;
                if (tok[chunk] >= 0) {
                    const int32_t * src = (const int32_t *) a.x_q + (size_t) tok[chunk]*(HOT_N_EMBD/4) + b*8 + k;
                    bb.x[0] = src[0];
                    bb.x[1] = src[4];
                } else {
                    bb.x[0] = 0;
                    bb.x[1] = 0;
                }
                ggml_cuda_mma::mma(cc[0], aa[0], bb);
                ggml_cuda_mma::mma(cc[1], aa[1], bb);
                const float d_lo = tok_lo[chunk] >= 0 ? a.x_d[(size_t) tok_lo[chunk]*(HOT_N_EMBD/32) + b] : 0.0f;
                const float d_hi = tok_hi[chunk] >= 0 ? a.x_d[(size_t) tok_hi[chunk]*(HOT_N_EMBD/32) + b] : 0.0f;
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    acc[m][chunk][0] = __fmaf_rn(__fmul_rn((float) cc[m].x[0], d_lo), scl[m][0], acc[m][chunk][0]);
                    acc[m][chunk][1] = __fmaf_rn(__fmul_rn((float) cc[m].x[1], d_hi), scl[m][0], acc[m][chunk][1]);
                    acc[m][chunk][2] = __fmaf_rn(__fmul_rn((float) cc[m].x[2], d_lo), scl[m][1], acc[m][chunk][2]);
                    acc[m][chunk][3] = __fmaf_rn(__fmul_rn((float) cc[m].x[3], d_hi), scl[m][1], acc[m][chunk][3]);
                }
            }
        }

#pragma unroll
        for (int chunk = 0; chunk < 8; ++chunk) {
            if (chunk*8 >= n) {
                break;
            }
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int row = m*16 + ggml_cuda_mma::tile<16, 8, int>::get_i(l);
                    const int col = ggml_cuda_mma::tile<16, 8, int>::get_j(l);
                    if (col < n - chunk*8) {
                        sh.acc[warp][col][row] = acc[m][chunk][l];
                    }
                }
            }
            __syncwarp();
            for (int t = 0; t < 8 && chunk*8 + t < n; ++t) {
                float v = fmaxf(sh.acc[warp][t][lane], 0.0f);
                if (a.limit > 0.0f) {
                    v = __fmul_rn(hot_tanh_pos(__fmul_rn(v, __fdiv_rn(1.0f, a.limit))), a.limit);
                }
                v = __fmul_rn(v, v);
                float m = v;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
                }
                const float d = __fdiv_rn(m, 127.0f);
                const int q = hot_round(v, d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f);
                const int local = first - a.pass_start + chunk*8 + t;
                a.h_q[(size_t) local*HOT_N_FF + row0 + lane] = (int8_t) q;
                if (lane == 0) {
                    a.h_d[(size_t) local*(HOT_N_FF/32) + row_group] = d;
                }
            }
            __syncwarp();
        }
    }
}

struct hot_batch_down_shared {
    uint32_t wsh[HOT_BATCH_WARPS][32][8] __align__(16);
};

// Down is dense. Decode the column-major weights into shared memory by rows and load them with ldmatrix.
static __global__ void __launch_bounds__(32*HOT_BATCH_WARPS, 4) hot_batch_down(const hot_batch_kernel_args a) {
    __shared__ hot_batch_down_shared sh;
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int job   = blockIdx.y;
    int begin, end;
    if (!hot_batch_job_range(a.jobs, job, a.pass_start, a.pass_count, begin, end)) {
        return;
    }
    const int row_group = blockIdx.x*HOT_BATCH_WARPS + warp;
    const int row0      = row_group*32;
    const int slot      = a.jobs[3*job];
    const uint8_t * w   = a.down + (size_t) slot*HOT_DOWN_SIZE;
    const uint8_t * codes = w;
    const uint8_t * exps   = w + HOT_DOWN_CODES;

    for (int first = begin; first < end; first += HOT_BATCH_GROUP_PAIRS) {
        const int n = end - first < HOT_BATCH_GROUP_PAIRS ? end - first : HOT_BATCH_GROUP_PAIRS;
        float acc[2][8][4] = {};
        const int t = lane/4;
        const int k = lane%4;
        const int base = first - a.pass_start;

        for (int b = 0; b < HOT_N_FF/32; ++b) {
            ggml_cuda_mma::tile<16, 8, int> aa[2];
            // Z6 (L101): 4 adjacent columns and 8 rows are read with 4 uint32 (column group lane/4, row
            // quarter lane%4), decoded 4 codes at a time with hot_lookup, transposed 4x4 bytes in the
            // registers and written to shared memory by rows, then loaded with ldmatrix.
            const int g = lane/4;
            const int q = lane%4;
            uint32_t cw[4][2];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t s = *(const uint32_t *) (codes + (size_t) (b*32 + 4*g + c)*(HOT_N_EMBD/2) + row0/2 + 4*q);
                const uint32_t p0 = hot_lookup(s);
                const uint32_t q0 = hot_lookup(s ^ 0x8888u);
                const uint32_t p1 = hot_lookup(s >> 16);
                const uint32_t q1 = hot_lookup((s >> 16) ^ 0x8888u);
                cw[c][0] = p0 | ((0x80808080u - q0) ^ 0x80808080u); // rows 8q+0..3 at column 4g+c
                cw[c][1] = p1 | ((0x80808080u - q1) ^ 0x80808080u); // rows 8q+4..7 at column 4g+c
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                // in place: cw[j][h] becomes the word of row 8q+4h+j, byte c is the code of column 4g+c
                hot_batch_transpose4(cw[0][h], cw[1][h], cw[2][h], cw[3][h], cw[0][h], cw[1][h], cw[2][h], cw[3][h]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sh.wsh[warp][8*q + 4*h + j][g] = cw[j][h];
                }
            }
            __syncwarp();
            ggml_cuda_mma::load_ldmatrix(aa[0], (const int *) &sh.wsh[warp][0][0], 8);
            ggml_cuda_mma::load_ldmatrix(aa[1], (const int *) &sh.wsh[warp][16][0], 8);
            // Z6 (L101): the scales of the rows of the fragment are taken once per b, with a shuffle.
            const int e = exps[b*HOT_N_EMBD + row0 + lane];
            const float s = __int_as_float((int) (e << 23));
            float scl[2][2];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int lr = 0; lr < 2; ++lr) {
                    scl[m][lr] = __shfl_sync(0xffffffff, s, m*16 + lr*8 + t);
                }
            }

#pragma unroll
            for (int chunk = 0; chunk < 8; ++chunk) {
                const int c0 = chunk*8;
                if (c0 >= n) {
                    break;
                }
                ggml_cuda_mma::tile<16, 8, int> cc[2];
                ggml_cuda_mma::tile<8, 8, int> bb;
                if (c0 + t < n) {
                    const int32_t * src = (const int32_t *) a.h_q + (size_t) (base + c0 + t)*(HOT_N_FF/4) + b*8 + k;
                    bb.x[0] = src[0];
                    bb.x[1] = src[4];
                } else {
                    bb.x[0] = 0;
                    bb.x[1] = 0;
                }
                ggml_cuda_mma::mma(cc[0], aa[0], bb);
                ggml_cuda_mma::mma(cc[1], aa[1], bb);
                // Z6 (L101): the two scales of the piece are read once; where the column is not there the
                // scale is 0 and the fma below leaves the accumulator unchanged.
                const float d_lo = c0 + 2*k < n ? a.h_d[(size_t) (base + c0 + 2*k)*(HOT_N_FF/32) + b] : 0.0f;
                const float d_hi = c0 + 2*k + 1 < n ? a.h_d[(size_t) (base + c0 + 2*k + 1)*(HOT_N_FF/32) + b] : 0.0f;
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    acc[m][chunk][0] = __fmaf_rn(__fmul_rn((float) cc[m].x[0], d_lo), scl[m][0], acc[m][chunk][0]);
                    acc[m][chunk][1] = __fmaf_rn(__fmul_rn((float) cc[m].x[1], d_hi), scl[m][0], acc[m][chunk][1]);
                    acc[m][chunk][2] = __fmaf_rn(__fmul_rn((float) cc[m].x[2], d_lo), scl[m][1], acc[m][chunk][2]);
                    acc[m][chunk][3] = __fmaf_rn(__fmul_rn((float) cc[m].x[3], d_hi), scl[m][1], acc[m][chunk][3]);
                }
            }
        }
#pragma unroll
        for (int chunk = 0; chunk < 8; ++chunk) {
            if (chunk*8 >= n) {
                break;
            }
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int row = m*16 + ggml_cuda_mma::tile<16, 8, int>::get_i(l);
                    const int col = ggml_cuda_mma::tile<16, 8, int>::get_j(l);
                    if (chunk*8 + col < n) {
                        const int local = base + chunk*8 + col;
                        a.out[(size_t) local*HOT_N_EMBD + row0 + row] = acc[m][chunk][l];
                    }
                }
            }
        }
    }
}

static void hot_batch_launch_serial(const ggml_internal_hot_batch_call & call, const hot_batch_workspace & w,
        const uint8_t * up, const uint8_t * down, cudaStream_t stream) {
    hot_batch_quantize_x<<<call.n_tokens, 256, 0, stream>>>(call.x, w.x_q, w.x_d);
    hot_batch_kernel_args a = {};
    a.up         = up;
    a.down       = down;
    a.pairs      = w.pairs;
    a.jobs       = w.jobs;
    a.x_q        = w.x_q;
    a.x_d        = w.x_d;
    a.h_q        = w.h_q;
    a.h_d        = w.h_d;
    a.out        = w.out[0];
    a.n_jobs     = call.n_jobs;
    a.limit      = call.limit;
    const int n_pass = (call.n_pairs + HOT_BATCH_PASS_PAIRS - 1)/HOT_BATCH_PASS_PAIRS;
    for (int p = 0; p < n_pass; ++p) {
        const int start = p*HOT_BATCH_PASS_PAIRS;
        a.pass_start = start;
        a.pass_count = call.n_pairs - start < HOT_BATCH_PASS_PAIRS ? call.n_pairs - start : HOT_BATCH_PASS_PAIRS;
        hot_batch_up  <<<dim3(HOT_N_FF/32/HOT_BATCH_WARPS, call.n_jobs), dim3(32, HOT_BATCH_WARPS), 0, stream>>>(a);
        hot_batch_down<<<dim3(HOT_N_EMBD/32/HOT_BATCH_WARPS, call.n_jobs), dim3(32, HOT_BATCH_WARPS), 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(call.y + (size_t) start*HOT_N_EMBD, a.out,
            (size_t) a.pass_count*HOT_N_EMBD*sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
}

// Z6 (L101): the copy stream and the events are kept per device and reused between calls, instead of
// being created and destroyed at every call.
struct hot_batch_device_objects {
    std::mutex mutex;
    cudaStream_t copy_stream = nullptr;
    std::vector<cudaEvent_t> computed, copied;
};

static hot_batch_device_objects hot_batch_objects_per_device[64];

static hot_batch_device_objects & hot_batch_objects() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    return hot_batch_objects_per_device[dev < 64 ? dev : 63];
}

static void hot_batch_launch(const ggml_internal_hot_batch_call & call, const hot_batch_workspace & w,
        const uint8_t * up, const uint8_t * down, cudaStream_t stream) {
    CUDA_CHECK(cudaMemcpyAsync(w.pairs, call.pairs, (size_t) call.n_pairs*sizeof(int32_t), cudaMemcpyDefault, stream));
    CUDA_CHECK(cudaMemcpyAsync(w.jobs, call.jobs, (size_t) 3*call.n_jobs*sizeof(int32_t), cudaMemcpyDefault, stream));

    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) {
        hot_batch_launch_serial(call, w, up, down, stream);
        return;
    }

    const int n_pass = (call.n_pairs + HOT_BATCH_PASS_PAIRS - 1)/HOT_BATCH_PASS_PAIRS;
    hot_batch_device_objects & objects = hot_batch_objects();
    std::lock_guard<std::mutex> lock(objects.mutex);
    if (objects.copy_stream == nullptr) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&objects.copy_stream, cudaStreamNonBlocking));
    }
    while ((int) objects.computed.size() < n_pass) {
        cudaEvent_t computed = nullptr, copied = nullptr;
        CUDA_CHECK(cudaEventCreateWithFlags(&computed, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming));
        objects.computed.push_back(computed);
        objects.copied.push_back(copied);
    }
    cudaStream_t copy_stream = objects.copy_stream;
    cudaEvent_t * computed = objects.computed.data();
    cudaEvent_t * copied   = objects.copied.data();

    hot_batch_quantize_x<<<call.n_tokens, 256, 0, stream>>>(call.x, w.x_q, w.x_d);
    hot_batch_kernel_args a = {};
    a.up         = up;
    a.down       = down;
    a.pairs      = w.pairs;
    a.jobs       = w.jobs;
    a.x_q        = w.x_q;
    a.x_d        = w.x_d;
    a.h_q        = w.h_q;
    a.h_d        = w.h_d;
    a.n_jobs     = call.n_jobs;
    a.limit      = call.limit;
    for (int p = 0; p < n_pass; ++p) {
        if (p >= 2) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, copied[p - 2], 0));
        }
        const int start = p*HOT_BATCH_PASS_PAIRS;
        a.pass_start = start;
        a.pass_count = call.n_pairs - start < HOT_BATCH_PASS_PAIRS ? call.n_pairs - start : HOT_BATCH_PASS_PAIRS;
        a.out = w.out[p%2];
        hot_batch_up  <<<dim3(HOT_N_FF/32/HOT_BATCH_WARPS, call.n_jobs), dim3(32, HOT_BATCH_WARPS), 0, stream>>>(a);
        hot_batch_down<<<dim3(HOT_N_EMBD/32/HOT_BATCH_WARPS, call.n_jobs), dim3(32, HOT_BATCH_WARPS), 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(computed[p], stream));
        CUDA_CHECK(cudaStreamWaitEvent(copy_stream, computed[p], 0));
        CUDA_CHECK(cudaMemcpyAsync(call.y + (size_t) start*HOT_N_EMBD, a.out,
            (size_t) a.pass_count*HOT_N_EMBD*sizeof(float), cudaMemcpyDeviceToHost, copy_stream));
        CUDA_CHECK(cudaEventRecord(copied[p], copy_stream));
    }
    CUDA_CHECK(cudaStreamWaitEvent(stream, copied[n_pass - 1], 0));
}
