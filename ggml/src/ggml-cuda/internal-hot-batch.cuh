#pragma once

// Hot expert batches use the same weight format as internal-hot.cuh.
// The call structure is in host memory. The input and result are mapped host
// memory; pairs and jobs are copied to the device before the kernels start.

#include "common.cuh"
#include "internal-hot.cuh"
#include "mma.cuh"

#include <cstddef>
#include <cstdint>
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

__constant__ int8_t hot_batch_lut[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

static __device__ __forceinline__ uint32_t hot_batch_up_word(const uint8_t * row, const int word) {
    const uint16_t v = *(const uint16_t *) (row + 2*word);
    uint32_t res = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int code = (v >> (4*j)) & 0xf;
        res |= (uint32_t) (uint8_t) hot_batch_lut[code] << (8*j);
    }
    return res;
}

static __device__ __forceinline__ uint32_t hot_batch_down_word(const uint8_t * codes, const int b, const int row, const int word) {
    uint32_t res = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = b*32 + 4*word + j;
        const uint8_t v = codes[(size_t) col*(HOT_N_EMBD/2) + row/2];
        const int code = (v >> (4*(row%2))) & 0xf;
        res |= (uint32_t) (uint8_t) hot_batch_lut[code] << (8*j);
    }
    return res;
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
    float scale[HOT_BATCH_WARPS][32];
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

        for (int b = 0; b < HOT_N_EMBD/32; ++b) {
            ggml_cuda_mma::tile<16, 8, int> aa[2];
            const int r = lane/4;
            const int word = lane%4;
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const uint8_t * row = w + b*32*16 + (m*16 + r)*16;
                aa[m].x[0] = hot_batch_up_word(row, word);
                aa[m].x[1] = hot_batch_up_word(row + 8*16, word);
                aa[m].x[2] = hot_batch_up_word(row, word + 4);
                aa[m].x[3] = hot_batch_up_word(row + 8*16, word + 4);
            }
            const int e = w[(HOT_N_EMBD/32)*32*16 + b*32 + lane];
            sh.scale[warp][lane] = __int_as_float((int) (e << 23));
            __syncwarp();

#pragma unroll
            for (int chunk = 0; chunk < 8; ++chunk) {
                const int c0 = chunk*8;
                if (c0 >= n) {
                    break;
                }
                ggml_cuda_mma::tile<16, 8, int> cc[2];
                ggml_cuda_mma::tile<8, 8, int> bb;
                const int t = lane/4;
                const int k = lane%4;
                if (c0 + t < n) {
                    const int token = a.pairs[first + c0 + t];
                    const int32_t * src = (const int32_t *) a.x_q + (size_t) token*(HOT_N_EMBD/4) + b*8 + k;
                    bb.x[0] = src[0];
                    bb.x[1] = src[4];
                } else {
                    bb.x[0] = 0;
                    bb.x[1] = 0;
                }
                ggml_cuda_mma::mma(cc[0], aa[0], bb);
                ggml_cuda_mma::mma(cc[1], aa[1], bb);
#pragma unroll
                for (int m = 0; m < 2; ++m) {
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const int row = m*16 + cc[m].get_i(l);
                        const int col = cc[m].get_j(l);
                        if (c0 + col < n) {
                            const int token = a.pairs[first + c0 + col];
                            const float d = a.x_d[token*(HOT_N_EMBD/32) + b];
                            acc[m][chunk][l] = __fmaf_rn(
                                __fmul_rn((float) cc[m].x[l], d), sh.scale[warp][row], acc[m][chunk][l]);
                        }
                    }
                }
                __syncwarp();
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
    float scale[HOT_BATCH_WARPS][32];
};

// Down is dense. Decode the column-major weights directly into MMA fragments.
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

        for (int b = 0; b < HOT_N_FF/32; ++b) {
            ggml_cuda_mma::tile<16, 8, int> aa[2];
            const int r = lane/4;
            const int word = lane%4;
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int row = row0 + m*16 + r;
                aa[m].x[0] = hot_batch_down_word(codes, b, row, word);
                aa[m].x[1] = hot_batch_down_word(codes, b, row + 8, word);
                aa[m].x[2] = hot_batch_down_word(codes, b, row, word + 4);
                aa[m].x[3] = hot_batch_down_word(codes, b, row + 8, word + 4);
            }
            const int e = exps[b*HOT_N_EMBD + row0 + lane];
            sh.scale[warp][lane] = __int_as_float((int) (e << 23));
            __syncwarp();

#pragma unroll
            for (int chunk = 0; chunk < 8; ++chunk) {
                const int c0 = chunk*8;
                if (c0 >= n) {
                    break;
                }
                ggml_cuda_mma::tile<16, 8, int> cc[2];
                ggml_cuda_mma::tile<8, 8, int> bb;
                const int t = lane/4;
                const int k = lane%4;
                if (c0 + t < n) {
                    const int local = first - a.pass_start + c0 + t;
                    const int32_t * src = (const int32_t *) a.h_q + (size_t) local*(HOT_N_FF/4) + b*8 + k;
                    bb.x[0] = src[0];
                    bb.x[1] = src[4];
                } else {
                    bb.x[0] = 0;
                    bb.x[1] = 0;
                }
                ggml_cuda_mma::mma(cc[0], aa[0], bb);
                ggml_cuda_mma::mma(cc[1], aa[1], bb);
#pragma unroll
                for (int m = 0; m < 2; ++m) {
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const int row = m*16 + cc[m].get_i(l);
                        const int col = cc[m].get_j(l);
                        if (c0 + col < n) {
                            const int local = first - a.pass_start + c0 + col;
                            const float d = a.h_d[local*(HOT_N_FF/32) + b];
                            acc[m][chunk][l] = __fmaf_rn(
                                __fmul_rn((float) cc[m].x[l], d), sh.scale[warp][row], acc[m][chunk][l]);
                        }
                    }
                }
                __syncwarp();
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
                        const int local = first - a.pass_start + chunk*8 + col;
                        a.out[(size_t) local*HOT_N_EMBD + row0 + row] = acc[m][chunk][l];
                    }
                }
            }
        }
        __syncwarp();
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
    cudaStream_t copy_stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
    std::vector<cudaEvent_t> computed(n_pass, nullptr), copied(n_pass, nullptr);
    for (int p = 0; p < n_pass; ++p) {
        CUDA_CHECK(cudaEventCreateWithFlags(&computed[p], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&copied[p], cudaEventDisableTiming));
    }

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
    for (int p = 0; p < n_pass; ++p) {
        CUDA_CHECK(cudaEventDestroy(computed[p]));
        CUDA_CHECK(cudaEventDestroy(copied[p]));
    }
    CUDA_CHECK(cudaStreamDestroy(copy_stream));
}
