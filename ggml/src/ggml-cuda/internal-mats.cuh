#pragma once

// Z6 (L61): ggml_internal_mul_mats: the products of up to 8 weights and the same input, for a few tokens, in one kernel. A kernel for each of them ends with
// the last blocks on a device that is already half empty and the next one starts with an empty one: 2 to 5 us, as much as the smaller products need
// Every row is computed as in mul_mat_vec_q (Q8_0) or in mul_mat_vec_f (BF16, F32), with the same order and roundings: the values do not change
//
// args: x F32 [n_cols, n_tokens], then the weights [n_cols, n_rows]: Q8_0, BF16 or F32 (read as BF16 if they have a twin, see ggml_cuda_internal_bf16_twin)
// result: F32 [n]: the products [n_rows, n_tokens] one after the other
//
// Z6 (L74): two devices that compute parts of the same layer (see ggml_internal_peer_put) spend 25 to 35 us of each layer in the messages, with nothing else to
// do. Here a message goes while its rows are computed, and the other device takes it while it computes its own ones
// params: address of the message (int64) or 0; int32: 1 = sends the result, of one Q8_0 matrix with a multiple of 32 rows, 2 = receives rows of another
//         device: they go after those of the first weights and before those of the second ones, all in one matrix; int32: 1 = x has the Q8_1 rows of the
//         input, as F32 [n_cols/32*9, n_tokens], for Q8_0 weights only
// the message is an array of int64 in host memory: [0] address of the rows in host memory, F32 [n_rows, n_tokens], [1] address of the signals, a uint32_t for each
//         MATS_CHUNK rows, 64 bytes one after the other, [2] address of late (see ggml_internal_peer_get), [3] state of this device (see
//         ggml_internal_peer_put), [4] n_rows, [5] to send: address in device memory of n_rows/32 + chunks + 1 int32_t, zeros at first
//
// Z6 (L75): the experts that the host computes come after its function has returned, and this device has nothing else to do in the meantime: 4 = the op also
// takes them and sums them, while it computes its products
// args after the weights: the result of the ggml_internal_host_call, then the weights of the experts F32 [1, n_used, n_tokens]; more args are not read
// params: int32 4, 5: address of the rows in the host memory, F32 [n, n_used, n_tokens], or 0 in a graph that is only measured; 6, 7: the helper of the call or 0
//         (see ggml_cuda_internal_helper)
// result: after the products, the sum of the rows of each token times their weights F32 [n, n_tokens], with the roundings of moe_weighted_reduction

#include "fusion.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"

#include <cstdint>

#define MATS_MAX        8
#define MATS_MAX_TOKENS 4
#define MATS_WARPS      4                               // of a block, as calc_nwarps of mul_mat_vec_q for Q8_0 and up to 4 tokens
#define MATS_THREADS    (MATS_WARPS*WARP_SIZE)
#define MATS_ROWS       2                               // of Q8_0 weights for each block, one for the other types
#define MATS_F_WARPS    8                               // mul_mat_vec_f has blocks of 8 warps if the columns are a multiple of 512, here each warp does the work of two
#define MATS_F_COLS     (2*MATS_F_WARPS*WARP_SIZE)
#define MATS_GROUP      32                              // rows that go to the host memory together
#define MATS_CHUNK      1024                            // rows with a signal
#define MATS_SIGNAL     16                              // distance of the signals, in uint32_t
#define MATS_MAX_USED   10                              // experts of a token

struct mats_part {
    const void * w;
    float      * dst;
    int          block0; // the first block of the part
    int          n_rows;
    int          type;   // ggml_type
    int          stride; // from a token to the next one in dst
};

struct mats_args {
    const float      * x;
    const block_q8_1 * q;      // the same as Q8_1
    int                n_parts;
    int                n_cols;
    mats_part          parts[MATS_MAX];
};

// a message, see above
struct mats_message {
    float    * host;
    uint32_t * signals;
    uint32_t * late;
    int32_t  * state;
    int32_t  * count;    // sent: blocks that are done for each group, groups for each chunk, chunks
    float    * dst;      // received: the rows of the first token
    int        stride;   // received: from a token to the next one
    int        n_rows;
    int        n_chunks;
};

// Z6 (L75)
struct mats_sum {
    const float2 * rows;
    const float  * weights;
    float2       * dst;
    int            n_cols2;  // of a row, in float2
    int            n_used;
    int            n_blocks; // 0: none
    host_signals * signals;
    uint32_t     * state;
    host_helper    helper;
};

// table: the row of the weights for each one of the part, or nullptr
template <int n_tokens>
static __device__ __forceinline__ void mats_rows_q8_0(const mats_args & a, const mats_part & p, const int row0, const int32_t * table = nullptr) {
    __shared__ float sh[MATS_WARPS - 1][n_tokens][MATS_ROWS][WARP_SIZE];

    const int warp  = threadIdx.x/WARP_SIZE;
    const int lane  = threadIdx.x%WARP_SIZE;
    const int n_bl  = a.n_cols/QK8_0; // of a row
    const int kqs   = VDR_Q8_0_Q8_1_MMVQ*(threadIdx.x%(QI8_0/VDR_Q8_0_Q8_1_MMVQ));
    constexpr int blocks_per_iter = VDR_Q8_0_Q8_1_MMVQ*MATS_THREADS/QI8_0;

    int row[MATS_ROWS];
#pragma unroll
    for (int i = 0; i < MATS_ROWS; ++i) {
        row[i] = table != nullptr ? table[row0 + i] : row0 + i;
    }

    float sum[n_tokens][MATS_ROWS] = {{0.0f}};
    for (int kb = threadIdx.x/(QI8_0/VDR_Q8_0_Q8_1_MMVQ); kb < n_bl; kb += blocks_per_iter) {
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
#pragma unroll
            for (int i = 0; i < MATS_ROWS; ++i) {
                sum[t][i] += vec_dot_q8_0_q8_1(p.w, &a.q[t*n_bl + kb], row[i]*n_bl + kb, kqs);
            }
        }
    }

    if (warp > 0) {
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
#pragma unroll
            for (int i = 0; i < MATS_ROWS; ++i) {
                sh[warp - 1][t][i][lane] = sum[t][i];
            }
        }
    }
    __syncthreads();
    if (warp > 0) {
        return;
    }
#pragma unroll
    for (int t = 0; t < n_tokens; ++t) {
#pragma unroll
        for (int i = 0; i < MATS_ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < MATS_WARPS - 1; ++l) {
                sum[t][i] += sh[l][t][i][lane];
            }
            sum[t][i] = warp_reduce_sum<WARP_SIZE>(sum[t][i]);
            if (lane == i && row0 + i < p.n_rows) {
                p.dst[t*p.stride + row0 + i] = sum[t][i];
            }
        }
    }
}

template <int n_tokens, typename T2>
static __device__ __forceinline__ void mats_row_f(const mats_args & a, const mats_part & p, const int row) {
    __shared__ float sh[n_tokens][MATS_F_WARPS];
    static_assert(MATS_F_WARPS == 2*MATS_WARPS, "each warp does the work of two");

    const int warp    = threadIdx.x/WARP_SIZE;
    const int lane    = threadIdx.x%WARP_SIZE;
    const int n_cols2 = a.n_cols/2;

    const T2     * w = (const T2 *) p.w + (int64_t) row*n_cols2;
    const float2 * x = (const float2 *) a.x;

    float sum[2][n_tokens] = {{0.0f}};
    for (int c0 = threadIdx.x; c0 < n_cols2; c0 += 2*MATS_THREADS) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int    c = c0 + h*MATS_THREADS;
            const float2 v = ggml_cuda_cast<float2>(w[c]);
#pragma unroll
            for (int t = 0; t < n_tokens; ++t) {
                const float2 y = x[t*n_cols2 + c];
                ggml_cuda_mad(sum[h][t], v.x, y.x);
                ggml_cuda_mad(sum[h][t], v.y, y.y);
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int t = 0; t < n_tokens; ++t) {
            sum[h][t] = warp_reduce_sum<WARP_SIZE>(sum[h][t]);
            if (lane == 0) {
                sh[t][h*MATS_WARPS + warp] = sum[h][t];
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < n_tokens) {
        // the reduction over the 8 warps and 24 zeros
        const float * s = sh[threadIdx.x];
        float r[MATS_F_WARPS];
#pragma unroll
        for (int i = 0; i < MATS_F_WARPS; ++i) {
            r[i] = __fadd_rn(s[i], 0.0f);
        }
#pragma unroll
        for (int n = MATS_F_WARPS/2; n > 0; n /= 2) {
#pragma unroll
            for (int i = 0; i < n; ++i) {
                r[i] = __fadd_rn(r[i], r[i + n]);
            }
        }
        p.dst[threadIdx.x*p.stride + row] = r[0];
    }
}

template <int n_tokens>
static __device__ __forceinline__ void mats_block(const mats_args & a, const int block) {
    int i = 0;
    while (i + 1 < a.n_parts && block >= a.parts[i + 1].block0) {
        ++i;
    }
    const mats_part p = a.parts[i];
    const int       b = block - p.block0;
    if (p.type == GGML_TYPE_Q8_0) {
        mats_rows_q8_0<n_tokens>(a, p, MATS_ROWS*b);
    } else if (p.type == GGML_TYPE_BF16) {
        mats_row_f<n_tokens, nv_bfloat162>(a, p, b);
    } else {
        mats_row_f<n_tokens, float2>(a, p, b);
    }
}

template <int n_tokens>
static __global__ void mul_mats(const mats_args a) {
    ggml_cuda_pdl_sync();
    mats_block<n_tokens>(a, blockIdx.x);
}

// the last block of a group sends its rows, the last one of a chunk its signal
template <int n_tokens>
static __global__ void mul_mats_send(const mats_args a, const mats_message m) {
    const mats_part & p    = a.parts[0];
    const int         row0 = MATS_ROWS*(int) blockIdx.x;
    mats_rows_q8_0<n_tokens>(a, p, row0);
    if (threadIdx.x >= WARP_SIZE) {
        return;
    }
    const int lane  = threadIdx.x;
    const int group = row0/MATS_GROUP;
    __threadfence(); // the rows, for the block that sends them
    int last = 0;
    if (lane == 0) {
        last = atomicAdd(&m.count[group], 1) == MATS_GROUP/MATS_ROWS - 1;
    }
    if (__shfl_sync(0xffffffff, last, 0) == 0) {
        return;
    }
    const int row = group*MATS_GROUP + lane;
    float v[n_tokens];
#pragma unroll
    for (int t = 0; t < n_tokens; ++t) {
        v[t] = *(const volatile float *) &p.dst[t*p.stride + row];
    }
#pragma unroll
    for (int t = 0; t < n_tokens; ++t) {
        m.host[t*m.n_rows + row] = v[t];
    }
    __threadfence_system();
    __syncwarp();
    if (lane > 0) {
        return;
    }
    m.count[group] = 0;
    int32_t * count = m.count + m.n_rows/MATS_GROUP;
    const int chunk = group/(MATS_CHUNK/MATS_GROUP);
    const int rows  = m.n_rows - chunk*MATS_CHUNK;
    if (atomicAdd(&count[chunk], 1) == (rows < MATS_CHUNK ? rows : MATS_CHUNK)/MATS_GROUP - 1) {
        count[chunk] = 0;
        const int32_t n = *(volatile int32_t *) &m.state[0] + 1;
        __threadfence_system(); // the signal comes after the rows of all the groups
        *(volatile uint32_t *) &m.signals[chunk*MATS_SIGNAL] = (uint32_t) n;
        if (atomicAdd(&count[m.n_chunks], 1) == m.n_chunks - 1) {
            count[m.n_chunks] = 0;
            m.state[0]        = n;
        }
    }
}

// the rows of a chunk of the other device
template <int n_tokens>
static __device__ __forceinline__ void mats_receive(const mats_message & m, const int chunk) {
    if (threadIdx.x == 0) {
        const uint32_t n = *(volatile uint32_t *) &m.state[0];
        const volatile uint32_t * seen = &m.signals[chunk*MATS_SIGNAL];
        const long long t0 = clock64();
        while ((int32_t) (*seen - n) < 0) {
            const long long dt = clock64() - t0;
            if (dt > CUDA_HOST_SIGNAL_CYCLES || (dt > (1ll << 26) && *(volatile uint32_t *) m.late != 0)) {
                *(volatile uint32_t *) m.late = n;
                break;
            }
        }
        __threadfence_system(); // the reads after this one see what the other device wrote before its signal
    }
    __syncthreads();

    constexpr int n4 = MATS_CHUNK/4/MATS_THREADS; // float4 of a token for each thread
    float4 v[n_tokens][n4];
#pragma unroll
    for (int t = 0; t < n_tokens; ++t) {
#pragma unroll
        for (int k = 0; k < n4; ++k) {
            const int i = chunk*(MATS_CHUNK/4) + k*MATS_THREADS + threadIdx.x;
            if (4*i < m.n_rows) {
                v[t][k] = ((const float4 *) (m.host + t*m.n_rows))[i];
            }
        }
    }
#pragma unroll
    for (int t = 0; t < n_tokens; ++t) {
#pragma unroll
        for (int k = 0; k < n4; ++k) {
            const int i = chunk*(MATS_CHUNK/4) + k*MATS_THREADS + threadIdx.x;
            if (4*i < m.n_rows) {
                ((float4 *) (m.dst + t*m.stride))[i] = v[t][k];
            }
        }
    }
}

// some of the columns of the rows of the experts
template <int n_tokens>
static __device__ __forceinline__ void mats_sum_rows(const mats_sum & s, const int block) {
    host_signal_wait(s.signals, s.state, true, s.helper);

    const int i = block*MATS_THREADS + threadIdx.x;
    const int t = i/s.n_cols2;
    if (t >= n_tokens) {
        return;
    }
    const int      c = i - t*s.n_cols2;
    const float2 * x = s.rows + t*s.n_used*s.n_cols2 + c;
    // all the reads first: each of them takes about 1 us
    float2 v[MATS_MAX_USED];
#pragma unroll
    for (int e = 0; e < MATS_MAX_USED; ++e) {
        v[e] = e < s.n_used ? x[e*s.n_cols2] : make_float2(0.0f, 0.0f);
    }
    const float * w = s.weights + t*s.n_used;
    float2 sum = { __fmul_rn(v[0].x, w[0]), __fmul_rn(v[0].y, w[0]) };
#pragma unroll
    for (int e = 1; e < MATS_MAX_USED; ++e) {
        if (e < s.n_used) {
            const float we = w[e];
            sum.x = __fmaf_rn(v[e].x, we, sum.x);
            sum.y = __fmaf_rn(v[e].y, we, sum.y);
        }
    }
    s.dst[i] = sum;
}

// some blocks wait for the other device or for the host, none for a block of this kernel: that would not be safe
// the block every*(i + 1) - 1 does the service i
template <int n_tokens>
static __global__ void mul_mats_serve(const mats_args a, const mats_message m, const mats_sum s, const int every) {
    const int block      = blockIdx.x;
    const int i          = block/every;
    const int n_services = m.n_chunks + s.n_blocks;
    if (i >= n_services || block % every != every - 1) {
        mats_block<n_tokens>(a, block - (i < n_services ? i : n_services));
    } else if (i < s.n_blocks) {
        mats_sum_rows<n_tokens>(s, i);
    } else {
        mats_receive<n_tokens>(m, i - s.n_blocks);
    }
}

// Z6 (L64): ggml_internal_mul_mat_rows: some rows of the product of Q8_0 weights and the input of a few tokens, with the values of mul_mats
// args: x F32 [n_cols, n_tokens], w Q8_0 [n_cols, n_rows], rows I32 [n], n a multiple of MATS_ROWS: the row of w for each one of the result
// result: F32 [n, n_tokens]
template <int n_tokens>
static __global__ void mul_mat_rows(const mats_args a, const int32_t * rows) {
    ggml_cuda_pdl_sync();
    mats_rows_q8_0<n_tokens>(a, a.parts[0], MATS_ROWS*(int) blockIdx.x, rows);
}

static bool mats_input_supported(const ggml_tensor * x) {
    return x != nullptr && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[0] % MATRIX_ROW_PADDING == 0 && x->ne[1] <= MATS_MAX_TOKENS && ggml_nrows(x) == x->ne[1];
}

// the input as Q8_1, buf is for it if no other node has it
static const block_q8_1 * mats_input_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * x, ggml_cuda_pool_alloc<char> & buf) {
    // [TAG_CONVERT_SCRATCH] as in ggml_cuda_mul_mat_vec_q
    const block_q8_1 * res = (const block_q8_1 *) ggml_cuda_convert_lookup(ctx, x, GGML_TYPE_Q8_1);
    if (res == nullptr) {
        const int64_t n_cols = x->ne[0];
        const int64_t n      = ggml_nelements(x);
        buf.alloc(n/QK8_1*sizeof(block_q8_1));
        quantize_row_q8_1_cuda(x->data, x->type, buf.get(), n_cols, n_cols, n, n, n_cols, x->ne[1], 1, 1, ctx.stream());
        res = (const block_q8_1 *) buf.get();
    }
    return res;
}

static bool ggml_cuda_internal_mul_mat_rows_supported(const ggml_tensor * op) {
    const ggml_tensor * x    = op->src[0];
    const ggml_tensor * w    = op->src[1];
    const ggml_tensor * rows = op->src[2];
    if (!mats_input_supported(x) || w == nullptr || rows == nullptr) {
        return false;
    }
    const int64_t n = ggml_nelements(rows);
    return w->type == GGML_TYPE_Q8_0 && w->ne[0] == x->ne[0] && ggml_nrows(w) == w->ne[1] && ggml_is_contiguous(w) && rows->type == GGML_TYPE_I32 && ggml_is_contiguous(rows) &&
        n % MATS_ROWS == 0 && op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) && op->ne[0] == n && ggml_nelements(op) == n*x->ne[1];
}

static void ggml_cuda_internal_mul_mat_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x    = dst->src[0];
    const int32_t     * rows = (const int32_t *) dst->src[2]->data;

    ggml_cuda_pool_alloc<char> buf(ctx.pool());
    mats_args a = {};
    a.x        = (const float *) x->data;
    a.q        = mats_input_q8_1(ctx, x, buf);
    a.n_parts  = 1;
    a.n_cols   = x->ne[0];
    a.parts[0] = { dst->src[1]->data, (float *) dst->data, 0, (int) dst->ne[0], GGML_TYPE_Q8_0, (int) dst->ne[0] };

    const ggml_cuda_kernel_launch_params launch(dim3(dst->ne[0]/MATS_ROWS, 1, 1), dim3(MATS_THREADS, 1, 1), 0, ctx.stream());
    switch (x->ne[1]) {
        case 1: ggml_cuda_kernel_launch(mul_mat_rows<1>, launch, a, rows); break;
        case 2: ggml_cuda_kernel_launch(mul_mat_rows<2>, launch, a, rows); break;
        case 3: ggml_cuda_kernel_launch(mul_mat_rows<3>, launch, a, rows); break;
        case 4: ggml_cuda_kernel_launch(mul_mat_rows<4>, launch, a, rows); break;
        default: GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
}

enum mats_mode { MATS_PLAIN = 0, MATS_SEND = 1, MATS_RECEIVE = 2, MATS_SUM = 4 };

// the weights of the op, before the other args
static int mats_n_weights(const ggml_tensor * op) {
    int n = 0;
    while (n + 1 < GGML_MAX_SRC && op->src[n + 1] != nullptr && op->src[n + 1]->type != GGML_TYPE_I32) {
        ++n;
    }
    return n;
}

static bool ggml_cuda_internal_mul_mats_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    if (x == nullptr || op->src[1] == nullptr) {
        return false;
    }
    const int64_t * message = (const int64_t *) ggml_cuda_internal_address(op, 0);
    const int       mode    = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 2) & ~MATS_SUM;
    const bool      sum     = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 2) & MATS_SUM;
    const bool      x_q8_1  = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 3) != 0;
    const int64_t   n_cols  = op->src[1]->ne[0];
    const int       n_w     = mats_n_weights(op);
    if (x_q8_1 ? x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || n_cols % QK8_1 != 0 || x->ne[0] != n_cols/QK8_1*9 || x->ne[1] > MATS_MAX_TOKENS || ggml_nrows(x) != x->ne[1] :
            !mats_input_supported(x) || x->ne[0] != n_cols) {
        return false;
    }
    int64_t n_rows = 0;
    for (int i = 1; i <= n_w; ++i) {
        const ggml_tensor * w = op->src[i];
        if (i > MATS_MAX || w->ne[0] != n_cols || ggml_nrows(w) != w->ne[1] || !ggml_is_contiguous(w) ||
                (w->type != GGML_TYPE_Q8_0 && w->type != GGML_TYPE_BF16 && w->type != GGML_TYPE_F32) ||
                (w->type != GGML_TYPE_Q8_0 && (x_q8_1 || w->ne[0] % MATS_F_COLS != 0))) {
            return false;
        }
        n_rows += w->ne[1];
    }
    if (mode != MATS_PLAIN) {
        if (message == nullptr || !ggml_cuda_internal_host_mapped((const void *) message[0]) || !ggml_cuda_internal_host_mapped((const void *) message[1]) ||
                !ggml_cuda_internal_host_mapped((const void *) message[2]) || message[0] % sizeof(float4) != 0 || message[3] == 0 || message[4] <= 0 || message[4] % MATS_GROUP != 0) {
            return false;
        }
        if (mode == MATS_SEND && (n_w != 1 || sum || op->src[1]->type != GGML_TYPE_Q8_0 || message[4] != n_rows || message[5] == 0)) {
            return false;
        }
        if (mode == MATS_RECEIVE && (n_w < 2 || op->src[1]->ne[1] % 4 != 0 || op->src[2]->ne[1] % 4 != 0)) {
            return false;
        }
        n_rows += mode == MATS_RECEIVE ? message[4] : 0;
    }
    if (sum) {
        const ggml_tensor * ticket  = n_w + 2 < GGML_MAX_SRC ? op->src[n_w + 1] : nullptr;
        const ggml_tensor * weights = n_w + 2 < GGML_MAX_SRC ? op->src[n_w + 2] : nullptr;
        const int64_t       n       = ggml_nelements(op)/x->ne[1] - n_rows;
        const void *        host    = ggml_cuda_internal_address(op, 2);
        return n > 0 && n % 4 == 0 && n_rows % 4 == 0 && ticket != nullptr && ggml_nelements(ticket) == 1 && weights != nullptr && weights->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(weights) && weights->ne[0] == 1 && weights->ne[1] <= MATS_MAX_USED && weights->ne[2] == x->ne[1] && weights->ne[3] == 1 &&
            (host == nullptr || ((uintptr_t) host % 16 == 0 && ggml_cuda_internal_host_mapped(host))) &&
            op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) && ggml_nelements(op) == (n_rows + n)*x->ne[1];
    }
    return op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) && ggml_nelements(op) == n_rows*x->ne[1];
}

static void ggml_cuda_internal_mul_mats(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x        = dst->src[0];
    const int64_t       n_tokens = x->ne[1];
    cudaStream_t        stream   = ctx.stream();

    const int  mode   = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 2) & ~MATS_SUM;
    const bool sum    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 2) & MATS_SUM;
    const bool x_q8_1 = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 3) != 0;
    const int  n_w    = mats_n_weights(dst);

    mats_message m = {};
    if (mode != MATS_PLAIN) {
        const int64_t * data = (const int64_t *) ggml_cuda_internal_address(dst, 0);
        m.host     = (float *)    data[0];
        m.signals  = (uint32_t *) data[1];
        m.late     = (uint32_t *) data[2];
        m.state    = (int32_t *)  data[3];
        m.n_rows   = (int)        data[4];
        m.count    = (int32_t *)  data[5];
        m.n_chunks = (m.n_rows + MATS_CHUNK - 1)/MATS_CHUNK;
    }

    mats_args a = {};
    a.x      = (const float *) x->data;
    a.n_cols = dst->src[1]->ne[0];
    int     n_blocks = 0;
    int64_t n_rows   = 0;
    bool    q8_0     = false;
    // received rows: one matrix for the first two weights and the message
    const int64_t n_joined = mode == MATS_RECEIVE ? dst->src[1]->ne[1] + m.n_rows + dst->src[2]->ne[1] : 0;
    for (int i = 1; i <= n_w; ++i) {
        const ggml_tensor * w = dst->src[i];
        mats_part & p = a.parts[a.n_parts++];
        p.w      = w->data;
        p.type   = w->type;
        p.block0 = n_blocks;
        p.n_rows = w->ne[1];
        p.stride = w->ne[1];
        if (i <= 2 && mode == MATS_RECEIVE) {
            p.stride = n_joined;
            p.dst    = (float *) dst->data + n_rows;
            if (i == 1) {
                m.dst    = p.dst + p.n_rows;
                m.stride = n_joined;
                n_rows  += m.n_rows;
            }
        } else {
            p.dst = (float *) dst->data + n_rows*n_tokens;
        }
        if (w->type == GGML_TYPE_F32) {
            if (const void * twin = ggml_cuda_internal_bf16_twin(ctx, w)) { // Z6 (L36)
                p.w    = twin;
                p.type = GGML_TYPE_BF16;
            }
        }
        n_rows   += p.n_rows;
        n_blocks += w->type == GGML_TYPE_Q8_0 ? (p.n_rows + MATS_ROWS - 1)/MATS_ROWS : p.n_rows;
        q8_0      = q8_0 || w->type == GGML_TYPE_Q8_0;
    }

    ggml_cuda_pool_alloc<char> buf(ctx.pool());
    if (x_q8_1) {
        a.q = (const block_q8_1 *) x->data;
    } else if (q8_0) {
        a.q = mats_input_q8_1(ctx, x, buf);
    }

    if (mode == MATS_SEND) {
        const ggml_cuda_kernel_launch_params launch(dim3(n_blocks, 1, 1), dim3(MATS_THREADS, 1, 1), 0, stream);
        switch (n_tokens) {
            case 1: ggml_cuda_kernel_launch(mul_mats_send<1>, launch, a, m); break;
            case 2: ggml_cuda_kernel_launch(mul_mats_send<2>, launch, a, m); break;
            case 3: ggml_cuda_kernel_launch(mul_mats_send<3>, launch, a, m); break;
            case 4: ggml_cuda_kernel_launch(mul_mats_send<4>, launch, a, m); break;
            default: GGML_ABORT("fatal error");
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (mode == MATS_RECEIVE || sum) {
        GGML_ASSERT((uintptr_t) m.dst % sizeof(float4) == 0 && m.stride % 4 == 0);
        mats_sum s = {};
        if (sum) {
            const ggml_tensor * weights = dst->src[n_w + 2];
            s.rows     = (const float2 *) ggml_cuda_internal_address(dst, 2);
            s.weights  = (const float *) weights->data;
            s.dst      = (float2 *) ((float *) dst->data + n_rows*n_tokens);
            s.n_cols2  = (ggml_nelements(dst)/n_tokens - n_rows)/2;
            s.n_used   = weights->ne[1];
            s.n_blocks = (s.n_cols2*n_tokens + MATS_THREADS - 1)/MATS_THREADS;
            s.signals  = ctx.internal_async->signals;
            s.state    = ctx.internal_async->signals_state;
            s.helper   = ggml_cuda_internal_helper(dst, 3);
            GGML_ASSERT(s.rows != nullptr && s.signals != nullptr && "the sum of the experts needs GGML_Z6_HOST_SEGNALI=1");
        }
        const int n_services = m.n_chunks + s.n_blocks;
        n_blocks += n_services;
        // a block that waits takes little from the others, one that comes late makes the kernel longer. The chunks come one after the other, the experts together
        const int every = std::max(1, (mode == MATS_RECEIVE ? n_blocks*3/4 : n_blocks/4)/n_services);
        const ggml_cuda_kernel_launch_params launch(dim3(n_blocks, 1, 1), dim3(MATS_THREADS, 1, 1), 0, stream);
        switch (n_tokens) {
            case 1: ggml_cuda_kernel_launch(mul_mats_serve<1>, launch, a, m, s, every); break;
            case 2: ggml_cuda_kernel_launch(mul_mats_serve<2>, launch, a, m, s, every); break;
            case 3: ggml_cuda_kernel_launch(mul_mats_serve<3>, launch, a, m, s, every); break;
            case 4: ggml_cuda_kernel_launch(mul_mats_serve<4>, launch, a, m, s, every); break;
            default: GGML_ABORT("fatal error");
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const ggml_cuda_kernel_launch_params launch(dim3(n_blocks, 1, 1), dim3(MATS_THREADS, 1, 1), 0, stream);
    switch (n_tokens) {
        case 1: ggml_cuda_kernel_launch(mul_mats<1>, launch, a); break;
        case 2: ggml_cuda_kernel_launch(mul_mats<2>, launch, a); break;
        case 3: ggml_cuda_kernel_launch(mul_mats<3>, launch, a); break;
        case 4: ggml_cuda_kernel_launch(mul_mats<4>, launch, a); break;
        default: GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
}
