#pragma once

// Z6 (L60): ggml_internal_gdp_step: a recurrent block of NemoChonk (gated delta net with Householder steps) for one sequence and a few tokens, from the
// matmuls of its input to the input of its last matmul, in one kernel with one CUDA block for each head instead of 15 to 20 kernels:
//   the convolution of the queries, keys and values with their history, and the new history (ssm_conv_state_f32),
//   the norms of the queries and of the keys (rms_norm_f32), the gates (unary_op_kernel, k_bin_bcast),
//   the replay of the pending updates, the new state, the new pending updates and the new tokens (gated_delta_net_cuda),
//   the gate and the norm of the result (unary_gated_op_kernel, rms_norm_f32, k_bin_bcast), its q8_1 rows for the matmul after it (quantize_q8_1)
// Every step has the order and the roundings of the kernel that it stands for: the values do not change.
// ggml_gated_delta_net_ext wants a square state: the caller of the other ops adds zeros to the values, so that half of the columns of the state is always
// zero. Here nothing reads or writes them.
//
// args: x F32 [channels, n_tokens]: the queries of all the heads, then for each update the keys of all the heads, then their values in the same way;
//       beta F32 [n_head*GDP_R, n_tokens] and alpha F32 [n_head, n_tokens], the logits of the gates; gate F32 [n_head*GDP_V, n_tokens];
//       conv F32 [GDP_CONV, channels]; norm F32 [n_head*GDP_V]; cols I32 [GDP_CONV - 1]: the columns of the history before the first token, the first
//       one is the number of pending tokens to replay; dt F32 [n_head] and a F32 [n_head]: decay = exp(softplus(alpha + dt)*a)
// params: see gdp_step_params, the other tensors of the cell are updated in place
// result: F32 [n]: the rows [n_head*GDP_V, n_tokens], then their q8_1 rows if q8_1 is set

#include "unary.cuh"

#include <cstdint>

#define GDP_D          128                                    // rows of the state, length of a query and of a key
#define GDP_V          64                                     // columns of the state that are not always zero, length of a value
#define GDP_R          3                                      // updates of a token
#define GDP_CONV       4                                      // taps of the convolution
#define GDP_CHANNELS   (GDP_D + GDP_R*(GDP_D + GDP_V))        // of a head
#define GDP_MAX_TOKENS 8
#define GDP_MAX_PEND   9                                      // updates
#define GDP_LANES      8                                      // lanes for a column of the state, as in gated_delta_net_cuda
#define GDP_ROWS       (GDP_D/GDP_LANES)                      // rows of the state for each lane
#define GDP_COLS       (WARP_SIZE/GDP_LANES)                  // columns of the state for each warp
#define GDP_BLOCK_SIZE (GDP_V/GDP_COLS*WARP_SIZE)
#define GDP_EPS        1e-6f                                  // of the norm of the queries and of the keys, see build_gdn_l2_norm

struct gdp_step_params {
    int64_t hist;     // address of the history of the convolution, F32 [channels, GDP_CONV - 1 + n_pend/GDP_R]
    int32_t state;    // the others are at these distances from hist, in floats: the state F32 [GDP_D, GDP_D, n_head]
    int32_t pk;       // the pending keys   F32 [GDP_D, n_head, n_pend]
    int32_t pv;       // the pending values F32 [GDP_D, n_head, n_pend]
    int32_t pgb;      // the logarithms of the pending decays, then the pending betas F32 [n_head, 2*n_pend]
    float   eps;      // of the last norm
    int16_t n_pend;
    int8_t  keep;     // 1: the new tokens stay pending, the new state is the one before them
    int8_t  q8_1;
};
static_assert(sizeof(gdp_step_params) == 8*sizeof(int32_t), "the params of an internal op are 8 integers");

struct gdp_step_args {
    const float   * x;
    const float   * beta;
    const float   * alpha;
    const float4  * gate;
    const float4  * conv;
    const float4  * norm;
    const int32_t * cols;
    const float   * dt;
    const float   * a;
    float         * hist;
    float         * state;
    float         * pk;
    float         * pv;
    float         * pgb;
    float4        * dst;
    block_q8_1    * q8;       // nullptr: none
    int             n_tokens;
    int             n_pend;
    bool            keep;
    float           eps;
};

struct gdp_step_shared {
    float q[GDP_MAX_TOKENS][GDP_D];
    float y[GDP_MAX_TOKENS][GDP_V];
    // the pending updates, then the new ones
    float k[GDP_MAX_PEND + GDP_R*GDP_MAX_TOKENS][GDP_D];
    float v[GDP_MAX_PEND + GDP_R*GDP_MAX_TOKENS][GDP_V];
    float g[GDP_MAX_PEND + GDP_R*GDP_MAX_TOKENS];
    float b[GDP_MAX_PEND + GDP_R*GDP_MAX_TOKENS];
};

// the sum of the squares of a row of 4*WARP_SIZE values, as in rms_norm_f32
static __device__ __forceinline__ float gdp_sum_sq(const float4 x) {
    float sum = __fmul_rn(x.y, x.y);
    sum = __fmaf_rn(x.x, x.x, sum);
    sum = __fmaf_rn(x.z, x.z, sum);
    sum = __fmaf_rn(x.w, x.w, sum);
    return warp_reduce_sum<WARP_SIZE>(sum);
}

static __device__ __forceinline__ float4 gdp_mul(const float4 x, const float m) {
    return make_float4(__fmul_rn(x.x, m), __fmul_rn(x.y, m), __fmul_rn(x.z, m), __fmul_rn(x.w, m));
}

// an update of a column of the state: s = g*s + k*((v - g*(s*k))*b)
static __device__ __forceinline__ void gdp_update(float * s, const float * k_ptr, const float v, const float g, const float b) {
    float k[GDP_ROWS];
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < GDP_ROWS; ++r) {
        k[r] = k_ptr[r*GDP_LANES];
        kv   = __fmaf_rn(s[r], k[r], kv);
    }
    kv = warp_reduce_sum<GDP_LANES>(kv);

    const float delta = (v - g*kv)*b;
#pragma unroll
    for (int r = 0; r < GDP_ROWS; ++r) {
        s[r] = __fmaf_rn(g, s[r], __fmul_rn(k[r], delta));
    }
}

static __global__ void gdp_step(const gdp_step_args a) {
    ggml_cuda_pdl_lc();

    __shared__ gdp_step_shared sh;

    const int h     = blockIdx.x;
    const int n_h   = gridDim.x;
    const int tid   = threadIdx.x;
    const int warp  = tid / WARP_SIZE;
    const int lane  = tid % WARP_SIZE;
    const int n_t   = a.n_tokens;
    const int n_new = GDP_R*n_t;
    const int n_ch  = n_h*GDP_CHANNELS;

    // the lanes of a column share its rows: lane i has the rows i, i + GDP_LANES, ...
    const int col = warp*GDP_COLS + lane/GDP_LANES;
    const int row = lane%GDP_LANES;

    ggml_cuda_pdl_sync();

    // what the block needs last is read first
    float * state = a.state + (h*GDP_D + col)*GDP_D + row;
    float s[GDP_ROWS];
#pragma unroll
    for (int r = 0; r < GDP_ROWS; ++r) {
        s[r] = state[r*GDP_LANES];
    }
    const bool out = warp < n_t && lane < GDP_V/4;
    const int  i4  = h*(GDP_V/4) + lane; // of a row of the result
    float4 gate = {};
    float4 norm = {};
    if (out) {
        gate = a.gate[warp*n_h*(GDP_V/4) + i4];
        norm = a.norm[i4];
    }
    const int n_rep = GDP_R*a.cols[0];

    // the convolution, one thread for each channel
#pragma unroll
    for (int c = tid; c < GDP_CHANNELS; c += GDP_BLOCK_SIZE) {
        int     ch;     // the channel of x
        float * y;      // the result for the first token
        int     stride;
        if (c < GDP_D) {
            ch     = h*GDP_D + c;
            y      = &sh.q[0][c];
            stride = GDP_D;
        } else if (c < GDP_D*(1 + GDP_R)) {
            const int u = c/GDP_D - 1;
            const int i = c%GDP_D;
            ch     = (n_h + u*n_h + h)*GDP_D + i;
            y      = &sh.k[GDP_MAX_PEND + u][i];
            stride = GDP_R*GDP_D;
        } else {
            const int u = (c - GDP_D*(1 + GDP_R))/GDP_V;
            const int i = c%GDP_V;
            ch     = n_h*GDP_D*(1 + GDP_R) + (u*n_h + h)*GDP_V + i;
            y      = &sh.v[GDP_MAX_PEND + u][i];
            stride = GDP_R*GDP_V;
        }

        const float4 w  = a.conv[ch];
        float        x0 = a.hist[a.cols[0]*n_ch + ch];
        float        x1 = a.hist[a.cols[1]*n_ch + ch];
        float        x2 = a.hist[a.cols[2]*n_ch + ch];
        if (a.keep) {
            a.hist[0*n_ch + ch] = x0;
            a.hist[1*n_ch + ch] = x1;
            a.hist[2*n_ch + ch] = x2;
        }
        for (int t = 0; t < n_t; ++t) {
            const float x3 = a.x[t*n_ch + ch];
            float sum = __fmaf_rn(x0, w.x, 0.0f);
            sum = __fmaf_rn(x1, w.y, sum);
            sum = __fmaf_rn(x2, w.z, sum);
            sum = __fmaf_rn(x3, w.w, sum);
            sum = __fadd_rn(sum, 0.0f);
            y[t*stride] = ggml_cuda_op_silu_single(sum);
            if (a.keep) {
                a.hist[(GDP_CONV - 1 + t)*n_ch + ch] = x3;
            }
            x0 = x1;
            x1 = x2;
            x2 = x3;
        }
        if (!a.keep) {
            a.hist[0*n_ch + ch] = x0;
            a.hist[1*n_ch + ch] = x1;
            a.hist[2*n_ch + ch] = x2;
        }
    }

    // the pending updates
    if (tid < n_rep*(GDP_D/4)) {
        const int u = tid/(GDP_D/4);
        const int i = tid%(GDP_D/4);
        ((float4 *) sh.k[u])[i] = ((const float4 *) (a.pk + (u*n_h + h)*GDP_D))[i];
    }
    if (tid < n_rep*(GDP_V/4)) {
        const int u = tid/(GDP_V/4);
        const int i = tid%(GDP_V/4);
        ((float4 *) sh.v[u])[i] = ((const float4 *) (a.pv + (u*n_h + h)*GDP_D))[i];
    }
    if (tid < n_rep) {
        sh.g[tid] = expf(a.pgb[tid*n_h + h]);
        sh.b[tid] = a.pgb[(a.n_pend + tid)*n_h + h];
    }

    // the gates of the new updates: only the first one of a token has a decay
    float g_log = 0.0f;
    float beta  = 0.0f;
    if (tid < n_new) {
        beta = a.beta[tid*n_h + h];
        beta = 1.0f / (1.0f + expf(-beta));
        if (tid%GDP_R == 0) {
            const float alpha = __fadd_rn(a.alpha[tid/GDP_R*n_h + h], a.dt[h]);
            g_log = __fmul_rn((alpha > 20.0f) ? alpha : log1pf(expf(alpha)), a.a[h]);
        }
        sh.g[GDP_MAX_PEND + tid] = expf(g_log);
        sh.b[GDP_MAX_PEND + tid] = beta;
    }

    __syncthreads();

    // the norms, one warp for each row. The new updates take the place of the pending ones, which all the threads have read
    for (int i = warp; i < (1 + GDP_R)*n_t; i += GDP_BLOCK_SIZE/WARP_SIZE) {
        const int t = i/(1 + GDP_R);
        const int u = t*GDP_R + i%(1 + GDP_R) - 1;
        float4 *  p = (float4 *) (i%(1 + GDP_R) == 0 ? sh.q[t] : sh.k[GDP_MAX_PEND + u]) + lane;
        float4    x = *p;
        const float scale = rsqrtf(gdp_sum_sq(x)/GDP_D + GDP_EPS/GDP_D);
        x  = gdp_mul(gdp_mul(x, scale), 1.0f/11.3137085f);
        *p = x;
        if (a.keep && i%(1 + GDP_R) != 0) {
            ((float4 *) (a.pk + (u*n_h + h)*GDP_D))[lane] = x;
        }
    }
    if (a.keep && tid < n_new*(GDP_V/4)) {
        const int u = tid/(GDP_V/4);
        const int i = tid%(GDP_V/4);
        ((float4 *) (a.pv + (u*n_h + h)*GDP_D))[i] = ((const float4 *) sh.v[GDP_MAX_PEND + u])[i];
    }
    if (a.keep && tid < n_new) {
        a.pgb[tid*n_h + h]              = g_log;
        a.pgb[(a.n_pend + tid)*n_h + h] = beta;
    }

    __syncthreads();

    // the state
    for (int u = 0; u < n_rep; ++u) {
        gdp_update(s, &sh.k[u][row], sh.v[u][col], sh.g[u], sh.b[u]);
    }
    if (a.keep) {
#pragma unroll
        for (int r = 0; r < GDP_ROWS; ++r) {
            state[r*GDP_LANES] = s[r];
        }
    }
    for (int t = 0; t < n_t; ++t) {
#pragma unroll
        for (int i = 0; i < GDP_R; ++i) {
            const int u = GDP_MAX_PEND + t*GDP_R + i;
            gdp_update(s, &sh.k[u][row], sh.v[u][col], sh.g[u], sh.b[u]);
        }
        // read by the query after the last update of the token
        float y = 0.0f;
#pragma unroll
        for (int r = 0; r < GDP_ROWS; ++r) {
            y = __fmaf_rn(s[r], sh.q[t][r*GDP_LANES + row], y);
        }
        y = warp_reduce_sum<GDP_LANES>(y);
        if (row == 0) {
            sh.y[t][col] = __fmul_rn(y, 1.0f/11.3137085f);
        }
    }
    if (!a.keep) {
#pragma unroll
        for (int r = 0; r < GDP_ROWS; ++r) {
            state[r*GDP_LANES] = s[r];
        }
    }

    __syncthreads();

    // the result, one warp for each token
    if (warp < n_t) {
        float4 y = {};
        if (out) {
            y   = ((const float4 *) sh.y[warp])[lane];
            y.x = __fmul_rn(ggml_cuda_op_silu_single(gate.x), y.x);
            y.y = __fmul_rn(ggml_cuda_op_silu_single(gate.y), y.y);
            y.z = __fmul_rn(ggml_cuda_op_silu_single(gate.z), y.z);
            y.w = __fmul_rn(ggml_cuda_op_silu_single(gate.w), y.w);
        }
        const float scale = rsqrtf(gdp_sum_sq(y)/GDP_V + a.eps);
        y   = gdp_mul(y, scale);
        y.x = __fmul_rn(y.x, norm.x);
        y.y = __fmul_rn(y.y, norm.y);
        y.z = __fmul_rn(y.z, norm.z);
        y.w = __fmul_rn(y.w, norm.w);
        if (out) {
            a.dst[warp*n_h*(GDP_V/4) + i4] = y;
        }

        if (a.q8 != nullptr) {
            // as in rms_norm_f32: one q8_1 block = 8 float4 on 8 consecutive lanes
            float amax = fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)));
            amax = warp_reduce_max<8>(amax);

            const float  d  = amax / 127.0f;
            const int8_t q0 = amax == 0.0f ? 0 : roundf(y.x / d);
            const int8_t q1 = amax == 0.0f ? 0 : roundf(y.y / d);
            const int8_t q2 = amax == 0.0f ? 0 : roundf(y.z / d);
            const int8_t q3 = amax == 0.0f ? 0 : roundf(y.w / d);

            const int qsum = warp_reduce_sum<8>((int) q0 + q1 + q2 + q3);

            if (out) {
                block_q8_1 * b = a.q8 + (warp*n_h*(GDP_V/4) + i4)/8;
                char4 qv;
                qv.x = q0; qv.y = q1; qv.z = q2; qv.w = q3;
                ((char4 *) b->qs)[lane % 8] = qv;
                if (lane % 8 == 0) {
                    b->ds = make_half2(d, d * qsum);
                }
            }
        }
    }
}

static gdp_step_params ggml_cuda_internal_gdp_step_params(const ggml_tensor * op) {
    gdp_step_params res;
    memcpy(&res, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(res));
    return res;
}

static bool ggml_cuda_internal_gdp_step_supported(const ggml_tensor * op) {
    const gdp_step_params p = ggml_cuda_internal_gdp_step_params(op);
    if (op->src[0] == nullptr || op->src[8] == nullptr) {
        return false;
    }
    const int64_t n_h = ggml_nelements(op->src[8]);
    const int64_t n_t = op->src[0]->ne[1];
    const int64_t n_x = n_h*GDP_V*n_t;
    const auto is_vec = [](const ggml_tensor * t, ggml_type type, int64_t n) {
        return t != nullptr && t->type == type && ggml_is_contiguous(t) && ggml_nelements(t) == n;
    };
    return n_h > 0 && n_h*GDP_V % MATRIX_ROW_PADDING == 0 && n_t >= 1 && n_t <= GDP_MAX_TOKENS && p.n_pend >= 1 && p.n_pend <= GDP_MAX_PEND && p.n_pend % GDP_R == 0 &&
        (!p.keep || GDP_R*n_t <= p.n_pend) &&
        is_vec(op->src[0], GGML_TYPE_F32, n_h*GDP_CHANNELS*n_t) && op->src[0]->ne[0] == n_h*GDP_CHANNELS &&
        is_vec(op->src[1], GGML_TYPE_F32, n_h*GDP_R*n_t) && is_vec(op->src[2], GGML_TYPE_F32, n_h*n_t) && is_vec(op->src[3], GGML_TYPE_F32, n_x) &&
        is_vec(op->src[4], GGML_TYPE_F32, n_h*GDP_CHANNELS*GDP_CONV) && op->src[4]->ne[0] == GDP_CONV && is_vec(op->src[5], GGML_TYPE_F32, n_h*GDP_V) &&
        is_vec(op->src[6], GGML_TYPE_I32, GDP_CONV - 1) && is_vec(op->src[7], GGML_TYPE_F32, n_h) && is_vec(op->src[8], GGML_TYPE_F32, n_h) &&
        is_vec(op, GGML_TYPE_F32, n_x + (p.q8_1 ? n_x/QK8_1*(int64_t) (sizeof(block_q8_1)/sizeof(float)) : 0));
}

static void ggml_cuda_internal_gdp_step(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const gdp_step_params p   = ggml_cuda_internal_gdp_step_params(dst);
    const int64_t         n_h = ggml_nelements(dst->src[8]);
    const int64_t         n_t = dst->src[0]->ne[1];
    float * hist = (float *) (intptr_t) p.hist;
    GGML_ASSERT(hist != nullptr);

    gdp_step_args a = {};
    a.x        = (const float *)   dst->src[0]->data;
    a.beta     = (const float *)   dst->src[1]->data;
    a.alpha    = (const float *)   dst->src[2]->data;
    a.gate     = (const float4 *)  dst->src[3]->data;
    a.conv     = (const float4 *)  dst->src[4]->data;
    a.norm     = (const float4 *)  dst->src[5]->data;
    a.cols     = (const int32_t *) dst->src[6]->data;
    a.dt       = (const float *)   dst->src[7]->data;
    a.a        = (const float *)   dst->src[8]->data;
    a.hist     = hist;
    a.state    = hist + p.state;
    a.pk       = hist + p.pk;
    a.pv       = hist + p.pv;
    a.pgb      = hist + p.pgb;
    a.dst      = (float4 *) dst->data;
    a.q8       = p.q8_1 ? (block_q8_1 *) ((float *) dst->data + n_h*GDP_V*n_t) : nullptr;
    a.n_tokens = n_t;
    a.n_pend   = p.n_pend;
    a.keep     = p.keep != 0;
    a.eps      = p.eps;
    GGML_ASSERT(((uintptr_t) a.gate | (uintptr_t) a.conv | (uintptr_t) a.norm | (uintptr_t) a.pk | (uintptr_t) a.pv | (uintptr_t) a.dst) % sizeof(float4) == 0);

    const ggml_cuda_kernel_launch_params launch(dim3(n_h, 1, 1), dim3(GDP_BLOCK_SIZE, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(gdp_step, launch, a);
    CUDA_CHECK(cudaGetLastError());
}
