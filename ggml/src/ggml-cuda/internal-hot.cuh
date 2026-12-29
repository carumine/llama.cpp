#pragma once

// Z6 (L47): the experts of a layer that stay in the memory of a device which is idle while another one computes the layer (see llama_z6_peer): for the
// few tokens of a step this device computes them and the CPU the others, with the same values to the last bit as llama_z6_moe_cpu_rows. An expert is
//   h = down*quantize(relu2(quantize(x)*up)), relu2(v) = (limit*tanh(max(v, 0)/limit))^2, quantize: blocks of 32 values as in Q8_0
// Most of the values after the squared ReLU are zero: only the columns of the others are read from down.
// The weights are the bytes of MXFP4 (in blocks of 32 values, an exponent and 32 codes of 4 bits) in the order in which the kernels read them, see
// llama-z6-hot.h, which has the same sizes. Only for experts with these sizes, where all the exponents are 2 or more:
//   up:   for each group of 32 rows the codes [HOT_N_EMBD/32 blocks][32 rows][16 bytes], then exponent - 1 [HOT_N_EMBD/32 blocks][32 rows]
//   down: the codes [HOT_N_FF columns][HOT_N_EMBD/2 bytes], then exponent - 1 [HOT_N_FF/32 blocks][HOT_N_EMBD rows]

#include <cstdint>

#define HOT_N_EMBD     768
#define HOT_N_FF       4096
#define HOT_MAX_TOKENS 4
#define HOT_MAX_IDS    64
#define HOT_THREADS    256
#define HOT_WARPS      16                                           // of a block of hot_down: blocks of 32 columns that it reads at a time
#define HOT_AHEAD      8                                            // columns of a block that are read at a time
#define HOT_UP_GROUP   (HOT_N_EMBD/32*(32*16 + 32))                 // bytes of 32 rows of up
#define HOT_UP_SIZE    (HOT_N_FF/32*HOT_UP_GROUP)                   // bytes of an expert
#define HOT_DOWN_CODES (HOT_N_FF*(HOT_N_EMBD/2))
#define HOT_DOWN_SIZE  (HOT_DOWN_CODES + HOT_N_FF/32*HOT_N_EMBD)
#define HOT_UP_BLOCKS   (HOT_N_FF/HOT_THREADS)                      // CUDA blocks of an expert
#define HOT_DOWN_BLOCKS (HOT_N_EMBD/256)                            // CUDA blocks of a row of the result
#define HOT_WAIT_CYCLES (3ll << 30)                                 // as CUDA_HOST_SIGNAL_CYCLES

// an expert and the tokens that use it. row: of the result, and of the activations in the scratch memory
struct hot_job {
    int slot;
    int n;
    int token[HOT_MAX_TOKENS];
    int entry[HOT_MAX_TOKENS];
};

// a row of the result
struct hot_entry {
    int slot;
    int row;
};

struct hot_scratch {
    int       n_jobs;
    int       n_entries;
    int       pad[2];
    hot_job   jobs[HOT_MAX_IDS];
    hot_entry entries[HOT_MAX_IDS];
    // the quantized input: 4 values in each int, a scale for each block
    int       x_q[HOT_MAX_TOKENS][HOT_N_EMBD/4];
    float     x_d[HOT_MAX_TOKENS][HOT_N_EMBD/32];
    // the quantized activations of each entry, with the values of a block that are not zero
    int8_t    h_q[HOT_MAX_IDS][HOT_N_FF];
    float     h_d[HOT_MAX_IDS][HOT_N_FF/32];
    uint32_t  h_m[HOT_MAX_IDS][HOT_N_FF/32];
};

struct hot_args {
    const int32_t  * ids;   // host memory [n_ids], n_ids/n_tokens for each token: the experts of the call
    const float4   * x;     // host memory [HOT_N_EMBD, n_tokens]
    float          * y;     // host memory [HOT_N_EMBD, n_ids]: only the rows of the experts that are here are written
    const uint32_t * call;  // host memory: number of the last call
    uint32_t       * done;  // host memory: number of the last call that is computed
    uint32_t       * late;  // host memory: set if the wait for a call ends without it
    const int32_t  * slots; // [n_expert]: position of an expert in up and down, -1 = not here
    const uint8_t  * up;    // HOT_UP_SIZE bytes for each position
    const uint8_t  * down;  // HOT_DOWN_SIZE bytes for each position
    hot_scratch    * s;
    int32_t        * state; // [0] calls that are computed, [32] blocks that are done
    float            limit; // 0 = none
    int              n_ids;
    int              n_tokens;
    int              n_expert;
};

// bytes 0 to 3 of the result: for each nibble of the low half of s the byte of the table with that index, or 0 with bit 3 (the sign of a code): then the
// instruction gives the sign of the byte of the table, and they are all positive. __byte_perm clears these bits instead
static __device__ __forceinline__ uint32_t hot_lookup(const uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(0x03020100u), "r"(0x0C080604u), "r"(s)); // twice the values of the codes
    return r;
}

// the operations are written one by one and in the order of the CPU: the compiler flags of this library let the compiler change plain expressions
static __device__ __forceinline__ int hot_round(const float v, const float id) {
    const float p = __fmul_rn(v, id);
    return (int) __fadd_rn(p, copysignf(0.49999997f, p));
}

static __device__ __forceinline__ float hot_tanh_pos(const float x) {
    const float x2 = fminf(__fadd_rn(x, x), 40.0f);
    const float n  = rintf(__fmul_rn(x2, 1.44269504f));
    const float r  = __fmaf_rn(-n, -2.12194440e-4f, __fmaf_rn(-n, 0.693359375f, x2));
    float p = 1.0f/5040.0f;
    p = __fmaf_rn(p, r, 1.0f/720.0f);
    p = __fmaf_rn(p, r, 1.0f/120.0f);
    p = __fmaf_rn(p, r, 1.0f/24.0f);
    p = __fmaf_rn(p, r, 1.0f/6.0f);
    p = __fmaf_rn(p, r, 0.5f);
    p = __fmaf_rn(__fmul_rn(p, r), r, r);
    const float s = __int_as_float(((int) n + 127) << 23);
    const float e = __fmaf_rn(s, p, __fadd_rn(s, -1.0f));
    return __fdiv_rn(e, __fadd_rn(e, 2.0f));
}

// one block of HOT_THREADS: waits for the call, lists its experts that are here and quantizes the input
static __global__ void hot_begin(const hot_args a) {
    __shared__ int slot[HOT_MAX_IDS];
    __shared__ int first[HOT_MAX_IDS];

    if (threadIdx.x == 0) {
        const uint32_t  n  = (uint32_t) a.state[0] + 1;
        const long long t0 = clock64();
        while ((int32_t) (*(const volatile uint32_t *) a.call - n) < 0) {
            const long long dt = clock64() - t0;
            if (dt > HOT_WAIT_CYCLES || (dt > (1ll << 26) && *(volatile uint32_t *) a.late != 0)) {
                *(volatile uint32_t *) a.late = n;
                break;
            }
        }
        __threadfence_system(); // the reads after this one see what the other device wrote before its signal
    }
    __syncthreads();

    const int i = threadIdx.x;

    // the input: a thread for 4 values, 8 of them for a block. All the reads of the host memory at once
    float4 v[HOT_MAX_TOKENS];
#pragma unroll
    for (int t = 0; t < HOT_MAX_TOKENS; ++t) {
        v[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (t < a.n_tokens && i < HOT_N_EMBD/4) {
            v[t] = a.x[t*(HOT_N_EMBD/4) + i];
        }
    }
    const int id = i < a.n_ids ? a.ids[i] : -1;

#pragma unroll
    for (int t = 0; t < HOT_MAX_TOKENS; ++t) {
        if (t < a.n_tokens) {
            float m = fmaxf(fmaxf(fabsf(v[t].x), fabsf(v[t].y)), fmaxf(fabsf(v[t].z), fabsf(v[t].w)));
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
            }
            if (i < HOT_N_EMBD/4) {
                const float d = __fdiv_rn(m, 127.0f);
                const float r = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
                a.s->x_q[t][i] = (hot_round(v[t].x, r) & 0xff) | (hot_round(v[t].y, r) & 0xff) << 8 | (hot_round(v[t].z, r) & 0xff) << 16 | hot_round(v[t].w, r) << 24;
                if (i % 8 == 0) {
                    a.s->x_d[t][i/8] = d;
                }
            }
        }
    }

    if (i < HOT_MAX_IDS) {
        slot[i] = id >= 0 && id < a.n_expert ? a.slots[id] : -1;
    }
    __syncthreads();

    // the entries are the ids that are here, in order; the jobs their experts, each one once
    const int si = i < a.n_ids ? slot[i] : -1;
    int entry = 0; // entries before this one
    int same  = 0; // of the same expert before this one
    for (int j = 0; j < i && si >= 0; ++j) {
        entry += slot[j] >= 0;
        same  += slot[j] == si;
    }
    if (i < HOT_MAX_IDS) {
        first[i] = si >= 0 && same == 0;
    }
    __syncthreads();

    if (si >= 0) {
        int job = 0;
        int f   = i; // the first one of this expert
        for (int j = i - 1; j >= 0; --j) {
            f = slot[j] == si ? j : f;
        }
        for (int j = 0; j < f; ++j) {
            job += first[j];
        }
        hot_job * out = &a.s->jobs[job];
        out->token[same] = i/(a.n_ids/a.n_tokens);
        out->entry[same] = entry;
        int after = 0;
        for (int j = i + 1; j < a.n_ids; ++j) {
            after += slot[j] == si;
        }
        if (after == 0) {
            out->slot = si;
            out->n    = same + 1;
        }
        a.s->entries[entry].slot = si;
        a.s->entries[entry].row  = i;
    }
    if (i == 0) {
        int n_jobs    = 0;
        int n_entries = 0;
        for (int j = 0; j < a.n_ids; ++j) {
            n_jobs    += first[j];
            n_entries += slot[j] >= 0;
        }
        a.s->n_jobs    = n_jobs;
        a.s->n_entries = n_entries;
    }
}

// 32 rows of up for the N tokens of a job, each warp by itself: the activations, quantized
template <int N>
static __device__ __forceinline__ void hot_up_rows(const hot_args & a, const hot_job & job, const int group) {
    constexpr int nb = HOT_N_EMBD/32;
    const int lane = threadIdx.x % 32;

    const uint8_t * GGML_CUDA_RESTRICT w     = a.up + (size_t) job.slot*HOT_UP_SIZE + group*HOT_UP_GROUP;
    const uint4   * GGML_CUDA_RESTRICT codes = (const uint4 *) w;
    const uint8_t * GGML_CUDA_RESTRICT exps  = w + nb*32*16;

    const int4  * x_q[N];
    const float * x_d[N];
    float         acc[N];
#pragma unroll
    for (int t = 0; t < N; ++t) {
        x_q[t] = (const int4 *) a.s->x_q[job.token[t]];
        x_d[t] = a.s->x_d[job.token[t]];
        acc[t] = 0.0f;
    }

    // the reads of 4 blocks at a time, before the products of the first one
    constexpr int na = 4;
#pragma unroll
    for (int b0 = 0; b0 < nb; b0 += na) {
        uint4 c[na];
        int   e[na];
#pragma unroll
        for (int k = 0; k < na; ++k) {
            c[k] = codes[(b0 + k)*32 + lane];
            e[k] = exps [(b0 + k)*32 + lane];
        }
#pragma unroll
        for (int k = 0; k < na; ++k) {
            const int      b      = b0 + k;
            const uint32_t cw[4]  = { c[k].x, c[k].y, c[k].z, c[k].w };
            int            pos[N] = {};
            int            neg[N] = {};
            int4           q[N][2];
#pragma unroll
            for (int t = 0; t < N; ++t) {
                q[t][0] = x_q[t][b*2];
                q[t][1] = x_q[t][b*2 + 1];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t lo  = cw[j];
                const uint32_t hi  = cw[j] >> 16;
                const uint32_t lo_p = hot_lookup(lo);
                const uint32_t lo_n = hot_lookup(lo ^ 0x8888u);
                const uint32_t hi_p = hot_lookup(hi);
                const uint32_t hi_n = hot_lookup(hi ^ 0x8888u);
#pragma unroll
                for (int t = 0; t < N; ++t) {
                    const int4 & v  = q[t][j/2];
                    const int    v0 = j % 2 == 0 ? v.x : v.z;
                    const int    v1 = j % 2 == 0 ? v.y : v.w;
                    pos[t] = __dp4a((int) lo_p, v0, pos[t]);
                    neg[t] = __dp4a((int) lo_n, v0, neg[t]);
                    pos[t] = __dp4a((int) hi_p, v1, pos[t]);
                    neg[t] = __dp4a((int) hi_n, v1, neg[t]);
                }
            }
            const float scale = __int_as_float(e[k] << 23);
#pragma unroll
            for (int t = 0; t < N; ++t) {
                acc[t] = __fmaf_rn(__fmul_rn((float) (pos[t] - neg[t]), x_d[t][b]), scale, acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < N; ++t) {
        float v = fmaxf(acc[t], 0.0f);
        if (a.limit > 0.0f) {
            v = __fmul_rn(hot_tanh_pos(__fmul_rn(v, __fdiv_rn(1.0f, a.limit))), a.limit);
        }
        v = __fmul_rn(v, v);
        float m = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        }
        const float    d    = __fdiv_rn(m, 127.0f);
        const int      q    = hot_round(v, d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f);
        const uint32_t mask = __ballot_sync(0xffffffff, q != 0);
        a.s->h_q[job.entry[t]][group*32 + lane] = (int8_t) q;
        if (lane == 0) {
            a.s->h_d[job.entry[t]][group] = d;
            a.s->h_m[job.entry[t]][group] = mask;
        }
    }
}

// grid: HOT_UP_BLOCKS blocks of HOT_THREADS for each expert that a call can have
static __global__ void hot_up(const hot_args a) {
    const int ij = blockIdx.x/HOT_UP_BLOCKS;
    if (ij >= a.s->n_jobs) {
        return;
    }
    const hot_job job   = a.s->jobs[ij];
    const int     group = (blockIdx.x % HOT_UP_BLOCKS)*(HOT_THREADS/32) + threadIdx.x/32;
    switch (job.n) {
        case 1:  hot_up_rows<1>(a, job, group); break;
        case 2:  hot_up_rows<2>(a, job, group); break;
        case 3:  hot_up_rows<3>(a, job, group); break;
        default: hot_up_rows<4>(a, job, group); break;
    }
}

// grid: HOT_DOWN_BLOCKS blocks of 32*HOT_WARPS threads for each row that a call can have, 256 values each
static __global__ void hot_down(const hot_args a) {
    __shared__ int sums[HOT_WARPS][256];

    const int ie   = blockIdx.x/HOT_DOWN_BLOCKS;
    const int part = blockIdx.x % HOT_DOWN_BLOCKS;
    if (ie < a.s->n_entries) {
        const hot_entry entry = a.s->entries[ie];

        const uint8_t  * GGML_CUDA_RESTRICT w     = a.down + (size_t) entry.slot*HOT_DOWN_SIZE;
        const uint32_t * GGML_CUDA_RESTRICT codes = (const uint32_t *) w + part*32; // 8 rows for each thread of a warp, the next column is HOT_N_EMBD/8 further on
        const uint8_t  * GGML_CUDA_RESTRICT exps  = w + HOT_DOWN_CODES + part*256;
        const int8_t   * GGML_CUDA_RESTRICT h_q   = a.s->h_q[ie];
        const float    * GGML_CUDA_RESTRICT h_d   = a.s->h_d[ie];
        const uint32_t * GGML_CUDA_RESTRICT h_m   = a.s->h_m[ie];

        const int warp = threadIdx.x/32;
        const int lane = threadIdx.x % 32;
        const int row  = threadIdx.x;

        float y = 0.0f;
        for (int b0 = 0; b0 < HOT_N_FF/32; b0 += HOT_WARPS) {
            // the exponents of the next steps come while this thread adds up the columns
            uint32_t e[HOT_WARPS];
            if (row < 256) {
#pragma unroll
                for (int k = 0; k < HOT_WARPS; ++k) {
                    e[k] = exps[(b0 + k)*HOT_N_EMBD + row];
                }
            }

            int sum[8] = {};
            const int b = b0 + warp;
            uint32_t mask = h_m[b];
            while (mask != 0) {
                uint32_t c[HOT_AHEAD];
                int      q[HOT_AHEAD];
#pragma unroll
                for (int k = 0; k < HOT_AHEAD; ++k) {
                    c[k] = 0;
                    q[k] = 0;
                    if (mask != 0) {
                        const int j = b*32 + __ffs(mask) - 1;
                        mask &= mask - 1;
                        c[k] = codes[(size_t) j*(HOT_N_EMBD/8) + lane];
                        q[k] = h_q[j];
                    }
                }
#pragma unroll
                for (int k = 0; k < HOT_AHEAD; ++k) {
                    if (q[k] != 0) {
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const uint32_t s = c[k] >> (16*h);
                            const uint32_t p = hot_lookup(s);
                            const uint32_t n = hot_lookup(s ^ 0x8888u);
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                sum[4*h + j] += ((int) ((p >> (8*j)) & 0xff) - (int) ((n >> (8*j)) & 0xff))*q[k];
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sums[warp][lane*8 + j] = sum[j];
            }
            __syncthreads();
            if (row < 256) {
#pragma unroll
                for (int k = 0; k < HOT_WARPS; ++k) {
                    y = __fmaf_rn(__fmul_rn((float) sums[k][row], h_d[b0 + k]), __int_as_float((int) (e[k] << 23)), y);
                }
            }
            __syncthreads();
        }
        if (row < 256) {
            a.y[(size_t) entry.row*HOT_N_EMBD + part*256 + row] = y;
        }
    }
    __threadfence_system();
    __syncthreads();

    if (threadIdx.x == 0 && atomicAdd(&a.state[32], 1) == (int) gridDim.x - 1) {
        a.state[32] = 0;
        const int32_t n = a.state[0] + 1;
        a.state[0] = n;
        __threadfence_system(); // the signal comes after the values of all the blocks
        *(volatile uint32_t *) a.done = (uint32_t) n;
    }
}

static void hot_launch(const hot_args & a, cudaStream_t stream) {
    hot_begin<<<1, HOT_THREADS, 0, stream>>>(a);
    hot_up   <<<a.n_ids*HOT_UP_BLOCKS, HOT_THREADS, 0, stream>>>(a);
    hot_down <<<a.n_ids*HOT_DOWN_BLOCKS, 32*HOT_WARPS, 0, stream>>>(a);
}
