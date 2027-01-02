#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "internal-hot.cuh"
#include "internal-hot-batch.cuh"
#include "internal-ops.cuh"
#include "top-k-mask.cuh"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif defined(_M_ARM64)
#include <intrin.h>
#endif

#define CUDA_SAXPY_BLOCK_SIZE 256

// dst = a*x + y
static __global__ void saxpy_f32(const float * x, const float * y, float * dst, const float a, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = a*x[i] + y[i];
}

static bool ggml_cuda_internal_saxpy_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * y = op->src[1];

    return x != nullptr && y != nullptr &&
        x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(x, op) && ggml_are_same_shape(y, op) &&
        ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_saxpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    float a;
    memcpy(&a, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(a));

    const int64_t n          = ggml_nelements(dst);
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    saxpy_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) y->data, (float *) dst->data, a, n);
}

// the MoE expert cache: the experts of a group of layers share its slots, with one LRU list per frequency class
// its state is in tensors that the ops update in place:
//   map      I32 [n_expert, n_layer]: slot of each expert, -1 if not cached
//   lru      I32 [4*n_slots + 2*n_class + 4 + 2*n_log]: key (layer*n_expert + expert, -1 if empty), prev, next and class of each slot,
//            head and tail of each class list, the slots in use, then the log of the last assign:
//            hits, misses, tokens, then (expert, slot) of each hit and of each miss
//   crf      F32 [n_expert, n_layer]: decayed number of uses of each expert
//   last_use I64 [n_expert, n_layer]: clock of the layer at the last use of each expert, -1 if not used
//   clock    I64 [n_layer + 2]: tokens seen by each layer, then the hits and the misses of all layers
//   decay    F32 [n_decay + n_class]: decay of the CRF after d tokens, then the least CRF of each class
//   carry    I32 [n_layer]: fraction of a miss that each layer carries to its next assign with a share, in 1/65536
// the kernels read host memory at its host address and use warps of 32 lanes
// tests/test-moe-cache-ops.cpp has a reference of the ops on the host
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define GGML_CUDA_INTERNAL_CACHE_OPS

#define CUDA_CACHE_BLOCK_SIZE 256
#define CUDA_CACHE_FILL_BLOCKS 2
#define CUDA_CACHE_FILL_STREAMS 3 // side streams of the copies, the one after them is for the book ops, the last one for the host calls
#define CUDA_CACHE_MAX_SMEM (32*1024)
#define CUDA_CACHE_SHARE_MAX_TOKENS 8 // tokens of an assign with a share

static_assert(CUDA_CACHE_FILL_STREAMS + 2 == sizeof(ggml_cuda_internal_async::streams)/sizeof(cudaStream_t), "wrong number of side streams");

struct cache_state {
    int32_t     * map;      // [n_expert, n_layer], NULL for book
    int32_t     * key_of;   // [n_slots]
    int32_t     * prev;     // [n_slots]
    int32_t     * next;     // [n_slots]
    int32_t     * list_of;  // [n_slots]
    int32_t     * head;     // [n_class]
    int32_t     * tail;     // [n_class]
    int32_t     * n_filled;
    int32_t     * log;      // hits, misses, tokens, then (expert, slot) of each
    float       * crf;      // [n_expert, n_layer]
    int64_t     * last_use; // [n_expert, n_layer]
    int64_t     * clock;    // [n_layer + 2]
    const float * decay;    // [n_decay + n_class]
    int32_t       n_expert;
    int32_t       n_layer;
    int32_t       n_slots;
    int32_t       n_class;
    int32_t       n_decay;
    int32_t       n_log;
};

// op: params layer, n_slots, n_class; map is NULL for book
static cache_state cache_state_init(
        const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    cache_state st;
    st.n_expert = crf->ne[0];
    st.n_layer  = crf->ne[1];
    st.n_slots  = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    st.n_class  = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    st.n_decay  = decay->ne[0] - st.n_class;
    st.n_log    = (ggml_nelements(lru) - (4*(int64_t) st.n_slots + 2*st.n_class + 4))/2;
    st.map      = map ? (int32_t *) map->data : nullptr;
    st.key_of   = (int32_t *) lru->data;
    st.prev     = st.key_of   + st.n_slots;
    st.next     = st.prev     + st.n_slots;
    st.list_of  = st.next     + st.n_slots;
    st.head     = st.list_of  + st.n_slots;
    st.tail     = st.head     + st.n_class;
    st.n_filled = st.tail     + st.n_class;
    st.log      = st.n_filled + 1;
    st.crf      = (float *)   crf->data;
    st.last_use = (int64_t *) last_use->data;
    st.clock    = (int64_t *) clock->data;
    st.decay    = (const float *) decay->data;
    return st;
}

static bool cache_state_supported(
        const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    for (const ggml_tensor * t : { lru, crf, last_use, clock, decay }) {
        if (t == nullptr || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    const int64_t il      = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int64_t n_slots = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int64_t n_class = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    return lru->type == GGML_TYPE_I32 && crf->type == GGML_TYPE_F32 && decay->type == GGML_TYPE_F32 &&
        last_use->type == GGML_TYPE_I64 && clock->type == GGML_TYPE_I64 &&
        (map == nullptr || (map->type == GGML_TYPE_I32 && ggml_is_contiguous(map) && ggml_are_same_shape(map, crf))) &&
        ggml_are_same_shape(crf, last_use) && clock->ne[0] == crf->ne[1] + 2 && ggml_nelements(crf) <= INT32_MAX &&
        il >= 0 && il < crf->ne[1] && n_slots > 0 && n_slots <= INT32_MAX/8 && n_class > 0 && n_class <= WARP_SIZE && decay->ne[0] >= n_class &&
        ggml_nelements(lru) >= 4*n_slots + 2*n_class + 4;
}

static __device__ void cache_move(const cache_state & st, const int32_t s, const int c) {
    const int from = st.list_of[s];
    if (from == c && s == st.tail[from]) {
        return;
    }
    if (st.prev[s] >= 0) {
        st.next[st.prev[s]] = st.next[s];
    } else {
        st.head[from] = st.next[s];
    }
    if (st.next[s] >= 0) {
        st.prev[st.next[s]] = st.prev[s];
    } else {
        st.tail[from] = st.prev[s];
    }
    st.prev[s] = st.tail[c];
    st.next[s] = -1;
    if (st.tail[c] >= 0) {
        st.next[st.tail[c]] = s;
    } else {
        st.head[c] = s;
    }
    st.tail[c]    = s;
    st.list_of[s] = c;
}

static __device__ void cache_use(const cache_state & st, const int il, const int32_t key) {
    const int64_t d = st.clock[il] - st.last_use[key];
    st.crf[key]      = fmaf(st.crf[key], d < st.n_decay ? st.decay[d] : 0.0f, 1.0f);
    st.last_use[key] = st.clock[il];
}

static __device__ int cache_class_of(const cache_state & st, const int32_t key) {
    const float crf = st.crf[key];
    int c = 0;
    for (int i = 1; i < st.n_class; ++i) {
        c += crf >= st.decay[st.n_decay + i];
    }
    return c;
}

// an empty slot, else the least recently used slot of each list not selected by this layer with the max age/2^class
// called by a warp, lane c searches list c
static __device__ int32_t cache_victim(const cache_state & st, const int il, const int32_t * s_slot, const int lane) {
    int32_t s     = -1;
    int64_t score = -1; // no candidate
    bool    empty = false;
    if (lane < st.n_class) {
        for (s = st.head[lane]; s >= 0; s = st.next[s]) {
            const int32_t key = st.key_of[s];
            if (key < 0 || key / st.n_expert != il || s_slot[key % st.n_expert] == -2) {
                break;
            }
        }
        if (s >= 0) {
            const int32_t key = st.key_of[s];
            empty = key < 0;
            if (!empty) {
                // age/2^class, times 2^(n_class - 1)
                score = (st.clock[key / st.n_expert] - st.last_use[key]) << (st.n_class - 1 - lane);
            }
        }
    }
    const unsigned int m = __ballot_sync(0xffffffff, empty);
    if (m != 0) {
        return __shfl_sync(0xffffffff, s, __ffs(m) - 1, WARP_SIZE);
    }
    // the max score, the lower class on ties
    int src = lane;
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const int64_t score_o = __shfl_xor_sync(0xffffffff, score, offset, WARP_SIZE);
        const int     src_o   = __shfl_xor_sync(0xffffffff, src,   offset, WARP_SIZE);
        if (score_o > score || (score_o == score && src_o < src)) {
            score = score_o;
            src   = src_o;
        }
    }
    s = __shfl_sync(0xffffffff, s, src, WARP_SIZE);
    return score < 0 ? -1 : s;
}

// one block, the list updates are serial
static __global__ void cache_assign(
        const int32_t * ids_ptr, int32_t * dst_ptr, int32_t * carry, const cache_state st,
        const int il, const int n_ids, const int n_tokens, const uint32_t share_q, const int n_zero, const bool skip_host) {
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    int32_t       * GGML_CUDA_RESTRICT dst = dst_ptr;

    ggml_cuda_pdl_lc();

    extern __shared__ int32_t smem[];
    int32_t * s_slot  = smem;                  // [n_expert] slot of each expert, -2 if not selected, -1 if a miss without a slot yet
    int32_t * s_first = s_slot  + st.n_expert; // [n_expert] 1 + index of the expert in s_uniq, 0 if not selected
    int32_t * s_uniq  = s_first + st.n_expert; // [n_ids] selected experts in the order of their first use
    int32_t * s_pos   = s_uniq  + n_ids;       // [n_ids] index in ids of the first use
    int32_t * s_miss  = s_pos   + n_ids;       // [n_ids] misses, as indices in s_uniq
    int32_t * s_ids   = s_miss  + n_ids;       // [n_ids]
    __shared__ int n_uniq;
    __shared__ int n_miss;
    __shared__ int n_host; // the misses left to the host are the first ones of s_miss

    int32_t * map = st.map + (int64_t) il*st.n_expert;

    // the kernels between two layers evict the lists from the caches, load them in parallel before the serial updates
    for (int i = 32*threadIdx.x; i < 4*st.n_slots + 2*st.n_class; i += 32*blockDim.x) {
        asm volatile("prefetch.global.L1 [%0];" :: "l"(st.key_of + i));
    }

    for (int e = threadIdx.x; e < st.n_expert; e += blockDim.x) {
        s_slot[e]  = -2;
        s_first[e] = 0;
    }
    __syncthreads();

    // the kernel reads the ids and the state from here on
    ggml_cuda_pdl_sync();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e = ids[i];
        s_ids[i]       = e;
        s_slot[e]      = map[e];
        dst[n_ids + i] = -1;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n = 0;
        for (int i = 0; i < n_ids; ++i) {
            const int32_t e = s_ids[i];
            if (s_first[e] == 0) {
                s_uniq[n] = e;
                s_pos[n]  = i;
                s_first[e] = ++n;
            }
        }
        n_uniq = n;
    }
    __syncthreads();

    // the CRF of the misses, the hits are left to the book kernel
    for (int k = threadIdx.x; k < n_uniq; k += blockDim.x) {
        if (s_slot[s_uniq[k]] < 0) {
            cache_use(st, il, il*st.n_expert + s_uniq[k]);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n     = 0;
        int n_hit = 0;
        for (int k = 0; k < n_uniq; ++k) {
            const int32_t s = s_slot[s_uniq[k]];
            if (s < 0) {
                s_miss[n++] = k;
            } else {
                st.log[3 + 2*n_hit + 0] = s_uniq[k];
                st.log[3 + 2*n_hit + 1] = s;
                n_hit++;
            }
        }

        // with a share, part of the misses is left to the host once the cache is full, the carry keeps the share right on average
        int n_keep = 0;
        if (carry != nullptr) {
            const uint64_t acc = (uint64_t) n*(*st.n_filled == st.n_slots ? share_q : 0) + (uint32_t) carry[il];
            carry[il] = (int32_t) (acc & 0xffff);
            n_keep    = (int) min(acc >> 16, (uint64_t) n);
        }
        if (n_keep > 0) {
            // the misses with the lowest CRF, all the misses are used at the same clock
            const float * crf = st.crf + (int64_t) il*st.n_expert;
            for (int i = 1; i < n; ++i) {
                const int32_t k = s_miss[i];
                const int32_t e = s_uniq[k];
                int j = i;
                for (; j > 0; --j) {
                    const int32_t e_j = s_uniq[s_miss[j - 1]];
                    if (!(crf[e_j] > crf[e] || (crf[e_j] == crf[e] && e_j > e))) {
                        break;
                    }
                    s_miss[j] = s_miss[j - 1];
                }
                s_miss[j] = k;
            }
            // each gets one of the n_zero slots after the cached ones that its tokens do not use yet, a miss that gets none is copied
            const int n_used = n_ids/n_tokens;
            uint64_t token_zero[CUDA_CACHE_SHARE_MAX_TOKENS] = { 0 };
            for (int i = 0; i < n_keep; ) {
                const int32_t e = s_uniq[s_miss[i]];
                uint64_t used = 0;
                for (int k = 0; k < n_ids; ++k) {
                    if (s_ids[k] == e) {
                        used |= token_zero[k/n_used];
                    }
                }
                const int z = used == ~0ull ? 64 : __ffsll((long long) ~used) - 1;
                if (z >= n_zero) {
                    n_keep--;
                    const int32_t t = s_miss[i];
                    s_miss[i]      = s_miss[n_keep];
                    s_miss[n_keep] = t;
                    continue;
                }
                for (int k = 0; k < n_ids; ++k) {
                    if (s_ids[k] == e) {
                        token_zero[k/n_used] |= 1ull << z;
                    }
                }
                s_slot[e] = st.n_slots + z;
                i++;
            }
        }

        // the copied misses in expert order, so that consecutive experts often get consecutive slots
        for (int i = n_keep + 1; i < n; ++i) {
            const int32_t k = s_miss[i];
            int j = i;
            for (; j > n_keep && s_uniq[s_miss[j - 1]] > s_uniq[k]; --j) {
                s_miss[j] = s_miss[j - 1];
            }
            s_miss[j] = k;
        }
        n_miss = n;
        n_host = n_keep;
    }
    __syncthreads();

    if (threadIdx.x < WARP_SIZE) {
        const int lane = threadIdx.x;
        for (int i = n_host; i < n_miss; ++i) {
            const int32_t k = s_miss[i];
            const int32_t e = s_uniq[k];
            const int32_t v = cache_victim(st, il, s_slot, lane);
            if (lane == 0 && v >= 0) {
                if (st.key_of[v] >= 0) {
                    st.map[st.key_of[v]] = -1;
                } else {
                    (*st.n_filled)++;
                }
                st.key_of[v] = il*st.n_expert + e;
                map[e]       = v;
                s_slot[e]    = v;
                cache_move(st, v, cache_class_of(st, il*st.n_expert + e));
                dst[n_ids + s_pos[k]] = e;
                st.log[3 + 2*(n_uniq - n_miss + i - n_host) + 0] = e;
                st.log[3 + 2*(n_uniq - n_miss + i - n_host) + 1] = v;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e      = s_ids[i];
        const int32_t s      = s_slot[e];
        const bool    host   = s >= st.n_slots;
        const bool    copied = dst[n_ids + s_pos[s_first[e] - 1]] >= 0;
        dst[i]           = skip_host && host ? -1 : s;
        dst[2*n_ids + i] = copied || host ? -1 : s;
        dst[3*n_ids + i] = copied ? s : -1;
        if (carry != nullptr) {
            dst[4*n_ids + i] = host ? e : -1;
        }
    }

    if (threadIdx.x == 0) {
        st.log[0] = n_uniq - n_miss;
        st.log[1] = n_miss - n_host;
        st.log[2] = n_tokens;
    }
}

static __global__ void cache_book(const cache_state st, const int il) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int n_hit  = st.log[0];
    const int n_miss = st.log[1];

    for (int k = threadIdx.x; k < n_hit; k += blockDim.x) {
        cache_use(st, il, il*st.n_expert + st.log[3 + 2*k]);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int k = 0; k < n_hit + n_miss; ++k) {
            cache_move(st, st.log[3 + 2*k + 1], cache_class_of(st, il*st.n_expert + st.log[3 + 2*k]));
        }
        st.clock[il]             += st.log[2];
        st.clock[st.n_layer + 0] += n_hit;
        st.clock[st.n_layer + 1] += n_miss;
        st.log[0] = 0;
        st.log[1] = 0;
        st.log[2] = 0;
    }
}

// ggml_internal_cache_assign: give a cache slot to each selected expert of a layer
// args: ids I32 [n_used, n_tokens]: the selected experts, in [0, n_expert), then map, lru, crf, last_use, clock, decay, and carry for a share
// params: layer, n_slots, n_class, and for a share: the share of the misses in 1/65536, n_zero
// dst:  I32 [n_used*n_tokens, 4]: the slot of each selected expert, the expert to copy to that slot (-1 if none),
//       the slot if the expert was cached (else -1), the slot if the expert is copied (else -1)
// a miss takes an empty slot, else the least recently used slot of each class with the max age/2^class
// with a share, dst is [n_used*n_tokens, 5]: once all the slots are in use, the share of the misses with the lowest CRF is left to the host.
// such an expert is not cached: its slot is one of the n_zero slots after the cached ones, which no other expert of its tokens has (a miss
// that gets none is copied), it is -1 in the two planes after it, and the last plane has the expert, -1 for the others
// one more param (Z6, L23), 0 if not set: with 1 the slot of an expert left to the host is -1 in the first plane too, a matmul then skips it
// the CRF and the list position of the hits, the clock and the counters are left to ggml_internal_cache_book,
// which must run before the next assign on the same state
static size_t ggml_cuda_internal_cache_assign_smem(const ggml_tensor * op) {
    return (2*op->src[3]->ne[0] + 4*ggml_nelements(op->src[0]))*sizeof(int32_t);
}

static bool ggml_cuda_internal_cache_assign_supported(const ggml_tensor * op) {
    const ggml_tensor * ids = op->src[0];
    if (ids == nullptr || op->src[1] == nullptr || !cache_state_supported(op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6])) {
        return false;
    }
    const cache_state st    = cache_state_init(op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6]);
    const int64_t     n_ids = ggml_nelements(ids);

    const ggml_tensor * carry = op->src[7];
    if (carry != nullptr) {
        const int64_t share_q = op->op_params[GGML_INTERNAL_OP_PARAMS + 3];
        const int64_t n_zero  = op->op_params[GGML_INTERNAL_OP_PARAMS + 4];
        if (carry->type != GGML_TYPE_I32 || !ggml_is_contiguous(carry) || ggml_nelements(carry) != st.n_layer ||
                share_q < 0 || share_q > 65536 || n_zero < 0 || n_zero > 64 || ggml_nrows(ids) > CUDA_CACHE_SHARE_MAX_TOKENS) {
            return false;
        }
    }

    return ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) &&
        op->ne[0] == n_ids && op->ne[1] == (carry != nullptr ? 5 : 4) && n_ids > 0 &&
        std::min<int64_t>(n_ids, st.n_expert) <= std::min(st.n_slots, st.n_log) &&
        ggml_cuda_internal_cache_assign_smem(op) <= CUDA_CACHE_MAX_SMEM;
}

static void ggml_cuda_internal_cache_assign(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids   = dst->src[0];
    const ggml_tensor * carry = dst->src[7];
    const int32_t       il    = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];

    const cache_state st = cache_state_init(dst, dst->src[1], dst->src[2], dst->src[3], dst->src[4], dst->src[5], dst->src[6]);

    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(CUDA_CACHE_BLOCK_SIZE), ggml_cuda_internal_cache_assign_smem(dst), ctx.stream());
    ggml_cuda_kernel_launch(cache_assign, launch_params,
        (const int32_t *) ids->data, (int32_t *) dst->data, carry ? (int32_t *) carry->data : nullptr, st, il,
        (int) ggml_nelements(ids), (int) ggml_nrows(ids),
        (uint32_t) dst->op_params[GGML_INTERNAL_OP_PARAMS + 3], (int) dst->op_params[GGML_INTERNAL_OP_PARAMS + 4],
        dst->op_params[GGML_INTERNAL_OP_PARAMS + 5] != 0);
}

// few blocks: the source is read over the bus, more loads in flight do not make it faster
static __global__ void cache_fill(
        const int32_t * fills_ptr, const char * host_ptr, char * dst_ptr, const int n, const int64_t row_size) {
    const int32_t * GGML_CUDA_RESTRICT fills = fills_ptr;
    const char    * GGML_CUDA_RESTRICT host  = host_ptr;
    char          * GGML_CUDA_RESTRICT dst   = dst_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int64_t i0 = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t di = (int64_t) gridDim.x*blockDim.x;

    for (int k = 0; k < n; ++k) {
        const int32_t src_row = fills[n + k];
        if (src_row < 0) {
            continue;
        }
        const char * s = host + src_row*row_size;
        char       * d = dst  + fills[k]*row_size;

        int64_t n_vec = 0;
        if ((((uintptr_t) s | (uintptr_t) d) & 15) == 0) {
            const int4 * s4 = (const int4 *) s;
            int4       * d4 = (int4 *) d;
            n_vec = row_size/16;
            int64_t i = i0;
            // several loads in flight
            for (; i + 3*di < n_vec; i += 4*di) {
                const int4 a0 = s4[i + 0*di];
                const int4 a1 = s4[i + 1*di];
                const int4 a2 = s4[i + 2*di];
                const int4 a3 = s4[i + 3*di];
                d4[i + 0*di] = a0;
                d4[i + 1*di] = a1;
                d4[i + 2*di] = a2;
                d4[i + 3*di] = a3;
            }
            for (; i < n_vec; i += di) {
                d4[i] = s4[i];
            }
        }
        for (int64_t i = 16*n_vec + i0; i < row_size; i += di) {
            d[i] = s[i];
        }
    }
}

// ggml_internal_cache_fill: copy rows from host memory to rows of a tensor
// args: fills I32 [n, 2 or more]: the row of the tensor, then the row of the host memory to copy there, -1 for none
//       rows  any type, the rows are the slices of dimension dim
// params: address of the host memory (int64), dim
// the result is fills, in place: a node that reads the copied rows takes their rows from the result, so that it follows the copy
static const char * ggml_cuda_internal_cache_fill_host(const ggml_tensor * op) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(addr));
    return (const char *) (intptr_t) addr;
}

// true if the device reads and writes the host memory at its host address
static bool ggml_cuda_internal_host_mapped(const void * ptr) {
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeHost && attr.devicePointer == ptr;
}

static bool ggml_cuda_internal_cache_fill_supported(const ggml_tensor * op) {
    const ggml_tensor * fills = op->src[0];
    const ggml_tensor * rows  = op->src[1];
    const int32_t       dim   = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    if (fills == nullptr || fills->type != GGML_TYPE_I32 || !ggml_is_contiguous(fills) || fills->ne[1] < 2 ||
            rows == nullptr || dim < 0 || dim >= GGML_MAX_DIMS || !ggml_is_contiguous(rows)) {
        return false;
    }

    // the device must be able to read the host memory at its host address, a graph that is only measured has none
    const char * host = ggml_cuda_internal_cache_fill_host(op);
    return host == nullptr || ggml_cuda_internal_host_mapped(host);
}

static bool cache_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a->buffer == b->buffer && a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// stream dst waits for the work that stream src got so far
static void cache_stream_wait(ggml_cuda_internal_async & as, cudaStream_t dst, cudaStream_t src) {
    if (as.event == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&as.event, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(as.event, src));
    CUDA_CHECK(cudaStreamWaitEvent(dst, as.event, 0));
}

static cudaStream_t cache_side_stream(ggml_cuda_internal_async & as, const int i) {
    if (as.streams[i] == nullptr) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&as.streams[i], cudaStreamNonBlocking));
    }
    return as.streams[i];
}

static void cache_join_fills(ggml_backend_cuda_context & ctx) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    for (int i = 0; i < std::min<int>(as.fills.size(), CUDA_CACHE_FILL_STREAMS); ++i) {
        cache_stream_wait(as, ctx.stream(), as.streams[i]);
    }
    as.fills.clear();
}

// the copies run on side streams next to the nodes after them, until a node takes the result of one of them:
// the cached rows are read while the missing ones are copied, and the copies of a layer run next to each other
static void ggml_cuda_internal_cache_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const ggml_tensor * rows = dst->src[1];
    const int32_t       dim  = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const char        * host = ggml_cuda_internal_cache_fill_host(dst);
    GGML_ASSERT(host != nullptr);

    // a copy to the rows of an open copy runs after it
    for (const ggml_tensor * open : as.fills) {
        if (cache_overlap(open->src[1], rows)) {
            cache_join_fills(ctx);
            break;
        }
    }

    cudaStream_t side = cache_side_stream(as, as.fills.size() % CUDA_CACHE_FILL_STREAMS);
    cache_stream_wait(as, side, ctx.stream());
    as.fills.push_back(dst);

    // the result is the list, in place
    const ggml_cuda_kernel_launch_params launch_params(dim3(CUDA_CACHE_FILL_BLOCKS), dim3(CUDA_CACHE_BLOCK_SIZE), 0, side);
    ggml_cuda_kernel_launch(cache_fill, launch_params,
        (const int32_t *) dst->data, host, (char *) rows->data, (int) dst->ne[0], (int64_t) rows->nb[dim]);
}

// ggml_internal_cache_book: the part of ggml_internal_cache_assign that its result does not need, in place on lru:
// the CRF and the promotion of the hits, then the misses again so that the lists end as if the hits were promoted first, the clock, the counters
// args: lru, the result of the assign (not read), crf, last_use, clock, decay
// params: layer, n_slots, n_class
static bool ggml_cuda_internal_cache_book_supported(const ggml_tensor * op) {
    return cache_state_supported(op, nullptr, op->src[0], op->src[2], op->src[3], op->src[4], op->src[5]) &&
        op->type == GGML_TYPE_I32 && ggml_is_contiguous(op);
}

// on a side stream until a node takes a tensor of the state that it updates
static void ggml_cuda_internal_cache_book(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const int32_t il = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];

    const cache_state st = cache_state_init(dst, nullptr, dst, dst->src[2], dst->src[3], dst->src[4], dst->src[5]);

    cudaStream_t side = cache_side_stream(as, CUDA_CACHE_FILL_STREAMS);
    cache_stream_wait(as, side, ctx.stream());
    as.books.push_back(dst);

    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(CUDA_CACHE_BLOCK_SIZE), 0, side);
    ggml_cuda_kernel_launch(cache_book, launch_params, st, il);
}

static bool cache_is_fill(const ggml_tensor * node) {
    const char * id = ggml_internal_op_id(node);
    return id != nullptr && strcmp(id, "ggml_internal_cache_fill") == 0;
}

// true if the node takes the result of an open copy, also through views
// a copy that takes it only passes the list on
static bool cache_reads_fill(const ggml_cuda_internal_async & as, const ggml_tensor * node) {
    if (cache_is_fill(node)) {
        return false;
    }
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        for (const ggml_tensor * src = node->src[j]; src != nullptr; src = ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr) {
            if (std::find(as.fills.begin(), as.fills.end(), src) != as.fills.end()) {
                return true;
            }
        }
    }
    return false;
}

// a function of the host called from within the graph, e.g. to compute part of a layer on the CPU while the device computes the rest
//
// ggml_internal_host_call: copy tensors to host memory and call a function of the host
// args: cond I32, then up to 3 more tensors of any type
// params: address of the host memory (int64), of the function void (*)(void *) (int64) and of its argument (int64)
// the host memory gets the number of elements >= 0 of cond (int32) and, if it is not 0, the args from byte 64 on, one after the other,
// each padded to 64 bytes. Then the function is called, in any case
// result: I32 [1], that number
// the copy and the call run on a side stream next to the nodes after the op, until a node takes the result
// the function is called by the thread that queues the graph or waits for the backend, which has the threads of the application to compute:
// the stream waits for it on a thread of the CUDA runtime. If no thread comes in time, e.g. because it waits for the device
// in some other way, that thread calls the function
// the thread of the runtime spins while it waits: an application is slowed down by it when its own threads or other programs
// use all the CPUs
#define CUDA_HOST_CALL_MAX_ARGS 4
#define CUDA_HOST_CALL_ARGS 64
#define CUDA_HOST_CALL_TIMEOUT_MS 100

struct host_call_args {
    const char * data[CUDA_HOST_CALL_MAX_ARGS];
    int64_t      size[CUDA_HOST_CALL_MAX_ARGS];
    int          n;
};

// Z6 (L35): GGML_Z6_HOST_SEGNALI=1: the device and the host signal each other through host memory, without a function of the CUDA runtime.
// The kernel that copies the arguments then writes the number of the call, a thread of the backend that watches it calls the function and writes
// the number back, and the kernel that reads the result waits for it first. The function of the runtime starts about 50 us after the kernel before
// it and the stream goes on about 10 us after its return, with the signals both take 1-2 us. All the kernels are on the stream of the context, one
// call at a time: the kernel that waits comes when the device has nothing else to do in this stream
// The wait of the kernel ends after CUDA_HOST_SIGNAL_CYCLES, before the timeout of a device with a display, and the next synchronize aborts
struct host_signals {
    alignas(64) uint64_t call; // device -> host: index of the request (high half) and number of the call (low half), from 1
    alignas(64) uint32_t done; // host -> device: number of the last call whose function has returned
    alignas(64) uint32_t late; // device -> host: number of a call that the device did not wait for any longer
};
#define CUDA_HOST_SIGNAL_CYCLES (3ll << 30) // 1.7 s at 1.9 GHz
#define CUDA_HOST_SIGNAL_SEEN   16          // in signals_state: [0] number of the last call, [16] the one that the first block has seen done

#define CUDA_PEER_STATE 48 // [0] number of the last put, [16] last message that the first block has seen, [32] blocks of the put that are done (see ggml_internal_peer_put)

// Z6 (L47): another device that computes some of the rows of a call (see ggml_internal_hot_rows), with signals of its own
struct host_helper {
    uint32_t       * state; // device memory: [0] number of the last call, nullptr = only the host computes the call
    uint32_t       * call;  // host memory, as in hot_args
    const uint32_t * done;
    uint32_t       * late;
};

// the block waits until the function of the last call has returned. first: the block that reads the host memory, the others read what it has seen
static __device__ __forceinline__ void host_signal_wait(host_signals * signals, uint32_t * state, const bool first, const host_helper helper = {}) {
    if (threadIdx.x == 0) {
        const uint32_t n = *(volatile uint32_t *) &state[0];
        const volatile uint32_t * done = first ? &signals->done : &state[CUDA_HOST_SIGNAL_SEEN];
        const long long t0 = clock64();
        while (*done != n) {
            if (clock64() - t0 > CUDA_HOST_SIGNAL_CYCLES) {
                if (first) {
                    *(volatile uint32_t *) &signals->late = n;
                }
                break;
            }
        }
        if (first && helper.state != nullptr) {
            const uint32_t m = *(volatile uint32_t *) &helper.state[0];
            while ((int32_t) (*(const volatile uint32_t *) helper.done - m) < 0) {
                const long long dt = clock64() - t0;
                if (dt > CUDA_HOST_SIGNAL_CYCLES || (dt > (1ll << 26) && *(volatile uint32_t *) helper.late != 0)) {
                    *(volatile uint32_t *) helper.late = m;
                    break;
                }
            }
        }
        if (first) {
            *(volatile uint32_t *) &state[CUDA_HOST_SIGNAL_SEEN] = n;
        }
        __threadfence_system(); // the reads of the block after this one see what the host wrote before its signal
    }
    __syncthreads();
}

static __global__ void host_wait(host_signals * signals, uint32_t * state) {
    host_signal_wait(signals, state, true);
}

// one block, the arguments are small
// signals, state, request: Z6 (L35), signals = nullptr without it
// helper: Z6 (L47)
static __global__ void host_call_store(const host_call_args args, char * host_ptr, int32_t * dst_ptr, host_signals * signals, uint32_t * state, const uint32_t request,
        const host_helper helper) {
    char    * GGML_CUDA_RESTRICT host = host_ptr;
    int32_t * GGML_CUDA_RESTRICT dst  = dst_ptr;

    __shared__ int count;
    if (threadIdx.x == 0) {
        count = 0;
    }
    __syncthreads();

    const int32_t * cond = (const int32_t *) args.data[0];
    int n = 0;
    for (int64_t i = threadIdx.x; i < args.size[0]/4; i += blockDim.x) {
        n += cond[i] >= 0;
    }
    if (n > 0) {
        atomicAdd(&count, n);
    }
    __syncthreads();

    if (count > 0) {
        int64_t offset = CUDA_HOST_CALL_ARGS;
        for (int a = 0; a < args.n; ++a) {
            const char * s = args.data[a];
            char       * d = host + offset;
            if ((((uintptr_t) s | (uintptr_t) d | (uintptr_t) args.size[a]) & 15) == 0) {
                for (int64_t i = threadIdx.x; i < args.size[a]/16; i += blockDim.x) {
                    ((int4 *) d)[i] = ((const int4 *) s)[i];
                }
            } else if ((((uintptr_t) s | (uintptr_t) args.size[a]) & 3) == 0) {
                for (int64_t i = threadIdx.x; i < args.size[a]/4; i += blockDim.x) {
                    ((int32_t *) d)[i] = ((const int32_t *) s)[i];
                }
            } else {
                for (int64_t i = threadIdx.x; i < args.size[a]; i += blockDim.x) {
                    d[i] = s[i];
                }
            }
            offset += (args.size[a] + 63) & ~(int64_t) 63;
        }
    }

    if (threadIdx.x == 0) {
        dst[0]            = count;
        *(int32_t *) host = count;
    }

    // the host reads the memory after the kernel, or after the signal
    __threadfence_system();

    if (signals != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0) {
            const uint32_t n = state[0] + 1;
            state[0] = n;
            *(volatile uint64_t *) &signals->call = ((uint64_t) request << 32) | n;
            if (helper.state != nullptr) {
                const uint32_t m = helper.state[0] + 1;
                helper.state[0] = m;
                *(volatile uint32_t *) helper.call = m;
            }
        }
    }
}

// Z6: GGML_Z6_HOST_TEMPI=1: how long the host calls take, printed when the process ends: from the request to its function (attesa), the function
// (calcolo), from its end to the thread of the runtime that lets the stream go on (ritorno). With L35 only calcolo, and from its end to the next call
// of the same device within 2 ms (GPU)
struct host_call_times {
    using clock = std::chrono::steady_clock;
    const bool on = [] {
        const char * env = getenv("GGML_Z6_HOST_TEMPI");
        return env != nullptr && strcmp(env, "1") == 0;
    }();
    std::mutex         mutex;
    std::vector<float> us[4];
    void add(int i, clock::time_point a, clock::time_point b) {
        std::lock_guard<std::mutex> lock(mutex);
        us[i].push_back(std::chrono::duration<float, std::micro>(b - a).count());
    }
    ~host_call_times() {
        const char * names[] = { "attesa", "calcolo", "ritorno", "GPU" };
        for (int i = 0; i < 4 && on; ++i) {
            auto & v = us[i];
            if (v.empty()) {
                continue;
            }
            double sum = 0.0;
            for (float x : v) {
                sum += x;
            }
            std::sort(v.begin(), v.end());
            fprintf(stderr, "Z6 host call, %-8s %8zu chiamate, media %7.1f us, p10 %7.1f, mediana %7.1f, p90 %7.1f, p99 %7.1f, max %9.1f\n", names[i], v.size(),
                sum/v.size(), v[v.size()/10], v[v.size()/2], v[v.size()*9/10], v[v.size()*99/100], v.back());
        }
    }
};
static host_call_times g_host_call_times;

static void host_call_run(ggml_cuda_internal_async::host_request * req) {
    if (g_host_call_times.on) {
        const auto t0 = host_call_times::clock::now();
        req->fn(req->user);
        req->t_end = host_call_times::clock::now();
        g_host_call_times.add(0, req->t_post, t0);
        g_host_call_times.add(1, t0, req->t_end);
        req->n_served.fetch_add(1);
        return;
    }
    req->fn(req->user);
    req->n_served.fetch_add(1);
}

// call the function of the host call that waits for it, if any
static void host_call_serve(ggml_cuda_internal_async & as) {
    ggml_cuda_internal_async::host_request * req = as.pending.exchange(nullptr);
    if (req != nullptr) {
        host_call_run(req);
    }
}

// Z6 (24/12/2026): LLAMA_Z6_LOOKUP_GRAFO_MULTI=1 puts host calls on more devices. A thread that waits for the stream of one device must
// then also call the functions of the others: the stream may wait for a copy that waits for them, and without this each of those calls
// runs only after CUDA_HOST_CALL_TIMEOUT_MS. The contexts with host calls are in this table, without the variable it stays empty.
#define CUDA_HOST_CALL_MAX_CTX 32
static std::atomic<ggml_cuda_internal_async *> g_host_call_ctx[CUDA_HOST_CALL_MAX_CTX];

static bool host_call_multi() {
    static const bool on = [] {
        const char * env = getenv("LLAMA_Z6_LOOKUP_GRAFO_MULTI");
        return env != nullptr && strcmp(env, "1") == 0;
    }();
    return on;
}

static void host_call_register(ggml_cuda_internal_async & as) {
    if (!host_call_multi()) {
        return;
    }
    for (auto & slot : g_host_call_ctx) {
        ggml_cuda_internal_async * expected = nullptr;
        if (slot.load() == &as || slot.compare_exchange_strong(expected, &as)) {
            return;
        }
    }
    GGML_LOG_WARN("%s: more than %d contexts with host calls, those of this one are only called while its own stream is waited for\n",
        __func__, CUDA_HOST_CALL_MAX_CTX);
}

static void host_call_unregister(ggml_cuda_internal_async & as) {
    for (auto & slot : g_host_call_ctx) {
        ggml_cuda_internal_async * expected = &as;
        slot.compare_exchange_strong(expected, nullptr);
    }
}

// true if a context of the table has host calls (always false without the variable)
static bool host_call_any() {
    for (auto & slot : g_host_call_ctx) {
        if (slot.load(std::memory_order_relaxed) != nullptr) {
            return true;
        }
    }
    return false;
}

// host_call_serve for the context that is waited for, then for the others of the table
static void host_call_serve_all(ggml_cuda_internal_async & as) {
    host_call_serve(as);
    if (!host_call_multi()) {
        return;
    }
    for (auto & slot : g_host_call_ctx) {
        ggml_cuda_internal_async * other = slot.load(std::memory_order_acquire);
        if (other != nullptr && other != &as && other->pending.load(std::memory_order_relaxed) != nullptr) {
            host_call_serve(*other);
        }
    }
}

// one step of a wait without a system call
static inline void host_call_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(_M_ARM64)
    __yield();
#endif
}

// Z6 (L27): GGML_Z6_HOST_DIRETTA=1: the thread of the runtime calls the function itself. For functions that have threads of their own to compute
// (LLAMA_Z6_SQUADRA=1): no wait until the thread that queues the graphs ends the launch that it is in
static bool host_call_signals(); // Z6 (L35), below: also there the function runs on another thread than that of the graphs
static bool host_call_direct() {
    static const bool on = [] {
        const char * env = getenv("GGML_Z6_HOST_DIRETTA");
        return (env != nullptr && strcmp(env, "1") == 0) || host_call_signals();
    }();
    return on;
}

// Z6 (L35)
static bool host_call_signals() {
    static const bool on = [] {
        const char * env = getenv("GGML_Z6_HOST_SEGNALI");
        const bool   res = env != nullptr && strcmp(env, "1") == 0;
        if (res) {
            GGML_LOG_INFO("Z6: GGML_Z6_HOST_SEGNALI=1: the device calls the host and waits for it through host memory\n");
        }
        return res;
    }();
    return on;
}

// the thread that watches the calls of all the contexts with signals. It spins while a graph runs, and for 50 ms after it
struct host_signal_thread {
    std::atomic<ggml_cuda_internal_async *> ctx[CUDA_HOST_CALL_MAX_CTX] = {};
    std::atomic<int>        n_ctx{0};
    std::atomic<uint64_t>   n_pass{0};  // passes over the contexts
    std::atomic<uint64_t>   n_wake{0};
    std::atomic<bool>       asleep{false};
    std::atomic<bool>       stop{false};
    std::mutex              mutex;
    std::condition_variable cv;
    std::thread             thread;

    ~host_signal_thread() {
        if (thread.joinable()) {
            stop = true;
            wake();
            thread.join();
        }
    }

    void wake() {
        n_wake.fetch_add(1);
        if (asleep.load()) {
            std::lock_guard<std::mutex> lock(mutex);
            cv.notify_all();
        }
    }

    bool add(ggml_cuda_internal_async * as) {
        std::lock_guard<std::mutex> lock(mutex);
        int i = 0;
        while (i < CUDA_HOST_CALL_MAX_CTX && ctx[i].load() != nullptr) {
            ++i;
        }
        if (i == CUDA_HOST_CALL_MAX_CTX) {
            return false;
        }
        ctx[i].store(as);
        n_ctx.store(std::max(n_ctx.load(), i + 1));
        if (!thread.joinable()) {
            thread = std::thread([this] { watch(); });
        }
        return true;
    }

    // the context has no graph in flight. After the return the thread does not use it
    void remove(ggml_cuda_internal_async * as) {
        for (auto & slot : ctx) {
            ggml_cuda_internal_async * expected = as;
            if (slot.compare_exchange_strong(expected, nullptr)) {
                const uint64_t n = n_pass.load();
                while (!asleep.load() && n_pass.load() < n + 2) {
                    std::this_thread::yield();
                }
            }
        }
    }

    // true if a call was served
    static bool serve(ggml_cuda_internal_async & as) {
        const uint64_t call = __atomic_load_n(&as.signals->call, __ATOMIC_ACQUIRE);
        const uint32_t n    = (uint32_t) call;
        if (n == as.signals_last) {
            return false;
        }
        ggml_cuda_internal_async::host_request * req = as.requests[call >> 32].get();
        const auto t0 = g_host_call_times.on ? host_call_times::clock::now() : host_call_times::clock::time_point();
        if (g_host_call_times.on && t0 - as.signals_end < std::chrono::milliseconds(2)) {
            g_host_call_times.add(3, as.signals_end, t0);
        }
        req->fn(req->user);
        as.signals_last = n;
        __atomic_store_n(&as.signals->done, n, __ATOMIC_RELEASE);
        if (g_host_call_times.on) {
            as.signals_end = host_call_times::clock::now();
            g_host_call_times.add(1, t0, as.signals_end);
        }
        return true;
    }

    void watch() {
        auto t0 = std::chrono::steady_clock::now();
        uint64_t pass = 0;
        for (uint32_t i = 1; !stop.load(std::memory_order_relaxed); ++i) {
            const uint64_t n_wake_seen = n_wake.load();
            bool served  = false;
            bool running = false;
            const int n = n_ctx.load(std::memory_order_acquire);
            for (int j = 0; j < n; ++j) {
                ggml_cuda_internal_async * as = ctx[j].load(std::memory_order_acquire);
                if (as != nullptr) {
                    served  = serve(*as) || served;
                    running = running || as->signals_running.load(std::memory_order_relaxed);
                }
            }
            n_pass.store(++pass, std::memory_order_release);
            if (served) {
                i  = 0;
                t0 = std::chrono::steady_clock::now();
                continue;
            }
            host_call_relax();
            if (i % 4096 != 0) {
                continue;
            }
            if (running) {
                t0 = std::chrono::steady_clock::now();
            } else if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(50)) {
                std::unique_lock<std::mutex> lock(mutex);
                asleep.store(true);
                cv.wait(lock, [&] { return n_wake.load() != n_wake_seen; });
                asleep.store(false);
                t0 = std::chrono::steady_clock::now();
            }
        }
    }
};

static host_signal_thread & host_signal_watcher() {
    static host_signal_thread res;
    return res;
}

// the memory of the signals of a context, with the first call. False if there is none
static bool host_signals_init(ggml_backend_cuda_context & ctx) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    if (as.signals != nullptr) {
        return true;
    }
    void * host = nullptr;
    CUDA_CHECK(cudaHostAlloc(&host, sizeof(host_signals), cudaHostAllocPortable | cudaHostAllocMapped));
    memset(host, 0, sizeof(host_signals));
    CUDA_CHECK(cudaMalloc((void **) &as.signals_state, 2*CUDA_HOST_SIGNAL_SEEN*sizeof(uint32_t)));
    // not on the stream of the context, which may be in a capture
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaMemsetAsync(as.signals_state, 0, 2*CUDA_HOST_SIGNAL_SEEN*sizeof(uint32_t), stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaStreamDestroy(stream));
    as.signals         = (host_signals *) host;
    as.signals_last    = 0;
    as.signals_running = true;
    if (!host_signal_watcher().add(&as)) {
        GGML_ABORT("GGML_Z6_HOST_SEGNALI: more than %d contexts with host calls", CUDA_HOST_CALL_MAX_CTX);
    }
    host_signal_watcher().wake();
    return true;
}

// on a thread of the CUDA runtime, one call at a time: they are on one stream
static void CUDART_CB host_call_gate(void * data) {
    ggml_cuda_internal_async::host_request * req = (ggml_cuda_internal_async::host_request *) data;

    if (host_call_direct()) {
        if (g_host_call_times.on) {
            req->t_post = host_call_times::clock::now();
        }
        host_call_run(req);
        return;
    }

    const int64_t n = req->n_served.load();
    if (g_host_call_times.on) {
        req->t_post = host_call_times::clock::now();
    }
    req->as->pending.store(req);

    // the wait yields only now and then: a loop of yields is a loop of system calls, and those slow down the thread that computes
    // on the other logical CPU of the core
    const auto t0 = std::chrono::steady_clock::now();
    for (int64_t i = 1; req->n_served.load() == n; ++i) {
        if (i % 1024 != 0) {
            host_call_relax();
            continue;
        }
        std::this_thread::yield();
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(CUDA_HOST_CALL_TIMEOUT_MS)) {
            ggml_cuda_internal_async::host_request * expected = req;
            if (req->as->pending.compare_exchange_strong(expected, nullptr)) {
                host_call_run(req);
            }
        }
    }
    if (g_host_call_times.on) {
        g_host_call_times.add(2, req->t_end, host_call_times::clock::now());
    }
}

static void * ggml_cuda_internal_address(const ggml_tensor * op, const int i) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS + 2*i], sizeof(addr));
    return (void *) (intptr_t) addr;
}

// Z6 (L47): the helper of a host call, param i of the op: address of 4 int64 in host memory { state (device memory), call, done, late }, 0 = none
static host_helper ggml_cuda_internal_helper(const ggml_tensor * op, const int i) {
    const int64_t * p = (const int64_t *) ggml_cuda_internal_address(op, i);
    if (p == nullptr) {
        return {};
    }
    return { (uint32_t *) (intptr_t) p[0], (uint32_t *) (intptr_t) p[1], (const uint32_t *) (intptr_t) p[2], (uint32_t *) (intptr_t) p[3] };
}

static bool ggml_cuda_internal_host_call_supported(const ggml_tensor * op) {
    int n_args = 0;
    while (n_args < GGML_MAX_SRC && op->src[n_args] != nullptr) {
        if (!ggml_is_contiguous(op->src[n_args])) {
            return false;
        }
        n_args++;
    }
    if (n_args == 0 || n_args > CUDA_HOST_CALL_MAX_ARGS || op->src[0]->type != GGML_TYPE_I32 || op->type != GGML_TYPE_I32 || ggml_nelements(op) != 1) {
        return false;
    }

    // a graph that is only measured has no host memory
    const void * host = ggml_cuda_internal_address(op, 0);
    return host == nullptr || ((uintptr_t) host % 64 == 0 && ggml_cuda_internal_host_mapped(host) && ggml_cuda_internal_address(op, 1) != nullptr);
}

static void ggml_cuda_internal_host_call(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;

    host_call_args args = {};
    while (args.n < CUDA_HOST_CALL_MAX_ARGS && dst->src[args.n] != nullptr) {
        args.data[args.n] = (const char *) dst->src[args.n]->data;
        args.size[args.n] = ggml_nbytes(dst->src[args.n]);
        args.n++;
    }
    char * host = (char *) ggml_cuda_internal_address(dst, 0);
    GGML_ASSERT(host != nullptr);

    // the request of the call, also for the graphs that capture it
    void (*fn)(void *) = (void (*)(void *)) ggml_cuda_internal_address(dst, 1);
    void * user        = ggml_cuda_internal_address(dst, 2);
    ggml_cuda_internal_async::host_request * req = nullptr;
    for (const auto & r : as.requests) {
        if (r->fn == fn && r->user == user) {
            req = r.get();
        }
    }
    if (req == nullptr) {
        as.requests.push_back(std::make_unique<ggml_cuda_internal_async::host_request>());
        req = as.requests.back().get();
        req->as   = &as;
        req->fn   = fn;
        req->user = user;
        if (!host_call_signals()) {
            host_call_register(as);
        }
    }

    if (host_call_signals() && host_signals_init(ctx)) {
        uint32_t index = 0;
        while (as.requests[index].get() != req) {
            ++index;
        }
        host_call_store<<<1, CUDA_CACHE_BLOCK_SIZE, 0, ctx.stream()>>>(args, host, (int32_t *) dst->data, as.signals, as.signals_state, index, ggml_cuda_internal_helper(dst, 3));
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    GGML_ASSERT(ggml_cuda_internal_address(dst, 3) == nullptr && "a call with a helper needs GGML_Z6_HOST_SEGNALI=1");

    cudaStream_t side = cache_side_stream(as, CUDA_CACHE_FILL_STREAMS + 1);
    cache_stream_wait(as, side, ctx.stream());

    // without a capture, the function is called before the call joins
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
    int64_t n_served = -1;
    if (capture == cudaStreamCaptureStatusNone) {
        n_served = req->n_served.load() + 1;
        for (const auto & w : as.waits) {
            n_served += w.first == req && w.second >= 0;
        }
    }
    as.calls.push_back(dst);
    as.waits.emplace_back(req, n_served);

    // a plain launch: the kernel must not start before the function of the call before it has returned
    host_call_store<<<1, CUDA_CACHE_BLOCK_SIZE, 0, side>>>(args, host, (int32_t *) dst->data, nullptr, nullptr, 0, host_helper{});
    CUDA_CHECK(cudaGetLastError());

    // a node that writes to the arguments waits for the copy, not for the function
    if (as.event_call == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&as.event_call, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(as.event_call, side));

#if CUDART_VERSION >= 13040
    // the runtime spins while it waits for the copy, the function starts a few us earlier than with cudaLaunchHostFunc
    CUDA_CHECK(cudaLaunchHostFunc_v2(side, host_call_gate, req, cudaHostTaskSpinWait));
#else
    CUDA_CHECK(cudaLaunchHostFunc(side, host_call_gate, req));
#endif // CUDART_VERSION >= 13040
}

// grid: [rows, chunks of a row]
template <bool vec4>
static __global__ void host_add(const int32_t * ticket, const int32_t * rows, const float * host_ptr, float * dst_ptr, const int64_t ne0) {
    const float * GGML_CUDA_RESTRICT host = host_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int64_t k = blockIdx.x;
    const int64_t i = (int64_t) blockIdx.y*blockDim.x + threadIdx.x;

    if (ticket[0] == 0 || (rows != nullptr && rows[k] < 0)) {
        return;
    }

    // 4 elements per load: the reads of the host memory are bound by their latency
    if (vec4) {
        if (i < ne0/4) {
            const int64_t j = k*(ne0/4) + i;
            const float4  a = ((const float4 *) dst)[j];
            const float4  b = ((const float4 *) host)[j];
            ((float4 *) dst)[j] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        }
    } else if (i < ne0) {
        dst[k*ne0 + i] += host[k*ne0 + i];
    }
}

// ggml_internal_host_add: add rows that the function of a ggml_internal_host_call left in host memory, in place
// args: x F32, the result of the call, optional rows I32 with one element per row of x: the host memory has the rows with an element >= 0
//       more args are not read: with the arguments of the call here, the graph keeps them until the function has returned
// params: address of the host memory (int64), which has the layout of x
// the rows are added after the function returned, and only if the result of the call is not 0
static bool ggml_cuda_internal_host_add_supported(const ggml_tensor * op) {
    const ggml_tensor * x      = op->src[0];
    const ggml_tensor * ticket = op->src[1];
    const ggml_tensor * rows   = op->src[2];

    if (x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || op->type != GGML_TYPE_F32 || !ggml_are_same_shape(op, x) ||
            ticket == nullptr || ticket->type != GGML_TYPE_I32 || ggml_nelements(ticket) != 1 ||
            (rows != nullptr && (rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) || ggml_nelements(rows) != ggml_nrows(x)))) {
        return false;
    }

    // a graph that is only measured has no host memory
    const void * host = ggml_cuda_internal_address(op, 0);
    return host == nullptr || ((uintptr_t) host % sizeof(float) == 0 && ggml_cuda_internal_host_mapped(host));
}

static void ggml_cuda_internal_host_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ticket = dst->src[1];
    const ggml_tensor * rows   = dst->src[2];
    const float       * host   = (const float *) ggml_cuda_internal_address(dst, 0);
    GGML_ASSERT(host != nullptr);

    if (ctx.internal_async->signals != nullptr) {
        host_wait<<<1, 1, 0, ctx.stream()>>>(ctx.internal_async->signals, ctx.internal_async->signals_state);
        CUDA_CHECK(cudaGetLastError());
    }

    const bool    vec4 = dst->ne[0] % 4 == 0 && (((uintptr_t) dst->data | (uintptr_t) host) & 15) == 0;
    const int64_t n    = vec4 ? dst->ne[0]/4 : dst->ne[0];

    const dim3 grid(ggml_nrows(dst), (n + CUDA_CACHE_BLOCK_SIZE - 1)/CUDA_CACHE_BLOCK_SIZE);
    const ggml_cuda_kernel_launch_params launch_params(grid, dim3(CUDA_CACHE_BLOCK_SIZE), 0, ctx.stream());
    if (vec4) {
        ggml_cuda_kernel_launch(host_add<true>, launch_params,
            (const int32_t *) ticket->data, rows ? (const int32_t *) rows->data : nullptr, host, (float *) dst->data, (int64_t) dst->ne[0]);
    } else {
        ggml_cuda_kernel_launch(host_add<false>, launch_params,
            (const int32_t *) ticket->data, rows ? (const int32_t *) rows->data : nullptr, host, (float *) dst->data, (int64_t) dst->ne[0]);
    }
}

// ggml_internal_host_get (Z6, L27): the values that the function of a ggml_internal_host_call left in host memory
// args: the result of the call; more args are not read, as for ggml_internal_host_add
// params: address of the host memory (int64), which has the layout of the result; Z6 (L47): the helper of the call (see ggml_cuda_internal_helper)
static __global__ void host_get(const float * host_ptr, float * dst_ptr, const int64_t n, host_signals * signals, uint32_t * state, const host_helper helper) {
    const float * GGML_CUDA_RESTRICT host = host_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    if (signals != nullptr) {
        host_signal_wait(signals, state, blockIdx.x == 0, helper);
    }

    // 4 elements per load, as in host_add
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n/4) {
        ((float4 *) dst)[i] = ((const float4 *) host)[i];
    }
}

static bool ggml_cuda_internal_host_get_supported(const ggml_tensor * op) {
    const ggml_tensor * ticket = op->src[0];
    if (ticket == nullptr || ticket->type != GGML_TYPE_I32 || ggml_nelements(ticket) != 1 ||
            op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) || ggml_nelements(op) % 4 != 0) {
        return false;
    }

    // a graph that is only measured has no host memory
    const void * host = ggml_cuda_internal_address(op, 0);
    return host == nullptr || ((uintptr_t) host % 16 == 0 && ggml_cuda_internal_host_mapped(host));
}

static void ggml_cuda_internal_host_get(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const float * host = (const float *) ggml_cuda_internal_address(dst, 0);
    GGML_ASSERT(host != nullptr && (uintptr_t) dst->data % 16 == 0);

    const int64_t n = ggml_nelements(dst);
    const ggml_cuda_kernel_launch_params launch_params(dim3((n/4 + CUDA_CACHE_BLOCK_SIZE - 1)/CUDA_CACHE_BLOCK_SIZE), dim3(CUDA_CACHE_BLOCK_SIZE), 0, ctx.stream());
    ggml_cuda_kernel_launch(host_get, launch_params, host, (float *) dst->data, n, ctx.internal_async->signals, ctx.internal_async->signals_state,
        ggml_cuda_internal_helper(dst, 1));
}

// Z6 (L47): ggml_internal_hot_rows: the rows of a ggml_internal_host_call on another device whose experts this one keeps, while the host computes the
// others (see internal-hot.cuh). The other device waits for both in its ggml_internal_host_get
// args: state I32 [CUDA_PEER_STATE], with zeros at first; slots I32 [n_expert]: position of an expert in the next two, -1 = not here; the up and down
//       matrices, HOT_UP_SIZE and HOT_DOWN_SIZE bytes for each position (see llama-z6-hot.h); scratch memory, at least sizeof(hot_scratch) bytes
// params: address of 9 int64 in host memory: the addresses of ids, x, y, call, done and late (see hot_args), n_ids, n_tokens, the bits of the limit (F32)
// result: I32 [1], not written
static bool ggml_cuda_internal_hot_rows_supported(const ggml_tensor * op) {
    for (int i = 0; i < 5; ++i) {
        if (op->src[i] == nullptr || !ggml_is_contiguous(op->src[i])) {
            return false;
        }
    }
    const int64_t * p = (const int64_t *) ggml_cuda_internal_address(op, 0);
    if (p == nullptr || op->src[0]->type != GGML_TYPE_I32 || ggml_nelements(op->src[0]) < CUDA_PEER_STATE || op->src[1]->type != GGML_TYPE_I32 ||
            ggml_nbytes(op->src[2]) % HOT_UP_SIZE != 0 || ggml_nbytes(op->src[3]) % HOT_DOWN_SIZE != 0 || ggml_nbytes(op->src[4]) < sizeof(hot_scratch) ||
            p[6] < 1 || p[6] > HOT_MAX_IDS || p[7] < 1 || p[7] > HOT_MAX_TOKENS || p[6] % p[7] != 0) {
        return false;
    }
    for (int i = 0; i < 6; ++i) {
        if (p[i] % (i < 3 ? 16 : 4) != 0 || !ggml_cuda_internal_host_mapped((const void *) (intptr_t) p[i])) {
            return false;
        }
    }
    return true;
}

static void ggml_cuda_internal_hot_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int64_t * p = (const int64_t *) ggml_cuda_internal_address(dst, 0);
    const int32_t   limit = (int32_t) p[8];
    hot_args a = {};
    a.ids      = (const int32_t  *) (intptr_t) p[0];
    a.x        = (const float4   *) (intptr_t) p[1];
    a.y        = (float          *) (intptr_t) p[2];
    a.call     = (const uint32_t *) (intptr_t) p[3];
    a.done     = (uint32_t       *) (intptr_t) p[4];
    a.late     = (uint32_t       *) (intptr_t) p[5];
    a.n_ids    = (int) p[6];
    a.n_tokens = (int) p[7];
    memcpy(&a.limit, &limit, sizeof(a.limit));
    a.state    = (int32_t       *) dst->src[0]->data;
    a.slots    = (const int32_t *) dst->src[1]->data;
    a.up       = (const uint8_t *) dst->src[2]->data;
    a.down     = (const uint8_t *) dst->src[3]->data;
    a.s        = (hot_scratch   *) dst->src[4]->data;
    a.n_expert = (int) ggml_nelements(dst->src[1]);
    hot_launch(a, ctx.stream());
    CUDA_CHECK(cudaGetLastError());
}

// Many pairs of the same experts, with weights read once per group of 64 pairs.
// args: up, down, scratch; params: address of ggml_internal_hot_batch_call in host memory
// result: I32 [1], not written
static bool ggml_cuda_internal_host_readable(const void * ptr, const bool mapped) {
    if (ptr == nullptr) {
        return false;
    }
    cudaPointerAttributes attr = {};
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (attr.type == cudaMemoryTypeDevice) {
        return false;
    }
    return !mapped || (attr.type == cudaMemoryTypeHost && attr.devicePointer == ptr);
}

static bool ggml_cuda_internal_hot_batch_supported(const ggml_tensor * op) {
    for (int i = 0; i < 3; ++i) {
        if (op->src[i] == nullptr || !ggml_is_contiguous(op->src[i])) {
            return false;
        }
    }
    const ggml_internal_hot_batch_call * call =
        (const ggml_internal_hot_batch_call *) ggml_cuda_internal_address(op, 0);
    if (!ggml_cuda_internal_host_readable(call, false) || !ggml_cuda_internal_host_readable(call->pairs, false) ||
            !ggml_cuda_internal_host_readable(call->jobs, false)) {
        return false;
    }
    if (!ggml_cuda_internal_host_readable(call->x, true) || !ggml_cuda_internal_host_readable(call->y, true) ||
            ((uintptr_t) call->x & 15) != 0) {
        return false;
    }
    const size_t scratch = hot_batch_workspace_size(call->n_tokens, call->n_pairs, call->n_jobs);
    if (scratch == 0 || ggml_nbytes(op->src[2]) < scratch || ggml_nbytes(op->src[0]) == 0 ||
            ggml_nbytes(op->src[0]) % HOT_UP_SIZE != 0 || ggml_nbytes(op->src[1]) == 0 ||
            ggml_nbytes(op->src[1]) % HOT_DOWN_SIZE != 0) {
        return false;
    }
    const int64_t n_slots = std::min(ggml_nbytes(op->src[0])/HOT_UP_SIZE, ggml_nbytes(op->src[1])/HOT_DOWN_SIZE);
    std::vector<uint8_t> covered(call->n_pairs, 0);
    int64_t total = 0;
    for (int j = 0; j < call->n_jobs; ++j) {
        const int32_t slot  = call->jobs[3*j + 0];
        const int32_t first = call->jobs[3*j + 1];
        const int32_t count = call->jobs[3*j + 2];
        if (slot < 0 || slot >= n_slots || first < 0 || count < 0 || first > call->n_pairs - count) {
            return false;
        }
        for (int k = 0; k < count; ++k) {
            if (covered[first + k] != 0) {
                return false;
            }
            covered[first + k] = 1;
        }
        total += count;
    }
    if (total != call->n_pairs) {
        return false;
    }
    for (int i = 0; i < call->n_pairs; ++i) {
        if (call->pairs[i] < 0 || call->pairs[i] >= call->n_tokens) {
            return false;
        }
    }
    return true;
}

static void ggml_cuda_internal_hot_batch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_internal_hot_batch_call * call =
        (const ggml_internal_hot_batch_call *) ggml_cuda_internal_address(dst, 0);
    hot_batch_workspace w;
    hot_batch_workspace_init(dst->src[2]->data, call->n_tokens, call->n_pairs, call->n_jobs, w);
    hot_batch_launch(*call, w, (const uint8_t *) dst->src[0]->data, (const uint8_t *) dst->src[1]->data, ctx.stream());
    CUDA_CHECK(cudaGetLastError());
}

// The three-argument form is also accepted under the old name. The five-argument
// form remains the generation path and is unchanged.
static bool ggml_cuda_internal_hot_rows_any_supported(const ggml_tensor * op) {
    return op->src[3] == nullptr ? ggml_cuda_internal_hot_batch_supported(op) : ggml_cuda_internal_hot_rows_supported(op);
}

static void ggml_cuda_internal_hot_rows_any(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->src[3] == nullptr) {
        ggml_cuda_internal_hot_batch(ctx, dst);
    } else {
        ggml_cuda_internal_hot_rows(ctx, dst);
    }
}

// Z6 (L38): two devices that compute parts of the same layer pass tensors to each other through host memory while their graphs run, without the host:
// each one sends messages with put and waits for those of the other one with get. Both graphs are launched before, with their messages in the same order
//
// ggml_internal_peer_put: a tensor to host memory, then the number of the message
// args: x, contiguous, a multiple of 16 bytes; state I32 [CUDA_PEER_STATE]: device memory of this device and this peer, with zeros at first
// params: address of the host memory (int64) and of the signal (int64): a uint32_t in host memory, 0 at first
// result: I32 [1], that number, from 1
//
// ggml_internal_peer_get: a tensor from host memory, after the number of its message has come
// args: state, as above; optional: a tensor that is computed before, e.g. the result of a put; optional: the first and the last elements of each row of
//       the result, which this device has computed: the host memory has those in between
// params: addresses of the host memory and of the signal (int64), address of a uint32_t in host memory that is set if a wait ends without its message
//         (int64, see CUDA_HOST_SIGNAL_CYCLES), and the message (int32), relative to the number of the last put of this device: 0 = the answer to it,
//         1 = the one that this device answers
static __global__ void peer_put(const int4 * x_ptr, int4 * host_ptr, const int64_t n, int32_t * state, uint32_t * signal, int32_t * dst) {
    const int4 * GGML_CUDA_RESTRICT x    = x_ptr;
    int4       * GGML_CUDA_RESTRICT host = host_ptr;

    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        host[i] = x[i];
    }
    __threadfence_system();
    __syncthreads();

    if (threadIdx.x == 0 && (gridDim.x == 1 || atomicAdd(&state[32], 1) == (int) gridDim.x - 1)) {
        state[32] = 0;
        const int32_t m = state[0] + 1;
        state[0] = m;
        dst[0]   = m;
        __threadfence_system(); // the signal comes after the elements of all the blocks
        *(volatile uint32_t *) signal = (uint32_t) m;
    }
}

struct peer_get_args {
    const int4 * src[3]; // the first elements of the rows, those of the host memory, the last ones
    int          n[3];   // of a row, in int4
    int          rows;
};

static __global__ void peer_get(const peer_get_args a, int4 * dst_ptr, int32_t * state, const uint32_t * signal, uint32_t * late, const int message) {
    if (threadIdx.x == 0) {
        // one block reads the host memory, the others what it has seen
        const uint32_t m = *(volatile uint32_t *) &state[0] + message;
        const volatile uint32_t * seen = blockIdx.x == 0 ? signal : (const uint32_t *) &state[16];
        const long long t0 = clock64();
        while ((int32_t) (*seen - m) < 0) {
            const long long dt = clock64() - t0;
            if (dt > CUDA_HOST_SIGNAL_CYCLES || (dt > (1ll << 26) && *(volatile uint32_t *) late != 0)) {
                if (blockIdx.x == 0) {
                    *(volatile uint32_t *) late = m;
                }
                break;
            }
        }
        if (blockIdx.x == 0) {
            *(volatile uint32_t *) &state[16] = m;
        }
        __threadfence_system(); // the reads after this one see what the other device wrote before its signal
    }
    __syncthreads();

    int4 * GGML_CUDA_RESTRICT dst = dst_ptr;

    const int ne0 = a.n[0] + a.n[1] + a.n[2];
    const int i   = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < ne0*a.rows) {
        const int row = i/ne0;
        int       col = i - row*ne0;
        int       k   = 0;
        while (col >= a.n[k]) {
            col -= a.n[k++];
        }
        dst[i] = a.src[k][row*a.n[k] + col];
    }
}

// Z6 (L48): the values of each row that a top-k can need, to host memory: those that are at least the k-th largest one and a few more, in any order
// args: x F32 [n, n_rows], contiguous, n a multiple of TOP_ROWS_SEGMENT; state: device memory of this op, with zeros at first, see top_rows_state_size
//       optional: table I32 [n]: Z6 (L64): the number in place of column + first
// params: address of the host memory (int64): for each row the number of its values, then TOP_ROWS_MAX pairs of column + first (int32) and value (float).
//         A larger number: they are not all there; k (int32), first (int32); Z6 (L64): address of a signal in host memory (int64), or 0: how many times
//         this op has been computed with this state, written after all the values
// result: I32 [1], nothing
#define TOP_ROWS_GROUP   64                                     // values of a thread
#define TOP_ROWS_SEGMENT (TOP_ROWS_GROUP*CUDA_CACHE_BLOCK_SIZE) // values of a block
#define TOP_ROWS_MAX     511
#define TOP_ROWS_ROWS    8

struct top_rows_state {
    int32_t count[TOP_ROWS_ROWS];   // values of the row that are in the host memory
    int32_t done[16];               // [0] blocks that are done, [1] the last signal
    float   largest[TOP_ROWS_ROWS];
    int32_t limit[TOP_ROWS_ROWS];   // last bin of the values that are taken
    float   group[];                // the largest value of each group
};

// the distance from the largest value of the row
static __device__ __forceinline__ int top_rows_bin(const float largest, const float x) {
    return (int) fminf((largest - x)*4.0f, 255.0f); // 255 for a NaN
}

static __global__ void top_rows_groups(const float4 * x_ptr, top_rows_state * state) {
    const float4 * GGML_CUDA_RESTRICT x = x_ptr + (size_t) blockIdx.x*(TOP_ROWS_SEGMENT/4) + threadIdx.x;

    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < TOP_ROWS_GROUP/4; ++i) {
        const float4 v = x[i*CUDA_CACHE_BLOCK_SIZE];
        m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    state->group[blockIdx.x*blockDim.x + threadIdx.x] = m;
}

static __global__ void top_rows_limit(top_rows_state * state, const int n_groups, const int k) {
    __shared__ int   hist[CUDA_CACHE_BLOCK_SIZE];
    __shared__ float part[CUDA_CACHE_BLOCK_SIZE/32];

    const float * GGML_CUDA_RESTRICT group = state->group + (size_t) blockIdx.x*n_groups;

    hist[threadIdx.x] = 0;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n_groups; i += blockDim.x) {
        m = fmaxf(m, group[i]);
    }
    for (int o = 16; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_down_sync(0xffffffff, m, o));
    }
    if (threadIdx.x % 32 == 0) {
        part[threadIdx.x/32] = m;
    }
    __syncthreads();
    m = part[0];
    for (int i = 1; i < CUDA_CACHE_BLOCK_SIZE/32; ++i) {
        m = fmaxf(m, part[i]);
    }
    for (int i = threadIdx.x; i < n_groups; i += blockDim.x) {
        atomicAdd(&hist[top_rows_bin(m, group[i])], 1);
    }
    __syncthreads();

    // k groups have a value up to this bin, so the k-th largest value is not in a later one
    if (threadIdx.x == 0) {
        int b   = 0;
        int sum = hist[0];
        while (b < 255 && sum < k) {
            sum += hist[++b];
        }
        state->largest[blockIdx.x] = m;
        state->limit[blockIdx.x]   = b;
    }
}

static __global__ void top_rows_put(const float4 * x_ptr, top_rows_state * state, int2 * host, const int n_segments, const int n_rows, const int first,
        const int32_t * table, uint32_t * signal) {
    const int   row     = blockIdx.x/n_segments;
    const int   segment = blockIdx.x - row*n_segments;
    const float m       = state->largest[row];
    const int   b       = state->limit[row];

    if (top_rows_bin(m, state->group[blockIdx.x*blockDim.x + threadIdx.x]) <= b) {
        const float4 * GGML_CUDA_RESTRICT x = x_ptr + (size_t) blockIdx.x*(TOP_ROWS_SEGMENT/4) + threadIdx.x;
        int2 * GGML_CUDA_RESTRICT out = host + row*(TOP_ROWS_MAX + 1) + 1;
        for (int i = 0; i < TOP_ROWS_GROUP/4; ++i) {
            const float4 v    = x[i*CUDA_CACHE_BLOCK_SIZE];
            const float  a[4] = { v.x, v.y, v.z, v.w };
            for (int j = 0; j < 4; ++j) {
                if (top_rows_bin(m, a[j]) <= b) {
                    const int slot = atomicAdd(&state->count[row], 1);
                    if (slot < TOP_ROWS_MAX) {
                        const int col = segment*TOP_ROWS_SEGMENT + 4*(i*CUDA_CACHE_BLOCK_SIZE + (int) threadIdx.x) + j;
                        out[slot] = make_int2(table != nullptr ? table[col] : first + col, __float_as_int(a[j]));
                    }
                }
            }
        }
    }
    if (signal != nullptr) {
        __threadfence_system();
    } else {
        __threadfence();
    }
    __syncthreads();

    if (threadIdx.x == 0 && atomicAdd(&state->done[0], 1) == (int) gridDim.x - 1) {
        __threadfence();
        state->done[0] = 0;
        for (int r = 0; r < n_rows; ++r) {
            host[r*(TOP_ROWS_MAX + 1)] = make_int2(state->count[r], 0);
            state->count[r] = 0;
        }
        if (signal != nullptr) {
            const int n = state->done[1] + 1;
            state->done[1] = n;
            __threadfence_system();
            *signal = (uint32_t) n;
        }
    }
}

static bool ggml_cuda_internal_top_rows_supported(const ggml_tensor * op) {
    const ggml_tensor * x     = op->src[0];
    const ggml_tensor * state = op->src[1];
    if (x == nullptr || state == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[0] % TOP_ROWS_SEGMENT != 0 || ggml_nrows(x) > TOP_ROWS_ROWS ||
            !ggml_is_contiguous(state) || ggml_nbytes(state) < sizeof(top_rows_state) + ggml_nelements(x)/TOP_ROWS_GROUP*sizeof(float) ||
            op->type != GGML_TYPE_I32 || ggml_nelements(op) != 1) {
        return false;
    }
    const ggml_tensor * table  = op->src[2];
    const void        * host   = ggml_cuda_internal_address(op, 0);
    const void        * signal = ggml_cuda_internal_address(op, 2);
    return (uintptr_t) host % sizeof(int2) == 0 && ggml_cuda_internal_host_mapped(host) && (signal == nullptr || ggml_cuda_internal_host_mapped(signal)) &&
        (table == nullptr || (table->type == GGML_TYPE_I32 && ggml_is_contiguous(table) && ggml_nelements(table) == x->ne[0]));
}

static void ggml_cuda_internal_top_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    GGML_ASSERT((uintptr_t) x->data % sizeof(float4) == 0);

    top_rows_state * state      = (top_rows_state *) dst->src[1]->data;
    int2           * host       = (int2 *) ggml_cuda_internal_address(dst, 0);
    const int        k          = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const int        first      = dst->op_params[GGML_INTERNAL_OP_PARAMS + 3];
    const int        n_segments = (int) (x->ne[0]/TOP_ROWS_SEGMENT);
    const int        n_rows     = (int) ggml_nrows(x);

    top_rows_groups<<<n_segments*n_rows, CUDA_CACHE_BLOCK_SIZE, 0, ctx.stream()>>>((const float4 *) x->data, state);
    top_rows_limit <<<n_rows,            CUDA_CACHE_BLOCK_SIZE, 0, ctx.stream()>>>(state, n_segments*CUDA_CACHE_BLOCK_SIZE, k);
    top_rows_put   <<<n_segments*n_rows, CUDA_CACHE_BLOCK_SIZE, 0, ctx.stream()>>>((const float4 *) x->data, state, host, n_segments, n_rows, first,
        dst->src[2] != nullptr ? (const int32_t *) dst->src[2]->data : nullptr, (uint32_t *) ggml_cuda_internal_address(dst, 2));
    CUDA_CHECK(cudaGetLastError());
}

// Z6 (L49): ggml_internal_token_rows: rows of a table of token embeddings that stays in host memory
// args: ids I32 [n]; optional: slots I32, the id -1 - i stands for slots[i]
// params: address of the table (int64), which has rows of n_embd values in Q8_0, and the number of its rows (int32)
// result: F32 [n_embd, n], zeros for an id that is not in the table
#define TOKEN_ROWS_EMBD_MAX 8192

static __global__ void token_rows(const int32_t * ids, const int32_t * slots, const uint4 * table, float * dst_ptr, const int n_embd, const int n_rows) {
    __shared__ uint4 row[TOKEN_ROWS_EMBD_MAX/32*34/sizeof(uint4)];

    const int n = n_embd/32*34/(int) sizeof(uint4);
    int32_t  id = ids[blockIdx.x];
    if (id < 0 && slots != nullptr) {
        id = slots[-1 - id];
    }
    const bool    ok  = id >= 0 && id < n_rows;
    const uint4 * src = table + (size_t) (ok ? id : 0)*n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        row[i] = src[i];
    }
    __syncthreads();

    float * GGML_CUDA_RESTRICT dst = dst_ptr + (size_t) blockIdx.x*n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const uint8_t * block = (const uint8_t *) row + i/32*34;
        const float     d     = __half2float(*(const __half *) block);
        dst[i] = ok ? (float) (int8_t) block[2 + i%32]*d : 0.0f;
    }
}

static bool ggml_cuda_internal_token_rows_supported(const ggml_tensor * op) {
    const ggml_tensor * ids   = op->src[0];
    const ggml_tensor * slots = op->src[1];
    if (ids == nullptr || ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(ids) || (slots != nullptr && slots->type != GGML_TYPE_I32) ||
            op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) || op->ne[1] != ggml_nelements(ids) || ggml_nrows(op) != op->ne[1] ||
            op->ne[0] % 256 != 0 || op->ne[0] > TOKEN_ROWS_EMBD_MAX) {
        return false;
    }
    const void * table = ggml_cuda_internal_address(op, 0);
    return (uintptr_t) table % sizeof(uint4) == 0 && ggml_cuda_internal_host_mapped(table);
}

static void ggml_cuda_internal_token_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * slots = dst->src[1];
    token_rows<<<(int) dst->ne[1], CUDA_CACHE_BLOCK_SIZE, 0, ctx.stream()>>>((const int32_t *) dst->src[0]->data, slots != nullptr ? (const int32_t *) slots->data : nullptr,
        (const uint4 *) ggml_cuda_internal_address(dst, 0), (float *) dst->data, (int) dst->ne[0], (int) dst->op_params[GGML_INTERNAL_OP_PARAMS + 2]);
    CUDA_CHECK(cudaGetLastError());
}

// Z6 (L50): ggml_internal_draft_token: the token with the largest logit, the first one of those that are equal, for the nodes and the graphs after it and for the host
// args: logits F32 [n], contiguous, n a multiple of 1024; slots I32 [DRAFT_TOKEN_STATE]: device memory, zeros at first; optional: I64 [n], the token of each logit
// params: address of the host memory (int64), two int32 for each slot: how many times it was written, then its token; the slot (int32)
// result: I32 [1], the token, as slots[slot]
#define DRAFT_TOKEN_SLOTS 8
#define DRAFT_TOKEN_STATE 64 // [0] the slots, [16] blocks that are done, [18] the best key (64 bits), [24] how many times each slot was written

static __global__ void draft_token(const float4 * x, const int64_t * tokens, int32_t * slots, int32_t * host, int32_t * dst, const int slot) {
    __shared__ unsigned long long part[CUDA_CACHE_BLOCK_SIZE/32];

    const int    i    = blockIdx.x*blockDim.x + threadIdx.x;
    const float4 v    = x[i];
    const float  a[4] = { v.x, v.y, v.z, v.w };
    int j = 0;
    for (int c = 1; c < 4; ++c) {
        if (a[c] > a[j]) {
            j = c;
        }
    }
    // the order of the keys is that of the logits, then the column from the last one to the first one
    uint32_t bits = __float_as_uint(a[j]);
    bits = (bits & 0x80000000u) != 0 ? ~bits : bits | 0x80000000u;
    unsigned long long key = ((unsigned long long) bits << 32) | (0xffffffffu - (uint32_t) (4*i + j));
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long other = __shfl_down_sync(0xffffffff, key, o);
        key = other > key ? other : key;
    }
    if (threadIdx.x % 32 == 0) {
        part[threadIdx.x/32] = key;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int p = 1; p < CUDA_CACHE_BLOCK_SIZE/32; ++p) {
            key = part[p] > key ? part[p] : key;
        }
        unsigned long long * best = (unsigned long long *) &slots[18];
        atomicMax(best, key);
        __threadfence();
        if (atomicAdd(&slots[16], 1) == (int) gridDim.x - 1) {
            __threadfence();
            const uint32_t column = 0xffffffffu - (uint32_t) *(volatile unsigned long long *) best;
            const int32_t  token  = tokens != nullptr ? (int32_t) tokens[column] : (int32_t) column;
            const int32_t  count  = slots[24 + slot] + 1;
            *best            = 0;
            slots[16]        = 0;
            slots[24 + slot] = count;
            slots[slot]      = token;
            dst[0]           = token;
            host[2*slot + 1] = token;
            __threadfence_system(); // the count comes after the token
            *(volatile int32_t *) &host[2*slot] = count;
        }
    }
}

static bool ggml_cuda_internal_draft_token_supported(const ggml_tensor * op) {
    const ggml_tensor * x      = op->src[0];
    const ggml_tensor * slots  = op->src[1];
    const ggml_tensor * tokens = op->src[2];
    if (x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || ggml_nrows(x) != 1 || x->ne[0] % (4*CUDA_CACHE_BLOCK_SIZE) != 0 ||
            slots == nullptr || slots->type != GGML_TYPE_I32 || !ggml_is_contiguous(slots) || ggml_nelements(slots) < DRAFT_TOKEN_STATE ||
            (tokens != nullptr && (tokens->type != GGML_TYPE_I64 || !ggml_is_contiguous(tokens) || ggml_nelements(tokens) != x->ne[0])) ||
            op->type != GGML_TYPE_I32 || ggml_nelements(op) != 1) {
        return false;
    }
    const int    slot = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const void * host = ggml_cuda_internal_address(op, 0);
    return slot >= 0 && slot < DRAFT_TOKEN_SLOTS && (uintptr_t) host % 8 == 0 && ggml_cuda_internal_host_mapped(host);
}

static void ggml_cuda_internal_draft_token(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x      = dst->src[0];
    const ggml_tensor * tokens = dst->src[2];
    GGML_ASSERT((uintptr_t) x->data % sizeof(float4) == 0 && (uintptr_t) dst->src[1]->data % 8 == 0);
    draft_token<<<(int) (x->ne[0]/(4*CUDA_CACHE_BLOCK_SIZE)), CUDA_CACHE_BLOCK_SIZE, 0, ctx.stream()>>>((const float4 *) x->data,
        tokens != nullptr ? (const int64_t *) tokens->data : nullptr, (int32_t *) dst->src[1]->data, (int32_t *) ggml_cuda_internal_address(dst, 0),
        (int32_t *) dst->data, (int) dst->op_params[GGML_INTERNAL_OP_PARAMS + 2]);
    CUDA_CHECK(cudaGetLastError());
}

static bool ggml_cuda_internal_peer_state_ok(const ggml_tensor * state) {
    return state != nullptr && state->type == GGML_TYPE_I32 && ggml_is_contiguous(state) && ggml_nelements(state) >= CUDA_PEER_STATE;
}

static bool ggml_cuda_internal_peer_put_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    if (x == nullptr || !ggml_is_contiguous(x) || ggml_nbytes(x) % sizeof(int4) != 0 || !ggml_cuda_internal_peer_state_ok(op->src[1]) ||
            op->type != GGML_TYPE_I32 || ggml_nelements(op) != 1) {
        return false;
    }
    const void * host = ggml_cuda_internal_address(op, 0);
    return (uintptr_t) host % sizeof(int4) == 0 && ggml_cuda_internal_host_mapped(host) && ggml_cuda_internal_host_mapped(ggml_cuda_internal_address(op, 1));
}

static void ggml_cuda_internal_peer_put(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const int64_t       n = ggml_nbytes(x)/sizeof(int4);
    GGML_ASSERT((uintptr_t) x->data % sizeof(int4) == 0);

    peer_put<<<(n + CUDA_CACHE_BLOCK_SIZE - 1)/CUDA_CACHE_BLOCK_SIZE, CUDA_CACHE_BLOCK_SIZE, 0, ctx.stream()>>>((const int4 *) x->data,
        (int4 *) ggml_cuda_internal_address(dst, 0), n, (int32_t *) dst->src[1]->data, (uint32_t *) ggml_cuda_internal_address(dst, 1), (int32_t *) dst->data);
    CUDA_CHECK(cudaGetLastError());
}

static bool ggml_cuda_internal_peer_get_supported(const ggml_tensor * op) {
    if (!ggml_cuda_internal_peer_state_ok(op->src[0]) || !ggml_is_contiguous(op) || ggml_row_size(op->type, op->ne[0]) % sizeof(int4) != 0) {
        return false;
    }
    int64_t ne0 = 0;
    for (int i = 2; i < 4; ++i) {
        const ggml_tensor * part = op->src[i];
        if (part != nullptr && (part->type != op->type || !ggml_is_contiguous(part) || ggml_row_size(part->type, part->ne[0]) % sizeof(int4) != 0 ||
                ggml_nrows(part) != ggml_nrows(op))) {
            return false;
        }
        ne0 += part != nullptr ? part->ne[0] : 0;
    }
    const void * host = ggml_cuda_internal_address(op, 0);
    return ne0 < op->ne[0] && (uintptr_t) host % sizeof(int4) == 0 && ggml_cuda_internal_host_mapped(host) &&
        ggml_cuda_internal_host_mapped(ggml_cuda_internal_address(op, 1)) && ggml_cuda_internal_host_mapped(ggml_cuda_internal_address(op, 2));
}

static void ggml_cuda_internal_peer_get(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * first = dst->src[2];
    const ggml_tensor * last  = dst->src[3];

    peer_get_args a = {};
    a.src[0] = first != nullptr ? (const int4 *) first->data : nullptr;
    a.src[1] = (const int4 *) ggml_cuda_internal_address(dst, 0);
    a.src[2] = last  != nullptr ? (const int4 *) last->data  : nullptr;
    a.n[0]   = first != nullptr ? (int) (ggml_row_size(first->type, first->ne[0])/sizeof(int4)) : 0;
    a.n[2]   = last  != nullptr ? (int) (ggml_row_size(last->type,  last->ne[0]) /sizeof(int4)) : 0;
    a.n[1]   = (int) (ggml_row_size(dst->type, dst->ne[0])/sizeof(int4)) - a.n[0] - a.n[2];
    a.rows   = (int) ggml_nrows(dst);
    GGML_ASSERT(((uintptr_t) dst->data | (uintptr_t) a.src[0] | (uintptr_t) a.src[2]) % sizeof(int4) == 0);

    const int64_t n = ggml_nbytes(dst)/sizeof(int4);
    peer_get<<<(n + CUDA_CACHE_BLOCK_SIZE - 1)/CUDA_CACHE_BLOCK_SIZE, CUDA_CACHE_BLOCK_SIZE, 0, ctx.stream()>>>(a, (int4 *) dst->data, (int32_t *) dst->src[0]->data,
        (const uint32_t *) ggml_cuda_internal_address(dst, 1), (uint32_t *) ggml_cuda_internal_address(dst, 2), (int) dst->op_params[GGML_INTERNAL_OP_PARAMS + 6]);
    CUDA_CHECK(cudaGetLastError());
}

// ggml_internal_hot_split (Z6, L31): splits the selected experts between the device, which keeps some of them, and the host
// args: ids I32 [n], slots I32 [n_expert] (the slot of an expert on the device, -1 if it is not there)
// params: the most ids that the device takes
// result: I32 [n, 2]: the slots for the device, -1 = skip, and the ids for the host, -1 = on the device
// an expert that more tokens select stays on the host, which reads its weights once for all of them: a matmul of the device reads them for each token
#define CUDA_HOT_SPLIT_MAX 256
static __global__ void hot_split(const int32_t * ids_ptr, const int32_t * slots_ptr, int32_t * dst_ptr, const int n, const int n_max) {
    const int32_t * GGML_CUDA_RESTRICT ids   = ids_ptr;
    const int32_t * GGML_CUDA_RESTRICT slots = slots_ptr;
    int32_t       * GGML_CUDA_RESTRICT dst   = dst_ptr;

    __shared__ int32_t s_id[CUDA_HOT_SPLIT_MAX];
    __shared__ int32_t s_ok[CUDA_HOT_SPLIT_MAX];

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int i = threadIdx.x;
    int32_t id = -1;
    if (i < n) {
        id = ids[i];
        s_id[i] = id;
    }
    __syncthreads();

    int32_t slot = -1;
    if (i < n) {
        slot = slots[id];
        int uses = 0;
        for (int j = 0; j < n; ++j) {
            uses += s_id[j] == id;
        }
        s_ok[i] = slot >= 0 && uses == 1;
    }
    __syncthreads();

    if (i < n) {
        int rank = 0;
        for (int j = 0; j < i; ++j) {
            rank += s_ok[j];
        }
        const bool on_device = s_ok[i] != 0 && rank < n_max;
        dst[i]     = on_device ? slot : -1;
        dst[n + i] = on_device ? -1 : id;
    }
}

static bool ggml_cuda_internal_hot_split_supported(const ggml_tensor * op) {
    const ggml_tensor * ids   = op->src[0];
    const ggml_tensor * slots = op->src[1];
    return ids != nullptr && ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && ggml_nelements(ids) <= CUDA_HOT_SPLIT_MAX &&
        slots != nullptr && slots->type == GGML_TYPE_I32 && ggml_is_contiguous(slots) &&
        op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) && ggml_nelements(op) == 2*ggml_nelements(ids);
}

static void ggml_cuda_internal_hot_split(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(CUDA_HOT_SPLIT_MAX), 0, ctx.stream());
    ggml_cuda_kernel_launch(hot_split, launch_params, (const int32_t *) dst->src[0]->data, (const int32_t *) dst->src[1]->data, (int32_t *) dst->data,
        (int) ggml_nelements(dst->src[0]), (int) dst->op_params[GGML_INTERNAL_OP_PARAMS + 0]);
}

// true if the node takes the result of an open host call, also through views
static bool host_reads_call(const ggml_cuda_internal_async & as, const ggml_tensor * node) {
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        for (const ggml_tensor * src = node->src[j]; src != nullptr; src = ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr) {
            if (std::find(as.calls.begin(), as.calls.end(), src) != as.calls.end()) {
                return true;
            }
        }
    }
    return false;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

ggml_cuda_internal_async::~ggml_cuda_internal_async() {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    host_call_unregister(*this);
    if (signals != nullptr) {
        host_signal_watcher().remove(this);
        CUDA_CHECK(cudaFreeHost(signals));
        CUDA_CHECK(cudaFree(signals_state));
    }
    for (const auto & t : twins) {
        if (t.data != nullptr) {
            CUDA_CHECK(cudaFree(t.data));
        }
    }
#endif
    if (event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(event));
    }
    if (event_call != nullptr) {
        CUDA_CHECK(cudaEventDestroy(event_call));
    }
    for (cudaStream_t stream : streams) {
        if (stream != nullptr) {
            CUDA_CHECK(cudaStreamDestroy(stream));
        }
    }
}

bool ggml_cuda_internal_async_open(const ggml_backend_cuda_context & ctx) {
    return !ctx.internal_async->fills.empty() || !ctx.internal_async->books.empty() || !ctx.internal_async->calls.empty();
}

void ggml_cuda_internal_async_join(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    ggml_cuda_internal_async & as = *ctx.internal_async;

    // the thread that queues the graph calls the functions of its host calls
    host_call_serve(as);

    // a node that takes or updates a tensor of the state of an open book kernel
    bool join = node == nullptr;
    for (size_t i = 0; i < as.books.size() && !join; ++i) {
        const ggml_tensor * book = as.books[i];
        const ggml_tensor * states[] = { book, book->src[2], book->src[3], book->src[4] };
        for (const ggml_tensor * state : states) {
            join = join || cache_overlap(node, state);
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                join = join || (node->src[j] != nullptr && cache_overlap(node->src[j], state));
            }
        }
    }
    if (join && !as.books.empty()) {
        cache_stream_wait(as, ctx.stream(), as.streams[CUDA_CACHE_FILL_STREAMS]);
        as.books.clear();
    }

    // a node that takes the result of an open copy, or writes to the list that an open copy reads
    join = node == nullptr || cache_reads_fill(as, node);
    for (size_t i = 0; i < as.fills.size() && !join && !cache_is_fill(node); ++i) {
        join = cache_overlap(node, as.fills[i]);
    }
    if (join && !as.fills.empty()) {
        cache_join_fills(ctx);
    }

    // a node that takes the result of an open host call waits for its function
    // a node that writes to the arguments of an open call waits for their copy to the host
    if (!as.calls.empty()) {
        if (node == nullptr || host_reads_call(as, node)) {
            cache_stream_wait(as, ctx.stream(), as.streams[CUDA_CACHE_FILL_STREAMS + 1]);

            // the functions are called before the nodes after this one: such a node may wait for the stream (e.g. a MUL_MAT_ID that reads
            // its ids on the host), and the function of a call that the stream waits for would not be called then
            for (const auto & w : as.waits) {
                while (w.first->n_served.load() < w.second) {
                    host_call_serve_all(as);
                }
            }
            as.calls.clear();
            as.waits.clear();
        } else {
            bool wait = false;
            for (const ggml_tensor * call : as.calls) {
                for (int j = 0; j < GGML_MAX_SRC && call->src[j] != nullptr; ++j) {
                    wait = wait || cache_overlap(node, call->src[j]);
                }
            }
            if (wait) {
                CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), as.event_call, 0));
            }
        }
    }
#else
    GGML_UNUSED_VARS(ctx, node);
#endif
}

// Z6 (L36)
static __global__ void f32_to_bf16_exact(const uint32_t * x, uint16_t * y, int * n_other, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i < n) {
        const uint32_t v = x[i];
        y[i] = (uint16_t) (v >> 16);
        if ((v & 0xffff) != 0) {
            atomicAdd(n_other, 1);
        }
    }
}

const void * ggml_cuda_internal_bf16_twin(ggml_backend_cuda_context & ctx, const ggml_tensor * w) {
    static const bool on = [] {
        const char * env = getenv("GGML_Z6_F32_BF16");
        return env != nullptr && strcmp(env, "1") == 0;
    }();
    if (!on || w->type != GGML_TYPE_F32 || w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] % 2 != 0 || w->ne[0] < 256 || ggml_nelements(w) < (1 << 18) ||
            !ggml_is_contiguous(w) || w->buffer == nullptr || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return nullptr;
    }
    ggml_cuda_internal_async & as = *ctx.internal_async;
    for (const auto & t : as.twins) {
        if (t.w == w->data) {
            return t.data;
        }
    }

    // not on the stream of the context, which may be in a capture: the work that writes the weights is done long ago
    const int64_t n = ggml_nelements(w);
    void * data    = nullptr;
    int  * n_other = nullptr;
    int    res     = 0;
    cudaStream_t stream;
    if (cudaMalloc(&data, n*sizeof(uint16_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        as.twins.push_back({ w->data, nullptr });
        return nullptr;
    }
    CUDA_CHECK(cudaMalloc((void **) &n_other, sizeof(int)));
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaMemsetAsync(n_other, 0, sizeof(int), stream));
    f32_to_bf16_exact<<<(n + CUDA_SAXPY_BLOCK_SIZE - 1)/CUDA_SAXPY_BLOCK_SIZE, CUDA_SAXPY_BLOCK_SIZE, 0, stream>>>((const uint32_t *) w->data, (uint16_t *) data, n_other, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(&res, n_other, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(n_other));
    if (res != 0) {
        CUDA_CHECK(cudaFree(data));
        data = nullptr;
    }
    static std::atomic<int> n_log{0};
    if (n_log.fetch_add(1) == 0) {
        GGML_LOG_INFO("Z6: GGML_Z6_F32_BF16=1: %s%s\n", w->name, data != nullptr ? " and the other F32 weights with BF16 values are read as BF16" : ": not only BF16 values, read as F32");
    }
    as.twins.push_back({ w->data, data });
    return data;
}

void ggml_cuda_internal_async_begin(ggml_backend_cuda_context & ctx) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    ggml_cuda_internal_async & as = *ctx.internal_async;
    if (as.signals != nullptr && !as.signals_running.load(std::memory_order_relaxed)) {
        as.signals_running.store(true);
        host_signal_watcher().wake();
    }
#else
    GGML_UNUSED(ctx);
#endif
}

void ggml_cuda_internal_async_idle(ggml_backend_cuda_context & ctx) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    ggml_cuda_internal_async & as = *ctx.internal_async;
    if (as.signals != nullptr) {
        as.signals_running.store(false);
        if (const uint32_t n = __atomic_load_n(&as.signals->late, __ATOMIC_ACQUIRE); n != 0) {
            GGML_ABORT("GGML_Z6_HOST_SEGNALI: the device did not wait for the host any longer at call %u, the results are not valid", n);
        }
    }
#else
    GGML_UNUSED(ctx);
#endif
}

void ggml_cuda_internal_async_serve(ggml_backend_cuda_context & ctx) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    ggml_cuda_internal_async & as = *ctx.internal_async;
    if ((as.requests.empty() && !host_call_any()) || host_call_direct()) {
        return;
    }
    while (cudaStreamQuery(ctx.stream()) == cudaErrorNotReady) {
        host_call_serve_all(as);
    }
    (void) cudaGetLastError(); // not ready is no error
#else
    GGML_UNUSED(ctx);
#endif
}

void ggml_cuda_internal_async_serve_pending(ggml_backend_cuda_context & ctx) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    static const bool on = [] {
        const char * env = getenv("GGML_Z6_LANCI_SERVITI");
        return env != nullptr && strcmp(env, "1") == 0;
    }();
    if (on && !host_call_direct() && (!ctx.internal_async->requests.empty() || host_call_any())) {
        host_call_serve_all(*ctx.internal_async);
    }
#else
    GGML_UNUSED(ctx);
#endif
}

void ggml_cuda_internal_async_serve_event(cudaEvent_t event) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    if (!host_call_any() || host_call_direct()) {
        return;
    }
    while (cudaEventQuery(event) == cudaErrorNotReady) {
        for (auto & slot : g_host_call_ctx) {
            ggml_cuda_internal_async * as = slot.load(std::memory_order_acquire);
            if (as != nullptr && as->pending.load(std::memory_order_relaxed) != nullptr) {
                host_call_serve(*as);
            }
        }
        host_call_relax();
    }
    (void) cudaGetLastError(); // not ready is no error
#else
    GGML_UNUSED(event);
#endif
}

bool ggml_cuda_internal_async_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    return cache_reads_fill(*ctx.internal_async, node) || host_reads_call(*ctx.internal_async, node);
#else
    GGML_UNUSED_VARS(ctx, node);
    return false;
#endif
}

// Z6 (L43): ggml_internal_hc_step: the hyper-connections of NemoChonk between two blocks in one kernel: a write adds the update of a block to the streams, a
// read is the normalized input of the next block. The values are those of these ops, for a few tokens:
//   streams = add(mul_mat(mix, streams), mul_mat(write, update)), with a diagonal mix (the caller checks that)
//   x       = mul(rms_norm(mul_mat(read, streams)), norm)
// args: streams F32 [3, n_embd*n_tokens]; with a write: 1 or 2 tensors F32 [n_embd, n_tokens] whose sum is the update, mix BF16 [3, 3], write F32 [3];
//       for each read, 2 at most: read F32 [3], norm F32 [n_embd]
// params: n_embd (int32), tensors of the update (int32), reads (int32), epsilon of the norm (float), 1 = with the q8_1 rows (int32); Z6 (L74): one that this op does
//         not read (int32), address (int64) of a message or 0: x of the first read goes to another device too, as q8_1 rows (see ggml_internal_peer_put). The message is
//         an array of int64 in host memory: address of the rows in host memory, address of the signal, address of the state of this device
// result: F32 [n]: the new streams, if there is a write, then x of each read, then the q8_1 rows of x of each read, which the matmuls of x use
#define HC_STEP_STREAMS 3

struct hc_step_params {
    int   n_embd;
    int   n_update;
    int   n_read;
    float eps;
    int   q8_1;
    int   unused;
    int64_t message;
};
static_assert(sizeof(hc_step_params) == 8*sizeof(int32_t), "the params of an internal op are 8 integers");

struct hc_step_args {
    const float4      * streams;
    const float4      * update[2];
    const nv_bfloat16 * mix;
    const float       * write;
    const float       * read[2];
    const float4      * norm[2];
    float4            * dst;     // the new streams
    float4            * x[2];
    block_q8_1        * q[2];    // nullptr: none
    block_q8_1        * host;    // nullptr: no message
    uint32_t          * signal;
    int32_t           * state;
    int                 ncols;
    float               eps;
};

// one block for each token, one thread for 4 columns: the sums of the norm are those of rms_norm_f32, in the same order
template <int n_update, int n_read>
static __global__ void hc_step(const hc_step_args a) {
    extern __shared__ float s_sum[];

    const int i      = threadIdx.x;
    const int ncols  = a.ncols;
    const int ncols4 = ncols/4;
    const int first  = blockIdx.x*ncols4;

    float4 x[2]   = {};
    float  sum[2] = {};

    if (i < ncols4) {
        float s[4][HC_STEP_STREAMS];
        for (int k = 0; k < HC_STEP_STREAMS; ++k) {
            const float4 v = a.streams[HC_STEP_STREAMS*(first + i) + k];
            s[(4*k + 0)/HC_STEP_STREAMS][(4*k + 0)%HC_STEP_STREAMS] = v.x;
            s[(4*k + 1)/HC_STEP_STREAMS][(4*k + 1)%HC_STEP_STREAMS] = v.y;
            s[(4*k + 2)/HC_STEP_STREAMS][(4*k + 2)%HC_STEP_STREAMS] = v.z;
            s[(4*k + 3)/HC_STEP_STREAMS][(4*k + 3)%HC_STEP_STREAMS] = v.w;
        }
        if constexpr (n_update > 0) {
            float4 u = a.update[0][first + i];
            if constexpr (n_update > 1) {
                const float4 v = a.update[1][first + i];
                u.x += v.x;
                u.y += v.y;
                u.z += v.z;
                u.w += v.w;
            }
            const float uc[4] = { u.x, u.y, u.z, u.w };
            for (int j = 0; j < HC_STEP_STREAMS; ++j) {
                const float m = ggml_cuda_cast<float>(a.mix[j*(HC_STEP_STREAMS + 1)]);
                const float w = a.write[j];
                for (int c = 0; c < 4; ++c) {
                    // the matmul with the BF16 weights rounds the streams to BF16, its products are exact, the one of the update is rounded
                    s[c][j] = fmaf(m, ggml_cuda_cast<float>(ggml_cuda_cast<nv_bfloat16>(s[c][j])), __fmul_rn(w, uc[c]));
                }
            }
            for (int k = 0; k < HC_STEP_STREAMS; ++k) {
                a.dst[HC_STEP_STREAMS*(first + i) + k] = make_float4(
                    s[(4*k + 0)/HC_STEP_STREAMS][(4*k + 0)%HC_STEP_STREAMS], s[(4*k + 1)/HC_STEP_STREAMS][(4*k + 1)%HC_STEP_STREAMS],
                    s[(4*k + 2)/HC_STEP_STREAMS][(4*k + 2)%HC_STEP_STREAMS], s[(4*k + 3)/HC_STEP_STREAMS][(4*k + 3)%HC_STEP_STREAMS]);
            }
        }
        for (int r = 0; r < n_read; ++r) {
            const float r0 = a.read[r][0];
            const float r1 = a.read[r][1];
            const float r2 = a.read[r][2];
            float v[4];
            for (int c = 0; c < 4; ++c) {
                // the order and the roundings of the matmul, the intrinsics are not merged to other fma
                v[c] = __fadd_rn(fmaf(r1, s[c][1], __fmul_rn(r0, s[c][0])), __fmul_rn(r2, s[c][2]));
            }
            x[r] = make_float4(v[0], v[1], v[2], v[3]);
            float tmp = 0.0f;
            tmp += x[r].x*x[r].x + x[r].y*x[r].y + x[r].z*x[r].z + x[r].w*x[r].w;
            sum[r] = tmp;
        }
    }

    for (int r = 0; r < n_read; ++r) {
        const float tmp   = block_reduce<block_reduce_method::SUM>(sum[r], s_sum + 32*r);
        const float scale = rsqrtf(tmp / ncols + a.eps);

        // not in the branch: the compiler would move a part of the scale there and round it in another way than in rms_norm_f32
        float4 v = make_float4(scale*x[r].x, scale*x[r].y, scale*x[r].z, scale*x[r].w);
        if (i < ncols4) {
            const float4 m = a.norm[r][i];
            v.x *= m.x;
            v.y *= m.y;
            v.z *= m.z;
            v.w *= m.w;
            a.x[r][first + i] = v;
        }

        const bool send = r == 0 && a.host != nullptr;
        if (a.q[r] != nullptr || send) {
            // as in rms_norm_f32: one q8_1 block = 8 float4 on 8 consecutive lanes
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            amax = warp_reduce_max<8>(amax);

            const float d = amax / 127.0f;
            const int8_t q0 = amax == 0.0f ? 0 : roundf(v.x / d);
            const int8_t q1 = amax == 0.0f ? 0 : roundf(v.y / d);
            const int8_t q2 = amax == 0.0f ? 0 : roundf(v.z / d);
            const int8_t q3 = amax == 0.0f ? 0 : roundf(v.w / d);

            const int qsum = warp_reduce_sum<8>((int) q0 + q1 + q2 + q3);

            if (i < ncols4) {
                char4 qv;
                qv.x = q0; qv.y = q1; qv.z = q2; qv.w = q3;
                const half2 ds = make_half2(d, d * qsum);
                if (a.q[r] != nullptr) {
                    block_q8_1 * b = a.q[r] + (first + i)/8;
                    ((char4 *) b->qs)[i % 8] = qv;
                    if (i % 8 == 0) {
                        b->ds = ds;
                    }
                }
                if (send) {
                    block_q8_1 * b = a.host + (first + i)/8;
                    ((char4 *) b->qs)[i % 8] = qv;
                    if (i % 8 == 0) {
                        b->ds = ds;
                    }
                }
            }
        }
    }

    if (n_read > 0 && a.host != nullptr) {
        // as in peer_put
        __threadfence_system();
        __syncthreads();
        if (i == 0 && (gridDim.x == 1 || atomicAdd(&a.state[32], 1) == (int) gridDim.x - 1)) {
            a.state[32] = 0;
            const int32_t m = a.state[0] + 1;
            a.state[0] = m;
            __threadfence_system();
            *(volatile uint32_t *) a.signal = (uint32_t) m;
        }
    }
}

static hc_step_params ggml_cuda_internal_hc_step_params(const ggml_tensor * op) {
    hc_step_params res;
    memcpy(&res, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(res));
    return res;
}

static bool ggml_cuda_internal_hc_step_supported(const ggml_tensor * op) {
    const hc_step_params p = ggml_cuda_internal_hc_step_params(op);
    const ggml_tensor * streams = op->src[0];
    if (p.n_embd <= 0 || p.n_embd % MATRIX_ROW_PADDING != 0 || p.n_embd > 4096 || p.n_update < 0 || p.n_update > 2 || p.n_read < 0 || p.n_read > 2 ||
            p.n_update + p.n_read == 0 || (p.message != 0 && p.n_read == 0) || streams == nullptr || streams->type != GGML_TYPE_F32 || !ggml_is_contiguous(streams) ||
            ggml_nelements(streams) % (HC_STEP_STREAMS*p.n_embd) != 0 || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
        return false;
    }
    const int64_t n_x = ggml_nelements(streams)/HC_STEP_STREAMS;
    auto is_vec = [](const ggml_tensor * t, ggml_type type, int64_t n) {
        return t != nullptr && t->type == type && ggml_is_contiguous(t) && ggml_nelements(t) == n;
    };
    int k = 1;
    for (int i = 0; i < p.n_update; ++i) {
        if (!is_vec(op->src[k++], GGML_TYPE_F32, n_x)) {
            return false;
        }
    }
    if (p.n_update > 0 && (!is_vec(op->src[k++], GGML_TYPE_BF16, HC_STEP_STREAMS*HC_STEP_STREAMS) || !is_vec(op->src[k++], GGML_TYPE_F32, HC_STEP_STREAMS))) {
        return false;
    }
    for (int i = 0; i < p.n_read; ++i) {
        if (!is_vec(op->src[k++], GGML_TYPE_F32, HC_STEP_STREAMS) || !is_vec(op->src[k++], GGML_TYPE_F32, p.n_embd)) {
            return false;
        }
    }
    return (size_t) ggml_nelements(op) == (p.n_update > 0 ? HC_STEP_STREAMS*n_x : 0) + p.n_read*(n_x + (p.q8_1 ? n_x/QK8_1*sizeof(block_q8_1)/sizeof(float) : 0));
}

static void ggml_cuda_internal_hc_step(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const hc_step_params p   = ggml_cuda_internal_hc_step_params(dst);
    const int64_t        n_x = ggml_nelements(dst->src[0])/HC_STEP_STREAMS;

    hc_step_args a = {};
    a.streams = (const float4 *) dst->src[0]->data;
    a.ncols   = p.n_embd;
    a.eps     = p.eps;

    int k = 1;
    for (int i = 0; i < p.n_update; ++i) {
        a.update[i] = (const float4 *) dst->src[k++]->data;
    }
    float * out = (float *) dst->data;
    if (p.n_update > 0) {
        a.mix   = (const nv_bfloat16 *) dst->src[k++]->data;
        a.write = (const float *)       dst->src[k++]->data;
        a.dst   = (float4 *) out;
        out    += HC_STEP_STREAMS*n_x;
    }
    for (int i = 0; i < p.n_read; ++i) {
        a.read[i] = (const float *)  dst->src[k++]->data;
        a.norm[i] = (const float4 *) dst->src[k++]->data;
        a.x[i]    = (float4 *) out;
        out      += n_x;
    }
    for (int i = 0; i < p.n_read && p.q8_1; ++i) {
        a.q[i] = (block_q8_1 *) out + i*(n_x/QK8_1);
    }
    if (p.message != 0) {
        const int64_t * message = (const int64_t *) p.message;
        a.host   = (block_q8_1 *) message[0];
        a.signal = (uint32_t *)   message[1];
        a.state  = (int32_t *)    message[2];
    }
    GGML_ASSERT(((uintptr_t) a.streams | (uintptr_t) a.update[0] | (uintptr_t) a.update[1] | (uintptr_t) a.norm[0] | (uintptr_t) a.norm[1] | (uintptr_t) dst->data) % sizeof(float4) == 0);

    const ggml_cuda_kernel_launch_params launch(dim3(n_x/p.n_embd, 1, 1), dim3(GGML_PAD(p.n_embd/4, WARP_SIZE), 1, 1), 2*32*sizeof(float), ctx.stream());
    switch (3*p.n_update + p.n_read) {
        case 1: ggml_cuda_kernel_launch(hc_step<0, 1>, launch, a); break;
        case 2: ggml_cuda_kernel_launch(hc_step<0, 2>, launch, a); break;
        case 3: ggml_cuda_kernel_launch(hc_step<1, 0>, launch, a); break;
        case 4: ggml_cuda_kernel_launch(hc_step<1, 1>, launch, a); break;
        case 5: ggml_cuda_kernel_launch(hc_step<1, 2>, launch, a); break;
        case 6: ggml_cuda_kernel_launch(hc_step<2, 0>, launch, a); break;
        case 7: ggml_cuda_kernel_launch(hc_step<2, 1>, launch, a); break;
        case 8: ggml_cuda_kernel_launch(hc_step<2, 2>, launch, a); break;
        default: GGML_ABORT("fatal error");
    }
    CUDA_CHECK(cudaGetLastError());
}

// see ggml_compute_forward_top_k_rows: top_k, score, blocks, extra -> cell lists (I32) or their masks (F16, F32)
static bool ggml_cuda_internal_top_k_rows_supported(const ggml_tensor * op) {
    return op->src[0] != nullptr && op->src[0]->type == GGML_TYPE_I32 &&
        (op->type == GGML_TYPE_I32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);
}

#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
#include "internal-gdp.cuh"
#include "internal-mats.cuh"
#include "internal-pick.cuh"
#endif

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_saxpy",        ggml_cuda_internal_saxpy_supported,        ggml_cuda_internal_saxpy        },
    { "ggml_internal_top_k_rows",   ggml_cuda_internal_top_k_rows_supported,   ggml_cuda_op_top_k_rows         },
    { "ggml_internal_hc_step",      ggml_cuda_internal_hc_step_supported,      ggml_cuda_internal_hc_step      },
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    { "ggml_internal_cache_assign", ggml_cuda_internal_cache_assign_supported, ggml_cuda_internal_cache_assign },
    { "ggml_internal_cache_book",   ggml_cuda_internal_cache_book_supported,   ggml_cuda_internal_cache_book   },
    { "ggml_internal_cache_fill",   ggml_cuda_internal_cache_fill_supported,   ggml_cuda_internal_cache_fill   },
    { "ggml_internal_host_call",    ggml_cuda_internal_host_call_supported,    ggml_cuda_internal_host_call    },
    { "ggml_internal_host_add",     ggml_cuda_internal_host_add_supported,     ggml_cuda_internal_host_add     },
    { "ggml_internal_host_get",     ggml_cuda_internal_host_get_supported,     ggml_cuda_internal_host_get     },
    { "ggml_internal_hot_split",    ggml_cuda_internal_hot_split_supported,    ggml_cuda_internal_hot_split    },
    { "ggml_internal_hot_rows",     ggml_cuda_internal_hot_rows_any_supported, ggml_cuda_internal_hot_rows_any },
    { "ggml_internal_hot_batch",    ggml_cuda_internal_hot_batch_supported,    ggml_cuda_internal_hot_batch    },
    { "ggml_internal_peer_put",     ggml_cuda_internal_peer_put_supported,     ggml_cuda_internal_peer_put     },
    { "ggml_internal_peer_get",     ggml_cuda_internal_peer_get_supported,     ggml_cuda_internal_peer_get     },
    { "ggml_internal_top_rows",     ggml_cuda_internal_top_rows_supported,     ggml_cuda_internal_top_rows     },
    { "ggml_internal_token_rows",   ggml_cuda_internal_token_rows_supported,   ggml_cuda_internal_token_rows   },
    { "ggml_internal_draft_token",  ggml_cuda_internal_draft_token_supported,  ggml_cuda_internal_draft_token  },
    { "ggml_internal_gdp_step",     ggml_cuda_internal_gdp_step_supported,     ggml_cuda_internal_gdp_step     },
    { "ggml_internal_gdp_read",     ggml_cuda_internal_gdp_read_supported,     ggml_cuda_internal_gdp_read     },
    { "ggml_internal_gdp_close",    ggml_cuda_internal_gdp_close_supported,    ggml_cuda_internal_gdp_close    },
    { "ggml_internal_mul_mats",     ggml_cuda_internal_mul_mats_supported,     ggml_cuda_internal_mul_mats     },
    { "ggml_internal_mul_mat_rows", ggml_cuda_internal_mul_mat_rows_supported, ggml_cuda_internal_mul_mat_rows },
    { "ggml_internal_indexer_pick", ggml_cuda_internal_indexer_pick_supported, ggml_cuda_internal_indexer_pick },
#endif
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(op);
}

bool ggml_cuda_internal_op_varies(const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    // with 3 sources ggml_internal_hot_rows is the same op
    return iop != nullptr && (strcmp(iop->id, "ggml_internal_hot_batch") == 0 || (strcmp(iop->id, "ggml_internal_hot_rows") == 0 && op->src[3] == nullptr));
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}

const int32_t * ggml_cuda_internal_pick_list(const ggml_tensor * mask) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    const char * id = mask != nullptr ? ggml_internal_op_id(mask) : nullptr;
    if (id != nullptr && strcmp(id, "ggml_internal_indexer_pick") == 0 && ggml_get_op_params_i32(mask, GGML_INTERNAL_OP_PARAMS + 1) != 0) {
        return (const int32_t *) mask->data;
    }
#endif
    GGML_UNUSED(mask);
    return nullptr;
}

const void * ggml_cuda_internal_hc_step_rows(const ggml_tensor * src1) {
    const ggml_tensor * op = src1->view_src;
    const char *        id = op != nullptr ? ggml_internal_op_id(op) : nullptr;
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    if (id != nullptr && strcmp(id, "ggml_internal_gdp_step") == 0) { // Z6 (L60)
        const int64_t n_x = ggml_nelements(op->src[3]);
        return ggml_cuda_internal_gdp_step_params(op).q8_1 && src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1) && src1->view_offs == 0 &&
            src1->ne[0] == ggml_nelements(op->src[5]) && ggml_nelements(src1) == n_x ? (const float *) op->data + n_x : nullptr;
    }
#endif
    if (id == nullptr || strcmp(id, "ggml_internal_hc_step") != 0) {
        return nullptr;
    }
    const hc_step_params p   = ggml_cuda_internal_hc_step_params(op);
    const int64_t        n_x = ggml_nelements(op->src[0])/HC_STEP_STREAMS;
    if (!p.q8_1 || src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) || src1->ne[0] != p.n_embd || ggml_nelements(src1) != n_x) {
        return nullptr;
    }
    const size_t first = (p.n_update > 0 ? HC_STEP_STREAMS*n_x : 0)*sizeof(float);
    for (int i = 0; i < p.n_read; ++i) {
        if (src1->view_offs == first + i*n_x*sizeof(float)) {
            return (const char *) op->data + first + p.n_read*n_x*sizeof(float) + i*(n_x/QK8_1)*sizeof(block_q8_1);
        }
    }
    return nullptr;
}
