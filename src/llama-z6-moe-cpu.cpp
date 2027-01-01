#include "llama-z6-moe-cpu.h"

#include "llama-z6-peer.h"
#include "llama-z6-hot.h"

#include "llama-ext.h"

#include "llama-impl.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <climits>
#include <mutex>
#include <thread>
#include <vector>

#ifdef __linux__
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace {

template <typename T>
struct buffer {
    T    * p = nullptr;
    size_t n = 0;
    buffer() = default;
    buffer(const buffer &) = delete;
    buffer & operator=(const buffer &) = delete;
    ~buffer() { free(p); }
    T * get(size_t size) {
        if (size > n) {
            free(p);
            constexpr size_t page = 2u << 20; // huge pages if they can be used
            const size_t bytes = (size*sizeof(T) + page - 1)/page*page;
            p = (T *) aligned_alloc(page, bytes);
            GGML_ASSERT(p != nullptr);
#ifdef __linux__
            madvise(p, bytes, MADV_HUGEPAGE);
#endif
            n = bytes/sizeof(T);
        }
        return p;
    }
};

} // namespace

// where the experts of a layer are: for each expert, matrix and node, the blocks of rows on that node (at most two runs of them)
struct llama_z6_moe_cpu_map {
    struct runs {
        int16_t begin[2] = { 0, 0 };
        int16_t end  [2] = { 0, 0 };
    };
    std::vector<runs> up;   // [n_nodes, n_expert], blocks of 32 rows
    std::vector<runs> down; // [n_nodes, n_expert], blocks of 16 rows
    std::vector<int8_t> part; // [n_nodes, n_expert], the part of a down matrix by neuron on that node (see sparse_pack)
    int up_blocks = 0;        // blocks of 32 rows of each expert on each node, if they are the same for all and in one run, else 0
};

// llama_z6_moe_cpu_rows_begin: a small ubatch whose threads take the work one piece after the other
struct llama_z6_moe_cpu_queue {
    struct alignas(64) range { // the pieces from the low half of w to the high half
        std::atomic<uint64_t> w{0};
    };
    struct alignas(64) counter {
        std::atomic<int32_t> n{0};
    };
    std::unique_ptr<range[]>   ranges; // of each thread: blocks of 32 rows of the up matrices on its node, map->up_blocks for each expert
    std::unique_ptr<counter[]> left;   // of each expert: blocks of its neurons that are not computed yet
    std::unique_ptr<counter[]> lines;  // of each node: the next cache line of the down matrices, SP for each row of list
    size_t n_ranges = 0;
    size_t n_left   = 0;

    const llama_z6_moe_cpu_map * map = nullptr;
    std::vector<int32_t> experts; // the experts to compute, each once
    std::vector<int32_t> begin;   // first entry of each one in list
    std::vector<int32_t> list;    // indices in ids
    std::vector<int32_t> owner;   // of each entry of list, the index in experts
};

struct llama_z6_moe_cpu {
    float clamp = 0.0f;
    const llama_z6_peer * peer = nullptr;
    std::mutex compute_mutex;
    llama_z6_peer::hot_call hot_call;
    std::vector<int32_t> hot_pairs, hot_jobs, hot_row, hot_slot;
    bool hot_active = false;

    // the CPUs of this process on each NUMA node, empty if the threads do not stay on a node
    std::vector<std::vector<int>> cpus;
    std::map<const void *, std::unique_ptr<llama_z6_moe_cpu_map>> maps; // for the up matrix of each layer, nullptr = not split between the nodes

    std::atomic<int> arrived{0};
    std::atomic<int> phase{0};
    std::atomic<int> next{0};

    buffer<int8_t>  q;   // quantized input, [n_embd, n_tokens]
    buffer<int32_t> s;
    buffer<float>   d;
    buffer<float>   out; // output of each expert of each token, [n_embd, n_used, n_tokens]

    // llama_z6_moe_cpu_rows: quantized activations between up and down, for each expert of each token
    buffer<int8_t>   hq;
    buffer<int32_t>  hs;
    buffer<float>    hd;
    buffer<uint32_t> hm; // the values of each block that are not zero
    llama_z6_moe_cpu_queue queue;

    // Z6 (L96): NUMA reading computes all the up halves before any down half
    buffer<int8_t>   read_hq;
    buffer<int32_t>  read_hs;
    buffer<float>    read_hd;
    buffer<uint32_t> read_hm;
    std::unique_ptr<std::atomic<int>[]> read_next;

    struct task {
        int32_t expert;
        int32_t first;
        int32_t n;
        int32_t node = 0;
    };
    std::vector<int32_t> begin; // first entry of each expert in list
    std::vector<int32_t> list;  // token*n_used + index of the expert in the selection
    std::vector<task>    tasks;
    std::vector<task>    read_tasks;
};

// Z6 (L96): the map of a layer belongs to the state of the MoE cache, which computes the small ubatches. The reading has a state of its own
// and finds the map here. Written while the model loads, the states are never freed
struct z6_node_maps {
    std::mutex mutex;
    std::map<const void *, std::pair<const llama_z6_moe_cpu_map *, int>> all; // for the up matrix of each layer: map, number of nodes

    void add(const void * up, const llama_z6_moe_cpu_map * map, int n_nodes) {
        std::lock_guard<std::mutex> lock(mutex);
        all[up] = { map, n_nodes };
    }
    std::pair<const llama_z6_moe_cpu_map *, int> get(const void * up) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto it = all.find(up);
        return it != all.end() ? it->second : std::pair<const llama_z6_moe_cpu_map *, int>{ nullptr, 1 };
    }
};
static z6_node_maps & node_maps() {
    static z6_node_maps maps;
    return maps;
}

llama_z6_moe_cpu * llama_z6_moe_cpu_get(const void * owner, float clamp, const llama_z6_peer * peer) {
    static std::mutex mutex;
    static std::map<const void *, std::unique_ptr<llama_z6_moe_cpu>> all;
    std::lock_guard<std::mutex> lock(mutex);
    auto & st = all[owner];
    if (!st) {
        st = std::make_unique<llama_z6_moe_cpu>();
    }
    st->clamp = clamp;
    st->peer  = peer;
    return st.get();
}

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#define LLAMA_Z6_MOE_CPU 1
#pragma GCC push_options
#pragma GCC target("avx2,fma,avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,tune=cascadelake")
#include <immintrin.h>
#endif

#ifdef LLAMA_Z6_MOE_CPU

namespace {

constexpr int QK = 32;       // values of an MXFP4 block
constexpr int BS = 17;       // bytes of an MXFP4 block: exponent, 16 bytes of codes
constexpr int NR = 16;       // rows of a register, one for each 32-bit lane
constexpr int NG = 2;        // registers of rows computed at a time: each value of the activations is loaded once for both
constexpr int NC = 12;       // blocks of a row decoded at a time: 12 KiB of values, in L1
constexpr int NT = 6;        // tokens of a pass of the kernel, at most: four registers for each one
constexpr int MAX_TASK = 64; // tokens of a task
// Z6 (L96): sparse down pays only for the shortest tasks. All the tasks are split between the nodes: the largest ones,
// if they were left for the end as whole tasks, would keep a few threads busy while the others wait
constexpr int READ_SPARSE_MAX = 3;
constexpr int READ_NUMA_MAX = MAX_TASK;

// activations quantized in blocks of 32 as Q8_0 (absolute maximum/127): values, -12*sum of the values and scale of each block
struct acts {
    int8_t  * q;
    int32_t * s;
    float   * d;
};

inline void quantize(__m512 v0, __m512 v1, float amax, const acts & a, int b) {
    const float  d   = amax/127.0f;
    const __m512 id  = _mm512_set1_ps(d != 0.0f ? 1.0f/d : 0.0f);
    const __m512 sgn = _mm512_set1_ps(-0.0f);
    // half away from zero, as roundf: with 0.5 the sum rounds up the values just below a half
    const __m512 h   = _mm512_set1_ps(0.49999997f);
    auto round = [&](__m512 v) {
        const __m512 p = _mm512_mul_ps(v, id);
        return _mm512_cvttps_epi32(_mm512_add_ps(p, _mm512_or_ps(_mm512_and_ps(p, sgn), h)));
    };
    const __m512i i0 = round(v0);
    const __m512i i1 = round(v1);
    _mm_storeu_si128((__m128i *) (a.q + b*QK),      _mm512_cvtsepi32_epi8(i0));
    _mm_storeu_si128((__m128i *) (a.q + b*QK + 16), _mm512_cvtsepi32_epi8(i1));
    a.s[b] = -12*_mm512_reduce_add_epi32(_mm512_add_epi32(i0, i1));
    a.d[b] = d;
}

void quantize_row(const float * x, int n, const acts & a) {
    for (int b = 0; b < n/QK; ++b) {
        const __m512 v0 = _mm512_loadu_ps(x + b*QK);
        const __m512 v1 = _mm512_loadu_ps(x + b*QK + 16);
        quantize(v0, v1, _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1))), a, b);
    }
}

// tanh of x >= 0 as e/(e + 2) with e = expm1(2*x), without cancellation near zero
inline __m512 tanh_pos(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 x2  = _mm512_min_ps(_mm512_add_ps(x, x), _mm512_set1_ps(40.0f));
    const __m512 n   = _mm512_roundscale_ps(_mm512_mul_ps(x2, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 r   = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x2));
    __m512 p = _mm512_set1_ps(1.0f/5040.0f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f/720.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f/120.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f/24.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f/6.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(_mm512_mul_ps(p, r), r, r);
    const __m512 s = _mm512_scalef_ps(one, n);
    const __m512 e = _mm512_fmadd_ps(s, p, _mm512_sub_ps(s, one));
    return _mm512_div_ps(e, _mm512_add_ps(e, _mm512_set1_ps(2.0f)));
}

// a block of 32 values after the clamp and the squared ReLU
inline void quantize_relu2(const float * x, float clamp, const acts & a, int b) {
    const __m512 z  = _mm512_setzero_ps();
    __m512       v0 = _mm512_max_ps(_mm512_loadu_ps(x),      z);
    __m512       v1 = _mm512_max_ps(_mm512_loadu_ps(x + 16), z);
    if (clamp > 0.0f) {
        const __m512 c  = _mm512_set1_ps(clamp);
        const __m512 ic = _mm512_set1_ps(1.0f/clamp);
        v0 = _mm512_mul_ps(tanh_pos(_mm512_mul_ps(v0, ic)), c);
        v1 = _mm512_mul_ps(tanh_pos(_mm512_mul_ps(v1, ic)), c);
    }
    v0 = _mm512_mul_ps(v0, v0);
    v1 = _mm512_mul_ps(v1, v1);
    quantize(v0, v1, _mm512_reduce_max_ps(_mm512_max_ps(v0, v1)), a, b);
}

// the values of block b that are not zero
inline uint32_t nonzero(const acts & a, int b) {
    const __m256i q = _mm256_loadu_si256((const __m256i *) (a.q + b*QK));
    return _mm256_test_epi8_mask(q, q);
}

// memory read while the kernel computes, one line after the other
struct stream {
    const uint8_t * next;
    const uint8_t * end;
    int             n_block; // lines for each block
};

// NR rows, nb blocks of each: x[b][8][64] = values + 12 (0 to 24), 4 columns of row r in lane r, sx[b][16] = scale of the block of each row
void decode(const uint8_t * p, size_t row, int nb, uint8_t * x, float * sx, stream * ahead = nullptr) {
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
    const __m512i m4  = _mm512_set1_epi8(0x0f);
    const __m512i offs = _mm512_mullo_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), _mm512_set1_epi32((int) row));
    for (int b = 0; b < nb; ++b, p += BS, x += 8*64, sx += NR) {
        if (ahead != nullptr) {
            for (int i = 0; i < ahead->n_block && ahead->next < ahead->end; ++i, ahead->next += 64) {
                _mm_prefetch((const char *) ahead->next, _MM_HINT_T1);
            }
        }
        auto load = [&](int r) {
            __m512i z = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i *) (p + r*row + 1)));
            z = _mm512_inserti32x4(z, _mm_loadu_si128((const __m128i *) (p + (r +  4)*row + 1)), 1);
            z = _mm512_inserti32x4(z, _mm_loadu_si128((const __m128i *) (p + (r +  8)*row + 1)), 2);
            return _mm512_inserti32x4(z, _mm_loadu_si128((const __m128i *) (p + (r + 12)*row + 1)), 3);
        };
        const __m512i z0 = load(0), z1 = load(1), z2 = load(2), z3 = load(3);
        const __m512i t0 = _mm512_unpacklo_epi32(z0, z1), t1 = _mm512_unpacklo_epi32(z2, z3);
        const __m512i t2 = _mm512_unpackhi_epi32(z0, z1), t3 = _mm512_unpackhi_epi32(z2, z3);
        const __m512i g[4] = {
            _mm512_unpacklo_epi64(t0, t1), _mm512_unpackhi_epi64(t0, t1), _mm512_unpacklo_epi64(t2, t3), _mm512_unpackhi_epi64(t2, t3),
        };
        // the low nibbles are the first 16 values of the block, the high ones the others
        for (int k = 0; k < 4; ++k) {
            _mm512_store_si512(x + k*64,       _mm512_shuffle_epi8(lut, _mm512_and_si512(g[k], m4)));
            _mm512_store_si512(x + (k + 4)*64, _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(g[k], 4), m4)));
        }
        // the codes are twice the values, so the scale is half of 2^(e - 127), see GGML_E8M0_TO_FP32_HALF
        const __m512i   ei    = _mm512_and_si512(_mm512_i32gather_epi32(offs, p, 1), _mm512_set1_epi32(0xff));
        const __mmask16 small = _mm512_cmplt_epi32_mask(ei, _mm512_set1_epi32(2));
        __m512i bits = _mm512_slli_epi32(_mm512_sub_epi32(ei, _mm512_set1_epi32(1)), 23);
        bits = _mm512_mask_sllv_epi32(bits, small, _mm512_set1_epi32(0x00200000), ei);
        _mm512_store_ps(sx, _mm512_castsi512_ps(bits));
    }
}

// the cache lines of the weights decoded next, read from memory while the kernel computes: n_block of them for each block of the kernel
struct prefetch {
    const char ** next;
    const char ** end;
    int           n_block;
};

// the activations of the n tokens of a pass, in the order in which the kernel reads them: for each block 8 times 4 values of each token,
// then the sums and the scales of each token
constexpr int PACK = 10;

void pack(const acts * a, int n, int nb, int32_t * p) {
    for (int t = 0; t < n; ++t) {
        const int32_t * q = (const int32_t *) a[t].q;
        int32_t       * o = p + t;
        for (int b = 0; b < nb; ++b, q += 8, o += PACK*n) {
            for (int k = 0; k < 8; ++k) {
                o[k*n] = q[k];
            }
            o[8*n] = a[t].s[b];
            memcpy(o + 9*n, &a[t].d[b], sizeof(float));
        }
    }
}

// acc[t][0..G*NR-1] = G*NR rows times the packed activations of token t, over nb blocks (added to acc if !first)
template <int G, int N>
void kernel(bool first, int nb, const uint8_t * x, const float * sx, const int32_t * p, float * const * acc, prefetch & pf) {
    __m512 f0[N];
    __m512 f1[N];
    for (int t = 0; t < N; ++t) {
        f0[t] = first ? _mm512_setzero_ps() : _mm512_loadu_ps(acc[t]);
        f1[t] = first || G == 1 ? _mm512_setzero_ps() : _mm512_loadu_ps(acc[t] + NR);
    }
    for (int b = 0; b < nb; ++b, x += 8*64, sx += NR, p += PACK*N) {
        __m512i v0[N];
        __m512i v1[N];
#pragma GCC unroll 6
        for (int t = 0; t < N; ++t) {
            v0[t] = _mm512_set1_epi32(p[8*N + t]);
            v1[t] = v0[t];
        }
        for (int i = 0; i < pf.n_block && pf.next < pf.end; ++i) {
            _mm_prefetch(*pf.next++, _MM_HINT_T1);
        }
#pragma GCC unroll 8
        for (int k = 0; k < 8; ++k) {
            const __m512i x0 = _mm512_load_si512(x + k*64);
            const __m512i x1 = G == 2 ? _mm512_load_si512(x + NC*8*64 + k*64) : x0;
#pragma GCC unroll 6
            for (int t = 0; t < N; ++t) {
                const __m512i y = _mm512_set1_epi32(p[k*N + t]);
                v0[t] = _mm512_dpbusd_epi32(v0[t], x0, y);
                if (G == 2) {
                    v1[t] = _mm512_dpbusd_epi32(v1[t], x1, y);
                }
            }
        }
        const __m512 s0 = _mm512_load_ps(sx);
        const __m512 s1 = G == 2 ? _mm512_load_ps(sx + NC*NR) : s0;
#pragma GCC unroll 6
        for (int t = 0; t < N; ++t) {
            const __m512 d = _mm512_castsi512_ps(_mm512_set1_epi32(p[9*N + t]));
            f0[t] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(v0[t]), d), s0, f0[t]);
            if (G == 2) {
                f1[t] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(v1[t]), d), s1, f1[t]);
            }
        }
    }
    for (int t = 0; t < N; ++t) {
        _mm512_storeu_ps(acc[t], f0[t]);
        if (G == 2) {
            _mm512_storeu_ps(acc[t] + NR, f1[t]);
        }
    }
}

template <int G>
void kernel_n(int n, bool first, int nb, const uint8_t * x, const float * sx, const int32_t * p, float * const * acc, prefetch & pf) {
    switch (n) {
        case 1:  kernel<G, 1>(first, nb, x, sx, p, acc, pf); break;
        case 2:  kernel<G, 2>(first, nb, x, sx, p, acc, pf); break;
        case 3:  kernel<G, 3>(first, nb, x, sx, p, acc, pf); break;
        case 4:  kernel<G, 4>(first, nb, x, sx, p, acc, pf); break;
        case 5:  kernel<G, 5>(first, nb, x, sx, p, acc, pf); break;
        default: kernel<G, 6>(first, nb, x, sx, p, acc, pf); break;
    }
}

struct alignas(64) scratch {
    uint8_t x[NG*NC*8*64];
    float   sx[NG*NC*NR];
};

// passes of the same size, not full ones and a short one
inline int pass_begin(int n_tokens, int i) {
    const int n_passes = (n_tokens + NT - 1)/NT;
    return n_tokens*i/n_passes;
}

// y[t][0..G*NR-1] = rows r to r + G*NR - 1 of w times the activations packed for each pass, next = first weights read after these rows
template <int G>
void rows(const uint8_t * w, int r, int n_cols, const int32_t * p, float * const * y, int n_tokens, scratch & sc, const uint8_t * next) {
    const int    nb  = n_cols/QK;
    const size_t row = (size_t) nb*BS;
    const int    n_passes = (n_tokens + NT - 1)/NT;
    for (int b0 = 0; b0 < nb; b0 += NC) {
        const int n = std::min(NC, nb - b0);
        const uint8_t * src = w + r*row + (size_t) b0*BS;
        for (int g = 0; g < G; ++g) {
            decode(src + g*NR*row, row, n, sc.x + g*NC*8*64, sc.sx + g*NC*NR);
        }

        // the weights of the next decode: the next blocks of these rows, else the first blocks of the next rows
        const bool      last = b0 + NC >= nb;
        const uint8_t * q    = last ? next : src + (size_t) NC*BS;
        const size_t    size = (size_t) std::min(NC, last ? nb : nb - b0 - NC)*BS;
        const char    * lines[NG*NR*(NC*BS/64 + 2)];
        prefetch pf = { lines, lines, 0 };
        if (q != nullptr) {
            for (int i = 0; i < G*NR; ++i) {
                const uintptr_t first = ((uintptr_t) (q + i*row)) & ~(uintptr_t) 63;
                for (uintptr_t l = first; l < (uintptr_t) (q + i*row) + size; l += 64) {
                    if (pf.end == lines || pf.end[-1] != (const char *) l) {
                        *pf.end++ = (const char *) l;
                    }
                }
            }
            pf.n_block = (int) (pf.end - pf.next + n_passes*n - 1)/(n_passes*n);
        }
        for (int i = 0; i < n_passes; ++i) {
            const int t0 = pass_begin(n_tokens, i);
            const int nt = pass_begin(n_tokens, i + 1) - t0;
            kernel_n<G>(nt, b0 == 0, n, sc.x, sc.sx, p + (size_t) PACK*(t0*nb + b0*nt), y + t0, pf);
        }
    }
}

// rows for a few tokens (one pass): most of the time is the read of the weights, so the rows after these (next) are read while these are decoded,
// a line after the other. A list of the lines, as in rows, would take as long as the kernel
template <int G>
void rows_few(const uint8_t * w, int n_cols, const int32_t * p, float * const * y, int n_tokens, scratch & sc, const uint8_t * next) {
    const int    nb  = n_cols/QK;
    const size_t row = (size_t) nb*BS;
    stream ahead = { next, next == nullptr ? nullptr : next + G*NR*row, (NR*BS + 63)/64 };
    prefetch none = { nullptr, nullptr, 0 };
    for (int b0 = 0; b0 < nb; b0 += NC) {
        const int n = std::min(NC, nb - b0);
        for (int g = 0; g < G; ++g) {
            decode(w + g*NR*row + (size_t) b0*BS, row, n, sc.x + g*NC*8*64, sc.sx + g*NC*NR, &ahead);
        }
        kernel_n<G>(n_tokens, b0 == 0, n, sc.x, sc.sx, p + (size_t) PACK*b0*n_tokens, y, none);
    }
}

// Z6 (L42): the up matrix of an expert by lanes, see llama_z6_moe_cpu_to_lanes
// The rows are in groups of 32, each with the codes as the kernel reads them: for each block of 32 columns NG*4 registers, those that decode makes from the
// blocks of the GGUF (4 bytes of a row in each lane: 4 values in the low nibbles, the values 16 columns after them in the high ones), then the exponents of
// the rows for each block. No exponent is less than 2, so that a scale is only a shift
constexpr int LC = NG*4*64; // bytes of the codes of a group for a block of columns
static_assert(NG*NR == QK && LC + QK == QK*BS, "");

// 32 rows of w to out, false if an exponent is too small
bool lanes_pack(const uint8_t * w, int nb, uint8_t * out) {
    const size_t row = (size_t) nb*BS;
    int e = 255;
    for (int b = 0; b < nb; ++b) {
        for (int r = 0; r < QK; ++r) {
            const uint8_t * src = w + r*row + (size_t) b*BS;
            e = std::min<int>(e, src[0]);
            out[(size_t) nb*LC + b*QK + r] = src[0];
            for (int k = 0; k < 4; ++k) {
                memcpy(out + (size_t) b*LC + (r/NR*4 + k)*64 + r%NR*4, src + 1 + k*4, 4);
            }
        }
    }
    return e >= 2;
}

void lanes_unpack(const uint8_t * w, int nb, uint8_t * out) {
    const size_t row = (size_t) nb*BS;
    for (int b = 0; b < nb; ++b) {
        for (int r = 0; r < QK; ++r) {
            uint8_t * dst = out + r*row + (size_t) b*BS;
            dst[0] = w[(size_t) nb*LC + b*QK + r];
            for (int k = 0; k < 4; ++k) {
                memcpy(dst + 1 + k*4, w + (size_t) b*LC + (r/NR*4 + k)*64 + r%NR*4, 4);
            }
        }
    }
}

inline __m512 lanes_scale(const uint8_t * e) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i *) e)), _mm512_set1_epi32(1)), 23));
}

// y[t][0..31] = the group at w times the packed activations of N tokens (one pass), next = the group read after this one
template <int N>
void lanes(const uint8_t * w, int nb, const int32_t * p, float * const * y, const uint8_t * next) {
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
    const __m512i m4  = _mm512_set1_epi8(0x0f);
    const uint8_t * e = w + (size_t) nb*LC;
    __m512 f0[N];
    __m512 f1[N];
#pragma GCC unroll 6
    for (int t = 0; t < N; ++t) {
        f0[t] = _mm512_setzero_ps();
        f1[t] = _mm512_setzero_ps();
    }
    if (next != nullptr) {
        for (int i = 0; i < nb*QK; i += 64) {
            _mm_prefetch((const char *) next + (size_t) nb*LC + i, _MM_HINT_T1);
        }
    }
    for (int b = 0; b < nb; ++b, w += LC, e += QK, p += PACK*N) {
        __m512i v0[N];
        __m512i v1[N];
#pragma GCC unroll 6
        for (int t = 0; t < N; ++t) {
            v0[t] = _mm512_set1_epi32(p[8*N + t]);
            v1[t] = v0[t];
        }
        if (next != nullptr) {
#pragma GCC unroll 8
            for (int i = 0; i < LC; i += 64) {
                _mm_prefetch((const char *) next + (size_t) b*LC + i, _MM_HINT_T1);
            }
        }
#pragma GCC unroll 4
        for (int k = 0; k < 4; ++k) {
            const __m512i g0 = _mm512_load_si512(w + k*64);
            const __m512i g1 = _mm512_load_si512(w + k*64 + LC/2);
            // the low nibbles are the first 16 values of the block, the high ones the others
            const __m512i l0 = _mm512_shuffle_epi8(lut, _mm512_and_si512(g0, m4));
            const __m512i h0 = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(g0, 4), m4));
            const __m512i l1 = _mm512_shuffle_epi8(lut, _mm512_and_si512(g1, m4));
            const __m512i h1 = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(g1, 4), m4));
#pragma GCC unroll 6
            for (int t = 0; t < N; ++t) {
                const __m512i yl = _mm512_set1_epi32(p[k*N + t]);
                const __m512i yh = _mm512_set1_epi32(p[(k + 4)*N + t]);
                v0[t] = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(v0[t], l0, yl), h0, yh);
                v1[t] = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(v1[t], l1, yl), h1, yh);
            }
        }
        const __m512 s0 = lanes_scale(e);
        const __m512 s1 = lanes_scale(e + NR);
#pragma GCC unroll 6
        for (int t = 0; t < N; ++t) {
            const __m512 d = _mm512_castsi512_ps(_mm512_set1_epi32(p[9*N + t]));
            f0[t] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(v0[t]), d), s0, f0[t]);
            f1[t] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(v1[t]), d), s1, f1[t]);
        }
    }
    for (int t = 0; t < N; ++t) {
        _mm512_storeu_ps(y[t],      f0[t]);
        _mm512_storeu_ps(y[t] + NR, f1[t]);
    }
}

// rows of a group by lanes, for any number of tokens: as rows, with more than a pass the values are decoded once for all of them
void rows_lanes(const uint8_t * w, int nb, const int32_t * p, float * const * y, int n_tokens, scratch & sc, const uint8_t * next) {
    switch (n_tokens) {
        case 1: lanes<1>(w, nb, p, y, next); return;
        case 2: lanes<2>(w, nb, p, y, next); return;
        case 3: lanes<3>(w, nb, p, y, next); return;
        case 4: lanes<4>(w, nb, p, y, next); return;
        case 5: lanes<5>(w, nb, p, y, next); return;
        case 6: lanes<6>(w, nb, p, y, next); return;
        default: break;
    }
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
    const __m512i m4  = _mm512_set1_epi8(0x0f);
    const int n_passes = (n_tokens + NT - 1)/NT;
    for (int b0 = 0; b0 < nb; b0 += NC) {
        const int n = std::min(NC, nb - b0);
        for (int g = 0; g < NG; ++g) {
            for (int b = 0; b < n; ++b) {
                const uint8_t * c = w + (size_t) (b0 + b)*LC + g*(LC/NG);
                uint8_t       * x = sc.x + ((size_t) g*NC + b)*8*64;
                for (int k = 0; k < 4; ++k) {
                    const __m512i v = _mm512_load_si512(c + k*64);
                    _mm512_store_si512(x + k*64,       _mm512_shuffle_epi8(lut, _mm512_and_si512(v, m4)));
                    _mm512_store_si512(x + (k + 4)*64, _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(v, 4), m4)));
                }
                _mm512_store_ps(sc.sx + (g*NC + b)*NR, lanes_scale(w + (size_t) nb*LC + (b0 + b)*QK + g*NR));
            }
        }
        // the lines read by the next decode
        const bool      last = b0 + NC >= nb;
        const uint8_t * q    = last ? next : w + (size_t) (b0 + NC)*LC;
        const char    * lines[NC*LC/64];
        prefetch pf = { lines, lines, 0 };
        if (q != nullptr) {
            const int n_next = std::min(NC, last ? nb : nb - b0 - NC)*LC/64;
            for (int i = 0; i < n_next; ++i) {
                *pf.end++ = (const char *) q + i*64;
            }
            pf.n_block = (n_next + n_passes*n - 1)/(n_passes*n);
        }
        for (int i = 0; i < n_passes; ++i) {
            const int t0 = pass_begin(n_tokens, i);
            const int nt = pass_begin(n_tokens, i + 1) - t0;
            kernel_n<NG>(nt, b0 == 0, n, sc.x, sc.sx, p + (size_t) PACK*(t0*nb + b0*nt), y + t0, pf);
        }
    }
}

// the activations of all the passes: the tokens t0 to t0 + n - 1 of a pass begin at PACK*t0*nb
void pack_all(const acts * a, int n_tokens, int nb, int32_t * p) {
    const int n_passes = (n_tokens + NT - 1)/NT;
    for (int i = 0; i < n_passes; ++i) {
        const int t0 = pass_begin(n_tokens, i);
        pack(a + t0, pass_begin(n_tokens, i + 1) - t0, nb, p + (size_t) PACK*t0*nb);
    }
}

// Z6 (L34): the down matrix of an expert by neuron, see llama_z6_moe_cpu_by_neuron
// The rows are in parts of SR, each with a unit for each block of 32 neurons: the exponents of the rows, then the codes of each neuron for all the
// rows, SP cache lines. The codes of rows r and r + 64 of a line are the low and the high nibble of a byte, whose position is such that two
// unpacks of the bytes of 4 neurons give 16 rows in a register in their order
constexpr int    SL = 128;            // rows of a cache line of codes
constexpr int    SP = 3;              // cache lines of a neuron
constexpr int    SR = SP*SL;          // rows of a part
constexpr size_t SU = (size_t) SR*BS; // bytes of a unit
constexpr int    AHEAD = 40;          // cache lines read ahead

inline int sparse_byte(int r) { // of row r of a line
    return r%16/4*16 + r/32%2*8 + r%32/16*4 + r%4;
}

// the down matrix w of an expert, n rows, from rows of blocks to units. tmp: memory of the same size
// an exponent becomes the one of the scale of the codes (twice the values): with less than 2 the block is a zero next to any other
void sparse_pack(uint8_t * w, int n, int nb, uint8_t * tmp) {
    const size_t row = (size_t) nb*BS;
    memcpy(tmp, w, n*row);
    int pos[SL];
    for (int r = 0; r < SL; ++r) {
        pos[r] = sparse_byte(r);
    }
    for (int p = 0; p < n/SR; ++p) {
        for (int b = 0; b < nb; ++b) {
            uint8_t * u     = w + ((size_t) p*nb + b)*SU;
            uint8_t * codes = u + SR;
            memset(codes, 0, SU - SR);
            for (int r = 0; r < SR; ++r) {
                const uint8_t * src = tmp + (size_t) (p*SR + r)*row + (size_t) b*BS;
                const bool none = src[0] < 2;
                u[r] = none ? 1 : src[0] - 1;
                uint8_t * dst   = codes + r/SL*64 + pos[r%SL];
                const int shift = r%SL >= 64 ? 4 : 0;
                for (int i = 0; i < 16 && !none; ++i) {
                    dst[i*SR/2]        |= (uint8_t) ((src[1 + i] & 0x0f) << shift);
                    dst[(i + 16)*SR/2] |= (uint8_t) ((src[1 + i] >> 4)   << shift);
                }
            }
        }
    }
}

// a block of the activations of a token that is not zero, for some lines of a part
struct sparse_block {
    const uint8_t * u;
    const int8_t  * q;
    float         * y; // the rows of the part
    uint32_t        mask;
    int32_t         s; // -12*sum of the values
    float           d;
    int16_t         line;
    int16_t         n_lines;
};

inline int sparse_prefetch(const sparse_block & t) {
    const char * e = (const char *) t.u + t.line*SL;
    for (int l = 0; l < 2*t.n_lines; ++l) {
        _mm_prefetch(e + l*64, _MM_HINT_T0);
    }
    const char * codes = (const char *) t.u + SR + t.line*64;
    for (uint32_t m = t.mask; m != 0; m &= m - 1) {
        const char * c = codes + __builtin_ctz(m)*(SR/2);
        for (int l = 0; l < t.n_lines; ++l) {
            _mm_prefetch(c + l*64, _MM_HINT_T0);
        }
    }
    return t.n_lines*(2 + __builtin_popcount(t.mask));
}

// v[l][j]: 16-bit sums of the neurons of mask, for 32 rows in the order of sparse_byte
template <int N>
inline void sparse_sums(const uint8_t * codes, const int8_t * q, uint32_t mask, __m512i (*v)[4]) {
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    const __m512i m4  = _mm512_set1_epi8(0x0f);
    for (int l = 0; l < N; ++l) {
        for (int j = 0; j < 4; ++j) {
            v[l][j] = _mm512_setzero_si512();
        }
    }
    while (mask != 0) {
        // two neurons at a time, the last one with itself times zero if they are odd
        const int n0 = __builtin_ctz(mask);
        mask &= mask - 1;
        const int n1 = mask != 0 ? __builtin_ctz(mask) : n0;
        const int q1 = mask != 0 ? q[n1] : 0;
        mask &= mask - 1; // 0 stays 0
        const __m512i   y  = _mm512_set1_epi16((int16_t) (q[n0] | q1 << 8));
        const uint8_t * c0 = codes + n0*(SR/2);
        const uint8_t * c1 = codes + n1*(SR/2);
#pragma GCC unroll 3
        for (int l = 0; l < N; ++l) {
            const __m512i x0 = _mm512_load_si512(c0 + l*64);
            const __m512i x1 = _mm512_load_si512(c1 + l*64);
            const __m512i a0 = _mm512_shuffle_epi8(lut, _mm512_and_si512(x0, m4));
            const __m512i a1 = _mm512_shuffle_epi8(lut, _mm512_and_si512(x1, m4));
            const __m512i b0 = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(x0, 4), m4));
            const __m512i b1 = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(x1, 4), m4));
            v[l][0] = _mm512_add_epi16(v[l][0], _mm512_maddubs_epi16(y, _mm512_unpacklo_epi8(a0, a1)));
            v[l][1] = _mm512_add_epi16(v[l][1], _mm512_maddubs_epi16(y, _mm512_unpackhi_epi8(a0, a1)));
            v[l][2] = _mm512_add_epi16(v[l][2], _mm512_maddubs_epi16(y, _mm512_unpacklo_epi8(b0, b1)));
            v[l][3] = _mm512_add_epi16(v[l][3], _mm512_maddubs_epi16(y, _mm512_unpackhi_epi8(b0, b1)));
        }
    }
}

// 32-bit sums of 16 rows in their order: the first (H = 0) or the others of the 32 rows of v
template <int H>
inline __m512i sparse_wide(__m512i v) {
    return _mm512_srai_epi32(H == 0 ? _mm512_unpacklo_epi16(v, v) : _mm512_unpackhi_epi16(v, v), 16);
}

// adds a block to the rows, the same sums and in the same order as kernel()
// a value is 12 at most: if the sum of the activations is small enough (it nearly always is) no 16-bit sum overflows, else (TWO) 16 neurons at a time
template <int N, bool TWO>
void sparse_rows(const sparse_block & t) {
    const uint8_t * codes = t.u + SR + t.line*64;
    __m512i v[N][4];
    __m512i w[TWO ? N : 1][4];
    sparse_sums<N>(codes, t.q, TWO ? t.mask & 0xffff : t.mask, v);
    if constexpr (TWO) {
        sparse_sums<N>(codes, t.q, t.mask & 0xffff0000u, w);
    }
    const __m512    d = _mm512_set1_ps(t.d);
    const uint8_t * e = t.u + t.line*SL;
    float         * y = t.y + t.line*SL;
#pragma GCC unroll 3
    for (int l = 0; l < N; ++l) {
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j, e += 32, y += 32) {
            __m512i i0 = sparse_wide<0>(v[l][j]);
            __m512i i1 = sparse_wide<1>(v[l][j]);
            if constexpr (TWO) {
                i0 = _mm512_add_epi32(i0, sparse_wide<0>(w[l][j]));
                i1 = _mm512_add_epi32(i1, sparse_wide<1>(w[l][j]));
            }
            const __m512 s0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i *) e)),        23));
            const __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i *) (e + 16))), 23));
            _mm512_storeu_ps(y,      _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(i0), d), s0, _mm512_loadu_ps(y)));
            _mm512_storeu_ps(y + 16, _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(i1), d), s1, _mm512_loadu_ps(y + 16)));
        }
    }
}

template <int N>
inline void sparse_rows(const sparse_block & t) {
    if (t.s < -32767) {
        sparse_rows<N, true>(t);
    } else {
        sparse_rows<N, false>(t);
    }
}

void sparse_run(const sparse_block * t, size_t n) {
    size_t f   = 0;
    int    out = 0; // cache lines asked and not used yet
    for (size_t i = 0; i < n; ++i) {
        while (f < n && (out < AHEAD || f <= i)) {
            out += sparse_prefetch(t[f++]);
        }
        switch (t[i].n_lines) {
            case 1:  sparse_rows<1>(t[i]); break;
            case 2:  sparse_rows<2>(t[i]); break;
            default: sparse_rows<3>(t[i]); break;
        }
        out -= t[i].n_lines*(2 + __builtin_popcount(t[i].mask));
    }
}

// decode() for 32 rows of a part of a matrix by neuron: rows j*32 to j*32 + 31 of a line, nb blocks, x and sx for the two registers of kernel<2>
void sparse_decode(const uint8_t * u, int line, int j, int nb, uint8_t * x, float * sx, stream & ahead) {
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
    const __m512i m4  = _mm512_set1_epi8(0x0f);
    for (int b = 0; b < nb; ++b, u += SU, x += 8*64, sx += NR) {
        for (int i = 0; i < ahead.n_block && ahead.next < ahead.end; ++i, ahead.next += 64) {
            _mm_prefetch((const char *) ahead.next, _MM_HINT_T1);
        }
        const uint8_t * codes = u + SR + line*64;
#pragma GCC unroll 8
        for (int k = 0; k < 8; ++k) {
            __m512i z[4];
#pragma GCC unroll 4
            for (int i = 0; i < 4; ++i) {
                const __m512i c = _mm512_load_si512(codes + (4*k + i)*(SR/2));
                z[i] = _mm512_shuffle_epi8(lut, _mm512_and_si512(j >= 2 ? _mm512_srli_epi16(c, 4) : c, m4));
            }
            const __m512i p0 = j % 2 == 0 ? _mm512_unpacklo_epi8(z[0], z[1]) : _mm512_unpackhi_epi8(z[0], z[1]);
            const __m512i p1 = j % 2 == 0 ? _mm512_unpacklo_epi8(z[2], z[3]) : _mm512_unpackhi_epi8(z[2], z[3]);
            _mm512_store_si512(x + k*64,             _mm512_unpacklo_epi16(p0, p1));
            _mm512_store_si512(x + NC*8*64 + k*64, _mm512_unpackhi_epi16(p0, p1));
        }
        const __m128i * e = (const __m128i *) (u + line*SL + j*32);
        _mm512_store_ps(sx,         _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_load_si128(e)),     23)));
        _mm512_store_ps(sx + NC*NR, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_load_si128(e + 1)), 23)));
    }
}

// rows() for a part of a matrix by neuron: y[t][0..SR-1], next = first weights read after this part
void sparse_part(const uint8_t * w, int nb, const int32_t * p, float * const * y, int n_tokens, scratch & sc, const uint8_t * next) {
    const int n_passes = (n_tokens + NT - 1)/NT;
    prefetch none = { nullptr, nullptr, 0 };
    float * yr[MAX_TASK];
    for (int b0 = 0; b0 < nb; b0 += NC) {
        const int n = std::min(NC, nb - b0);
        const uint8_t * u = w + (size_t) b0*SU;
        const uint8_t * q = b0 + NC < nb ? u + (size_t) NC*SU : next;
        stream ahead = { q, q == nullptr ? nullptr : q + (size_t) n*SU, (int) (SU/64 + SP*4 - 1)/(SP*4) };
        for (int r = 0; r < SR; r += 32) {
            sparse_decode(u, r/SL, r%SL/32, n, sc.x, sc.sx, ahead);
            for (int t = 0; t < n_tokens; ++t) {
                yr[t] = y[t] + r;
            }
            for (int i = 0; i < n_passes; ++i) {
                const int t0 = pass_begin(n_tokens, i);
                const int nt = pass_begin(n_tokens, i + 1) - t0;
                kernel_n<NG>(nt, b0 == 0, n, sc.x, sc.sx, p + (size_t) PACK*(t0*nb + b0*nt), yr + t0, none);
            }
        }
    }
}

void barrier(llama_z6_moe_cpu & st, int nth) {
    const int f = st.phase.load(std::memory_order_acquire);
    if (st.arrived.fetch_add(1, std::memory_order_acq_rel) == nth - 1) {
        st.arrived.store(0, std::memory_order_relaxed);
        st.phase.store(f + 1, std::memory_order_release);
    } else {
        while (st.phase.load(std::memory_order_acquire) == f) {
            _mm_pause();
        }
    }
}

} // namespace

// Z6: LLAMA_Z6_LETTURA_TEMPI=1 writes the mean times of the steps of the ubatches from 1000 tokens (a larger value is the minimum), every 280 calls
namespace {
struct z6_reading_times {
    double  sum[6] = {};
    int     n      = 0;
    int64_t pairs  = 0, hot = 0;
};
}
static int z6_reading_times_min() {
    static const int n = [] {
        const char * env = getenv("LLAMA_Z6_LETTURA_TEMPI");
        return env == nullptr ? INT_MAX : atoi(env) > 1 ? atoi(env) : 1000;
    }();
    return n;
}

// Z6 (L96): two-phase reading and active-neuron down for the shortest tasks
static bool z6_reading_sparse_on() {
    static const bool on = [] {
        const char * env = getenv("LLAMA_Z6_LETTURA_SPARSA");
        return env != nullptr && strcmp(env, "1") == 0;
    }();
    return on;
}

static void thread_stay(const llama_z6_moe_cpu & st, int ith, int node, int i, int n);

void llama_z6_moe_cpu_compute(llama_z6_moe_cpu & st, const llama_z6_moe_cpu_args & a, int ith, int nth) {
    const bool timed = ith == 0 && a.n_tokens >= z6_reading_times_min();
    int64_t    tm[6] = {};
    int64_t    launch_begin = 0, launch_end = 0;
    if (timed) { tm[0] = ggml_time_us(); }
    const int nb_in = a.n_embd/QK;
    const int nb_ff = a.n_ff/QK;
    const bool reading = st.peer != nullptr && a.n_embd == LLAMA_Z6_HOT_N_EMBD && a.n_ff == LLAMA_Z6_HOT_N_FF && st.peer->hot_reading(a.up_tensor);
    const auto found = z6_reading_sparse_on() ? node_maps().get(a.up) : std::pair<const llama_z6_moe_cpu_map *, int>{ nullptr, 1 };
    const llama_z6_moe_cpu_map * reading_map = found.first;
    const bool reading_nodes_split = reading_map != nullptr && found.second > 1 && nth >= found.second;
    const int reading_nodes = reading_nodes_split ? found.second : 1;
    // Z6 (L96): fused sparse down is for small batches; large batches use the NUMA path
    const bool reading_sparse_down = z6_reading_sparse_on() && reading_map == nullptr && a.by_neuron &&
        a.n_tokens > 0 && a.n_tokens <= MAX_TASK && a.n_used > 0;
    const bool reading_split = z6_reading_sparse_on() && a.n_tokens > 0 && a.n_used > 0 && reading_nodes_split &&
        (!a.by_neuron || !reading_map->part.empty());
    std::unique_lock<std::mutex> compute_lock;
    if (ith == 0 && reading) {
        compute_lock = std::unique_lock<std::mutex>(st.compute_mutex);
    }

    // the first thread allocates, then lists the tokens of each expert while the others quantize the input
    if (ith == 0) {
        st.q.get((size_t) a.n_tokens*a.n_embd);
        st.s.get((size_t) a.n_tokens*nb_in);
        st.d.get((size_t) a.n_tokens*nb_in);
        st.out.get((size_t) a.n_tokens*a.n_used*a.n_embd);
        if (reading_split) {
            const size_t pairs = (size_t) a.n_tokens*a.n_used;
            GGML_ASSERT(a.n_ff > 0 && pairs <= SIZE_MAX/(size_t) a.n_ff);
            st.read_hq.get(pairs*a.n_ff);
            st.read_hs.get(pairs*nb_ff);
            st.read_hd.get(pairs*nb_ff);
            st.read_hm.get(pairs*nb_ff);
        }
        st.next.store(0, std::memory_order_relaxed);
        st.hot_active = false;
        st.hot_call   = {};
        st.hot_pairs.clear();
        st.hot_jobs.clear();
        if (reading) {
            const int32_t * slots = st.peer->hot_slots(a.up_tensor);
            st.hot_slot.assign(a.n_expert, -1);
            int n_hot = 0;
            if (slots != nullptr) {
                std::copy(slots, slots + a.n_expert, st.hot_slot.begin());
                for (int e = 0; e < a.n_expert; ++e) {
                    n_hot += st.hot_slot[e] >= 0;
                }
            }
            st.hot_row.assign((size_t) a.n_tokens*a.n_used, -1);
            const int64_t max_pairs = (int64_t) a.n_tokens*a.n_used;
            if (n_hot > 0 && max_pairs <= INT32_MAX) {
                st.peer->hot_prepare(a.up_tensor, (const float *) a.x, a.nb_x, a.n_tokens, (int) max_pairs, n_hot, st.clamp, st.hot_call);
            }
        }
    }
    barrier(st, nth);

    auto input = [&](int it) {
        return acts{ st.q.p + (size_t) it*a.n_embd, st.s.p + (size_t) it*nb_in, st.d.p + (size_t) it*nb_in };
    };

    if (ith == 0) {
        st.begin.assign(a.n_expert + 1, 0);
        for (int it = 0; it < a.n_tokens; ++it) {
            const int32_t * ids = (const int32_t *) (a.ids + it*a.nb_ids);
            for (int k = 0; k < a.n_used; ++k) {
                GGML_ASSERT(ids[k] >= 0 && ids[k] < a.n_expert);
                st.begin[ids[k] + 1]++;
            }
        }
        for (int e = 0; e < a.n_expert; ++e) {
            st.begin[e + 1] += st.begin[e];
        }
        if (reading && a.n_tokens >= 32) {
            st.peer->hot_count(a.up_tensor, st.begin.data(), a.n_expert);
        }
        st.list.resize((size_t) a.n_tokens*a.n_used);
        std::vector<int32_t> pos(st.begin.begin(), st.begin.end() - 1);
        for (int it = 0; it < a.n_tokens; ++it) {
            const int32_t * ids = (const int32_t *) (a.ids + it*a.nb_ids);
            for (int k = 0; k < a.n_used; ++k) {
                st.list[pos[ids[k]]++] = it*a.n_used + k;
            }
        }
        if (reading) {
            for (int e = 0; e < a.n_expert; ++e) {
                if (st.hot_slot[e] < 0) {
                    continue;
                }
                const int first = (int) st.hot_pairs.size();
                for (int i = st.begin[e]; i < st.begin[e + 1]; ++i) {
                    const int32_t row = st.list[i];
                    st.hot_row[row] = (int32_t) st.hot_pairs.size();
                    st.hot_pairs.push_back(row/a.n_used);
                }
                if ((int) st.hot_pairs.size() > first) {
                    st.hot_jobs.push_back(st.hot_slot[e]);
                    st.hot_jobs.push_back(first);
                    st.hot_jobs.push_back((int) st.hot_pairs.size() - first);
                }
            }
        }
        st.tasks.clear();
        for (int e = 0; e < a.n_expert; ++e) {
            const int n = st.begin[e + 1] - st.begin[e];
            // tasks of the same size, not a full one and a short one
            const int n_parts = (n + MAX_TASK - 1)/MAX_TASK;
            for (int i = 0; i < n_parts; ++i) {
                const int i0 = (int) ((int64_t) n*i/n_parts);
                const int i1 = (int) ((int64_t) n*(i + 1)/n_parts);
                st.tasks.push_back({ e, st.begin[e] + i0, i1 - i0 });
            }
        }
        // the longest first, so that the threads finish together
        std::sort(st.tasks.begin(), st.tasks.end(), [](const llama_z6_moe_cpu::task & x, const llama_z6_moe_cpu::task & y) {
            return x.n != y.n ? x.n > y.n : x.first < y.first;
        });
        if (reading_split) {
            const int max_task = READ_NUMA_MAX;
            st.read_tasks.clear();
            for (const auto & t : st.tasks) {
                if (t.n > max_task) {
                    continue;
                }
                for (int node = 0; node < reading_nodes; ++node) {
                    auto half = t;
                    half.node = node;
                    st.read_tasks.push_back(half);
                }
            }
            st.read_next.reset(new std::atomic<int>[2*reading_nodes]);
            for (int i = 0; i < 2*reading_nodes; ++i) {
                st.read_next[i].store(0, std::memory_order_relaxed);
            }
        }
        st.hot_active = reading && st.hot_call.device != nullptr && !st.hot_pairs.empty();
        if (timed) { tm[1] = ggml_time_us(); }
    }
    {
        const int n_threads = nth > 1 ? nth - 1 : 1;
        const int i         = nth > 1 ? ith - 1 : 0;
        if (i >= 0) {
            for (int it = (int) ((int64_t) a.n_tokens*i/n_threads); it < (int) ((int64_t) a.n_tokens*(i + 1)/n_threads); ++it) {
                if (st.hot_call.x != nullptr) {
                    st.peer->hot_copy_x(st.hot_call, (const float *) a.x, a.nb_x, it);
                }
                quantize_row((const float *) (a.x + it*a.nb_x), a.n_embd, input(it));
            }
        }
    }
    barrier(st, nth);
    if (ith == 0) {
        if (timed) { launch_begin = ggml_time_us(); }
        if (st.hot_active) {
            if (!st.peer->hot_launch(a.up_tensor, st.hot_pairs.data(), st.hot_jobs.data(), (int) st.hot_pairs.size(), (int) st.hot_jobs.size()/3, st.hot_call)) {
                GGML_ABORT("LLAMA_Z6_CALDI_LETTURA: failed to launch the hot expert graph; the CPU cannot take over after the thread barrier");
            }
        } else if (st.hot_call.device != nullptr) {
            st.peer->hot_cancel(st.hot_call);
        }
        if (timed) { launch_end = ggml_time_us(); }
    }

    static thread_local buffer<scratch> sc;
    static thread_local buffer<int8_t>  hq;
    static thread_local buffer<int32_t> hs;
    static thread_local buffer<float>   hd;
    static thread_local buffer<int32_t> packed;
    static thread_local buffer<uint32_t> read_masks;
    static thread_local std::vector<sparse_block> read_blocks;
    sc.get(1);
    packed.get((size_t) PACK*MAX_TASK*std::max(nb_in, nb_ff));
    hq.get((size_t) MAX_TASK*a.n_ff);
    hs.get((size_t) MAX_TASK*nb_ff);
    hd.get((size_t) MAX_TASK*nb_ff);
    if (reading_sparse_down) {
        read_masks.get((size_t) MAX_TASK*nb_ff);
    }

    const bool reading_two_phase = reading_split && !st.read_tasks.empty();
    if (reading_two_phase) {
        const int node = (int) ((int64_t) ith*reading_nodes/nth);
        if (reading_nodes_split && !llama_z6_crew_on() && (int) st.cpus.size() == reading_nodes) {
            const int first = (int) (((int64_t) node*nth + reading_nodes - 1)/reading_nodes);
            const int last  = (int) (((int64_t) (node + 1)*nth + reading_nodes - 1)/reading_nodes);
            thread_stay(st, ith, node, ith - first, last - first);
        }
        auto hidden = [&](int pair) {
            return acts{ st.read_hq.p + (size_t) pair*a.n_ff, st.read_hs.p + (size_t) pair*nb_ff, st.read_hd.p + (size_t) pair*nb_ff };
        };
        // Z6 (L96): all the up rows of a node, then a barrier before any down row
        for (;;) {
            const int i = st.read_next[node].fetch_add(1, std::memory_order_relaxed);
            if (i >= (int) st.read_tasks.size()) {
                break;
            }
            const auto & task = st.read_tasks[i];
            if (task.node != node || (st.hot_active && st.hot_slot[task.expert] >= 0)) {
                continue;
            }
            acts    in [MAX_TASK];
            acts    hid[MAX_TASK];
            float * y  [MAX_TASK];
            alignas(64) float h[MAX_TASK][QK];
            for (int t = 0; t < task.n; ++t) {
                const int32_t pair = task.first + t;
                const int32_t slot = st.list[pair];
                in [t] = input(slot/a.n_used);
                hid[t] = hidden(pair);
            }
            const uint8_t * up = a.up + (size_t) task.expert*a.nb_up;
            pack_all(in, task.n, nb_in, packed.p);
            for (int k = 0; k < 2; ++k) {
                const auto & r = reading_map->up[(size_t) task.expert*reading_nodes + node];
                for (int b = r.begin[k]; b < r.end[k]; ++b) {
                    for (int t = 0; t < task.n; ++t) {
                        y[t] = h[t];
                    }
                    const uint8_t * next = b + 1 < r.end[k] ? up + (size_t) (b + 1)*QK*nb_in*BS : nullptr;
                    if (a.by_lanes) {
                        rows_lanes(up + (size_t) b*QK*nb_in*BS, nb_in, packed.p, y, task.n, *sc.p, next);
                    } else {
                        rows<NG>(up, b*QK, a.n_embd, packed.p, y, task.n, *sc.p, next);
                    }
                    for (int t = 0; t < task.n; ++t) {
                        const int32_t pair = task.first + t;
                        quantize_relu2(h[t], st.clamp, hid[t], b);
                        st.read_hm.p[(size_t) pair*nb_ff + b] = nonzero(hid[t], b);
                    }
                }
            }
        }
        barrier(st, nth);

        // Z6 (L96): down rows of the same node, after every up half has finished
        for (;;) {
            const int i = st.read_next[reading_nodes + node].fetch_add(1, std::memory_order_relaxed);
            if (i >= (int) st.read_tasks.size()) {
                break;
            }
            const auto & task = st.read_tasks[i];
            if (task.node != node || (st.hot_active && st.hot_slot[task.expert] >= 0)) {
                continue;
            }
            acts    hid[MAX_TASK];
            float * y  [MAX_TASK];
            for (int t = 0; t < task.n; ++t) {
                hid[t] = hidden(task.first + t);
            }
            const uint8_t * down = a.down + (size_t) task.expert*a.nb_down;
            pack_all(hid, task.n, nb_ff, packed.p);
            if (a.by_neuron) {
                const int p = reading_map->part[(size_t) task.expert*reading_nodes + node];
                for (int t = 0; t < task.n; ++t) {
                    y[t] = st.out.p + (size_t) st.list[task.first + t]*a.n_embd + p*SR;
                }
                const uint8_t * w = down + (size_t) p*nb_ff*SU;
                if (task.n <= READ_SPARSE_MAX) {
                    read_blocks.clear();
                    for (int t = 0; t < task.n; ++t) {
                        memset(y[t], 0, SR*sizeof(float));
                        const int32_t pair = task.first + t;
                        for (int b = 0; b < nb_ff; ++b) {
                            const uint32_t mask = st.read_hm.p[(size_t) pair*nb_ff + b];
                            if (mask != 0) {
                                read_blocks.push_back({ w + (size_t) b*SU, hid[t].q + b*QK, y[t], mask, hid[t].s[b], hid[t].d[b], 0, SP });
                            }
                        }
                    }
                    sparse_run(read_blocks.data(), read_blocks.size());
                } else {
                    sparse_part(w, nb_ff, packed.p, y, task.n, *sc.p, nullptr);
                }
            } else {
                const auto & runs = reading_map->down[(size_t) task.expert*reading_nodes + node];
                for (int k = 0; k < 2; ++k) {
                    int r = runs.begin[k];
                    while (r < runs.end[k]) {
                        const bool two = r + 1 < runs.end[k];
                        for (int t = 0; t < task.n; ++t) {
                            y[t] = st.out.p + (size_t) st.list[task.first + t]*a.n_embd + r*NR;
                        }
                        if (two) {
                            const uint8_t * next = r + 2 < runs.end[k] ? down + (size_t) (r + 2)*NR*nb_ff*BS : nullptr;
                            rows<NG>(down, r*NR, a.n_ff, packed.p, y, task.n, *sc.p, next);
                            r += 2;
                        } else {
                            rows<1>(down, r*NR, a.n_ff, packed.p, y, task.n, *sc.p, nullptr);
                            ++r;
                        }
                    }
                }
            }
        }
    }
    for (;;) {
        const int i = st.next.fetch_add(1, std::memory_order_relaxed);
        if (i >= (int) st.tasks.size()) {
            break;
        }
        const auto & task = st.tasks[i];
        if (st.hot_active && st.hot_slot[task.expert] >= 0) {
            continue;
        }
        if (reading_two_phase && task.n <= READ_NUMA_MAX) {
            continue;
        }

        acts    in [MAX_TASK];
        acts    hid[MAX_TASK];
        float * y  [MAX_TASK];
        alignas(64) float h[MAX_TASK][QK];
        for (int t = 0; t < task.n; ++t) {
            const int32_t slot = st.list[task.first + t];
            in [t] = input(slot/a.n_used);
            hid[t] = { hq.p + (size_t) t*a.n_ff, hs.p + (size_t) t*nb_ff, hd.p + (size_t) t*nb_ff };
        }

        const uint8_t * up   = a.up   + (size_t) task.expert*a.nb_up;
        const uint8_t * down = a.down + (size_t) task.expert*a.nb_down;

        // likely the next task of this thread, if the others go at the same pace
        const uint8_t * next_up = i + nth < (int) st.tasks.size() ? a.up + (size_t) st.tasks[i + nth].expert*a.nb_up : nullptr;

        // up, 32 rows at a time: a block of the activations, quantized while it is in L1
        static_assert(NG*NR == QK);
        pack_all(in, task.n, nb_in, packed.p);
        for (int b = 0; b < nb_ff; ++b) {
            for (int t = 0; t < task.n; ++t) {
                y[t] = h[t];
            }
            const uint8_t * next = b + 1 < nb_ff ? up + (size_t) (b + 1)*QK*nb_in*BS : down;
            if (a.by_lanes) {
                rows_lanes(up + (size_t) b*QK*nb_in*BS, nb_in, packed.p, y, task.n, *sc.p, next);
            } else {
                rows<NG>(up, b*QK, a.n_embd, packed.p, y, task.n, *sc.p, next);
            }
            if (reading_sparse_down) {
                for (int t = 0; t < task.n; ++t) {
                    quantize_relu2(h[t], st.clamp, hid[t], b);
                    read_masks.p[(size_t) t*nb_ff + b] = nonzero(hid[t], b);
                }
            } else {
                for (int t = 0; t < task.n; ++t) {
                    quantize_relu2(h[t], st.clamp, hid[t], b);
                }
            }
        }
        pack_all(hid, task.n, nb_ff, packed.p);
        for (int p = 0; a.by_neuron && p < a.n_embd/SR; ++p) {
            for (int t = 0; t < task.n; ++t) {
                y[t] = st.out.p + (size_t) st.list[task.first + t]*a.n_embd + p*SR;
            }
            const uint8_t * w = down + (size_t) p*nb_ff*SU;
            if (reading_sparse_down && task.n <= READ_SPARSE_MAX) {
                read_blocks.clear();
                for (int t = 0; t < task.n; ++t) {
                    memset(y[t], 0, SR*sizeof(float));
                    for (int b = 0; b < nb_ff; ++b) {
                        const uint32_t mask = read_masks.p[(size_t) t*nb_ff + b];
                        if (mask != 0) {
                            read_blocks.push_back({ w + (size_t) b*SU, hid[t].q + b*QK, y[t], mask, hid[t].s[b], hid[t].d[b], 0, SP });
                        }
                    }
                }
                sparse_run(read_blocks.data(), read_blocks.size());
            } else {
                sparse_part(w, nb_ff, packed.p, y, task.n, *sc.p, (p + 1)*SR < a.n_embd ? w + (size_t) nb_ff*SU : next_up);
            }
        }
        for (int r = 0; !a.by_neuron && r < a.n_embd; r += QK) {
            for (int t = 0; t < task.n; ++t) {
                y[t] = st.out.p + (size_t) st.list[task.first + t]*a.n_embd + r;
            }
            rows<NG>(down, r, a.n_ff, packed.p, y, task.n, *sc.p, r + QK < a.n_embd ? down + (size_t) (r + QK)*nb_ff*BS : next_up);
        }
    }
    if (timed) { tm[2] = ggml_time_us(); }
    if (ith == 0 && st.hot_active) {
        st.peer->hot_wait(st.hot_call);
    }
    if (timed) { tm[3] = ggml_time_us(); }
    barrier(st, nth);
    if (timed) { tm[4] = ggml_time_us(); }

    // the sum does not depend on which thread computed each expert, nor on their order
    const float * hot_y = st.hot_active ? st.peer->hot_result(st.hot_call) : nullptr;
    auto row = [&](int it, int k) -> const float * {
        const int32_t selected = it*a.n_used + k;
        if (st.hot_active && st.hot_row[selected] >= 0) {
            return hot_y + (size_t) st.hot_row[selected]*a.n_embd;
        }
        return st.out.p + (size_t) selected*a.n_embd;
    };
    for (int it = (int) ((int64_t) a.n_tokens*ith/nth); it < (int) ((int64_t) a.n_tokens*(ith + 1)/nth); ++it) {
        const float * w = (const float *) (a.w + it*a.nb_w);
        float       * y = (float *) (a.y + it*a.nb_y);
        for (int i = 0; i < a.n_embd; i += 16) {
            __m512 sum = _mm512_mul_ps(_mm512_loadu_ps(row(it, 0) + i), _mm512_set1_ps(w[0]));
            for (int k = 1; k < a.n_used; ++k) {
                sum = _mm512_fmadd_ps(_mm512_loadu_ps(row(it, k) + i), _mm512_set1_ps(w[k]), sum);
            }
            _mm512_storeu_ps(y + i, sum);
        }
    }
    barrier(st, nth);
    if (timed) {
        static z6_reading_times r;
        static int64_t last_end = 0;
        tm[5] = ggml_time_us();
        r.sum[0] += ((tm[1] - tm[0]) + (launch_end - launch_begin))*1e-3;
        for (int i = 1; i < 5; ++i) { r.sum[i] += (tm[i + 1] - tm[i])*1e-3; }
        r.sum[1] -= (launch_end - launch_begin)*1e-3;
        r.sum[5] += last_end != 0 && tm[0] - last_end < 1000000 ? (tm[0] - last_end)*1e-3 : 0.0;
        last_end  = tm[5];
        r.pairs += (int64_t) a.n_tokens*a.n_used;
        r.hot   += st.hot_active ? (int64_t) st.hot_pairs.size() : 0;
        {
            // share of the pairs of the experts that are here now, of the most used ones of the last blocks, and of the next block by the last ones
            static std::map<const void *, std::vector<int64_t>> cur, old;
            static std::map<const void *, int> n_hot;
            static double share[4][3] = {};
            static int    n_share = 0;
            auto & c = cur[a.up_tensor];
            c.resize(a.n_expert);
            for (int e = 0; e < a.n_expert; ++e) { c[e] += st.begin[e + 1] - st.begin[e]; }
            int h = 0;
            for (int e = 0; st.hot_active && e < a.n_expert; ++e) { h += st.hot_slot[e] >= 0; }
            n_hot[a.up_tensor] = h;
            if (r.n + 1 == 280) {
                const int sizes[3] = { 75, 120, 200 };
                for (auto & [k, v] : cur) {
                    int64_t tot = 0;
                    for (int64_t x : v) { tot += x; }
                    for (int s = 0; s < 3; ++s) {
                        auto top = [&](const std::vector<int64_t> & by) {
                            std::vector<int> ix(by.size());
                            for (size_t i = 0; i < ix.size(); ++i) { ix[i] = (int) i; }
                            std::sort(ix.begin(), ix.end(), [&](int x, int y) { return by[x] > by[y]; });
                            int64_t sum = 0;
                            for (int i = 0; i < sizes[s]; ++i) { sum += v[ix[i]]; }
                            return (double) sum/tot;
                        };
                        share[0][s] += top(v);
                        if (old.count(k)) { share[1][s] += top(old[k]); }
                    }
                    n_share++;
                }
                fprintf(stderr, "z6 quote: migliori 75/120/200 di queste letture %.3f %.3f %.3f; scelti dalle letture prima %.3f %.3f %.3f; livelli %d\n",
                    share[0][0]/n_share, share[0][1]/n_share, share[0][2]/n_share, share[1][0]/n_share, share[1][1]/n_share, share[1][2]/n_share, n_share);
                memset(share, 0, sizeof(share)); n_share = 0;
                old.swap(cur); cur.clear();
            }
        }
        if (++r.n == 280) {
            fprintf(stderr, "z6 lettura: lista e lancio %.2f, quantizzazione e CPU %.2f, attesa scheda %.2f, attesa thread %.2f, somma %.2f, fra un livello e l'altro %.2f ms; coppie %.0f, calde %.0f\n",
                r.sum[0]/r.n, r.sum[1]/r.n, r.sum[2]/r.n, r.sum[3]/r.n, r.sum[4]/r.n, r.sum[5]/r.n, (double) r.pairs/r.n, (double) r.hot/r.n);
            r = {};
        }
    }
    if (ith == 0 && compute_lock.owns_lock()) {
        compute_lock.unlock();
    }
}

void llama_z6_moe_cpu_rows_reserve(llama_z6_moe_cpu & st, int n_ff, int n_rows) {
    st.hq.get((size_t) n_rows*n_ff);
    st.hs.get((size_t) n_rows*n_ff/QK);
    st.hd.get((size_t) n_rows*n_ff/QK);
    st.hm.get((size_t) n_rows*n_ff/QK);
}

// a thread keeps to its node: the first one, which also queues the graphs, to any CPU of the node, the others to a CPU each
// the first CPU of each node stays free for the threads of the device backend, if there are enough
static void thread_stay(const llama_z6_moe_cpu & st, int ith, int node, int i, int n) {
#ifdef __linux__
    static thread_local int now = -1;
    const auto & cpus = st.cpus[node];
    const int    cpu  = ith == 0 ? 1 << 20 : cpus[(n < (int) cpus.size() ? i + 1 : i) % cpus.size()];
    if (now != cpu) {
        now = cpu;
        cpu_set_t set;
        CPU_ZERO(&set);
        if (ith == 0) {
            for (int c : cpus) {
                CPU_SET(c, &set);
            }
        } else {
            CPU_SET(cpu, &set);
        }
        sched_setaffinity(0, sizeof(set), &set);
    }
#else
    GGML_UNUSED(st); GGML_UNUSED(ith); GGML_UNUSED(node); GGML_UNUSED(i); GGML_UNUSED(n);
#endif
}

void llama_z6_moe_cpu_rows(llama_z6_moe_cpu & st, const llama_z6_moe_cpu_rows_args & a, int ith, int nth) {
    const int nb_in = a.n_embd/QK;
    const int nb_ff = a.n_ff/QK;
    const int n_ids = a.n_used*a.n_tokens;

    static thread_local buffer<scratch> sc;
    static thread_local buffer<int8_t>  q;
    static thread_local buffer<int32_t> s;
    static thread_local buffer<float>   d;
    static thread_local buffer<int32_t> packed;
    static thread_local std::vector<int32_t> experts; // the experts to compute, each once
    static thread_local std::vector<int32_t> begin;   // first entry of each one in list
    static thread_local std::vector<int32_t> list;    // indices in ids
    static thread_local std::vector<std::pair<int32_t, int32_t>> todo; // expert (index in experts), block of rows
    sc.get(1);
    q.get((size_t) a.n_tokens*a.n_embd);
    s.get((size_t) a.n_tokens*nb_in);
    d.get((size_t) a.n_tokens*nb_in);
    packed.get((size_t) PACK*a.n_tokens*std::max(nb_in, nb_ff));

    // each thread makes the same list and quantizes the input: for a few tokens it takes less than a barrier
    experts.clear();
    begin.clear();
    list.clear();
    for (int i = 0; i < n_ids; ++i) {
        const int32_t e = a.ids[i];
        if (e < 0 || std::find(experts.begin(), experts.end(), e) != experts.end()) {
            continue;
        }
        GGML_ASSERT(e < a.n_expert);
        experts.push_back(e);
        begin.push_back((int32_t) list.size());
        for (int j = i; j < n_ids; ++j) {
            if (a.ids[j] == e) {
                list.push_back(j);
            }
        }
    }
    begin.push_back((int32_t) list.size());
    const int ne = (int) experts.size();
    if (ne == 0) {
        return;
    }
    for (int it = 0; it < a.n_tokens; ++it) {
        quantize_row(a.x + (size_t) it*a.n_embd, a.n_embd, { q.p + (size_t) it*a.n_embd, s.p + (size_t) it*nb_in, d.p + (size_t) it*nb_in });
    }

    acts    act[MAX_TASK];
    float * y  [MAX_TASK];
    alignas(64) float h[MAX_TASK][QK];
    GGML_ASSERT(a.n_tokens <= MAX_TASK);

    // the threads of a node take the rows that are on it, if the experts are split between the nodes
    const llama_z6_moe_cpu_map * map = nullptr;
    const int n_nodes = (int) st.cpus.size();
    int node = 0, i_node = ith, n_node = nth;
    if (n_nodes > 1 && nth >= n_nodes) {
        const auto it = st.maps.find(a.up);
        map = it != st.maps.end() ? it->second.get() : nullptr;
        if (map != nullptr) {
            node = (int) ((int64_t) ith*n_nodes/nth);
            // the first thread of a node is the first ith with ith*n_nodes/nth == node
            const int first = (int) (((int64_t) node*nth + n_nodes - 1)/n_nodes);
            const int last  = (int) (((int64_t) (node + 1)*nth + n_nodes - 1)/n_nodes);
            i_node = ith - first;
            n_node = last - first;
            if (!llama_z6_crew_on()) {
                thread_stay(st, ith, node, i_node, n_node);
            }
        }
    }
    // todo = the part of this thread of n blocks of each expert, in the order of the memory
    auto split = [&](int n, const std::vector<llama_z6_moe_cpu_map::runs> * runs) {
        todo.clear();
        if (map == nullptr) {
            const int64_t all = (int64_t) ne*n;
            for (int64_t i = all*ith/nth; i < all*(ith + 1)/nth; ++i) {
                todo.emplace_back((int32_t) (i/n), (int32_t) (i%n));
            }
            return;
        }
        int64_t all = 0;
        for (int e = 0; e < ne; ++e) {
            const auto & r = (*runs)[(size_t) experts[e]*n_nodes + node];
            all += (r.end[0] - r.begin[0]) + (r.end[1] - r.begin[1]);
        }
        const int64_t i0 = all*i_node/n_node;
        const int64_t i1 = all*(i_node + 1)/n_node;
        int64_t i = 0;
        for (int e = 0; e < ne && i < i1; ++e) {
            const auto & r = (*runs)[(size_t) experts[e]*n_nodes + node];
            for (int k = 0; k < 2; ++k) {
                const int64_t len = r.end[k] - r.begin[k];
                for (int64_t j = std::max<int64_t>(i0 - i, 0); j < std::min<int64_t>(i1 - i, len); ++j) {
                    todo.emplace_back(e, (int32_t) (r.begin[k] + j));
                }
                i += len;
            }
        }
    };
    auto hidden = [&](int i) {
        return acts{ st.hq.p + (size_t) i*a.n_ff, st.hs.p + (size_t) i*nb_ff, st.hd.p + (size_t) i*nb_ff };
    };

    // up: each thread takes the same number of blocks of 32 rows, next to each other in memory
    {
        split(nb_ff, map != nullptr ? &map->up : nullptr);
        auto weights = [&](size_t i) {
            return a.up + (size_t) experts[todo[i].first]*a.nb_up + (size_t) todo[i].second*QK*nb_in*BS;
        };
        int last = -1;
        for (size_t i = 0; i < todo.size(); ++i) {
            const int e  = todo[i].first;
            const int b  = todo[i].second;
            const int nt = begin[e + 1] - begin[e];
            if (e != last) {
                last = e;
                for (int t = 0; t < nt; ++t) {
                    const int it = list[begin[e] + t]/a.n_used;
                    act[t] = { q.p + (size_t) it*a.n_embd, s.p + (size_t) it*nb_in, d.p + (size_t) it*nb_in };
                }
                pack_all(act, nt, nb_in, packed.p);
            }
            for (int t = 0; t < nt; ++t) {
                y[t] = h[t];
            }
            const uint8_t * next = i + 1 < todo.size() ? weights(i + 1) : nullptr;
            if (a.by_lanes) {
                rows_lanes(weights(i), nb_in, packed.p, y, nt, *sc.p, next);
            } else if (nt <= NT) {
                rows_few<NG>(weights(i), a.n_embd, packed.p, y, nt, *sc.p, next);
            } else {
                rows<NG>(weights(i), 0, a.n_embd, packed.p, y, nt, *sc.p, next);
            }
            for (int t = 0; t < nt; ++t) {
                const int  j   = list[begin[e] + t];
                const acts hid = hidden(j);
                quantize_relu2(h[t], st.clamp, hid, b);
                if (a.by_neuron) {
                    st.hm.p[(size_t) j*nb_ff + b] = nonzero(hid, b);
                }
            }
        }
    }
    barrier(st, nth);

    // down by neuron: the cache lines of the neurons that are not zero
    if (a.by_neuron) {
        static thread_local std::vector<int32_t>      cost; // of each row of list: cache lines of a third of a part
        static thread_local std::vector<sparse_block> blocks;
        const bool by_node = map != nullptr && !map->part.empty();
        const int  n_parts = by_node ? 1 : a.n_embd/SR; // of an expert, for these threads
        const int  i_th    = by_node ? i_node : ith;
        const int  n_th    = by_node ? n_node : nth;
        int64_t all = 0;
        cost.resize(list.size());
        for (size_t i = 0; i < list.size(); ++i) {
            const uint32_t * m = st.hm.p + (size_t) list[i]*nb_ff;
            int n = 1;
            for (int b = 0; b < nb_ff; ++b) {
                n += __builtin_popcount(m[b]) + 2*(m[b] != 0);
            }
            cost[i] = n;
            all += (int64_t) n*SP*n_parts;
        }
        // this thread takes the lines whose middle is in its share of the cost
        const int64_t c0 = 2*(all*i_th/n_th);
        const int64_t c1 = 2*(all*(i_th + 1)/n_th);
        int64_t c = 0;
        blocks.clear();
        for (int e = 0; e < ne && 2*c < c1; ++e) {
            for (int k = 0; k < n_parts; ++k) {
                const int       p = by_node ? map->part[(size_t) experts[e]*n_nodes + node] : k;
                const uint8_t * w = a.down + (size_t) experts[e]*a.nb_down + (size_t) p*nb_ff*SU;
                for (int i = begin[e]; i < begin[e + 1]; ++i) {
                    int l0 = SP;
                    int l1 = 0;
                    for (int l = 0; l < SP; ++l, c += cost[i]) {
                        if (2*c + cost[i] >= c0 && 2*c + cost[i] < c1) {
                            l0 = std::min(l0, l);
                            l1 = l + 1;
                        }
                    }
                    if (l0 >= l1) {
                        continue;
                    }
                    const acts       hid = hidden(list[i]);
                    const uint32_t * m   = st.hm.p + (size_t) list[i]*nb_ff;
                    float          * yp  = a.y + (size_t) list[i]*a.n_embd + p*SR;
                    memset(yp + l0*SL, 0, (l1 - l0)*SL*sizeof(float));
                    for (int b = 0; b < nb_ff; ++b) {
                        if (m[b] != 0) {
                            blocks.push_back({ w + (size_t) b*SU, hid.q + b*QK, yp, m[b], hid.s[b], hid.d[b], (int16_t) l0, (int16_t) (l1 - l0) });
                        }
                    }
                }
            }
        }
        sparse_run(blocks.data(), blocks.size());
        return;
    }

    // down: 16 rows at a time
    {
        split(a.n_embd/NR, map != nullptr ? &map->down : nullptr);
        auto weights = [&](size_t i) {
            return a.down + (size_t) experts[todo[i].first]*a.nb_down + (size_t) todo[i].second*NR*nb_ff*BS;
        };
        int last = -1;
        for (size_t i = 0; i < todo.size(); ++i) {
            const int e  = todo[i].first;
            const int r  = todo[i].second;
            const int nt = begin[e + 1] - begin[e];
            if (e != last) {
                last = e;
                for (int t = 0; t < nt; ++t) {
                    act[t] = hidden(list[begin[e] + t]);
                }
                pack_all(act, nt, nb_ff, packed.p);
            }
            for (int t = 0; t < nt; ++t) {
                y[t] = a.y + (size_t) list[begin[e] + t]*a.n_embd + r*NR;
            }
            const uint8_t * next = i + 1 < todo.size() ? weights(i + 1) : nullptr;
            if (nt <= NT) {
                rows_few<1>(weights(i), a.n_ff, packed.p, y, nt, *sc.p, next);
            } else {
                rows<1>(weights(i), 0, a.n_ff, packed.p, y, nt, *sc.p, next);
            }
        }
    }
    // the caller waits for all the threads
}

// the pieces of a range: its thread takes the first one, the others some of the last ones. The halves begin at RANGE_0, so that the takes that find
// no pieces do not go below zero
constexpr uint64_t RANGE_0 = 1u << 20;

static inline int range_size(uint64_t w) {
    return (int) (int64_t) ((w >> 32) - (w & 0xffffffffu));
}

static inline int range_first(std::atomic<uint64_t> & w) {
    const uint64_t old = w.fetch_add(1, std::memory_order_relaxed);
    return range_size(old) > 0 ? (int) ((old & 0xffffffffu) - RANGE_0) : -1;
}

static inline std::pair<int, int> range_last(std::atomic<uint64_t> & w, int n) {
    const uint64_t old  = w.fetch_sub((uint64_t) n << 32, std::memory_order_relaxed);
    const int      size = range_size(old);
    const int      end  = (int) ((old >> 32) - RANGE_0);
    return { end - std::max(0, std::min(size, n)), end };
}

bool llama_z6_moe_cpu_rows_begin(llama_z6_moe_cpu & st, const llama_z6_moe_cpu_rows_args & a, int nth) {
    static const bool on = [] {
        const char * env = getenv("LLAMA_Z6_ESPERTI_A_PEZZI");
        return env != nullptr && strcmp(env, "1") == 0;
    }();
    const int n_nodes = (int) st.cpus.size();
    if (!on || !a.by_neuron || n_nodes < 2 || nth < n_nodes) {
        return false;
    }
    auto & qu = st.queue;
    const auto it = st.maps.find(a.up);
    qu.map = it != st.maps.end() ? it->second.get() : nullptr;
    if (qu.map == nullptr || qu.map->part.empty() || qu.map->up_blocks == 0) {
        return false;
    }

    const int n_ids = a.n_used*a.n_tokens;
    qu.experts.clear();
    qu.begin.clear();
    qu.list.clear();
    qu.owner.clear();
    for (int i = 0; i < n_ids; ++i) {
        const int32_t e = a.ids[i];
        if (e < 0 || std::find(qu.experts.begin(), qu.experts.end(), e) != qu.experts.end()) {
            continue;
        }
        GGML_ASSERT(e < a.n_expert);
        qu.begin.push_back((int32_t) qu.list.size());
        for (int j = i; j < n_ids; ++j) {
            if (a.ids[j] == e) {
                qu.list.push_back(j);
                qu.owner.push_back((int32_t) qu.experts.size());
            }
        }
        qu.experts.push_back(e);
    }
    qu.begin.push_back((int32_t) qu.list.size());

    const size_t ne = qu.experts.size();
    if (qu.n_ranges < (size_t) nth) {
        qu.n_ranges = nth;
        qu.ranges.reset(new llama_z6_moe_cpu_queue::range[nth]);
        qu.lines.reset(new llama_z6_moe_cpu_queue::counter[n_nodes]);
    }
    if (qu.n_left < ne) {
        qu.n_left = std::max<size_t>(ne, 64);
        qu.left.reset(new llama_z6_moe_cpu_queue::counter[qu.n_left]);
    }
    for (size_t e = 0; e < ne; ++e) {
        qu.left[e].n.store(a.n_ff/QK, std::memory_order_relaxed);
    }
    const int64_t all = (int64_t) ne*qu.map->up_blocks;
    for (int node = 0; node < n_nodes; ++node) {
        qu.lines[node].n.store(0, std::memory_order_relaxed);
        const int first = (int) (((int64_t) node*nth + n_nodes - 1)/n_nodes);
        const int last  = (int) (((int64_t) (node + 1)*nth + n_nodes - 1)/n_nodes);
        for (int i = 0; i < last - first; ++i) {
            qu.ranges[first + i].w.store((RANGE_0 + all*i/(last - first)) | (RANGE_0 + all*(i + 1)/(last - first)) << 32, std::memory_order_relaxed);
        }
    }
    return true;
}

void llama_z6_moe_cpu_rows_queue(llama_z6_moe_cpu & st, const llama_z6_moe_cpu_rows_args & a, int ith, int nth) {
    const int nb_in   = a.n_embd/QK;
    const int nb_ff   = a.n_ff/QK;
    const int n_nodes = (int) st.cpus.size();
    auto    & qu      = st.queue;
    const int ne      = (int) qu.experts.size();
    if (ne == 0) {
        return;
    }

    static thread_local buffer<scratch> sc;
    static thread_local buffer<int8_t>  q;
    static thread_local buffer<int32_t> s;
    static thread_local buffer<float>   d;
    static thread_local buffer<int32_t> packed;
    static thread_local std::vector<sparse_block> blocks;
    sc.get(1);
    q.get((size_t) a.n_tokens*a.n_embd);
    s.get((size_t) a.n_tokens*nb_in);
    d.get((size_t) a.n_tokens*nb_in);
    packed.get((size_t) PACK*a.n_tokens*nb_in);
    GGML_ASSERT(a.n_tokens <= MAX_TASK);
    for (int it = 0; it < a.n_tokens; ++it) {
        quantize_row(a.x + (size_t) it*a.n_embd, a.n_embd, { q.p + (size_t) it*a.n_embd, s.p + (size_t) it*nb_in, d.p + (size_t) it*nb_in });
    }

    const int node  = (int) ((int64_t) ith*n_nodes/nth);
    const int first = (int) (((int64_t) node*nth + n_nodes - 1)/n_nodes);
    const int last  = (int) (((int64_t) (node + 1)*nth + n_nodes - 1)/n_nodes);

    auto hidden = [&](int i) {
        return acts{ st.hq.p + (size_t) i*a.n_ff, st.hs.p + (size_t) i*nb_ff, st.hd.p + (size_t) i*nb_ff };
    };

    // up: block i of the node is one of the nb of expert i/nb
    const int nb = qu.map->up_blocks;
    auto row_block = [&](int i) {
        return qu.map->up[(size_t) qu.experts[i/nb]*n_nodes + node].begin[0] + i%nb;
    };
    auto weights = [&](int i) {
        return a.up + (size_t) qu.experts[i/nb]*a.nb_up + (size_t) row_block(i)*QK*nb_in*BS;
    };
    int now  = -1; // the expert whose input is packed
    int done = 0;  // blocks of it computed here that the other threads do not know yet
    auto tell = [&] {
        if (done > 0) {
            qu.left[now].n.fetch_sub(done, std::memory_order_release);
            done = 0;
        }
    };
    auto up = [&](int i, bool more) {
        acts    act[MAX_TASK];
        float * y  [MAX_TASK];
        alignas(64) float h[MAX_TASK][QK];
        const int e  = i/nb;
        const int t0 = qu.begin[e];
        const int nt = qu.begin[e + 1] - t0;
        if (e != now) {
            tell();
            now = e;
            for (int t = 0; t < nt; ++t) {
                const int it = qu.list[t0 + t]/a.n_used;
                act[t] = { q.p + (size_t) it*a.n_embd, s.p + (size_t) it*nb_in, d.p + (size_t) it*nb_in };
            }
            pack_all(act, nt, nb_in, packed.p);
        }
        for (int t = 0; t < nt; ++t) {
            y[t] = h[t];
        }
        const uint8_t * next = more ? weights(i + 1) : nullptr;
        if (a.by_lanes) {
            rows_lanes(weights(i), nb_in, packed.p, y, nt, *sc.p, next);
        } else if (nt <= NT) {
            rows_few<NG>(weights(i), a.n_embd, packed.p, y, nt, *sc.p, next);
        } else {
            rows<NG>(weights(i), 0, a.n_embd, packed.p, y, nt, *sc.p, next);
        }
        const int b = row_block(i);
        for (int t = 0; t < nt; ++t) {
            const int  j   = qu.list[t0 + t];
            const acts hid = hidden(j);
            quantize_relu2(h[t], st.clamp, hid, b);
            st.hm.p[(size_t) j*nb_ff + b] = nonzero(hid, b);
        }
        done++;
    };
    for (auto & w = qu.ranges[ith].w;;) {
        const int i = range_first(w);
        if (i < 0) {
            break;
        }
        const bool more = range_size(w.load(std::memory_order_relaxed)) > 0;
        up(i, more);
        if (!more || (i + 1)%nb == 0) {
            tell();
        }
    }
    tell(); // another thread may have taken the blocks that were left
    // then some of the blocks of the thread of the node that has the most
    for (;;) {
        int best = -1;
        int n    = 0;
        for (int i = first; i < last; ++i) {
            const int size = range_size(qu.ranges[i].w.load(std::memory_order_relaxed));
            if (size > n) {
                n    = size;
                best = i;
            }
        }
        if (best < 0) {
            break;
        }
        const auto got = range_last(qu.ranges[best].w, std::min((n + 3)/4, 4));
        for (int i = got.first; i < got.second; ++i) {
            up(i, i + 1 < got.second);
        }
        tell();
    }

    // down: the lines of a row, one at a time when there are not enough rows left for all the threads
    const int n_lines = (int) qu.list.size()*SP;
    const int n_whole = (int) std::max<int64_t>(0, (int64_t) qu.list.size() - (last - first))*SP;
    auto take = [&]() {
        auto & next = qu.lines[node].n;
        int i = next.load(std::memory_order_relaxed);
        int n;
        do {
            if (i >= n_lines) {
                return false;
            }
            n = i < n_whole ? SP : 1;
        } while (!next.compare_exchange_weak(i, i + n, std::memory_order_relaxed));
        const int j  = qu.list [i/SP];
        const int e  = qu.owner[i/SP];
        const int l0 = i%SP;
        const acts       hid = hidden(j);
        const uint32_t * m   = st.hm.p + (size_t) j*nb_ff;
        const int        p   = qu.map->part[(size_t) qu.experts[e]*n_nodes + node];
        const uint8_t  * w   = a.down + (size_t) qu.experts[e]*a.nb_down + (size_t) p*nb_ff*SU;
        float          * y   = a.y + (size_t) j*a.n_embd + p*SR;
        memset(y + l0*SL, 0, n*SL*sizeof(float));
        // the neurons are in the caches of the threads that computed them
        while (qu.left[e].n.load(std::memory_order_acquire) > 0) {
            _mm_pause();
        }
        for (int b = 0; b < nb_ff; b += 16) {
            _mm_prefetch((const char *) (m + b),     _MM_HINT_T0);
            _mm_prefetch((const char *) (hid.s + b), _MM_HINT_T0);
            _mm_prefetch((const char *) (hid.d + b), _MM_HINT_T0);
        }
        for (int b = 0; b < nb_ff; ++b) {
            if (m[b] != 0) {
                _mm_prefetch((const char *) (hid.q + b*QK), _MM_HINT_T0);
                blocks.push_back({ w + (size_t) b*SU, hid.q + b*QK, y, m[b], hid.s[b], hid.d[b], (int16_t) l0, (int16_t) n });
            }
        }
        return true;
    };
    blocks.clear();
    size_t f   = 0;
    int    out = 0; // cache lines asked and not used yet
    for (size_t i = 0;; ++i) {
        while (out < AHEAD || f <= i) {
            if (f == blocks.size()) {
                if (!take()) {
                    break;
                }
                continue;
            }
            out += sparse_prefetch(blocks[f++]);
        }
        if (i == blocks.size()) {
            break;
        }
        const sparse_block t = blocks[i];
        switch (t.n_lines) {
            case 1:  sparse_rows<1>(t); break;
            case 2:  sparse_rows<2>(t); break;
            default: sparse_rows<3>(t); break;
        }
        out -= t.n_lines*(2 + __builtin_popcount(t.mask));
    }
}

#pragma GCC pop_options

#else

void llama_z6_moe_cpu_rows_reserve(llama_z6_moe_cpu &, int, int) {
}

void llama_z6_moe_cpu_rows(llama_z6_moe_cpu &, const llama_z6_moe_cpu_rows_args &, int, int) {
    GGML_ABORT("not supported");
}

bool llama_z6_moe_cpu_rows_begin(llama_z6_moe_cpu &, const llama_z6_moe_cpu_rows_args &, int) {
    return false;
}

void llama_z6_moe_cpu_rows_queue(llama_z6_moe_cpu &, const llama_z6_moe_cpu_rows_args &, int, int) {
    GGML_ABORT("not supported");
}

void llama_z6_moe_cpu_compute(llama_z6_moe_cpu &, const llama_z6_moe_cpu_args &, int, int) {
    GGML_ABORT("not supported");
}

#endif

// threads of a variable, 0 if the CPU does not have the instructions
static int threads_env(const char * name) {
    const char * env = getenv(name);
    const int    n   = env != nullptr ? atoi(env) : 0;
#ifdef LLAMA_Z6_MOE_CPU
    if (n > 0 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") &&
            __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni")) {
        return n;
    }
#endif
    GGML_UNUSED(n);
    return 0;
}

#ifdef __linux__
// the CPUs of this process on each node with memory and CPUs, empty with one node
static std::vector<std::vector<int>> node_cpus() {
    std::vector<std::vector<int>> res;
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) != 0) {
        return {};
    }
    for (int node = 0; node < 64; ++node) {
        char path[96];
        snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", node);
        FILE * f = fopen(path, "r");
        if (f == nullptr) {
            break;
        }
        std::vector<int> cpus;
        int  a, b;
        char c;
        while (fscanf(f, "%d", &a) == 1) {
            b = a;
            if (fscanf(f, "%c", &c) == 1 && c == '-') {
                if (fscanf(f, "%d%c", &b, &c) < 1) {
                    break;
                }
            }
            for (int i = a; i <= b && i < CPU_SETSIZE; ++i) {
                if (CPU_ISSET(i, &set)) {
                    cpus.push_back(i);
                }
            }
        }
        fclose(f);
        if (cpus.empty()) {
            return {};
        }
        res.push_back(std::move(cpus));
    }
    return res.size() > 1 ? res : std::vector<std::vector<int>>{};
}

// the runs of blocks of rows on each node, from the page in the middle of each block; false if a node has more than two runs of an expert
static bool node_runs(const uint8_t * w, size_t nb, int n_expert, int n_blocks, size_t block, int n_nodes, std::vector<llama_z6_moe_cpu_map::runs> & res) {
    const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
    res.assign((size_t) n_expert*n_nodes, {});
    std::vector<void *> pages(n_blocks);
    std::vector<int>    status(n_blocks);
    for (int e = 0; e < n_expert; ++e) {
        for (int b = 0; b < n_blocks; ++b) {
            pages[b] = (void *) (((uintptr_t) (w + e*nb + b*block + block/2))/page*page);
        }
        if (syscall(SYS_move_pages, 0, (unsigned long) n_blocks, pages.data(), nullptr, status.data(), 0) != 0) {
            return false;
        }
        std::vector<int> used(n_nodes, 0);
        for (int b = 0; b < n_blocks; ) {
            int end = b + 1;
            while (end < n_blocks && status[end] == status[b]) {
                end++;
            }
            const int node = status[b];
            if (node < 0 || node >= n_nodes || used[node] == 2) {
                return false;
            }
            auto & r = res[(size_t) e*n_nodes + node];
            r.begin[used[node]] = (int16_t) b;
            r.end  [used[node]] = (int16_t) end;
            used[node]++;
            b = end;
        }
    }
    return true;
}
#endif

bool llama_z6_moe_cpu_rows_nodes(llama_z6_moe_cpu & st, const uint8_t * up, size_t nb_up, const uint8_t * down, size_t nb_down, int n_embd, int n_ff, int n_expert) {
#ifdef __linux__
    static const std::vector<std::vector<int>> cpus = node_cpus();
    const auto it = st.maps.find(up);
    if (it != st.maps.end()) {
        return it->second != nullptr;
    }
    auto & map = st.maps[up];
    if (cpus.empty()) {
        return false;
    }
    auto res = std::make_unique<llama_z6_moe_cpu_map>();
    if (node_runs(up,   nb_up,   n_expert, n_ff/32,   nb_up/(n_ff/32),     (int) cpus.size(), res->up) &&
        node_runs(down, nb_down, n_expert, n_embd/16, nb_down/(n_embd/16), (int) cpus.size(), res->down)) {
        const int n = n_ff/32/(int) cpus.size();
        res->up_blocks = n;
        for (const auto & r : res->up) {
            if (r.end[0] - r.begin[0] != n || r.end[1] != r.begin[1]) {
                res->up_blocks = 0;
            }
        }
        map = std::move(res);
        st.cpus = cpus;
        node_maps().add(up, map.get(), (int) cpus.size());
    }
    return map != nullptr;
#else
    GGML_UNUSED(st); GGML_UNUSED(up); GGML_UNUSED(nb_up); GGML_UNUSED(down); GGML_UNUSED(nb_down); GGML_UNUSED(n_embd); GGML_UNUSED(n_ff); GGML_UNUSED(n_expert);
    return false;
#endif
}

#ifdef __linux__
// the threads of the crew, see llama_z6_crew_on
struct z6_crew {
    std::vector<std::thread> threads;
    std::vector<int>         free_cpus; // of the other threads

    void (*fn)(void * arg, int ith, int nth) = nullptr;
    void * arg = nullptr;

    alignas(64) std::atomic<uint64_t> epoch{0};
    alignas(64) std::atomic<int>      n_left{0};
    alignas(64) std::atomic<int>      n_sleep{0};
    std::atomic<bool>       stop{false};
    std::mutex              mutex; // of the sleep
    std::condition_variable cv;
    std::mutex              mutex_run;

    static void keep_to(const std::vector<int> & cpus) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int c : cpus) {
            CPU_SET(c, &set);
        }
        sched_setaffinity(0, sizeof(set), &set);
    }

    explicit z6_crew(int n) {
        // one CPU for each core, by node: half of the threads on each node, as in llama_z6_moe_cpu_rows
        std::vector<std::vector<int>> nodes = node_cpus();
        if (nodes.empty()) {
            nodes.emplace_back();
            for (int c = 0; c < (int) std::thread::hardware_concurrency(); ++c) {
                nodes[0].push_back(c);
            }
        }
        std::vector<std::vector<int>> cores(nodes.size());
        std::map<int, std::vector<int>> siblings;
        for (size_t i = 0; i < nodes.size(); ++i) {
            for (int c : nodes[i]) {
                char path[96];
                snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
                int first = c;
                std::vector<int> all;
                if (FILE * f = fopen(path, "r")) {
                    int  x;
                    char sep;
                    while (fscanf(f, "%d", &x) == 1) {
                        all.push_back(x);
                        if (fscanf(f, "%c", &sep) != 1) {
                            break;
                        }
                    }
                    fclose(f);
                    first = all.empty() ? c : *std::min_element(all.begin(), all.end());
                }
                if (first == c) {
                    cores[i].push_back(c);
                    siblings[c] = all;
                }
            }
        }
        const int n_nodes = (int) cores.size();
        for (int ith = 0; ith < n; ++ith) {
            const int node  = (int) ((int64_t) ith*n_nodes/n);
            const int first = (int) (((int64_t) node*n + n_nodes - 1)/n_nodes);
            const int last  = (int) (((int64_t) (node + 1)*n + n_nodes - 1)/n_nodes);
            const auto & c  = cores[node];
            const int    k  = last - first < (int) c.size() ? ith - first + 1 : ith - first;
            const int    cpu = c.empty() ? -1 : c[k % c.size()];
            threads.emplace_back([this, ith, n, cpu] { work(ith, n, cpu); });
        }
        for (const auto & c : cores) {
            if (!c.empty()) {
                const auto & s = siblings[c[0]];
                free_cpus.insert(free_cpus.end(), s.begin(), s.end());
            }
        }
    }

    ~z6_crew() {
        stop = true;
        {
            std::lock_guard<std::mutex> lock(mutex);
            epoch.fetch_add(1);
        }
        cv.notify_all();
        for (auto & t : threads) {
            t.join();
        }
    }

    void work(int ith, int nth, int cpu) {
        if (cpu >= 0) {
            keep_to({ cpu });
        }
        uint64_t last = 0;
        for (;;) {
            const auto t0 = std::chrono::steady_clock::now();
            uint64_t now;
            for (int i = 1; (now = epoch.load()) == last; ++i) {
                __builtin_ia32_pause();
                if (i % 4096 == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(50)) {
                    std::unique_lock<std::mutex> lock(mutex);
                    n_sleep.fetch_add(1);
                    cv.wait(lock, [&] { return epoch.load() != last; });
                    n_sleep.fetch_sub(1);
                }
            }
            last = now;
            if (stop) {
                return;
            }
            fn(arg, ith, nth);
            n_left.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    void run(void (*f)(void *, int, int), void * a) {
        std::lock_guard<std::mutex> lock_run(mutex_run);
        fn  = f;
        arg = a;
        n_left.store((int) threads.size());
        epoch.fetch_add(1);
        if (n_sleep.load() > 0) {
            std::lock_guard<std::mutex> lock(mutex);
            cv.notify_all();
        }
        while (n_left.load(std::memory_order_acquire) > 0) {
            __builtin_ia32_pause();
        }
    }
};

static z6_crew & crew() {
    static z6_crew res(llama_z6_moe_cpu_rows_threads());
    return res;
}
#endif

bool llama_z6_crew_on() {
#ifdef __linux__
    static const bool on = [] {
        const char * env = getenv("LLAMA_Z6_SQUADRA");
        const bool   res = env != nullptr && strcmp(env, "1") == 0 && llama_z6_moe_cpu_rows_threads() > 0;
        if (res) {
            LLAMA_LOG_INFO("Z6: LLAMA_Z6_SQUADRA=1: %d threads for the experts on the CPU\n", llama_z6_moe_cpu_rows_threads());
        }
        return res;
    }();
    return on;
#else
    return false;
#endif
}

// GGML_Z6_HOST_TEMPI=1: when the calls of each layer come, without a profiler: the time since the call before (period), since its answer (device) and until
// this answer (cpu), printed when the process ends. From the launch of the draft (LLAMA_Z6_TAPPE=1) to the first call too
static std::atomic<int64_t> z6_draft_launch_ns{0};

void llama_z6_call_time(int il, bool answered) {
    using clock = std::chrono::steady_clock;
    struct layers {
        const bool on = getenv("GGML_Z6_HOST_TEMPI") != nullptr && strcmp(getenv("GGML_Z6_HOST_TEMPI"), "1") == 0;
        clock::time_point call, end;
        int prev = -1;
        std::map<std::pair<int, int>, std::vector<float>> all[3]; // (layer before, layer)
        std::vector<float> draft;
        static float median(std::vector<float> & v) {
            std::sort(v.begin(), v.end());
            return v.empty() ? 0.0f : v[v.size()/2];
        }
        ~layers() {
            for (auto & [key, v] : all[0]) {
                if (v.size() >= 50) {
                    fprintf(stderr, "Z6 livelli %2d -> %2d: %5zu volte, mediane: periodo %8.1f us, scheda %8.1f, cpu %6.1f\n", key.first, key.second, v.size(), median(v), median(all[1][key]), median(all[2][key]));
                }
            }
            if (!draft.empty()) {
                fprintf(stderr, "Z6 livelli bozza lanciata -> prima chiamata: %5zu volte, mediana %8.1f us\n", draft.size(), median(draft));
            }
        }
    };
    static layers st;
    if (!st.on) {
        return;
    }
    const auto now = clock::now();
    static float cpu = 0; // of the call before
    if (answered) {
        cpu    = std::chrono::duration<float, std::micro>(now - st.call).count();
        st.end = now;
        st.all[2][{ st.prev, il }].push_back(cpu);
        st.prev = il;
        return;
    }
    if (st.prev >= 0) {
        st.all[0][{ st.prev, il }].push_back(std::chrono::duration<float, std::micro>(now - st.call).count());
        st.all[1][{ st.prev, il }].push_back(std::chrono::duration<float, std::micro>(now - st.end).count());
    }
    if (const int64_t t = z6_draft_launch_ns.exchange(0); t != 0) {
        st.draft.push_back(1e-3f*(std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count() - t));
    }
    st.call = now;
}

void llama_z6_stage(const char * name) {
    struct stages {
        const bool on = getenv("LLAMA_Z6_TAPPE") != nullptr && strcmp(getenv("LLAMA_Z6_TAPPE"), "1") == 0;
        const char * last = nullptr;
        std::chrono::steady_clock::time_point t;
        std::map<std::pair<const char *, const char *>, std::vector<float>> all;
        ~stages() {
            std::vector<std::pair<double, std::pair<const char *, const char *>>> order;
            size_t n = 1;
            for (auto & [key, v] : all) {
                double sum = 0;
                for (float x : v) {
                    sum += x;
                }
                order.emplace_back(-sum, key);
                if (strcmp(key.first, "scelta") == 0) {
                    n = std::max(n, v.size());
                }
            }
            std::sort(order.begin(), order.end());
            for (const auto & [sum, key] : order) {
                auto & v = all[key];
                std::sort(v.begin(), v.end());
                fprintf(stderr, "Z6 tappe %-34s -> %-34s %7zu volte, media %8.1f us, mediana %8.1f, p90 %8.1f, a scelta %8.1f\n", key.first, key.second, v.size(), -sum/v.size(), v[v.size()/2],
                    v[v.size()*9/10], -sum/n);
            }
        }
    };
    static stages st;
    if (!st.on) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    if (st.last != nullptr) {
        st.all[{ st.last, name }].push_back(std::chrono::duration<float, std::micro>(now - st.t).count());
    }
    st.last = name;
    st.t    = std::chrono::steady_clock::now();
    if (strcmp(name, "b lanciato") == 0) {
        z6_draft_launch_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(st.t.time_since_epoch()).count();
    }
}

bool llama_z6_crew_run(void (*fn)(void * arg, int ith, int nth), void * arg) {
    if (!llama_z6_crew_on()) {
        return false;
    }
    crew().run(fn, arg);
    return true;
}

void llama_z6_crew_spare_thread(int seat) {
#ifdef __linux__
    if (!llama_z6_crew_on()) {
        return;
    }
    static const std::vector<int> seats = [] {
        std::vector<int> res;
        int a = -1;
        int b = -1;
        const char * env = getenv("LLAMA_Z6_POSTI");
        const int    n   = (int) std::thread::hardware_concurrency();
        if (env != nullptr && sscanf(env, "%d,%d", &a, &b) == 2 && a >= 0 && b >= 0 && a < n && b < n) {
            LLAMA_LOG_INFO("Z6: LLAMA_Z6_POSTI=%d,%d: the thread of the graphs keeps to CPU %d, the one that answers the device to CPU %d\n", a, b, a, b);
            res = { a, b };
        } else if (env != nullptr && *env != 0) {
            LLAMA_LOG_WARN("Z6: LLAMA_Z6_POSTI=%s is not valid: two CPUs, for example 0,20\n", env);
        }
        return res;
    }();
    static thread_local bool done = false;
    if (!seats.empty()) {
        // with --numa each graph of the CPU backend gives all the CPUs back to its thread: look every time
        if (sched_getcpu() != seats[seat]) {
            z6_crew::keep_to({ seats[seat] });
        }
    } else if (!done) {
        done = true;
        z6_crew::keep_to(crew().free_cpus);
    }
#else
    GGML_UNUSED(seat);
#endif
}

int llama_z6_crew_take_cpu() {
#ifdef __linux__
    auto & cpus = crew().free_cpus;
    if (cpus.size() > 1) {
        const int res = cpus.back();
        cpus.pop_back();
        return res;
    }
#endif
    return -1;
}

void llama_z6_crew_keep_to(int cpu) {
#ifdef __linux__
    if (cpu >= 0) {
        z6_crew::keep_to({ cpu });
    }
#else
    GGML_UNUSED(cpu);
#endif
}

void llama_z6_crew_rows(llama_z6_moe_cpu & st, const llama_z6_moe_cpu_rows_args & a) {
#ifdef __linux__
    struct job {
        llama_z6_moe_cpu                 & st;
        const llama_z6_moe_cpu_rows_args & a;
        bool                               queue;
    } j = { st, a, false };
    // GGML_Z6_HOST_TEMPI=1: the time of each layer, printed when the process ends
    struct times {
        const bool on = getenv("GGML_Z6_HOST_TEMPI") != nullptr && strcmp(getenv("GGML_Z6_HOST_TEMPI"), "1") == 0;
        std::map<std::pair<const void *, int>, std::vector<std::pair<float, int>>> all; // up and tokens: us, experts
        std::map<const void *, bool> split;
        ~times() {
            for (auto & [key, v] : all) {
                std::sort(v.begin(), v.end());
                double n = 0;
                for (const auto & x : v) {
                    n += x.second;
                }
                fprintf(stderr, "Z6 crew, up %p, %d token: %6zu calls, %4.1f experts, p10 %6.1f us, median %6.1f, p90 %6.1f, %s\n", key.first, key.second, v.size(), n/v.size(),
                    v[v.size()/10].first, v[v.size()/2].first, v[v.size()*9/10].first, split[key.first] ? "nodes" : "no nodes");
            }
        }
    };
    static times all;
    // LLAMA_Z6_ESPERTI_TRACCIA=file: the experts of each call, for the choice of the experts to keep on the device: int16 il, n_tokens, n_used, ids
    struct trace {
        FILE * f = nullptr;
        std::vector<int16_t> row;
        trace() {
            if (const char * path = getenv("LLAMA_Z6_ESPERTI_TRACCIA"); path != nullptr && *path != '\0') {
                f = fopen(path, "ab");
                LLAMA_LOG_INFO("Z6: LLAMA_Z6_ESPERTI_TRACCIA: the experts of each call go to %s%s\n", path, f == nullptr ? " (it cannot be written)" : "");
            }
        }
        ~trace() {
            if (f != nullptr) {
                fclose(f);
            }
        }
    };
    static trace tr;
    if (tr.f != nullptr) {
        tr.row.assign({ (int16_t) a.il, (int16_t) a.n_tokens, (int16_t) a.n_used });
        tr.row.insert(tr.row.end(), a.sel, a.sel + a.n_used*a.n_tokens);
        fwrite(tr.row.data(), sizeof(int16_t), tr.row.size(), tr.f);
    }
    const auto t0 = std::chrono::steady_clock::now();
    j.queue = llama_z6_moe_cpu_rows_begin(st, a, (int) crew().threads.size());
    crew().run([](void * arg, int ith, int nth) {
        job & j = *(job *) arg;
        if (j.queue) {
            llama_z6_moe_cpu_rows_queue(j.st, j.a, ith, nth);
        } else {
            llama_z6_moe_cpu_rows(j.st, j.a, ith, nth);
        }
    }, &j);
    if (all.on) {
        std::vector<int32_t> ids(a.ids, a.ids + a.n_used*a.n_tokens);
        std::sort(ids.begin(), ids.end());
        const int n = (int) (std::unique(ids.begin(), ids.end()) - ids.begin()) - (ids[0] < 0);
        all.all[{ a.up, a.n_tokens }].emplace_back(std::chrono::duration<float, std::micro>(std::chrono::steady_clock::now() - t0).count(), n);
        const auto it = st.maps.find(a.up);
        all.split[a.up] = it != st.maps.end() && it->second != nullptr;
    }
#else
    GGML_UNUSED(st); GGML_UNUSED(a);
#endif
}

static char z6_by_neuron; // the extra of the matrices by neuron points to it

bool llama_z6_moe_cpu_by_neuron(const ggml_tensor * down) {
    return down->extra == &z6_by_neuron;
}

bool llama_z6_moe_cpu_to_neurons(llama_z6_moe_cpu & st, const ggml_tensor * up, ggml_tensor * down) {
#if defined(LLAMA_Z6_MOE_CPU) && defined(__linux__)
    static const bool on = [] {
        const char * env = getenv("LLAMA_Z6_ESPERTI_SPARSI");
        return env != nullptr && strcmp(env, "1") == 0 && llama_z6_moe_cpu_rows_all() && llama_z6_moe_cpu_threads() > 0;
    }();
    if (!on || !llama_z6_moe_cpu_rows_ok(up, down)) {
        return false;
    }
    const int    nb  = (int) (down->ne[0]/QK);
    const int    n   = (int) down->ne[1];
    const int    n_expert = (int) down->ne[2];
    const size_t row = (size_t) nb*BS;
    const bool mapped = strstr(ggml_backend_buffer_name(down->buffer), "Mapped") != nullptr; // the pages of the file
    if (n % SR != 0 || down->nb[1] != row || down->nb[2] != n*row || down->nb[2] % 64 != 0 || (uintptr_t) down->data % 64 != 0 || (mapped && !llama_z6_moe_cpu_by_neuron(down))) {
        return false;
    }

    // with the experts split between the nodes, each part on one of them
    const auto it = st.maps.find(up->data);
    if (it != st.maps.end() && it->second != nullptr) {
        auto & map = *it->second;
        const int n_nodes = (int) st.cpus.size();
        const int n_run   = SR/NR;
        std::vector<int8_t> part((size_t) n_expert*n_nodes);
        for (size_t i = 0; i < part.size(); ++i) {
            const auto & r = map.down[i];
            if (n/SR != n_nodes || r.begin[0] % n_run != 0 || r.end[0] != r.begin[0] + n_run || r.end[1] != r.begin[1]) {
                LLAMA_LOG_WARN("Z6: LLAMA_Z6_ESPERTI_SPARSI: the halves of the experts of %s are not each on a node\n", down->name);
                if (llama_z6_moe_cpu_by_neuron(down)) {
                    part.clear(); // converted for another context: the threads of all the nodes compute all the parts
                    break;
                }
                return false;
            }
            part[i] = (int8_t) (r.begin[0]/n_run);
        }
        map.part = std::move(part);
    }
    if (llama_z6_moe_cpu_by_neuron(down)) {
        return true;
    }

    std::atomic<int> next{0};
    auto work = [&] {
        std::vector<uint8_t> tmp(down->nb[2]);
        for (int e; (e = next.fetch_add(1)) < n_expert;) {
            sparse_pack((uint8_t *) down->data + e*down->nb[2], n, nb, tmp.data());
        }
    };
    if (llama_z6_crew_on()) {
        crew().run([](void * arg, int, int) { (*(decltype(work) *) arg)(); }, &work);
    } else {
        std::vector<std::thread> threads;
        for (int i = 0; i < llama_z6_moe_cpu_rows_threads(); ++i) {
            threads.emplace_back(work);
        }
        for (auto & t : threads) {
            t.join();
        }
    }
    down->extra = &z6_by_neuron;
    return true;
#else
    GGML_UNUSED(st); GGML_UNUSED(up); GGML_UNUSED(down);
    return false;
#endif
}

static char z6_by_lanes; // the extra of the matrices by lanes points to it

bool llama_z6_moe_cpu_by_lanes(const ggml_tensor * up) {
    return up->extra == &z6_by_lanes;
}

bool llama_z6_moe_cpu_to_lanes(ggml_tensor * up, const ggml_tensor * down) {
#if defined(LLAMA_Z6_MOE_CPU) && defined(__linux__)
    static const bool on = [] {
        const char * env = getenv("LLAMA_Z6_ESPERTI_CORSIE");
        return env != nullptr && strcmp(env, "1") == 0;
    }();
    if (llama_z6_moe_cpu_by_lanes(up)) {
        return true;
    }
    if (!on || !llama_z6_moe_cpu_by_neuron(down)) {
        return false;
    }
    const int    nb  = (int) (up->ne[0]/QK);
    const int    n   = (int) up->ne[1];
    const int    n_expert = (int) up->ne[2];
    const size_t row   = (size_t) nb*BS;
    const size_t group = (size_t) QK*row;
    if (n % QK != 0 || up->nb[1] != row || up->nb[2] != n*row || group % 64 != 0 || (uintptr_t) up->data % 64 != 0 || up->extra != nullptr) {
        return false;
    }

    // first look at all the exponents: the matrix does not change if one is too small
    std::atomic<int>  next{0};
    std::atomic<bool> ok{true};
    bool write = false;
    auto work = [&] {
        std::vector<uint8_t> tmp(group);
        for (int e; ok.load(std::memory_order_relaxed) && (e = next.fetch_add(1)) < n_expert;) {
            uint8_t * w = (uint8_t *) up->data + e*up->nb[2];
            for (int g = 0; g < n/QK; ++g, w += group) {
                if (write) {
                    lanes_pack(w, nb, tmp.data());
                    memcpy(w, tmp.data(), group);
                    continue;
                }
                for (size_t i = 0; i < group; i += BS) {
                    if (w[i] < 2) {
                        ok.store(false);
                        return;
                    }
                }
            }
        }
    };
    auto run = [&] {
        next.store(0);
        if (llama_z6_crew_on()) {
            crew().run([](void * arg, int, int) { (*(decltype(work) *) arg)(); }, &work);
            return;
        }
        std::vector<std::thread> threads;
        for (int i = 0; i < llama_z6_moe_cpu_rows_threads(); ++i) {
            threads.emplace_back(work);
        }
        for (auto & t : threads) {
            t.join();
        }
    };
    run();
    if (!ok) {
        LLAMA_LOG_WARN("Z6: LLAMA_Z6_ESPERTI_CORSIE: %s has values too small for this layout\n", up->name);
        return false;
    }
    write = true;
    run();
    up->extra = &z6_by_lanes;
    return true;
#else
    GGML_UNUSED(up); GGML_UNUSED(down);
    return false;
#endif
}

void llama_z6_moe_cpu_expert(const ggml_tensor * w, int64_t e, uint8_t * out) {
    const uint8_t * src = (const uint8_t *) w->data + e*w->nb[2];
#ifdef LLAMA_Z6_MOE_CPU
    if (llama_z6_moe_cpu_by_lanes(w)) {
        const int    nb    = (int) (w->ne[0]/QK);
        const size_t group = (size_t) QK*nb*BS;
        for (size_t i = 0; i < w->nb[2]; i += group) {
            lanes_unpack(src + i, nb, out + i);
        }
        return;
    }
    if (llama_z6_moe_cpu_by_neuron(w)) {
        const int nb = (int) (w->ne[0]/QK);
        for (int r = 0; r < (int) w->ne[1]; ++r) {
            const uint8_t * unit = src + (size_t) (r/SR)*nb*SU;
            const int l     = r%SR/SL;
            const int pos   = SR + l*64 + sparse_byte(r%SL);
            const int shift = r%SL >= 64 ? 4 : 0;
            for (int b = 0; b < nb; ++b, unit += SU, out += BS) {
                out[0] = unit[r%SR] + 1;
                for (int i = 0; i < 16; ++i) {
                    out[1 + i] = (uint8_t) ((unit[pos + i*SR/2] >> shift & 0x0f) | (unit[pos + (i + 16)*SR/2] >> shift & 0x0f) << 4);
                }
            }
        }
        return;
    }
#endif
    memcpy(out, src, w->nb[2]);
}

int llama_z6_moe_cpu_threads() {
    static const int n_threads = threads_env("LLAMA_Z6_ESPERTI_CPU");
    return n_threads;
}

int llama_z6_moe_cpu_rows_threads() {
    static const int n_threads = threads_env("LLAMA_Z6_ESPERTI_GEN");
    return n_threads;
}

// MXFP4 experts in host memory, down with the shape of up transposed
static bool experts_ok(const ggml_tensor * up, const ggml_tensor * down) {
    if (up == nullptr || down == nullptr) {
        return false;
    }
    if (up->buffer == nullptr || down->buffer == nullptr || !ggml_backend_buffer_is_host(up->buffer) || !ggml_backend_buffer_is_host(down->buffer)) {
        return false;
    }
    return up->type == GGML_TYPE_MXFP4 && down->type == GGML_TYPE_MXFP4 && up->ne[0] % 32 == 0 && up->ne[1] % 32 == 0 &&
        down->ne[0] == up->ne[1] && down->ne[1] == up->ne[0] && down->ne[2] == up->ne[2] && up->ne[3] == 1 && down->ne[3] == 1;
}

bool llama_z6_moe_cpu_ok(const ggml_tensor * up, const ggml_tensor * down, int64_t n_tokens) {
    return llama_z6_moe_cpu_threads() > 0 && n_tokens > (llama_z6_moe_cpu_rows_all() ? 8 : 32) && experts_ok(up, down);
}

bool llama_z6_moe_cpu_rows_all() {
    static const bool on = [] {
        const char * env = getenv("LLAMA_Z6_ESPERTI_GEN_TUTTI");
        return env != nullptr && strcmp(env, "1") == 0 && llama_z6_moe_cpu_rows_threads() > 0;
    }();
    return on;
}

bool llama_z6_moe_cpu_rows_ok(const ggml_tensor * up, const ggml_tensor * down) {
    return llama_z6_moe_cpu_rows_threads() > 0 && experts_ok(up, down);
}

void llama_z6_moe_cpu_rows_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const ggml_tensor * x    = dst->src[0];
    const ggml_tensor * ids  = dst->src[1];
    const ggml_tensor * up   = dst->src[2];
    const ggml_tensor * down = dst->src[3];

    llama_z6_moe_cpu_rows_args a;
    a.n_embd   = (int) up->ne[0];
    a.n_ff     = (int) up->ne[1];
    a.n_expert = (int) up->ne[2];
    a.n_used   = (int) ids->ne[0];
    a.n_tokens = (int) ids->ne[1];
    a.x    = (const float *) x->data;
    a.ids  = (const int32_t *) ids->data;
    a.up   = (const uint8_t *) up->data;   a.nb_up   = up->nb[2];
    a.down = (const uint8_t *) down->data; a.nb_down = down->nb[2];
    a.y    = (float *) dst->data;
    a.sel  = a.ids;
    a.il   = -1;
    a.by_neuron = llama_z6_moe_cpu_by_neuron(down);
    a.by_lanes  = llama_z6_moe_cpu_by_lanes(up);
    llama_z6_moe_cpu_rows(*(llama_z6_moe_cpu *) userdata, a, ith, nth);
}

void llama_z6_moe_cpu_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const ggml_tensor * x    = dst->src[0];
    const ggml_tensor * ids  = dst->src[1];
    const ggml_tensor * w    = dst->src[2];
    const ggml_tensor * up   = dst->src[3];
    const ggml_tensor * down = dst->src[4];

    llama_z6_moe_cpu_args a;
    a.n_embd   = (int) up->ne[0];
    a.n_ff     = (int) up->ne[1];
    a.n_expert = (int) up->ne[2];
    a.n_used   = (int) ids->ne[0];
    a.n_tokens = (int) ids->ne[1];
    a.x    = (const uint8_t *) x->data;    a.nb_x    = x->nb[1];
    a.ids  = (const uint8_t *) ids->data;  a.nb_ids  = ids->nb[1];
    a.w    = (const uint8_t *) w->data;    a.nb_w    = w->nb[2];
    a.up_tensor = up;
    a.up   = (const uint8_t *) up->data;   a.nb_up   = up->nb[2];
    a.down = (const uint8_t *) down->data; a.nb_down = down->nb[2];
    a.y    = (uint8_t *) dst->data;        a.nb_y    = dst->nb[1];
    a.by_neuron = llama_z6_moe_cpu_by_neuron(down);
    a.by_lanes  = llama_z6_moe_cpu_by_lanes(up);
#ifdef __linux__
    if (llama_z6_crew_on()) {
        // one task of the CPU backend, which waits for the crew
        GGML_ASSERT(nth == 1);
        struct job {
            llama_z6_moe_cpu            & st;
            const llama_z6_moe_cpu_args & a;
        } j = { *(llama_z6_moe_cpu *) userdata, a };
        crew().run([](void * arg, int i, int n) {
            job & j = *(job *) arg;
            llama_z6_moe_cpu_compute(j.st, j.a, i, n);
        }, &j);
        return;
    }
#endif
    llama_z6_moe_cpu_compute(*(llama_z6_moe_cpu *) userdata, a, ith, nth);
}
