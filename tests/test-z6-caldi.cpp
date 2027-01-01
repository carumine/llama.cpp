// Hot experts with many pairs, against a host reference.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static constexpr int N_EMBD = 768;
static constexpr int N_FF   = 4096;
static constexpr int NB_IN  = N_EMBD/32;
static constexpr int NB_FF  = N_FF/32;
static constexpr size_t UP_GROUP  = NB_IN*(32*16 + 32);
static constexpr size_t UP_SIZE   = NB_FF*UP_GROUP;
static constexpr size_t DOWN_CODES = (size_t) N_FF*(N_EMBD/2);
static constexpr size_t DOWN_SIZE  = DOWN_CODES + NB_FF*N_EMBD;
static constexpr int PASS_PAIRS = 4096;
static constexpr size_t SCRATCH_MAX = 60u*1024u*1024u;

struct ggml_internal_hot_batch_call {
    const float   * x;
    const int32_t * pairs;
    const int32_t * jobs;
    float         * y;
    int32_t n_tokens, n_pairs, n_jobs;
    float   limit;
};

static inline size_t align_size(size_t n) {
    return (n + 255) & ~(size_t) 255;
}

static size_t workspace_size(const int n_tokens, const int n_pairs, const int n_jobs) {
    if (n_tokens <= 0 || n_tokens > 2048 || n_pairs <= 0 || n_jobs <= 0) {
        return 0;
    }
    const size_t pass = std::min(n_pairs, PASS_PAIRS);
    size_t size = 0;
    auto add = [&](size_t n) { size += align_size(n); };
    add((size_t) n_tokens*N_EMBD);
    add((size_t) n_tokens*NB_IN*sizeof(float));
    add((size_t) n_pairs*sizeof(int32_t));
    add((size_t) 3*n_jobs*sizeof(int32_t));
    add(pass*N_FF);
    add(pass*NB_FF*sizeof(float));
    add(2*pass*N_EMBD*sizeof(float));
    return size <= SCRATCH_MAX ? size : 0;
}

struct pinned_buffer {
    ggml_backend_buffer_t buf = nullptr;
    uint8_t * data = nullptr;

    bool alloc(ggml_backend_dev_t dev, size_t size) {
        ggml_backend_buffer_type_t type = ggml_backend_dev_host_buffer_type(dev);
        if (type == nullptr) {
            return false;
        }
        buf = ggml_backend_buft_alloc_buffer(type, size);
        if (buf == nullptr) {
            return false;
        }
        data = (uint8_t *) ggml_backend_buffer_get_base(buf);
        return data != nullptr;
    }

    ~pinned_buffer() {
        if (buf != nullptr) {
            ggml_backend_buffer_free(buf);
        }
    }
};

static uint32_t next_random(uint32_t & state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static void make_weights(std::vector<uint8_t> & up, std::vector<uint8_t> & down, int n_slots, uint32_t seed, bool bias_zero) {
    up.assign((size_t) n_slots*UP_SIZE, 0);
    down.assign((size_t) n_slots*DOWN_SIZE, 0);
    uint32_t rng = seed + 1;
    for (int s = 0; s < n_slots; ++s) {
        uint8_t * u = up.data() + (size_t) s*UP_SIZE;
        if (bias_zero) {
            for (int g = 0; g < NB_FF; ++g) {
                uint8_t * w = u + g*UP_GROUP;
                bool negative[32];
                for (int r = 0; r < 32; ++r) {
                    negative[r] = next_random(rng)%100 < 86;
                }
                for (int b = 0; b < NB_IN; ++b) {
                    for (int r = 0; r < 32; ++r) {
                        for (int k = 0; k < 32; ++k) {
                            const int mag = next_random(rng)%8;
                            const int code = negative[r] ? 8 + mag : mag;
                            uint8_t * p = w + b*32*16 + r*16 + k/2;
                            if (k%2 == 0) {
                                *p |= code;
                            } else {
                                *p |= code << 4;
                            }
                        }
                        w[NB_IN*32*16 + b*32 + r] = 124 + next_random(rng)%8;
                    }
                }
            }
        } else {
            for (int g = 0; g < NB_FF; ++g) {
                uint8_t * w = u + g*UP_GROUP;
                for (int i = 0; i < NB_IN*32*16; ++i) {
                    w[i] = next_random(rng);
                }
                for (int i = 0; i < NB_IN*32; ++i) {
                    w[NB_IN*32*16 + i] = 124 + next_random(rng)%8;
                }
            }
        }
        uint8_t * d = down.data() + (size_t) s*DOWN_SIZE;
        for (size_t i = 0; i < DOWN_CODES; ++i) {
            d[i] = next_random(rng);
        }
        for (int i = 0; i < NB_FF*N_EMBD; ++i) {
            d[DOWN_CODES + i] = 124 + next_random(rng)%8;
        }
    }
}

static inline float mul_rn(float a, float b) {
    volatile float r = a*b;
    return r;
}

static inline float add_rn(float a, float b) {
    volatile float r = a + b;
    return r;
}

static inline float div_rn(float a, float b) {
    volatile float r = a/b;
    return r;
}

static inline float fma_rn(float a, float b, float c) {
    return std::fma(a, b, c);
}

static int round_rn(float v, float id) {
    const float p = mul_rn(v, id);
    return (int) add_rn(p, std::copysign(0.49999997f, p));
}

static float tanh_pos(float x) {
    const float x2 = std::min(add_rn(x, x), 40.0f);
    const float n  = std::rint(mul_rn(x2, 1.44269504f));
    const float r  = fma_rn(-n, -2.12194440e-4f, fma_rn(-n, 0.693359375f, x2));
    float p = div_rn(1.0f, 5040.0f);
    p = fma_rn(p, r, div_rn(1.0f, 720.0f));
    p = fma_rn(p, r, div_rn(1.0f, 120.0f));
    p = fma_rn(p, r, div_rn(1.0f, 24.0f));
    p = fma_rn(p, r, div_rn(1.0f, 6.0f));
    p = fma_rn(p, r, 0.5f);
    p = fma_rn(mul_rn(p, r), r, r);
    const uint32_t bits = ((uint32_t) (int) n + 127u) << 23;
    float s;
    std::memcpy(&s, &bits, sizeof(s));
    const float e = fma_rn(s, p, add_rn(s, -1.0f));
    return div_rn(e, add_rn(e, 2.0f));
}

static float scale_from_byte(uint8_t e) {
    const uint32_t bits = (uint32_t) e << 23;
    float s;
    std::memcpy(&s, &bits, sizeof(s));
    return s;
}

static const int8_t code_values[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

static int up_code(const std::vector<uint8_t> & up, int slot, int group, int b, int row, int k) {
    const uint8_t * w = up.data() + (size_t) slot*UP_SIZE + group*UP_GROUP;
    const uint8_t v = w[b*32*16 + row*16 + k/2];
    return code_values[k%2 == 0 ? v & 0xf : v >> 4];
}

static float up_scale(const std::vector<uint8_t> & up, int slot, int group, int b, int row) {
    const uint8_t * w = up.data() + (size_t) slot*UP_SIZE + group*UP_GROUP;
    return scale_from_byte(w[NB_IN*32*16 + b*32 + row]);
}

static int down_code(const std::vector<uint8_t> & down, int slot, int b, int k, int row) {
    const uint8_t * w = down.data() + (size_t) slot*DOWN_SIZE;
    const uint8_t v = w[(b*32 + k)*(N_EMBD/2) + row/2];
    return code_values[(v >> (4*(row%2))) & 0xf];
}

static float down_scale(const std::vector<uint8_t> & down, int slot, int b, int row) {
    const uint8_t * w = down.data() + (size_t) slot*DOWN_SIZE;
    return scale_from_byte(w[DOWN_CODES + b*N_EMBD + row]);
}

struct reference_result {
    std::vector<int8_t> h_q;
    std::vector<float>  h_d;
    std::vector<float>  y;
};

static reference_result reference_compute(
        const std::vector<float> & x, const std::vector<uint8_t> & up, const std::vector<uint8_t> & down,
        const std::vector<int32_t> & pairs, const std::vector<int32_t> & jobs, int n_tokens, float limit) {
    const int n_pairs = (int) pairs.size();
    std::vector<int8_t> x_q((size_t) n_tokens*N_EMBD);
    std::vector<float>  x_d((size_t) n_tokens*NB_IN);
    for (int t = 0; t < n_tokens; ++t) {
        for (int b = 0; b < NB_IN; ++b) {
            float m = 0.0f;
            for (int k = 0; k < 32; ++k) {
                m = std::max(m, std::fabs(x[(size_t) t*N_EMBD + b*32 + k]));
            }
            const float d = div_rn(m, 127.0f);
            const float id = d != 0.0f ? div_rn(1.0f, d) : 0.0f;
            x_d[t*NB_IN + b] = d;
            for (int k = 0; k < 32; ++k) {
                x_q[(size_t) t*N_EMBD + b*32 + k] = (int8_t) round_rn(x[(size_t) t*N_EMBD + b*32 + k], id);
            }
        }
    }

    reference_result res;
    res.h_q.assign((size_t) n_pairs*N_FF, 0);
    res.h_d.assign((size_t) n_pairs*NB_FF, 0.0f);
    res.y.assign((size_t) n_pairs*N_EMBD, 0.0f);

    for (int j = 0; j < (int) (jobs.size()/3); ++j) {
        const int slot = jobs[3*j];
        const int first = jobs[3*j + 1];
        const int count = jobs[3*j + 2];
        for (int p = first; p < first + count; ++p) {
            const int token = pairs[p];
            for (int g = 0; g < NB_FF; ++g) {
                float acc[32] = {};
                for (int b = 0; b < NB_IN; ++b) {
                    for (int r = 0; r < 32; ++r) {
                        int sum = 0;
                        for (int k = 0; k < 32; ++k) {
                            sum += up_code(up, slot, g, b, r, k)*x_q[(size_t) token*N_EMBD + b*32 + k];
                        }
                        acc[r] = fma_rn(mul_rn((float) sum, x_d[token*NB_IN + b]), up_scale(up, slot, g, b, r), acc[r]);
                    }
                }
                float v[32];
                float m = 0.0f;
                for (int r = 0; r < 32; ++r) {
                    v[r] = std::max(acc[r], 0.0f);
                    if (limit > 0.0f) {
                        v[r] = mul_rn(tanh_pos(mul_rn(v[r], div_rn(1.0f, limit))), limit);
                    }
                    v[r] = mul_rn(v[r], v[r]);
                    m = std::max(m, v[r]);
                }
                const float d = div_rn(m, 127.0f);
                const float id = d != 0.0f ? div_rn(1.0f, d) : 0.0f;
                res.h_d[(size_t) p*NB_FF + g] = d;
                for (int r = 0; r < 32; ++r) {
                    const int q = round_rn(v[r], id);
                    res.h_q[(size_t) p*N_FF + g*32 + r] = (int8_t) q;
                }
            }
        }
    }

    for (int j = 0; j < (int) (jobs.size()/3); ++j) {
        const int slot = jobs[3*j];
        const int first = jobs[3*j + 1];
        const int count = jobs[3*j + 2];
        for (int p = first; p < first + count; ++p) {
            for (int g = 0; g < N_EMBD/32; ++g) {
                float acc[32] = {};
                for (int b = 0; b < NB_FF; ++b) {
                    for (int r = 0; r < 32; ++r) {
                        int sum = 0;
                        for (int k = 0; k < 32; ++k) {
                            sum += down_code(down, slot, b, k, g*32 + r)*res.h_q[(size_t) p*N_FF + b*32 + k];
                        }
                        acc[r] = fma_rn(mul_rn((float) sum, res.h_d[p*NB_FF + b]), down_scale(down, slot, b, g*32 + r), acc[r]);
                    }
                }
                for (int r = 0; r < 32; ++r) {
                    res.y[(size_t) p*N_EMBD + g*32 + r] = acc[r];
                }
            }
        }
    }
    return res;
}

struct case_def {
    int n_tokens;
    int n_pairs;
    int n_jobs;
    int n_slots;
    uint32_t seed;
    float limit;
    bool bias_zero;
    const char * op_name;
    bool reference;
    int uneven; // 1: quantities proportional to 1/(position + 10), normalized to n_pairs
};

static bool run_case(ggml_backend_t backend, ggml_backend_dev_t dev, const case_def & c, int runs) {
    const size_t scratch_size = workspace_size(c.n_tokens, c.n_pairs, c.n_jobs);
    if (scratch_size == 0) {
        std::fprintf(stderr, "invalid case\n");
        return false;
    }
    ggml_init_params params = { ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx_ptr(ggml_init(params));
    ggml_context * ctx = ctx_ptr.get();
    if (ctx == nullptr) {
        return false;
    }
    ggml_tensor * up = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, c.n_slots*UP_SIZE/sizeof(int32_t));
    ggml_tensor * down = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, c.n_slots*DOWN_SIZE/sizeof(int32_t));
    ggml_tensor * scratch = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, scratch_size/sizeof(int32_t));
    ggml_tensor * args[] = { up, down, scratch };
    ggml_tensor * out = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, 3, nullptr, 1,
        const_cast<char *>(c.op_name));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    std::vector<uint8_t> up_data, down_data;
    make_weights(up_data, down_data, c.n_slots, c.seed, c.bias_zero);
    std::vector<int32_t> pairs(c.n_pairs), jobs(3*c.n_jobs);
    uint32_t rng = c.seed + 17;
    std::vector<int> counts(c.n_jobs);
    if (c.uneven) {
        std::vector<double> exact(c.n_jobs);
        double sum = 0.0;
        for (int j = 0; j < c.n_jobs; ++j) {
            exact[j] = 1.0/(j + 10);
            sum += exact[j];
        }
        int assigned = 0;
        for (int j = 0; j < c.n_jobs; ++j) {
            exact[j] = c.n_pairs*exact[j]/sum;
            counts[j] = (int) exact[j];
            assigned += counts[j];
        }
        std::vector<int> order(c.n_jobs);
        for (int j = 0; j < c.n_jobs; ++j) {
            order[j] = j;
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return exact[a] - (int) exact[a] > exact[b] - (int) exact[b];
        });
        for (int i = 0; assigned < c.n_pairs; ++i, ++assigned) {
            ++counts[order[i % c.n_jobs]];
        }
    } else {
        for (int j = 0; j < c.n_jobs; ++j) {
            counts[j] = c.n_pairs/c.n_jobs + (j < c.n_pairs%c.n_jobs);
        }
    }
    int first = 0;
    for (int j = 0; j < c.n_jobs; ++j) {
        const int count = counts[j];
        jobs[3*j + 0] = j%c.n_slots;
        jobs[3*j + 1] = first;
        jobs[3*j + 2] = count;
        for (int k = 0; k < count; ++k) {
            pairs[first + k] = next_random(rng)%c.n_tokens;
        }
        first += count;
    }
    std::vector<float> x_data((size_t) c.n_tokens*N_EMBD);
    std::mt19937 host_rng(c.seed + 29);
    std::uniform_real_distribution<float> dist(c.bias_zero ? 0.01f : -1.0f, 1.0f);
    for (float & v : x_data) {
        v = dist(host_rng);
    }

    pinned_buffer x_host, y_host;
    if (!x_host.alloc(dev, x_data.size()*sizeof(float)) || !y_host.alloc(dev, (size_t) c.n_pairs*N_EMBD*sizeof(float))) {
        std::fprintf(stderr, "cannot allocate mapped host memory on %s\n", ggml_backend_dev_name(dev));
        return false;
    }
    std::memcpy(x_host.data, x_data.data(), x_data.size()*sizeof(float));
    std::memset(y_host.data, 0, (size_t) c.n_pairs*N_EMBD*sizeof(float));

    ggml_internal_hot_batch_call call = {};
    call.x = (const float *) x_host.data;
    call.pairs = pairs.data();
    call.jobs = jobs.data();
    call.y = (float *) y_host.data;
    call.n_tokens = c.n_tokens;
    call.n_pairs = c.n_pairs;
    call.n_jobs = c.n_jobs;
    call.limit = c.limit;
    const int64_t address = (intptr_t) &call;
    std::memcpy(&out->op_params[GGML_INTERNAL_OP_PARAMS], &address, sizeof(address));

    if (!ggml_backend_supports_op(backend, out)) {
        std::fprintf(stderr, "%s: op is not supported\n", c.op_name);
        return false;
    }
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx, backend));
    if (!buffer) {
        return false;
    }
    ggml_backend_tensor_set(up, up_data.data(), 0, ggml_nbytes(up));
    ggml_backend_tensor_set(down, down_data.data(), 0, ggml_nbytes(down));

    if (!c.reference) {
        std::vector<double> samples;
        samples.reserve(runs);
        for (int i = 0; i < runs + 2; ++i) {
            const auto begin = std::chrono::steady_clock::now();
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                return false;
            }
            ggml_backend_synchronize(backend);
            const auto end = std::chrono::steady_clock::now();
            if (i >= 2) {
                samples.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
            }
        }
        std::sort(samples.begin(), samples.end());
        const double median = samples[samples.size()/2];
        std::printf("benchmark pairs=%d tokens=%d jobs=%d slots=%d uneven=%d median_ms=%.3f runs=%d\n",
            c.n_pairs, c.n_tokens, c.n_jobs, c.n_slots, c.uneven, median, runs);
        return true;
    }

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_synchronize(backend);
    reference_result ref = reference_compute(x_data, up_data, down_data, pairs, jobs, c.n_tokens, c.limit);
    const float * actual = (const float *) y_host.data;
    size_t different = 0;
    float max_delta = 0.0f;
    size_t first_different = 0;
    for (size_t i = 0; i < ref.y.size(); ++i) {
        const float delta = std::fabs(actual[i] - ref.y[i]);
        max_delta = std::max(max_delta, delta);
        if (std::memcmp(&actual[i], &ref.y[i], sizeof(float)) != 0) {
            if (different == 0) {
                first_different = i;
            }
            ++different;
        }
    }
    size_t actual_zero = 0;
    for (int8_t q : ref.h_q) {
        if (q == 0) {
            ++actual_zero;
        }
    }
    const double zero_percent = 100.0*actual_zero/(ref.h_q.size());
    std::printf("case tokens=%d pairs=%d jobs=%d op=%s: %s, different=%zu, max_delta=%.9g, zero_activations=%.2f%%\n",
        c.n_tokens, c.n_pairs, c.n_jobs, c.op_name, different == 0 ? "OK" : "FAIL", different, max_delta, zero_percent);
    if (different != 0) {
        std::printf("first difference at %zu: actual=%.9g reference=%.9g\n", first_different,
            actual[first_different], ref.y[first_different]);
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int failures = 0;
    int runs = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (backend == nullptr) {
            continue;
        }
        std::printf("%s\n", ggml_backend_dev_name(dev));
        if (bench) {
            const int counts[] = { 1000, 3000, 6200, 12400, 20480 };
            for (int n : counts) {
                ++runs;
                const case_def c = { 2048, n, 90, 90, (uint32_t) (1234 + n), 0.0f, false, "ggml_internal_hot_batch", false, 0 };
                if (!run_case(backend, dev, c, 20)) {
                    ++failures;
                }
            }
            const int small_counts[] = { 6200, 12400 };
            for (int n : small_counts) {
                ++runs;
                const case_def c = { 1024, n, 90, 90, (uint32_t) (2000 + n), 0.0f, false, "ggml_internal_hot_batch", false, 0 };
                if (!run_case(backend, dev, c, 20)) {
                    ++failures;
                }
            }
            // Z6 (L101): 90 experts with quantities proportional to 1/(position + 10), sum 6200 pairs.
            const case_def uneven = { 1024, 6200, 90, 90, 3100, 0.0f, false, "ggml_internal_hot_batch", false, 1 };
            if (!run_case(backend, dev, uneven, 20)) {
                ++failures;
            }
            ++runs;
            // Z6 (L101): 172 experts with 6200 pairs.
            const case_def many = { 1024, 6200, 172, 172, 3200, 0.0f, false, "ggml_internal_hot_batch", false, 0 };
            if (!run_case(backend, dev, many, 20)) {
                ++failures;
            }
            ++runs;
        } else {
            const case_def cases[] = {
                { 32, 1, 1, 1, 10, 0.0f, false, "ggml_internal_hot_batch", true, 0 },
                { 37, 1, 1, 1, 11, 0.0f, false, "ggml_internal_hot_batch", true, 0 },
                { 511, 7, 2, 2, 22, 1.5f, false, "ggml_internal_hot_rows", true, 0 },
                { 511, 7, 2, 2, 23, 0.0f, false, "ggml_internal_hot_batch", true, 0 },
                { 1000, 16, 3, 3, 33, 0.0f, true, "ggml_internal_hot_batch", true, 0 },
                { 1024, 16, 3, 3, 34, 0.0f, false, "ggml_internal_hot_batch", true, 0 },
                { 2048, 16, 4, 4, 44, 0.0f, false, "ggml_internal_hot_batch", true, 0 },
                { 2048, 65, 3, 3, 55, 0.0f, false, "ggml_internal_hot_batch", true, 0 },
                { 2048, 130, 5, 5, 66, 1.5f, false, "ggml_internal_hot_batch", true, 0 },
                { 2048, 1500, 90, 90, 77, 0.0f, false, "ggml_internal_hot_batch", true, 0 },
                { 2048, 4097, 90, 90, 88, 0.0f, false, "ggml_internal_hot_batch", true, 0 },
                { 2048, 8192, 90, 90, 99, 0.0f, false, "ggml_internal_hot_batch", true, 0 },
                // Z6 (L101): 172 experts and jobs, most of them with no pair.
                { 2048, 65, 172, 172, 111, 0.0f, false, "ggml_internal_hot_batch", true, 0 },
                // Z6 (L101): uneven quantities, small, checked against the reference.
                { 1000, 300, 90, 90, 122, 0.0f, false, "ggml_internal_hot_batch", true, 1 },
            };
            for (const case_def & c : cases) {
                ++runs;
                if (!run_case(backend, dev, c, 1)) {
                    ++failures;
                }
            }
        }
        ggml_backend_free(backend);
    }
    std::printf("%d runs, %d failures\n", runs, failures);
    return failures == 0 ? 0 : 1;
}
