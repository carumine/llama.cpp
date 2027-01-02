// Z6 (L95, L100): indexer pick and delta-net reading tests against separate graph operations

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <utility>
#include <vector>

static constexpr int DIM = 128;
static constexpr int HEADS = 4;
static constexpr int TOP = 2048;

static double reference_score(
        const std::vector<float> & q, const std::vector<float> & k, const std::vector<float> & w,
        int token, int cell) {
    double score = 0.0;
    for (int h = 0; h < HEADS; ++h) {
        double acc = 0.0;
        for (int d = 0; d < DIM; ++d) {
            acc = std::fma(k[cell*DIM + d], q[(token*HEADS + h)*DIM + d], acc);
        }
        score = std::fma(std::max(acc, 0.0), w[token*HEADS + h], score);
    }
    return score;
}

static bool score_order(const std::pair<double, int> & a, const std::pair<double, int> & b) {
    if (a.first != b.first) {
        return std::greater<double>()(a.first, b.first);
    }
    return std::less<int>()(a.second, b.second);
}

struct case_def {
    int n_kv;
    int n_tok;
    bool list;
    bool zero;
    bool few_visible;
};

static bool run_case(
        ggml_backend_t backend, ggml_backend_dev_t dev, int n_kv, int n_tok, bool list, bool zero, bool few_visible,
        bool benchmark = false, int runs = 20, bool sched_bench = false, bool old_path = false, int mode = 1) {
    ggml_init_params params = { ggml_tensor_overhead()*32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        return false;
    }

    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, DIM, HEADS, n_tok);
    ggml_tensor * k = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, DIM, n_kv);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HEADS, n_tok);
    ggml_tensor * last = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tok);
    ggml_tensor * mask = nullptr;
    ggml_tensor * out = nullptr;
    if (old_path) {
        auto * q4 = ggml_reshape_4d(ctx, q, DIM, HEADS, n_tok, 1);
        auto * k4 = ggml_reshape_4d(ctx, k, DIM, 1, n_kv, 1);
        auto * w4 = ggml_reshape_4d(ctx, w, HEADS, n_tok, 1, 1);
        mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_tok, 1, 1);
        ggml_set_input(mask);
        auto * scores = ggml_lightning_indexer(ctx, q4, k4, w4, mask);
        auto * indices = ggml_top_k(ctx, scores, TOP);
        out = ggml_top_k_mask(ctx, mask, indices, nullptr, nullptr, nullptr);
    } else {
        ggml_tensor * args[] = { q, k, w, last };
        out = ggml_custom_4d(ctx, GGML_TYPE_F16, n_kv, n_tok, 1, 1, args, 4, nullptr, 1,
            const_cast<char *>("ggml_internal_indexer_pick"));
        const int32_t op_params[2] = { TOP, list ? 1 : 0 };
        std::memcpy(&out->op_params[GGML_INTERNAL_OP_PARAMS], op_params, sizeof(op_params));
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    if (!ggml_backend_supports_op(backend, out)) {
        ggml_free(ctx);
        return !old_path;
    }

    ggml_backend_buffer_t buffer = nullptr;
    ggml_backend_sched_t sched = nullptr;
    ggml_backend_t cpu = nullptr;
    if (sched_bench) {
        cpu = ggml_backend_cpu_init();
        if (!cpu) {
            ggml_free(ctx);
            return false;
        }
        ggml_backend_t backends[2] = { backend, cpu };
        ggml_backend_buffer_type_t bufts[2] = {
            ggml_backend_get_default_buffer_type(backend), ggml_backend_get_default_buffer_type(cpu)
        };
        sched = ggml_backend_sched_new(backends, bufts, 2, 64, false, false);
        if (!cpu || !sched || !ggml_backend_sched_alloc_graph(sched, gf)) {
            if (sched) {
                ggml_backend_sched_free(sched);
            }
            if (cpu) {
                ggml_backend_free(cpu);
            }
            ggml_free(ctx);
            return false;
        }
    } else {
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buffer) {
            ggml_free(ctx);
            return false;
        }
    }
    auto cleanup = [&]() {
        if (sched) {
            ggml_backend_sched_free(sched);
        }
        if (cpu) {
            ggml_backend_free(cpu);
        }
        if (buffer) {
            ggml_backend_buffer_free(buffer);
        }
        ggml_free(ctx);
    };

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<float> base(DIM);
    for (float & x : base) {
        x = dist(rng);
    }
    std::vector<float> q_data(DIM*HEADS*n_tok);
    std::vector<float> w_data(HEADS*n_tok);
    std::vector<ggml_fp16_t> k_data(DIM*n_kv);
    std::vector<float> k_float(DIM*n_kv);
    std::vector<int32_t> last_data(n_tok);
    std::vector<ggml_fp16_t> mask_data;
    for (int d = 0; d < DIM; ++d) {
        for (int cell = 0; cell < n_kv; ++cell) {
            k_data[cell*DIM + d] = ggml_fp32_to_fp16(0.5f*base[d] + dist(rng));
            k_float[cell*DIM + d] = ggml_fp16_to_fp32(k_data[cell*DIM + d]);
        }
    }
    for (int t = 0; t < n_tok; ++t) {
        last_data[t] = few_visible ? std::min(100, n_kv - 1) : n_kv - 1;
        for (int h = 0; h < HEADS; ++h) {
            w_data[t*HEADS + h] = zero ? 1.0f : dist(rng);
            for (int d = 0; d < DIM; ++d) {
                q_data[(t*HEADS + h)*DIM + d] = zero ? 0.0f : 0.5f*base[d] + dist(rng);
            }
        }
    }
    if (old_path) {
        mask_data.resize(size_t(n_kv)*n_tok);
        for (int t = 0; t < n_tok; ++t) {
            for (int cell = 0; cell < n_kv; ++cell) {
                mask_data[size_t(t)*n_kv + cell] = ggml_fp32_to_fp16(cell <= last_data[t] ? 0.0f : -INFINITY);
            }
        }
    }

    ggml_backend_tensor_set(q, q_data.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, k_data.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(w, w_data.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(last, last_data.data(), 0, ggml_nbytes(last));
    if (old_path) {
        ggml_backend_tensor_set(mask, mask_data.data(), 0, ggml_nbytes(mask));
    }
    if (benchmark) {
        std::vector<double> samples;
        samples.reserve(runs);
        for (int i = 0; i < runs + 2; ++i) {
            const auto begin = std::chrono::steady_clock::now();
            const enum ggml_status status = sched ? ggml_backend_sched_graph_compute(sched, gf) : ggml_backend_graph_compute(backend, gf);
            if (status != GGML_STATUS_SUCCESS) {
                cleanup();
                return false;
            }
            const auto end = std::chrono::steady_clock::now();
            if (i >= 2) {
                samples.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
            }
        }
        std::sort(samples.begin(), samples.end());
        const double median = samples[samples.size()/2];
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        ggml_backend_dev_memory(dev, &free_bytes, &total_bytes);
        if (sched) {
            std::printf("benchmark n_kv=%d n_tok=%d median_ms=%.3f runs=%d compute_buffer_MiB=%.2f vram_free_MiB=%.2f vram_total_MiB=%.2f\n",
                n_kv, n_tok, median, runs, ggml_backend_sched_get_buffer_size(sched, backend)/1048576.0,
                free_bytes/1048576.0, total_bytes/1048576.0);
        } else {
            std::printf("benchmark n_kv=%d n_tok=%d median_ms=%.3f runs=%d input_buffer_MiB=%.2f vram_free_MiB=%.2f vram_total_MiB=%.2f\n",
                n_kv, n_tok, median, runs, ggml_backend_buffer_get_size(buffer)/1048576.0,
                free_bytes/1048576.0, total_bytes/1048576.0);
        }
        cleanup();
        return true;
    }
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        cleanup();
        return false;
    }

    std::vector<uint8_t> raw(ggml_nbytes(out));
    ggml_backend_tensor_get(out, raw.data(), 0, raw.size());

    std::vector<uint8_t> expected(size_t(n_tok)*n_kv, 0);
    std::vector<double> threshold(n_tok, -INFINITY);
    for (int t = 0; t < n_tok; ++t) {
        std::vector<std::pair<double, int>> cells;
        const int visible = std::min(n_kv, last_data[t] + 1);
        cells.reserve(visible);
        for (int cell = 0; cell < visible; ++cell) {
            cells.push_back({ reference_score(q_data, k_float, w_data, t, cell), cell });
        }
        std::sort(cells.begin(), cells.end(), score_order);
        const int n = std::min(TOP, int(cells.size()));
        if (n > 0) {
            threshold[t] = cells[n-1].first;
        }
        for (int i = 0; i < n; ++i) {
            expected[size_t(t)*n_kv + cells[i].second] = 1;
        }
    }

    std::vector<uint8_t> actual(size_t(n_tok)*n_kv, 0);
    bool ok = true;
    if (list) {
        const int32_t * lists = reinterpret_cast<const int32_t *>(raw.data());
        for (int t = 0; t < n_tok; ++t) {
            int count = 0;
            for (int i = 0; i < TOP; ++i) {
                const int cell = lists[t*TOP + i];
                if (cell >= 0) {
                    if (cell >= n_kv || actual[size_t(t)*n_kv + cell]) {
                        ok = false;
                    } else {
                        actual[size_t(t)*n_kv + cell] = 1;
                        ++count;
                    }
                } else if (cell != -1) {
                    ok = false;
                }
            }
            if (lists[n_tok*TOP + t] != count) {
                ok = false;
            }
        }
    } else {
        const ggml_fp16_t * mask = reinterpret_cast<const ggml_fp16_t *>(raw.data());
        for (int t = 0; t < n_tok; ++t) {
            for (int cell = 0; cell < n_kv; ++cell) {
                actual[size_t(t)*n_kv + cell] = mask[t*n_kv + cell] == 0;
            }
        }
    }

    int different = 0;
    int numerical = 0;
    int hard = 0;
    double max_abs_delta = 0.0;
    std::vector<double> rel_deltas;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (expected[i] != actual[i]) {
            const int t = int(i/n_kv);
            const int cell = int(i%n_kv);
            const double score = reference_score(q_data, k_float, w_data, t, cell);
            const double delta = score - threshold[t];
            if (different < 5) {
                std::printf("  difference at token %d, cell %d: expected %d, got %d, score=%.9g, threshold=%.9g, delta=%.9g\n",
                    t, cell, expected[i], actual[i], score, threshold[t], delta);
            }
            const double tolerance = mode == 2
                ? 1e-3*std::max(1.0, std::fabs(threshold[t]))
                : 2e-6*std::max(1.0, std::max(std::fabs(score), std::fabs(threshold[t])));
            if (!zero && std::fabs(delta) <= tolerance) {
                ++numerical;
            } else {
                ++hard;
            }
            max_abs_delta = std::max(max_abs_delta, std::fabs(delta));
            rel_deltas.push_back(std::fabs(delta)/std::max(1.0, std::fabs(threshold[t])));
            ++different;
        }
    }
    double median_rel_delta = 0.0;
    double max_rel_delta = 0.0;
    if (!rel_deltas.empty()) {
        std::sort(rel_deltas.begin(), rel_deltas.end());
        median_rel_delta = (rel_deltas[(rel_deltas.size()-1)/2] + rel_deltas[rel_deltas.size()/2])*0.5;
        max_rel_delta = rel_deltas.back();
    }
    if (hard != 0) {
        ok = false;
    }
    std::printf("  %s mode=%d n_kv=%d n_tok=%d %s %s: %s, %d different cells (%d numerical, %d hard), max |delta|=%.9g, median rel_delta=%.9g, max rel_delta=%.9g\n",
        old_path ? "old" : "new", mode, n_kv, n_tok, list ? "list" : "mask", zero ? "ties" : few_visible ? "few-visible" : "random",
        ok ? "OK" : "FAIL", different, numerical, hard, max_abs_delta, median_rel_delta, max_rel_delta);

    cleanup();
    return ok;
}

// Z6 (L98): raw gated delta net cases, without the model prologue
struct delta_input {
    int steps;
    int heads;
    int value_width;
    std::vector<float> q, k, v, g, beta, state;
};

static delta_input make_delta_input(int steps, int heads, int value_width, uint32_t seed) {
    delta_input in;
    in.steps = steps;
    in.heads = heads;
    in.value_width = value_width;
    const bool packed_layout = steps%3 == 0 && value_width == 64;
    const int64_t qkv = int64_t(DIM)*heads*steps;
    const int64_t gates = int64_t(heads)*steps;
    in.q.resize(qkv);
    in.k.resize(qkv);
    in.v.resize(qkv);
    in.g.resize(gates);
    in.beta.resize(gates);
    in.state.resize(int64_t(DIM)*DIM*heads);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int t = 0; t < steps; ++t) {
        for (int h = 0; h < heads; ++h) {
            for (int d = 0; d < DIM; ++d) {
                const int64_t i = int64_t(d) + DIM*(h + heads*t);
                const float q = dist(rng);
                in.q[i] = packed_layout && t%3 != 2 ? 0.0f : q;
                in.k[i] = dist(rng);
                in.v[i] = d < value_width ? dist(rng) : 0.0f;
            }
            double q_norm = 0.0, k_norm = 0.0;
            for (int d = 0; d < DIM; ++d) {
                const int64_t i = int64_t(d) + DIM*(h + heads*t);
                q_norm += double(in.q[i])*in.q[i];
                k_norm += double(in.k[i])*in.k[i];
            }
            const float q_scale = q_norm > 0.0 ? 1.0f/std::sqrt(float(q_norm)) : 1.0f;
            const float k_scale = 1.0f/std::sqrt(float(k_norm));
            for (int d = 0; d < DIM; ++d) {
                const int64_t i = int64_t(d) + DIM*(h + heads*t);
                in.q[i] *= q_scale;
                in.k[i] *= k_scale;
            }
            const int64_t b = h + heads*t;
            in.beta[b] = 0.05f + 0.9f*(rng() % 1000)/1000.0f;
            in.g[b] = t%3 == 0 ? -0.01f : 0.0f;
        }
    }
    for (int h = 0; h < heads; ++h) {
        for (int j = 0; j < DIM; ++j) {
            for (int i = 0; i < DIM; ++i) {
                const int64_t x = i + DIM*(j + DIM*h);
                in.state[x] = packed_layout && j >= 64 ? 0.0f : 0.05f*dist(rng);
            }
        }
    }
    return in;
}

static double delta_median(std::vector<double> values, double & maximum) {
    if (values.empty()) {
        maximum = 0.0;
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    maximum = values.back();
    return (values[(values.size()-1)/2] + values[values.size()/2])*0.5;
}

static bool delta_check_output(const delta_input & in, const std::vector<uint8_t> & raw) {
    const int steps = in.steps, heads = in.heads;
    std::vector<float> expected(size_t(steps)*heads*DIM + size_t(heads)*DIM*DIM, 0.0f);
    const float scale = 1.0f/std::sqrt(float(DIM));
    std::vector<double> rel_out, rel_state;
    for (int h = 0; h < heads; ++h) {
        std::vector<double> s(size_t(DIM)*DIM);
        for (int j = 0; j < DIM; ++j) {
            for (int i = 0; i < DIM; ++i) {
                s[size_t(i)*DIM+j] = in.state[i + DIM*(j + DIM*h)];
            }
        }
        for (int t = 0; t < steps; ++t) {
            const int64_t row = int64_t(t)*heads + h;
            const double decay = std::exp(double(in.g[row]));
            const double beta = in.beta[row];
            for (int j = 0; j < DIM; ++j) {
                double kv = 0.0;
                for (int i = 0; i < DIM; ++i) {
                    kv += s[size_t(i)*DIM+j]*in.k[int64_t(row)*DIM+i];
                }
                const double delta = (in.v[int64_t(row)*DIM+j] - decay*kv)*beta;
                for (int i = 0; i < DIM; ++i) {
                    s[size_t(i)*DIM+j] = decay*s[size_t(i)*DIM+j] + in.k[int64_t(row)*DIM+i]*delta;
                }
                double y = 0.0;
                for (int i = 0; i < DIM; ++i) {
                    y += s[size_t(i)*DIM+j]*in.q[int64_t(row)*DIM+i];
                }
                expected[size_t(row)*DIM+j] = float(y*scale);
            }
        }
        for (int j = 0; j < DIM; ++j) {
            for (int i = 0; i < DIM; ++i) {
                expected[size_t(steps)*heads*DIM + size_t(h)*DIM*DIM + j*DIM+i] = float(s[size_t(i)*DIM+j]);
            }
        }
    }
    const float * actual = reinterpret_cast<const float *>(raw.data());
    for (size_t i = 0; i < size_t(steps)*heads*DIM; ++i) {
        if (expected[i] != 0.0f) {
            const double denominator = std::max(std::fabs(double(expected[i])), 1e-6);
            rel_out.push_back(std::fabs(double(actual[i])-expected[i])/denominator);
        }
    }
    for (size_t i = size_t(steps)*heads*DIM; i < expected.size(); ++i) {
        if (expected[i] != 0.0f) {
            const double denominator = std::max(std::fabs(double(expected[i])), 1e-6);
            rel_state.push_back(std::fabs(double(actual[i])-expected[i])/denominator);
        }
    }
    double out_max = 0.0, state_max = 0.0;
    const double out_median = delta_median(rel_out, out_max);
    const double state_median = delta_median(rel_state, state_max);
    std::printf("delta reference steps=%d heads=%d out_median_rel=%.9g out_max_rel=%.9g state_median_rel=%.9g state_max_rel=%.9g\n",
        steps, heads, out_median, out_max, state_median, state_max);
    return out_median < 3e-5 && state_median < 3e-5;
}

static uint64_t delta_hash(const std::vector<uint8_t> & data) {
    uint64_t hash = 1469598103934665603ULL;
    for (uint8_t x : data) {
        hash = (hash ^ x)*1099511628211ULL;
    }
    return hash;
}

static int delta_run_case(ggml_backend_t backend, ggml_backend_dev_t dev, int steps, int heads, int value_width,
        int runs, bool benchmark, bool packed, bool check) {
    ggml_init_params params = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        return 1;
    }
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DIM, heads, steps, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DIM, heads, steps, 1);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DIM, heads, steps, 1);
    ggml_tensor * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, heads, steps, 1);
    ggml_tensor * beta = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, heads, steps, 1);
    ggml_tensor * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DIM, DIM, heads, 1);
    ggml_tensor * out = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, nullptr, nullptr, nullptr, nullptr, false);
    if (packed) {
        out->op_params[3] = 1;
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    if (!ggml_backend_supports_op(backend, out)) {
        ggml_free(ctx);
        return 0;
    }
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) {
        ggml_free(ctx);
        return 1;
    }
    delta_input in = make_delta_input(steps, heads, value_width, 1234 + steps);
    ggml_backend_tensor_set(q, in.q.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, in.k.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(v, in.v.data(), 0, ggml_nbytes(v));
    ggml_backend_tensor_set(g, in.g.data(), 0, ggml_nbytes(g));
    ggml_backend_tensor_set(beta, in.beta.data(), 0, ggml_nbytes(beta));
    ggml_backend_tensor_set(state, in.state.data(), 0, ggml_nbytes(state));
    std::vector<double> samples;
    uint64_t hash = 0;
    bool ok = true;
    for (int i = 0; i < runs + 2; ++i) {
        const auto begin = std::chrono::steady_clock::now();
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_backend_buffer_free(buffer);
            ggml_free(ctx);
            return 1;
        }
        ggml_backend_synchronize(backend);
        const auto end = std::chrono::steady_clock::now();
        if (i >= 2) {
            samples.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
        }
        if (!benchmark && i == 2) {
            std::vector<uint8_t> raw(ggml_nbytes(out));
            ggml_backend_tensor_get(out, raw.data(), 0, raw.size());
            hash = delta_hash(raw);
            if (check) {
                ok = delta_check_output(in, raw);
            }
        }
    }
    std::sort(samples.begin(), samples.end());
    size_t free_bytes = 0, total_bytes = 0;
    ggml_backend_dev_memory(dev, &free_bytes, &total_bytes);
    if (benchmark) {
        std::printf("delta benchmark steps=%d heads=%d value_width=%d packed=%d median_ms=%.3f runs=%d buffer_MiB=%.2f free_MiB=%.2f\n",
            steps, heads, value_width, packed, samples[samples.size()/2], runs,
            ggml_backend_buffer_get_size(buffer)/1048576.0, free_bytes/1048576.0);
    } else {
        std::printf("delta hash steps=%d heads=%d value_width=%d packed=%d hash=%016llx buffer_MiB=%.2f free_MiB=%.2f\n",
            steps, heads, value_width, packed, (unsigned long long) hash,
            ggml_backend_buffer_get_size(buffer)/1048576.0, free_bytes/1048576.0);
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok ? 0 : 1;
}

static int delta_main(int argc, char ** argv) {
    const bool benchmark = std::strcmp(argv[1], "--delta-bench") == 0;
    const bool check = std::strcmp(argv[1], "--delta-check") == 0;
    if ((benchmark ? argc < 6 : argc < 5) || (!benchmark && std::strcmp(argv[1], "--delta-hash") != 0 && !check)) {
        std::fprintf(stderr, "usage: %s --delta-hash|--delta-check|--delta-bench steps heads value_width [runs] [packed]\n", argv[0]);
        return 2;
    }
    const int steps = atoi(argv[2]);
    const int heads = atoi(argv[3]);
    const int value_width = atoi(argv[4]);
    const int runs = benchmark ? atoi(argv[5]) : 1;
    const int packed_arg = benchmark ? 6 : 5;
    const bool packed = argc > packed_arg && atoi(argv[packed_arg]) != 0;
    if (steps <= 0 || heads <= 0 || value_width <= 0 || value_width > DIM || runs <= 0 ||
            (packed && (steps%3 != 0 || value_width != 64))) {
        return 2;
    }
    ggml_backend_load_all();
    int failures = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            ++failures;
            continue;
        }
        std::printf("%s\n", ggml_backend_dev_name(dev));
        failures += delta_run_case(backend, dev, steps, heads, value_width, runs, benchmark, packed, check);
        ggml_backend_free(backend);
    }
    return failures == 0 ? 0 : 1;
}

// Z6 (L100): preparation of the delta-net inputs, against the separate ops of the original graph
static constexpr int GDP_D = 128;
static constexpr int GDP_V = 64;
static constexpr int GDP_R = 3;
static constexpr int GDP_CONV = 4;

struct test_gdp_read_params {
    int64_t hist;
    int32_t state_stride, cols_stride;
    int32_t first, n_dst;
    int32_t n_tokens, n_heads;
};
static_assert(sizeof(test_gdp_read_params) == 8*sizeof(int32_t), "internal op params");

struct test_gdp_read_data {
    int t, s, heads, n_rs_seq, head;
    int64_t channels, n_hist, rows, total;
    std::vector<float> wq, wk, wv, conv, state;
    std::vector<int32_t> cols;
};

static test_gdp_read_data make_gdp_read_data(int t, int s, int heads, int n_rs_seq) {
    test_gdp_read_data d;
    d.t = t;
    d.s = s;
    d.heads = heads;
    d.n_rs_seq = n_rs_seq;
    d.head = 1;
    d.channels = (int64_t) heads*(GDP_D + GDP_R*(GDP_D + GDP_V));
    d.n_hist = GDP_CONV - 1 + (int64_t) n_rs_seq + 1;
    d.rows = s + 2;
    d.total = (int64_t) t*s;
    d.wq.resize(GDP_D*heads*d.total);
    d.wk.resize(GDP_D*heads*GDP_R*d.total);
    d.wv.resize(GDP_V*heads*GDP_R*d.total);
    d.conv.resize(GDP_CONV*d.channels);
    d.state.resize(d.channels*d.n_hist*d.rows);
    d.cols.resize((GDP_CONV - 1)*s);
    std::mt19937 rng(0x6c100 + t*17 + s*31 + heads);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    for (float & x : d.wq) x = dist(rng);
    for (float & x : d.wk) x = dist(rng);
    for (float & x : d.wv) x = dist(rng);
    for (float & x : d.conv) x = dist(rng);
    for (float & x : d.state) x = dist(rng);
    for (int seq = 0; seq < s; ++seq) {
        const int start = (2*seq + 1)%(d.n_hist - 2);
        for (int j = 0; j < GDP_CONV - 1; ++j) {
            d.cols[seq*(GDP_CONV - 1) + j] = start + j;
        }
    }
    return d;
}

struct test_gdp_read_graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_backend_buffer_t input_buffers[6] = {};
    ggml_gallocr_t alloc = nullptr;
    ggml_tensor * wq = nullptr, * wk = nullptr, * wv = nullptr, * conv = nullptr;
    ggml_tensor * state = nullptr, * cols = nullptr;
    ggml_tensor * op = nullptr, * q = nullptr, * k = nullptr, * v = nullptr;
};

static void mark_gdp_read_output(ggml_tensor * t) {
    while (t->view_src != nullptr) t = t->view_src;
    ggml_set_output(t);
}

static void free_gdp_read_graph(test_gdp_read_graph & g) {
    if (g.alloc != nullptr) ggml_gallocr_free(g.alloc);
    for (ggml_backend_buffer_t buffer : g.input_buffers) {
        if (buffer != nullptr) ggml_backend_buffer_free(buffer);
    }
    if (g.buffer != nullptr) ggml_backend_buffer_free(g.buffer);
    if (g.ctx != nullptr) ggml_free(g.ctx);
}

static bool init_gdp_read_graph(test_gdp_read_graph & g, ggml_backend_t backend, const test_gdp_read_data & d, bool new_op, bool use_gallocr = false) {
    ggml_init_params params = { ggml_tensor_overhead()*128 + ggml_graph_overhead(), nullptr, true };
    g.ctx = ggml_init(params);
    if (g.ctx == nullptr) return false;
    const int64_t t = d.t, s = d.s, h = d.heads, total = d.total;
    const int64_t channels = d.channels, n_hist = d.n_hist;
    g.wq = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, GDP_D*h, total);
    g.wk = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, GDP_D*h*GDP_R, total);
    g.wv = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, GDP_V*h*GDP_R, total);
    g.conv = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, GDP_CONV, channels);
    g.state = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, channels*n_hist, d.rows);
    g.cols = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, GDP_CONV - 1, s);
    g.gf = ggml_new_graph(g.ctx);

    const bool keep = t >= 2 && t <= (int64_t) d.n_rs_seq + 1;
    const int64_t n_dst = keep ? GDP_CONV - 1 + t : GDP_CONV - 1;
    const int64_t first = GDP_CONV - 1 + t - n_dst;
    if (new_op) {
        const int64_t part = GDP_D*h*GDP_R*t;
        const int64_t n_out = 3*part*s;
        ggml_tensor * args[] = { g.wq, g.wk, g.wv, g.conv, g.state, g.cols };
        g.op = ggml_custom_4d(g.ctx, GGML_TYPE_F32, n_out, 1, 1, 1, args, 6, nullptr, 1,
                const_cast<char *>("ggml_internal_gdp_read"));
        test_gdp_read_params p = {};
        p.state_stride = (int32_t) (g.state->nb[1]/sizeof(float));
        p.cols_stride = (int32_t) (g.cols->nb[1]/sizeof(int32_t));
        p.first = (int32_t) first;
        p.n_dst = (int32_t) n_dst;
        p.n_tokens = (int32_t) t;
        p.n_heads = (int32_t) h;
        memcpy(&g.op->op_params[GGML_INTERNAL_OP_PARAMS], &p, sizeof(p));
        const auto view = [&](int64_t offset) {
            return ggml_view_4d(g.ctx, g.op, GDP_D, h, t*GDP_R, s,
                    GDP_D*sizeof(float), GDP_D*h*sizeof(float), part*sizeof(float), offset*sizeof(float));
        };
        g.q = view(0);
        g.k = view(part*s);
        g.v = view(2*part*s);
        ggml_build_forward_expand(g.gf, g.q);
        ggml_build_forward_expand(g.gf, g.k);
        ggml_build_forward_expand(g.gf, g.v);
    } else {
        ggml_tensor * rows = ggml_view_2d(g.ctx, g.state, channels*n_hist, s, g.state->nb[1], d.head*g.state->nb[1]);
        ggml_tensor * hist = ggml_reshape_3d(g.ctx, rows, channels, n_hist, s);
        ggml_tensor * win = ggml_get_rows(g.ctx, hist, g.cols);
        ggml_tensor * qkv = ggml_concat(g.ctx, g.wq, g.wk, 0);
        qkv = ggml_concat(g.ctx, qkv, g.wv, 0);
        ggml_tensor * x = ggml_reshape_3d(g.ctx, qkv, channels, t, s);
        ggml_tensor * cat = ggml_concat(g.ctx, win, x, 1);
        ggml_tensor * conv_input = ggml_cont(g.ctx, ggml_transpose(g.ctx, cat));
        ggml_tensor * tail = ggml_view_3d(g.ctx, cat, channels, n_dst, s,
                cat->nb[1], cat->nb[2], (GDP_CONV - 1 + t - n_dst)*cat->nb[1]);
        ggml_tensor * hist_all = ggml_reshape_3d(g.ctx, g.state, channels, n_hist, d.rows);
        ggml_tensor * hist_dst = ggml_view_3d(g.ctx, hist_all, channels, n_dst, s,
                hist_all->nb[1], hist_all->nb[2], d.head*hist_all->nb[2]);
        ggml_tensor * store = ggml_cpy(g.ctx, tail, hist_dst);
        ggml_build_forward_expand(g.gf, store);
        ggml_tensor * mixed = ggml_silu(g.ctx, ggml_ssm_conv(g.ctx, conv_input, g.conv));
        const auto part = [&](int64_t offset, int64_t width, int64_t steps) {
            return ggml_view_4d(g.ctx, mixed, width, h, steps, total,
                    width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
        };
        g.q = ggml_scale(g.ctx, ggml_rms_norm(g.ctx, part(0, GDP_D, 1), 1e-6f/GDP_D), 1.0f/sqrtf((float) GDP_D));
        g.k = ggml_scale(g.ctx, ggml_rms_norm(g.ctx, part(h*GDP_D, GDP_D, GDP_R), 1e-6f/GDP_D), 1.0f/sqrtf((float) GDP_D));
        g.v = part(h*GDP_D*(1 + GDP_R), GDP_V, GDP_R);
        g.q = ggml_pad_ext(g.ctx, g.q, 0, 0, 0, 0, GDP_R - 1, 0, 0, 0);
        g.v = ggml_pad(g.ctx, g.v, GDP_D - GDP_V, 0, 0, 0);
        g.q = ggml_reshape_4d(g.ctx, g.q, GDP_D, h, t*GDP_R, s);
        g.k = ggml_reshape_4d(g.ctx, g.k, GDP_D, h, t*GDP_R, s);
        g.v = ggml_reshape_4d(g.ctx, g.v, GDP_D, h, t*GDP_R, s);
        ggml_build_forward_expand(g.gf, g.q);
        ggml_build_forward_expand(g.gf, g.k);
        ggml_build_forward_expand(g.gf, g.v);
    }

    for (ggml_tensor * input : { g.wq, g.wk, g.wv, g.conv, g.state, g.cols }) {
        ggml_set_input(input);
    }
    for (ggml_tensor * output : { g.q, g.k, g.v, g.state }) {
        mark_gdp_read_output(output);
    }
    if (new_op) {
        mark_gdp_read_output(g.op);
    }
    if (use_gallocr) {
        ggml_tensor * inputs[6] = { g.wq, g.wk, g.wv, g.conv, g.state, g.cols };
        for (int i = 0; i < 6; ++i) {
            g.input_buffers[i] = ggml_backend_alloc_buffer(backend, ggml_nbytes(inputs[i]));
            if (g.input_buffers[i] == nullptr ||
                    ggml_backend_tensor_alloc(g.input_buffers[i], inputs[i], ggml_backend_buffer_get_base(g.input_buffers[i])) != GGML_STATUS_SUCCESS) {
                return false;
            }
        }
        g.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (g.alloc == nullptr || !ggml_gallocr_alloc_graph(g.alloc, g.gf)) return false;
    } else {
        g.buffer = ggml_backend_alloc_ctx_tensors(g.ctx, backend);
        if (g.buffer == nullptr) return false;
    }
    if (new_op) {
        test_gdp_read_params p;
        memcpy(&p, &g.op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(p));
        p.hist = (int64_t) (intptr_t) ((const char *) g.state->data + d.head*g.state->nb[1]);
        memcpy(&g.op->op_params[GGML_INTERNAL_OP_PARAMS], &p, sizeof(p));
    }
    ggml_backend_tensor_set(g.wq, d.wq.data(), 0, ggml_nbytes(g.wq));
    ggml_backend_tensor_set(g.wk, d.wk.data(), 0, ggml_nbytes(g.wk));
    ggml_backend_tensor_set(g.wv, d.wv.data(), 0, ggml_nbytes(g.wv));
    ggml_backend_tensor_set(g.conv, d.conv.data(), 0, ggml_nbytes(g.conv));
    ggml_backend_tensor_set(g.state, d.state.data(), 0, ggml_nbytes(g.state));
    ggml_backend_tensor_set(g.cols, d.cols.data(), 0, ggml_nbytes(g.cols));
    return true;
}

static bool compute_gdp_read_graph(test_gdp_read_graph & g, ggml_backend_t backend) {
    if (ggml_backend_graph_compute(backend, g.gf) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_synchronize(backend);
    return true;
}

static int different_gdp_read_values(const ggml_tensor * a, const ggml_tensor * b, ggml_backend_t backend, double & max_abs) {
    const int64_t n = ggml_nelements(a);
    std::vector<float> x(n), y(n);
    ggml_backend_tensor_get(a, x.data(), 0, n*sizeof(float));
    ggml_backend_tensor_get(b, y.data(), 0, n*sizeof(float));
    int different = 0;
    max_abs = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        if (memcmp(&x[i], &y[i], sizeof(float)) != 0) {
            ++different;
            max_abs = std::max(max_abs, (double) std::fabs(x[i] - y[i]));
        }
    }
    GGML_UNUSED(backend);
    return different;
}

static double time_gdp_read_graph(test_gdp_read_graph & g, ggml_backend_t backend, int runs) {
    std::vector<double> samples;
    for (int i = 0; i < runs + 2; ++i) {
        const auto begin = std::chrono::steady_clock::now();
        if (!compute_gdp_read_graph(g, backend)) return -1.0;
        const auto end = std::chrono::steady_clock::now();
        if (i >= 2) samples.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size()/2];
}

static bool gdp_read_case(ggml_backend_t backend, ggml_backend_dev_t dev, int t, int s, int heads, int n_rs_seq,
        bool benchmark, int runs) {
    test_gdp_read_data d = make_gdp_read_data(t, s, heads, n_rs_seq);
    if (benchmark) {
        test_gdp_read_graph graph;
        if (!init_gdp_read_graph(graph, backend, d, false, true)) {
            free_gdp_read_graph(graph);
            return false;
        }
        size_t free_bytes = 0, total_bytes = 0;
        ggml_backend_dev_memory(dev, &free_bytes, &total_bytes);
        const double old_used = graph.alloc != nullptr ? ggml_gallocr_get_buffer_size(graph.alloc, 0)/1048576.0
            : graph.buffer != nullptr ? ggml_backend_buffer_get_size(graph.buffer)/1048576.0 : 0.0;
        const double old_ms = time_gdp_read_graph(graph, backend, runs);
        free_gdp_read_graph(graph);
        if (!init_gdp_read_graph(graph, backend, d, true, true)) {
            free_gdp_read_graph(graph);
            return false;
        }
        ggml_backend_dev_memory(dev, &free_bytes, &total_bytes);
        const double new_used = graph.alloc != nullptr ? ggml_gallocr_get_buffer_size(graph.alloc, 0)/1048576.0
            : graph.buffer != nullptr ? ggml_backend_buffer_get_size(graph.buffer)/1048576.0 : 0.0;
        if (!ggml_backend_supports_op(backend, graph.op)) {
            std::printf("gdp read unsupported t=%d s=%d heads=%d\n", t, s, heads);
            free_gdp_read_graph(graph);
            return false;
        }
        const double new_ms = time_gdp_read_graph(graph, backend, runs);
        free_gdp_read_graph(graph);
        ggml_backend_dev_memory(dev, &free_bytes, &total_bytes);
        std::printf("gdp read benchmark t=%d s=%d heads=%d old_ms=%.3f new_ms=%.3f runs=%d old_buffer_MiB=%.2f new_buffer_MiB=%.2f free_MiB=%.2f\n",
                t, s, heads, old_ms, new_ms, runs, old_used, new_used, free_bytes/1048576.0);
        return old_ms >= 0.0 && new_ms >= 0.0;
    }

    test_gdp_read_graph old_graph, new_graph;
    const bool use_gallocr = getenv("Z6_GALLOCR") != nullptr;
    if (!init_gdp_read_graph(old_graph, backend, d, false, use_gallocr) || !init_gdp_read_graph(new_graph, backend, d, true, use_gallocr)) {
        free_gdp_read_graph(old_graph);
        free_gdp_read_graph(new_graph);
        return false;
    }
    if (!ggml_backend_supports_op(backend, new_graph.op)) {
        std::printf("gdp read unsupported t=%d s=%d heads=%d\n", t, s, heads);
        free_gdp_read_graph(old_graph);
        free_gdp_read_graph(new_graph);
        return false;
    }
    bool ok = compute_gdp_read_graph(old_graph, backend) && compute_gdp_read_graph(new_graph, backend);
    if (ok) {
        double max_q = 0.0, max_k = 0.0, max_v = 0.0, max_state = 0.0;
        const int dq = different_gdp_read_values(old_graph.q, new_graph.q, backend, max_q);
        const int dk = different_gdp_read_values(old_graph.k, new_graph.k, backend, max_k);
        const int dv = different_gdp_read_values(old_graph.v, new_graph.v, backend, max_v);
        const int ds = different_gdp_read_values(old_graph.state, new_graph.state, backend, max_state);
        const bool keep = t >= 2 && t <= n_rs_seq + 1;
        std::printf("gdp read t=%d s=%d heads=%d keep=%d different q=%d k=%d v=%d state=%d max_abs=%.9g\n",
                t, s, heads, keep, dq, dk, dv, ds, std::max({max_q, max_k, max_v, max_state}));
        ok = dq == 0 && dk == 0 && dv == 0 && ds == 0;
    }
    free_gdp_read_graph(old_graph);
    free_gdp_read_graph(new_graph);
    return ok;
}

static int gdp_read_main(int argc, char ** argv) {
    const bool benchmark = argc > 2 && std::strcmp(argv[2], "bench") == 0;
    ggml_backend_load_all();
    int failures = 0, runs = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (backend == nullptr) continue;
        std::printf("%s\n", ggml_backend_dev_name(dev));
        if (benchmark) {
            if (argc < 4) return 2;
            const int t = std::atoi(argv[3]);
            const int n_runs = argc > 4 ? std::atoi(argv[4]) : 20;
            if (t <= 4 || n_runs <= 0) return 2;
            ++runs;
            failures += !gdp_read_case(backend, dev, t, 1, 24, 2, true, n_runs);
        } else {
            std::vector<int> cases;
            for (int j = 2; j < argc; ++j) cases.push_back(std::atoi(argv[j]));
            if (cases.empty()) cases = { 5, 37, 511, 1000, 1024, 2048 };
            for (int t : cases) {
                const int n_seq = t == 5 || t == 1024 ? 2 : 1;
                for (int seq = 1; seq <= n_seq; ++seq) {
                    ++runs;
                    failures += !gdp_read_case(backend, dev, t, seq, 2, t == 5 ? 4 : 2, false, 0);
                }
            }
            if (cases.size() == 1 && cases[0] == 5) {
                ++runs;
                failures += !gdp_read_case(backend, dev, 5, 1, 2, 2, false, 0);
            }
        }
        ggml_backend_free(backend);
    }
    std::printf("%d runs, %d failures\n", runs, failures);
    return failures == 0 && runs > 0 ? 0 : 1;
}

// Z6 (L100): closing of the delta-net output, against the separate ops of the original graph
struct test_gdp_close_data {
    int t, s, heads;
    int64_t total;
    std::vector<float> gdn, wg, norm;
};

static test_gdp_close_data make_gdp_close_data(int t, int s, int heads) {
    test_gdp_close_data d;
    d.t = t;
    d.s = s;
    d.heads = heads;
    d.total = (int64_t) t*s;
    d.gdn.resize(GDP_D*heads*GDP_R*d.total);
    d.wg.resize(GDP_V*heads*d.total);
    d.norm.resize(GDP_V*heads);
    std::mt19937 rng(0x6c200 + t*17 + s*31 + heads);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    for (float & x : d.gdn) x = dist(rng);
    for (float & x : d.wg) x = dist(rng);
    for (float & x : d.norm) x = dist(rng);
    return d;
}

struct test_gdp_close_graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_backend_buffer_t input_buffers[3] = {};
    ggml_gallocr_t alloc = nullptr;
    ggml_tensor * gdn = nullptr, * x = nullptr, * wg = nullptr, * norm = nullptr;
    ggml_tensor * op = nullptr, * out = nullptr;
};

static void free_gdp_close_graph(test_gdp_close_graph & g) {
    if (g.alloc != nullptr) ggml_gallocr_free(g.alloc);
    for (ggml_backend_buffer_t buffer : g.input_buffers) {
        if (buffer != nullptr) ggml_backend_buffer_free(buffer);
    }
    if (g.buffer != nullptr) ggml_backend_buffer_free(g.buffer);
    if (g.ctx != nullptr) ggml_free(g.ctx);
}

static bool init_gdp_close_graph(test_gdp_close_graph & g, ggml_backend_t backend, const test_gdp_close_data & d, bool new_op,
        bool use_gallocr = false) {
    ggml_init_params params = { ggml_tensor_overhead()*128 + ggml_graph_overhead(), nullptr, true };
    g.ctx = ggml_init(params);
    if (g.ctx == nullptr) return false;
    const int64_t t = d.t, s = d.s, h = d.heads, total = d.total;
    g.gdn = ggml_new_tensor_4d(g.ctx, GGML_TYPE_F32, GDP_D, h, GDP_R*t, s);
    g.x = ggml_view_3d(g.ctx, g.gdn, GDP_V, h, total, g.gdn->nb[1], GDP_R*g.gdn->nb[2], (GDP_R - 1)*g.gdn->nb[2]);
    g.wg = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, GDP_V*h, total);
    g.norm = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, GDP_V*h);
    g.gf = ggml_new_graph(g.ctx);
    const float eps = 1e-6f;
    if (new_op) {
        ggml_tensor * args[] = { g.x, g.wg, g.norm };
        g.op = ggml_custom_4d(g.ctx, GGML_TYPE_F32, GDP_V*h*total, 1, 1, 1, args, 3, nullptr, 1,
                const_cast<char *>("ggml_internal_gdp_close"));
        memcpy(&g.op->op_params[GGML_INTERNAL_OP_PARAMS], &eps, sizeof(eps));
        g.out = ggml_view_2d(g.ctx, g.op, GDP_V*h, total, GDP_V*h*sizeof(float), 0);
    } else {
        auto * cont = ggml_cont_2d(g.ctx, g.x, GDP_V*h, total);
        auto * gated = ggml_mul(g.ctx, cont, ggml_silu(g.ctx, g.wg));
        auto * rms = ggml_rms_norm(g.ctx, ggml_reshape_3d(g.ctx, gated, GDP_V, h, total), eps);
        g.out = ggml_mul(g.ctx, ggml_reshape_2d(g.ctx, rms, GDP_V*h, total), g.norm);
    }
    ggml_build_forward_expand(g.gf, g.out);
    for (ggml_tensor * input : { g.gdn, g.wg, g.norm }) {
        ggml_set_input(input);
    }
    mark_gdp_read_output(g.out);
    if (use_gallocr) {
        ggml_tensor * inputs[3] = { g.gdn, g.wg, g.norm };
        for (int i = 0; i < 3; ++i) {
            g.input_buffers[i] = ggml_backend_alloc_buffer(backend, ggml_nbytes(inputs[i]));
            if (g.input_buffers[i] == nullptr ||
                    ggml_backend_tensor_alloc(g.input_buffers[i], inputs[i], ggml_backend_buffer_get_base(g.input_buffers[i])) != GGML_STATUS_SUCCESS) {
                return false;
            }
        }
        g.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (g.alloc == nullptr || !ggml_gallocr_alloc_graph(g.alloc, g.gf)) return false;
    } else {
        g.buffer = ggml_backend_alloc_ctx_tensors(g.ctx, backend);
        if (g.buffer == nullptr) return false;
    }
    ggml_backend_tensor_set(g.gdn, d.gdn.data(), 0, ggml_nbytes(g.gdn));
    ggml_backend_tensor_set(g.wg, d.wg.data(), 0, ggml_nbytes(g.wg));
    ggml_backend_tensor_set(g.norm, d.norm.data(), 0, ggml_nbytes(g.norm));
    return true;
}

static bool compute_gdp_close_graph(test_gdp_close_graph & g, ggml_backend_t backend) {
    if (ggml_backend_graph_compute(backend, g.gf) != GGML_STATUS_SUCCESS) return false;
    ggml_backend_synchronize(backend);
    return true;
}

static double time_gdp_close_graph(test_gdp_close_graph & g, ggml_backend_t backend, int runs) {
    std::vector<double> samples;
    for (int i = 0; i < runs + 2; ++i) {
        const auto begin = std::chrono::steady_clock::now();
        if (!compute_gdp_close_graph(g, backend)) return -1.0;
        const auto end = std::chrono::steady_clock::now();
        if (i >= 2) samples.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size()/2];
}

static bool gdp_close_case(ggml_backend_t backend, ggml_backend_dev_t dev, int t, int s, int heads, bool benchmark, int runs) {
    test_gdp_close_data d = make_gdp_close_data(t, s, heads);
    if (benchmark) {
        test_gdp_close_graph graph;
        if (!init_gdp_close_graph(graph, backend, d, false, true)) {
            free_gdp_close_graph(graph);
            return false;
        }
        const double old_used = graph.alloc != nullptr ? ggml_gallocr_get_buffer_size(graph.alloc, 0)/1048576.0 : 0.0;
        const double old_ms = time_gdp_close_graph(graph, backend, runs);
        free_gdp_close_graph(graph);
        if (!init_gdp_close_graph(graph, backend, d, true, true)) {
            free_gdp_close_graph(graph);
            return false;
        }
        const double new_used = graph.alloc != nullptr ? ggml_gallocr_get_buffer_size(graph.alloc, 0)/1048576.0 : 0.0;
        if (!ggml_backend_supports_op(backend, graph.op)) {
            free_gdp_close_graph(graph);
            return false;
        }
        const double new_ms = time_gdp_close_graph(graph, backend, runs);
        free_gdp_close_graph(graph);
        size_t free_bytes = 0, total_bytes = 0;
        ggml_backend_dev_memory(dev, &free_bytes, &total_bytes);
        std::printf("gdp close benchmark t=%d s=%d heads=%d old_ms=%.3f new_ms=%.3f runs=%d old_buffer_MiB=%.2f new_buffer_MiB=%.2f free_MiB=%.2f\n",
                t, s, heads, old_ms, new_ms, runs, old_used, new_used, free_bytes/1048576.0);
        return old_ms >= 0.0 && new_ms >= 0.0;
    }

    test_gdp_close_graph old_graph, new_graph;
    const bool use_gallocr = getenv("Z6_GALLOCR") != nullptr;
    if (!init_gdp_close_graph(old_graph, backend, d, false, use_gallocr) ||
            !init_gdp_close_graph(new_graph, backend, d, true, use_gallocr)) {
        free_gdp_close_graph(old_graph);
        free_gdp_close_graph(new_graph);
        return false;
    }
    if (!ggml_backend_supports_op(backend, new_graph.op)) {
        std::printf("gdp close unsupported t=%d s=%d heads=%d\n", t, s, heads);
        free_gdp_close_graph(old_graph);
        free_gdp_close_graph(new_graph);
        return false;
    }
    const bool old_ok = compute_gdp_close_graph(old_graph, backend);
    const bool new_ok = old_ok && compute_gdp_close_graph(new_graph, backend);
    bool ok = old_ok && new_ok;
    if (ok) {
        double max_abs = 0.0;
        const int different = different_gdp_read_values(old_graph.out, new_graph.out, backend, max_abs);
        std::printf("gdp close t=%d s=%d heads=%d different=%d max_abs=%.9g\n", t, s, heads, different, max_abs);
        ok = different == 0;
    }
    free_gdp_close_graph(old_graph);
    free_gdp_close_graph(new_graph);
    return ok;
}

static int gdp_close_main(int argc, char ** argv) {
    const bool benchmark = argc > 2 && std::strcmp(argv[2], "bench") == 0;
    ggml_backend_load_all();
    int failures = 0, runs = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (backend == nullptr) continue;
        std::printf("%s\n", ggml_backend_dev_name(dev));
        if (benchmark) {
            if (argc < 4) return 2;
            const int t = std::atoi(argv[3]);
            const int n_runs = argc > 4 ? std::atoi(argv[4]) : 20;
            if (t <= 0 || n_runs <= 0) return 2;
            ++runs;
            failures += !gdp_close_case(backend, dev, t, 1, 24, true, n_runs);
        } else {
            std::vector<int> cases;
            for (int j = 2; j < argc; ++j) cases.push_back(std::atoi(argv[j]));
            if (cases.empty()) cases = { 5, 37, 511, 1000, 1024, 2048 };
            for (int t : cases) {
                const int n_seq = t == 5 || t == 1024 ? 2 : 1;
                for (int seq = 1; seq <= n_seq; ++seq) {
                    ++runs;
                    failures += !gdp_close_case(backend, dev, t, seq, 2, false, 0);
                }
            }
        }
        ggml_backend_free(backend);
    }
    std::printf("%d runs, %d failures\n", runs, failures);
    return failures == 0 && runs > 0 ? 0 : 1;
}

int main(int argc, char ** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--gdp-close") == 0) {
        return gdp_close_main(argc, argv);
    }
    if (argc > 1 && std::strcmp(argv[1], "--gdp-read") == 0) {
        return gdp_read_main(argc, argv);
    }
    if (argc > 1 && (std::strcmp(argv[1], "--delta-hash") == 0 || std::strcmp(argv[1], "--delta-check") == 0 || std::strcmp(argv[1], "--delta-bench") == 0)) {
        return delta_main(argc, argv);
    }
    const char * mode_env = getenv("LLAMA_Z6_INDICE_LETTURA");
    const int mode = mode_env && mode_env[0] == '2' && mode_env[1] == '\0' ? 2 : 1;
    if (!mode_env) {
        setenv("LLAMA_Z6_INDICE_LETTURA", "1", 1);
    }
    ggml_backend_load_all();

    const bool quick = argc > 1 && std::strcmp(argv[1], "--quick") == 0;
    const bool old_large = argc > 1 && std::strcmp(argv[1], "--old-large") == 0;
    const bool old_tokens = argc > 1 && std::strcmp(argv[1], "--old-tokens") == 0;
    const bool large = old_large || (argc > 1 && std::strcmp(argv[1], "--large") == 0);
    const bool tokens = old_tokens || (argc > 1 && std::strcmp(argv[1], "--tokens") == 0);
    const bool old = argc > 1 && std::strcmp(argv[1], "--old") == 0;
    const bool old_bench = argc > 1 && std::strcmp(argv[1], "--old-bench") == 0;
    const bool old_path = old || old_bench || old_large || old_tokens;
    const bool sched_bench = argc > 1 && std::strcmp(argv[1], "--sched-bench") == 0;
    const bool bench = old_bench || sched_bench || (argc > 1 && std::strcmp(argv[1], "--bench") == 0);
    if (bench && argc < 5) {
        std::fprintf(stderr, "usage: %s --bench|--sched-bench|--old-bench n_kv n_tok runs\n", argv[0]);
        return 2;
    }
    const int bench_kv = bench ? atoi(argv[2]) : 0;
    const int bench_tok = bench ? atoi(argv[3]) : 0;
    const int bench_runs = bench ? atoi(argv[4]) : 0;
    if (bench && (bench_kv <= 0 || bench_tok <= 0 || bench_runs <= 0)) {
        return 2;
    }

    int failures = 0;
    int runs = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            continue;
        }
        std::printf("%s\n", ggml_backend_dev_name(dev));
        if (bench) {
            ++runs;
            if (!run_case(backend, dev, bench_kv, bench_tok, false, false, false, true, bench_runs, sched_bench, old_path, mode)) {
                ++failures;
            }
        } else {
            const std::vector<case_def> quick_cases = {
                { 4096, 5, false, false, false },
                { 4096, 5, false, true, false },
            };
            const std::vector<case_def> full_cases = {
                { 4096, 5, false, false, false },
                { 32768, 5, true, false, false },
                { 4096, 5, false, true, false },
                { 4096, 17, false, false, true },
                { 4096, 37, false, false, false },
                { 4096, 129, false, false, false },
                { 4096, 511, false, false, false },
                { 4096, 1000, false, false, false },
                { 32768, 129, true, false, false },
                { 32768, 17, false, false, false },
            };
            const std::vector<case_def> large_cases = {
                { 100352, 17, false, false, false },
                { 196608, 17, false, false, false },
                { 100352, 101, false, false, false },
            };
            const std::vector<case_def> token_cases = {
                { 4096, 1024, false, false, false },
            };
            const std::vector<case_def> & cases = quick ? quick_cases : large ? large_cases : tokens ? token_cases : full_cases;
            for (const case_def & c : cases) {
                ++runs;
                if (!run_case(backend, dev, c.n_kv, c.n_tok, c.list && !old_path, c.zero, c.few_visible, false, 20, false, old_path, mode)) {
                    ++failures;
                }
            }
        }
        ggml_backend_free(backend);
    }
    std::printf("%d runs, %d failures\n", runs, failures);
    return failures == 0 ? 0 : 1;
}
