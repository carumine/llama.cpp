// Z6 (L95): indexer pick with many tokens, against a host reference

#include "ggml.h"
#include "ggml-backend.h"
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

int main(int argc, char ** argv) {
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
