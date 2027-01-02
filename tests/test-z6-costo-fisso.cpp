#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"
#include "sampling.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr size_t tensor_bytes = 1024*1024;
constexpr size_t tensors_per_device = 32;

struct device_state {
    ggml_backend_dev_t dev = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    std::vector<ggml_tensor *> tensors;
    std::vector<size_t> offsets;
    std::vector<size_t> sizes;
    std::vector<size_t> data_offsets;
    std::vector<uint8_t> expected;

    ~device_state() {
        if (buffer) {
            ggml_backend_buffer_free(buffer);
        }
        if (ctx) {
            ggml_free(ctx);
        }
        if (backend) {
            ggml_backend_free(backend);
        }
    }
};

bool init_device(ggml_backend_dev_t dev, device_state & state) {
    state.dev = dev;
    state.backend = ggml_backend_dev_init(dev, nullptr);
    if (!state.backend) {
        return false;
    }

    ggml_init_params params = { ggml_tensor_overhead()*tensors_per_device + ggml_graph_overhead(), nullptr, true };
    state.ctx = ggml_init(params);
    if (!state.ctx) {
        return false;
    }
    for (size_t i = 0; i < tensors_per_device; ++i) {
        state.tensors.push_back(ggml_new_tensor_1d(state.ctx, GGML_TYPE_I8, tensor_bytes));
        ggml_set_input(state.tensors.back());
        state.offsets.push_back(0);
        state.sizes.push_back(tensor_bytes);
        state.data_offsets.push_back(i*tensor_bytes);
    }
    state.buffer = ggml_backend_alloc_ctx_tensors(state.ctx, state.backend);
    if (!state.buffer) {
        return false;
    }

    state.expected.resize(tensors_per_device*tensor_bytes);
    std::vector<uint8_t> host(tensor_bytes);
    for (size_t i = 0; i < state.tensors.size(); ++i) {
        for (size_t j = 0; j < tensor_bytes; ++j) {
            host[j] = (uint8_t) (i*31 + j*17);
        }
        ggml_backend_tensor_set(state.tensors[i], host.data(), 0, tensor_bytes);
        std::memcpy(state.expected.data() + i*tensor_bytes, host.data(), tensor_bytes);
    }
    return true;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size()/2];
}

int benchmark(int rounds, int iterations) {
    std::vector<device_state> states;
    states.reserve(2);
    for (size_t i = 0; i < ggml_backend_dev_count() && states.size() < 2; ++i) {
        auto * dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        states.emplace_back();
        if (!init_device(dev, states.back())) {
            std::fprintf(stderr, "failed to initialize %s\n", ggml_backend_dev_name(dev));
            return 1;
        }
    }
    if (states.empty()) {
        std::fprintf(stderr, "no GPU backend found; benchmark skipped\n");
        return 0;
    }

    size_t total_bytes = 0;
    for (const auto & state : states) {
        total_bytes += state.expected.size();
    }
    size_t byte_mismatches = 0;

    auto run_iteration = [&](bool check) {
        for (auto & state : states) {
            common_state_data data;
            data.resize(state.expected.size());
            ggml_backend_tensor_get_n(state.tensors.data(), data.data(), state.offsets.data(),
                    state.sizes.data(), state.data_offsets.data(), state.tensors.size());
            if (check && !std::equal(data.begin(), data.end(), state.expected.begin())) {
                ++byte_mismatches;
                std::fprintf(stderr, "checkpoint bytes differ on %s\n", ggml_backend_dev_name(state.dev));
                return false;
            }
        }
        return true;
    };

    auto run_restore = [&]() {
        for (auto & state : states) {
            common_state_data data;
            data.resize(state.expected.size());
            std::memcpy(data.data(), state.expected.data(), state.expected.size());
            ggml_backend_tensor_set_n(state.tensors.data(), data.data(), state.offsets.data(),
                    state.sizes.data(), state.data_offsets.data(), state.tensors.size());
            common_state_data check;
            check.resize(state.expected.size());
            ggml_backend_tensor_get_n(state.tensors.data(), check.data(), state.offsets.data(),
                    state.sizes.data(), state.data_offsets.data(), state.tensors.size());
            if (!std::equal(check.begin(), check.end(), state.expected.begin())) {
                ++byte_mismatches;
                std::fprintf(stderr, "restore bytes differ on %s\n", ggml_backend_dev_name(state.dev));
                return false;
            }
        }
        return true;
    };
    if (!run_restore()) {
        return 1;
    }

    auto run_unpooled = [&]() {
        for (auto & state : states) {
            std::vector<uint8_t> data(state.expected.size());
            ggml_backend_tensor_get_n(state.tensors.data(), data.data(), state.offsets.data(),
                    state.sizes.data(), state.data_offsets.data(), state.tensors.size());
            if (!std::equal(data.begin(), data.end(), state.expected.begin())) {
                ++byte_mismatches;
                std::fprintf(stderr, "unpooled checkpoint bytes differ on %s\n", ggml_backend_dev_name(state.dev));
                return false;
            }
            std::memcpy(data.data(), state.expected.data(), state.expected.size());
            ggml_backend_tensor_set_n(state.tensors.data(), data.data(), state.offsets.data(),
                    state.sizes.data(), state.data_offsets.data(), state.tensors.size());
            std::vector<uint8_t> check(state.expected.size());
            ggml_backend_tensor_get_n(state.tensors.data(), check.data(), state.offsets.data(),
                    state.sizes.data(), state.data_offsets.data(), state.tensors.size());
            if (!std::equal(check.begin(), check.end(), state.expected.begin())) {
                ++byte_mismatches;
                std::fprintf(stderr, "unpooled restore bytes differ on %s\n", ggml_backend_dev_name(state.dev));
                return false;
            }
        }
        return true;
    };
    if (!run_unpooled()) {
        return 1;
    }

    for (int i = 0; i < 3; ++i) {
        if (!run_iteration(true)) {
            return 1;
        }
    }

    struct benchmark_timing {
        double alloc = 0.0;
        double copy = 0.0;
        double free = 0.0;
    };
    auto run_timed_iteration = [&](benchmark_timing & timing) {
        for (auto & state : states) {
            std::chrono::steady_clock::time_point copy_end;
            {
                common_state_data data;
                const auto alloc_begin = std::chrono::steady_clock::now();
                data.resize(state.expected.size());
                const auto alloc_end = std::chrono::steady_clock::now();
                timing.alloc += std::chrono::duration<double, std::milli>(alloc_end - alloc_begin).count();
                ggml_backend_tensor_get_n(state.tensors.data(), data.data(), state.offsets.data(),
                        state.sizes.data(), state.data_offsets.data(), state.tensors.size());
                copy_end = std::chrono::steady_clock::now();
                timing.copy += std::chrono::duration<double, std::milli>(copy_end - alloc_end).count();
            }
            const auto free_end = std::chrono::steady_clock::now();
            timing.free += std::chrono::duration<double, std::milli>(free_end - copy_end).count();
        }
    };

    std::vector<double> all_samples;
    std::vector<double> alloc_samples;
    std::vector<double> copy_samples;
    std::vector<double> free_samples;
    all_samples.reserve((size_t) rounds*iterations);
    alloc_samples.reserve((size_t) rounds*iterations);
    copy_samples.reserve((size_t) rounds*iterations);
    free_samples.reserve((size_t) rounds*iterations);
    for (int round = 0; round < rounds; ++round) {
        std::vector<double> samples;
        samples.reserve(iterations);
        for (int i = 0; i < iterations; ++i) {
            benchmark_timing timing;
            run_timed_iteration(timing);
            const double ms = timing.alloc + timing.copy + timing.free;
            samples.push_back(ms);
            all_samples.push_back(ms);
            alloc_samples.push_back(timing.alloc);
            copy_samples.push_back(timing.copy);
            free_samples.push_back(timing.free);
        }
        if (!run_iteration(true)) {
            return 1;
        }
        std::printf("round=%d median_ms=%.3f\n", round, median(samples));
    }
    std::printf("benchmark devices=%zu tensors=%zu bytes=%zu rounds=%d iterations=%d median_ms=%.3f alloc_ms=%.3f copy_ms=%.3f free_ms=%.3f\n",
            states.size(), states.size()*tensors_per_device, total_bytes, rounds, iterations,
            median(all_samples), median(alloc_samples), median(copy_samples), median(free_samples));
    std::printf("byte_mismatches=%zu\n", byte_mismatches);
    return 0;
}

int test_lifecycle() {
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * cur = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(cur);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            dev = cur;
            break;
        }
    }
    if (!dev) {
        std::fprintf(stderr, "lifecycle: no GPU backend found; skipped\n");
        return 0;
    }

    for (int cycle = 0; cycle < 2; ++cycle) {
        auto * backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            return 1;
        }
        auto checkpoint = std::make_shared<common_prompt_checkpoint>();
        checkpoint->data_tgt.resize(1024*1024);
        checkpoint->data_tgt[0] = (uint8_t) cycle;
        std::shared_ptr<common_prompt_checkpoint> keep = checkpoint;
        {
            common_state_data released;
            released.resize(1024*1024);
        }
        ggml_backend_free(backend);
        checkpoint.reset();

        backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            return 1;
        }
        {
            common_state_data fresh;
            fresh.resize(1024*1024);
            fresh[0] = 1;
        }
        ggml_backend_free(backend);
        keep.reset();
    }
    std::printf("lifecycle open_close=2 shared_ptr=ok\n");
    return 0;
}

llama_tokens make_prompt(size_t n, int n_vocab, uint32_t seed) {
    std::mt19937 rng(seed);
    llama_tokens result;
    result.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (i % 997 == 996) {
            result.push_back(LLAMA_TOKEN_NULL);
            continue;
        }
        llama_token id = i % 11 == 0 && !result.empty() && result.back() != LLAMA_TOKEN_NULL ?
            result.back() : (llama_token) (rng() % (uint32_t) n_vocab);
        if (id == LLAMA_TOKEN_NULL) {
            id = 0;
        }
        result.push_back(id);
    }
    return result;
}

void accept_full(common_sampler * sampler, const llama_tokens & tokens) {
    for (const llama_token id : tokens) {
        if (id != LLAMA_TOKEN_NULL) {
            common_sampler_accept(sampler, id, false);
        }
    }
}

bool compare_samplers(common_sampler * full, common_sampler * short_replay, int n_vocab) {
    if (common_sampler_last(full) != common_sampler_last(short_replay)) {
        std::fprintf(stderr, "sampler last token differs\n");
        return false;
    }

    std::vector<llama_token_data> a(n_vocab), b(n_vocab);
    for (int i = 0; i < n_vocab; ++i) {
        const float logit = (float) ((i*37)%101 - 50)*0.03f;
        a[i] = { i, logit, 1.0f/n_vocab };
        b[i] = a[i];
    }
    llama_token_data_array a_p = { a.data(), a.size(), -1, false };
    llama_token_data_array b_p = { b.data(), b.size(), -1, false };
    llama_sampler_apply(common_sampler_get(full), &a_p);
    llama_sampler_apply(common_sampler_get(short_replay), &b_p);
    if (a_p.selected != b_p.selected) {
        std::fprintf(stderr, "sampler selected token differs: %lld vs %lld\n", (long long) a_p.selected, (long long) b_p.selected);
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].id != b[i].id || a[i].logit != b[i].logit || a[i].p != b[i].p) {
            std::fprintf(stderr, "sampler candidate %zu differs\n", i);
            return false;
        }
    }
    return true;
}

bool check_sampler_case(common_sampler * full, common_sampler * short_replay,
        const llama_tokens & tokens, int n_vocab, bool expect_short, const char * label) {
    common_sampler_reset(full);
    common_sampler_reset(short_replay);

    const auto full_begin = std::chrono::steady_clock::now();
    accept_full(full, tokens);
    const auto full_end = std::chrono::steady_clock::now();

    size_t n_replayed = 0;
    const auto short_begin = std::chrono::steady_clock::now();
    const bool is_short = common_sampler_replay_prompt(short_replay, tokens, n_replayed);
    const auto short_end = std::chrono::steady_clock::now();
    if (is_short != expect_short) {
        std::fprintf(stderr, "%s: unexpected replay path %d, expected %d\n", label, is_short, expect_short);
        return false;
    }
    if (!is_short) {
        accept_full(short_replay, tokens);
    }
    if (!compare_samplers(full, short_replay, n_vocab)) {
        return false;
    }
    if (tokens.size() == 300000) {
        std::printf("sampler %s n=300000 full_ms=%.3f short_ms=%.3f replayed=%zu\n", label,
                std::chrono::duration<double, std::milli>(full_end - full_begin).count(),
                std::chrono::duration<double, std::milli>(short_end - short_begin).count(), n_replayed);
    }
    return true;
}

bool check_fallback_case(common_sampler * sampler, const llama_tokens & tokens, int n_vocab, const char * label) {
    common_sampler_reset(sampler);
    accept_full(sampler, tokens);
    common_sampler_ptr reference(common_sampler_clone(sampler));
    if (!reference) {
        return false;
    }

    common_sampler_reset(sampler);
    size_t n_replayed = 0;
    if (common_sampler_replay_prompt(sampler, tokens, n_replayed)) {
        std::fprintf(stderr, "%s: fallback was not used\n", label);
        return false;
    }
    accept_full(sampler, tokens);
    return compare_samplers(reference.get(), sampler, n_vocab);
}

int test_sampler(const char * vocab_file) {
    auto model_params = llama_model_default_params();
    model_params.vocab_only = true;
    llama_model * model = llama_model_load_from_file(vocab_file, model_params);
    if (!model) {
        std::fprintf(stderr, "failed to load vocab %s\n", vocab_file);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    common_params_sampling base;
    base.seed = 12345;
    base.no_perf = true;
    base.anticopia = 0;
    base.backend_sampling = false;
    base.temp = 0.8f;
    base.top_k = 40;
    base.min_p = 0.05f;
    base.penalty_last_n = 64;
    base.penalty_repeat = 1.05f;
    base.penalty_freq = 0.01f;
    base.penalty_present = 0.02f;
    base.dry_multiplier = 0.1f;
    base.dry_base = 1.75f;
    base.dry_allowed_length = 2;
    base.dry_penalty_last_n = 64;

    auto make_sampler = [&](const common_params_sampling & params) {
        auto copy = params;
        return common_sampler_ptr(common_sampler_init(model, copy));
    };

    try {
        auto full = make_sampler(base);
        auto short_replay = make_sampler(base);
        auto anti_params = base;
        anti_params.anticopia = 1;
        anti_params.reasoning_budget_start = common_tokenize(vocab, "[THINK]", false, true);
        anti_params.reasoning_budget_end = { common_tokenize(vocab, "[/THINK]", false, true) };
        anti_params.reasoning_budget_forced = anti_params.reasoning_budget_end.front();
        auto anti_full = make_sampler(anti_params);
        auto anti_short = make_sampler(anti_params);

        auto negative_penalty_params = base;
        negative_penalty_params.penalty_last_n = -1;
        auto negative_penalty = make_sampler(negative_penalty_params);
        auto negative_dry_params = base;
        negative_dry_params.dry_penalty_last_n = -1;
        auto negative_dry = make_sampler(negative_dry_params);
        auto backend_params = base;
        backend_params.backend_sampling = true;
        auto backend = make_sampler(backend_params);
        if (!full || !short_replay || !anti_full || !anti_short ||
                !negative_penalty || !negative_dry || !backend) {
            llama_model_free(model);
            return 1;
        }

        const char * env = getenv("LLAMA_Z6_COSTO_FISSO");
        const bool enabled = env && std::strcmp(env, "1") == 0;
        bool ok = true;
        for (const size_t n : { (size_t) 10, (size_t) 1000, (size_t) 300000 }) {
            const auto tokens = make_prompt(n, n_vocab, (uint32_t) n + 77);
            ok = check_sampler_case(full.get(), short_replay.get(), tokens, n_vocab, enabled, "standard") && ok;
            ok = check_sampler_case(anti_full.get(), anti_short.get(), tokens, n_vocab, enabled, "anticopia") && ok;
        }
        const auto fallback_tokens = make_prompt(1000, n_vocab, 5001);
        ok = check_fallback_case(negative_penalty.get(), fallback_tokens, n_vocab, "negative-penalties") && ok;
        ok = check_fallback_case(negative_dry.get(), fallback_tokens, n_vocab, "negative-dry") && ok;
        ok = check_fallback_case(backend.get(), fallback_tokens, n_vocab, "backend-sampling") && ok;
        llama_model_free(model);
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "sampler test exception: %s\n", e.what());
        llama_model_free(model);
        return 1;
    }
}

} // namespace

int main(int argc, char ** argv) {
    int rounds = 1;
    int iterations = 50;
    const char * vocab_file = nullptr;
    bool sampler_only = false;
    bool lifecycle_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) {
            rounds = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--iterations") == 0 && i + 1 < argc) {
            iterations = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--vocab") == 0 && i + 1 < argc) {
            vocab_file = argv[++i];
        } else if (std::strcmp(argv[i], "--sampler-only") == 0) {
            sampler_only = true;
        } else if (std::strcmp(argv[i], "--lifecycle-only") == 0) {
            lifecycle_only = true;
        }
    }
    if (rounds <= 0 || iterations <= 0 || (sampler_only && !vocab_file)) {
        return 2;
    }

    ggml_backend_load_all();
    llama_backend_init();
    int result = 0;
    if (lifecycle_only) {
        result = test_lifecycle();
    }
    if (result == 0 && vocab_file) {
        result = test_sampler(vocab_file);
    }
    if (result == 0 && !sampler_only && !lifecycle_only) {
        result = benchmark(rounds, iterations);
    }
    llama_backend_free();
    return result;
}
