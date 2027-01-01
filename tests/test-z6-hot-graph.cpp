// Z6 (L101): a hot batch graph with shared work memory and mapped host memory

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr int N_EMBD = 768;
static constexpr int N_FF   = 4096;
static constexpr int NB_IN  = N_EMBD/32;
static constexpr int NB_FF  = N_FF/32;
static constexpr size_t UP_GROUP  = NB_IN*(32*16 + 32);
static constexpr size_t UP_SIZE   = NB_FF*UP_GROUP;
static constexpr size_t DOWN_CODES = (size_t) N_FF*(N_EMBD/2);
static constexpr size_t DOWN_SIZE  = DOWN_CODES + NB_FF*N_EMBD;

struct hot_batch_call {
    const float   * x;
    const int32_t * pairs;
    const int32_t * jobs;
    float         * y;
    int32_t         n_tokens, n_pairs, n_jobs;
    float           limit;
};

static size_t align_size(size_t n) {
    return (n + 255) & ~(size_t) 255;
}

static size_t workspace_size(int n_tokens, int n_pairs, int n_jobs) {
    const size_t pass = n_pairs < 4096 ? (size_t) n_pairs : 4096;
    size_t size = 0;
    auto add = [&](size_t n) { size += align_size(n); };
    add((size_t) n_tokens*N_EMBD);
    add((size_t) n_tokens*NB_IN*sizeof(float));
    add((size_t) n_pairs*sizeof(int32_t));
    add((size_t) 3*n_jobs*sizeof(int32_t));
    add(pass*N_FF);
    add(pass*NB_FF*sizeof(float));
    add(2*pass*N_EMBD*sizeof(float));
    return size;
}

struct host_buffer {
    ggml_backend_buffer_t buf = nullptr;
    uint8_t * data = nullptr;

    ~host_buffer() {
        if (buf != nullptr) {
            ggml_backend_buffer_free(buf);
        }
    }
};

int main(int argc, char ** argv) {
    const int n_tokens = argc > 1 ? std::atoi(argv[1]) : 32;
    if (n_tokens <= 0 || n_tokens > 2048) {
        std::fprintf(stderr, "tokens must be in 1..2048\n");
        return 2;
    }
    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            dev = ggml_backend_dev_get(i);
            break;
        }
    }
    if (dev == nullptr) {
        std::fprintf(stderr, "no GPU\n");
        return 1;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (backend == nullptr) {
        return 1;
    }

    constexpr int n_pairs  = 4;
    constexpr int n_jobs   = 1;
    const size_t scratch_size = workspace_size(n_tokens, n_pairs, n_jobs);

    ggml_context_ptr device_ctx(ggml_init({ 2*ggml_tensor_overhead(), nullptr, true }));
    ggml_tensor * scratch = device_ctx ? ggml_new_tensor_1d(device_ctx.get(), GGML_TYPE_I8, scratch_size) : nullptr;
    ggml_tensor * out     = device_ctx ? ggml_new_tensor_1d(device_ctx.get(), GGML_TYPE_I32, 1) : nullptr;
    ggml_backend_buffer_ptr device_buf(device_ctx ? ggml_backend_alloc_ctx_tensors(device_ctx.get(), backend) : nullptr);

    ggml_context_ptr weight_ctx(ggml_init({ 2*ggml_tensor_overhead(), nullptr, true }));
    ggml_tensor * up   = weight_ctx ? ggml_new_tensor_1d(weight_ctx.get(), GGML_TYPE_I8, UP_SIZE) : nullptr;
    ggml_tensor * down = weight_ctx ? ggml_new_tensor_1d(weight_ctx.get(), GGML_TYPE_I8, DOWN_SIZE) : nullptr;
    ggml_backend_buffer_ptr weight_buf(weight_ctx ? ggml_backend_alloc_ctx_tensors(weight_ctx.get(), backend) : nullptr);

    const size_t x_bytes     = (size_t) n_tokens*N_EMBD*sizeof(float);
    const size_t pairs_bytes = (size_t) n_pairs*sizeof(int32_t);
    const size_t jobs_bytes  = (size_t) 3*n_jobs*sizeof(int32_t);
    const size_t y_bytes     = (size_t) n_pairs*N_EMBD*sizeof(float);
    const size_t pairs_off   = align_size(x_bytes);
    const size_t jobs_off    = pairs_off + align_size(pairs_bytes);
    const size_t y_off       = jobs_off + align_size(jobs_bytes);
    const size_t host_bytes  = y_off + align_size(y_bytes);
    host_buffer host;
    ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
    if (buft != nullptr) {
        host.buf = ggml_backend_buft_alloc_buffer(buft, host_bytes);
        host.data = host.buf != nullptr ? (uint8_t *) ggml_backend_buffer_get_base(host.buf) : nullptr;
    }

    ggml_context_ptr graph_ctx(ggml_init({ 4*ggml_tensor_overhead() + ggml_graph_overhead_custom(4, false), nullptr, true }));
    ggml_tensor * args[] = { up, down, scratch };
    ggml_tensor * res = graph_ctx ? ggml_custom_4d(graph_ctx.get(), GGML_TYPE_I32, 1, 1, 1, 1, args, 3, nullptr, 1,
        const_cast<char *>("ggml_internal_hot_batch")) : nullptr;
    ggml_cgraph * graph = graph_ctx ? ggml_new_graph_custom(graph_ctx.get(), 4, false) : nullptr;

    bool ok = backend != nullptr && device_ctx && weight_ctx && graph_ctx && up && down && scratch && out && res && graph &&
        device_buf && weight_buf && host.data != nullptr;
    if (ok) {
        std::vector<uint8_t> up_data(UP_SIZE, 0x11), down_data(DOWN_SIZE, 0x11);
        for (int g = 0; g < NB_FF; ++g) {
            uint8_t * w = up_data.data() + g*UP_GROUP;
            for (int i = 0; i < NB_IN*32; ++i) {
                w[NB_IN*32*16 + i] = 124;
            }
        }
        for (int i = 0; i < NB_FF*N_EMBD; ++i) {
            down_data[DOWN_CODES + i] = 124;
        }
        ggml_backend_tensor_set(up, up_data.data(), 0, up_data.size());
        ggml_backend_tensor_set(down, down_data.data(), 0, down_data.size());

        float * x = (float *) host.data;
        int32_t * pairs = (int32_t *) (host.data + pairs_off);
        int32_t * jobs  = (int32_t *) (host.data + jobs_off);
        float * y       = (float *) (host.data + y_off);
        for (int i = 0; i < n_tokens*N_EMBD; ++i) {
            x[i] = 0.01f*(i%17 + 1);
        }
        for (int i = 0; i < n_pairs; ++i) {
            pairs[i] = i;
        }
        jobs[0] = 0;
        jobs[1] = 0;
        jobs[2] = n_pairs;
        std::memset(y, 0, y_bytes);
        hot_batch_call call = { x, pairs, jobs, y, n_tokens, n_pairs, n_jobs, 0.0f };
        const int64_t addr = (intptr_t) &call;
        std::memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        res->buffer = out->buffer;
        res->data   = out->data;
        ggml_build_forward_expand(graph, res);
        ok = ggml_backend_supports_op(backend, res) && ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS;
        ggml_backend_synchronize(backend);
        size_t nonzero = 0;
        for (int i = 0; i < n_pairs*N_EMBD; ++i) {
            ok = ok && std::isfinite(y[i]);
            nonzero += y[i] != 0.0f;
        }
        ok = ok && nonzero > 0;

        // the same graph again, with other numbers of pairs in the call: the results are those of this call, not of one that was captured
        const std::vector<float> first(y, y + n_pairs*N_EMBD);
        const int again[] = { 2, 2, 4, 1, 3, 4 };
        for (int n : again) {
            std::memset(y, 0, y_bytes);
            call.n_pairs = n;
            jobs[2]      = n;
            ok = ok && ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS;
            ggml_backend_synchronize(backend);
            const bool same = std::memcmp(y, first.data(), (size_t) n*N_EMBD*sizeof(float)) == 0;
            bool rest = true;
            for (int i = n*N_EMBD; i < n_pairs*N_EMBD; ++i) {
                rest = rest && y[i] == 0.0f;
            }
            std::printf("  again with %d pairs: %s\n", n, same && rest ? "OK" : "FAIL");
            ok = ok && same && rest;
        }
        std::printf("shared hot graph: tokens=%d %s, nonzero=%zu\n", n_tokens, ok ? "OK" : "FAIL", nonzero);
    }

    graph_ctx.reset();
    weight_ctx.reset();
    device_ctx.reset();
    weight_buf.reset();
    device_buf.reset();
    if (host.buf != nullptr) {
        ggml_backend_buffer_free(host.buf);
        host.buf  = nullptr;
        host.data = nullptr;
    }
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
