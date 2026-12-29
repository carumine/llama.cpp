#include "llama-z6-draft.h"

#include "llama-graph.h"
#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

int llama_z6_draft::level() {
    static const int res = [] {
        const char * env = getenv("LLAMA_Z6_CATENA");
        const int    l   = env != nullptr ? std::min(std::max(atoi(env), 0), 2) : 0;
        if (l > 0) {
            LLAMA_LOG_INFO("Z6: LLAMA_Z6_CATENA=%d: one graph of the draft for each batch of the target%s\n", l, l > 1 ? ", which starts without the host" : "");
        }
        return l;
    }();
    return res;
}

static bool z6_embd_on_device() {
    static const bool res = [] {
        const char * env = getenv("LLAMA_Z6_EMBD_SCHEDA");
        const bool   on  = (env != nullptr && atoi(env) != 0) || llama_z6_draft::level() > 1;
        if (on) {
            LLAMA_LOG_INFO("Z6: LLAMA_Z6_EMBD_SCHEDA=1: the device reads the token embeddings of the ubatches of up to %d tokens\n", (int) llama_z6_draft::max_tokens);
        }
        return on;
    }();
    return res;
}

std::unique_ptr<llama_z6_draft> llama_z6_draft::init(ggml_backend_dev_t dev) {
    ggml_backend_buffer_type_t buft_host = level() > 0 ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
    if (buft_host == nullptr) {
        return nullptr;
    }
    auto res = std::make_unique<llama_z6_draft>();
    res->ctx.reset(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
    res->slots = ggml_new_tensor_1d(res->ctx.get(), GGML_TYPE_I32, 64); // see DRAFT_TOKEN_STATE
    ggml_set_name(res->slots, "z6_draft_slots");
    res->buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(res->ctx.get(), ggml_backend_dev_buffer_type(dev)));
    res->buf_host.reset(ggml_backend_buft_alloc_buffer(buft_host, 4096));
    if (!res->buf || !res->buf_host) {
        LLAMA_LOG_WARN("Z6: LLAMA_Z6_CATENA: no memory for the tokens of the draft\n");
        return nullptr;
    }
    ggml_backend_buffer_clear(res->buf.get(), 0);
    ggml_backend_buffer_clear(res->buf_host.get(), 0);
    res->host = (volatile int32_t *) ggml_backend_buffer_get_base(res->buf_host.get());
    return res;
}

bool llama_z6_draft::get(int32_t * tokens, int32_t n) const {
    GGML_ASSERT(n <= max_draft);
    int64_t t_start = 0;
    for (int32_t i = 0; i < n; ++i) {
        for (uint32_t k = 1; (int32_t) ((uint32_t) host[2*i] - n_graphs[i]) < 0; ++k) {
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
            if (k % 4096 == 0) {
                const int64_t t = ggml_time_us();
                if (t_start == 0) {
                    t_start = t;
                } else if (t - t_start > 10*1000*1000) {
                    return false;
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        tokens[i] = host[2*i + 1];
    }
    return true;
}

ggml_backend_t llama_z6_draft::backend_of(const llm_graph_context & g, const ggml_tensor * w) {
    if (w == nullptr || w->buffer == nullptr) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer));
    for (int i = 0; dev != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU && i < ggml_backend_sched_get_n_backends(g.sched); ++i) {
        ggml_backend_t backend = ggml_backend_sched_get_backend(g.sched, i);
        if (ggml_backend_get_device(backend) == dev) {
            return backend;
        }
    }
    return nullptr;
}

static ggml_tensor * z6_token_rows(ggml_context * ctx, const ggml_tensor * table, ggml_tensor * ids, ggml_tensor * slots) {
    ggml_tensor * args[] = { ids, slots };
    ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_F32, table->ne[0], ggml_nelements(ids), 1, 1, args, slots != nullptr ? 2 : 1, nullptr, 1,
        const_cast<char *>("ggml_internal_token_rows"));
    const int64_t addr = (intptr_t) table->data;
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
    res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = (int32_t) table->ne[1];
    return res;
}

static ggml_tensor * z6_draft_token(ggml_context * ctx, ggml_tensor * logits, ggml_tensor * slots, ggml_tensor * d2t, const volatile int32_t * host, int32_t slot) {
    ggml_tensor * args[] = { logits, slots, d2t };
    ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, d2t != nullptr ? 3 : 2, nullptr, 1, const_cast<char *>("ggml_internal_draft_token"));
    const int64_t addr = (intptr_t) host;
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
    res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = slot;
    return res;
}

bool llama_z6_draft::supports(ggml_backend_t backend, const ggml_tensor * table, int64_t n_logits, ggml_tensor * d2t) const {
    if (backend == nullptr || table->type != GGML_TYPE_Q8_0 || table->data == nullptr || !ggml_is_contiguous(table)) {
        return false;
    }
    ggml_context_ptr tmp(ggml_init({ 8*ggml_tensor_overhead(), nullptr, true }));
    return ggml_backend_supports_op(backend, z6_token_rows(tmp.get(), table, ggml_new_tensor_1d(tmp.get(), GGML_TYPE_I32, 1), nullptr)) &&
        ggml_backend_supports_op(backend, z6_draft_token(tmp.get(), ggml_new_tensor_1d(tmp.get(), GGML_TYPE_F32, n_logits), slots, d2t, host, 0));
}

bool llama_z6_draft::has_rows(const llm_graph_context & g, ggml_backend_t backend, const ggml_tensor * table) {
    if (backend == nullptr || table == nullptr || table->type != GGML_TYPE_Q8_0 || table->buffer == nullptr || table->data == nullptr ||
            !ggml_backend_buffer_is_host(table->buffer) || !ggml_is_contiguous(table) || !g.loras->empty() ||
            g.ubatch.token == nullptr || g.ubatch.embd != nullptr || g.ubatch.is_mixed() || g.n_tokens > max_tokens) {
        return false;
    }
    return ggml_backend_supports_op(backend, z6_token_rows(g.ctx0, table, ggml_new_tensor_1d(g.ctx0, GGML_TYPE_I32, 1), nullptr));
}

ggml_tensor * llama_z6_draft::build_rows(const llm_graph_context & g, ggml_backend_t backend, const ggml_tensor * table, ggml_tensor * ids, ggml_tensor * slots) {
    ggml_tensor * res = z6_token_rows(g.ctx0, table, ids, slots);
    ggml_backend_sched_set_tensor_backend(g.sched, res, backend);
    g.cb(res, "z6_token_rows", -1);
    return res;
}

// the ids of the tokens, those that the host does not know yet are in the slots of the draft
class llm_graph_input_z6_tokens : public llm_graph_input_i {
public:
    explicit llm_graph_input_z6_tokens(const llama_z6_draft * draft) : draft(draft) {}

    void set_input(const llama_ubatch * ubatch) override {
        const int32_t n = (int32_t) tokens->ne[0];
        GGML_ASSERT(ubatch->token != nullptr && (int32_t) ubatch->n_tokens == n && n <= llama_z6_draft::max_tokens);
        int32_t ids[llama_z6_draft::max_tokens];
        std::copy_n(ubatch->token, n, ids);
        const int32_t n_unknown = draft != nullptr ? draft->n_unknown : 0;
        GGML_ASSERT(n_unknown < n);
        for (int32_t i = 0; i < n_unknown; ++i) {
            ids[n - n_unknown + i] = -1 - i;
        }
        ggml_backend_tensor_set(tokens, ids, 0, n*sizeof(int32_t));
    }

    bool can_reuse(const llm_graph_params & params) override {
        return params.ubatch.token != nullptr && params.ubatch.embd == nullptr && !params.ubatch.is_mixed() && tokens->ne[0] == params.ubatch.n_tokens;
    }

    ggml_tensor * tokens = nullptr; // I32 [n_batch]

    const llama_z6_draft * draft;
};

ggml_tensor * llama_z6_draft::build_embd(const llm_graph_context & g, ggml_backend_t backend, const ggml_tensor * table) {
    if (!z6_embd_on_device() || !has_rows(g, backend, table)) {
        return nullptr;
    }
    const llama_z6_draft * draft = g.z6_draft;
    if (draft != nullptr && ggml_backend_buft_get_device(ggml_backend_buffer_get_type(draft->slots->buffer)) != ggml_backend_get_device(backend)) {
        draft = nullptr;
    }
    auto inp = std::make_unique<llm_graph_input_z6_tokens>(draft);
    inp->tokens = ggml_new_tensor_1d(g.ctx0, GGML_TYPE_I32, g.n_tokens);
    ggml_set_input(inp->tokens);
    g.cb(inp->tokens, "inp_tokens", -1);
    ggml_tensor * res = build_rows(g, backend, table, inp->tokens, draft != nullptr ? draft->slots : nullptr);
    g.res->t_inp_tokens     = inp->tokens;
    g.res->z6_reads_slots   = draft != nullptr;
    g.res->add_input(std::move(inp));
    return res;
}

ggml_tensor * llama_z6_draft::build_token(const llm_graph_context & g, ggml_backend_t backend, ggml_tensor * logits, ggml_tensor * d2t, int32_t slot) const {
    GGML_ASSERT(slot >= 0 && slot < max_draft);
    ggml_tensor * res = z6_draft_token(g.ctx0, logits, slots, d2t, host, slot);
    GGML_ASSERT(ggml_backend_supports_op(backend, res));
    ggml_backend_sched_set_tensor_backend(g.sched, res, backend);
    g.cb(res, "z6_draft_token", slot);
    return res;
}
