#include "llama-z6-peer.h"

#include "llama-ext.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-z6-hot.h"
#include "llama-z6-moe-cpu.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>

static constexpr int64_t z6_peer_n_state = 64; // see CUDA_PEER_STATE

// Z6 (L48): LLAMA_Z6_CANDIDATI=1: with a divided head each device sends to the host only the values of its columns that a top-k can need (see
// ggml_internal_top_rows), instead of all of them. The rest of a row stays on the devices until someone asks for it. =2: only for tests, compares the two
static bool z6_peer_candidates_on() {
    static const bool on = [] {
        const char * env = getenv("LLAMA_Z6_CANDIDATI");
        return env != nullptr && atoi(env) != 0;
    }();
    return on;
}

static int z6_peer_parts() {
    static const int parts = [] {
        const char * env = getenv("LLAMA_Z6_DENSE_DIVISE");
        return env != nullptr ? std::max(0, atoi(env)) : 0;
    }();
    return parts;
}

// Z6 (L54): the rows of the values that the helper computes, a multiple of 64
// LLAMA_Z6_VALORI_QUOTA=a or a,b: a in the layers with experts, b in the others, that have nothing to compute before the products
static int64_t z6_peer_n_values(int64_t n, bool experts) {
    static const std::array<float, 2> quota = [] {
        std::array<float, 2> res = { 0.33f, 0.33f };
        if (const char * env = getenv("LLAMA_Z6_VALORI_QUOTA"); env != nullptr) {
            const char * next = strchr(env, ',');
            res[0] = std::clamp((float) atof(env), 0.0f, 0.9f);
            res[1] = next != nullptr ? std::clamp((float) atof(next + 1), 0.0f, 0.9f) : res[0];
        }
        return res;
    }();
    return (z6_peer_parts() & 32) != 0 ? (int64_t) std::lround(quota[experts ? 0 : 1]*n/64)*64 : 0;
}

// Z6 (L74)
static bool z6_peer_messages_on() {
    static const bool on = [] {
        const char * env = getenv("LLAMA_Z6_MESSAGGI_UNITI");
        return env != nullptr && strcmp(env, "1") == 0;
    }();
    return on;
}

// Z6 (L101): hot experts of large batches on the helper, while the CPU computes the others
static bool z6_peer_reading_on() {
    static const bool on = [] {
        const char * env = getenv("LLAMA_Z6_CALDI_LETTURA");
        return env != nullptr && strcmp(env, "1") == 0;
    }();
    return on;
}

static void z6_peer_reading_warn(const char * what) {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true, std::memory_order_relaxed)) {
        LLAMA_LOG_WARN("llama_z6_peer: LLAMA_Z6_CALDI_LETTURA: %s; the CPU computes all the experts\n", what);
    }
}

// Z6 (L101): adaptive experts also need the reading helper
static bool z6_peer_adapt_on() {
    static const bool on = [] {
        const char * env = getenv("LLAMA_Z6_CALDI_ADATTA");
        return z6_peer_reading_on() && env != nullptr && strcmp(env, "1") == 0;
    }();
    return on;
}

// This is the host layout of ggml_internal_hot_batch_call. Keep it identical to the CUDA declaration.
struct z6_hot_batch_call {
    const float   * x;
    const int32_t * pairs;
    const int32_t * jobs;
    float         * y;
    int32_t         n_tokens, n_pairs, n_jobs;
    float           limit;
};

static size_t z6_hot_batch_align(size_t n) {
    return (n + 255) & ~(size_t) 255;
}

static size_t z6_hot_batch_workspace_size(int32_t n_tokens, int32_t n_pairs, int32_t n_jobs) {
    if (n_tokens <= 0 || n_tokens > 2048 || n_pairs <= 0 || n_jobs <= 0 ||
            (size_t) n_pairs > 60u*1024u*1024u/sizeof(int32_t) || (size_t) n_jobs > 60u*1024u*1024u/(3*sizeof(int32_t))) {
        return 0;
    }
    const size_t pass = n_pairs < 4096 ? (size_t) n_pairs : 4096;
    size_t size = 0;
    auto add = [&](size_t n) { size += z6_hot_batch_align(n); };
    add((size_t) n_tokens*LLAMA_Z6_HOT_N_EMBD);
    add((size_t) n_tokens*(LLAMA_Z6_HOT_N_EMBD/32)*sizeof(float));
    add((size_t) n_pairs*sizeof(int32_t));
    add((size_t) 3*n_jobs*sizeof(int32_t));
    add(pass*LLAMA_Z6_HOT_N_FF);
    add(pass*(LLAMA_Z6_HOT_N_FF/32)*sizeof(float));
    add(2*pass*LLAMA_Z6_HOT_N_EMBD*sizeof(float));
    return size <= 60u*1024u*1024u ? size : 0;
}

// Z6 (L47): the experts of the layers in the lines of LLAMA_Z6_ESPERTI_CALDI, by layer and device
static std::map<std::pair<int, int>, std::vector<int32_t>> z6_peer_read_experts() {
    std::map<std::pair<int, int>, std::vector<int32_t>> res;
    const char * path = getenv("LLAMA_Z6_ESPERTI_CALDI");
    if (path == nullptr || *path == '\0') {
        return res;
    }
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error(std::string("failed to open LLAMA_Z6_ESPERTI_CALDI ") + path);
    }
    for (std::string line; std::getline(file, line);) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::stringstream ss(line);
        int  il  = -1;
        int  dev = -1;
        char at  = 0;
        char sep = 0;
        if (!(ss >> il >> at >> dev >> sep) || at != '@' || sep != ':' || il < 0 || dev < 0) {
            throw std::runtime_error("invalid line in LLAMA_Z6_ESPERTI_CALDI: " + line);
        }
        auto & ids = res[{ il, dev }];
        for (int32_t e; ss >> e;) {
            if (std::find(ids.begin(), ids.end(), e) == ids.end()) {
                ids.push_back(e);
            }
        }
    }
    return res;
}

// Z6 (L64): the tokens of the rows of the head: [0] those of the owner, [1] those of LLAMA_Z6_TESTA_PRIMA, [2] others for the helper, all in ascending order
// Nothing without the variable. Each part has a multiple of n_multiple tokens
static std::array<std::vector<int32_t>, 3> z6_peer_read_head(int64_t n_vocab, int64_t n_multiple) {
    std::array<std::vector<int32_t>, 3> res;
    const char * path = getenv("LLAMA_Z6_TESTA_PRIMA");
    if (path == nullptr || *path == '\0') {
        return res;
    }
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error(std::string("failed to open LLAMA_Z6_TESTA_PRIMA ") + path);
    }
    std::vector<char> is_first(n_vocab, 0);
    int64_t n_first = 0;
    for (std::string line; std::getline(file, line);) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const int64_t id = atoll(line.c_str());
        if (id < 0 || id >= n_vocab) {
            throw std::runtime_error("invalid token in LLAMA_Z6_TESTA_PRIMA: " + line);
        }
        n_first     += is_first[id] == 0;
        is_first[id] = 1;
    }
    const char *  env    = getenv("LLAMA_Z6_TESTA_PRIMA_ALTRE");
    const int64_t n_more = env != nullptr ? std::max<int64_t>(0, atoll(env)) : 0;
    if (n_first == 0 || n_first % n_multiple != 0 || n_more % n_multiple != 0 || n_first + n_more >= n_vocab || n_vocab % n_multiple != 0) {
        LLAMA_LOG_WARN("%s: LLAMA_Z6_TESTA_PRIMA: %lld tokens and %lld others of %lld: they must be multiples of %lld\n", __func__, (long long) n_first, (long long) n_more,
            (long long) n_vocab, (long long) n_multiple);
        return res;
    }
    for (int64_t id = 0; id < n_vocab; ++id) {
        res[is_first[id] != 0 ? 1 : (int64_t) res[2].size() < n_more ? 2 : 0].push_back((int32_t) id);
    }
    return res;
}

// as in llm_graph_context::build_ffn with LLM_FFN_RELU_SQR
static ggml_tensor * z6_peer_relu_sqr(ggml_context * ctx, ggml_tensor * x, float limit) {
    if (limit > 0) {
        x = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, x, 1.0f/limit)), limit);
    }
    return ggml_sqr(ctx, ggml_relu(ctx, x));
}

struct llama_z6_peer::impl {
    // what the helper computes for a layer, in the order of the graph
    // keys: get x, multiply, put y. Z6 (L54): with the first rows of a second matrix, L57: the queries of the other attention
    // ffn:  get x, multiply by its rows of up, put them, get those of the owner, multiply by its rows of down, put y
    // hot:  the rows of the experts of the helper in a call of the owner (Z6, L47)
    struct task {
        int32_t             il     = -1;
        int32_t             n_used = 0;
        bool                ffn    = false;
        bool                hot = false;
        bool                keys = false;  // of the recurrent attention
        // Z6 (L74)
        bool                q8_1   = false; // x comes as q8_1 rows, from the op that computes it
        bool                stream = false; // the result goes while it is computed, the products of the owner take it
        std::array<int64_t, 6> message[2] = {}; // stream: of the helper and of the owner, see ggml_internal_mul_mats
        const ggml_tensor * w[2]    = {}; // the weights of the model: the keys (and the values), or up and down
        int64_t             rows[2] = {}; // of up and down that stay on the owner
        int64_t             n_more  = 0;  // keys: the first rows of w[1] for the helper
        ggml_tensor       * own[2]  = {}; // views of the rows of the owner
        ggml_tensor       * copy[2] = {}; // the rows of the helper, or its experts in the order of the kernels

        std::vector<int32_t> experts;           // hot: those of the helper
        std::vector<int32_t> slot_of;           // [n_expert] their positions in copy, -1 = on the CPU
        ggml_tensor        * slots   = nullptr; // the same on the helper
        std::array<std::array<int64_t, 9>, max_tokens> params = {}; // of ggml_internal_hot_rows, for each number of tokens

        const char * name() const {
            return ffn ? "z6_peer_put_ffn" : "z6_peer_put";
        }
    };

    // Z6 (L101): one set of work and host memory per helper, shared by its layers
    struct reading_device {
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        ggml_backend_buffer_ptr host;
        ggml_backend_buffer_ptr adapt_host;
        uint8_t * adapt_base = nullptr;
        size_t adapt_size = 0;
        ggml_tensor * scratch = nullptr;
        ggml_tensor * out      = nullptr;
        float         * x      = nullptr;
        int32_t       * pairs  = nullptr;
        int32_t       * jobs   = nullptr;
        float         * y      = nullptr;
        size_t          max_pairs = 0;
        size_t          max_jobs  = 0;
        std::mutex      mutex;
    };

    struct pair;

    struct reading_layer {
        reading_device * device  = nullptr;
        ggml_backend_t   backend = nullptr;
        ggml_context_ptr ctx;
        ggml_cgraph    * graph  = nullptr;
        z6_hot_batch_call call = {};
        const int32_t  * slots  = nullptr;
        pair * p = nullptr;
        task * t = nullptr;
        std::vector<int32_t> original_experts;
        std::vector<double> counts;
        std::vector<char>   skip; // the experts that the format of the helper cannot hold
        int32_t n_blocks = 0;
        int32_t n_since_swap = 0;
        bool adapted = false;
    };

    std::map<ggml_backend_dev_t, std::unique_ptr<reading_device>> reading_devices;
    std::map<const ggml_tensor *, std::unique_ptr<reading_layer>> reading_layers;
    std::mutex adapt_mutex;

    // the layers of a device (owner) whose matmuls are divided with another one (helper)
    struct pair {
        ggml_backend_t owner  = nullptr;
        ggml_backend_t helper = nullptr;

        int64_t           n_embd = 0;
        float             limit  = 0.0f; // of the activation of ffn
        std::vector<task> tasks;
        std::string       first;         // name of the first put

        const llama_model * model = nullptr;
        const ggml_tensor * head = nullptr; // the output head, if it is divided: its last rows are on the helper
        int64_t             head_rows = 0;  // that stay on the owner

        ggml_context_ptr        ctx_owner;
        ggml_backend_buffer_ptr buf_owner;
        ggml_tensor           * state_owner = nullptr;
        ggml_context_ptr        ctx_view;
        ggml_tensor           * head_owner  = nullptr; // view of head

        ggml_context_ptr        ctx_helper;
        ggml_backend_buffer_ptr buf_helper;
        ggml_tensor           * state_helper = nullptr;
        ggml_tensor           * head_helper  = nullptr;
        ggml_backend_buffer_ptr buf_io;     // the nodes of the graphs, one task at a time

        // host memory of the messages. A message is read before the other device sends the next one of its kind
        ggml_backend_buffer_ptr buf_host;
        uint8_t  * x         = nullptr; // to the helper: the input of a task
        uint8_t  * hid_owner = nullptr; //                the rows of up of the owner
        uint8_t  * y         = nullptr; // to the owner:  the result
        uint8_t  * hid_helper = nullptr; //               the rows of up of the helper
        uint32_t * to_helper = nullptr;
        uint32_t * to_owner  = nullptr;
        uint32_t * late      = nullptr;
        uint32_t * chunks    = nullptr; // Z6 (L74): the signals of the results that go while they are computed
        ggml_tensor        * count = nullptr; // on the helper, see ggml_internal_mul_mats
        std::vector<int64_t> x_message;       // of the owner, see ggml_internal_hc_step

        // Z6 (L47): the calls of the experts have signals of their own, so their order does not depend on that of the messages
        llama_moe_cache    * cache       = nullptr;
        ggml_tensor        * hot_owner   = nullptr; // states
        ggml_tensor        * hot_helper  = nullptr;
        ggml_tensor        * hot_scratch = nullptr;
        uint32_t           * hot_call    = nullptr;
        uint32_t           * hot_done    = nullptr;
        std::vector<int64_t> hot_params;            // of the calls of the owner, see ggml_cuda_internal_helper

        size_t n_hot() const {
            return std::count_if(tasks.begin(), tasks.end(), [](const task & t) { return t.hot; });
        }

        // Z6 (L48): the candidates of the rows of the head, on the owner and on the helper
        ggml_tensor * top_state[3] = {};
        uint8_t     * top_host[3]  = {};

        // Z6 (L64): the tokens of the rows of the head that the owner computes, then those of the helper: the first ones and the others
        // The helper has two products. Empty without LLAMA_Z6_TESTA_PRIMA
        std::array<std::vector<int32_t>, 3> head_tokens;
        ggml_tensor * head_ids[3]    = {};      // the same, on the devices
        ggml_tensor * head_first     = nullptr; // view of head_helper
        uint32_t    * top_signal     = nullptr; // graphs of the helper whose first candidates are in the host memory
        uint32_t      n_top          = 0;       // graphs of the helper with the head
        ggml_context_ptr ctx_rows;
        ggml_tensor * rows[max_tokens] = {};    // see put_rows

        bool in_two() const {
            return !head_tokens[1].empty();
        }

        // the graphs of the helper: all the tasks, then with the head: get x, multiply
        struct call {
            ggml_context_ptr ctx;
            ggml_cgraph    * graph  = nullptr;
            ggml_tensor    * logits = nullptr;
            ggml_tensor    * x      = nullptr; // the input of the head
            // Z6 (L64): the logits of head_tokens[2], with a graph of their own
            ggml_context_ptr ctx_others;
            ggml_cgraph    * graph_others = nullptr;
            ggml_tensor    * others       = nullptr;
        };
        std::vector<call> calls; // [2*max_tokens] without and with the head for each number of tokens

        const call & get_call(int64_t n_tokens, bool with_head) const {
            return calls[2*(n_tokens - 1) + (with_head ? 1 : 0)];
        }
    };

    std::vector<pair> pairs;

    struct layer {
        int32_t pair = -1; // -1 = not divided
        int32_t keys = -1; // index of the task
        int32_t ffn  = -1;
        int32_t hot  = -1;
    };
    std::vector<layer> layers;

    static ggml_tensor * build_put(ggml_context * ctx, ggml_tensor * x, ggml_tensor * state, uint8_t * host, uint32_t * signal, bool with_head) {
        ggml_tensor * args[] = { x, state };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, 2, nullptr, 1, const_cast<char *>("ggml_internal_peer_put"));
        const int64_t addr[2] = { (intptr_t) host, (intptr_t) signal };
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 4] = with_head ? 1 : 0; // for before_split
        return res;
    }

    static constexpr int64_t chunk_rows   = 1024; // MATS_CHUNK
    static constexpr int64_t chunk_signal = 16;   // MATS_SIGNAL
    static constexpr int64_t max_chunks   = 64;

    // Z6 (L74): the products of these weights and x, with a message (mode 1 = sends them, 2 = receives n_more rows) or none. x_q8_1: x has the q8_1 rows of the input
    static ggml_tensor * build_mats(ggml_context * ctx, ggml_tensor * x, const std::vector<ggml_tensor *> & ws, bool x_q8_1, int mode = 0, const int64_t * message = nullptr) {
        std::vector<ggml_tensor *> args = { x };
        int64_t n = mode == 2 ? message[4] : 0;
        for (auto * w : ws) {
            args.push_back(w);
            n += w->ne[1];
        }
        const bool one = ws.size() == 1;
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_F32, one ? n : n*x->ne[1], one ? x->ne[1] : 1, 1, 1, args.data(), (int) args.size(), nullptr, 1,
            const_cast<char *>("ggml_internal_mul_mats"));
        const int64_t addr = (intptr_t) message;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = mode;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 3] = x_q8_1 ? 1 : 0;
        return res;
    }

    // the op that computes x sends it to the helper, nullptr if it cannot
    static ggml_tensor * hc_step_of(const pair & p, const ggml_tensor * x) {
        ggml_tensor * op = x->view_src;
        if (op == nullptr || op->op != GGML_OP_CUSTOM || op->type != GGML_TYPE_F32 || op->src[0] == nullptr || op->src[0]->ne[0] != 3) {
            return nullptr;
        }
        const int32_t * params = &op->op_params[GGML_INTERNAL_OP_PARAMS]; // hc_step_params
        const size_t    first  = params[1] > 0 ? ggml_nbytes(op->src[0]) : 0;
        return params[0] == p.n_embd && params[2] > 0 && x->view_offs == first ? op : nullptr;
    }

    // args: state, a tensor that is computed before, the first and the last elements of each row
    static ggml_tensor * build_get(ggml_context * ctx, int64_t ne0, int64_t ne1, std::vector<ggml_tensor *> args, uint8_t * host, uint32_t * signal, uint32_t * late, int32_t message) {
        while (args.back() == nullptr) {
            args.pop_back();
        }
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_F32, ne0, ne1, 1, 1, args.data(), (int) args.size(), nullptr, 1, const_cast<char *>("ggml_internal_peer_get"));
        const int64_t addr[3] = { (intptr_t) host, (intptr_t) signal, (intptr_t) late };
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 6] = message;
        return res;
    }

    static constexpr int64_t top_max    = 511;   // TOP_ROWS_MAX
    static constexpr int64_t top_multip = 16384; // TOP_ROWS_SEGMENT

    static size_t top_host_size() {
        return GGML_PAD(max_tokens*(top_max + 1)*2*sizeof(int32_t), 4096);
    }

    static int64_t top_state_size(int64_t n_cols) { // in values, see top_rows_state
        return 64 + n_cols/64*max_tokens;
    }

    // first: column of the head of the first column of x, ids: the tokens of the columns or nullptr
    static ggml_tensor * build_top(ggml_context * ctx, ggml_tensor * x, ggml_tensor * state, uint8_t * host, int64_t first, ggml_tensor * ids = nullptr, uint32_t * signal = nullptr) {
        ggml_tensor * args[] = { x, state, ids };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, ids != nullptr ? 3 : 2, nullptr, 1, const_cast<char *>("ggml_internal_top_rows"));
        const int64_t addr = (intptr_t) host;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = llama_z6_peer::max_top_k;
        res->op_params[GGML_INTERNAL_OP_PARAMS + 3] = (int32_t) first;
        const int64_t addr_signal = (intptr_t) signal;
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS + 4], &addr_signal, sizeof(addr_signal));
        return res;
    }

    // Z6 (L64): the products of the rows ids of w and x
    static ggml_tensor * build_rows(ggml_context * ctx, const ggml_tensor * w, ggml_tensor * x, ggml_tensor * ids) {
        ggml_tensor * args[] = { x, const_cast<ggml_tensor *>(w), ids };
        return ggml_custom_4d(ctx, GGML_TYPE_F32, ggml_nelements(ids), x->ne[1], 1, 1, args, 3, nullptr, 1, const_cast<char *>("ggml_internal_mul_mat_rows"));
    }

    // adds the values of a row, false if there were too many of them
    static bool read_top(const uint8_t * host, int64_t row, std::vector<std::pair<int32_t, float>> & res) {
        const int32_t * data = (const int32_t *) host + row*(top_max + 1)*2;
        const int32_t   n    = data[0];
        if (n > top_max) {
            return false;
        }
        for (int32_t j = 1; j <= n; ++j) {
            float v;
            memcpy(&v, &data[2*j + 1], sizeof(v));
            res.emplace_back(data[2*j], v);
        }
        return true;
    }

    // the values of the device i contain the largest ones of its logits
    static bool test_top(const pair & p, int i_top, const std::vector<float> & logits, int64_t nt) {
        const int64_t n = logits.size()/nt;
        std::vector<std::pair<int32_t, float>> top;
        std::vector<std::pair<int32_t, float>> ref(n);
        for (int64_t t = 0; t < nt; ++t) {
            top.clear();
            if (!read_top(p.top_host[i_top], t, top)) {
                return false;
            }
            for (int64_t i = 0; i < n; ++i) {
                ref[i] = { p.in_two() ? p.head_tokens[i_top][i] : (int32_t) (p.head_rows + i), logits[t*n + i] };
            }
            std::partial_sort(ref.begin(), ref.begin() + llama_z6_peer::max_top_k, ref.end(), [](const auto & a, const auto & b) { return a.second > b.second; });
            std::sort(top.begin(), top.end());
            for (int32_t i = 0; i < llama_z6_peer::max_top_k; ++i) {
                if (!std::binary_search(top.begin(), top.end(), ref[i])) {
                    return false;
                }
            }
        }
        return true;
    }

    static ggml_context_ptr init_ctx(size_t n_tensors, size_t n_nodes) {
        return ggml_context_ptr(ggml_init({ n_tensors*ggml_tensor_overhead() + (n_nodes > 0 ? ggml_graph_overhead_custom(n_nodes, false) : 0), nullptr, true }));
    }

    // n_rows rows of src from the row first, to those of dst from the row to
    static void copy_rows(const ggml_tensor * src, ggml_tensor * dst, int64_t first, int64_t to, int64_t n_rows) {
        GGML_ASSERT(src->nb[1] == dst->nb[1] && first + n_rows <= src->ne[1] && to + n_rows <= dst->ne[1]);
        std::vector<uint8_t> data;
        for (int64_t i = 0, n = 4096; i < n_rows; i += n) {
            n = std::min(n, n_rows - i);
            data.resize(n*dst->nb[1]);
            ggml_backend_tensor_get(src, data.data(), (first + i)*src->nb[1], data.size());
            ggml_backend_tensor_set(dst, data.data(), (to + i)*dst->nb[1], data.size());
        }
    }

    // Z6 (L64): the rows of src with these numbers, in ascending order, to those of dst from the row to
    static void copy_rows(const ggml_tensor * src, ggml_tensor * dst, const std::vector<int32_t> & rows, int64_t to) {
        GGML_ASSERT(src->nb[1] == dst->nb[1] && to + (int64_t) rows.size() <= dst->ne[1]);
        const size_t n_row = src->nb[1];
        std::vector<uint8_t> data[2];
        for (size_t i = 0; i < rows.size();) {
            constexpr int64_t n_batch = 8192;
            const int64_t first = rows[i];
            const int64_t n_src = std::min(n_batch, src->ne[1] - first);
            data[0].resize(n_src*n_row);
            data[1].clear();
            ggml_backend_tensor_get(src, data[0].data(), first*n_row, data[0].size());
            const size_t i0 = i;
            for (; i < rows.size() && rows[i] < first + n_src; ++i) {
                const uint8_t * row = data[0].data() + (rows[i] - first)*n_row;
                data[1].insert(data[1].end(), row, row + n_row);
            }
            ggml_backend_tensor_set(dst, data[1].data(), (to + i0)*n_row, data[1].size());
        }
    }

    // a view made here has the buffer of the weights, so the scheduler sees that its rows are weights of that device
    static ggml_tensor * view_rows(ggml_context * ctx, const ggml_tensor * w, int64_t n, int64_t first = 0) {
        ggml_tensor * res = ggml_view_2d(ctx, const_cast<ggml_tensor *>(w), w->ne[0], n, w->nb[1], first*w->nb[1]);
        ggml_format_name(res, "%s (rows of the owner)", w->name);
        if (res->buffer == nullptr) {
            ggml_backend_view_init(res);
        }
        return res;
    }

    // Z6 (L47): the experts of a task to the helper. Those that its kernels cannot read stay on the CPU
    static void copy_experts(task & t) {
        constexpr size_t n_batch = 64;
        std::vector<uint8_t> data[2];
        t.slot_of.assign(t.w[0]->ne[2], -1);
        for (size_t i0 = 0; i0 < t.experts.size(); i0 += n_batch) {
            const size_t n = std::min(n_batch, t.experts.size() - i0);
            std::vector<char>   ok(n, 1);
            std::atomic<size_t> next{0};
            for (auto & d : data) {
                d.resize(n*LLAMA_Z6_HOT_SIZE);
            }
            auto work = [&] {
                std::vector<uint8_t> expert(LLAMA_Z6_HOT_SIZE);
                for (size_t k; (k = next.fetch_add(1)) < n;) {
                    llama_z6_moe_cpu_expert(t.w[0], t.experts[i0 + k], expert.data());
                    ok[k] = llama_z6_hot_up(expert.data(), data[0].data() + k*LLAMA_Z6_HOT_SIZE);
                    if (ok[k]) {
                        llama_z6_moe_cpu_expert(t.w[1], t.experts[i0 + k], expert.data());
                        ok[k] = llama_z6_hot_down(expert.data(), data[1].data() + k*LLAMA_Z6_HOT_SIZE);
                    }
                }
            };
            std::vector<std::thread> threads;
            for (size_t i = 0; i < std::min<size_t>(16, std::max(1u, std::thread::hardware_concurrency()/2)); ++i) {
                threads.emplace_back(work);
            }
            for (auto & th : threads) {
                th.join();
            }
            for (int i = 0; i < 2; ++i) {
                ggml_backend_tensor_set(t.copy[i], data[i].data(), i0*LLAMA_Z6_HOT_SIZE, data[i].size());
            }
            for (size_t k = 0; k < n; ++k) {
                t.slot_of[t.experts[i0 + k]] = ok[k] ? (int32_t) (i0 + k) : -1;
            }
        }
        ggml_backend_tensor_set(t.slots, t.slot_of.data(), 0, ggml_nbytes(t.slots));
    }

    static ggml_tensor * build_hot(ggml_context * ctx, const pair & p, const task & t, int64_t n_tokens) {
        ggml_tensor * args[] = { p.hot_helper, t.slots, t.copy[0], t.copy[1], p.hot_scratch };
        ggml_tensor * res = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, 5, nullptr, 1, const_cast<char *>("ggml_internal_hot_rows"));
        const int64_t addr = (intptr_t) t.params[n_tokens - 1].data();
        memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        return res;
    }

    bool init_pair(pair & p) {
        const bool top = p.head != nullptr && z6_peer_candidates_on() && p.head_rows % top_multip == 0 && (p.head->ne[1] - p.head_rows) % top_multip == 0;

        const bool hot = p.n_hot() > 0;

        // Z6 (L74)
        const bool messages = z6_peer_messages_on() && p.n_embd % 32 == 0 && llama_z6_hc_steps_on(*p.model);
        for (auto & t : p.tasks) {
            t.q8_1   = messages && !t.hot && t.w[0]->type == GGML_TYPE_Q8_0 && (!t.ffn || t.w[1]->type == GGML_TYPE_Q8_0);
            t.stream = t.q8_1 && t.keys && t.w[0]->ne[1] % 32 == 0 && (t.w[0]->ne[1] + t.n_more)/chunk_rows < max_chunks;
        }

        p.ctx_owner = init_ctx(4, 0);
        p.state_owner = ggml_new_tensor_1d(p.ctx_owner.get(), GGML_TYPE_I32, z6_peer_n_state);
        if (top) {
            p.top_state[0] = ggml_new_tensor_1d(p.ctx_owner.get(), GGML_TYPE_I32, top_state_size(p.head_rows));
        }
        if (p.in_two()) {
            if (!top) {
                return false;
            }
            p.head_ids[0] = ggml_new_tensor_1d(p.ctx_owner.get(), GGML_TYPE_I32, p.head_rows);
        }
        if (hot) {
            p.hot_owner = ggml_new_tensor_1d(p.ctx_owner.get(), GGML_TYPE_I32, z6_peer_n_state);
        }
        p.buf_owner.reset(ggml_backend_alloc_ctx_tensors(p.ctx_owner.get(), p.owner));

        p.ctx_helper = init_ctx(3*p.tasks.size() + 9, 0);
        p.ctx_view   = init_ctx(2*p.tasks.size() + 3, 0);
        p.state_helper = ggml_new_tensor_1d(p.ctx_helper.get(), GGML_TYPE_I32, z6_peer_n_state);

        int64_t n_hid = 0;        // values of a token in a message, or the largest result of a node in a task
        int64_t n_out = p.n_embd;
        int64_t n_max = p.n_embd;
        if (hot) {
            p.hot_helper  = ggml_new_tensor_1d(p.ctx_helper.get(), GGML_TYPE_I32, z6_peer_n_state);
            p.hot_scratch = ggml_new_tensor_1d(p.ctx_helper.get(), GGML_TYPE_I8,  LLAMA_Z6_HOT_SCRATCH);
        }
        for (auto & t : p.tasks) {
            if (t.hot) {
                for (auto & c : t.copy) {
                    c = ggml_new_tensor_2d(p.ctx_helper.get(), GGML_TYPE_I8, LLAMA_Z6_HOT_SIZE, t.experts.size());
                }
                t.slots = ggml_new_tensor_1d(p.ctx_helper.get(), GGML_TYPE_I32, t.w[0]->ne[2]);
                continue;
            }
            if (t.n_more > 0) {
                t.own[1] = view_rows(p.ctx_view.get(), t.w[1], t.w[1]->ne[1] - t.n_more, t.n_more);
            }
            for (int i = 0; i < (t.ffn ? 2 : 1); ++i) {
                t.copy[i] = ggml_new_tensor_2d(p.ctx_helper.get(), t.w[i]->type, t.w[i]->ne[0], t.w[i]->ne[1] - t.rows[i] + t.n_more);
                n_max     = std::max(n_max, t.w[i]->ne[1]);
                if (t.ffn) {
                    t.own[i] = view_rows(p.ctx_view.get(), t.w[i], t.rows[i]);
                }
            }
            if (t.ffn) {
                n_hid = std::max({ n_hid, t.rows[0], t.copy[0]->ne[1] });
            } else {
                n_out = std::max(n_out, t.copy[0]->ne[1]);
                n_max = std::max(n_max, t.copy[0]->ne[1]);
            }
        }
        if (p.head != nullptr) {
            p.head_helper = ggml_new_tensor_2d(p.ctx_helper.get(), p.head->type, p.head->ne[0], p.head->ne[1] - p.head_rows);
            if (!p.in_two()) {
                p.head_owner = view_rows(p.ctx_view.get(), p.head, p.head_rows);
            }
            if (top && !p.in_two()) {
                p.top_state[1] = ggml_new_tensor_1d(p.ctx_helper.get(), GGML_TYPE_I32, top_state_size(p.head->ne[1] - p.head_rows));
            }
            for (int i = 1; i < 3 && p.in_two(); ++i) {
                if (const int64_t n = p.head_tokens[i].size(); n > 0) {
                    p.top_state[i] = ggml_new_tensor_1d(p.ctx_helper.get(), GGML_TYPE_I32, top_state_size(n));
                    p.head_ids[i]  = ggml_new_tensor_1d(p.ctx_helper.get(), GGML_TYPE_I32, n);
                }
            }
        }
        if (messages) {
            p.count = ggml_new_tensor_1d(p.ctx_helper.get(), GGML_TYPE_I32, n_out/32 + max_chunks + 1);
        }
        p.buf_helper.reset(ggml_backend_alloc_ctx_tensors(p.ctx_helper.get(), p.helper));

        auto size = [](int64_t n) {
            return GGML_PAD(n*max_tokens*sizeof(float), 4096);
        };
        constexpr int n_nodes_task = 12; // at most
        const size_t size_node = size(n_max);
        const size_t size_l0   = p.in_two() ? size(p.head_tokens[1].size()) : 0;
        const size_t size_l    = p.in_two() ? size_l0 + size(p.head_tokens[2].size()) : p.head != nullptr ? size(p.head_helper->ne[1]) : 0;
        p.buf_io.reset(ggml_backend_alloc_buffer(p.helper, n_nodes_task*size_node + size_l + 2*size(1)));

        ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(p.owner));
        p.buf_host.reset(buft_host != nullptr ? ggml_backend_buft_alloc_buffer(buft_host, 4096 + size(p.n_embd) + size(n_out) + 2*size(n_hid) + 3*top_host_size() +
            max_chunks*chunk_signal*sizeof(uint32_t)) : nullptr);

        if (!p.buf_owner || !p.buf_helper || !p.buf_io || !p.buf_host) {
            return false;
        }
        ggml_backend_buffer_clear(p.buf_owner.get(), 0);
        ggml_backend_buffer_clear(p.buf_helper.get(), 0);
        uint8_t * host = (uint8_t *) ggml_backend_buffer_get_base(p.buf_host.get());
        memset(host, 0, ggml_backend_buffer_get_size(p.buf_host.get()));
        p.to_helper  = (uint32_t *) host;
        p.to_owner   = (uint32_t *) (host + 128);
        p.late       = (uint32_t *) (host + 256);
        p.hot_call   = (uint32_t *) (host + 384);
        p.hot_done   = (uint32_t *) (host + 512);
        p.top_signal = (uint32_t *) (host + 640);
        p.x          = host + 4096;
        p.y          = p.x + size(p.n_embd);
        p.hid_owner  = p.y + size(n_out);
        p.hid_helper = p.hid_owner + size(n_hid);
        for (int i = 0; i < 3 && top; ++i) {
            p.top_host[i] = p.hid_helper + size(n_hid) + i*top_host_size();
        }
        p.chunks = (uint32_t *) (p.hid_helper + size(n_hid) + 3*top_host_size());
        p.x_message = { (intptr_t) p.x, (intptr_t) p.to_helper, (intptr_t) p.state_owner->data };
        for (auto & t : p.tasks) {
            if (t.stream) {
                const int64_t n_rows = t.copy[0]->ne[1];
                t.message[0] = { (intptr_t) p.y, (intptr_t) p.chunks, (intptr_t) p.late, (intptr_t) p.state_helper->data, n_rows, (intptr_t) p.count->data };
                t.message[1] = { (intptr_t) p.y, (intptr_t) p.chunks, (intptr_t) p.late, (intptr_t) p.state_owner->data,  n_rows, 0 };
            }
        }
        for (int i = 0; i < 3 && p.in_two(); ++i) {
            if (p.head_ids[i] != nullptr) {
                ggml_backend_tensor_set(p.head_ids[i], p.head_tokens[i].data(), 0, ggml_nbytes(p.head_ids[i]));
            }
        }

        if (hot) {
            p.hot_params = { (intptr_t) p.hot_owner->data, (intptr_t) p.hot_call, (intptr_t) p.hot_done, (intptr_t) p.late };
        }
        for (auto & t : p.tasks) {
            if (t.hot) {
                copy_experts(t);
                if (!p.cache->z6_set_rows(*p.model, t.il, t.slot_of, max_tokens)) {
                    LLAMA_LOG_WARN("%s: LLAMA_Z6_DENSE_DIVISE: the CPU does not compute the experts of layer %d with llama_moe_cache::z6_build_all\n", __func__, t.il);
                    return false;
                }
                int32_t limit;
                static_assert(sizeof(limit) == sizeof(p.limit));
                memcpy(&limit, &p.limit, sizeof(limit));
                for (int64_t nt = 1; nt <= max_tokens; ++nt) {
                    const auto c = p.cache->z6_get_call(t.il, nt);
                    t.params[nt - 1] = { (intptr_t) c.ids, (intptr_t) c.x, (intptr_t) c.y, (intptr_t) p.hot_call, (intptr_t) p.hot_done, (intptr_t) p.late, c.n_used*nt, nt, limit };
                }
                continue;
            }
            for (int i = 0; i < (t.ffn ? 2 : 1); ++i) {
                copy_rows(t.w[i], t.copy[i], t.rows[i], 0, t.w[i]->ne[1] - t.rows[i]);
            }
            if (t.n_more > 0) {
                copy_rows(t.w[1], t.copy[0], 0, t.w[0]->ne[1], t.n_more);
            }
        }
        if (p.in_two()) {
            const int64_t n_first = p.head_tokens[1].size();
            copy_rows(p.head, p.head_helper, p.head_tokens[1], 0);
            copy_rows(p.head, p.head_helper, p.head_tokens[2], n_first);
            p.head_first = view_rows(p.ctx_view.get(), p.head_helper, n_first);
        } else if (p.head != nullptr) {
            copy_rows(p.head, p.head_helper, p.head_rows, 0, p.head_helper->ne[1]);
        }

        uint8_t * io = (uint8_t *) ggml_backend_buffer_get_base(p.buf_io.get());
        for (int64_t nt = 1; nt <= max_tokens; ++nt) {
            for (int with_head = 0; with_head < 2; ++with_head) {
                pair::call call;
                const size_t n_nodes = n_nodes_task*(p.tasks.size() + 1);
                call.ctx   = init_ctx(n_nodes, n_nodes);
                call.graph = ggml_new_graph_custom(call.ctx.get(), n_nodes, false);
                ggml_context * ctx = call.ctx.get();

                // the nodes of a task have their own memory, that of the next task is the same
                size_t offset = 0;
                bool   ok     = true;
                auto place = [&](ggml_tensor * t) {
                    GGML_ASSERT(ggml_backend_tensor_alloc(p.buf_io.get(), t, io + offset) == GGML_STATUS_SUCCESS);
                    offset += size_node;
                    ok = ok && ggml_backend_supports_op(p.helper, t);
                };
                auto add = [&](ggml_tensor * t) {
                    // the nodes that are new, in order
                    std::vector<ggml_tensor *> todo;
                    for (ggml_tensor * cur = t; cur != nullptr && cur->data == nullptr; cur = cur->op == GGML_OP_MUL_MAT ? cur->src[1] : cur->src[0]) {
                        todo.push_back(cur);
                    }
                    for (size_t i = todo.size(); i-- > 0;) {
                        place(todo[i]);
                    }
                    ggml_build_forward_expand(call.graph, t);
                    return t;
                };
                for (const auto & t : p.tasks) {
                    offset = 0;
                    if (t.hot) {
                        add(build_hot(ctx, p, t, nt));
                        continue;
                    }
                    ggml_tensor * x = add(build_get(ctx, t.q8_1 ? p.n_embd/32*9 : p.n_embd, nt, { p.state_helper }, p.x, p.to_helper, p.late, 1));
                    ggml_tensor * y = nullptr;
                    if (t.stream) {
                        add(build_mats(ctx, x, { t.copy[0] }, true, 1, t.message[0].data()));
                        GGML_ASSERT(offset <= n_nodes_task*size_node);
                        continue;
                    }
                    auto first = [&] {
                        return t.q8_1 ? build_mats(ctx, x, { t.copy[0] }, true) : ggml_mul_mat(ctx, t.copy[0], x);
                    };
                    if (t.ffn) {
                        ggml_tensor * hid = add(z6_peer_relu_sqr(ctx, add(first()), p.limit));
                        ggml_tensor * put = add(build_put(ctx, hid, p.state_helper, p.hid_helper, p.to_owner, false));
                        hid = add(build_get(ctx, t.w[1]->ne[0], nt, { p.state_helper, put, nullptr, hid }, p.hid_owner, p.to_helper, p.late, 1));
                        y   = add(ggml_mul_mat(ctx, t.copy[1], hid));
                    } else {
                        y   = add(first());
                    }
                    add(build_put(ctx, y, p.state_helper, p.y, p.to_owner, false));
                    GGML_ASSERT(offset <= n_nodes_task*size_node);
                }
                if (p.head != nullptr && with_head) {
                    offset = 0;
                    ggml_tensor * x = add(build_get(ctx, p.n_embd, nt, { p.state_helper }, p.x, p.to_helper, p.late, 1));
                    // the owner does not wait for these rows, but its next message is an answer again
                    ggml_tensor * put = add(build_put(ctx, x, p.state_helper, p.y, p.to_owner, false));
                    GGML_UNUSED(put);
                    call.x = x;
                    offset = n_nodes_task*size_node;
                    call.logits = add(ggml_mul_mat(ctx, p.in_two() ? p.head_first : p.head_helper, x));
                    auto add_top = [&](ggml_cgraph * graph, ggml_tensor * node, int i) {
                        GGML_ASSERT(ggml_backend_tensor_alloc(p.buf_io.get(), node, io + n_nodes_task*size_node + size_l + i*size(1)) == GGML_STATUS_SUCCESS);
                        ok = ok && ggml_backend_supports_op(p.helper, node);
                        ggml_build_forward_expand(graph, node);
                    };
                    if (top) {
                        add_top(call.graph, build_top(ctx, call.logits, p.top_state[1], p.top_host[1], p.head_rows, p.head_ids[1], p.in_two() ? p.top_signal : nullptr), 0);
                    }
                    if (p.in_two() && !p.head_tokens[2].empty()) {
                        call.ctx_others   = init_ctx(8, 8);
                        call.graph_others = ggml_new_graph_custom(call.ctx_others.get(), 8, false);
                        ctx = call.ctx_others.get();
                        ggml_tensor * x_others = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, p.n_embd, nt); // not the node of the first graph
                        x_others->buffer = x->buffer;
                        x_others->data   = x->data;
                        call.others = ggml_mul_mat(ctx, view_rows(ctx, p.head_helper, p.head_tokens[2].size(), p.head_tokens[1].size()), x_others);
                        GGML_ASSERT(ggml_backend_tensor_alloc(p.buf_io.get(), call.others, io + n_nodes_task*size_node + size_l0) == GGML_STATUS_SUCCESS);
                        ok = ok && ggml_backend_supports_op(p.helper, call.others);
                        ggml_build_forward_expand(call.graph_others, call.others);
                        add_top(call.graph_others, build_top(ctx, call.others, p.top_state[2], p.top_host[2], 0, p.head_ids[2]), 1);
                    }
                }
                if (!ok) {
                    return false;
                }
                p.calls.push_back(std::move(call));
            }
        }
        return test_pair(p);
    }

    // Z6 (L101): prepare one graph per hot layer, without changing the graphs of generation
    void init_reading() {
        if (!z6_peer_reading_on()) {
            return;
        }
        struct spec {
            pair * p;
            task * t;
            size_t max_pairs, max_jobs, scratch;
        };
        struct device_spec {
            ggml_backend_t backend = nullptr;
            size_t max_pairs = 0, max_jobs = 0, scratch = 0;
        };
        std::vector<spec> specs;
        std::map<ggml_backend_dev_t, device_spec> devices;
        for (auto & p : pairs) {
            for (auto & t : p.tasks) {
                if (!t.hot) {
                    continue;
                }
                const int64_t n_used = t.n_used > 0 ? t.n_used : p.model->hparams.n_expert_used(t.il);
                if (n_used <= 0 || n_used > std::numeric_limits<int32_t>::max()/2048 || t.experts.empty() || t.copy[0] == nullptr || t.copy[1] == nullptr) {
                    z6_peer_reading_warn("a hot layer has no usable expert list");
                    continue;
                }
                const int64_t max_pairs = 2048*n_used;
                const size_t max_jobs = t.experts.size();
                if (max_jobs > (size_t) std::numeric_limits<int32_t>::max()) {
                    z6_peer_reading_warn("too many experts in a hot layer");
                    continue;
                }
                const size_t scratch = z6_hot_batch_workspace_size(2048, (int32_t) max_pairs, (int32_t) max_jobs);
                if (scratch == 0) {
                    z6_peer_reading_warn("the workspace of a hot layer is too large");
                    continue;
                }
                specs.push_back({ &p, &t, (size_t) max_pairs, max_jobs, scratch });
                auto & d = devices[ggml_backend_get_device(p.helper)];
                d.backend   = p.helper;
                d.max_pairs = std::max(d.max_pairs, (size_t) max_pairs);
                d.max_jobs  = std::max(d.max_jobs, max_jobs);
                d.scratch   = std::max(d.scratch, scratch);
            }
        }
        if (specs.empty()) {
            return;
        }

        for (auto & [device, d] : devices) {
            const ggml_backend_t backend = d.backend;
            auto dev = std::make_unique<reading_device>();
            dev->max_pairs = d.max_pairs;
            dev->max_jobs  = d.max_jobs;
            dev->ctx = init_ctx(2, 0);
            if (!dev->ctx) {
                z6_peer_reading_warn("cannot create the work context");
                continue;
            }
            dev->scratch = ggml_new_tensor_1d(dev->ctx.get(), GGML_TYPE_I8, d.scratch);
            dev->out     = ggml_new_tensor_1d(dev->ctx.get(), GGML_TYPE_I32, 1);
            dev->buf.reset(ggml_backend_alloc_ctx_tensors(dev->ctx.get(), backend));

            const size_t x_bytes     = 2048*LLAMA_Z6_HOT_N_EMBD*sizeof(float);
            const size_t pairs_bytes = d.max_pairs*sizeof(int32_t);
            const size_t jobs_bytes  = 3*d.max_jobs*sizeof(int32_t);
            const size_t y_bytes     = d.max_pairs*LLAMA_Z6_HOT_N_EMBD*sizeof(float);
            const size_t pairs_off   = z6_hot_batch_align(x_bytes);
            const size_t jobs_off    = pairs_off + z6_hot_batch_align(pairs_bytes);
            const size_t y_off       = jobs_off + z6_hot_batch_align(jobs_bytes);
            const size_t host_bytes  = y_off + z6_hot_batch_align(y_bytes);
            ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
            dev->host.reset(buft_host != nullptr ? ggml_backend_buft_alloc_buffer(buft_host, host_bytes) : nullptr);
            if (!dev->buf || !dev->host || dev->scratch == nullptr || dev->out == nullptr || ggml_backend_buffer_get_base(dev->host.get()) == nullptr) {
                z6_peer_reading_warn("not enough memory on the helper");
                continue;
            }
            uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(dev->host.get());
            dev->x     = (float *) base;
            dev->pairs = (int32_t *) (base + pairs_off);
            dev->jobs  = (int32_t *) (base + jobs_off);
            dev->y     = (float *) (base + y_off);
            if (z6_peer_adapt_on()) {
                constexpr size_t adapt_bytes = 64u*1024u*1024u;
                dev->adapt_host.reset(ggml_backend_buft_alloc_buffer(buft_host, adapt_bytes));
                if (dev->adapt_host != nullptr) {
                    dev->adapt_base = (uint8_t *) ggml_backend_buffer_get_base(dev->adapt_host.get());
                    dev->adapt_size = ggml_backend_buffer_get_size(dev->adapt_host.get());
                }
                if (dev->adapt_base == nullptr) {
                    LLAMA_LOG_WARN("llama_z6_peer: LLAMA_Z6_CALDI_ADATTA: no registered pass-through memory on %s\n", ggml_backend_name(backend));
                }
            }
            reading_devices.emplace(device, std::move(dev));
        }

        for (auto & s : specs) {
            const auto it = reading_devices.find(ggml_backend_get_device(s.p->helper));
            if (it == reading_devices.end()) {
                continue;
            }
            reading_device * dev = it->second.get();
            if (s.max_pairs > dev->max_pairs || s.max_jobs > dev->max_jobs) {
                continue;
            }
            auto layer = std::make_unique<reading_layer>();
            layer->device  = dev;
            layer->backend = s.p->helper;
            layer->slots   = s.t->slot_of.data();
            layer->p       = s.p;
            layer->t       = s.t;
            layer->original_experts = s.t->experts;
            layer->counts.assign(s.t->w[0]->ne[2], 0.0);
            layer->skip.assign(s.t->w[0]->ne[2], 0);
            layer->ctx = init_ctx(4, 4);
            if (!layer->ctx) {
                z6_peer_reading_warn("cannot create the graph context");
                continue;
            }
            layer->call = { dev->x, dev->pairs, dev->jobs, dev->y, 1, 1, 1, s.p->limit };
            dev->pairs[0] = 0;
            dev->jobs[0] = 0;
            dev->jobs[1] = 0;
            dev->jobs[2] = 1;
            ggml_tensor * args[] = { s.t->copy[0], s.t->copy[1], dev->scratch };
            ggml_tensor * res = ggml_custom_4d(layer->ctx.get(), GGML_TYPE_I32, 1, 1, 1, 1, args, 3, nullptr, 1,
                const_cast<char *>("ggml_internal_hot_batch"));
            if (res == nullptr) {
                z6_peer_reading_warn("cannot create the hot batch node");
                continue;
            }
            const int64_t addr = (intptr_t) &layer->call;
            memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
            res->buffer = dev->out->buffer;
            res->data   = dev->out->data;
            layer->graph = ggml_new_graph_custom(layer->ctx.get(), 4, false);
            if (layer->graph == nullptr) {
                z6_peer_reading_warn("cannot create the hot batch graph");
                continue;
            }
            ggml_build_forward_expand(layer->graph, res);
            if (!ggml_backend_supports_op(layer->backend, res)) {
                z6_peer_reading_warn("the helper does not support the hot batch graph");
                continue;
            }
            reading_layers.emplace(s.t->w[0], std::move(layer));
        }
    }

    // Z6 (L101): all backends are idle before an adaptive swap
    void synchronize_backends() {
        std::vector<ggml_backend_t> done;
        for (auto & p : pairs) {
            for (ggml_backend_t backend : { p.owner, p.helper }) {
                if (backend != nullptr && std::find(done.begin(), done.end(), backend) == done.end()) {
                    ggml_backend_synchronize(backend);
                    done.push_back(backend);
                }
            }
        }
    }

    struct parallel_args {
        std::function<void(int, int)> fn;
    };
    static void parallel_crew(void * arg, int ith, int nth) {
        static_cast<parallel_args *>(arg)->fn(ith, nth);
    }
    static void run_parallel(const std::function<void(int, int)> & fn, int n) {
        if (llama_z6_crew_on()) {
            parallel_args args{fn};
            if (llama_z6_crew_run(parallel_crew, &args)) {
                return;
            }
        }
        const int nth = std::max(1, std::min(n, (int) std::thread::hardware_concurrency()));
        std::vector<std::thread> threads;
        for (int i = 0; i < nth; ++i) {
            threads.emplace_back([fn, i, nth] { fn(i, nth); });
        }
        for (auto & t : threads) {
            t.join();
        }
    }

    // convert and upload the desired slot list, preserving the addresses of copy and slots
    bool swap_layer(reading_layer & l, const std::vector<int32_t> & desired, bool preserve, double & quota_after, int & changed, double & milliseconds) {
        auto & p = *l.p;
        auto & t = *l.t;
        auto & dev = *l.device;
        const size_t n_slots = t.experts.size();
        const size_t n_expert = t.slot_of.size();
        if (n_slots == 0 || desired.size() != n_slots || dev.adapt_base == nullptr || p.helper == nullptr ||
                t.w[0] == nullptr || t.w[1] == nullptr || t.copy[0] == nullptr || t.copy[1] == nullptr || t.slots == nullptr ||
                t.w[0]->nb[2] != LLAMA_Z6_HOT_SIZE || t.w[1]->nb[2] != LLAMA_Z6_HOT_SIZE) {
            return false;
        }
        std::vector<char> seen(n_expert, 0);
        for (int32_t e : desired) {
            if (e < 0 || e >= (int32_t) n_expert || seen[e]) {
                return false;
            }
            seen[e] = 1;
        }

        std::vector<int32_t> next = desired;
        std::vector<char> keep(n_slots, 0), used(n_expert, 0);
        if (!preserve) {
            for (size_t s = 0; s < n_slots; ++s) {
                keep[s] = next[s] == t.experts[s] && t.slot_of[next[s]] == (int32_t) s;
            }
        } else {
            for (size_t s = 0; s < n_slots; ++s) {
                const int32_t e = t.experts[s];
                if (seen[e] && t.slot_of[e] >= 0 && !used[e]) {
                    next[s] = e;
                    keep[s] = 1;
                    used[e] = 1;
                }
            }
            for (size_t s = 0; s < n_slots; ++s) {
                if (keep[s]) {
                    continue;
                }
                for (int32_t e : desired) {
                    if (!used[e]) {
                        next[s] = e;
                        used[e] = 1;
                        break;
                    }
                }
            }
        }

        struct job {
            int32_t slot;
            int32_t expert;
        };
        std::vector<job> jobs;
        for (size_t s = 0; s < n_slots; ++s) {
            if (!keep[s]) {
                jobs.push_back({ (int32_t) s, next[s] });
            }
        }
        changed = (int) jobs.size();
        const int64_t t0 = ggml_time_us();
        std::vector<char> ok(jobs.size(), 0), job_ok(n_slots, 0), loaded(n_slots, 0);
        for (size_t s = 0; s < n_slots; ++s) {
            loaded[s] = keep[s] && t.slot_of[t.experts[s]] >= 0;
        }

        const size_t slice_bytes = 3*LLAMA_Z6_HOT_SIZE;
        const size_t max_workers = dev.adapt_size/slice_bytes;
        if (max_workers == 0) {
            return false;
        }
        const size_t n_workers = std::min({ max_workers, jobs.size(), (size_t) std::max(1u, std::thread::hardware_concurrency()) });
        for (size_t first = 0; first < jobs.size(); first += n_workers) {
            const size_t n = std::min(n_workers, jobs.size() - first);
            auto work = [&](int ith, int nth) {
                for (size_t k = (size_t) ith; k < n; k += (size_t) nth) {
                    const job & j = jobs[first + k];
                    uint8_t * buf  = dev.adapt_base + k*slice_bytes;
                    uint8_t * src  = buf;
                    uint8_t * up   = buf + LLAMA_Z6_HOT_SIZE;
                    uint8_t * down = up + LLAMA_Z6_HOT_SIZE;
                    llama_z6_moe_cpu_expert(t.w[0], j.expert, src);
                    bool good = llama_z6_hot_up(src, up);
                    if (good) {
                        llama_z6_moe_cpu_expert(t.w[1], j.expert, src);
                        good = llama_z6_hot_down(src, down);
                    }
                    ok[first + k] = good;
                }
            };
            run_parallel(work, (int) n);
            for (size_t k = 0; k < n; ++k) {
                const job & j = jobs[first + k];
                const size_t offset = (size_t) j.slot*LLAMA_Z6_HOT_SIZE;
                if (ok[first + k]) {
                    const uint8_t * up   = dev.adapt_base + k*slice_bytes + LLAMA_Z6_HOT_SIZE;
                    const uint8_t * down = up + LLAMA_Z6_HOT_SIZE;
                    ggml_backend_tensor_set_async(p.helper, t.copy[0], up, offset, LLAMA_Z6_HOT_SIZE);
                    ggml_backend_tensor_set_async(p.helper, t.copy[1], down, offset, LLAMA_Z6_HOT_SIZE);
                } else {
                    ggml_backend_tensor_memset(t.copy[0], 0, offset, LLAMA_Z6_HOT_SIZE);
                    ggml_backend_tensor_memset(t.copy[1], 0, offset, LLAMA_Z6_HOT_SIZE);
                }
                job_ok[j.slot] = ok[first + k];
                if (!ok[first + k]) {
                    l.skip[j.expert] = 1;
                }
            }
            // the pass-through buffer is reused only after the uploads complete
            ggml_backend_synchronize(p.helper);
            if (p.owner != p.helper) {
                ggml_backend_synchronize(p.owner);
            }
        }

        std::vector<int32_t> next_slot(n_expert, -1);
        for (size_t s = 0; s < n_slots; ++s) {
            const bool good = keep[s] ? loaded[s] : job_ok[s];
            if (good) {
                next_slot[next[s]] = (int32_t) s;
            }
        }
        std::copy(next_slot.begin(), next_slot.end(), t.slot_of.begin());
        t.experts = next;
        ggml_backend_tensor_set(t.slots, t.slot_of.data(), 0, ggml_nbytes(t.slots));
        if (p.cache != nullptr && !p.cache->z6_update_rows(t.il, t.slot_of)) {
            GGML_ABORT("LLAMA_Z6_CALDI_ADATTA: cannot update the MoE cache slot map");
        }

        double total = 0.0, hot = 0.0;
        for (size_t e = 0; e < n_expert; ++e) {
            total += l.counts[e];
            if (next_slot[e] >= 0) {
                hot += l.counts[e];
            }
        }
        quota_after = total > 0.0 ? hot/total : 0.0;
        milliseconds = (ggml_time_us() - t0)*1e-3;
        return true;
    }

    void hot_count(const ggml_tensor * up, const int32_t * begin, int n_expert) {
        if (!z6_peer_adapt_on() || begin == nullptr) {
            return;
        }
        const auto it = reading_layers.find(up);
        if (it == reading_layers.end()) {
            return;
        }
        std::lock_guard<std::mutex> lock(adapt_mutex);
        auto & l = *it->second;
        if (l.counts.size() != (size_t) n_expert) {
            l.counts.assign(n_expert, 0.0);
        }
        for (int e = 0; e < n_expert; ++e) {
            l.counts[e] = l.counts[e]*0.5 + (begin[e + 1] - begin[e]);
        }
        l.n_blocks++;
        l.n_since_swap++;
    }

    void hot_reading_left(int32_t n_tokens) {
        if (!z6_peer_adapt_on() || n_tokens < 12288) {
            return;
        }
        std::unique_lock<std::mutex> lock(adapt_mutex);
        bool candidate = false;
        for (auto & [up, l] : reading_layers) {
            if (l->n_blocks >= 2 && (!l->adapted || l->n_since_swap >= 16)) {
                candidate = true;
                break;
            }
        }
        if (!candidate) {
            return;
        }
        synchronize_backends();
        int    n_layers = 0, n_changed = 0;
        double ms_all = 0.0, sum_before = 0.0, sum_after = 0.0;
        for (auto & [up, l] : reading_layers) {
            if (l->n_blocks < 2 || (l->adapted && l->n_since_swap < 16)) {
                continue;
            }
            auto & t = *l->t;
            const size_t n_expert = t.slot_of.size();
            if (t.experts.empty() || l->counts.size() != n_expert) {
                continue;
            }
            double total = 0.0, current = 0.0;
            for (size_t e = 0; e < n_expert; ++e) {
                total += l->counts[e];
                if (t.slot_of[e] >= 0) {
                    current += l->counts[e];
                }
            }
            if (total <= 0.0) {
                continue;
            }
            current /= total;
            std::vector<int> rank(n_expert);
            for (size_t e = 0; e < n_expert; ++e) {
                rank[e] = (int) e;
            }
            std::sort(rank.begin(), rank.end(), [&](int a, int b) {
                return l->counts[a] != l->counts[b] ? l->counts[a] > l->counts[b] : a < b;
            });
            double after = current;
            bool   swapped = false;
            // an expert that cannot be loaded leaves its place to the next one: a second turn, and a third one
            for (int turn = 0; turn < 3; ++turn) {
                std::vector<int32_t> desired;
                double estimate = 0.0;
                for (size_t i = 0; i < n_expert && desired.size() < t.experts.size(); ++i) {
                    if (!l->skip[rank[i]]) {
                        desired.push_back(rank[i]);
                        estimate += l->counts[rank[i]];
                    }
                }
                if (turn == 0 && estimate/total - current < 0.10) {
                    break;
                }
                const auto n_skip = std::count(l->skip.begin(), l->skip.end(), 1);
                double ms = 0.0;
                int changed = 0;
                if (!swap_layer(*l, desired, true, after, changed, ms)) {
                    LLAMA_LOG_WARN("llama_z6_peer: LLAMA_Z6_CALDI_ADATTA: cannot swap the experts of layer %d\n", t.il);
                    break;
                }
                swapped    = true;
                n_changed += changed;
                ms_all    += ms;
                if (std::count(l->skip.begin(), l->skip.end(), 1) == n_skip) {
                    break;
                }
            }
            if (swapped) {
                l->adapted = true;
                l->n_since_swap = 0;
                n_layers++;
                sum_before += current;
                sum_after  += after;
            }
        }
        if (n_layers > 0) {
            LLAMA_LOG_INFO("llama_z6_peer: LLAMA_Z6_CALDI_ADATTA: %d layers, %d experts changed, %.0f MiB, %.0f ms, share %.3f -> %.3f, %d tokens left\n",
                n_layers, n_changed, (double) n_changed*2*LLAMA_Z6_HOT_SIZE/1048576.0, ms_all, sum_before/n_layers, sum_after/n_layers, n_tokens);
        }
    }

    bool any_adapted() {
        std::lock_guard<std::mutex> lock(adapt_mutex);
        return std::any_of(reading_layers.begin(), reading_layers.end(), [](const auto & l) { return l.second->adapted; });
    }

    void hot_restore_small() {
        if (!z6_peer_adapt_on()) {
            return;
        }
        std::unique_lock<std::mutex> lock(adapt_mutex);
        bool any = false;
        for (auto & [up, l] : reading_layers) {
            any = any || l->adapted;
        }
        if (!any) {
            return;
        }
        synchronize_backends();
        int    n_layers = 0, n_changed = 0;
        double ms_all = 0.0;
        for (auto & [up, l] : reading_layers) {
            if (!l->adapted) {
                continue;
            }
            double after = 0.0, ms = 0.0;
            int changed = 0;
            if (!swap_layer(*l, l->original_experts, false, after, changed, ms)) {
                GGML_ABORT("LLAMA_Z6_CALDI_ADATTA: cannot restore the original experts before a small batch");
            }
            l->adapted = false;
            l->n_since_swap = 0;
            l->n_blocks = 0;
            l->counts.assign(l->counts.size(), 0.0);
            n_layers++;
            n_changed += changed;
            ms_all    += ms;
        }
        LLAMA_LOG_INFO("llama_z6_peer: LLAMA_Z6_CALDI_ADATTA: back to the list: %d layers, %d experts changed, %.0f MiB, %.0f ms\n",
            n_layers, n_changed, (double) n_changed*2*LLAMA_Z6_HOT_SIZE/1048576.0, ms_all);
    }

    // Z6 (L74): the products of the owner with the message that is in the host memory
    static bool test_joined(const pair & p, const task & t, const std::vector<float> & x_q8_1, int64_t nt, int32_t message) {
        const ggml_tensor * first = p.model->layers[t.il].wq;
        const ggml_tensor * last  = t.n_more > 0 ? t.own[1] : p.model->layers[t.il].wv;
        ggml_context_ptr ctx = init_ctx(8, 8);
        ggml_cgraph * graph = ggml_new_graph_custom(ctx.get(), 8, false);
        ggml_tensor * inp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, p.n_embd/32*9, nt);
        ggml_tensor * out[3];
        out[0] = build_mats(ctx.get(), inp, { const_cast<ggml_tensor *>(first), const_cast<ggml_tensor *>(last) }, true, 2, t.message[1].data());
        out[1] = build_mats(ctx.get(), inp, { const_cast<ggml_tensor *>(first) }, true);
        out[2] = build_mats(ctx.get(), inp, { const_cast<ggml_tensor *>(last)  }, true);
        for (auto * o : out) {
            if (!ggml_backend_supports_op(p.owner, o)) {
                return false;
            }
            ggml_build_forward_expand(graph, o);
        }
        ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors(ctx.get(), p.owner) };
        if (!buf) {
            return false;
        }
        ggml_backend_tensor_set(inp, x_q8_1.data(), 0, ggml_nbytes(inp));
        ggml_backend_tensor_set(p.state_owner, &message, 0, sizeof(message));
        if (ggml_backend_graph_compute(p.owner, graph) != GGML_STATUS_SUCCESS) {
            return false;
        }
        std::vector<float> data[3];
        for (int i = 0; i < 3; ++i) {
            data[i].resize(ggml_nelements(out[i]));
            ggml_backend_tensor_get(out[i], data[i].data(), 0, ggml_nbytes(out[i]));
        }
        const int64_t n_rows[3] = { first->ne[1], t.copy[0]->ne[1], last->ne[1] };
        const float * joined = data[0].data();
        for (int64_t k = 0; k < nt; ++k) {
            const float * parts[3] = { data[1].data() + k*n_rows[0], (const float *) p.y + k*n_rows[1], data[2].data() + k*n_rows[2] };
            for (int i = 0; i < 3; ++i) {
                if (memcmp(joined, parts[i], n_rows[i]*sizeof(float)) != 0) {
                    return false;
                }
                joined += n_rows[i];
            }
        }
        return true;
    }

    // the host takes the place of the owner: the values of the helper are those of the owner, and its graphs are loaded and captured
    bool test_pair(pair & p) {
        std::vector<float> x(p.n_embd*max_tokens);
        uint32_t rnd = 1;
        for (float & v : x) {
            rnd = rnd*1664525u + 1013904223u;
            v = ((rnd >> 8)/(float) (1 << 24) - 0.5f)*4.0f;
        }

        // Z6 (L74): the q8_1 rows of an input, any of them
        std::vector<float> x_q8_1(p.n_embd/32*9*max_tokens);
        for (size_t i = 0; i < x_q8_1.size(); i += 9) {
            float amax = 0.0f;
            for (size_t j = 0; j < 32; ++j) {
                amax = std::max(amax, std::fabs(x[i/9*32 + j]));
            }
            int8_t q[32];
            int    sum = 0;
            for (size_t j = 0; j < 32; ++j) {
                q[j] = (int8_t) std::lround(x[i/9*32 + j]*127.0f/amax);
                sum += q[j];
            }
            const ggml_fp16_t ds[2] = { ggml_fp32_to_fp16(amax/127.0f), ggml_fp32_to_fp16(amax/127.0f*sum) };
            memcpy(&x_q8_1[i],     ds, sizeof(ds));
            memcpy(&x_q8_1[i + 1], q,  sizeof(q));
        }
        auto set_x = [&](bool q8_1, int64_t nt) {
            memcpy(p.x, q8_1 ? x_q8_1.data() : x.data(), (q8_1 ? p.n_embd/32*9 : p.n_embd)*nt*sizeof(float));
        };

        // message: a result of the helper with the rows after the first ones of the reference
        auto is_same = [](const uint8_t * data, const std::vector<float> & ref, int64_t n_ref, int64_t first, int64_t nt) {
            const int64_t n = n_ref - first;
            for (int64_t t = 0; t < nt; ++t) {
                if (memcmp(data + t*n*sizeof(float), ref.data() + t*n_ref + first, n*sizeof(float)) != 0) {
                    return false;
                }
            }
            return true;
        };

        // Z6 (L47): the arguments of a call: experts of the helper and others for each token, all of them different
        auto set_call = [&](const task & t, int64_t nt, int64_t rep) {
            const auto    c        = p.cache->z6_get_call(t.il, nt);
            const int64_t n_expert = t.slot_of.size();
            for (int64_t k = 0; k < nt; ++k) {
                std::vector<int32_t> ids;
                for (int64_t i = 0; (int64_t) ids.size() < c.n_used; ++i) {
                    const int32_t e = i % 3 != rep % 3 ? t.experts[(i*5 + k*(rep + 2)) % t.experts.size()] : (int32_t) ((i*37 + k*11 + rep) % n_expert);
                    if (std::find(ids.begin(), ids.end(), e) == ids.end()) {
                        ids.push_back(e);
                    }
                }
                std::copy(ids.begin(), ids.end(), c.ids + k*c.n_used);
            }
            std::copy(x.begin(), x.begin() + t.w[0]->ne[0]*nt, c.x);
            std::fill(c.y, c.y + t.w[1]->ne[1]*c.n_used*nt, NAN);
        };
        // the helper has written its rows, with the values of the CPU, and no others
        auto test_call = [&](const task & t, int64_t nt) {
            const auto    c = p.cache->z6_get_call(t.il, nt);
            const int64_t m = t.w[1]->ne[1];
            std::vector<float> ref(m*c.n_used*nt);
            p.cache->z6_compute_call(t.il, nt, ref.data());
            for (int64_t i = 0; i < c.n_used*nt; ++i) {
                if (t.slot_of[c.ids[i]] >= 0 ? memcmp(c.y + i*m, ref.data() + i*m, m*sizeof(float)) != 0 : !std::isnan(c.y[i*m]) || !std::isnan(c.y[i*m + m - 1])) {
                    return false;
                }
            }
            return true;
        };

        // Z6 (L64): the logits of these tokens are those of the reference
        auto is_same_tokens = [&](const std::vector<float> & data, const std::vector<float> & ref, const std::vector<int32_t> & tokens, int64_t nt) {
            const int64_t n = tokens.size();
            for (int64_t t = 0; t < nt; ++t) {
                for (int64_t i = 0; i < n; ++i) {
                    if (memcmp(&data[t*n + i], &ref[t*p.head->ne[1] + tokens[i]], sizeof(float)) != 0) {
                        return false;
                    }
                }
            }
            return true;
        };
        auto get_floats = [](const ggml_tensor * t, std::vector<float> & res) {
            res.resize(ggml_nelements(t));
            ggml_backend_tensor_get(t, res.data(), 0, ggml_nbytes(t));
        };

        uint32_t n     = 0;
        uint32_t n_hot = 0; // calls of the experts
        std::vector<float> logits;
        for (int64_t nt = 1; nt <= max_tokens; ++nt) {
            std::vector<std::array<std::vector<float>, 2>> ref; // of the tasks: the activations and the result, then the head
            {
                const size_t n_nodes = 8*p.tasks.size() + 8;
                ggml_context_ptr ctx = init_ctx(n_nodes, n_nodes);
                ggml_cgraph * graph = ggml_new_graph_custom(ctx.get(), n_nodes, false);
                ggml_tensor * inp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, p.n_embd, nt);
                ggml_tensor * inp_q8_1 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, p.n_embd/32*9, nt);
                auto product = [&](const task & t, const ggml_tensor * w) {
                    return t.q8_1 ? build_mats(ctx.get(), inp_q8_1, { const_cast<ggml_tensor *>(w) }, true) : ggml_mul_mat(ctx.get(), const_cast<ggml_tensor *>(w), inp);
                };
                std::vector<std::array<ggml_tensor *, 2>> out;
                for (const auto & t : p.tasks) {
                    ggml_tensor * hid = nullptr;
                    if (t.hot) {
                        out.push_back({ nullptr, nullptr });
                        continue;
                    }
                    if (t.ffn) {
                        hid = z6_peer_relu_sqr(ctx.get(), product(t, t.w[0]), p.limit);
                    }
                    if (t.n_more > 0) {
                        hid = product(t, t.w[1]);
                        ggml_build_forward_expand(graph, hid);
                    }
                    out.push_back({ hid, t.ffn ? ggml_mul_mat(ctx.get(), const_cast<ggml_tensor *>(t.w[1]), hid) : product(t, t.w[0]) });
                    if (t.q8_1 && !ggml_backend_supports_op(p.owner, build_mats(ctx.get(), inp_q8_1, { const_cast<ggml_tensor *>(t.w[0]) }, true))) {
                        return false;
                    }
                }
                ggml_tensor * rows = nullptr; // Z6 (L64)
                if (p.head != nullptr) {
                    if (p.in_two()) {
                        rows = build_rows(ctx.get(), p.head, inp, p.head_ids[0]);
                        if (!ggml_backend_supports_op(p.owner, rows)) {
                            return false;
                        }
                    }
                    out.push_back({ nullptr, ggml_mul_mat(ctx.get(), const_cast<ggml_tensor *>(p.head), inp) });
                }
                for (const auto & o : out) {
                    if (o[1] != nullptr) {
                        ggml_build_forward_expand(graph, o[1]);
                    }
                }
                if (rows != nullptr) {
                    ggml_build_forward_expand(graph, rows);
                }
                ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors(ctx.get(), p.owner) };
                if (!buf) {
                    return false;
                }
                ggml_backend_tensor_set(inp, x.data(), 0, ggml_nbytes(inp));
                ggml_backend_tensor_set(inp_q8_1, x_q8_1.data(), 0, ggml_nbytes(inp_q8_1));
                if (ggml_backend_graph_compute(p.owner, graph) != GGML_STATUS_SUCCESS) {
                    return false;
                }
                for (const auto & o : out) {
                    ref.emplace_back();
                    for (int i = 0; i < 2; ++i) {
                        if (o[i] != nullptr) {
                            ref.back()[i].resize(ggml_nelements(o[i]));
                            ggml_backend_tensor_get(o[i], ref.back()[i].data(), 0, ggml_nbytes(o[i]));
                        }
                    }
                }
                if (rows != nullptr) {
                    get_floats(rows, logits);
                    if (!is_same_tokens(logits, ref.back()[1], p.head_tokens[0], nt)) {
                        LLAMA_LOG_WARN("%s: LLAMA_Z6_TESTA_PRIMA: the rows of the head on %s are not those of the whole head\n", __func__, ggml_backend_name(p.owner));
                        return false;
                    }
                }
            }
            for (int rep = 0; rep < 6; ++rep) {
                const bool with_head = rep >= 3;
                if (with_head && p.head == nullptr) {
                    break;
                }
                const auto & call = p.get_call(nt, with_head);
                if (ggml_graph_n_nodes(call.graph) == 0) {
                    continue;
                }
                uint32_t n_messages = with_head ? 1 : 0;
                for (const auto & t : p.tasks) {
                    n_messages += t.hot ? 0 : t.ffn ? 2 : 1;
                }
                auto answer = [&](uint32_t m, const uint32_t * signal) {
                    const auto t0 = std::chrono::steady_clock::now();
                    while ((int32_t) (__atomic_load_n(signal, __ATOMIC_ACQUIRE) - m) < 0) {
                        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) {
                            LLAMA_LOG_WARN("%s: LLAMA_Z6_DENSE_DIVISE: no answer from %s\n", __func__, ggml_backend_name(p.helper));
                            return false;
                        }
                    }
                    return true;
                };
                // the first run does not wait: the runtime loads a kernel at its first use, and it may do that only when the device is idle
                const bool no_wait = rep % 3 == 0;
                if (no_wait) {
                    set_x(false, nt);
                    const auto it = std::find_if(p.tasks.begin(), p.tasks.end(), [](const task & t) { return t.hot; });
                    if (it != p.tasks.end()) {
                        set_call(*it, nt, rep); // the calls of all the layers have the same memory
                        __atomic_store_n(p.hot_call, n_hot + (uint32_t) p.n_hot(), __ATOMIC_RELEASE);
                    }
                    __atomic_store_n(p.to_helper, n + n_messages, __ATOMIC_RELEASE);
                }
                if (ggml_backend_graph_compute_async(p.helper, call.graph) != GGML_STATUS_SUCCESS) {
                    return false;
                }
                p.n_top += with_head ? 1 : 0;
                if (call.graph_others != nullptr && ggml_backend_graph_compute_async(p.helper, call.graph_others) != GGML_STATUS_SUCCESS) {
                    return false;
                }
                bool same = true;
                // Z6 (L74): all the chunks of a result
                auto answer_chunks = [&](const task & t) {
                    for (int64_t i = 0; i*chunk_rows < t.copy[0]->ne[1]; ++i) {
                        if (!answer(n, p.chunks + i*chunk_signal)) {
                            return false;
                        }
                    }
                    return true;
                };
                if (no_wait) {
                    n     += n_messages;
                    n_hot += (uint32_t) p.n_hot();
                    const auto last = std::find_if(p.tasks.rbegin(), p.tasks.rend(), [](const task & t) { return !t.hot; });
                    if (!(!with_head && last != p.tasks.rend() && last->stream ? answer_chunks(*last) : answer(n, p.to_owner)) || !answer(n_hot, p.hot_done)) {
                        return false;
                    }
                } else {
                    for (size_t i = 0; i < p.tasks.size(); ++i) {
                        const auto & t = p.tasks[i];
                        if (t.hot) {
                            set_call(t, nt, rep + i);
                            __atomic_store_n(p.hot_call, ++n_hot, __ATOMIC_RELEASE);
                            if (!answer(n_hot, p.hot_done)) {
                                return false;
                            }
                            same = same && test_call(t, nt);
                            continue;
                        }
                        set_x(t.q8_1, nt);
                        __atomic_store_n(p.to_helper, ++n, __ATOMIC_RELEASE);
                        if (t.ffn) {
                            const int64_t n_hid = t.w[1]->ne[0];
                            for (int64_t k = 0; k < nt; ++k) {
                                memcpy(p.hid_owner + k*t.rows[0]*sizeof(float), ref[i][0].data() + k*n_hid, t.rows[0]*sizeof(float));
                            }
                            __atomic_store_n(p.to_helper, ++n, __ATOMIC_RELEASE);
                        }
                        if (!(t.stream ? answer_chunks(t) : answer(n, p.to_owner))) {
                            return false;
                        }
                        if (t.stream && !with_head) {
                            same = same && test_joined(p, t, x_q8_1, nt, (int32_t) n);
                        }
                        if (t.n_more > 0) {
                            const int64_t n_keys = t.w[0]->ne[1];
                            const float * y      = (const float *) p.y;
                            for (int64_t k = 0; k < nt; ++k, y += n_keys + t.n_more) {
                                same = same && memcmp(y, ref[i][1].data() + k*n_keys, n_keys*sizeof(float)) == 0 &&
                                    memcmp(y + n_keys, ref[i][0].data() + k*t.w[1]->ne[1], t.n_more*sizeof(float)) == 0;
                            }
                            continue;
                        }
                        same = same && is_same(p.y, ref[i][1], t.w[t.ffn ? 1 : 0]->ne[1], t.ffn ? t.rows[1] : 0, nt);
                        same = same && (!t.ffn || is_same(p.hid_helper, ref[i][0], t.w[1]->ne[0], t.rows[0], nt));
                    }
                    if (with_head) {
                        set_x(false, nt);
                        __atomic_store_n(p.to_helper, ++n, __ATOMIC_RELEASE);
                        if (!answer(n, p.to_owner)) {
                            return false;
                        }
                    }
                }
                ggml_backend_synchronize(p.helper);
                if (with_head && p.in_two()) {
                    get_floats(call.logits, logits);
                    same = same && is_same_tokens(logits, ref.back()[1], p.head_tokens[1], nt) && test_top(p, 1, logits, nt) && *(volatile uint32_t *) p.top_signal == p.n_top;
                    if (call.others != nullptr) {
                        get_floats(call.others, logits);
                        same = same && is_same_tokens(logits, ref.back()[1], p.head_tokens[2], nt) && test_top(p, 2, logits, nt);
                    }
                } else if (with_head) {
                    get_floats(call.logits, logits);
                    same = same && is_same((const uint8_t *) logits.data(), ref.back()[1], p.head->ne[1], p.head_rows, nt);
                    same = same && (p.top_state[1] == nullptr || test_top(p, 1, logits, nt));
                }
                if (!same) {
                    LLAMA_LOG_WARN("%s: LLAMA_Z6_DENSE_DIVISE: %s does not compute the values of %s\n", __func__, ggml_backend_name(p.helper), ggml_backend_name(p.owner));
                    return false;
                }
            }
        }
        // the owner goes on from here
        const int32_t last = (int32_t) n;
        ggml_backend_tensor_set(p.state_owner, &last, 0, sizeof(last));
        if (p.hot_owner != nullptr) {
            const int32_t last_hot = (int32_t) n_hot;
            ggml_backend_tensor_set(p.hot_owner, &last_hot, 0, sizeof(last_hot));
        }
        return true;
    }

    bool small(const llm_graph_context & g) const {
        return g.n_tokens >= 1 && g.n_tokens <= max_tokens && g.loras->empty() && g.cparams.cb_eval == nullptr;
    }

    const pair * head_pair(const llm_graph_context & g) const {
        for (const auto & p : pairs) {
            if (p.head != nullptr && small(g) && g.n_outputs == g.n_tokens && g.samplers.empty()) {
                return &p;
            }
        }
        return nullptr;
    }
};

llama_z6_peer::llama_z6_peer() : pimpl(std::make_unique<impl>()) {}

llama_z6_peer::~llama_z6_peer() = default;

bool llama_z6_peer::puts_early() {
    return (z6_peer_parts() & 32) != 0;
}

bool llama_z6_peer::keeps_experts() {
    return (z6_peer_parts() & 16) != 0;
}

bool llama_z6_peer::hot_reading(const ggml_tensor * up) const {
    return z6_peer_reading_on() && up != nullptr && pimpl->reading_layers.count(up) != 0;
}

const int32_t * llama_z6_peer::hot_slots(const ggml_tensor * up) const {
    if (!hot_reading(up)) {
        return nullptr;
    }
    return pimpl->reading_layers.at(up)->slots;
}

bool llama_z6_peer::hot_prepare(const ggml_tensor * up, const float * x, size_t nb_x, int n_tokens, int n_pairs, int n_jobs, float limit, hot_call & call) const {
    if (!hot_reading(up)) {
        return false;
    }
    if (call.device != nullptr || x == nullptr || n_tokens <= 0 || n_tokens > 2048 || n_pairs <= 0 || n_jobs <= 0 ||
            nb_x < LLAMA_Z6_HOT_N_EMBD*sizeof(float)) {
        return false;
    }
    impl::reading_layer * layer = pimpl->reading_layers.at(up).get();
    impl::reading_device * dev  = layer->device;
    if ((size_t) n_pairs > dev->max_pairs || (size_t) n_jobs > dev->max_jobs || !dev->mutex.try_lock()) {
        return false;
    }
    call.device   = dev;
    call.backend  = layer->backend;
    call.x        = dev->x;
    call.y        = dev->y;
    call.n_tokens = n_tokens;
    layer->call.n_tokens = n_tokens;
    layer->call.limit    = limit;
    return true;
}

void llama_z6_peer::hot_copy_x(const hot_call & call, const float * x, size_t nb_x, int token) const {
    if (call.x == nullptr || x == nullptr || token < 0 || token >= call.n_tokens || nb_x < LLAMA_Z6_HOT_N_EMBD*sizeof(float)) {
        return;
    }
    memcpy(call.x + (size_t) token*LLAMA_Z6_HOT_N_EMBD, (const uint8_t *) x + (size_t) token*nb_x, LLAMA_Z6_HOT_N_EMBD*sizeof(float));
}

bool llama_z6_peer::hot_launch(const ggml_tensor * up, const int32_t * pairs, const int32_t * jobs, int n_pairs, int n_jobs, hot_call & call) const {
    if (!hot_reading(up) || call.device == nullptr || pairs == nullptr || jobs == nullptr || n_pairs <= 0 || n_jobs <= 0) {
        return false;
    }
    impl::reading_layer * layer = pimpl->reading_layers.at(up).get();
    impl::reading_device * dev  = layer->device;
    if ((size_t) n_pairs > dev->max_pairs || (size_t) n_jobs > dev->max_jobs) {
        return false;
    }
    memcpy(dev->pairs, pairs, (size_t) n_pairs*sizeof(int32_t));
    memcpy(dev->jobs, jobs, (size_t) 3*n_jobs*sizeof(int32_t));
    layer->call.n_pairs = n_pairs;
    layer->call.n_jobs  = n_jobs;
    if (ggml_backend_graph_compute_async(layer->backend, layer->graph) != GGML_STATUS_SUCCESS) {
        ggml_backend_synchronize(layer->backend);
        dev->mutex.unlock();
        call = {};
        return false;
    }
    return true;
}

void llama_z6_peer::hot_cancel(hot_call & call) const {
    if (call.device == nullptr) {
        return;
    }
    impl::reading_device * dev = (impl::reading_device *) call.device;
    dev->mutex.unlock();
    call = {};
}

void llama_z6_peer::hot_wait(hot_call & call) const {
    if (call.device == nullptr) {
        return;
    }
    impl::reading_device * dev = (impl::reading_device *) call.device;
    ggml_backend_synchronize(call.backend);
    dev->mutex.unlock();
    call.device   = nullptr;
    call.backend  = nullptr;
    call.x        = nullptr;
    call.n_tokens = 0;
}

const float * llama_z6_peer::hot_result(const hot_call & call) const {
    return call.y;
}

bool llama_z6_peer::hot_adapt_on() {
    return z6_peer_adapt_on();
}

void llama_z6_peer::hot_count(const ggml_tensor * up, const int32_t * begin, int n_expert) const {
    pimpl->hot_count(up, begin, n_expert);
}

void llama_z6_peer::hot_reading_left(int32_t n_tokens) const {
    pimpl->hot_reading_left(n_tokens);
}

bool llama_z6_peer::hot_restore_due(int64_t n_tokens) const {
    return z6_peer_adapt_on() && n_tokens <= max_tokens && pimpl->any_adapted();
}

void llama_z6_peer::hot_restore_small() const {
    pimpl->hot_restore_small();
}

std::unique_ptr<llama_z6_peer> llama_z6_peer::init_hot_reading(const std::vector<hot_reading_layer> & layers) {
    if (layers.empty()) {
        return nullptr;
    }
    std::unique_ptr<llama_z6_peer> res(new llama_z6_peer());
    auto & im = *res->pimpl;
    for (const auto & d : layers) {
        if (d.up == nullptr || d.down == nullptr || d.owner == nullptr || d.helper == nullptr ||
                d.up->ne[0] != LLAMA_Z6_HOT_N_EMBD || d.up->ne[1] != LLAMA_Z6_HOT_N_FF ||
                d.down->ne[0] != LLAMA_Z6_HOT_N_FF || d.down->ne[1] != LLAMA_Z6_HOT_N_EMBD ||
                d.up->ne[2] != d.down->ne[2] || d.up->nb[2] != LLAMA_Z6_HOT_SIZE || d.down->nb[2] != LLAMA_Z6_HOT_SIZE) {
            return nullptr;
        }
        for (int32_t e : d.experts) {
            if (e < 0 || e >= d.up->ne[2]) {
                return nullptr;
            }
        }
        if (d.experts.empty()) {
            continue;
        }
        impl::pair p;
        p.owner  = d.owner;
        p.helper = d.helper;
        p.n_embd = d.up->ne[0];
        p.limit  = d.limit;
        impl::task t;
        t.il     = d.il;
        t.n_used = d.n_used;
        t.hot    = true;
        t.w[0]   = d.up;
        t.w[1]   = d.down;
        t.experts = d.experts;
        p.ctx_helper = impl::init_ctx(3, 0);
        if (p.ctx_helper == nullptr) {
            return nullptr;
        }
        for (auto & c : t.copy) {
            c = ggml_new_tensor_2d(p.ctx_helper.get(), GGML_TYPE_I8, LLAMA_Z6_HOT_SIZE, t.experts.size());
        }
        t.slots = ggml_new_tensor_1d(p.ctx_helper.get(), GGML_TYPE_I32, d.up->ne[2]);
        p.buf_helper.reset(ggml_backend_alloc_ctx_tensors(p.ctx_helper.get(), p.helper));
        if (t.copy[0] == nullptr || t.copy[1] == nullptr || t.slots == nullptr || !p.buf_helper) {
            return nullptr;
        }
        impl::copy_experts(t);
        p.tasks.push_back(std::move(t));
        im.pairs.push_back(std::move(p));
    }
    im.init_reading();
    return res;
}

std::unique_ptr<llama_z6_peer> llama_z6_peer::init(const llama_model & model, const std::vector<ggml_backend_t> & backends, llama_moe_cache * cache) {
    const int parts = z6_peer_parts();
    if (parts <= 0 || model.no_alloc() || model.arch != LLM_ARCH_NEMOCHONK) {
        return nullptr;
    }

    std::vector<ggml_backend_t> gpus;
    for (ggml_backend_t backend : backends) {
        if (ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            gpus.push_back(backend);
        }
    }
    if (gpus.size() < 2) {
        LLAMA_LOG_WARN("%s: LLAMA_Z6_DENSE_DIVISE needs two devices\n", __func__);
        return nullptr;
    }
    auto is_on = [](const ggml_tensor * w, ggml_backend_t backend) {
        return w != nullptr && w->buffer != nullptr && ggml_is_contiguous(w) &&
            ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer)) == ggml_backend_get_device(backend);
    };
    // a plain matmul, see llm_graph_context::build_lora_mm
    auto is_plain = [&](const ggml_tensor * w) {
        return !model.prec_policy.prec_acc.count(w) && !model.prec_policy.prec_src1.count(w) && model.hdmd.rot.empty() &&
            (w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_F32);
    };

    std::unique_ptr<llama_z6_peer> res(new llama_z6_peer());
    auto & im = *res->pimpl;
    im.layers.resize(model.layers.size());

    // half of the rows, for messages of whole float4
    auto half = [](const ggml_tensor * w) {
        return w->ne[1]/2/64*64;
    };

    // Z6 (L47)
    const char * signals = getenv("GGML_Z6_HOST_SEGNALI");
    const bool   experts = keeps_experts() && cache != nullptr && signals != nullptr && strcmp(signals, "1") == 0;
    if (keeps_experts() && !experts) {
        LLAMA_LOG_WARN("%s: LLAMA_Z6_DENSE_DIVISE: the experts need the MoE cache and GGML_Z6_HOST_SEGNALI=1\n", __func__);
    }
    const auto lines = experts ? z6_peer_read_experts() : std::map<std::pair<int, int>, std::vector<int32_t>>();

    std::vector<size_t> taken(gpus.size(), 0); // that each device takes from the others
    for (size_t a = 0; a < gpus.size(); ++a) {
        // any other device is idle meanwhile: the one with the most free memory
        size_t best   = 0;
        size_t helper = a;
        for (size_t b = 0; b < gpus.size(); ++b) {
            size_t free  = 0;
            size_t total = 0;
            ggml_backend_dev_memory(ggml_backend_get_device(gpus[b]), &free, &total);
            free -= std::min(free, taken[b]);
            if (b != a && (helper == a || free > best)) {
                helper = b;
                best   = free;
            }
        }
        int i_helper = -1; // among the devices of the model
        for (size_t i = 0; i < model.devices.size(); ++i) {
            if (model.devices[i].dev == ggml_backend_get_device(gpus[helper])) {
                i_helper = (int) i;
            }
        }

        // the experts are not needed for the rest: if they do not fit, without them
        for (const bool hot : { true, false }) {
            if (hot && lines.empty()) {
                continue;
            }
            impl::pair p;
            p.owner  = gpus[a];
            p.helper = gpus[helper];
            p.model  = &model;
            p.cache  = cache;
            p.n_embd = model.hparams.n_embd;
            p.limit  = model.hparams.relu_clamp;
            size_t size      = 0;
            int    n_queries = 0;
            int    n_keys    = 0;
            int    n_ffn     = 0;
            size_t n_experts = 0;
            for (int il = 0; il < (int) model.hparams.n_layer(); ++il) {
                const auto & l = model.layers[il];
                if ((parts & 1) != 0 && model.hparams.is_recr(il) && is_on(l.wk, p.owner) && is_plain(l.wk)) {
                    impl::task t;
                    t.il   = il;
                    t.keys = is_on(l.wq, p.owner) && is_plain(l.wq) && is_on(l.wv, p.owner) && is_plain(l.wv);
                    t.w[0] = l.wk;
                    size  += ggml_nbytes(l.wk);
                    // Z6 (L54)
                    const int64_t n_more = l.wv != nullptr ? z6_peer_n_values(l.wv->ne[1], l.ffn_up_exps != nullptr) : 0;
                    if (l.hc_moe_read != nullptr && is_on(l.wv, p.owner) && is_plain(l.wv) && l.wv->type == l.wk->type && l.wv->ne[0] == l.wk->ne[0] && n_more > 0) {
                        t.w[1]   = l.wv;
                        t.n_more = n_more;
                        size    += t.n_more*l.wv->nb[1];
                    }
                    p.tasks.push_back(t);
                    n_keys++;
                }
                // Z6 (L57)
                if ((parts & 64) != 0 && !model.hparams.is_recr(il) && is_on(l.wq, p.owner) && is_plain(l.wq)) {
                    impl::task t;
                    t.il   = il;
                    t.w[0] = l.wq;
                    size  += ggml_nbytes(l.wq);
                    p.tasks.push_back(t);
                    n_queries++;
                }
                // the graph of the helper goes with the first message
                const auto it = lines.find({ il, i_helper });
                if (hot && it != lines.end() && !p.tasks.empty() && is_on(l.ffn_latent_up, p.owner) && llama_z6_moe_cpu_rows_ok(l.ffn_up_exps, l.ffn_down_exps) &&
                        l.ffn_up_exps->ne[0] == LLAMA_Z6_HOT_N_EMBD && l.ffn_up_exps->ne[1] == LLAMA_Z6_HOT_N_FF && l.ffn_down_exps->ne[1] == LLAMA_Z6_HOT_N_EMBD) {
                    impl::task t;
                    t.il     = il;
                    t.n_used = model.hparams.n_expert_used(il);
                    t.hot    = true;
                    t.w[0]   = l.ffn_up_exps;
                    t.w[1] = l.ffn_down_exps;
                    for (int32_t e : it->second) {
                        if (e >= 0 && e < l.ffn_up_exps->ne[2]) {
                            t.experts.push_back(e);
                        }
                    }
                    if (!t.experts.empty()) {
                        size      += 2*t.experts.size()*LLAMA_Z6_HOT_SIZE;
                        n_experts += t.experts.size();
                        p.tasks.push_back(std::move(t));
                    }
                }
                // half of a dense block, or of a shared expert
                const bool shared = l.ffn_up_shexp != nullptr;
                const ggml_tensor * up   = shared ? l.ffn_up_shexp   : l.ffn_up;
                const ggml_tensor * down = shared ? l.ffn_down_shexp : l.ffn_down;
                if ((parts & (shared ? 8 : 4)) != 0 && is_on(up, p.owner) && is_on(down, p.owner) && is_plain(up) && is_plain(down) && half(up) > 0 && half(down) > 0) {
                    impl::task t;
                    t.il      = il;
                    t.ffn     = true;
                    t.w[0]    = up;
                    t.w[1]    = down;
                    t.rows[0] = half(up);
                    t.rows[1] = half(down);
                    size     += ggml_nbytes(up)/2 + ggml_nbytes(down)/2;
                    p.tasks.push_back(t);
                    n_ffn++;
                }
            }
            if ((parts & 2) != 0 && model.d2t == nullptr && is_on(model.output, p.owner) && is_plain(model.output)) {
                p.head      = model.output;
                p.head_rows = model.output->ne[1]/2/256*256;
                // Z6 (L64)
                if (z6_peer_candidates_on() && p.head->type == GGML_TYPE_Q8_0) {
                    p.head_tokens = z6_peer_read_head(p.head->ne[1], impl::top_multip);
                    if (p.in_two()) {
                        p.head_rows = p.head_tokens[0].size();
                    }
                }
                size += (p.head->ne[1] - p.head_rows)*p.head->nb[1];
            }
            if ((p.tasks.empty() && p.head == nullptr) || (hot && n_experts == 0)) {
                continue;
            }
            p.first = !p.tasks.empty() ? std::string(p.tasks[0].name()) + "-" + std::to_string(p.tasks[0].il) : "z6_peer_put_head";
            const int64_t t0 = ggml_time_us();
            if (!im.init_pair(p)) {
                LLAMA_LOG_WARN("%s: LLAMA_Z6_DENSE_DIVISE: the %s of %s are not divided with %s\n", __func__, hot ? "matmuls and experts" : "matmuls", ggml_backend_name(p.owner),
                    ggml_backend_name(p.helper));
                continue;
            }
            taken[helper] += size;
            for (size_t i = 0; i < p.tasks.size(); ++i) {
                const auto & t = p.tasks[i];
                auto & l = im.layers[t.il];
                l.pair = (int32_t) im.pairs.size();
                (t.hot ? l.hot : t.ffn ? l.ffn : l.keys) = (int32_t) i;
            }
            const int n_stream = (int) std::count_if(p.tasks.begin(), p.tasks.end(), [](const impl::task & t) { return t.stream; });
            if (z6_peer_messages_on()) {
                LLAMA_LOG_INFO("%s: LLAMA_Z6_MESSAGGI_UNITI: %d of %zu results come with the products of %s\n", __func__, n_stream, p.tasks.size() - p.n_hot(), ggml_backend_name(p.owner));
            }
            LLAMA_LOG_INFO("%s: LLAMA_Z6_DENSE_DIVISE: %s computes the keys of %d layers, the queries of %d others, half of %d feed forward blocks, %zu experts of %zu layers%s of %s, up to %d tokens, %.2f MiB, "
                "same values, %.1f s\n", __func__, ggml_backend_name(p.helper), n_keys, n_queries, n_ffn, n_experts, p.n_hot(), p.in_two() ? " and the first tokens of the head" : p.head != nullptr ? " and half of the head" : "",
                ggml_backend_name(p.owner), (int) max_tokens, size/1024.0/1024.0, (ggml_time_us() - t0)/1e6);
            im.pairs.push_back(std::move(p));
            break;
        }
    }
    if (im.pairs.empty()) {
        return nullptr;
    }
    im.init_reading();
    return res;
}

// a message of the owner in its graph
static ggml_tensor * z6_peer_send(const llm_graph_context & g, ggml_backend_t owner, ggml_tensor * put, const char * name, int32_t il) {
    ggml_backend_sched_set_tensor_backend(g.sched, put, owner);
    g.cb(put, name, il);
    return put;
}

bool llama_z6_peer::has(const llm_graph_context & g, int32_t il, const ggml_tensor * w) const {
    if (il < 0 || il >= (int32_t) pimpl->layers.size() || pimpl->layers[il].pair < 0 || pimpl->layers[il].keys < 0) {
        return false;
    }
    return pimpl->pairs[pimpl->layers[il].pair].tasks[pimpl->layers[il].keys].w[0] == w && pimpl->small(g);
}

// Z6 (L74): the op that computes x sends it. Its name is that of a message of the owner
static ggml_tensor * z6_peer_send_with(const llm_graph_context & g, ggml_backend_t owner, ggml_tensor * op, ggml_tensor * x, const std::vector<int64_t> & message, bool with_head,
        const char * name, int32_t il) {
    if (op == nullptr) {
        GGML_ABORT("LLAMA_Z6_MESSAGGI_UNITI: the input of layer %d is not that of LLAMA_Z6_FLUSSI_UNITI", il);
    }
    const int64_t addr = (intptr_t) message.data();
    op->op_params[GGML_INTERNAL_OP_PARAMS + 5] = with_head ? 1 : 0; // for before_split
    memcpy(&op->op_params[GGML_INTERNAL_OP_PARAMS + 6], &addr, sizeof(addr));
    z6_peer_send(g, owner, op, name, il);
    return x;
}

ggml_tensor * llama_z6_peer::build_put(const llm_graph_context & g, int32_t il, ggml_tensor * x) const {
    const impl::pair & p = pimpl->pairs[pimpl->layers[il].pair];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[0] == p.n_embd && ggml_nelements(x) == p.n_embd*g.n_tokens);
    if (p.tasks[pimpl->layers[il].keys].q8_1) {
        return z6_peer_send_with(g, p.owner, impl::hc_step_of(p, x), x, p.x_message, pimpl->head_pair(g) == &p, "z6_peer_put", il);
    }
    if (!ggml_is_contiguous(x)) {
        x = ggml_cont(g.ctx0, x);
    }
    return z6_peer_send(g, p.owner, impl::build_put(g.ctx0, x, p.state_owner, p.x, p.to_helper, pimpl->head_pair(g) == &p), "z6_peer_put", il);
}

ggml_tensor * llama_z6_peer::build_get(const llm_graph_context & g, int32_t il, ggml_tensor * ticket, ggml_tensor * first, ggml_tensor * last) const {
    const auto & p = pimpl->pairs[pimpl->layers[il].pair];
    const int64_t ne0 = p.tasks[pimpl->layers[il].keys].copy[0]->ne[1] + (first != nullptr ? first->ne[0] : 0) + (last != nullptr ? last->ne[0] : 0);
    ggml_tensor * res = impl::build_get(g.ctx0, ne0, g.n_tokens, { p.state_owner, ticket, first, last }, p.y, p.to_owner, p.late, 0);
    ggml_backend_sched_set_tensor_backend(g.sched, res, p.owner);
    g.cb(res, "z6_peer_get", il);
    return res;
}

bool llama_z6_peer::has_joined(const llm_graph_context & g, int32_t il) const {
    return il >= 0 && il < (int32_t) pimpl->layers.size() && pimpl->layers[il].pair >= 0 && pimpl->layers[il].keys >= 0 && pimpl->small(g) &&
        pimpl->pairs[pimpl->layers[il].pair].tasks[pimpl->layers[il].keys].stream;
}

std::vector<ggml_tensor *> llama_z6_peer::build_joined(const llm_graph_context & g, int32_t il, ggml_tensor * x, const std::vector<ggml_tensor *> & ws) const {
    const auto & p = pimpl->pairs[pimpl->layers[il].pair];
    const auto & t = p.tasks[pimpl->layers[il].keys];
    GGML_ASSERT(ws.size() >= 2 && t.stream);
    ggml_tensor * op = impl::build_mats(g.ctx0, x, ws, false, 2, t.message[1].data());
    ggml_backend_sched_set_tensor_backend(g.sched, op, p.owner);
    g.cb(op, "z6_peer_products", il);
    ggml_build_forward_expand(g.gf, op);

    std::vector<ggml_tensor *> res;
    size_t offset = 0;
    auto add = [&](int64_t n_rows) {
        res.push_back(ggml_view_2d(g.ctx0, op, n_rows, g.n_tokens, n_rows*sizeof(float), offset));
        offset += n_rows*g.n_tokens*sizeof(float);
    };
    add(ws[0]->ne[1] + t.copy[0]->ne[1] + ws[1]->ne[1]);
    for (size_t i = 2; i < ws.size(); ++i) {
        add(ws[i]->ne[1]);
    }
    return res;
}

ggml_tensor * llama_z6_peer::get_rest(int32_t il, ggml_tensor * w2) const {
    const auto & t = pimpl->pairs[pimpl->layers[il].pair].tasks[pimpl->layers[il].keys];
    GGML_ASSERT(t.n_more == 0 || t.w[1] == w2);
    return t.n_more > 0 ? t.own[1] : w2;
}

bool llama_z6_peer::has_ffn(const llm_graph_context & g, int32_t il, const ggml_tensor * up, const ggml_tensor * down) const {
    if (il < 0 || il >= (int32_t) pimpl->layers.size() || pimpl->layers[il].pair < 0 || pimpl->layers[il].ffn < 0) {
        return false;
    }
    const auto & t = pimpl->pairs[pimpl->layers[il].pair].tasks[pimpl->layers[il].ffn];
    return t.w[0] == up && t.w[1] == down && pimpl->small(g);
}

ggml_tensor * llama_z6_peer::build_ffn(const llm_graph_context & g, int32_t il, ggml_tensor * x) const {
    const auto & p = pimpl->pairs[pimpl->layers[il].pair];
    const auto & t = p.tasks[pimpl->layers[il].ffn];
    const bool with_head = pimpl->head_pair(g) == &p;
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[0] == p.n_embd && ggml_nelements(x) == p.n_embd*g.n_tokens);
    if (!ggml_is_contiguous(x)) {
        x = ggml_cont(g.ctx0, x);
    }
    auto get = [&](int64_t ne0, ggml_tensor * after, ggml_tensor * first, uint8_t * host, int32_t message) {
        ggml_tensor * res = impl::build_get(g.ctx0, ne0, g.n_tokens, { p.state_owner, after, first }, host, p.to_owner, p.late, message);
        ggml_backend_sched_set_tensor_backend(g.sched, res, p.owner);
        g.cb(res, "z6_peer_get_ffn", il);
        return res;
    };
    // the nodes in the order of the messages
    ggml_tensor * put = t.q8_1 ? z6_peer_send_with(g, p.owner, impl::hc_step_of(p, x), x, p.x_message, with_head, t.name(), il) :
        z6_peer_send(g, p.owner, impl::build_put(g.ctx0, x, p.state_owner, p.x, p.to_helper, with_head), t.name(), il);
    ggml_build_forward_expand(g.gf, put);
    ggml_tensor * hid = z6_peer_relu_sqr(g.ctx0, ggml_mul_mat(g.ctx0, t.own[0], x), p.limit);
    ggml_build_forward_expand(g.gf, hid);
    put = z6_peer_send(g, p.owner, impl::build_put(g.ctx0, hid, p.state_owner, p.hid_owner, p.to_helper, with_head), "z6_peer_put_hid", il);
    hid = get(t.w[1]->ne[0], put, hid, p.hid_helper, -1);
    ggml_tensor * y = ggml_mul_mat(g.ctx0, t.own[1], hid);
    return get(p.n_embd, put, y, p.y, 0);
}

const int64_t * llama_z6_peer::get_rows(const llm_graph_context & g, int32_t il) const {
    if (il < 0 || il >= (int32_t) pimpl->layers.size() || pimpl->layers[il].pair < 0 || pimpl->layers[il].hot < 0 || !pimpl->small(g)) {
        return nullptr;
    }
    return pimpl->pairs[pimpl->layers[il].pair].hot_params.data();
}

bool llama_z6_peer::has_head(const llm_graph_context & g, const ggml_tensor * w) const {
    const impl::pair * p = pimpl->head_pair(g);
    return p != nullptr && p->head == w;
}

ggml_tensor * llama_z6_peer::build_head(const llm_graph_context & g, ggml_tensor * x) const {
    const impl::pair * p = pimpl->head_pair(g);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[0] == p->n_embd && ggml_nelements(x) == p->n_embd*g.n_tokens);
    if (!ggml_is_contiguous(x)) {
        x = ggml_cont(g.ctx0, x);
    }
    ggml_build_forward_expand(g.gf, z6_peer_send(g, p->owner, impl::build_put(g.ctx0, x, p->state_owner, p->x, p->to_helper, true), "z6_peer_put_head", -1));
    const auto & call = p->get_call(g.n_tokens, true);
    g.res->z6_peer_logits  = call.logits;
    g.res->z6_peer_backend = p->helper;
    ggml_tensor * res = nullptr;
    if (p->in_two()) {
        res = impl::build_rows(g.ctx0, p->head, x, p->head_ids[0]);
        ggml_backend_sched_set_tensor_backend(g.sched, res, p->owner);
        g.res->z6_peer_others = call.others;
        for (int i = 0; i < 3; ++i) {
            g.res->z6_peer_tokens[i] = p->head_tokens[i].data();
        }
    } else {
        res = ggml_mul_mat(g.ctx0, p->head_owner, x);
    }
    // before anything on the helper (the rows of LLAMA_Z6_RIGHE_H): the scheduler waits for a device before it copies the inputs of its split
    ggml_build_forward_expand(g.gf, res);
    if (p->top_state[0] != nullptr) {
        ggml_tensor * top = impl::build_top(g.ctx0, res, p->top_state[0], p->top_host[0], 0, p->head_ids[0]);
        ggml_backend_sched_set_tensor_backend(g.sched, top, p->owner);
        g.cb(top, "z6_peer_top", -1);
        ggml_build_forward_expand(g.gf, top);
        for (int i = 0; i < 3; ++i) {
            g.res->z6_top[i] = i == 0 || p->top_state[i] != nullptr ? p->top_host[i] : nullptr;
        }
    }
    return res;
}

bool llama_z6_peer::wait_first() const {
    for (const auto & p : pimpl->pairs) {
        if (!p.in_two()) {
            continue;
        }
        int64_t t_start = 0;
        for (uint32_t k = 1; (int32_t) (__atomic_load_n(p.top_signal, __ATOMIC_ACQUIRE) - p.n_top) < 0; ++k) {
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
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
        return true;
    }
    return false;
}

bool llama_z6_peer::get_first(const uint8_t * const * host, int64_t row, std::vector<std::pair<int32_t, float>> & res) {
    res.clear();
    return impl::read_top(host[1], row, res);
}

bool llama_z6_peer::is_first(const llama_ubatch & ubatch) {
    if (ubatch.data == nullptr || ubatch.data->batch_idxs.size() != ubatch.n_tokens) {
        return false;
    }
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if ((uint32_t) ubatch.data->batch_idxs[i] != i) {
            return false;
        }
    }
    return true;
}

bool llama_z6_peer::has_rows(const llm_graph_context & g) const {
    const impl::pair * p = pimpl->head_pair(g);
    return p != nullptr && p->in_two() && g.res->z6_peer_logits != nullptr && g.h_nextn_dev != nullptr && g.h_nextn_dev->ne[0] == p->n_embd && ggml_is_contiguous(g.h_nextn_dev) &&
        ggml_backend_buft_get_device(ggml_backend_buffer_get_type(g.h_nextn_dev->buffer)) == ggml_backend_get_device(p->helper) && is_first(g.ubatch);
}

void llama_z6_peer::put_rows(int64_t n_tokens, ggml_tensor * dst) {
    for (auto & p : pimpl->pairs) {
        if (!p.in_two()) {
            continue;
        }
        GGML_ASSERT(n_tokens >= 1 && n_tokens <= max_tokens && n_tokens <= dst->ne[1]);
        if (!p.ctx_rows) {
            p.ctx_rows = impl::init_ctx(max_tokens, 0);
            for (int64_t i = 0; i < max_tokens; ++i) {
                p.rows[i] = ggml_new_tensor_2d(p.ctx_rows.get(), GGML_TYPE_F32, p.n_embd, i + 1);
            }
        }
        ggml_tensor * rows = p.rows[n_tokens - 1];
        rows->buffer = dst->buffer;
        rows->data   = dst->data;
        ggml_backend_tensor_copy_async(p.helper, p.helper, p.get_call(n_tokens, true).x, rows);
        return;
    }
    GGML_ABORT("LLAMA_Z6_TESTA_PRIMA: no rows");
}

void llama_z6_peer::launch_others(int64_t n_tokens) {
    for (auto & p : pimpl->pairs) {
        ggml_cgraph * graph = p.in_two() ? p.get_call(n_tokens, true).graph_others : nullptr;
        if (graph != nullptr && ggml_backend_graph_compute_async(p.helper, graph) != GGML_STATUS_SUCCESS) {
            GGML_ABORT("LLAMA_Z6_TESTA_PRIMA: failed to launch the graph of %s", ggml_backend_name(p.helper));
        }
    }
}

bool llama_z6_peer::get_top(const uint8_t * const * host, int64_t row, std::vector<std::pair<int32_t, float>> & res) {
    res.clear();
    return impl::read_top(host[0], row, res) && impl::read_top(host[1], row, res) && (host[2] == nullptr || impl::read_top(host[2], row, res));
}

void llama_z6_peer::before_split(ggml_backend_t backend, ggml_cgraph * graph) {
    for (auto & p : pimpl->pairs) {
        if (p.owner != backend) {
            continue;
        }
        const int n_nodes = ggml_graph_n_nodes(graph);
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op != GGML_OP_CUSTOM || strncmp(node->name, "z6_peer_put", 11) != 0) {
                continue;
            }
            // the graph of the helper has the calls of all the layers: it goes with the first one
            if (p.first == node->name) {
                check();
                const bool    is_step  = node->type == GGML_TYPE_F32; // Z6 (L74): not a message of its own, see z6_peer_send_with
                const int64_t n_tokens = ggml_nelements(node->src[0])/(is_step ? 3 : 1)/p.n_embd;
                GGML_ASSERT(n_tokens >= 1 && n_tokens <= max_tokens);
                const bool   with_head = node->op_params[GGML_INTERNAL_OP_PARAMS + (is_step ? 5 : 4)] != 0;
                const auto & call      = p.get_call(n_tokens, with_head);
                p.n_top += with_head ? 1 : 0;
                if (ggml_backend_graph_compute_async(p.helper, call.graph) != GGML_STATUS_SUCCESS) {
                    GGML_ABORT("LLAMA_Z6_DENSE_DIVISE: failed to launch the graph of %s", ggml_backend_name(p.helper));
                }
            }
            break;
        }
    }
}

void llama_z6_peer::check() const {
    for (const auto & p : pimpl->pairs) {
        if (const uint32_t n = __atomic_load_n(p.late, __ATOMIC_ACQUIRE); n != 0) {
            GGML_ABORT("LLAMA_Z6_DENSE_DIVISE: %s and %s did not wait for each other any longer at message %u, the results are not valid", ggml_backend_name(p.owner),
                ggml_backend_name(p.helper), n);
        }
    }
}
