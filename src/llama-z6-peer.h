#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

struct llama_model;
struct llama_ubatch;
struct llm_graph_context;
class  llama_moe_cache;

// Z6 (L38): LLAMA_Z6_DENSE_DIVISE=<parts>: the devices of a model that is split by layers work one after the other, each one is idle while the others
// compute their layers. For the small ubatches, whose time goes into reading the weights, one of those that are idle computes a part of the matmuls from a
// copy of these weights. The parts are the sum of:
//   1  the key projection of the recurrent attention of NemoChonk, half of the weights that this attention reads
//   2  half of the rows of the output head, when all the tokens have an output
//   4  half of the rows of the two matmuls of the dense feed forward blocks
//   8  the same for the shared experts
//   16 Z6 (L47): the experts of LLAMA_Z6_ESPERTI_CALDI=file, of those that the CPU computes (LLAMA_Z6_ESPERTI_GEN_TUTTI=1, LLAMA_Z6_SQUADRA=1,
//      GGML_Z6_HOST_SEGNALI=1). The file has a line for each layer and device, "layer@device: expert expert ...", with the number of the device among
//      those of the model. The set never changes, and the values are those of the CPU
//   32 Z6 (L54), with part 1: in the layers with experts the input of the keys goes to the peer before the router, that the attention does not need. The
//      peer has then more time than for the keys: it computes the first rows of the values too, LLAMA_Z6_VALORI_QUOTA of them (0.33)
//   64 Z6 (L57): the queries of the other attention, during its indexer
// Z6 (L64): LLAMA_Z6_TESTA_PRIMA=file, with part 2 and LLAMA_Z6_CANDIDATI=1: instead of the last half of the head, the helper has its rows for the tokens
// of the file (one for each line): nearly all those that the model chooses. Their candidates are in host memory while the owner is still computing the
// other rows. The host chooses from them and launches the draft on the device of the helper, that has nothing else to do, then it chooses again from all of
// them. LLAMA_Z6_TESTA_PRIMA_ALTRE=n: the helper computes n of the other rows too, after these (0)
// Z6 (L74): LLAMA_Z6_MESSAGGI_UNITI=1, with LLAMA_Z6_FLUSSI_UNITI=1: the messages of part 1 go with the kernels, that before waited for them with nothing else to
// do: the one that computes the input sends it, the products of the peer go to the owner while they are computed, and the owner takes them while it computes its own
// The two devices pass the input and the result to each other through host memory (see ggml_internal_peer_put). The values do not change: each row of
// a product is computed by the same kernel
class llama_z6_peer {
public:
    static constexpr int64_t max_tokens = 4;
    static constexpr int32_t max_top_k  = 64; // of get_top

    // nullptr without the variable, or if no layer can be divided
    static std::unique_ptr<llama_z6_peer> init(const llama_model & model, const std::vector<ggml_backend_t> & backends, llama_moe_cache * cache);

    // Z6 (L101): a hot layer without the rest of the peer, for tests and for initializing reading only
    struct hot_reading_layer {
        const ggml_tensor * up = nullptr;
        const ggml_tensor * down = nullptr;
        std::vector<int32_t> experts;
        ggml_backend_t owner = nullptr;
        ggml_backend_t helper = nullptr;
        int32_t il = 0;
        int32_t n_used = 1;
        float limit = 0.0f;
    };
    static std::unique_ptr<llama_z6_peer> init_hot_reading(const std::vector<hot_reading_layer> & layers);
    static bool hot_adapt_on();

    // true with part 16
    static bool keeps_experts();

    // Z6 (L101): the state of one asynchronous hot-expert call in reading
    struct hot_call {
        void           * device  = nullptr;
        ggml_backend_t   backend = nullptr;
        float          * x       = nullptr;
        const float    * y       = nullptr;
        int32_t          n_tokens = 0;
    };

    // true if up has a prepared graph for LLAMA_Z6_CALDI_LETTURA=1
    bool hot_reading(const ggml_tensor * up) const;
    // the position of each expert in copy[0] and copy[1], or nullptr
    const int32_t * hot_slots(const ggml_tensor * up) const;
    // reserves the helper before the thread barrier
    bool hot_prepare(const ggml_tensor * up, const float * x, size_t nb_x, int n_tokens, int n_pairs, int n_jobs, float limit, hot_call & call) const;
    // copies one input row while the thread quantizes it
    void hot_copy_x(const hot_call & call, const float * x, size_t nb_x, int token) const;
    // starts a graph without waiting; the call must be waited with hot_wait
    bool hot_launch(const ggml_tensor * up, const int32_t * pairs, const int32_t * jobs,
            int n_pairs, int n_jobs, hot_call & call) const;
    void hot_cancel(hot_call & call) const;
    void hot_wait(hot_call & call) const;
    const float * hot_result(const hot_call & call) const;

    // Z6 (L101): decayed counts of large blocks and adaptive expert swaps between blocks
    void hot_count(const ggml_tensor * up, const int32_t * begin, int n_expert) const;
    void hot_reading_left(int32_t n_tokens) const;
    void hot_restore_small() const;
    // true if a batch of n_tokens needs the list of the generation back
    bool hot_restore_due(int64_t n_tokens) const;

    ~llama_z6_peer();

    // true if the peer of the device of layer il computes the product with w for this graph
    bool has(const llm_graph_context & g, int32_t il, const ggml_tensor * w) const;

    // the product of the weights of the layer and x, in two steps: put sends x, get waits for the result
    // the nodes that are added to the graph between the two are computed meanwhile
    // first, last: the result comes between them in each row, or nullptr
    ggml_tensor * build_put(const llm_graph_context & g, int32_t il, ggml_tensor * x) const;
    ggml_tensor * build_get(const llm_graph_context & g, int32_t il, ggml_tensor * ticket, ggml_tensor * first = nullptr, ggml_tensor * last = nullptr) const;

    // true if put goes before the router of the layers with experts (part 32)
    static bool puts_early();

    // Z6 (L74): true if the result comes with the products of the owner: build_joined instead of build_get
    bool has_joined(const llm_graph_context & g, int32_t il) const;

    // the products of x and these weights: [0] is one matrix with those of ws[0], the rows of the peer and those of ws[1], then the products of ws[2], ws[3] ...
    std::vector<ggml_tensor *> build_joined(const llm_graph_context & g, int32_t il, ggml_tensor * x, const std::vector<ggml_tensor *> & ws) const;

    // the rows of w2 whose products the peer does not send after those of the first weights
    ggml_tensor * get_rest(int32_t il, ggml_tensor * w2) const;

    // true if the peer computes a half of the feed forward block of the layer, with these weights and a squared relu, for this graph
    bool has_ffn(const llm_graph_context & g, int32_t il, const ggml_tensor * up, const ggml_tensor * down) const;

    ggml_tensor * build_ffn(const llm_graph_context & g, int32_t il, ggml_tensor * x) const;

    // Z6 (L47): the signals of the peer for the call of the experts of layer il (see llama_moe_cache::z6_build_all and ggml_internal_hot_rows), nullptr if
    // it computes none of them for this graph
    const int64_t * get_rows(const llm_graph_context & g, int32_t il) const;

    // true if the peer computes the last rows of the output head w for this graph
    bool has_head(const llm_graph_context & g, const ggml_tensor * w) const;

    // the product of the first rows of the head and x, those of the peer are in res->z6_peer_logits
    // with LLAMA_Z6_CANDIDATI the values for a top-k are also in the host memory res->z6_top, after the graph
    ggml_tensor * build_head(const llm_graph_context & g, ggml_tensor * x) const;

    // the token and the logit of the values of a row: all those that can be among the max_top_k largest ones, in any order. false: too many of them
    static bool get_top(const uint8_t * const * host, int64_t row, std::vector<std::pair<int32_t, float>> & res);

    // Z6 (L64): waits until get_first has the values of the last graph with the head. false if the head is not divided in that way, or if they do not come
    bool wait_first() const;

    // as get_top, only from the tokens of LLAMA_Z6_TESTA_PRIMA
    static bool get_first(const uint8_t * const * host, int64_t row, std::vector<std::pair<int32_t, float>> & res);

    // Z6 (L64): true if the graph with the head can leave to put_rows the rows of h_nextn_dev: the helper has them, as the input of the head
    bool has_rows(const llm_graph_context & g) const;

    // true if the tokens of the ubatch are the first ones of the batch, in its order
    static bool is_first(const llama_ubatch & ubatch);

    // after the launch of that graph: its rows to the first ones of dst, on the stream of the helper
    void put_rows(int64_t n_tokens, ggml_tensor * dst);

    // then the rows of the head of LLAMA_Z6_TESTA_PRIMA_ALTRE (llm_graph_result::z6_peer_others), so that nobody waits for them to read those above
    void launch_others(int64_t n_tokens);

    // before a split of a graph is computed: launches the graph of the peer, if the split has the calls of its layers
    void before_split(ggml_backend_t backend, ggml_cgraph * graph);

    // aborts if a device did not wait for the other one any longer: the results are not valid
    void check() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;

    llama_z6_peer();
};

// Z6 (L43): true if what is between two blocks of this model is one op, that sends the input of the next block (in models/nemochonk.cpp)
bool llama_z6_hc_steps_on(const llama_model & model);
