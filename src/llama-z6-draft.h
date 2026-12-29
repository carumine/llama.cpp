#pragma once

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <memory>

struct llm_graph_context;

// Z6 (L49): LLAMA_Z6_EMBD_SCHEDA=1: the device reads the rows of the token embeddings of a small ubatch from host memory by itself. Without it the CPU
// computes them, and a graph of the target starts with a split of the CPU and with the copy of its result
//
// Z6 (L50): LLAMA_Z6_CATENA=1: one graph of the MTP draft does all its work between two batches of the target: the keys and the values of the tokens that the
// target has accepted, then the drafts, each one from the token of the draft before, which does not pass through the host
//
// Z6 (L51): LLAMA_Z6_CATENA=2: the target too starts before the host knows these tokens: it reads them on the device, after the graph of the draft
struct llama_z6_draft {
    static constexpr int32_t max_draft  = 4; // tokens of a graph
    static constexpr int64_t max_tokens = 8; // of the ubatches whose embeddings the device reads

    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;
    ggml_backend_buffer_ptr buf_host;

    ggml_tensor      * slots = nullptr; // I32, on the device: the tokens of the last draft and the state of ggml_internal_draft_token
    volatile int32_t * host  = nullptr; // for each slot how many times it was written, then its token

    uint32_t n_graphs[max_draft] = {}; // graphs that write each slot, by the host
    int32_t  n_unknown           = 0;  // the last tokens of the next batch of the target, whose ids are in the slots
    bool     target_reads        = false; // the last graph of the target for a few tokens can read the slots

    // the value of LLAMA_Z6_CATENA
    static int level();

    // on the device of the rows of the hidden states of the target, nullptr if it is off or the device cannot
    static std::unique_ptr<llama_z6_draft> init(ggml_backend_dev_t dev);

    // true if the backend can compute the graphs of the draft: rows of this table, tokens of these logits
    bool supports(ggml_backend_t backend, const ggml_tensor * table, int64_t n_logits, ggml_tensor * d2t) const;

    // waits for the first n tokens of the last graph, false if they do not come
    bool get(int32_t * tokens, int32_t n) const;

    // the backend of the graph on the device of w, nullptr if there is none
    static ggml_backend_t backend_of(const llm_graph_context & g, const ggml_tensor * w);

    // true if the backend can read the rows of this table for the tokens of the graph
    static bool has_rows(const llm_graph_context & g, ggml_backend_t backend, const ggml_tensor * table);

    // slots: the id -1 - i stands for slots[i], or nullptr
    static ggml_tensor * build_rows(const llm_graph_context & g, ggml_backend_t backend, const ggml_tensor * table, ggml_tensor * ids, ggml_tensor * slots);

    // the token embeddings of the ubatch of the target, computed by the backend. nullptr if it cannot, or with the variables off
    static ggml_tensor * build_embd(const llm_graph_context & g, ggml_backend_t backend, const ggml_tensor * table);

    // the token with the largest logit, d2t: the token of each logit, or nullptr
    ggml_tensor * build_token(const llm_graph_context & g, ggml_backend_t backend, ggml_tensor * logits, ggml_tensor * d2t, int32_t slot) const;
};
