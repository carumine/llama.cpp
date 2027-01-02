#include "models.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-z6-moe-cpu.h"
#include "llama-z6-draft.h"
#include "llama-z6-peer.h"

#include "ggml-cpp.h"

#include <array>
#include <utility>
#include <vector>

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space");
    }
    hparams.router_bias_on_logits = bias == "logit";
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_embd == 0 || hparams.n_embd > INT32_MAX) {
        throw std::runtime_error("invalid NemoChonk embedding length");
    }
    const uint64_t max_elements = INT64_MAX / sizeof(float);
    const uint64_t max_width    = std::min<uint64_t>(INT32_MAX, max_elements / hparams.n_embd);
    if (hparams.indexer_head_size == 0 || hparams.indexer_n_head == 0 ||
            hparams.indexer_n_head > max_width / hparams.indexer_head_size) {
        throw std::runtime_error("invalid NemoChonk indexer dimensions");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            hparams.n_head() > max_width / hparams.n_embd_head_k()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    if (hparams.n_layer_nextn > 1 || hparams.n_layer() == 0) {
        throw std::runtime_error("invalid NemoChonk layer count");
    }
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
        if (i >= hparams.n_layer() && (hparams.is_recr(i) || !hparams.n_ff_exp(i) || hparams.n_ff(i))) {
            throw std::runtime_error("expected a NemoChonk MTP attention and MoE layer");
        }
        if (!hparams.is_recr(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) > max_width) {
            throw std::runtime_error(format("invalid NemoChonk FFN size in layer %u", i));
        }
        if (hparams.n_ff_exp(i) == 0) {
            continue;
        }
        if (hparams.n_expert_used(i) == 0 || hparams.n_expert_used(i) > hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk active expert count in layer %u", i));
        }
        if (hparams.moe_latent_size == 0 || hparams.moe_latent_size > max_width ||
                hparams.n_ff_exp(i) > max_width ||
                hparams.n_ff_exp(i) > max_elements / hparams.moe_latent_size / hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk expert dimensions in layer %u", i));
        }
    }
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;

    const auto nf = nextn_flags(ml);
    // Z6 (LLAMA_Z6_MTP_TESTA_CONDIVISA=1): nel file della sola testa MTP token_embd e output sono quelli del bersaglio
    // (stesso sha256 per Nano, PIANO L5): TENSOR_SKIP li controlla nel file e li conta senza allocarli né leggerli,
    // così anche la misura del fit (no_alloc) non li conta; li lega llama_model_z6_condividi_testa prima del contesto.
    // Spenta: flag 0 come prima.
    const int testa = nf.trunk && llama_z6_mtp_testa_condivisa() ? TENSOR_SKIP : 0;
    if (testa) {
        for (const llm_tensor t : { LLM_TENSOR_TOKEN_EMBD, LLM_TENSOR_OUTPUT }) {
            if (const ggml_tensor * meta = ml.get_tensor_meta(tn(t, "weight").str().c_str())) {
                z6_testa_dal_file.push_back(*meta); // nome, tipo e forma nel file, per il controllo al legame
            }
        }
        LLAMA_LOG_INFO("%s: Z6: token_embd and output are not loaded, the draft takes them from the target (LLAMA_Z6_MTP_TESTA_CONDIVISA=1)\n", __func__);
    }
    // Z6 (L12): a draft file with a reduced head, as DFlash and EAGLE3 have: d2t maps the rows of its head to the target token ids
    int64_t n_vocab_head = n_vocab;
    if (nf.trunk && !testa) {
        if (const ggml_tensor * meta = ml.get_tensor_meta("d2t")) {
            n_vocab_head = meta->ne[0];
            d2t = create_tensor(tn(LLM_TENSOR_D2T), {n_vocab_head}, 0);
            LLAMA_LOG_INFO("%s: Z6: the draft head has %lld of the %lld tokens (d2t)\n", __func__, (long long) n_vocab_head, (long long) n_vocab);
        }
    }
    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, testa);
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab_head}, testa);
    if (nf.trunk && !ml.load_mtp) {
        throw std::runtime_error("load the NemoChonk MTP head as a draft model");
    }
    if (!nf.trunk) {
        output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
        hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);
    }

    for (int i = nf.trunk ? n_layer : 0; i < n_layer_all; ++i) {
        auto & l = layers[i];
        const bool draft = i >= n_layer;
        const int flags = draft ? nf.mtp : 0;

        l.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, flags);
        if (draft) {
            l.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2*n_embd, n_embd}, flags);
            l.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, flags);
            l.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, flags);
            l.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, flags);
        } else {
            l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, 0);
            l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (hparams.is_recr(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.wg         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, flags);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, flags);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, flags);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, flags);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, flags);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, flags);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, flags);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, flags);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, flags);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, flags);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, flags);
        }

        if (!hparams.n_ff(i) && !hparams.n_ff_exp(i)) {
            continue;
        }

        l.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, flags);
        if (!draft) {
            l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, 0);
            l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (!hparams.n_ff_exp(i)) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = hparams.n_ff_exp(i);

            if (!draft) {
                l.hc_moe_read = create_tensor(tn(LLM_TENSOR_HC_MOE_READ, "weight", i), {n_stream}, 0);
            }
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, draft ? flags | TENSOR_NOT_REQUIRED : 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, flags);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, flags);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, flags);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, flags);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, flags);
            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert}, flags);
            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert}, flags);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, flags);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, flags);
        }
    }
}

llama_model::memory_layers llama_model_nemochonk::get_memory_layers(const llama_memory_params & params, const llama_cparams &) const {
    memory_layers res = get_memory_layers_trunk();

    if (hparams.indexer_head_size > 0) {
        // QSA runs on the dense-attention layers only
        res.idx = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il); };
    }

    // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        res.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };
        res.recr = [](uint32_t)        { return false; };
        if (res.idx) {
            res.idx = [this](uint32_t il) { return il >= hparams.n_layer(); };
        }
    }

    // a null idx filter means the GGUF has no indexer tensors
    res.use_idx = true;

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// Z6 (L45): LLAMA_Z6_BOZZA_SOLO_KV=1: a batch of the draft without outputs (the prompt, the tokens that the target has just verified) only stores the keys and
// the values of the MTP block, which are functions of the input of the block: its attention, its experts and its head would be computed for nothing
static bool z6_mtp_store_only() {
    static const bool on = [] {
        const char * env = getenv("LLAMA_Z6_BOZZA_SOLO_KV");
        const bool   res = env != nullptr && atoi(env) != 0;
        if (res) {
            LLAMA_LOG_INFO("Z6: LLAMA_Z6_BOZZA_SOLO_KV=1, the batches of the draft without outputs only store keys and values\n");
        }
        return res;
    }();
    return on;
}

llama_model_nemochonk::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const bool draft = params.gtype == LLM_GRAPH_TYPE_DECODER_MTP;
    if (draft ? !hparams.n_layer_nextn || !model.layers[n_layer].nextn.eh_proj : !model.output_norm) {
        throw std::runtime_error("missing NemoChonk weights for the requested context");
    }
    // Z6 (LLAMA_Z6_MTP_TESTA_CONDIVISA): la bozza caricata senza testa la riceve dal bersaglio prima del contesto
    // (llama_model_z6_condividi_testa). Solo la misura della memoria (no_alloc) non ha bersaglio: lì niente logit
    // (una riga da 1 MiB: n_outputs_max = 1) e l'embedding dall'ingresso embd, della stessa forma del get_rows.
    const bool senza_testa = model.output == nullptr || model.tok_embd == nullptr;
    if (senza_testa && !model.no_alloc()) {
        throw std::runtime_error("Z6: the NemoChonk MTP draft has no head of the target, see llama_model_z6_condividi_testa");
    }
    z6_lettura_all = z6_indexer_reading_all(draft);
    auto * inp = build_inp_mem_hybrid(!z6_lettura_all);
    if (draft && cparams.z6_chain > 0) {
        build_mtp_chain(inp);
        return;
    }
    if (draft && n_outputs == 0 && z6_mtp_store_only()) {
        build_mtp(inp);
        return;
    }
    auto * ids = build_inp_out_ids();
    auto * x = draft ? build_mtp(inp) : build_trunk(inp);
    if (crop_before_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    res->t_h_nextn = x;
    if (crop_after_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;
    if (!senza_testa) {
        if (!draft && z6_peer != nullptr && z6_peer->has_head(*this, model.output)) {
            res->t_logits = z6_peer->build_head(*this, x); // Z6 (L38)
        } else {
            res->t_logits = build_lora_mm(model.output, x);
        }
        if (model.d2t) {
            // Z6 (L12): the tokens outside the reduced head get -inf, as in llama_model_dflash::graph_base::build_logits
            const int64_t n_head_rows = res->t_logits->ne[0];
            const int64_t n_outputs   = res->t_logits->ne[1];
            const int64_t n_vocab     = (int64_t) model.vocab.n_tokens();
            GGML_ASSERT(model.d2t->type == GGML_TYPE_I64 && model.d2t->ne[0] == n_head_rows);
            auto * logits = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab, n_outputs), -INFINITY);
            logits = ggml_set_rows(ctx0, logits,
                    ggml_reshape_3d(ctx0, res->t_logits, 1, n_head_rows, n_outputs),
                    ggml_reshape_3d(ctx0, model.d2t, n_head_rows, 1, 1));
            res->t_logits = ggml_reshape_2d(ctx0, logits, n_vocab, n_outputs);
        }
        cb(res->t_logits, "result_output", -1);
    }
}

// Z6 (L40): LLAMA_Z6_MESCOLA_PRIMA=1: the part of a layer that does not need the experts is computed before the graph waits for them, the mix of the
// streams too. The same ops in another order
static bool z6_mix_early() {
    static const bool on = [] {
        const char * env = getenv("LLAMA_Z6_MESCOLA_PRIMA");
        return env != nullptr && strcmp(env, "1") == 0;
    }();
    return on;
}

// Z6 (L43): LLAMA_Z6_FLUSSI_UNITI=1: what is between two blocks, the write of the streams with the update of the first one and the reads of the next one, is
// one op instead of 5 to 14 (ggml_internal_hc_step). The values do not change. For the small ubatches, where a kernel costs as much as its launch
struct z6_hc_steps {
    // a write that the next read will do
    ggml_tensor * mix        = nullptr;
    ggml_tensor * weights    = nullptr;
    ggml_tensor * updates[2] = {};

    static constexpr int64_t max_tokens = 4;

    static bool enabled(const llama_model & model, int64_t n_embd) {
        static const bool env = [] {
            const char * v = getenv("LLAMA_Z6_FLUSSI_UNITI");
            return v != nullptr && strcmp(v, "1") == 0;
        }();
        if (!env || model.no_alloc()) {
            return false;
        }
        static const llama_model * checked = nullptr;
        static bool                ok      = false;
        if (checked != &model) {
            ok      = check(model, n_embd);
            checked = &model;
            LLAMA_LOG_INFO("Z6: LLAMA_Z6_FLUSSI_UNITI=1%s\n", ok ? ", one op for the streams between two blocks" : ": not for this model or its devices");
        }
        return ok;
    }

    static ggml_backend_dev_t device(const ggml_tensor * w) {
        return w != nullptr && w->buffer != nullptr ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer)) : nullptr;
    }

    static bool same_device(std::initializer_list<const ggml_tensor *> ws) {
        const ggml_backend_dev_t dev = device(*ws.begin());
        if (dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            return false;
        }
        for (const auto * w : ws) {
            if (device(w) != dev) {
                return false;
            }
        }
        return true;
    }

    // the op needs diagonal BF16 mixes, F32 weights and a device that has it
    static bool check(const llama_model & model, int64_t n_embd) {
        if (!same_device({ model.hc_head_read, model.output_norm })) {
            return false;
        }
        ggml_init_params params = { ggml_tensor_overhead()*32, nullptr, true };
        for (int il = 0; il < (int) model.hparams.n_layer(); ++il) {
            const auto & l = model.layers[il];
            if (l.hc_moe_read != nullptr && !same_device({ l.hc_attn_read, l.hc_moe_read, l.ffn_pre_exp_norm })) {
                return false;
            }
            for (const auto & w : { std::array<ggml_tensor *, 4>{ l.hc_attn_mix, l.hc_attn_write, l.hc_attn_read, l.attn_norm },
                                    std::array<ggml_tensor *, 4>{ l.hc_ffn_mix,  l.hc_ffn_write,  l.hc_ffn_read,  l.ffn_norm  } }) {
                if (w[0] == nullptr && w[3] == nullptr) { // a layer without a feed forward block
                    continue;
                }
                if (!same_device({ w[0], w[1], w[2], w[3] }) || w[0]->type != GGML_TYPE_BF16 || ggml_nelements(w[0]) != 9) {
                    return false;
                }
                ggml_bf16_t mix[9];
                ggml_backend_tensor_get(w[0], mix, 0, sizeof(mix));
                for (int i = 0; i < 9; ++i) {
                    if (i % 4 != 0 && (mix[i].bits & 0x7fff) != 0) {
                        return false;
                    }
                }
                ggml_context_ptr ctx { ggml_init(params) };
                z6_hc_steps steps;
                auto * x  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 3, n_embd);
                auto * u  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_embd);
                steps.write(w[0], w[1], u, u);
                std::array<ggml_tensor *, 2> res = {};
                if (!ggml_backend_dev_supports_op(device(w[0]), steps.build(ctx.get(), x, n_embd, 1, 1.0f, { { w[2], w[3] } }, res)->view_src)) {
                    return false;
                }
            }
        }
        return true;
    }

    void write(ggml_tensor * m, ggml_tensor * w, ggml_tensor * u0, ggml_tensor * u1) {
        GGML_ASSERT(mix == nullptr);
        mix        = m;
        weights    = w;
        updates[0] = u0;
        updates[1] = u1;
    }

    // does the write, if there is one, then the reads (weights, norm), returns the streams
    // Z6 (L74): llama_z6_peer adds a message to these params
    ggml_tensor * build(ggml_context * ctx, ggml_tensor * streams, int64_t n_embd, int64_t n_tokens, float eps,
            const std::vector<std::pair<ggml_tensor *, ggml_tensor *>> & reads, std::array<ggml_tensor *, 2> & res) {
        const int64_t n_x   = n_embd*n_tokens;
        const int     n_new = mix == nullptr ? 0 : updates[1] == nullptr ? 1 : 2;
        // the matmuls of a read use its q8_1 rows, 36 bytes for 32 values. Without the streams next to them nothing keeps them until the last matmul ends
        const bool    q8_1  = n_new > 0;
        const int64_t n_s   = n_new > 0 ? 3*n_x : 0;

        std::vector<ggml_tensor *> args = { streams };
        for (int i = 0; i < n_new; ++i) {
            args.push_back(ggml_is_contiguous(updates[i]) ? updates[i] : ggml_cont(ctx, updates[i]));
        }
        if (n_new > 0) {
            args.push_back(mix);
            args.push_back(weights);
        }
        for (const auto & r : reads) {
            args.push_back(r.first);
            args.push_back(r.second);
        }
        ggml_tensor * op = ggml_custom_4d(ctx, GGML_TYPE_F32, n_s + (int64_t) reads.size()*(n_x + (q8_1 ? n_x/32*9 : 0)), 1, 1, 1, args.data(), (int) args.size(),
            nullptr, 1, const_cast<char *>("ggml_internal_hc_step"));
        struct {
            int32_t n_embd, n_update, n_read;
            float   eps;
            int32_t q8_1, with_head;
            int64_t message;
        } params = { (int32_t) n_embd, n_new, (int32_t) reads.size(), eps, q8_1, 0, 0 };
        memcpy(&op->op_params[GGML_INTERNAL_OP_PARAMS], &params, sizeof(params));

        for (size_t i = 0; i < reads.size(); ++i) {
            res[i] = ggml_view_2d(ctx, op, n_embd, n_tokens, n_embd*sizeof(float), (n_s + i*n_x)*sizeof(float));
        }
        mix = nullptr;
        return n_new > 0 ? ggml_view_2d(ctx, op, 3, n_x, 3*sizeof(float), 0) : streams;
    }
};

bool llama_z6_hc_steps_on(const llama_model & model) {
    return model.hparams.dsv4_hc_mult == 3 && z6_hc_steps::enabled(model, model.hparams.n_embd);
}

// Z6 (L61): LLAMA_Z6_PRODOTTI_UNITI=1: the products of the weights of a layer and the same input are one op (ggml_internal_mul_mats) instead of one each: a kernel
// ends on a device that its last blocks do not fill, and the next one starts only then. The values do not change. For a few tokens, as many as the op takes
struct z6_products {
    static constexpr int64_t max_tokens  = 4;
    static constexpr int     max_weights = 8;

    static bool enabled() {
        static const bool on = [] {
            const char * env = getenv("LLAMA_Z6_PRODOTTI_UNITI");
            return env != nullptr && strcmp(env, "1") == 0;
        }();
        return on;
    }

    // adds the op to the graph, unless the device does not have it for these weights
    static void build(const llm_graph_context & g, ggml_tensor * x, std::initializer_list<ggml_tensor *> ws, int il) {
        if (!enabled() || g.n_tokens > max_tokens || !g.loras->empty() || g.cparams.cb_eval != nullptr || ws.size() > max_weights) {
            return;
        }
        std::vector<ggml_tensor *> args = { x };
        int64_t n = 0;
        for (auto * w : ws) {
            if (!z6_hc_steps::same_device({ *ws.begin(), w })) {
                return;
            }
            args.push_back(w);
            n += w->ne[1]*x->ne[1];
        }
        ggml_tensor * op = ggml_custom_4d(g.ctx0, GGML_TYPE_F32, n, 1, 1, 1, args.data(), (int) args.size(), nullptr, 1, const_cast<char *>("ggml_internal_mul_mats"));
        if (ggml_backend_dev_supports_op(z6_hc_steps::device(*ws.begin()), op)) {
            g.cb(op, name, il);
            ggml_build_forward_expand(g.gf, op);
        }
    }

    // Z6 (L75): the product of w and x with an op that also takes the experts of z6_sum and sums them, nullptr if the device does not have it
    static ggml_tensor * build_with_sum(const llm_graph_context & g, ggml_tensor * x, ggml_tensor * w, int il) {
        auto & s = g.z6_sum;
        ggml_backend_t backend = llama_z6_draft::backend_of(g, w);
        if (s.ticket == nullptr || backend == nullptr || !enabled() || g.n_tokens > max_tokens || !g.loras->empty() || g.cparams.cb_eval != nullptr || w->type != GGML_TYPE_Q8_0 ||
                ggml_backend_sched_get_tensor_backend(g.sched, s.ticket) != backend) {
            return nullptr;
        }
        ggml_tensor * args[] = { x, w, s.ticket, s.weights, s.args[0], s.args[1] };
        const int64_t n_rows = w->ne[1];
        ggml_tensor * op = ggml_custom_4d(g.ctx0, GGML_TYPE_F32, (n_rows + s.n_embd)*x->ne[1], 1, 1, 1, args, 6, nullptr, 1, const_cast<char *>("ggml_internal_mul_mats"));
        op->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 4; // MATS_SUM
        memcpy(&op->op_params[GGML_INTERNAL_OP_PARAMS + 4], s.addr, sizeof(s.addr));
        if (!ggml_backend_supports_op(backend, op)) {
            return nullptr;
        }
        ggml_backend_sched_set_tensor_backend(g.sched, op, backend);
        g.cb(op, "z6_sum_products", il);
        ggml_build_forward_expand(g.gf, op);
        s.res = ggml_view_2d(g.ctx0, op, s.n_embd, x->ne[1], s.n_embd*sizeof(float), n_rows*x->ne[1]*sizeof(float));
        return ggml_view_2d(g.ctx0, op, n_rows, x->ne[1], n_rows*sizeof(float), 0);
    }

    // the product of w and x, that of the op if it is one of the last nodes of the graph
    static ggml_tensor * get(const llm_graph_context & g, ggml_tensor * w, ggml_tensor * x) {
        const int n_nodes = enabled() && g.n_tokens <= max_tokens ? ggml_graph_n_nodes(g.gf) : 0;
        for (int i = n_nodes - 1; i >= std::max(0, n_nodes - 64); --i) {
            ggml_tensor * op = ggml_graph_node(g.gf, i);
            if (op->op != GGML_OP_CUSTOM || op->src[0] != x || strncmp(op->name, name, strlen(name)) != 0) {
                continue;
            }
            size_t offset = 0;
            for (int k = 1; k < GGML_MAX_SRC && op->src[k] != nullptr; ++k) {
                const int64_t n_rows = op->src[k]->ne[1];
                if (op->src[k] == w) {
                    return ggml_view_2d(g.ctx0, op, n_rows, x->ne[1], n_rows*sizeof(float), offset);
                }
                offset += n_rows*x->ne[1]*sizeof(float);
            }
        }
        return g.build_lora_mm(w, x);
    }

private:
    static constexpr const char * name = "z6_products";
};

ggml_tensor * llama_model_nemochonk::graph::build_trunk(llm_graph_input_mem_hybrid * inp) {
    auto * x = llama_z6_draft::build_embd(*this, llama_z6_draft::backend_of(*this, model.layers[0].attn_norm), model.tok_embd); // Z6 (L49)
    if (x == nullptr) {
        x = build_inp_embd(model.tok_embd);
    }

    const int64_t n_stream = hparams.dsv4_hc_mult;
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);

    // Z6 (L43)
    z6_hc_steps steps;
    const bool one_op = n_stream == 3 && n_tokens <= z6_hc_steps::max_tokens && loras->empty() && cparams.cb_eval == nullptr && z6_hc_steps::enabled(model, n_embd);
    auto step = [&](const std::vector<std::pair<ggml_tensor *, ggml_tensor *>> & reads, int il) {
        std::array<ggml_tensor *, 2> res = {};
        if (steps.mix != nullptr && !reads.empty() && z6_hc_steps::device(steps.mix) != z6_hc_steps::device(reads[0].first)) {
            // the next block is on another device
            streams = steps.build(ctx0, streams, n_embd, n_tokens, hparams.f_norm_rms_eps, {}, res);
        }
        if (steps.mix != nullptr || !reads.empty()) {
            streams = steps.build(ctx0, streams, n_embd, n_tokens, hparams.f_norm_rms_eps, reads, res);
        }
        for (auto * t : res) {
            if (t != nullptr) {
                cb(t, "z6_hc_read", il);
            }
        }
        return res;
    };

    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        if (one_op) {
            return step({ { weights, norm } }, il)[0];
        }
        auto * sum = build_lora_mm(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update, ggml_tensor * mixed = nullptr, ggml_tensor * update2 = nullptr) {
        if (one_op) {
            steps.write(mix, weights, update, update2);
            return;
        }
        if (update2 != nullptr) {
            update = ggml_add(ctx0, update, update2);
        }
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
        streams = ggml_add(ctx0, mixed != nullptr ? mixed : build_lora_mm(mix, streams), build_lora_mm(w, u));
    };

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        ggml_tensor * cur      = nullptr;
        ggml_tensor * shortcut = nullptr;
        if (one_op && l.hc_moe_read) {
            const auto res = step({ { l.hc_attn_read, l.attn_norm }, { l.hc_moe_read, l.ffn_pre_exp_norm } }, il);
            cur      = res[0];
            shortcut = res[1];
        } else {
            cur      = read(l.hc_attn_read, l.attn_norm, il);
            shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        }
        cb(cur, "attn_norm", il);
        if (l.ffn_norm && z6_route_first(shortcut)) {
            // Z6 (L11): the router and the expert input read the streams before the attention, so the lookup of the experts can come first
            ggml_tensor * shared = nullptr;
            ggml_tensor * mixed  = nullptr; // Z6 (L40): the mix of the streams for the write of the experts does not need them
            z6_meanwhile = [&]() {
                ggml_build_forward_expand(gf, cur);
                write(l.hc_attn_mix, l.hc_attn_write, hparams.is_recr(il) ? build_gdp(inp->get_recr(), cur, il) : build_mqa(inp, cur, il));
                shared = build_moe_shared(read(l.hc_ffn_read, l.ffn_norm, il), il);
                ggml_build_forward_expand(gf, shared);
                if (z6_mix_early() && !one_op) {
                    mixed = build_lora_mm(l.hc_ffn_mix, streams);
                    ggml_build_forward_expand(gf, mixed);
                }
            };
            if (z6_peer != nullptr && z6_peer->puts_early() && z6_peer->has(*this, il, hparams.is_recr(il) ? l.wk : l.wq)) {
                // Z6 (L54): the other device begins during the router
                ggml_build_forward_expand(gf, cur);
                z6_ticket = z6_peer->build_put(*this, il, cur);
                ggml_build_forward_expand(gf, z6_ticket);
            }
            auto * latent = build_moe_routed(shortcut, il);
            if (z6_meanwhile) {
                z6_meanwhile();
                z6_meanwhile = nullptr;
            }
            write(l.hc_ffn_mix, l.hc_ffn_write, shared, mixed, build_lora_mm(l.ffn_latent_up, latent));
            cb(streams, "l_out", il);
            continue;
        }
        ggml_build_forward_expand(gf, cur);
        if (hparams.is_recr(il)) {
            cur = build_gdp(inp->get_recr(), cur, il);
        } else {
            cur = build_mqa(inp, cur, il);
        }
        write(l.hc_attn_mix, l.hc_attn_write, cur);
        if (l.ffn_norm) {
            cur = read(l.hc_ffn_read, l.ffn_norm, il);
            if (shortcut) {
                cur = build_moe(cur, shortcut, il);
            } else if (z6_peer != nullptr && z6_peer->has_ffn(*this, il, l.ffn_up, l.ffn_down)) {
                cur = z6_peer->build_ffn(*this, il, cur); // Z6 (L38)
            } else {
                cur = build_ffn(cur,
                        l.ffn_up,   nullptr,
                        nullptr,    nullptr,
                        l.ffn_down, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            }
            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        }
        cb(streams, "l_out", il);
    }
    x = read(model.hc_head_read, model.output_norm, -1);
    if (one_op) {
        ggml_set_output(x->view_src); // the result is an output, a view does not keep the memory
    }
    return x;
}

ggml_tensor * llama_model_nemochonk::graph::build_mtp(llm_graph_input_mem_hybrid * inp) {
    const int il = hparams.n_layer();
    const auto & l = model.layers[il];
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    ASSERT_EMBD_OR_TOKEN(ubatch);
    auto input = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->tokens);
    ggml_set_input(input->embd);
    input->h = build_inp_embd_state(input.get(), n_embd);
    // Z6: tok_embd manca solo nella misura no_alloc a LLAMA_Z6_MTP_TESTA_CONDIVISA=1 (vedi il costruttore)
    auto * e = ubatch.token && model.tok_embd ? ggml_get_rows(ctx0, model.tok_embd, input->tokens) : input->embd;
    auto * h = input->h;
    res->add_input(std::move(input));

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    auto * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    auto * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
    if (n_outputs == 0 && z6_mtp_store_only()) {
        auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, cur), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
        auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, cur), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
        store_indexer_keys(inp, cur, il);
        store_attn_kv(inp->get_attn(), k, v, il);
        return nullptr;
    }
    if (l.ffn_pre_exp_norm && z6_route_first(x)) { // Z6 (L11), as in build_trunk
        ggml_tensor * residual = nullptr;
        ggml_tensor * shared   = nullptr;
        z6_meanwhile = [&]() {
            residual = ggml_add(ctx0, x, build_mqa(inp, cur, il));
            shared = build_moe_shared(build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il), il);
            ggml_build_forward_expand(gf, shared);
        };
        auto * latent = build_moe_routed(build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il), il);
        if (z6_meanwhile) {
            z6_meanwhile();
            z6_meanwhile = nullptr;
        }
        cur = ggml_add(ctx0, residual, ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent)));
        return build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
    }
    auto * residual = ggml_add(ctx0, x, build_mqa(inp, cur, il));
    cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    auto * routed = l.ffn_pre_exp_norm ? build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
    cur = ggml_add(ctx0, residual, build_moe(cur, routed, il));
    return build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
}

// Z6 (L50): LLAMA_Z6_CATENA: the ubatch has the tokens that the target has accepted, which only store their keys and values, its last token, then the tokens
// of the drafts that the next ones read, which this graph finds. The same ops as build_mtp for each of them, then the token with the largest logit
void llama_model_nemochonk::graph::build_mtp_chain(llm_graph_input_mem_hybrid * inp) {
    const int     il      = hparams.n_layer();
    const auto &  l       = model.layers[il];
    const int64_t n_draft = cparams.z6_chain;
    const int64_t n_known = n_tokens - (n_draft - 1);
    ggml_backend_t backend = llama_z6_draft::backend_of(*this, l.attn_norm);
    GGML_ASSERT(n_outputs == 0 && n_known > 0 && h_nextn_src != nullptr && ubatch.data && !ubatch.data->embd_state_row.empty());
    GGML_ASSERT(z6_draft != nullptr && llama_z6_draft::has_rows(*this, backend, model.tok_embd));
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    auto input = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(input->tokens);
    build_inp_embd_state(input.get(), n_embd);
    auto known = [&](ggml_tensor * t) { return n_known == n_tokens ? t : ggml_view_1d(ctx0, t, n_known, 0); };
    auto * e = llama_z6_draft::build_rows(*this, backend, model.tok_embd, known(input->tokens), nullptr);
    auto * h = ggml_get_rows(ctx0, h_nextn_src, known(input->h_rows));
    res->add_input(std::move(input));

    int64_t row = 0; // of the ubatch
    for (int64_t i = 0; i < n_draft; ++i) {
        const int64_t n = e->ne[1];
        e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
        h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
        auto * x   = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
        auto * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
        z6_products::build(*this, cur, { l.indexer_attn_k, l.wk, l.wv }, il);
        store_indexer_keys(inp, cur, il, row);
        store_attn_kv(inp->get_attn(),
                ggml_reshape_3d(ctx0, z6_products::get(*this, l.wk, cur), n_embd_head_k, hparams.n_head_kv(il), n),
                ggml_reshape_3d(ctx0, z6_products::get(*this, l.wv, cur), n_embd_head_v, hparams.n_head_kv(il), n), il, row);
        row += n;
        if (n > 1) { // only the last one goes on
            x   = ggml_view_2d(ctx0, x,   n_embd, 1, x->nb[1],   (n - 1)*x->nb[1]);
            cur = ggml_view_2d(ctx0, cur, n_embd, 1, cur->nb[1], (n - 1)*cur->nb[1]);
        }
        auto * residual = ggml_add(ctx0, x, build_mqa_row(inp, cur, il, row - 1));
        cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
        auto * routed = l.ffn_pre_exp_norm ? build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
        cur = ggml_add(ctx0, residual, build_moe(cur, routed, il));
        h   = build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);

        auto * token = z6_draft->build_token(*this, backend, build_lora_mm(model.output, h), model.d2t, (int32_t) i);
        ggml_build_forward_expand(gf, token);
        if (i + 1 < n_draft) {
            e = llama_z6_draft::build_rows(*this, backend, model.tok_embd, token, nullptr);
        }
    }
    GGML_ASSERT(row == n_tokens);
}

// Z6 (L29): LLAMA_Z6_ATTN_RADA=1 tells the attention that the indexer leaves top_k cells visible at most: with a long cache the device then
// gathers those cells, instead of reading all the keys and the values of the cache to hide the others
static bool z6_sparse_attn() {
    static const bool on = [] {
        const char * v   = getenv("LLAMA_Z6_ATTN_RADA");
        const bool   res = v != nullptr && atoi(v) != 0;
        if (res) {
            LLAMA_LOG_INFO("Z6: LLAMA_Z6_ATTN_RADA=1, the attention reads only the cells picked by the indexer\n");
        }
        return res;
    }();
    return on;
}

// Z6 (L50): build_mqa for one row of the ubatch, whose keys and values are already stored
ggml_tensor * llama_model_nemochonk::graph::build_mqa_row(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il, int64_t row) {
    const auto & l    = model.layers[il];
    const auto * attn = inp->get_attn();
    GGML_ASSERT(attn->self_attn_mask.rows == nullptr && attn->self_k_rot[il] == nullptr && attn->self_v_rot[il] == nullptr);
    z6_products::build(*this, x, { l.wq, l.indexer_proj }, il);
    auto * q    = ggml_reshape_3d(ctx0, z6_products::get(*this, l.wq, x), n_embd_head_k, n_head, 1);
    auto * mask = build_indexer_mask(inp, x, il, row);
    const int64_t n_kv_max = z6_sparse_attn() && mask ? int64_t(hparams.indexer_top_k) : 0;
    if (mask == nullptr) {
        auto * all = attn->self_attn_mask.raw;
        mask = ggml_view_2d(ctx0, all, all->ne[0], 1, all->nb[1], row*all->nb[1]);
    }
    auto * cur = build_attn_mha(q, attn->mctx->get_k(ctx0, il), attn->mctx->get_v(ctx0, il), mask, nullptr, nullptr, nullptr, nullptr, nullptr,
            n_kv_max, 1.0f/sqrtf(n_embd_head_k), il, attn->mctx->get_k_scale(il), attn->mctx->get_v_scale(il));
    cb(cur, "kqv_out", il);
    return build_lora_mm(l.wo, cur);
}

// Z6 (L38, L54): the input of the matmuls of another device, unless it is already there
ggml_tensor * llama_model_nemochonk::graph::z6_put(ggml_tensor * x, int il) {
    auto * ticket = z6_ticket != nullptr ? z6_ticket : z6_peer->build_put(*this, il, x);
    z6_ticket = nullptr;
    ggml_build_forward_expand(gf, ticket);
    return ticket;
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const bool peer = z6_peer != nullptr && z6_peer->has(*this, il, l.wq); // Z6 (L57): another device computes the queries, this one meanwhile the mask
    auto * ticket = peer ? z6_put(x, il) : nullptr;
    if (peer) {
        z6_products::build(*this, x, { l.wk, l.wv, l.indexer_attn_k, l.indexer_proj }, il);
    } else {
        z6_products::build(*this, x, { l.wq, l.wk, l.wv, l.indexer_attn_k, l.indexer_proj }, il);
    }
    auto * q = peer ? nullptr : ggml_reshape_3d(ctx0, z6_products::get(*this, l.wq, x), n_embd_head_k, n_head, n_tokens);
    auto * k = ggml_reshape_3d(ctx0, z6_products::get(*this, l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    auto * v = ggml_reshape_3d(ctx0, z6_products::get(*this, l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
    if (peer) {
        ggml_build_forward_expand(gf, k);
        ggml_build_forward_expand(gf, v);
    }
    auto * mask = build_indexer_mask(inp, x, il);
    if (peer) {
        if (mask) {
            ggml_build_forward_expand(gf, mask);
        }
        q = ggml_reshape_3d(ctx0, z6_peer->build_get(*this, il, ticket), n_embd_head_k, n_head, n_tokens);
    }
    return build_attn(inp->get_attn(), l.wo, nullptr, q, k, v, nullptr, nullptr, nullptr, 1.0f/sqrtf(n_embd_head_k), il, mask,
            z6_sparse_attn() && mask ? int64_t(hparams.indexer_top_k) : 0);
}

// Z6 (L11): LLAMA_Z6_INSTRADA_PRIMA=1 looks up the experts of a layer before its attention and its shared expert, which the device then computes
// while the CPU computes the misses. The ops and their inputs do not change, only their order. For the ubatches that the MoE cache looks up
// (32 tokens at most, see llama_moe_cache::build_lookup): the large ones have no CPU part
bool llama_model_nemochonk::graph::z6_route_first(const ggml_tensor * routed) const {
    static const bool enabled = [] {
        const char * v  = getenv("LLAMA_Z6_INSTRADA_PRIMA");
        const bool   on = v != nullptr && atoi(v) != 0;
        if (on) {
            LLAMA_LOG_INFO("Z6: LLAMA_Z6_INSTRADA_PRIMA=1, the experts of a layer are looked up before its attention\n");
        }
        return on;
    }();
    if (!enabled || routed == nullptr) {
        return false;
    }
    if (n_tokens > (llama_z6_moe_cpu_rows_all() ? 8 : 32)) {
        // Z6 (L26): the CPU computes the experts of the large ubatches
        for (const auto & l : model.layers) {
            if (l.ffn_up_exps) {
                return llama_z6_moe_cpu_ok(l.ffn_up_exps, l.ffn_down_exps, n_tokens);
            }
        }
    }
    return moe_cache != nullptr && n_tokens <= 32;
}

ggml_tensor * llama_model_nemochonk::graph::build_moe(ggml_tensor * x, ggml_tensor * routed, int il) {
    auto * latent = build_moe_routed(routed, il);
    auto * shared = build_moe_shared(x, il);
    return ggml_add(ctx0, shared, build_lora_mm(model.layers[il].ffn_latent_up, latent));
}

ggml_tensor * llama_model_nemochonk::graph::build_moe_shared(ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    if (z6_peer != nullptr && z6_peer->has_ffn(*this, il, l.ffn_up_shexp, l.ffn_down_shexp)) {
        return z6_peer->build_ffn(*this, il, x); // Z6 (L38)
    }
    if (z6_sum.ticket != nullptr) { // Z6 (L75)
        auto * hid = build_ffn(x, l.ffn_up_shexp, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
        if (auto * shared = z6_products::build_with_sum(*this, hid, l.ffn_down_shexp, il)) {
            return shared;
        }
        return build_lora_mm(l.ffn_down_shexp, hid);
    }
    return build_ffn(x,
            l.ffn_up_shexp,   nullptr,
            nullptr,          nullptr,
            l.ffn_down_shexp, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_moe_routed(ggml_tensor * routed, int il) {
    const auto & l = model.layers[il];
    z6_products::build(*this, routed, { l.ffn_gate_inp, l.ffn_latent_down }, il);
    auto * logits = z6_products::get(*this, l.ffn_gate_inp, routed);
    auto * latent = z6_products::get(*this, l.ffn_latent_down, routed);
    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used(il),
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    return build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
}

void llama_model_nemochonk::graph::store_indexer_keys(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il, int64_t row) {
    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    auto * k = z6_products::get(*this, l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, hparams.indexer_head_size, 1, x->ne[1]);
    auto * idxs = inp->get_attn()->get_k_idxs();
    if (x->ne[1] != n_tokens) {
        idxs = ggml_view_1d(ctx0, idxs, x->ne[1], row*idxs->nb[0]);
    }
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, idxs, il));
}

// Z6 (L70): the last cell that each token of the ubatch sees, instead of a mask with all the cells
class llm_graph_input_z6_last : public llm_graph_input_i {
public:
    void set_input(const llama_ubatch * ubatch) override {
        if (last->buffer == nullptr) {
            return;
        }
        GGML_ASSERT(ggml_backend_buffer_is_host(last->buffer));
        std::copy(ubatch->pos, ubatch->pos + ubatch->n_tokens, (int32_t *) last->data);
    }

    bool can_reuse(const llm_graph_params & params) override {
        const auto * hybrid = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);
        const auto * idx    = hybrid->get_idx();
        return last->ne[0] == params.ubatch.n_tokens && hybrid->get_attn()->in_order() && idx && idx->in_order() && idx->get_n_kv() == n_kv;
    }

    ggml_tensor * last = nullptr; // I32 [n_tokens]
    uint32_t      n_kv = 0;       // cells of the views of the graph
};

// Z6 (L69, L70): LLAMA_Z6_INDEXER_LISTA=1: from the queries of the indexer to the cells that the attention reads with one op (ggml_internal_indexer_pick)
// instead of 14 kernels, for the small ubatches of a context with one sequence. The cells do not change
static bool z6_indexer_pick() {
    static const bool on = [] {
        const char * v   = getenv("LLAMA_Z6_INDEXER_LISTA");
        const bool   res = v != nullptr && atoi(v) != 0;
        if (res) {
            LLAMA_LOG_INFO("Z6: LLAMA_Z6_INDEXER_LISTA=1, the indexer hands the list of its cells to the attention\n");
        }
        return res;
    }();
    return on;
}

// Z6 (L95): the same pick without the dense mask, up to the group limit of the CUDA op
static bool z6_indexer_lettura() {
    static const bool on = [] {
        const char * v = getenv("LLAMA_Z6_INDICE_LETTURA");
        const bool res = v != nullptr && (strcmp(v, "1") == 0 || strcmp(v, "2") == 0);
        if (res) {
            LLAMA_LOG_INFO("Z6: LLAMA_Z6_INDICE_LETTURA=%s, the indexer reads ordered cells without a dense mask\n", v);
        }
        return res;
    }();
    return on;
}

bool llama_model_nemochonk::graph::z6_indexer_reading_all(bool draft) const {
    if (!z6_indexer_lettura() || n_tokens < 1 || n_tokens > 2048 || !cparams.causal_attn || !cparams.flash_attn ||
            (cparams.fused_kv_rows && cparams.kv_unified) || !z6_sparse_attn() ||
            hparams.indexer_head_size != 128 || hparams.indexer_n_head != 4) {
        return false;
    }
    const auto * hybrid = static_cast<const llama_memory_hybrid_idx_context *>(mctx);
    const auto * attn   = hybrid->get_attn();
    const auto * idx    = hybrid->get_idx();
    if (!attn || !idx || !attn->in_order() || !idx->in_order()) {
        return false;
    }
    const uint32_t n_kv = idx->get_n_kv();
    if (n_kv <= hparams.indexer_top_k || n_kv % 32 != 0 || n_kv > 393216) {
        return false;
    }
    const int first = draft ? int(hparams.n_layer()) : 0;
    const int end   = draft ? first + 1 : int(hparams.n_layer());
    for (int il = first; il < end; ++il) {
        if (hparams.is_recr(il)) {
            continue;
        }
        const ggml_tensor * keys = idx->get_k(ctx0, il);
        if (!keys || keys->type != GGML_TYPE_F16 || keys->ne[3] != 1) {
            return false;
        }
    }
    return true;
}

// nullptr: the mask is needed
ggml_tensor * llama_model_nemochonk::graph::build_indexer_last(llm_graph_input_mem_hybrid * inp) {
    const bool lettura = z6_lettura_all;
    const bool lista   = z6_indexer_pick();
    const int64_t max_tokens = lettura ? 2048 : 4; // PICK_MAX_TOKENS_TC in internal-pick.cuh
    const auto * hybrid = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);
    const auto * idx    = hybrid->get_idx();
    if ((!lista && !lettura) || n_tokens > max_tokens || !cparams.causal_attn || !cparams.flash_attn || !z6_sparse_attn() ||
            hparams.indexer_head_size != 128 || hparams.indexer_n_head != 4 || !idx ||
            !hybrid->get_attn()->in_order() || !idx->in_order() || idx->get_n_kv() % 32 != 0 || idx->get_n_kv() > 393216) {
        return nullptr;
    }
    if (z6_last == nullptr) {
        auto in = std::make_unique<llm_graph_input_z6_last>();
        in->last = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        in->n_kv = idx->get_n_kv();
        ggml_set_input(in->last);
        z6_last = in->last;
        res->add_input(std::move(in));
    }
    return z6_last;
}

ggml_tensor * llama_model_nemochonk::graph::build_indexer_mask(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il, int64_t row) {
    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * attn = inp->get_attn();
    const int64_t dim = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    if (row < 0) {
        store_indexer_keys(inp, x, il);
    }

    if (cache->get_n_kv() <= hparams.indexer_top_k) {
        return nullptr;
    }

    auto * keys = cache->get_k(ctx0, il);
    const int64_t streams = keys->ne[3];
    const int64_t tokens = x->ne[1] / streams;
    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, tokens, streams);
    auto * weights = ggml_scale(ctx0, z6_products::get(*this, l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, tokens, 1, streams);

    if (auto * last = streams == 1 && keys->type == GGML_TYPE_F16 ? build_indexer_last(inp) : nullptr) {
        if (tokens != n_tokens) {
            last = ggml_view_1d(ctx0, last, tokens, std::max<int64_t>(row, 0)*last->nb[0]);
        }
        const int64_t n_kv  = keys->ne[2];
        const int64_t n_top = hparams.indexer_top_k;
        ggml_tensor * args[4] = { q, keys, weights, last };
        ggml_tensor * cells = ggml_custom_4d(ctx0, GGML_TYPE_F16, n_kv, tokens, 1, 1, args, 4, nullptr, 1, const_cast<char *>("ggml_internal_indexer_pick"));
        cells->op_params[GGML_INTERNAL_OP_PARAMS + 0] = (int32_t) n_top;
        // the attention gathers the cells of a list only with one query for each tile, up to 4 tokens (ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1),
        // and if they are few (ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse), else it wants their mask
        cells->op_params[GGML_INTERNAL_OP_PARAMS + 1] = tokens <= 4 && n_kv > 4096 && n_kv >= 2*tokens*n_top;
        cb(cells, "indexer_cells", il);
        return cells;
    }

    auto * mask = attn->self_attn_mask.raw;
    if (row >= 0) {
        GGML_ASSERT(streams == 1 && tokens == 1);
        mask = ggml_view_2d(ctx0, mask, mask->ne[0], 1, mask->nb[1], row*mask->nb[1]);
    }
    auto * scores = ggml_lightning_indexer(ctx0, q, keys, weights,
            mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16));
    cb(scores, "indexer_score", il);
    auto * indices = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
    cb(indices, "indexer_top_k", il);
    return build_top_k_mask(mask, indices, il);
}

// Z6 (L60): LLAMA_Z6_GDP_UNITO=1: a block of the recurrent attention, from the products of its input to the input of its last product, is one op instead of
// 15 to 20 (ggml_internal_gdp_step). The values do not change. For one sequence and the small ubatches, where a kernel costs as much as its launch
struct z6_gdp_step {
    static constexpr int64_t max_tokens = 8;

    // as in internal-gdp.cuh
    struct {
        int64_t hist;
        int32_t state, pk, pv, pgb;
        float   eps;
        int16_t n_pend;
        int8_t  keep, q8_1;
    } params = {};

    static bool enabled() {
        static const bool on = [] {
            const char * env = getenv("LLAMA_Z6_GDP_UNITO");
            return env != nullptr && strcmp(env, "1") == 0;
        }();
        return on;
    }

    // false: the ops of the block are needed
    bool init(const llama_model & model, const llama_cparams & cparams, const llama_ubatch & ubatch, const llm_graph_input_rs * inp, int il) {
        const auto &  hparams = model.hparams;
        const auto &  l       = model.layers[il];
        const int64_t t       = ubatch.n_seq_tokens;
        const int64_t n_h     = hparams.ssm_n_group;
        const int64_t r       = hparams.ssm_householder_count;
        const int64_t n_pend  = (cparams.n_rs_seq + 1)*r;
        // the states must be in their cells and nothing else may write them in this graph
        if (!enabled() || cparams.cb_eval != nullptr || !cparams.rs_replay || !inp->has_rep || !inp->rs_in_place || inp->rs_z >= 0 || inp->mctx->get_n_rs() != 1 ||
                ubatch.n_seqs != 1 || t > max_tokens || hparams.ssm_decay_min < 0.0f) {
            return false;
        }
        // each layer has a row of each cell for a sequence
        ggml_tensor * cells[5] = { inp->mctx->get_r_l(il), inp->mctx->get_s_l(il), inp->mctx->get_spk_l(il), inp->mctx->get_spv_l(il), inp->mctx->get_spgb_l(il) };
        const float * rows[5];
        for (int i = 0; i < 5; ++i) {
            if (cells[i] == nullptr || cells[i]->type != GGML_TYPE_F32 || cells[i]->data == nullptr || !z6_hc_steps::same_device({ l.ssm_conv1d, cells[i] })) {
                return false;
            }
            rows[i] = (const float *) ((const char *) cells[i]->data + inp->mctx->get_head()*cells[i]->nb[1]);
        }
        const int64_t channels = l.ssm_conv1d->ne[1];
        if (cells[0]->ne[0] != channels*(hparams.ssm_d_conv - 1 + n_pend/r) || inp->rep_cols_r->ne[0] != hparams.ssm_d_conv - 1 ||
            cells[1]->ne[0] != n_h*hparams.ssm_d_state*hparams.ssm_d_state || cells[2]->ne[0] != n_h*hparams.ssm_d_state*n_pend ||
            cells[3]->ne[0] != n_h*hparams.ssm_d_state*n_pend || cells[4]->ne[0] != n_h*2*n_pend) {
            return false;
        }
        int32_t * dist[5] = { nullptr, &params.state, &params.pk, &params.pv, &params.pgb };
        for (int i = 1; i < 5; ++i) {
            const int64_t n = rows[i] - rows[0];
            if (n != (int32_t) n) {
                return false;
            }
            *dist[i] = (int32_t) n;
        }
        params.hist   = (int64_t) (intptr_t) rows[0];
        params.eps    = hparams.f_norm_rms_eps;
        params.n_pend = (int16_t) n_pend;
        params.keep   = t >= 2 && t <= (int64_t) cparams.n_rs_seq + 1; // as rs_replay_keep
        params.q8_1   = ggml_is_quantized(l.wo->type) && z6_hc_steps::same_device({ l.ssm_conv1d, l.wo });

        // the device has the op for these sizes
        ggml_init_params ip = { ggml_tensor_overhead()*16, nullptr, true };
        ggml_context_ptr ctx { ggml_init(ip) };
        const auto vec = [&](int64_t n0) { return ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n0, t); };
        return ggml_backend_dev_supports_op(z6_hc_steps::device(l.ssm_conv1d),
                build(ctx.get(), l, vec(channels), vec(n_h*r), vec(n_h), vec(hparams.ssm_d_inner), ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, hparams.ssm_d_conv - 1))->view_src);
    }

    // x: the queries, keys and values [channels, n_tokens], beta and alpha: the logits of the gates, returns the input of the last product
    ggml_tensor * build(ggml_context * ctx, const llama_layer & l, ggml_tensor * x, ggml_tensor * beta, ggml_tensor * alpha, ggml_tensor * gate, ggml_tensor * cols) const {
        const int64_t n_x = ggml_nelements(gate);
        ggml_tensor * args[] = { x, beta, alpha, gate, l.ssm_conv1d, l.ssm_norm, cols, l.ssm_dt_b, l.ssm_a };
        ggml_tensor * op = ggml_custom_4d(ctx, GGML_TYPE_F32, n_x + (params.q8_1 ? n_x/32*9 : 0), 1, 1, 1, args, (int) std::size(args), nullptr, 1,
                const_cast<char *>("ggml_internal_gdp_step"));
        static_assert(sizeof(params) == GGML_MAX_OP_PARAMS - GGML_INTERNAL_OP_PARAMS*sizeof(int32_t), "the params of an internal op");
        memcpy(&op->op_params[GGML_INTERNAL_OP_PARAMS], &params, sizeof(params));
        return ggml_view_2d(ctx, op, gate->ne[0], gate->ne[1], gate->ne[0]*sizeof(float), 0);
    }
};

// Z6 (L100): LLAMA_Z6_GDP_LETTURA=1: prepare the inputs of the delta net without joining the three products.
struct z6_gdp_read {
    static constexpr int64_t d = 128;
    static constexpr int64_t v = 64;
    static constexpr int64_t r = 3;
    static constexpr int64_t conv = 4;

    struct {
        int64_t hist;
        int32_t state_stride, cols_stride;
        int32_t first, n_dst;
        int32_t n_tokens, n_heads;
    } params = {};

    ggml_tensor * op = nullptr;

    static bool enabled() {
        static const bool on = [] {
            const char * env = getenv("LLAMA_Z6_GDP_LETTURA");
            return env != nullptr && strcmp(env, "1") == 0;
        }();
        return on;
    }

    bool init(const llama_model & model, const llama_cparams & cparams, const llama_ubatch & ubatch, const llm_graph_input_rs * inp, int il) {
        const auto & hparams = model.hparams;
        const auto & l = model.layers[il];
        const int64_t t = ubatch.n_seq_tokens;
        const int64_t s = ubatch.n_seqs;
        const int64_t n_h = hparams.ssm_n_group;
        const int64_t channels = l.ssm_conv1d->ne[1];
        const int64_t n_hist = conv - 1 + (int64_t) cparams.n_rs_seq + 1;
        auto * state = inp->mctx->get_r_l(il);
        auto * cols = inp->rep_cols_r;
        if (!enabled() || cparams.cb_eval != nullptr || !cparams.rs_replay || !inp->has_rep || !inp->rs_in_place || inp->rs_z >= 0 ||
                t <= 4 || s <= 0 || hparams.ssm_d_state != d || hparams.ssm_d_inner != v*n_h ||
                hparams.ssm_householder_count != r || hparams.ssm_d_conv != conv || state == nullptr || cols == nullptr ||
                state->type != GGML_TYPE_F32 || cols->type != GGML_TYPE_I32 || state->data == nullptr || // cols is an input: it has no buffer yet
                l.ssm_conv1d->type != GGML_TYPE_F32 || l.ssm_conv1d->ne[0] != conv || l.ssm_conv1d->ne[1] != channels ||
                !z6_hc_steps::same_device({ l.ssm_conv1d, l.wq, l.wk, l.wv, state }) ||
                state->ne[0] != channels*n_hist || state->ne[1] < inp->mctx->get_head() + s ||
                cols->ne[0] != conv - 1 || cols->ne[1] != s || state->nb[0] != sizeof(float) || cols->nb[0] != sizeof(int32_t) ||
                state->nb[1]%(4*sizeof(float)) != 0 || state->nb[1]/sizeof(float) > INT32_MAX || cols->nb[1]/sizeof(int32_t) > INT32_MAX) {
            return false;
        }
        const bool keep = t >= 2 && t <= (int64_t) cparams.n_rs_seq + 1;
        const int64_t n_dst = keep ? conv - 1 + t : conv - 1;
        const int64_t first = conv - 1 + t - n_dst;
        if (n_dst > n_hist || first < 0 || first + n_dst > conv - 1 + t) {
            return false;
        }
        params.hist = (int64_t) (intptr_t) ((const char *) state->data + inp->mctx->get_head()*state->nb[1]);
        params.state_stride = (int32_t) (state->nb[1]/sizeof(float));
        params.cols_stride = (int32_t) (cols->nb[1]/sizeof(int32_t));
        params.first = (int32_t) first;
        params.n_dst = (int32_t) n_dst;
        params.n_tokens = (int32_t) t;
        params.n_heads = (int32_t) n_h;

        // Check the op with a small graph; the real output can be large and is not needed for the capability check.
        ggml_init_params ip = { ggml_tensor_overhead()*16, nullptr, true };
        ggml_context_ptr ctx { ggml_init(ip) };
        if (!ctx) {
            return false;
        }
        auto * wq = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_h*d, 1);
        auto * wk = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_h*d*r, 1);
        auto * wv = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_h*v*r, 1);
        auto * state_probe = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, channels*n_hist, 1);
        auto * cols_probe = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, conv - 1, 1);
        const auto saved = params;
        params.n_tokens = 1;
        params.first = 1;
        params.n_dst = conv - 1;
        build(ctx.get(), l, wq, wk, wv, state_probe, cols_probe);
        const bool supported = ggml_backend_dev_supports_op(z6_hc_steps::device(l.ssm_conv1d), op);
        params = saved;
        return supported;
    }

    std::array<ggml_tensor *, 3> build(ggml_context * ctx, const llama_layer & l, ggml_tensor * wq, ggml_tensor * wk,
            ggml_tensor * wv, ggml_tensor * state, ggml_tensor * cols) {
        const int64_t n_h = params.n_heads;
        const int64_t part = d*n_h*r*params.n_tokens;
        const int64_t n_out = 3*part*cols->ne[1];
        ggml_tensor * args[] = { wq, wk, wv, l.ssm_conv1d, state, cols };
        op = ggml_custom_4d(ctx, GGML_TYPE_F32, n_out, 1, 1, 1, args, (int) std::size(args), nullptr, 1,
                const_cast<char *>("ggml_internal_gdp_read"));
        static_assert(sizeof(params) == GGML_MAX_OP_PARAMS - GGML_INTERNAL_OP_PARAMS*sizeof(int32_t), "the params of an internal op");
        memcpy(&op->op_params[GGML_INTERNAL_OP_PARAMS], &params, sizeof(params));
        const auto view = [&](int64_t offset) {
            return ggml_view_4d(ctx, op, d, n_h, (int64_t) params.n_tokens*r, cols->ne[1],
                    d*sizeof(float), d*n_h*sizeof(float), part*sizeof(float), offset*sizeof(float));
        };
        return { view(0), view(part*cols->ne[1]), view(2*part*cols->ne[1]) };
    }
};

// Z6 (L100): close the delta-net output without the separate copy, gate, norm and scale ops.
struct z6_gdp_close {
    ggml_tensor * op = nullptr;

    ggml_tensor * build(ggml_context * ctx, ggml_tensor * x, ggml_tensor * wg, ggml_tensor * norm, float eps) {
        const int64_t n_h = x->ne[1];
        const int64_t n = x->ne[2];
        ggml_tensor * args[] = { x, wg, norm };
        op = ggml_custom_4d(ctx, GGML_TYPE_F32, z6_gdp_read::v*n_h*n, 1, 1, 1, args, 3, nullptr, 1,
                const_cast<char *>("ggml_internal_gdp_close"));
        memcpy(&op->op_params[GGML_INTERNAL_OP_PARAMS], &eps, sizeof(eps));
        return ggml_view_2d(ctx, op, z6_gdp_read::v*n_h, n, z6_gdp_read::v*n_h*sizeof(float), 0);
    }
};

ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t channels = h*(d + r*(d + v));
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    z6_gdp_step step; // Z6 (L60)
    const bool one_op = step.init(model, cparams, ubatch, inp, il);
    const bool peer   = z6_peer != nullptr && z6_peer->has(*this, il, l.wk);
    auto *     ticket = peer ? z6_put(x, il) : nullptr; // Z6 (L38): another device computes the keys, this one meanwhile the other matmuls of the same input
    auto *     w_v    = peer ? z6_peer->get_rest(il, l.wv) : l.wv;
    std::vector<ggml_tensor *> joined; // Z6 (L74): the queries, keys and values, the gate, beta and alpha
    if (peer && z6_peer->has_joined(*this, il)) {
        joined = z6_peer->build_joined(*this, il, x, { l.wq, w_v, l.wg, l.ssm_beta, l.ssm_alpha });
    } else if (peer) {
        z6_products::build(*this, x, { l.wq, w_v, l.wg, l.ssm_beta, l.ssm_alpha }, il);
    } else {
        z6_products::build(*this, x, { l.wq, l.wk, w_v, l.wg, l.ssm_beta, l.ssm_alpha }, il);
    }

    auto * beta = !joined.empty() ? joined[2] : z6_products::get(*this, l.ssm_beta, x);
    auto * g    = !joined.empty() ? joined[3] : z6_products::get(*this, l.ssm_alpha, x);
    if (!one_op) {
        beta = ggml_sigmoid(ctx0, beta);
        g = ggml_softplus(ctx0, ggml_add(ctx0, g, l.ssm_dt_b));
        g = ggml_mul(ctx0, g, l.ssm_a);
        if (hparams.ssm_decay_min < 0.0f) {
            g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
        }
    }

    auto * wq = !joined.empty() ? nullptr   : z6_products::get(*this, l.wq, x);
    auto * wv = !joined.empty() ? nullptr   : z6_products::get(*this, w_v,  x);
    auto * wg = !joined.empty() ? joined[1] : z6_products::get(*this, l.wg, x);

    z6_gdp_read read; // Z6 (L100)
    const bool read_op = !one_op && !peer && joined.empty() && read.init(model, cparams, ubatch, inp, il);
    if (read_op) {
        static bool announced = false;
        if (!announced) {
            LLAMA_LOG_INFO("Z6: LLAMA_Z6_GDP_LETTURA=1, the delta-net inputs are prepared without joining q, k and v\n");
            announced = true;
        }
        auto * wk = z6_products::get(*this, l.wk, x);
        auto prepared = read.build(ctx0, l, wq, wk, wv, inp->mctx->get_r_l(il), inp->rep_cols_r);
        // these inputs are set even if no op reads them
        ggml_build_forward_expand(gf, inp->s_copy);
        ggml_build_forward_expand(gf, inp->rep_n);
        ggml_build_forward_expand(gf, inp->rep_cols_r);
        ggml_build_forward_expand(gf, read.op);
        cb(read.op, "z6_gdp_read", il);

        g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);
        auto * states = inp->mctx->get_s_l(il);
        auto * state = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, d, h, s);
        z6_gdn_packed = t >= 64; // Z6 (L98): keep decode on the generic kernel
        auto * out = build_recurrent_attn(inp, states,
                prepared[0], prepared[1], prepared[2],
                ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
                ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il);
        out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
        z6_gdp_close close;
        auto * closed = close.build(ctx0, out, wg, l.ssm_norm, hparams.f_norm_rms_eps);
        const bool close_op = closed != nullptr && z6_hc_steps::same_device({ l.ssm_conv1d, l.wg, l.ssm_norm }) &&
            ggml_backend_dev_supports_op(z6_hc_steps::device(l.ssm_conv1d), close.op);
        if (close_op) {
            ggml_build_forward_expand(gf, closed);
            cb(closed, "z6_gdp_close", il);
            out = closed;
        } else {
            out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
            out = ggml_mul(ctx0, out, ggml_silu(ctx0, wg));
            out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
            out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
        }
        return build_lora_mm(l.wo, out);
    }

    ggml_tensor * qkv = nullptr;
    if (!joined.empty()) {
        qkv = joined[0];
    } else if (peer) {
        for (auto * t : { wq, wv, wg, beta, g }) {
            ggml_build_forward_expand(gf, t);
        }
        qkv = z6_peer->build_get(*this, il, ticket, wq, wv);
    } else {
        qkv = ggml_concat(ctx0, wq, z6_products::get(*this, l.wk, x), 0);
        qkv = ggml_concat(ctx0, qkv, wv, 0);
    }
    if (one_op) {
        // these inputs are set even if no op reads them
        ggml_build_forward_expand(gf, inp->s_copy);
        ggml_build_forward_expand(gf, inp->rep_n);
        auto * out = step.build(ctx0, l, ggml_reshape_2d(ctx0, qkv, channels, t), beta, g, wg, inp->rep_cols_r);
        cb(out, "z6_gdp_out", il);
        return build_lora_mm(l.wo, out);
    }
    qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);
    auto * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, hparams.ssm_d_conv, channels, il);
    auto * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));

    auto part = [&](int64_t offset, int64_t width, int64_t steps) {
        return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
    };
    auto * q     = build_gdn_l2_norm(ctx0, part(0,   d, 1), 1e-6f);
    auto * k     = build_gdn_l2_norm(ctx0, part(h*d, d, r), 1e-6f);
    auto * value = part(h*d*(1 + r), v, r);

    // decay on the first update, read on the last one
    q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, n_tokens), 0, r - 1, 0, 0);

    // the delta-net kernel expects a square state
    value = ggml_pad(ctx0, value, d - v, 0, 0, 0);
    auto * states = inp->mctx->get_s_l(il);
    auto * state = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, d, h, s);
    z6_gdn_packed = t >= 64; // Z6 (L98): keep decode on the generic kernel
    auto * out = build_recurrent_attn(inp, states,
            ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
            ggml_reshape_4d(ctx0, value, d, h, t*r, s),
            ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
            ggml_reshape_4d(ctx0, beta,  1, h, t*r, s), state, il);
    out = ggml_view_3d(ctx0, out, v, h, n_tokens, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
    out = ggml_cont_2d(ctx0, out, v*h, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, wg));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}
