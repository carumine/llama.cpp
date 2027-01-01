// Z6 (L101): the full reading path with fake experts and adaptive swaps

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include "llama-z6-hot.h"
#include "llama-z6-moe-cpu.h"
#include "llama-z6-peer.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static constexpr int N_EXPERT = 32;
static constexpr int N_EMBD = 768;
static constexpr int N_FF = 4096;
static constexpr int NTH = 4;

static uint32_t next_random(uint32_t & state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static bool make_weights(ggml_tensor * up, ggml_tensor * down, bool bad_expert) {
    if (up == nullptr || down == nullptr || up->nb[2] != LLAMA_Z6_HOT_SIZE || down->nb[2] != LLAMA_Z6_HOT_SIZE ||
            ggml_nbytes(up) != (size_t) N_EXPERT*LLAMA_Z6_HOT_SIZE || ggml_nbytes(down) != (size_t) N_EXPERT*LLAMA_Z6_HOT_SIZE) {
        std::fprintf(stderr, "unexpected expert tensor layout\n");
        return false;
    }
    uint32_t rng = 1;
    uint8_t * u = (uint8_t *) up->data;
    uint8_t * d = (uint8_t *) down->data;
    for (int e = 0; e < N_EXPERT; ++e) {
        for (int i = 0; i < (int) (LLAMA_Z6_HOT_SIZE/17); ++i) {
            uint8_t * ub = u + (size_t) e*LLAMA_Z6_HOT_SIZE + (size_t) i*17;
            uint8_t * db = d + (size_t) e*LLAMA_Z6_HOT_SIZE + (size_t) i*17;
            ub[0] = 124 + next_random(rng)%4;
            db[0] = 124 + next_random(rng)%4;
            for (int k = 1; k < 17; ++k) {
                ub[k] = next_random(rng);
                db[k] = next_random(rng);
            }
        }
        if (bad_expert && e == N_EXPERT - 1) {
            u[(size_t) e*LLAMA_Z6_HOT_SIZE] = 1;
            d[(size_t) e*LLAMA_Z6_HOT_SIZE] = 1;
        }
    }
    return true;
}

struct input {
    int n_tokens = 0;
    int n_used = 0;
    std::vector<float> x;
    std::vector<float> w;
    std::vector<int32_t> ids;
};

static input make_input(int n_tokens, int n_used, int salt, bool only_new = false, bool only_bad = false, bool only_other = false) {
    input in;
    in.n_tokens = n_tokens;
    in.n_used = n_used;
    in.x.resize((size_t) n_tokens*N_EMBD);
    in.w.resize((size_t) n_tokens*n_used);
    in.ids.resize((size_t) n_tokens*n_used);
    for (int it = 0; it < n_tokens; ++it) {
        for (int d = 0; d < N_EMBD; ++d) {
            in.x[(size_t) it*N_EMBD + d] = 0.0005f*(1 + (d%31))*(1 + it%3);
        }
        for (int k = 0; k < n_used; ++k) {
            int e = only_bad ? N_EXPERT - 1 : only_other ? 8 + (it + k*3 + salt)%4 : only_new ? 4 + (it + k*3 + salt)%4 : (it*3 + salt*5 + k*7)%N_EXPERT;
            bool duplicate = true;
            while (duplicate) {
                duplicate = false;
                for (int j = 0; j < k; ++j) {
                    if (in.ids[(size_t) it*n_used + j] == e) {
                        e = (e + 1)%N_EXPERT;
                        duplicate = true;
                    }
                }
            }
            in.ids[(size_t) it*n_used + k] = e;
            in.w[(size_t) it*n_used + k] = 0.01f*(1 + (it + k + salt)%5)*(k%2 ? -1.0f : 1.0f);
        }
    }
    return in;
}

static bool run_one(llama_z6_moe_cpu * st_test, llama_z6_moe_cpu * st_ref, const ggml_tensor * up, const ggml_tensor * down,
        const input & in, const char * label) {
    std::vector<float> y_test((size_t) in.n_tokens*N_EMBD, 0.0f);
    std::vector<float> y_ref((size_t) in.n_tokens*N_EMBD, 0.0f);
    llama_z6_moe_cpu_args a = {};
    a.n_embd = N_EMBD;
    a.n_ff = N_FF;
    a.n_expert = N_EXPERT;
    a.n_used = in.n_used;
    a.n_tokens = in.n_tokens;
    a.x = (const uint8_t *) in.x.data();
    a.nb_x = N_EMBD*sizeof(float);
    a.ids = (const uint8_t *) in.ids.data();
    a.nb_ids = in.n_used*sizeof(int32_t);
    a.w = (const uint8_t *) in.w.data();
    a.nb_w = in.n_used*sizeof(float);
    a.up_tensor = up;
    a.up = (const uint8_t *) up->data;
    a.nb_up = up->nb[2];
    a.down = (const uint8_t *) down->data;
    a.nb_down = down->nb[2];
    a.nb_y = N_EMBD*sizeof(float);

    auto run = [&](llama_z6_moe_cpu * st, std::vector<float> & y) {
        a.y = (uint8_t *) y.data();
        std::vector<std::thread> threads;
        for (int i = 0; i < NTH; ++i) {
            threads.emplace_back([&st, &a, i] { llama_z6_moe_cpu_compute(*st, a, i, NTH); });
        }
        for (auto & t : threads) {
            t.join();
        }
    };
    run(st_ref, y_ref);
    run(st_test, y_test);
    if (std::memcmp(y_test.data(), y_ref.data(), y_test.size()*sizeof(float)) != 0) {
        for (size_t i = 0; i < y_test.size(); ++i) {
            if (std::memcmp(&y_test[i], &y_ref[i], sizeof(float)) != 0) {
                std::fprintf(stderr, "%s: first difference at %zu: test %.9g ref %.9g\n", label, i, y_test[i], y_ref[i]);
                break;
            }
        }
        return false;
    }
    std::printf("  %s: OK\n", label);
    return true;
}

static bool run_basic(llama_z6_peer * peer, const ggml_tensor * up, const ggml_tensor * down, bool adapt) {
    int ref_owner = 0, test_owner = 0;
    auto * st_ref = llama_z6_moe_cpu_get(&ref_owner, 0.0f, nullptr);
    auto * st_test = llama_z6_moe_cpu_get(&test_owner, 0.0f, peer);
    bool ok = true;
    for (int c = 0; c < 6; ++c) {
        input in = make_input(32 + c*7, 2 + c%3, c + 1, c == 0);
        char label[64];
        std::snprintf(label, sizeof(label), "repeat %d tokens=%d used=%d", c, in.n_tokens, in.n_used);
        ok = ok && run_one(st_test, st_ref, up, down, in, label);
    }
    if (adapt) {
        const int32_t * slots = peer->hot_slots(up);
        if (slots == nullptr) {
            std::fprintf(stderr, "adapt: no reading slots\n");
            return false;
        }
        std::vector<int32_t> initial(slots, slots + N_EXPERT);
        for (int c = 0; c < 3; ++c) {
            input in = make_input(32, 1, 100 + c, false, true);
            ok = ok && run_one(st_test, st_ref, up, down, in, "adapt counts");
        }
        peer->hot_reading_left(12288);
        slots = peer->hot_slots(up);
        if (slots == nullptr || std::memcmp(slots, initial.data(), N_EXPERT*sizeof(int32_t)) == 0 || slots[N_EXPERT - 1] >= 0) {
            std::fprintf(stderr, "adapt: swap did not skip the unloadable expert or did not happen\n");
            ok = false;
        }
        input in = make_input(32, 2, 200, true);
        ok = ok && run_one(st_test, st_ref, up, down, in, "after swap");

        std::vector<int32_t> before_recheck(slots, slots + N_EXPERT);
        for (int c = 0; c < 16; ++c) {
            input in = make_input(32, 4, 400 + c, false, false, true);
            ok = ok && run_one(st_test, st_ref, up, down, in, "recheck counts");
        }
        peer->hot_reading_left(12287);
        if (std::memcmp(slots, before_recheck.data(), N_EXPERT*sizeof(int32_t)) != 0) {
            std::fprintf(stderr, "adapt: swapped below the remaining-token threshold\n");
            ok = false;
        }
        peer->hot_reading_left(12288);
        slots = peer->hot_slots(up);
        if (slots == nullptr || std::memcmp(slots, before_recheck.data(), N_EXPERT*sizeof(int32_t)) == 0) {
            std::fprintf(stderr, "adapt: no swap at the 16-block recheck\n");
            ok = false;
        }
        input recheck = make_input(32, 4, 500, false, false, true);
        ok = ok && run_one(st_test, st_ref, up, down, recheck, "after recheck");
        peer->hot_restore_small();
        slots = peer->hot_slots(up);
        if (slots == nullptr || std::memcmp(slots, initial.data(), N_EXPERT*sizeof(int32_t)) != 0) {
            std::fprintf(stderr, "adapt: original slot map was not restored\n");
            ok = false;
        }
        input small = make_input(1, 2, 300);
        ok = ok && run_one(st_test, st_ref, up, down, small, "small after return");
    }
    llama_z6_moe_cpu_get(&ref_owner, 0.0f, nullptr);
    llama_z6_moe_cpu_get(&test_owner, 0.0f, nullptr);
    return ok;
}

static bool run_all_hot(llama_z6_peer * peer, const ggml_tensor * up, const ggml_tensor * down) {
    int ref_owner = 0, test_owner = 0;
    auto * st_ref = llama_z6_moe_cpu_get(&ref_owner, 0.0f, nullptr);
    auto * st_test = llama_z6_moe_cpu_get(&test_owner, 0.0f, peer);
    bool ok = true;
    for (int c = 0; c < 6; ++c) {
        input in = make_input(32 + c*3, 2 + c%3, c + 10);
        ok = ok && run_one(st_test, st_ref, up, down, in, "all hot");
    }
    llama_z6_moe_cpu_get(&ref_owner, 0.0f, nullptr);
    llama_z6_moe_cpu_get(&test_owner, 0.0f, nullptr);
    return ok;
}

static bool run_none(llama_z6_peer * peer, const ggml_tensor * up, const ggml_tensor * down) {
    int ref_owner = 0, test_owner = 0;
    auto * st_ref = llama_z6_moe_cpu_get(&ref_owner, 0.0f, nullptr);
    auto * st_test = llama_z6_moe_cpu_get(&test_owner, 0.0f, peer);
    input in = make_input(32, 2, 42);
    const bool ok = run_one(st_test, st_ref, up, down, in, "no hot layer");
    llama_z6_moe_cpu_get(&ref_owner, 0.0f, nullptr);
    llama_z6_moe_cpu_get(&test_owner, 0.0f, nullptr);
    return ok;
}

int main(int argc, char ** argv) {
    const std::string scenario = argc > 1 ? argv[1] : "basic";
    if (scenario != "basic" && scenario != "adapt" && scenario != "allhot" && scenario != "none") {
        std::fprintf(stderr, "usage: %s [basic|adapt|allhot|none]\n", argv[0]);
        return 2;
    }
    ggml_backend_load_all();
    std::vector<ggml_backend_dev_t> devs;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            devs.push_back(ggml_backend_dev_get(i));
        }
    }
    if (devs.empty()) {
        std::fprintf(stderr, "no GPU\n");
        return 1;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(devs[0], nullptr);
    ggml_backend_t helper = devs.size() > 1 ? ggml_backend_dev_init(devs[1], nullptr) : gpu;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (gpu == nullptr || helper == nullptr || cpu == nullptr) {
        return 1;
    }
    ggml_context_ptr ctx(ggml_init({ 4*ggml_tensor_overhead(), nullptr, true }));
    ggml_tensor * up = ctx ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_MXFP4, N_EMBD, N_FF, N_EXPERT) : nullptr;
    ggml_tensor * down = ctx ? ggml_new_tensor_3d(ctx.get(), GGML_TYPE_MXFP4, N_FF, N_EMBD, N_EXPERT) : nullptr;
    ggml_backend_buffer_ptr host_buf(ctx ? ggml_backend_alloc_ctx_tensors(ctx.get(), cpu) : nullptr);
    bool ok = ctx && up && down && host_buf && make_weights(up, down, scenario == "adapt");
    std::unique_ptr<llama_z6_peer> peer;
    if (ok) {
        llama_z6_peer::hot_reading_layer d;
        d.up = up;
        d.down = down;
        d.owner = gpu;
        d.helper = helper;
        d.il = 0;
        d.n_used = 4;
        if (scenario == "allhot") {
            for (int e = 0; e < N_EXPERT; ++e) {
                d.experts.push_back(e);
            }
        } else if (scenario != "none") {
            d.experts = { 0, 1, 2, 3 };
        }
        peer = llama_z6_peer::init_hot_reading({ d });
        ok = peer != nullptr;
    }
    if (ok && scenario == "basic") {
        ok = run_basic(peer.get(), up, down, false);
    } else if (ok && scenario == "adapt") {
        if (!peer->hot_adapt_on() || peer->hot_slots(up) == nullptr) {
            std::fprintf(stderr, "adapt scenario needs LLAMA_Z6_CALDI_LETTURA=1 and LLAMA_Z6_CALDI_ADATTA=1\n");
            ok = false;
        } else {
            ok = run_basic(peer.get(), up, down, true);
        }
    } else if (ok && scenario == "allhot") {
        ok = run_all_hot(peer.get(), up, down);
    } else if (ok && scenario == "none") {
        ok = run_none(peer.get(), up, down);
    }
    std::printf("%s: %s\n", scenario.c_str(), ok ? "OK" : "FAIL");

    peer.reset();
    host_buf.reset();
    ctx.reset();
    ggml_backend_free(cpu);
    if (helper != gpu) {
        ggml_backend_free(helper);
    }
    ggml_backend_free(gpu);
    return ok ? 0 : 1;
}
