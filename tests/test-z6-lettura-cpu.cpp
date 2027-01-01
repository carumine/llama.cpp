// Z6: autonomous CPU reading benchmark with random MXFP4 experts

#include "ggml.h"
#include "ggml-backend.h"
#include "llama-z6-moe-cpu.h"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <random>
#include <vector>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <linux/mempolicy.h>

extern "C" bool ggml_backend_buffer_is_host(ggml_backend_buffer_t) { return true; }
extern "C" const char * ggml_backend_buffer_name(ggml_backend_buffer_t) { return "Host"; }
extern "C" void ggml_abort(const char * file, int line, const char * fmt, ...) {
    va_list args;
    va_start(args, fmt);
    std::fprintf(stderr, "%s:%d: ", file, line);
    std::vfprintf(stderr, fmt, args);
    va_end(args);
    std::abort();
}

static constexpr int K = 768, H = 4096, E = 512;
static constexpr size_t ME = (size_t) K*H/32*17;
static const int kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

static float half(uint8_t e) {
    const uint32_t bits = e < 2 ? 0x00200000u << e : (uint32_t) (e - 1) << 23;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static uint8_t * zone(size_t n) {
    n = ((n >> 21) + 1) << 21;
    void * p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        std::fprintf(stderr, "mmap failed\n");
        std::exit(1);
    }
    madvise(p, n, getenv("Z6_NODES") != nullptr ? MADV_NOHUGEPAGE : MADV_HUGEPAGE);
    return (uint8_t *) p;
}

static void place_nodes(uint8_t * p, size_t bytes) {
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    const size_t n = bytes/page;
    std::vector<void *> pages(n);
    std::vector<int> nodes(n), status(n, -1);
    for (size_t i = 0; i < n; ++i) {
        pages[i] = p + i*page;
        nodes[i] = (i*page % ME) >= ME/2 ? 1 : 0;
    }
    if (syscall(SYS_move_pages, 0, n, pages.data(), nodes.data(), status.data(), nullptr, MPOL_MF_MOVE | MPOL_MF_STRICT) != 0) {
        std::fprintf(stderr, "move_pages failed\n");
        std::exit(1);
    }
    for (int s : status) {
        if (s < 0) {
            std::fprintf(stderr, "page placement failed\n");
            std::exit(1);
        }
    }
}

static void quant(const float * x, int n, std::vector<int> & q, std::vector<double> & d) {
    q.resize(n);
    d.resize(n/32);
    for (int b = 0; b < n/32; ++b) {
        float m = 0;
        for (int i = 0; i < 32; ++i) {
            m = std::max(m, std::fabs(x[b*32 + i]));
        }
        const float s = m/127.0f;
        const float id = s != 0 ? 1.0f/s : 0;
        d[b] = s;
        for (int i = 0; i < 32; ++i) {
            q[b*32 + i] = (int) std::lround(x[b*32 + i]*id);
        }
    }
}

static void matmul(const uint8_t * w, int rows, int cols, const std::vector<int> & q, const std::vector<double> & d, std::vector<float> & y) {
    y.resize(rows);
    const int nb = cols/32;
    for (int r = 0; r < rows; ++r) {
        double sum = 0;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * p = w + ((size_t) r*nb + b)*17;
            int acc = 0;
            for (int j = 0; j < 16; ++j) {
                acc += kv[p[1 + j] & 15]*q[b*32 + j] + kv[p[1 + j] >> 4]*q[b*32 + 16 + j];
            }
            sum += (double) acc*half(p[0])*d[b];
        }
        y[r] = (float) sum;
    }
}

static void make_tensor(ggml_tensor & t, void * data, int ne0, int ne1, int ne2, size_t row, const char * name) {
    std::memset(&t, 0, sizeof(t));
    t.type = GGML_TYPE_MXFP4;
    t.buffer = (ggml_backend_buffer_t) &t;
    t.ne[0] = ne0;
    t.ne[1] = ne1;
    t.ne[2] = ne2;
    t.ne[3] = 1;
    t.nb[0] = 1;
    t.nb[1] = row;
    t.nb[2] = (size_t) ne1*row;
    t.nb[3] = t.nb[2]*ne2;
    t.data = data;
    std::strncpy(t.name, name, sizeof(t.name) - 1);
}

static uint64_t hash_bytes(const float * p, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    const uint8_t * bytes = (const uint8_t *) p;
    for (size_t i = 0; i < n*sizeof(float); ++i) {
        h = (h ^ bytes[i])*1099511628211ULL;
    }
    return h;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s threads layers [tokens ...]\n", argv[0]);
        return 2;
    }
    const int nth = std::atoi(argv[1]);
    const int layers = std::atoi(argv[2]);
    int used = getenv("Z6_USED") != nullptr ? std::atoi(getenv("Z6_USED")) : 10;
    if (getenv("Z6_SINGLE") != nullptr) {
        used = 1;
    }
    const int reps = getenv("Z6_REPS") != nullptr ? std::atoi(getenv("Z6_REPS")) : 20;
    const bool check = getenv("Z6_CHECK") != nullptr;
    const bool hashes = getenv("Z6_HASH") != nullptr;
    const bool perf_stop = getenv("Z6_PERF_STOP") != nullptr;
    const int perf_iters = getenv("Z6_PERF_ITERS") != nullptr ? std::atoi(getenv("Z6_PERF_ITERS")) : 10;
    int perf_done = 0;
    if (nth <= 0 || layers <= 0 || used <= 0 || used > 10 || reps <= 0 || (perf_stop && perf_iters <= 0)) {
        return 2;
    }
    omp_set_num_threads(nth);
    std::vector<int> cases;
    for (int i = 3; i < argc; ++i) {
        cases.push_back(std::atoi(argv[i]));
    }
    if (cases.empty()) {
        cases = {1, 2, 4, 9, 20, 64, 1024};
    }
    const int max_tokens = *std::max_element(cases.begin(), cases.end());

    std::vector<uint8_t *> up(layers), down(layers);
    std::vector<ggml_tensor> up_t(layers), down_t(layers);
    for (int l = 0; l < layers; ++l) {
        up[l] = zone(E*ME);
        down[l] = zone(E*ME);
    }
#pragma omp parallel for collapse(2) schedule(static)
    for (int l = 0; l < layers; ++l) {
        for (int e = 0; e < E; ++e) {
            std::mt19937 rng(l*1000 + e);
            for (uint8_t * w : {up[l] + e*ME, down[l] + e*ME}) {
                for (size_t i = 0; i < ME; i += 4) {
                    const uint32_t v = rng();
                    std::memcpy(w + i, &v, 4);
                }
                for (size_t i = 0; i < ME; i += 17) {
                    w[i] = 116 + w[i]%8;
                }
            }
        }
    }
    for (int l = 0; l < layers; ++l) {
        make_tensor(up_t[l], up[l], K, H, E, (size_t) (K/32)*17, "up");
        make_tensor(down_t[l], down[l], H, K, E, (size_t) (H/32)*17, "down");
    }

    if (getenv("Z6_NODES") != nullptr) {
        for (int l = 0; l < layers; ++l) {
            place_nodes(up[l], E*ME);
            place_nodes(down[l], E*ME);
        }
    }
    llama_z6_moe_cpu * st = llama_z6_moe_cpu_get((const void *) up.data(), 16.0f);
    if (getenv("Z6_NODES") != nullptr) {
        for (int l = 0; l < layers; ++l) {
            llama_z6_moe_cpu_rows_nodes(*st, up[l], ME, down[l], ME, K, H, E);
        }
    }
    if (getenv("Z6_CONVERT") != nullptr) {
        for (int l = 0; l < layers; ++l) {
            if (!llama_z6_moe_cpu_to_neurons(*st, &up_t[l], &down_t[l])) {
                std::fprintf(stderr, "sparse conversion failed for layer %d\n", l);
                return 1;
            }
            if (getenv("Z6_LANES") != nullptr && !llama_z6_moe_cpu_to_lanes(&up_t[l], &down_t[l])) {
                std::fprintf(stderr, "lane conversion failed for layer %d\n", l);
                return 1;
            }
        }
    }
    if (getenv("Z6_NODES") != nullptr) {
        for (int l = 0; l < layers; ++l) {
            place_nodes(up[l], E*ME);
            place_nodes(down[l], E*ME);
        }
    }

    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0, 1);
    std::vector<float> x((size_t) max_tokens*K), weights((size_t) max_tokens*used), y((size_t) max_tokens*K);
    std::vector<int32_t> ids((size_t) max_tokens*used);
    for (float & v : x) {
        v = normal(rng);
    }
    for (float & v : weights) {
        v = 0.05f + (rng()%1000)*1e-4f;
    }
    std::vector<double> cumulative(E);
    std::vector<int> rank(E);
    double total = 0;
    for (int i = 0; i < E; ++i) {
        rank[i] = i;
    }
    std::shuffle(rank.begin(), rank.end(), rng);
    for (int i = 0; i < E; ++i) {
        cumulative[i] = total += 1.0/(rank[i] + 40);
    }
    for (int it = 0; it < max_tokens; ++it) {
        for (int k = 0; k < used; ) {
            const double r = total*(rng()/4294967296.0);
            const int e = (int) (std::lower_bound(cumulative.begin(), cumulative.end(), r) - cumulative.begin());
            bool duplicate = false;
            for (int j = 0; j < k; ++j) {
                duplicate |= ids[it*used + j] == e;
            }
            if (!duplicate) {
                ids[it*used + k++] = e;
            }
        }
    }
    if (getenv("Z6_SINGLE") != nullptr) {
        std::fill(ids.begin(), ids.end(), 0);
    }

    auto args = [&](int l, int n) {
        llama_z6_moe_cpu_args a = {};
        a.n_embd = K;
        a.n_ff = H;
        a.n_expert = E;
        a.n_used = used;
        a.n_tokens = n;
        a.x = (const uint8_t *) x.data();
        a.nb_x = K*sizeof(float);
        a.ids = (const uint8_t *) ids.data();
        a.nb_ids = used*sizeof(int32_t);
        a.w = (const uint8_t *) weights.data();
        a.nb_w = used*sizeof(float);
        a.up_tensor = &up_t[l];
        a.up = up[l];
        a.nb_up = ME;
        a.down = down[l];
        a.nb_down = ME;
        a.y = (uint8_t *) y.data();
        a.nb_y = K*sizeof(float);
        a.by_neuron = llama_z6_moe_cpu_by_neuron(&down_t[l]);
        a.by_lanes = llama_z6_moe_cpu_by_lanes(&up_t[l]);
        return a;
    };
    auto run = [&](const llama_z6_moe_cpu_args & a) {
#pragma omp parallel
        llama_z6_moe_cpu_compute(*st, a, omp_get_thread_num(), omp_get_num_threads());
    };

    std::printf("READY threads=%d layers=%d used=%d sparse=%d\n", nth, layers, used, (int) llama_z6_moe_cpu_by_neuron(&down_t[0]));
    std::fflush(stdout);
    if (perf_stop) {
        std::raise(SIGSTOP);
    }
    if (check) {
        for (int n : cases) {
            if (n > 9) {
                continue;
            }
            const auto a = args(0, n);
            run(a);
            double worst = 0;
            for (int it = 0; it < n; ++it) {
                std::vector<double> sum(K, 0);
                std::vector<int> q;
                std::vector<double> d;
                std::vector<float> h, o;
                std::vector<uint8_t> unpacked(ME), unpacked_up(ME);
                for (int k = 0; k < used; ++k) {
                    const int e = ids[it*used + k];
                    quant(x.data() + (size_t) it*K, K, q, d);
                    const uint8_t * uw = up[0] + e*ME;
                    if (llama_z6_moe_cpu_by_lanes(&up_t[0])) {
                        llama_z6_moe_cpu_expert(&up_t[0], e, unpacked_up.data());
                        uw = unpacked_up.data();
                    }
                    matmul(uw, H, K, q, d, h);
                    for (float & v : h) {
                        double u = v > 0 ? v : 0;
                        u = 16.0*tanh(u/16.0);
                        v = (float) (u*u);
                    }
                    quant(h.data(), H, q, d);
                    const uint8_t * dw = down[0] + e*ME;
                    if (llama_z6_moe_cpu_by_neuron(&down_t[0])) {
                        llama_z6_moe_cpu_expert(&down_t[0], e, unpacked.data());
                        dw = unpacked.data();
                    }
                    matmul(dw, K, H, q, d, o);
                    for (int i = 0; i < K; ++i) {
                        sum[i] += (double) o[i]*weights[it*used + k];
                    }
                }
                double scale = 0, error = 0;
                for (int i = 0; i < K; ++i) {
                    scale = std::max(scale, std::fabs(sum[i]));
                    error = std::max(error, std::fabs(sum[i] - y[(size_t) it*K + i]));
                }
                worst = std::max(worst, scale > 0 ? error/scale : error);
            }
            std::printf("check tokens=%d max_rel=%.9g\n", n, worst);
        }
    }
    if (hashes) {
        for (int n : cases) {
            run(args(0, n));
            std::printf("hash tokens=%d value=%016llx\n", n, (unsigned long long) hash_bytes(y.data(), (size_t) n*K));
        }
    }

    std::printf("%6s %12s %12s\n", "tokens", "median_ms", "runs");
    for (int n : cases) {
        std::vector<double> samples;
        for (int i = 0; i < reps + 2; ++i) {
            const auto begin = std::chrono::steady_clock::now();
            run(args(0, n));
            const auto end = std::chrono::steady_clock::now();
            if (perf_stop && ++perf_done == perf_iters) {
                std::raise(SIGSTOP);
            }
            if (i >= 2) {
                samples.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
            }
        }
        std::sort(samples.begin(), samples.end());
        const double median = samples[(samples.size() - 1)/2];
        std::printf("%6d %12.3f %12d\n", n, median, reps);
        std::fflush(stdout);
    }
    return 0;
}
