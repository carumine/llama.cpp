#include "common-context.cuh"

#include <atomic>
#include <chrono>
#include <memory>
#include <utility>
#include <vector>

// internal ops (custom ops without a function, see ggml_custom_4d)

bool ggml_cuda_internal_op_supported(const ggml_tensor * op);

// true if the kernels depend on values in host memory that change from call to call (sizes, number of passes): a captured graph would repeat the old ones
bool ggml_cuda_internal_op_varies(const ggml_tensor * op);

// false if the node is not an internal op of this backend
bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// internal ops that run on side streams next to the nodes after them, per backend context
struct ggml_cuda_internal_async {
    cudaStream_t streams[5] = {};
    cudaEvent_t  event      = nullptr;
    cudaEvent_t  event_call = nullptr; // the arguments of the last host call are in host memory

    std::vector<const ggml_tensor *> fills; // copies that did not join yet, in turn on the first streams
    std::vector<const ggml_tensor *> books; // book ops that did not join yet, on the stream after them
    std::vector<const ggml_tensor *> calls; // host calls that did not join yet, on the last stream

    // a host call waits on a thread of the CUDA runtime until a thread of the application has called its function:
    // the thread that queues the graph, or the one that waits for the backend (see ggml_cuda_internal_async_serve)
    struct host_request {
        ggml_cuda_internal_async * as;
        void (*fn)(void *);
        void * user;
        std::atomic<int64_t> n_served{0};
        std::chrono::steady_clock::time_point t_post, t_end; // Z6: GGML_Z6_HOST_TEMPI=1
    };
    std::vector<std::unique_ptr<host_request>>      requests; // of all the host calls of the context, the captured graphs keep them
    std::atomic<host_request *>                     pending{nullptr};
    std::vector<std::pair<host_request *, int64_t>> waits;    // of calls: n_served of the request after the call, -1 if the call is captured

    // Z6 (L35): GGML_Z6_HOST_SEGNALI=1, see host_signals
    struct host_signals * signals       = nullptr; // host memory
    uint32_t            * signals_state = nullptr; // device memory
    uint32_t              signals_last  = 0;       // number of the last call that the host has seen
    std::atomic<bool>     signals_running{false};  // a graph may call: the thread that watches the calls does not sleep
    std::chrono::steady_clock::time_point signals_end; // GGML_Z6_HOST_TEMPI=1

    // Z6 (L36): GGML_Z6_F32_BF16=1, see ggml_cuda_internal_bf16_twin
    struct bf16_twin {
        const void * w;    // the F32 weights
        void       * data; // the same values as BF16, nullptr if they are not all BF16 values
    };
    std::vector<bf16_twin> twins;

    ~ggml_cuda_internal_async();
};

// true while such an op did not join, a CUDA graph capture cannot end before
bool ggml_cuda_internal_async_open(const ggml_backend_cuda_context & ctx);

// before a node is computed: its stream waits for the side ops that the node depends on, for all of them if node is NULL
void ggml_cuda_internal_async_join(ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// true if the node reads the result of a side op that did not join yet
bool ggml_cuda_internal_async_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// Z6 (L35): before a graph is launched, and after the stream of the backend is idle
void ggml_cuda_internal_async_begin(ggml_backend_cuda_context & ctx);
void ggml_cuda_internal_async_idle(ggml_backend_cuda_context & ctx);

// before the backend waits for its stream: call the functions of the host calls of the stream, until it is idle
void ggml_cuda_internal_async_serve(ggml_backend_cuda_context & ctx);

// Z6 (L21): call the functions of the host calls that wait for them now, without waiting for the stream. For the thread that launches the
// chunks of a captured graph: the first chunks may already wait for a function while it launches the others
// nothing without GGML_Z6_LANCI_SERVITI=1
void ggml_cuda_internal_async_serve_pending(ggml_backend_cuda_context & ctx);

// Z6: before a thread waits for an event: call the functions of the host calls of all the contexts until the event is done
// (only with LLAMA_Z6_LOOKUP_GRAFO_MULTI=1 and host calls in use, otherwise nothing)
void ggml_cuda_internal_async_serve_event(cudaEvent_t event);

// Z6 (L36): GGML_Z6_F32_BF16=1: weights that the GGUF has as F32 but were trained as BF16 (the routers of the experts, 6 MiB for each layer) are
// read as BF16: half of the bytes for the same values. The first matmul with them makes a copy in device memory and checks each value
// returns the BF16 weights for w, contiguous rows of the same length, or nullptr
const void * ggml_cuda_internal_bf16_twin(ggml_backend_cuda_context & ctx, const ggml_tensor * w);

// Z6 (L69): mask is the result of ggml_internal_indexer_pick and it holds the list of the visible cells of each query, not a mask: the lists of k cells one
// after the other and then the number of cells of each. nullptr if it is a mask
const int32_t * ggml_cuda_internal_pick_list(const ggml_tensor * mask);

// Z6 (L43): src1 is a read of ggml_internal_hc_step: its q8_1 rows, or nullptr if there are none
const void * ggml_cuda_internal_hc_step_rows(const ggml_tensor * src1);
