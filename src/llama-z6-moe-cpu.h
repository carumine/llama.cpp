#pragma once

#include <cstddef>
#include <cstdint>

struct ggml_tensor;
struct llama_z6_peer;

// Z6 (L26): LLAMA_Z6_ESPERTI_CPU=N computes the host experts of the large ubatches (32 tokens or more) on the CPU with N threads, instead of
// uploading all their weights to the device at each ubatch. An ubatch of 1024 tokens uses nearly all the experts: the upload of 1.7 GB for each
// layer takes longer than the matmuls. A kernel for AVX-512 VNNI reads the weights as they are in the GGUF (MXFP4), 16 rows at a time.
// Only for experts without gate, bias or scales and with squared ReLU (up, clamp, relu^2, down). 0 or unset: off

// threads of the variable, 0 if it is not set or the CPU does not have the instructions
int  llama_z6_moe_cpu_threads();

// true if the experts of a layer can be computed by llama_z6_moe_cpu_op for a ubatch of n_tokens tokens: a ubatch larger than those of the
// MoE cache, experts in host memory
bool llama_z6_moe_cpu_ok(const ggml_tensor * up, const ggml_tensor * down, int64_t n_tokens);

// buffers and barrier of the threads that compute the graphs of an owner (its scheduler), which computes one graph at a time
// clamp: limit*tanh(x/limit) before the squared ReLU, 0 = none
struct llama_z6_moe_cpu;
llama_z6_moe_cpu * llama_z6_moe_cpu_get(const void * owner, float clamp, const llama_z6_peer * peer = nullptr);

// custom op: src = input [n_embd, n_tokens], experts selected [n_used, n_tokens], weights [1, n_used, n_tokens], up, down
// result [n_embd, n_tokens]: for each token the weighted sum of its experts, summed in the order of the selection
void llama_z6_moe_cpu_op(ggml_tensor * dst, int ith, int nth, void * userdata);

// the computation without ggml, called by nth threads at once
struct llama_z6_moe_cpu_args {
    int n_embd, n_ff, n_expert, n_used, n_tokens;
    const uint8_t * x;    size_t nb_x;    // F32
    const uint8_t * ids;  size_t nb_ids;  // I32
    const uint8_t * w;    size_t nb_w;    // F32
    const ggml_tensor * up_tensor = nullptr; // the tensor pointer used to find the peer graph
    const uint8_t * up;   size_t nb_up;   // MXFP4, size of an expert
    const uint8_t * down; size_t nb_down;
    uint8_t       * y;    size_t nb_y;    // F32
    bool by_neuron = false;               // the layout of down, see llama_z6_moe_cpu_to_neurons
    bool by_lanes  = false;               // the layout of up, see llama_z6_moe_cpu_to_lanes
};
void llama_z6_moe_cpu_compute(llama_z6_moe_cpu & st, const llama_z6_moe_cpu_args & a, int ith, int nth);

// the experts of a few tokens (up to 64), each computed by all the threads: one row for each expert of each token, not weighted and not summed
// the rows of the ids < 0 are not written. rows_reserve: before the threads start, for n_rows = n_used*n_tokens
struct llama_z6_moe_cpu_rows_args {
    int n_embd, n_ff, n_expert, n_used, n_tokens;
    const float   * x;    // [n_embd, n_tokens]
    const int32_t * ids;  // [n_used, n_tokens]
    const uint8_t * up;   size_t nb_up; // MXFP4, size of an expert
    const uint8_t * down; size_t nb_down;
    float         * y;    // [n_embd, n_used, n_tokens]
    const int32_t * sel;  // [n_used, n_tokens] all the selected experts, also those that a device computes, for LLAMA_Z6_ESPERTI_TRACCIA
    int             il;   // the layer
    bool by_neuron = false; // the layout of down, see llama_z6_moe_cpu_to_neurons
    bool by_lanes  = false; // the layout of up, see llama_z6_moe_cpu_to_lanes
};

// LLAMA_Z6_ESPERTI_GEN=N: llama_z6_moe_cpu_rows with N threads for the experts that the MoE cache leaves to the CPU (see llama_moe_cache serve()),
// instead of the matmuls of the CPU backend. 0 or unset: off
int  llama_z6_moe_cpu_rows_threads();

// LLAMA_Z6_ESPERTI_GEN_TUTTI=1: with it, all the experts of the small ubatches, see llama_moe_cache::z6_build_all. The ubatches in between, with
// more tokens than a lookup within the graph, are then computed as the large ones (llama_z6_moe_cpu_ok)
bool llama_z6_moe_cpu_rows_all();
bool llama_z6_moe_cpu_rows_ok(const ggml_tensor * up, const ggml_tensor * down);

// custom op: src = input [n_embd, 1, n_tokens], ids [n_used, n_tokens], up, down; result [n_embd, n_used, n_tokens]
void llama_z6_moe_cpu_rows_op(ggml_tensor * dst, int ith, int nth, void * userdata);

// LLAMA_Z6_SQUADRA=1 (with LLAMA_Z6_ESPERTI_GEN=N): N threads of their own for the experts, instead of those of the CPU backend. Any thread can give
// them a job and wait for it, so the device backend can do it by itself (GGML_Z6_HOST_DIRETTA=1), and the thread that queues the graphs is free
// to queue them. Each one keeps to a core, the first core of each node stays free for the other threads. They sleep after 50 ms without a job
bool llama_z6_crew_on();

// the calling thread, which waits for the device or for the crew, keeps to the free cores. LLAMA_Z6_POSTI=a,b gives a CPU to each of the two: a to the
// one that queues the graphs of a few tokens and chooses the tokens (seat 0), b to the one that answers the device (seat 1). On a CPU of a core of the
// crew the first one is 20 to 40% slower, about 100 us a step
void llama_z6_crew_spare_thread(int seat);
// only for measures (GGML_Z6_HOST_TEMPI=1): a call of layer il came, or was answered
void llama_z6_call_time(int il, bool answered);

// takes one of the CPUs of the free cores for a thread that calls llama_z6_crew_keep_to with it, -1 if there is only one. Before the other threads start
int  llama_z6_crew_take_cpu();
void llama_z6_crew_keep_to(int cpu);

// llama_z6_moe_cpu_rows on the threads of the crew
void llama_z6_crew_rows(llama_z6_moe_cpu & st, const llama_z6_moe_cpu_rows_args & a);

void llama_z6_moe_cpu_rows_reserve(llama_z6_moe_cpu & st, int n_ff, int n_rows);
// if the experts of a layer are split between the NUMA nodes in long runs of rows, the threads of each node compute the rows on it: a read of the
// memory of the other node takes the bandwidth of the link between them. Before the threads start, true if it is so
bool llama_z6_moe_cpu_rows_nodes(llama_z6_moe_cpu & st, const uint8_t * up, size_t nb_up, const uint8_t * down, size_t nb_down, int n_embd, int n_ff, int n_expert);
void llama_z6_moe_cpu_rows(llama_z6_moe_cpu & st, const llama_z6_moe_cpu_rows_args & a, int ith, int nth);

// Z6 (L41): LLAMA_Z6_ESPERTI_A_PEZZI=1 (with LLAMA_Z6_ESPERTI_SPARSI=1, the crew and the experts split between the nodes): the same computation without
// fixed shares and without a barrier between the two matrices. A thread that has finished its rows of up takes some of the ones left to another thread
// of its node, then the lines of down one after the other: those of an expert as soon as all its neurons are known. The time of a read of the memory
// changes from thread to thread, so with fixed shares most of them wait for the last one, twice. rows_begin: before the threads start, false if
// llama_z6_moe_cpu_rows has to be used
bool llama_z6_moe_cpu_rows_begin(llama_z6_moe_cpu & st, const llama_z6_moe_cpu_rows_args & a, int nth);
void llama_z6_moe_cpu_rows_queue(llama_z6_moe_cpu & st, const llama_z6_moe_cpu_rows_args & a, int ith, int nth);

// Z6 (L34): LLAMA_Z6_ESPERTI_SPARSI=1 (with LLAMA_Z6_ESPERTI_GEN_TUTTI=1) keeps the down matrices of the experts by neuron in host memory. After the
// squared ReLU most of the neurons are zero, also those too small for 8 bits next to the others of their block, and the CPU reads only the columns of
// the others: the read of the weights is most of the time with a few tokens. In a GGUF block there are 32 neurons, so all the blocks are read.
// The conversion is in place, with the same size, and the results do not change. Only the functions of this file can read such a matrix
bool llama_z6_moe_cpu_by_neuron(const ggml_tensor * down);

// converts down, after llama_z6_moe_cpu_rows_nodes and before the threads start. False if it cannot be: the matrix does not change
bool llama_z6_moe_cpu_to_neurons(llama_z6_moe_cpu & st, const ggml_tensor * up, ggml_tensor * down);

// Z6 (L42): LLAMA_Z6_ESPERTI_CORSIE=1 (with LLAMA_Z6_ESPERTI_SPARSI=1) keeps the up matrices in host memory as the registers of the kernel read them:
// 32 rows after the other, with 4 values of each row in a lane. From the blocks of the GGUF the kernel has to gather each register from 16 rows, which
// takes longer than the products of a few tokens. In place, with the same size, and the results do not change
bool llama_z6_moe_cpu_by_lanes(const ggml_tensor * up);

// converts up, after llama_z6_moe_cpu_to_neurons of the same experts. False if it cannot be: the matrix does not change
bool llama_z6_moe_cpu_to_lanes(ggml_tensor * up, const ggml_tensor * down);

// expert e of a matrix as in the GGUF, nb[2] bytes
void llama_z6_moe_cpu_expert(const ggml_tensor * w, int64_t e, uint8_t * out);
