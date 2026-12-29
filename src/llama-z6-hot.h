#pragma once

// Z6 (L47): the weights of an expert in the order in which the kernels of ggml/src/ggml-cuda/internal-hot.cuh read them. The same bytes and the same size
// as in the GGUF (MXFP4: blocks of 32 values, an exponent and 16 bytes of codes, the low nibbles are the first 16 values)

#include <cstddef>
#include <cstdint>
#include <cstring>

constexpr int64_t LLAMA_Z6_HOT_N_EMBD = 768;
constexpr int64_t LLAMA_Z6_HOT_N_FF   = 4096;
constexpr size_t  LLAMA_Z6_HOT_SIZE   = (size_t) LLAMA_Z6_HOT_N_EMBD*LLAMA_Z6_HOT_N_FF/32*17; // of up, and of down

constexpr size_t  LLAMA_Z6_HOT_SCRATCH = 512*1024; // at least sizeof(hot_scratch)

inline int llama_z6_hot_code(const uint8_t * block, int i) {
    return i < 16 ? block[1 + i] & 0x0f : block[1 + i - 16] >> 4;
}

// up [n_embd, n_ff]: for each group of 32 rows the codes [n_embd/32 blocks][32 rows][16 bytes], then exponent - 1 [blocks][rows]
// false if an exponent is less than 2: the kernels cannot read it
inline bool llama_z6_hot_up(const uint8_t * src, uint8_t * dst) {
    constexpr int nb    = (int) LLAMA_Z6_HOT_N_EMBD/32;
    constexpr int group = nb*(32*16 + 32);
    memset(dst, 0, LLAMA_Z6_HOT_SIZE);
    for (int r = 0; r < (int) LLAMA_Z6_HOT_N_FF; ++r) {
        uint8_t * out = dst + (size_t) (r/32)*group;
        for (int b = 0; b < nb; ++b, src += 17) {
            if (src[0] < 2) {
                return false;
            }
            out[nb*32*16 + b*32 + r % 32] = src[0] - 1;
            uint8_t * codes = out + b*32*16 + (r % 32)*16;
            for (int i = 0; i < 32; ++i) {
                codes[i/2] |= llama_z6_hot_code(src, i) << (4*(i % 2));
            }
        }
    }
    return true;
}

// down [n_ff, n_embd]: the codes [n_ff columns][n_embd/2 bytes], then exponent - 1 [n_ff/32 blocks][n_embd rows]
inline bool llama_z6_hot_down(const uint8_t * src, uint8_t * dst) {
    constexpr int    nb    = (int) LLAMA_Z6_HOT_N_FF/32;
    constexpr size_t codes = (size_t) LLAMA_Z6_HOT_N_FF*LLAMA_Z6_HOT_N_EMBD/2;
    memset(dst, 0, LLAMA_Z6_HOT_SIZE);
    for (int r = 0; r < (int) LLAMA_Z6_HOT_N_EMBD; ++r) {
        for (int b = 0; b < nb; ++b, src += 17) {
            if (src[0] < 2) {
                return false;
            }
            dst[codes + b*LLAMA_Z6_HOT_N_EMBD + r] = src[0] - 1;
            for (int i = 0; i < 32; ++i) {
                dst[(size_t) (b*32 + i)*(LLAMA_Z6_HOT_N_EMBD/2) + r/2] |= llama_z6_hot_code(src, i) << (4*(r % 2));
            }
        }
    }
    return true;
}
