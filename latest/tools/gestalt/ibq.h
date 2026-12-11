#pragma once
// Port of the TencentARC/SEED-Voken @c1544efff959 IBQ decoder (Apache-2.0, see LICENSE-SEED-Voken) to ggml.
// IBQ-16384 image decoder (TencentARC/IBQ-Tokenizer-16384, network SEED-Voken @c1544efff959, Apache-2.0) on ggml:
// 32x32 (h x w) codebook indices -> 512x512 RGB. Weights from convert_ibq_to_gguf.py (the EMA copies, as the reference
// codec uses). The uint8 conversion is the tokenizer repo's: clamp to [-1, 1], (x + 1) / 2 * 255, truncate.

#include <cstdint>
#include <string>
#include <vector>

struct ibq_ctx;

struct ibq_params {
    std::string model_path;
    int         n_gpu = 0;     // 0 = CPU backend, > 0 = first GPU backend if the build has one
    int         n_threads = 4; // CPU backend threads
};

ibq_ctx * ibq_init(const ibq_params & p);
void      ibq_free(ibq_ctx * ctx);

// bytes held by the decoder weights, and the backend's name (for memory budgets / logs)
size_t       ibq_weight_bytes(const ibq_ctx * ctx);
size_t       ibq_last_compute_bytes(const ibq_ctx * ctx);   // activation buffer of the last ibq_decode (freed after it)
const char * ibq_backend_name(const ibq_ctx * ctx);

// PNG (8-bit RGB, stored / uncompressed deflate blocks; ~3 bytes per pixel) from row-major RGB8
std::vector<uint8_t> ibq_png_encode(const uint8_t * rgb8, int width, int height);

// codes: h*w indices in [0, 16384), row-major (y * w + x). Output: rgb8 (H*W*3, H = 16 h, W = 16 w, row-major RGB).
// out_f32 (optional): the decoder output before clamp, CHW float [3, H, W], for checking against the reference.
// taps (optional): names to capture ("conv_in", "mid", "up<N>_blocks", "up<N>_upsample"), each written as CHW float.
bool ibq_decode(ibq_ctx * ctx, const int32_t * codes, int h, int w, std::vector<uint8_t> & rgb8,
                std::vector<float> * out_f32 = nullptr,
                const std::vector<std::string> * taps = nullptr, std::vector<std::vector<float>> * tap_out = nullptr,
                std::vector<std::vector<int64_t>> * tap_shape = nullptr);
