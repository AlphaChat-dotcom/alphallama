#pragma once
// Gestalt image output without Python: IBQ codes -> PNG through the ggml IBQ decoder (ibq.h; port of the
// TencentARC/SEED-Voken @c1544efff959 IBQ decoder, Apache-2.0). One decoder per process, loaded at startup on the same
// backend as the LLM (-ngl > 0 -> first GPU), and used through decode_png(), the server's single image hook.
#include <cstdint>
#include <string>
#include <vector>

// Load the decoder GGUF (convert_ibq_to_gguf.py). Logs backend and weight bytes. Returns false (with err) on failure.
bool gestalt_ibq_init(const std::string & gguf_path, int n_gpu_layers, int n_threads, std::string & err);
bool gestalt_ibq_ready();
void gestalt_ibq_free();
// bytes the decoder holds on its backend: weights, and the activation buffer of the last decode (freed after each decode)
size_t gestalt_ibq_weight_bytes();
size_t gestalt_ibq_last_compute_bytes();

// codes: h*w IBQ indices in [0, 16384), row-major. png_out: the PNG file bytes (16h x 16w RGB).
bool decode_png(const std::vector<int32_t> & codes, int h, int w, std::string & png_out, std::string & err);
