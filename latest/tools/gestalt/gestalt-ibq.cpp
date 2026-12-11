// Gestalt image hook on the ggml IBQ decoder (see gestalt-ibq.h).
#include "gestalt-ibq.h"

#include "ibq.h"

#include <cstdio>
#include <mutex>

static ibq_ctx *  g_ibq = nullptr;
static std::mutex g_ibq_mu;   // one decode at a time: the decoder owns one backend and allocates per call

bool gestalt_ibq_init(const std::string & gguf_path, int n_gpu_layers, int n_threads, std::string & err) {
    std::lock_guard<std::mutex> lk(g_ibq_mu);
    if (g_ibq) return true;
    ibq_params p;
    p.model_path = gguf_path;
    p.n_gpu      = n_gpu_layers > 0 ? 1 : 0;
    p.n_threads  = n_threads > 0 ? n_threads : 4;
    g_ibq = ibq_init(p);
    if (!g_ibq) {
        err = "cannot load IBQ decoder " + gguf_path;
        return false;
    }
    fprintf(stderr, "gestalt-ibq: decoder on %s, weights %.1f MiB (+ an activation buffer per decode, freed after it)\n",
            ibq_backend_name(g_ibq), ibq_weight_bytes(g_ibq) / 1048576.0);
    return true;
}

bool gestalt_ibq_ready() { return g_ibq != nullptr; }

void gestalt_ibq_free() {
    std::lock_guard<std::mutex> lk(g_ibq_mu);
    ibq_free(g_ibq);
    g_ibq = nullptr;
}

size_t gestalt_ibq_weight_bytes() { return ibq_weight_bytes(g_ibq); }
size_t gestalt_ibq_last_compute_bytes() { return ibq_last_compute_bytes(g_ibq); }

bool decode_png(const std::vector<int32_t> & codes, int h, int w, std::string & png_out, std::string & err) {
    std::lock_guard<std::mutex> lk(g_ibq_mu);
    if (!g_ibq) { err = "IBQ decoder not loaded (--ibq)"; return false; }
    if (h <= 0 || w <= 0 || (size_t) h * w != codes.size()) {
        err = "codes count " + std::to_string(codes.size()) + " != h*w " + std::to_string(h) + "x" + std::to_string(w);
        return false;
    }
    for (int32_t c : codes) {
        if (c < 0 || c >= 16384) { err = "IBQ code out of range: " + std::to_string(c); return false; }
    }
    std::vector<uint8_t> rgb8;
    if (!ibq_decode(g_ibq, codes.data(), h, w, rgb8)) { err = "IBQ decode failed"; return false; }
    const std::vector<uint8_t> png = ibq_png_encode(rgb8.data(), w * 16, h * 16);
    png_out.assign((const char *) png.data(), png.size());
    return true;
}
