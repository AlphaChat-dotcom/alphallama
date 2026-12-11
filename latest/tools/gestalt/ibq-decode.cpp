// ibq-decode: run the ggml IBQ decoder on a codes .npy (int64 or int32, h*w values) and write raw outputs for checking
// against the torch reference (a dump of the PyTorch decoder outputs for the same codes):
//   <out>.out_f32.raw  float32 CHW [3, 16h, 16w], before clamp
//   <out>.rgb8.raw     uint8 HWC [16h, 16w, 3]
//   <out>.<tap>.raw    float32 CHW, for each -tap name (conv_in, mid, upN_blocks, upN_upsample)
// usage: ibq-decode -m ibq.gguf -c codes.npy -o OUT_PREFIX [-ngl 1] [-t 4] [-tap NAME ...] [-r REPEATS]
#include "ibq.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static bool read_npy_codes(const std::string & path, std::vector<int32_t> & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[6];
    f.read(magic, 6);
    if (memcmp(magic, "\x93NUMPY", 6) != 0) return false;
    uint8_t ver[2];
    f.read((char *) ver, 2);
    uint32_t hlen = 0;
    if (ver[0] == 1) { uint16_t h16; f.read((char *) &h16, 2); hlen = h16; } else { f.read((char *) &hlen, 4); }
    std::string hdr(hlen, '\0');
    f.read(&hdr[0], hlen);
    const bool i64 = hdr.find("'<i8'") != std::string::npos, i32 = hdr.find("'<i4'") != std::string::npos;
    if (!i64 && !i32) { fprintf(stderr, "codes must be little-endian int64 or int32: %s\n", hdr.c_str()); return false; }
    if (hdr.find("'fortran_order': True") != std::string::npos) { fprintf(stderr, "fortran order not supported\n"); return false; }
    std::vector<char> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const size_t n = data.size() / (i64 ? 8 : 4);
    out.resize(n);
    for (size_t i = 0; i < n; ++i) out[i] = i64 ? (int32_t) ((const int64_t *) data.data())[i] : ((const int32_t *) data.data())[i];
    return true;
}

static void write_raw(const std::string & path, const void * d, size_t n) {
    FILE * f = fopen(path.c_str(), "wb");
    fwrite(d, 1, n, f);
    fclose(f);
}

int main(int argc, char ** argv) {
    ibq_params p;
    std::string codes_path, out;
    std::vector<std::string> taps;
    int reps = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-m" && i + 1 < argc) p.model_path = argv[++i];
        else if (a == "-c" && i + 1 < argc) codes_path = argv[++i];
        else if (a == "-o" && i + 1 < argc) out = argv[++i];
        else if (a == "-ngl" && i + 1 < argc) p.n_gpu = atoi(argv[++i]);
        else if (a == "-t" && i + 1 < argc) p.n_threads = atoi(argv[++i]);
        else if (a == "-tap" && i + 1 < argc) taps.push_back(argv[++i]);
        else if (a == "-r" && i + 1 < argc) reps = atoi(argv[++i]);
        else { fprintf(stderr, "usage: %s -m ibq.gguf -c codes.npy -o OUT_PREFIX [-ngl 1] [-t 4] [-tap NAME ...] [-r REPEATS]\n", argv[0]); return 1; }
    }
    if (p.model_path.empty() || codes_path.empty() || out.empty()) { fprintf(stderr, "missing -m / -c / -o\n"); return 1; }
    std::vector<int32_t> codes;
    if (!read_npy_codes(codes_path, codes)) { fprintf(stderr, "cannot read %s\n", codes_path.c_str()); return 1; }
    int hw = 1;
    while (hw * hw < (int) codes.size()) ++hw;
    if (hw * hw != (int) codes.size()) { fprintf(stderr, "codes count %zu is not a square grid\n", codes.size()); return 1; }

    const auto t0 = std::chrono::steady_clock::now();
    ibq_ctx * c = ibq_init(p);
    if (!c) return 1;
    const auto t1 = std::chrono::steady_clock::now();
    std::vector<uint8_t> rgb8;
    std::vector<float> f32;
    std::vector<std::vector<float>> tv;
    std::vector<std::vector<int64_t>> ts;
    double best_ms = 1e30;
    for (int r = 0; r < reps; ++r) {
        const auto a = std::chrono::steady_clock::now();
        if (!ibq_decode(c, codes.data(), hw, hw, rgb8, &f32, taps.empty() ? nullptr : &taps, &tv, &ts)) { ibq_free(c); return 1; }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
        best_ms = std::min(best_ms, ms);
        fprintf(stderr, "ibq-decode: run %d %.1f ms\n", r, ms);
    }
    write_raw(out + ".out_f32.raw", f32.data(), f32.size() * sizeof(float));
    write_raw(out + ".rgb8.raw", rgb8.data(), rgb8.size());
    for (size_t i = 0; i < taps.size(); ++i) {
        if (tv[i].empty()) continue;
        write_raw(out + "." + taps[i] + ".raw", tv[i].data(), tv[i].size() * sizeof(float));
        fprintf(stderr, "tap %s [%lld, %lld, %lld]\n", taps[i].c_str(), (long long) ts[i][0], (long long) ts[i][1], (long long) ts[i][2]);
    }
    fprintf(stderr, "ibq-decode: %dx%d codes -> %zu bytes rgb8; load %.0f ms, best decode %.1f ms over %d run(s)\n", hw, hw,
            rgb8.size(), std::chrono::duration<double, std::milli>(t1 - t0).count(), best_ms, reps);
    fprintf(stderr, "ibq-decode: backend %s, weights %.1f MiB, compute buffer %.1f MiB\n", ibq_backend_name(c),
            ibq_weight_bytes(c) / 1048576.0, ibq_last_compute_bytes(c) / 1048576.0);
    {
        const std::vector<uint8_t> png = ibq_png_encode(rgb8.data(), hw * 16, hw * 16);
        write_raw(out + ".png", png.data(), png.size());
    }
    ibq_free(c);
    return 0;
}
