// Gestalt (GeWu-Lab, arXiv 2610.00576) support, implemented from the published config, weights and the documented sampler behaviour

// gestalt-l1: one Gestalt forward over a token sequence, logits dumped as raw float32
//
// usage: llama-gestalt-l1 -m model.gguf -i input.txt -o logits.f32 [-r row0 row1] [-v voc0 voc1] [-t threads] [--no-fa] [-ngl N]
//
// input.txt: one token per line, "id h w" (the 2D positions of the token). The batch carries h,
// the model derives w; the tool checks nothing about w itself (run with LLAMA_GRAPH_INPUT_DEBUG=1 to print it).
// output: rows [row0, row1) x vocab [voc0, voc1) as float32, row-major.

#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static void usage(const char * argv0) {
    fprintf(stderr, "usage: %s -m model.gguf -i input.txt -o logits.f32 [-r row0 row1] [-v voc0 voc1] [-t threads] [--no-fa] [-ngl N]\n", argv0);
}

int main(int argc, char ** argv) {
    std::string model_path, in_path, out_path;
    int64_t row0 = 0, row1 = -1, voc0 = 0, voc1 = -1;
    int n_threads = 4;
    int ngl = 0;
    bool fa = true;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-m" && i + 1 < argc) { model_path = argv[++i]; }
        else if (a == "-i" && i + 1 < argc) { in_path = argv[++i]; }
        else if (a == "-o" && i + 1 < argc) { out_path = argv[++i]; }
        else if (a == "-r" && i + 2 < argc) { row0 = atoll(argv[++i]); row1 = atoll(argv[++i]); }
        else if (a == "-v" && i + 2 < argc) { voc0 = atoll(argv[++i]); voc1 = atoll(argv[++i]); }
        else if (a == "-t" && i + 1 < argc) { n_threads = atoi(argv[++i]); }
        else if ((a == "-ngl" || a == "--n-gpu-layers") && i + 1 < argc) { ngl = atoi(argv[++i]); }
        else if (a == "--no-fa") { fa = false; }
        else { usage(argv[0]); return 1; }
    }
    if (model_path.empty() || in_path.empty() || out_path.empty()) {
        usage(argv[0]);
        return 1;
    }

    std::vector<llama_token> ids;
    std::vector<llama_pos>   hs, ws;
    {
        std::ifstream f(in_path);
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') {
                continue;
            }
            std::istringstream ss(line);
            long long id, h, w;
            if (!(ss >> id >> h >> w)) {
                fprintf(stderr, "bad line: %s\n", line.c_str());
                return 1;
            }
            ids.push_back((llama_token) id);
            hs.push_back((llama_pos) h);
            ws.push_back((llama_pos) w);
        }
    }
    const int64_t n = (int64_t) ids.size();
    if (n == 0) {
        fprintf(stderr, "empty input\n");
        return 1;
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", model_path.c_str());
        return 1;
    }
    const int64_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    if (row1 < 0) { row1 = n; }
    if (voc1 < 0) { voc1 = n_vocab; }
    if (row0 < 0 || row1 > n || row0 >= row1 || voc0 < 0 || voc1 > n_vocab || voc0 >= voc1) {
        fprintf(stderr, "bad ranges: rows [%lld, %lld) of %lld, vocab [%lld, %lld) of %lld\n",
            (long long) row0, (long long) row1, (long long) n, (long long) voc0, (long long) voc1, (long long) n_vocab);
        return 1;
    }

    // the whole sequence in one ubatch (the image rule and the positions need all of it)
    const uint32_t n_ctx = (uint32_t) ((n + 255) / 256 * 256);
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = n_ctx;
    cparams.n_batch         = n_ctx;
    cparams.n_ubatch        = n_ctx;
    cparams.n_seq_max       = 1;
    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_DISABLED;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "failed to create the context\n");
        return 1;
    }
    llama_set_causal_attn(ctx, false);

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, ids[i]);
        if (idx < 0) {
            fprintf(stderr, "batch add failed at %lld (%d)\n", (long long) i, idx);
            return 1;
        }
        llama_batch_ext_set_pos(batch, idx, &hs[i]);
        llama_batch_ext_set_output_logits(batch, idx, true);
    }

    const int ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    if (ret != 0) {
        fprintf(stderr, "llama_process failed: %d\n", ret);
        return 1;
    }

    FILE * fo = fopen(out_path.c_str(), "wb");
    if (!fo) {
        fprintf(stderr, "cannot write %s\n", out_path.c_str());
        return 1;
    }
    for (int64_t r = row0; r < row1; ++r) {
        const float * lg = llama_get_logits_ith(ctx, (int32_t) r);
        if (!lg) {
            fprintf(stderr, "no logits for row %lld\n", (long long) r);
            return 1;
        }
        fwrite(lg + voc0, sizeof(float), (size_t) (voc1 - voc0), fo);
    }
    fclose(fo);

    fprintf(stderr, "gestalt-l1: %lld tokens, wrote rows [%lld, %lld) x vocab [%lld, %lld) to %s\n",
        (long long) n, (long long) row0, (long long) row1, (long long) voc0, (long long) voc1, out_path.c_str());

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
