// Gestalt (GeWu-Lab, arXiv 2610.00576) support, implemented from the published config, weights and the documented sampler behaviour
//
// gestalt-cli: command line over gestalt-sampler (t2i and mmu)
//
// usage:
//   llama-gestalt-cli -m gestalt.gguf t2i -p "prompt" [--system S] [--lat-h 32] [--lat-w 32] [--steps 64]
//                     [--cfg 4.0] [--temp 1.0] [--seed 0] [--bf16-sampler] [--two-forwards] [--replay dir] -o out_prefix
//   llama-gestalt-cli -m gestalt.gguf mmu --codes codes.(npy|txt) --grid-h 32 --grid-w 32 -p "question"
//                     [--system S] [--gen 128] [--steps 64] [--block 64] -o out_prefix
//   common: [-t threads] [--no-fa] [-ngl N] [--ibq ibq.gguf]
// outputs:
//   t2i: <out>.codes.npy (int32 [lat_h*lat_w], raw codes 0..16383), <out>.codes.txt, <out>.trace.jsonl,
//        and <out>.png with --ibq (the ggml IBQ decoder, on the -ngl backend)
//   mmu: <out>.answer.txt (the ids on one line, then the text), <out>.trace.jsonl
// Only temperature 0 is comparable with another implementation (see gestalt-sampler.h).

#include "gestalt-ibq.h"
#include "gestalt-sampler.h"
#include "llama.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static void write_npy_i32(const std::string & path, const std::vector<int32_t> & v) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    std::string hdr = "{'descr': '<i4', 'fortran_order': False, 'shape': (" + std::to_string(v.size()) + ",), }";
    while ((10 + hdr.size() + 1) % 64 != 0) hdr += ' ';
    hdr += '\n';
    const uint16_t hl = (uint16_t) hdr.size();
    fwrite("\x93NUMPY\x01\x00", 1, 8, f);
    fwrite(&hl, 2, 1, f);
    fwrite(hdr.data(), 1, hdr.size(), f);
    fwrite(v.data(), 4, v.size(), f);
    fclose(f);
}

// raw codes: .npy (little-endian int32/int64, C order, any shape) or whitespace-separated text
static std::vector<int32_t> read_codes(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<int32_t> r;
    if (data.size() > 10 && data.compare(0, 6, "\x93NUMPY") == 0) {
        const int major = (uint8_t) data[6];
        size_t hl, off;
        if (major == 1) {
            hl = (uint8_t) data[8] | ((uint8_t) data[9] << 8);
            off = 10;
        } else {
            hl = (uint8_t) data[8] | ((uint8_t) data[9] << 8) | ((uint8_t) data[10] << 16) | ((size_t) (uint8_t) data[11] << 24);
            off = 12;
        }
        const std::string hdr = data.substr(off, hl);
        const char * p = data.data() + off + hl;
        const size_t nb = data.size() - off - hl;
        if (hdr.find("'fortran_order': True") != std::string::npos) throw std::runtime_error("fortran-order npy");
        if (hdr.find("'<i8'") != std::string::npos) {
            std::vector<int64_t> t(nb / 8);
            memcpy(t.data(), p, t.size() * 8);
            r.assign(t.begin(), t.end());
        } else if (hdr.find("'<i4'") != std::string::npos) {
            r.resize(nb / 4);
            memcpy(r.data(), p, r.size() * 4);
        } else {
            throw std::runtime_error("npy dtype must be <i4 or <i8: " + hdr);
        }
    } else {
        std::istringstream ss(data);
        long long v;
        while (ss >> v) r.push_back((int32_t) v);
    }
    return r;
}

static void usage(const char * a0) {
    fprintf(stderr,
        "usage: %s -m model.gguf t2i -p prompt [--system S] [--lat-h 32] [--lat-w 32] [--steps 64] [--cfg 4] [--temp 1]\n"
        "                 [--seed 0] [--bf16-sampler] [--two-forwards] [--replay dir] -o out\n"
        "       %s -m model.gguf mmu --codes f.npy --grid-h 32 --grid-w 32 -p question [--system S] [--gen 128] [--steps 64]\n"
        "                 [--block 64] -o out\n"
        "       common: [-t threads] [--no-fa] [-ngl N] [--ibq ibq.gguf (t2i: also write out.png)]\n", a0, a0);
}

int main(int argc, char ** argv) {
    std::string model_path, mode, out = "gestalt_out", codes_path, replay, ibq_gguf;
    int threads = 4;
    int ngl = 0;
    bool fa = true;
    gestalt_t2i_params tp;
    gestalt_mmu_params mp;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { usage(argv[0]); exit(1); } return argv[++i]; };
        if      (s == "-m") model_path = next();
        else if (s == "t2i" || s == "mmu") mode = s;
        else if (s == "-p") { tp.prompt = next(); mp.question = tp.prompt; }
        else if (s == "--system") { tp.system = next(); mp.system = tp.system; mp.use_default_system = false; }
        else if (s == "--lat-h" || s == "--grid-h") { tp.lat_h = mp.h = std::stoi(next()); }
        else if (s == "--lat-w" || s == "--grid-w") { tp.lat_w = mp.w = std::stoi(next()); }
        else if (s == "--steps") { tp.steps = mp.steps = std::stoi(next()); }
        else if (s == "--cfg") tp.cfg = std::stof(next());
        else if (s == "--temp") tp.temperature = std::stof(next());
        else if (s == "--seed") tp.seed = std::stoull(next());
        else if (s == "--gen") mp.gen_length = std::stoi(next());
        else if (s == "--block") mp.block_length = std::stoi(next());
        else if (s == "--codes") codes_path = next();
        else if (s == "-o") out = next();
        else if (s == "-t") threads = std::stoi(next());
        else if (s == "-ngl" || s == "--n-gpu-layers") ngl = std::stoi(next());
        else if (s == "--no-fa") fa = false;
        else if (s == "--bf16-sampler") tp.bf16_sampler = true;
        else if (s == "--two-forwards") tp.two_forwards = true;
        else if (s == "--replay") replay = next();
        else if (s == "--ibq") ibq_gguf = next();
        else { usage(argv[0]); return 1; }
    }
    if (model_path.empty() || mode.empty() || (mode == "mmu" && codes_path.empty())) { usage(argv[0]); return 1; }

    FILE * ft = fopen((out + ".trace.jsonl").c_str(), "w");
    if (!ft) { fprintf(stderr, "cannot write %s.trace.jsonl\n", out.c_str()); return 1; }
    // per-step wall clock for timing splits: <out>.steps_ms.txt, "step_line_index ms_since_start" per step trace line
    FILE * fs = fopen((out + ".steps_ms.txt").c_str(), "w");
    const auto t_start = std::chrono::steady_clock::now();
    auto trace = [ft, fs, t_start](const std::string & line) {
        if (fs && line.rfind("{\"step\"", 0) == 0) {
            static int n = 0;
            fprintf(fs, "%d %.3f\n", n++, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count());
            fflush(fs);
        }
        fputs(line.c_str(), ft);
        fputc('\n', ft);
        fflush(ft);
        if (line.rfind("{\"step\"", 0) == 0) {
            fprintf(stderr, "%.*s\n", (int) std::min<size_t>(line.size(), 72), line.c_str());
        }
    };
    tp.trace = trace;
    if (!replay.empty()) {
        // testing: replace the logits of each step with float32 rows from <dir>/lg<i>.f32, i counting the forwards
        // in order (t2i: conditional then guidance sequence per step)
        auto load = [replay](int i, std::vector<std::vector<float>> & rows) {
            if (rows.empty()) return;
            const std::string path = replay + "/lg" + std::to_string(i) + ".f32";
            FILE * f = fopen(path.c_str(), "rb");
            if (!f) throw std::runtime_error("replay: cannot read " + path);
            for (auto & r : rows) {
                if (fread(r.data(), sizeof(float), r.size(), f) != r.size()) throw std::runtime_error("replay: short " + path);
            }
            fclose(f);
        };
        tp.logits_hook = [load](int step, std::vector<std::vector<float>> & c, std::vector<std::vector<float>> & g) {
            load(g.empty() ? step : 2 * step, c);
            load(2 * step + 1, g);
        };
        mp.logits_hook = [load](int step, std::vector<std::vector<float>> & c, std::vector<std::vector<float>> &) {
            load(step, c);
        };
    }
    mp.trace = trace;

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) { fprintf(stderr, "failed to load the model\n"); return 1; }

    int ret = 1;
    try {
        if (mode == "mmu") {
            mp.image_codes = read_codes(codes_path);
        }
        const int64_t n_tok = mode == "t2i" ? gestalt_context_tokens_t2i(model, tp) : gestalt_context_tokens_mmu(model, mp);
        const uint32_t n_ctx = (uint32_t) ((n_tok + 255) / 256 * 256);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = cp.n_batch = cp.n_ubatch = n_ctx;
        cp.n_seq_max = 2;
        cp.n_threads = cp.n_threads_batch = threads;
        cp.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_AUTO : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("failed to create the context");

        gestalt_timings tm;
        if (mode == "t2i") {
            std::vector<int32_t> codes;
            if (gestalt_t2i(ctx, model, tp, codes, &tm)) {
                write_npy_i32(out + ".codes.npy", codes);
                FILE * fc = fopen((out + ".codes.txt").c_str(), "w");
                for (size_t i = 0; i < codes.size(); ++i) fprintf(fc, "%d%c", codes[i], (i + 1) % tp.lat_w == 0 ? '\n' : ' ');
                fclose(fc);
                fprintf(stderr, "t2i: %d steps, %.1f ms/step; wrote %s.codes.npy, .codes.txt, .trace.jsonl\n",
                    tm.steps, tm.ms_per_step, out.c_str());
                ret = 0;
                if (!ibq_gguf.empty()) {
                    std::string err, png;
                    if (!gestalt_ibq_init(ibq_gguf, ngl, threads, err)) throw std::runtime_error(err);
                    const auto t0 = std::chrono::steady_clock::now();
                    if (!decode_png(codes, tp.lat_h, tp.lat_w, png, err)) throw std::runtime_error(err);
                    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    FILE * fp = fopen((out + ".png").c_str(), "wb");
                    if (!fp) throw std::runtime_error("cannot write " + out + ".png");
                    fwrite(png.data(), 1, png.size(), fp);
                    fclose(fp);
                    fprintf(stderr, "t2i: ibq decode %.1f ms (activation buffer %.1f MiB); wrote %s.png\n", ms,
                        gestalt_ibq_last_compute_bytes() / 1048576.0, out.c_str());
                    gestalt_ibq_free();
                }
            }
        } else {
            std::vector<llama_token> ans;
            std::string text;
            if (gestalt_mmu(ctx, model, mp, ans, text, &tm)) {
                FILE * fa_ = fopen((out + ".answer.txt").c_str(), "w");
                for (size_t i = 0; i < ans.size(); ++i) fprintf(fa_, "%s%d", i ? " " : "", ans[i]);
                fprintf(fa_, "\n%s\n", text.c_str());
                fclose(fa_);
                printf("%s\n", text.c_str());
                fprintf(stderr, "mmu: %zu answer tokens, %d steps, %.1f ms/step; wrote %s.answer.txt, .trace.jsonl\n",
                    ans.size(), tm.steps, tm.ms_per_step, out.c_str());
                ret = 0;
            }
        }
        llama_free(ctx);
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        ret = 1;
    }
    fclose(ft);
    if (fs) fclose(fs);
    llama_model_free(model);
    llama_backend_free();
    return ret;
}
