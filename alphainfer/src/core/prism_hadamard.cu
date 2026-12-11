#include "core/prism_hadamard.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

// the fork's [ALPHA_TERN] entry points (third_party/patch_tern_cuda.py, ggml-cuda/tern.cu)
extern "C" void ggml_cuda_tern_make_aq2(const void * weight, size_t nbytes, void * codes, void * scales, void * stream);
extern "C" void ggml_cuda_tern_set_transform(const void * weight, size_t nbytes, const float * signs_dev, int width,
                                             int perm_hd, int perm_nk, int perm_rep);
extern "C" void ggml_cuda_tern_clear_transforms(void);
extern "C" void ggml_cuda_tern_inverse_rows(float * x, int width, int64_t rows, int64_t ld, const float * signs_dev, void * stream);

namespace ai::prism {

namespace {
std::map<int, float *>         g_signs;     // width -> device signs
std::map<const void *, Latent> g_latent;    // latent table data -> its inverse transform
// every registered folded weight's transform arguments, keyed by its first byte (for alias_transform)
struct XfArgs { const char * end; const float * signs; int width, hd, nk, rep; };
std::map<const char *, XfArgs> g_xfargs;
const Latent                   g_identity{ nullptr, 0 };

void check(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("prism: ") + what + ": " + cudaGetErrorString(e));
}
}  // namespace

int setup(const WeightSet & w, int gdn_v_heads, int gdn_k_heads) {
    if (!w.has_key("prism.hadamard.version")) return 0;
    const int64_t ver = w.get_int("prism.hadamard.version");
    const int64_t bs  = w.get_int("prism.hadamard.block_size");
    if (ver != 1) throw std::runtime_error("prism: prism.hadamard.version " + std::to_string(ver) + " (only 1 is supported)");
    if (bs != 1024) throw std::runtime_error("prism: block_size " + std::to_string(bs) + " (the kernels do 1024)");
    if (w.get_int("prism.hadamard.tied_output", 0)) throw std::runtime_error("prism: tied_output is not supported");

    ggml_cuda_tern_clear_transforms();
    g_latent.clear();
    g_xfargs.clear();
    // sign_mode explicit: sign_widths then sign_values back to back; identity: no table (sign_values absent)
    if (w.has_key("prism.hadamard.sign_widths")) {
        const std::vector<int64_t> widths = w.get_int_array("prism.hadamard.sign_widths");
        const std::vector<int64_t> values = w.get_int_array("prism.hadamard.sign_values");
        size_t off = 0;
        for (int64_t wd : widths) {
            if (wd <= 0 || wd % bs != 0 || off + (size_t) wd > values.size() || g_signs.count((int) wd))
                throw std::runtime_error("prism: bad sign width " + std::to_string(wd));
            std::vector<float> h((size_t) wd);
            for (int64_t i = 0; i < wd; ++i) {
                const int64_t v = values[off + (size_t) i];
                if (v != 1 && v != -1) throw std::runtime_error("prism: sign values must be +/-1");
                h[(size_t) i] = (float) v;
            }
            float * d = nullptr;
            check(cudaMalloc(&d, h.size() * sizeof(float)), "sign alloc");
            check(cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice), "sign upload");
            g_signs[(int) wd] = d;
            off += (size_t) wd;
        }
        if (off != values.size()) throw std::runtime_error("prism: sign_values length mismatch");
    }
    const bool explicit_signs = !g_signs.empty();
    const bool v_grouped      = w.has_key("prism.hadamard.gdn_v_grouped") && w.get_int("prism.hadamard.gdn_v_grouped") != 0;
    auto signs_for = [&](int width) -> const float * {
        if (!explicit_signs) return nullptr;
        auto it = g_signs.find(width);
        if (it == g_signs.end()) throw std::runtime_error("prism: no sign vector for width " + std::to_string(width));
        return it->second;
    };

    int n = 0, missing = 0;
    std::vector<const Tensor *> aq2_list;   // [ALPHA_TERN_AQ2] PTQ1_0 weights that get a 2-bit copy
    for (const std::string & name : w.get_str_array("prism.hadamard.weight_names")) {
        const Tensor * t = w.find(name);
        if (!t) { ++missing; continue; }                      // e.g. a trunk-only file listing the NextN head
        const int width = (int) t->ne[0];
        if (width % bs != 0) throw std::runtime_error("prism: " + name + " width not a multiple of the block");
        if (t->type != PTQ1_0 && t->type != PQ2_0)
            throw std::runtime_error("prism: folded weight " + name + " is " + dtype_name(t->type) +
                                     " (only PTQ1_0 / PQ2_0 apply the transform)");
        int hd = 0, nk = 0, rep = 0;
        if (v_grouped && name.find(".ssm_out.") != std::string::npos) {
            if (gdn_k_heads <= 0 || gdn_v_heads % gdn_k_heads != 0 || width % gdn_v_heads != 0)
                throw std::runtime_error("prism: bad GDN head geometry for " + name);
            hd = width / gdn_v_heads; nk = gdn_k_heads; rep = gdn_v_heads / gdn_k_heads;
        }
        ggml_cuda_tern_set_transform(t->data, t->nbytes(), signs_for(width), width, hd, nk, rep);
        g_xfargs[(const char *) t->data] = XfArgs{ (const char *) t->data + t->nbytes(), signs_for(width), width, hd, nk, rep };
        if (t->type == PTQ1_0) aq2_list.push_back(t);
        ++n;
    }
    {
        // [ALPHA_TERN_AQ2] a lossless 2-bit copy of every folded PTQ1_0 weight for the 2..8-column verify, kept beside the
        // PTQ1_0 copy (1-column decode stays on it). ALPHA_TERN_AQ2=0 = off; 1 (default) = on when it fits with
        // ALPHA_TERN_AQ2_RESERVE_MB (default 6144) left for KV, workspace and a drafter.
        const char * e = getenv("ALPHA_TERN_AQ2");
        const int mode = e ? atoi(e) : 1;
        size_t need = 0;
        for (const Tensor * t : aq2_list) need += t->nbytes() / 28 * 34;
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        const char * r = getenv("ALPHA_TERN_AQ2_RESERVE_MB");
        const size_t reserve = (size_t) (r ? atoll(r) : 6144) << 20;
        const bool fits = fr > need + reserve;
        fprintf(stderr, "[aq2] two copies fit? %s: %zu weights, 2-bit copy %.2f GiB, free %.2f GiB, reserve %.2f GiB -> %s\n",
                fits ? "yes" : "no", aq2_list.size(), need / 1073741824.0, fr / 1073741824.0, reserve / 1073741824.0,
                mode == 0 ? "off (ALPHA_TERN_AQ2=0)" : fits ? "ON" : "off (does not fit)");
        if (mode != 0 && fits) {
            // one copy per contiguous run of weights, so fused spans of adjacent weights map into a single copy
            std::vector<const Tensor *> v = aq2_list;
            std::sort(v.begin(), v.end(), [](const Tensor * x, const Tensor * y) { return x->data < y->data; });
            int runs = 0;
            for (size_t i = 0; i < v.size();) {
                const char * start = (const char *) v[i]->data;
                const char * end = start + v[i]->nbytes();
                size_t j = i + 1;
                while (j < v.size() && (const char *) v[j]->data == end) end += v[j++]->nbytes();
                const size_t bytes = (size_t) (end - start), nb = bytes / 28;
                void * codes = nullptr;
                void * scales = nullptr;
                check(cudaMalloc(&codes, nb * 32), "aq2 codes alloc");
                check(cudaMalloc(&scales, nb * 2), "aq2 scales alloc");
                ggml_cuda_tern_make_aq2(start, bytes, codes, scales, nullptr);
                ++runs;
                i = j;
            }
            fprintf(stderr, "[aq2] %d contiguous runs\n", runs);
            check(cudaDeviceSynchronize(), "aq2 repack");
        }
    }
    for (const std::string & name : w.get_str_array("prism.hadamard.inverse_weight_names")) {
        const Tensor * t = w.find(name);
        if (!t) { ++missing; continue; }
        const int width = (int) t->ne[0];
        g_latent[t->data] = Latent{ signs_for(width), width };
    }
    fprintf(stderr, "[prism] %d folded weight(s), %zu latent table(s), %zu sign vector(s)%s%s\n", n, g_latent.size(),
            g_signs.size(), v_grouped ? ", GDN value heads regrouped" : "",
            missing ? (", " + std::to_string(missing) + " listed tensor(s) not in this file").c_str() : "");
    (void) g_identity;
    return n;
}

const Latent * latent(const void * table_data) {
    auto it = g_latent.find(table_data);
    return it == g_latent.end() ? nullptr : &it->second;
}

void inverse_rows(float * x, int width, long long rows, long long ld, const float * signs, void * stream) {
    ggml_cuda_tern_inverse_rows(x, width, rows, ld, signs, stream);
}

bool alias_transform(const void * src, const void * dst, size_t nbytes) {
    auto it = g_xfargs.upper_bound((const char *) src);
    if (it == g_xfargs.begin()) return false;
    --it;
    if ((const char *) src >= it->second.end) return false;
    const XfArgs & a = it->second;
    ggml_cuda_tern_set_transform(dst, nbytes, a.signs, a.width, a.hd, a.nk, a.rep);
    return true;
}

}  // namespace ai::prism
