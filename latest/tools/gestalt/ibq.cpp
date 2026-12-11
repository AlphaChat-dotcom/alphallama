// Port of the TencentARC/SEED-Voken @c1544efff959 IBQ decoder, Apache-2.0 (see LICENSE-SEED-Voken).
// IBQ-16384 image decoder on ggml (see ibq.h). The graph follows SEED-Voken's Decoder (model.py) op for op:
// embedding -> post_quant_conv (1x1) -> conv_in (3x3) -> mid (ResnetBlock, AttnBlock, ResnetBlock) -> up levels 4..0
// (num_res_blocks + 1 ResnetBlocks each, an AttnBlock after each block at the attention level, then nearest x2 + 3x3
// conv except at level 0) -> GroupNorm(32, eps 1e-6) -> SiLU -> conv_out (3x3).
// Activations are [W, H, C, 1] (ne0 = x fastest), so their memory order is the reference's CHW.
#include "ibq.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>

struct ibq_ctx {
    ggml_backend_t        backend = nullptr;
    ggml_context *        ctx_w   = nullptr;   // weight tensors (metadata), data in buf_w
    ggml_backend_buffer_t buf_w   = nullptr;
    std::map<std::string, ggml_tensor *> w;
    int   ch = 128, num_res_blocks = 4, z_channels = 256, out_ch = 3, attn_level = 4, groups = 32;
    float eps = 1e-6f;
    std::vector<int> ch_mult;
    size_t last_compute_bytes = 0;   // graph (activation) buffer of the last decode
};

static ggml_tensor * W(ibq_ctx * c, const std::string & n) {
    auto it = c->w.find(n);
    if (it == c->w.end()) {
        fprintf(stderr, "ibq: missing tensor %s\n", n.c_str());
        return nullptr;
    }
    return it->second;
}

ibq_ctx * ibq_init(const ibq_params & p) {
    auto * c = new ibq_ctx();
    ggml_context * meta = nullptr;
    gguf_init_params gp = { /*no_alloc*/ true, &meta };
    gguf_context * g = gguf_init_from_file(p.model_path.c_str(), gp);
    if (!g) {
        fprintf(stderr, "ibq: cannot read %s\n", p.model_path.c_str());
        delete c;
        return nullptr;
    }
    auto u32 = [&](const char * k, int & dst) { int64_t i = gguf_find_key(g, k); if (i >= 0) dst = (int) gguf_get_val_u32(g, i); };
    u32("ibq.ch", c->ch); u32("ibq.num_res_blocks", c->num_res_blocks); u32("ibq.z_channels", c->z_channels);
    u32("ibq.out_ch", c->out_ch); u32("ibq.attn_level", c->attn_level); u32("ibq.norm_groups", c->groups);
    {
        int64_t i = gguf_find_key(g, "ibq.norm_eps");
        if (i >= 0) c->eps = gguf_get_val_f32(g, i);
        i = gguf_find_key(g, "ibq.ch_mult");
        if (i >= 0) {
            const int n = (int) gguf_get_arr_n(g, i);
            const int32_t * d = (const int32_t *) gguf_get_arr_data(g, i);
            c->ch_mult.assign(d, d + n);
        }
    }
    if (c->ch_mult.empty()) c->ch_mult = { 1, 1, 2, 2, 4 };

    if (p.n_gpu > 0) {
        if (ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
            c->backend = ggml_backend_dev_init(dev, nullptr);
        }
        if (!c->backend) fprintf(stderr, "ibq: no GPU backend in this build; using the CPU\n");
    }
    if (!c->backend) {
        c->backend = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(c->backend, p.n_threads);
    }
    c->ctx_w = meta;
    c->buf_w = ggml_backend_alloc_ctx_tensors(meta, c->backend);
    // tensor data from the file
    FILE * f = fopen(p.model_path.c_str(), "rb");
    const size_t data_off = gguf_get_data_offset(g);
    std::vector<uint8_t> tmp;
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const char * name = gguf_get_tensor_name(g, i);
        ggml_tensor * t = ggml_get_tensor(meta, name);
        const size_t n = ggml_nbytes(t);
        tmp.resize(n);
        fseek(f, (long) (data_off + gguf_get_tensor_offset(g, i)), SEEK_SET);
        if (fread(tmp.data(), 1, n, f) != n) {
            fprintf(stderr, "ibq: short read for %s\n", name);
            fclose(f); gguf_free(g); ibq_free(c);
            return nullptr;
        }
        ggml_backend_tensor_set(t, tmp.data(), 0, n);
        c->w[name] = t;
    }
    fclose(f);
    gguf_free(g);
    fprintf(stderr, "ibq: %zu tensors on %s, ch %d, ch_mult [%d..], attn level %d\n", c->w.size(),
            ggml_backend_name(c->backend), c->ch, c->ch_mult.back(), c->attn_level);
    return c;
}

size_t ibq_weight_bytes(const ibq_ctx * c) { return c && c->buf_w ? ggml_backend_buffer_get_size(c->buf_w) : 0; }

size_t ibq_last_compute_bytes(const ibq_ctx * c) { return c ? c->last_compute_bytes : 0; }

const char * ibq_backend_name(const ibq_ctx * c) { return c && c->backend ? ggml_backend_name(c->backend) : "none"; }

// ---- PNG: zlib stream of stored deflate blocks (no compression library needed) ----------------------------------------
static uint32_t png_crc(const uint8_t * d, size_t n, uint32_t crc = 0xffffffffu) {
    static uint32_t tab[256];
    static bool     init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xedb88320u ^ (c >> 1) : c >> 1;
            tab[i] = c;
        }
        init = true;
    }
    for (size_t i = 0; i < n; ++i) crc = tab[(crc ^ d[i]) & 0xff] ^ (crc >> 8);
    return crc;
}

std::vector<uint8_t> ibq_png_encode(const uint8_t * rgb8, int width, int height) {
    auto be32 = [](std::vector<uint8_t> & v, uint32_t x) {
        v.push_back((uint8_t) (x >> 24)); v.push_back((uint8_t) (x >> 16)); v.push_back((uint8_t) (x >> 8)); v.push_back((uint8_t) x);
    };
    // raw scanlines, filter byte 0 each
    const size_t stride = (size_t) width * 3;
    std::vector<uint8_t> raw;
    raw.reserve((stride + 1) * height);
    for (int y = 0; y < height; ++y) {
        raw.push_back(0);
        raw.insert(raw.end(), rgb8 + y * stride, rgb8 + (y + 1) * stride);
    }
    // zlib: header 0x78 0x01, stored blocks of <= 65535 bytes, Adler-32
    std::vector<uint8_t> z = { 0x78, 0x01 };
    for (size_t off = 0; off < raw.size() || off == 0; ) {
        const size_t   n    = std::min<size_t>(65535, raw.size() - off);
        const uint16_t len  = (uint16_t) n, nlen = (uint16_t) ~len;
        z.push_back(off + n >= raw.size() ? 1 : 0);
        z.push_back((uint8_t) len); z.push_back((uint8_t) (len >> 8)); z.push_back((uint8_t) nlen); z.push_back((uint8_t) (nlen >> 8));
        z.insert(z.end(), raw.begin() + off, raw.begin() + off + n);
        off += n;
        if (n == 0) break;
    }
    uint32_t a = 1, b = 0;
    for (uint8_t v : raw) { a = (a + v) % 65521; b = (b + a) % 65521; }
    be32(z, (b << 16) | a);

    std::vector<uint8_t> png = { 0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n' };
    auto chunk = [&](const char * type, const std::vector<uint8_t> & data) {
        be32(png, (uint32_t) data.size());
        const size_t start = png.size();
        png.insert(png.end(), type, type + 4);
        png.insert(png.end(), data.begin(), data.end());
        be32(png, png_crc(png.data() + start, png.size() - start) ^ 0xffffffffu);
    };
    std::vector<uint8_t> ihdr;
    be32(ihdr, (uint32_t) width); be32(ihdr, (uint32_t) height);
    ihdr.insert(ihdr.end(), { 8, 2, 0, 0, 0 });   // 8-bit, RGB, deflate, adaptive filtering, no interlace
    chunk("IHDR", ihdr);
    chunk("IDAT", z);
    chunk("IEND", {});
    return png;
}

void ibq_free(ibq_ctx * c) {
    if (!c) return;
    if (c->buf_w) ggml_backend_buffer_free(c->buf_w);
    if (c->ctx_w) ggml_free(c->ctx_w);
    if (c->backend) ggml_backend_free(c->backend);
    delete c;
}

// ---- graph pieces -------------------------------------------------------------------------------------------------
namespace {
struct G {
    ibq_ctx *      c;
    ggml_context * ctx;
    ggml_tensor * bias4(ggml_tensor * b) { return ggml_reshape_4d(ctx, b, 1, 1, b->ne[0], 1); }
    // torch Conv2d (stride 1, padding k/2); kernel ne [kw, kh, Cin, Cout]. The direct conv keeps F32 activations:
    // ggml_conv_2d's im2col is F16 for any non-BF16 kernel (relL2 1.4e-4 at conv_in vs 7e-7 for torch, both vs f64).
    ggml_tensor * conv(ggml_tensor * x, const std::string & n) {
        ggml_tensor * k = W(c, n + ".weight");
        const int     p = (int) (k->ne[0] / 2);
        ggml_tensor * y = ggml_conv_2d_direct(ctx, k, x, 1, 1, p, p, 1, 1);
        return ggml_add(ctx, y, bias4(W(c, n + ".bias")));
    }
    // torch GroupNorm(32, C, eps, affine)
    ggml_tensor * norm(ggml_tensor * x, const std::string & n) {
        ggml_tensor * y = ggml_group_norm(ctx, x, c->groups, c->eps);
        y = ggml_mul(ctx, y, bias4(W(c, n + ".weight")));
        return ggml_add(ctx, y, bias4(W(c, n + ".bias")));
    }
    ggml_tensor * resnet(ggml_tensor * x, const std::string & n) {
        ggml_tensor * h = ggml_silu(ctx, norm(x, n + ".norm1"));
        h = conv(h, n + ".conv1");
        h = ggml_silu(ctx, norm(h, n + ".norm2"));
        h = conv(h, n + ".conv2");
        if (c->w.count(n + ".nin_shortcut.weight")) x = conv(x, n + ".nin_shortcut");
        return ggml_add(ctx, x, h);
    }
    // 1x1 conv as a matmul on [C, HW]: weight ne [1, 1, Cin, Cout] -> [Cin, Cout]
    ggml_tensor * lin(ggml_tensor * xt, const std::string & n) {
        ggml_tensor * k = W(c, n + ".weight");
        ggml_tensor * y = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, k, k->ne[2], k->ne[3]), xt);
        return ggml_add(ctx, y, W(c, n + ".bias"));
    }
    ggml_tensor * attn(ggml_tensor * x, const std::string & n) {
        const int64_t Wd = x->ne[0], Hd = x->ne[1], C = x->ne[2];
        ggml_tensor * hn = norm(x, n + ".norm");
        ggml_tensor * xt = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, hn, Wd * Hd, C)));   // [C, HW]
        ggml_tensor * q  = lin(xt, n + ".q");
        ggml_tensor * k  = lin(xt, n + ".k");
        ggml_tensor * v  = lin(xt, n + ".v");
        ggml_tensor * s  = ggml_mul_mat(ctx, k, q);                                                    // [HW_k, HW_q]
        s = ggml_soft_max_ext(ctx, s, nullptr, 1.0f / sqrtf((float) C), 0.0f);
        ggml_tensor * vt = ggml_cont(ctx, ggml_transpose(ctx, v));                                       // [HW, C]
        ggml_tensor * o  = ggml_mul_mat(ctx, vt, s);                                                     // [C, HW_q]
        o = lin(o, n + ".proj_out");
        o = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_transpose(ctx, o)), Wd, Hd, C, 1);                 // [W, H, C, 1]
        return ggml_add(ctx, x, o);
    }
};
}  // namespace

bool ibq_decode(ibq_ctx * c, const int32_t * codes, int h, int w, std::vector<uint8_t> & rgb8,
                std::vector<float> * out_f32, const std::vector<std::string> * taps,
                std::vector<std::vector<float>> * tap_out, std::vector<std::vector<int64_t>> * tap_shape) {
    const size_t n_nodes = 8192;
    ggml_init_params ip = { ggml_tensor_overhead() * n_nodes + ggml_graph_overhead_custom(n_nodes, false), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    G g{ c, ctx };
    std::map<std::string, ggml_tensor *> named;

    ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) h * w);
    ggml_set_input(ids);
    // embedding rows [Cz, HW] -> [W, H, Cz, 1] (index y * w + x is ne0-fastest x)
    ggml_tensor * z = ggml_get_rows(ctx, W(c, "embedding.weight"), ids);
    z = ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_transpose(ctx, z)), w, h, c->z_channels, 1);
    z = g.conv(z, "post_quant_conv");
    ggml_tensor * x = g.conv(z, "decoder.conv_in");
    named["conv_in"] = x;
    x = g.resnet(x, "decoder.mid.block_1");
    x = g.attn(x, "decoder.mid.attn_1");
    x = g.resnet(x, "decoder.mid.block_2");
    named["mid"] = x;
    const int nl = (int) c->ch_mult.size();
    for (int i = nl - 1; i >= 0; --i) {
        for (int j = 0; j <= c->num_res_blocks; ++j) {
            x = g.resnet(x, "decoder.up." + std::to_string(i) + ".block." + std::to_string(j));
            if (i == c->attn_level) x = g.attn(x, "decoder.up." + std::to_string(i) + ".attn." + std::to_string(j));
        }
        named["up" + std::to_string(i) + "_blocks"] = x;
        if (i != 0) {
            x = ggml_upscale(ctx, x, 2, GGML_SCALE_MODE_NEAREST);
            x = g.conv(x, "decoder.up." + std::to_string(i) + ".upsample.conv");
            named["up" + std::to_string(i) + "_upsample"] = x;
        }
    }
    x = ggml_silu(ctx, g.norm(x, "decoder.norm_out"));
    x = g.conv(x, "decoder.conv_out");
    ggml_set_output(x);
    std::vector<ggml_tensor *> tap_t;
    if (taps) {
        for (const auto & n : *taps) {
            auto it = named.find(n);
            if (it == named.end()) { fprintf(stderr, "ibq: unknown tap %s\n", n.c_str()); tap_t.push_back(nullptr); continue; }
            ggml_set_output(it->second);
            tap_t.push_back(it->second);
        }
    }

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, n_nodes, false);
    for (ggml_tensor * t : tap_t) if (t) ggml_build_forward_expand(gf, t);
    ggml_build_forward_expand(gf, x);

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(c->backend));
    if (!ggml_gallocr_alloc_graph(ga, gf)) {
        fprintf(stderr, "ibq: graph allocation failed\n");
        ggml_gallocr_free(ga); ggml_free(ctx);
        return false;
    }
    c->last_compute_bytes = ggml_gallocr_get_buffer_size(ga, 0);
    ggml_backend_tensor_set(ids, codes, 0, sizeof(int32_t) * (size_t) h * w);
    if (ggml_backend_graph_compute(c->backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "ibq: compute failed\n");
        ggml_gallocr_free(ga); ggml_free(ctx);
        return false;
    }
    const int64_t OW = x->ne[0], OH = x->ne[1], OC = x->ne[2];
    std::vector<float> out((size_t) (OW * OH * OC));
    ggml_backend_tensor_get(x, out.data(), 0, out.size() * sizeof(float));
    // the tokenizer repo's to_u8: clamp to [-1, 1], (x + 1) / 2, * 255 (float32), truncate; HWC
    rgb8.resize((size_t) (OW * OH * 3));
    for (int64_t yy = 0; yy < OH; ++yy)
        for (int64_t xx = 0; xx < OW; ++xx)
            for (int64_t cc = 0; cc < 3; ++cc) {
                float v = out[(size_t) ((cc * OH + yy) * OW + xx)];
                v = std::min(std::max(v, -1.0f), 1.0f);
                v = (v + 1.0f) / 2.0f;
                rgb8[(size_t) ((yy * OW + xx) * 3 + cc)] = (uint8_t) (255.0f * v);
            }
    if (out_f32) *out_f32 = std::move(out);
    if (taps && tap_out) {
        tap_out->clear();
        if (tap_shape) tap_shape->clear();
        for (ggml_tensor * t : tap_t) {
            std::vector<float> d;
            std::vector<int64_t> s;
            if (t) {
                d.resize((size_t) ggml_nelements(t));
                ggml_backend_tensor_get(t, d.data(), 0, d.size() * sizeof(float));
                s = { t->ne[2], t->ne[1], t->ne[0] };   // C, H, W
            }
            tap_out->push_back(std::move(d));
            if (tap_shape) tap_shape->push_back(std::move(s));
        }
    }
    ggml_gallocr_free(ga);
    ggml_free(ctx);
    return true;
}
