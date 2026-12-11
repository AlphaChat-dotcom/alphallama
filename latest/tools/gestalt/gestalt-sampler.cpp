// Gestalt (GeWu-Lab, arXiv 2610.00576) support, implemented from the published config, weights and the documented sampler behaviour

#include "gestalt-sampler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>

// token ids (model card / shared spec)
static const llama_token BOS = 126080, EOS = 126081, MASK = 126336;
static const llama_token SYS_S = 126332, SYS_E = 126333, USER_S = 126334, USER_E = 126335;
static const llama_token BOA = 126354, EOA = 126355, IMG_S = 126349, IMG_E = 126350;
static const llama_token VIS0 = 126356, VIS1 = 142740, INTER0 = 142750, INTER1 = 142782;
static const int CODEBOOK = 16384;

const char * GESTALT_DEFAULT_MMU_SYSTEM_PROMPT =
    "You are a multimodal expert model, which is capable of fully utilizing multimodal information from both text "
    "and images and achieving efficient interaction between them to accomplish tasks.";

// ---------------------------------------------------------------------------------------------------------------
// small helpers

// bf16 rounding (round to nearest even), for bf16_sampler
static float bf16r(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7fffffff) > 0x7f800000) {
        return f; // nan
    }
    u = (u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000u;
    memcpy(&f, &u, 4);
    return f;
}

static void emit(const gestalt_trace_cb & cb, const char * fmt, ...) {
    if (!cb) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    const int n = vsnprintf(nullptr, 0, fmt, ap);
    va_end(ap);
    std::string s(n > 0 ? n : 0, '\0');
    vsnprintf(s.data(), s.size() + 1, fmt, ap2);
    va_end(ap2);
    cb(s);
}

static std::string json_ids(const std::vector<int64_t> & v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s + "]";
}

static std::string json_f(const std::vector<double> & v) {
    std::string s = "[";
    char buf[64];
    for (size_t i = 0; i < v.size(); ++i) {
        snprintf(buf, sizeof(buf), "%s%.17g", i ? "," : "", v[i]);
        s += buf;
    }
    return s + "]";
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & s) {
    if (s.empty()) return {};
    const int n = -llama_tokenize(vocab, s.c_str(), (int32_t) s.size(), nullptr, 0, false, false);
    std::vector<llama_token> r(n);
    if (llama_tokenize(vocab, s.c_str(), (int32_t) s.size(), r.data(), n, false, false) < 0) {
        throw std::runtime_error("tokenize failed");
    }
    return r;
}

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// ---------------------------------------------------------------------------------------------------------------
// prompt layouts (shared spec, "Templates"); text spans are wrapped in BOS/EOS only when non-empty

static void append(std::vector<llama_token> & a, const std::vector<llama_token> & b) {
    a.insert(a.end(), b.begin(), b.end());
}

static void append_span(std::vector<llama_token> & a, const std::vector<llama_token> & t) {
    if (t.empty()) return;
    a.push_back(BOS);
    append(a, t);
    a.push_back(EOS);
}

static void append_interplay(std::vector<llama_token> & a) {
    for (llama_token t = INTER0; t < INTER1; ++t) a.push_back(t);
}

// t2i: system block, user block with the prompt span, the interplay tokens
static std::vector<llama_token> t2i_condition(const std::vector<llama_token> & sys, const std::vector<llama_token> & user) {
    std::vector<llama_token> r = { SYS_S };
    append(r, sys);
    append(r, { SYS_E, USER_S });
    append_span(r, user);
    r.push_back(USER_E);
    append_interplay(r);
    return r;
}

// mmu: system block, then a user block holding the image, the interplay tokens and the question span
static std::vector<llama_token> mmu_condition(const std::vector<llama_token> & sys, const std::vector<llama_token> & img,
                                              const std::vector<llama_token> & q) {
    std::vector<llama_token> r = { SYS_S };
    append(r, sys);
    append(r, { SYS_E, USER_S, IMG_S });
    append(r, img);
    r.push_back(IMG_E);
    append_interplay(r);
    append_span(r, q);
    r.push_back(USER_E);
    return r;
}

// ---------------------------------------------------------------------------------------------------------------
// 2D positions of one sequence (shared spec: text tokens count up one by one with h = w; the grid cells of an
// image get (base + row, base + col), base being the position right after the image-start token; the image-end
// token then sits at base + grid height). Grid cells are visual codes or MASK strictly inside an image; any
// other token inside an image is counted as text. h is the batch position, w is derived again in the graph.

static void positions_2d(const std::vector<llama_token> & ids, const std::vector<std::pair<int, int>> & grids,
                         std::vector<llama_pos> & h, std::vector<llama_pos> & w) {
    const size_t n = ids.size();
    h.assign(n, 0);
    w.assign(n, 0);

    // validate the delimiters and count the grid cells of each image first
    std::vector<int64_t> cells;
    {
        bool open = false;
        for (size_t i = 0; i < n; ++i) {
            if (ids[i] == IMG_S) {
                if (open) throw std::runtime_error("nested image start");
                open = true;
                cells.push_back(0);
            } else if (ids[i] == IMG_E) {
                if (!open) throw std::runtime_error("image end without start");
                open = false;
            } else if (open && ((ids[i] >= VIS0 && ids[i] < VIS1) || ids[i] == MASK)) {
                cells.back()++;
            }
        }
        if (open) throw std::runtime_error("unterminated image");
    }

    llama_pos next  = 0;   // next text position
    int       img   = -1;  // index of the open image, -1 outside
    int       n_img = 0;
    int64_t   gw = 0, gh = 0, cell = 0;
    llama_pos base = 0;
    for (size_t i = 0; i < n; ++i) {
        const llama_token t = ids[i];
        if (img >= 0 && t != IMG_E && ((t >= VIS0 && t < VIS1) || t == MASK)) {
            h[i] = base + (llama_pos) (cell / gw);
            w[i] = base + (llama_pos) (cell % gw);
            cell++;
            continue;
        }
        if (t == IMG_E && img >= 0) {
            next = base + (llama_pos) gh;
            img  = -1;
        }
        h[i] = w[i] = next++;
        if (t == IMG_S) {
            img = n_img++;
            const int64_t nc = cells[img];
            if (nc == 0) throw std::runtime_error("image without grid cells");
            if ((size_t) img < grids.size()) {
                gh = grids[img].first;
                gw = grids[img].second;
            } else if (!grids.empty()) {
                throw std::runtime_error("missing image grid");
            } else {
                gh = gw = (int64_t) std::llround(std::sqrt((double) nc));
            }
            if (gh <= 0 || gw <= 0 || gh * gw != nc) throw std::runtime_error("image grid does not match its cells");
            base = next;
            cell = 0;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// one decode over 1 or 2 sequences, logits of the requested rows (vocab slice [v0, v1))

struct seq_req {
    std::vector<llama_token> ids;
    std::vector<llama_pos>   h;
    std::vector<int>         rows;
    std::vector<std::vector<float>> logits; // one vector per requested row
};

static void forward(llama_context * ctx, llama_batch_ext * batch, const std::vector<seq_req *> & seqs, int v0, int v1) {
    size_t total = 0;
    for (auto * q : seqs) total += q->ids.size();
    if (total > llama_n_ubatch(ctx) || total > llama_n_batch(ctx)) {
        throw std::runtime_error("the context's n_batch/n_ubatch (" + std::to_string(llama_n_ubatch(ctx)) +
                                 ") is smaller than one step (" + std::to_string(total) + " tokens)");
    }
    llama_batch_ext_clear(batch);
    std::vector<std::vector<int32_t>> bidx(seqs.size());
    for (size_t s = 0; s < seqs.size(); ++s) {
        auto & q = *seqs[s];
        std::vector<uint8_t> want(q.ids.size(), 0);
        for (int r : q.rows) want[r] = 1;
        bidx[s].assign(q.ids.size(), -1);
        for (size_t i = 0; i < q.ids.size(); ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, (llama_seq_id) s, q.ids[i]);
            if (idx < 0) throw std::runtime_error("batch add failed");
            llama_batch_ext_set_pos(batch, idx, &q.h[i]);
            llama_batch_ext_set_output_logits(batch, idx, want[i] != 0);
            bidx[s][i] = idx;
        }
    }
    const int ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    if (ret != 0) throw std::runtime_error("llama_process failed: " + std::to_string(ret));
    for (size_t s = 0; s < seqs.size(); ++s) {
        auto & q = *seqs[s];
        q.logits.assign(q.rows.size(), {});
        for (size_t k = 0; k < q.rows.size(); ++k) {
            const float * lg = llama_get_logits_ith(ctx, bidx[s][q.rows[k]]);
            if (!lg) throw std::runtime_error("missing logits");
            q.logits[k].assign(lg + v0, lg + v1);
        }
    }
}

struct batch_guard {
    llama_batch_ext * b;
    explicit batch_guard(llama_context * ctx) : b(llama_batch_ext_init(ctx)) {}
    ~batch_guard() { llama_batch_ext_free(b); }
};

// ---------------------------------------------------------------------------------------------------------------

int64_t gestalt_context_tokens_t2i(const llama_model * model, const gestalt_t2i_params & p) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int64_t n_fix = (int64_t) tokenize(vocab, p.system).size() + 48; // framing, interplay, answer/image delimiters
    const int64_t n_cond = n_fix + (int64_t) tokenize(vocab, p.prompt).size() + 2 + (int64_t) p.lat_h * p.lat_w;
    const int64_t n_unc  = n_fix + (int64_t) p.lat_h * p.lat_w;
    return p.cfg > 0 && !p.two_forwards ? n_cond + n_unc : n_cond;
}

int64_t gestalt_context_tokens_mmu(const llama_model * model, const gestalt_mmu_params & p) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const std::string sys = p.use_default_system && p.system.empty() ? GESTALT_DEFAULT_MMU_SYSTEM_PROMPT : p.system;
    return (int64_t) tokenize(vocab, sys).size() + (int64_t) tokenize(vocab, p.question).size() + 2 +
           (int64_t) p.h * p.w + p.gen_length + 48;
}

// ---------------------------------------------------------------------------------------------------------------
// t2i
//
// Per step, over the cells still masked: guided logits (1 + cfg) * cond - cfg * uncond on the codebook slice,
// where the unconditional sequence has an empty user block and the current canvas; a sample per cell (argmax at
// temperature 0, Gumbel-max otherwise); every sample is written; then the `keep_n` cells with the lowest
// log p(sample) + temperature * gumbel are masked again. keep_n = floor(N * cos(pi/2 * (step+1)/steps)), at
// least 1, and 0 on the last step (N = canvas size). Committed cells never change.

static void t2i_impl(llama_context * ctx, const llama_vocab * vocab, const gestalt_t2i_params & a,
                     std::vector<int32_t> & codes_out, int & n_steps) {
    const int   T    = a.steps;
    const float temp = a.temperature;
    const int   N    = a.lat_h * a.lat_w;
    if (a.lat_h <= 0 || a.lat_w <= 0 || T <= 0 || temp < 0 || a.cfg < 0) throw std::runtime_error("bad t2i parameters");

    const auto sys  = tokenize(vocab, a.system);
    const auto user = tokenize(vocab, a.prompt);

    std::vector<llama_token> header = t2i_condition(sys, user);
    append(header, { BOA, IMG_S });
    const std::vector<llama_token> tail = { IMG_E, EOA };
    std::vector<llama_token> x = header;
    x.insert(x.end(), N, MASK);
    append(x, tail);
    const int img0 = (int) header.size();

    std::vector<llama_token> uheader = t2i_condition(sys, {});
    append(uheader, { BOA, IMG_S });
    const int uimg0 = (int) uheader.size();

    const std::vector<std::pair<int, int>> grid = { { a.lat_h, a.lat_w } };
    std::vector<llama_pos> hc, wc, hu, wu;
    positions_2d(x, grid, hc, wc);

    std::mt19937_64 rng(a.seed);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    auto gumbel = [&]() { return -std::log(-std::log(std::max(U(rng), 1e-20)) + 1e-20); };

    emit(a.trace, "{\"mode\":\"t2i\",\"n_cond\":%zu,\"img_start\":%d,\"lat_h\":%d,\"lat_w\":%d,\"steps\":%d,\"cfg\":%g,"
                  "\"temp\":%g,\"seed\":%llu,\"bf16_sampler\":%d,\"cond_ids\":%s}",
        x.size(), img0, a.lat_h, a.lat_w, T, a.cfg, temp, (unsigned long long) a.seed, (int) a.bf16_sampler,
        json_ids(std::vector<int64_t>(x.begin(), x.end())).c_str());

    batch_guard bg(ctx);
    n_steps = 0;

    for (int step = 0; step < T; ++step) {
        std::vector<int> masked; // canvas indices, ascending
        for (int i = 0; i < N; ++i) if (x[img0 + i] == MASK) masked.push_back(i);
        if (masked.empty()) break;

        // evaluated in f32
        int64_t keep_n = 0;
        if (step < T - 1) {
            const float t    = (float) ((double) (step + 1) / (double) T);
            const float frac = cosf((float) (0.5 * M_PI) * t);
            keep_n = std::max<int64_t>(1, (int64_t) std::floor((float) N * frac));
        }

        seq_req cond, unc;
        cond.ids = x;
        cond.h   = hc;
        for (int i : masked) cond.rows.push_back(img0 + i);
        std::vector<seq_req *> reqs = { &cond };
        if (a.cfg > 0) {
            unc.ids = uheader;
            unc.ids.insert(unc.ids.end(), x.begin() + img0, x.begin() + img0 + N);
            append(unc.ids, tail);
            positions_2d(unc.ids, grid, hu, wu);
            unc.h = hu;
            for (int i : masked) unc.rows.push_back(uimg0 + i);
            reqs.push_back(&unc);
        }
        if (a.two_forwards && reqs.size() == 2) {
            forward(ctx, bg.b, { &cond }, VIS0, VIS0 + CODEBOOK);
            forward(ctx, bg.b, { &unc },  VIS0, VIS0 + CODEBOOK);
        } else {
            forward(ctx, bg.b, reqs, VIS0, VIS0 + CODEBOOK);
        }
        if (a.logits_hook) {
            a.logits_hook(step, cond.logits, unc.logits);
        }

        const size_t M = masked.size();
        std::vector<int32_t> sampled(M);
        std::vector<double>  conf(M), margin(M);
        std::vector<float>   v(CODEBOOK);
        for (size_t k = 0; k < M; ++k) {
            const auto & lc = cond.logits[k];
            for (int c = 0; c < CODEBOOK; ++c) {
                if (a.cfg > 0) {
                    const float lu = unc.logits[k][c];
                    v[c] = a.bf16_sampler ? bf16r(bf16r((1 + a.cfg) * bf16r(lc[c])) - bf16r(a.cfg * bf16r(lu)))
                                          : (1 + a.cfg) * lc[c] - a.cfg * lu;
                } else {
                    v[c] = a.bf16_sampler ? bf16r(lc[c]) : lc[c];
                }
            }
            int best = 0;
            if (temp == 0.0f) {
                for (int c = 1; c < CODEBOOK; ++c) if (v[c] > v[best]) best = c;
            } else {
                double bv = -INFINITY;
                for (int c = 0; c < CODEBOOK; ++c) {
                    const double s = v[c] / temp + gumbel();
                    if (s > bv) { bv = s; best = c; }
                }
            }
            float m1 = -INFINITY, m2 = -INFINITY;
            for (int c = 0; c < CODEBOOK; ++c) {
                if (v[c] > m1) { m2 = m1; m1 = v[c]; } else if (v[c] > m2) { m2 = v[c]; }
            }
            double se = 0;
            for (int c = 0; c < CODEBOOK; ++c) se += std::exp((double) v[c] - (double) m1);
            double p = std::exp((double) v[best] - (double) m1) / se;
            if (a.bf16_sampler) p = bf16r((float) p);
            sampled[k] = best;
            conf[k]    = p;
            margin[k]  = (double) m1 - (double) m2;
        }

        for (size_t k = 0; k < M; ++k) x[img0 + masked[k]] = VIS0 + sampled[k];
        std::vector<uint8_t> remask(M, 0);
        if (keep_n > 0) {
            std::vector<double> score(M);
            for (size_t k = 0; k < M; ++k) {
                double lp = std::log(std::max(conf[k], 1e-20));
                if (a.bf16_sampler) lp = bf16r((float) lp);
                const double g = gumbel(); // drawn at every temperature, only used when temp > 0
                score[k] = lp + temp * g;
            }
            std::vector<size_t> ord(M);
            std::iota(ord.begin(), ord.end(), 0);
            std::stable_sort(ord.begin(), ord.end(), [&](size_t i, size_t j) { return score[i] < score[j]; });
            const int64_t cnt = std::min<int64_t>(keep_n, (int64_t) M);
            for (int64_t r = 0; r < cnt; ++r) remask[ord[r]] = 1;
            for (size_t k = 0; k < M; ++k) if (remask[k]) x[img0 + masked[k]] = MASK;
        }
        n_steps++;

        if (a.trace) {
            std::vector<int64_t> cpos, cid, apos, aid;
            std::vector<double> cconf, aconf, amargin;
            for (size_t k = 0; k < M; ++k) {
                apos.push_back(masked[k]); aid.push_back(sampled[k]); aconf.push_back(conf[k]); amargin.push_back(margin[k]);
                if (!remask[k]) { cpos.push_back(masked[k]); cid.push_back(sampled[k]); cconf.push_back(conf[k]); }
            }
            emit(a.trace, "{\"step\":%d,\"n_masked\":%zu,\"keep_n\":%lld,\"commit_pos\":%s,\"commit_code\":%s,\"commit_conf\":%s,"
                          "\"all_pos\":%s,\"all_code\":%s,\"all_conf\":%s,\"all_margin\":%s}",
                step, M, (long long) keep_n, json_ids(cpos).c_str(), json_ids(cid).c_str(), json_f(cconf).c_str(),
                json_ids(apos).c_str(), json_ids(aid).c_str(), json_f(aconf).c_str(), json_f(amargin).c_str());
        }
    }

    codes_out.assign(N, 0);
    for (int i = 0; i < N; ++i) {
        const llama_token t = x[img0 + i];
        if (t == MASK) throw std::runtime_error("t2i ended with unresolved mask tokens");
        if (t < VIS0 || t >= VIS0 + CODEBOOK) throw std::runtime_error("t2i produced an out-of-range visual token");
        codes_out[i] = t - VIS0;
    }
}

bool gestalt_t2i(llama_context * ctx, const llama_model * model, const gestalt_t2i_params & p,
                 std::vector<int32_t> & codes_out, gestalt_timings * t, std::string * err) {
    const auto t0 = std::chrono::steady_clock::now();
    int n_steps = 0;
    try {
        t2i_impl(ctx, llama_model_get_vocab(model), p, codes_out, n_steps);
    } catch (const std::exception & e) {
        if (err) *err = e.what();
        fprintf(stderr, "gestalt_t2i: %s\n", e.what());
        return false;
    }
    if (t) {
        t->steps = n_steps;
        t->ms_total = ms_since(t0);
        t->ms_per_step = n_steps ? t->ms_total / n_steps : 0;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// mmu, temperature 0
//
// The answer region (gen_length MASK) is split into blocks of block_length; steps are spread evenly over the
// blocks (remainder to the first ones), and in each block the masked count is spread evenly over its steps
// (remainder to the first steps). Per step: the prediction at each masked cell of the current block is its argmax
// token; its confidence is that token's probability, computed in double; the k most confident are committed.
// After each block, generation stops if the answer holds an EOS; the answer is cut at the first EOS.

static void mmu_impl(llama_context * ctx, const llama_vocab * vocab, const gestalt_mmu_params & a,
                     std::vector<llama_token> & answer_out, std::string & text_out, int & n_steps) {
    const int gen = a.gen_length, steps = a.steps, blen = a.block_length;
    if (gen <= 0 || steps <= 0 || blen <= 0 || a.h <= 0 || a.w <= 0) throw std::runtime_error("bad mmu parameters");
    if ((int64_t) a.image_codes.size() != (int64_t) a.h * a.w) {
        throw std::runtime_error("expected " + std::to_string(a.h * a.w) + " image codes, got " + std::to_string(a.image_codes.size()));
    }
    std::vector<llama_token> img;
    for (auto c : a.image_codes) {
        if (c < 0 || c >= CODEBOOK) throw std::runtime_error("image code out of range");
        img.push_back((llama_token) (c + VIS0));
    }
    const std::string sys_text = a.use_default_system && a.system.empty() ? GESTALT_DEFAULT_MMU_SYSTEM_PROMPT : a.system;
    const auto sys = tokenize(vocab, sys_text);
    const auto q   = tokenize(vocab, a.question);

    std::vector<llama_token> x = mmu_condition(sys, img, q);
    append(x, { BOA, BOS });
    const int ans0 = (int) x.size(), ans1 = ans0 + gen;
    x.insert(x.end(), gen, MASK);
    x.push_back(EOA);

    std::vector<llama_pos> h, w;
    positions_2d(x, { { a.h, a.w } }, h, w);

    const int nb = std::max(1, (gen + blen - 1) / blen);
    if (steps < nb) throw std::runtime_error("steps must be at least the number of blocks");
    const int base = steps / nb, extra = steps % nb;
    const int n_vocab = llama_vocab_n_tokens(vocab);

    emit(a.trace, "{\"mode\":\"mmu\",\"n\":%zu,\"ans_start\":%d,\"gen\":%d,\"steps\":%d,\"block\":%d,\"ids\":%s}",
        x.size(), ans0, gen, steps, blen, json_ids(std::vector<int64_t>(x.begin(), x.end())).c_str());

    batch_guard bg(ctx);
    int gstep = 0;
    n_steps = 0;
    for (int b = 0; b < nb; ++b) {
        const int bs = ans0 + b * blen, be = std::min(ans0 + (b + 1) * blen, ans1);
        const int spb = base + (b < extra ? 1 : 0);
        int nmask = 0;
        for (int i = bs; i < be; ++i) nmask += x[i] == MASK;
        std::vector<int> ntt(spb, nmask / spb);
        for (int i = 0; i < nmask % spb; ++i) ntt[i]++;

        for (int si = 0; si < spb; ++si, ++gstep) {
            // only masked cells of the current block can be committed, so only their logits are computed
            seq_req r;
            r.ids = x;
            r.h   = h;
            for (int i = bs; i < be; ++i) if (x[i] == MASK) r.rows.push_back(i);
            if (r.rows.empty()) continue;
            forward(ctx, bg.b, { &r }, 0, n_vocab);
            if (a.logits_hook) {
                std::vector<std::vector<float>> none;
                a.logits_hook(gstep, r.logits, none);
            }
            n_steps++;

            const size_t M = r.rows.size();
            std::vector<int64_t> x0(M);
            std::vector<double>  conf(M), margin(M);
            for (size_t k = 0; k < M; ++k) {
                const auto & lg = r.logits[k];
                int best = 0;
                for (int c = 1; c < n_vocab; ++c) if (lg[c] > lg[best]) best = c;
                float m2 = -INFINITY;
                for (int c = 0; c < n_vocab; ++c) if (c != best && lg[c] > m2) m2 = lg[c];
                double se = 0;
                for (int c = 0; c < n_vocab; ++c) se += std::exp((double) lg[c] - (double) lg[best]);
                x0[k]     = best;
                conf[k]   = 1.0 / se;
                margin[k] = (double) lg[best] - (double) m2;
            }
            const int kk = ntt[si];
            std::vector<size_t> ord(M);
            std::iota(ord.begin(), ord.end(), 0);
            std::stable_sort(ord.begin(), ord.end(), [&](size_t i, size_t j) { return conf[i] > conf[j]; });
            std::vector<int64_t> cpos, cid, apos;
            std::vector<double> cconf;
            for (int t = 0; t < kk && t < (int) M; ++t) {
                const size_t k = ord[t];
                x[r.rows[k]] = (llama_token) x0[k];
                cpos.push_back(r.rows[k] - ans0);
                cid.push_back(x0[k]);
                cconf.push_back(conf[k]);
            }
            if (a.trace) {
                for (size_t k = 0; k < M; ++k) apos.push_back(r.rows[k] - ans0);
                emit(a.trace, "{\"step\":%d,\"block\":%d,\"k\":%d,\"commit_pos\":%s,\"commit_id\":%s,\"commit_conf\":%s,"
                              "\"all_pos\":%s,\"all_x0\":%s,\"all_conf\":%s,\"all_margin\":%s}",
                    gstep, b, kk, json_ids(cpos).c_str(), json_ids(cid).c_str(), json_f(cconf).c_str(),
                    json_ids(apos).c_str(), json_ids(x0).c_str(), json_f(conf).c_str(), json_f(margin).c_str());
            }
        }
        bool eos = false;
        for (int i = ans0; i < ans1; ++i) eos |= x[i] == EOS;
        if (eos) break;
    }

    answer_out.assign(x.begin() + ans0, x.begin() + ans1);
    answer_out.erase(std::find(answer_out.begin(), answer_out.end(), EOS), answer_out.end());
    if (std::find(answer_out.begin(), answer_out.end(), MASK) != answer_out.end()) {
        throw std::runtime_error("mmu ended with unresolved mask tokens");
    }
    text_out.assign(answer_out.size() * 16 + 64, '\0');
    const int n = llama_detokenize(vocab, answer_out.data(), (int32_t) answer_out.size(), text_out.data(),
                                   (int32_t) text_out.size(), true, false);
    text_out.resize(n > 0 ? n : 0);
}

bool gestalt_mmu(llama_context * ctx, const llama_model * model, const gestalt_mmu_params & p,
                 std::vector<llama_token> & answer_out, std::string & text_out, gestalt_timings * t, std::string * err) {
    const auto t0 = std::chrono::steady_clock::now();
    int n_steps = 0;
    try {
        mmu_impl(ctx, llama_model_get_vocab(model), p, answer_out, text_out, n_steps);
    } catch (const std::exception & e) {
        if (err) *err = e.what();
        fprintf(stderr, "gestalt_mmu: %s\n", e.what());
        return false;
    }
    if (t) {
        t->steps = n_steps;
        t->ms_total = ms_since(t0);
        t->ms_per_step = n_steps ? t->ms_total / n_steps : 0;
    }
    return true;
}
