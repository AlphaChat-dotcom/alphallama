// Gestalt (GeWu-Lab, arXiv 2610.00576) support, implemented from the published config, weights and the documented sampler behaviour

#include "models.h"

#include <cmath>

// Gestalt: LLaDA-8B blocks, non-causal, with
//  - 2D RoPE: M-RoPE with sections [n_rot/4, n_rot/4, 0, 0] over positions (h, w); the converter reorders the
//    q/k rows so that the model's even/odd frequency pairs become the two M-RoPE sections, sets the
//    freq base to 1 and stores 1/inv_freq (the checkpoint's bf16 values) in rope_freqs
//  - Zone I (il < n_inter_layer): an isolated attention mask and a second (vision) SwiGLU FFN, mixed per token
//
// The per-token modality and the positions come from the token ids of the ubatch, so a whole sequence must be
// in one ubatch (n_ubatch >= sequence length), as in the diffusion examples. The batch position of a token is
// its h position (text: the running text index); w is derived here (see set_input).

void llama_model_gestalt::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_GESTALT_INTER_LAYER_COUNT, n_inter_layer);
    {
        std::vector<int32_t> r;
        ml.get_arr(LLM_KV_GESTALT_INTER_TOKEN_RANGE, r, true);
        GGML_ASSERT(r.size() == 2);
        inter_range = { r[0], r[1] };
        r.clear();
        ml.get_arr(LLM_KV_GESTALT_VISUAL_TOKEN_RANGE, r, true);
        GGML_ASSERT(r.size() == 2);
        visual_range = { r[0], r[1] };
    }
    ml.get_key(LLM_KV_GESTALT_IMAGE_START_ID,   tok_image_start);
    ml.get_key(LLM_KV_GESTALT_IMAGE_END_ID,     tok_image_end);
    ml.get_key(LLM_KV_GESTALT_IMAGE_NEWLINE_ID, tok_newline);
    ml.get_key(LLM_KV_GESTALT_MASK_ID,          tok_mask);
    ml.get_key(LLM_KV_GESTALT_PAD_ID,           tok_pad);

    GGML_ASSERT(n_inter_layer < hparams.n_layer());

    switch (hparams.n_layer()) {
        case 32: type = LLM_TYPE_8B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }

    hparams.causal_attn = false;
}

void llama_model_gestalt::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), { n_embd, n_vocab }, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), { n_embd }, 0);

        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), { n_embd_head_k * n_head, n_embd }, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), { n_embd }, 0);

        // required: the 2D RoPE frequencies (1/inv_freq in M-RoPE pair order), shared by all layers
        layer.rope_freqs = create_tensor(tn(LLM_TENSOR_ROPE_FREQS, "weight", i), { n_rot / 2 }, i != 0 ? TENSOR_DUPLICATED : 0);

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, n_ff }, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), { n_embd, n_ff }, 0);

        if ((uint32_t) i < n_inter_layer) {
            layer.visexp_ffn_gate = create_tensor(tn(LLM_TENSOR_VISEXP_FFN_GATE, "weight", i), { n_embd, n_ff }, 0);
            layer.visexp_ffn_down = create_tensor(tn(LLM_TENSOR_VISEXP_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);
            layer.visexp_ffn_up   = create_tensor(tn(LLM_TENSOR_VISEXP_FFN_UP,   "weight", i), { n_embd, n_ff }, 0);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_gestalt::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

// the two KQ masks, the (h, w) positions and the per-token FFN weights, all computed from the ubatch token ids
class llama_model_gestalt::input_gestalt : public llm_graph_input_attn_no_cache {
public:
    input_gestalt(const llama_hparams & hparams, const llama_cparams & cparams, const llama_model_gestalt & model) :
        llm_graph_input_attn_no_cache(hparams, cparams), model(model) {}

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * mask_full = nullptr; // [n_kv, n_tokens], layers >= n_inter_layer
    ggml_tensor * mask_iso  = nullptr; // [n_kv, n_tokens], layers <  n_inter_layer
    ggml_tensor * pos       = nullptr; // I32 [4*n_tokens]: h, w, 0, 0
    ggml_tensor * w_text    = nullptr; // F32 [1, n_tokens]
    ggml_tensor * w_vis     = nullptr; // F32 [1, n_tokens]

    const llama_model_gestalt & model;
};

void llama_model_gestalt::input_gestalt::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(ubatch->token != nullptr && "gestalt needs token ids (the modality comes from them)");

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_kv     = mask_full->ne[0];
    const auto  & m        = model;

    std::vector<uint8_t> is_img(n_tokens), is_inter(n_tokens), is_pad(n_tokens);
    std::vector<int32_t> pos_data(4*n_tokens, 0);
    std::vector<float>   wt(n_tokens), wv(n_tokens);

    // per-sequence running state, in ubatch order
    struct seq_state {
        int32_t depth    = 0;  // image starts seen minus image ends seen
        bool    has_base = false;
        int32_t base     = 0;  // h (= w) position of the first grid token of the current image
        int32_t row_h    = 0;
        int32_t row_n    = 0;
    };
    std::vector<seq_state> st(LLAMA_MAX_SEQ);

    for (int64_t i = 0; i < n_tokens; ++i) {
        const llama_token  t = ubatch->token[i];
        const llama_seq_id s = ubatch->seq_id[i][0];
        auto & ss = st[s];

        const bool boi = t == (llama_token) m.tok_image_start;
        const bool eoi = t == (llama_token) m.tok_image_end;
        if (boi) {
            ss.depth++;
            ss.has_base = false;
        }
        if (eoi) {
            ss.depth--;
        }
        const bool in_block  = ss.depth > 0;
        const bool visual_id = t >= m.visual_range[0] && t < m.visual_range[1];
        const bool is_mask   = t == (llama_token) m.tok_mask;

        // image-side token for the Zone I mask and FFN: the image delimiters themselves, and any visual code,
        // MASK or NEWLINE that lies inside an image block
        is_img[i]   = boi || eoi || (in_block && (visual_id || is_mask || t == (llama_token) m.tok_newline));
        is_inter[i] = t >= m.inter_range[0] && t < m.inter_range[1];
        is_pad[i]   = t == (llama_token) m.tok_pad;

        // 2D positions: grid tokens (a visual code or MASK strictly inside an image) get
        // (base + k / width, base + k % width); the batch carries h, and w restarts at base on every new row
        const int32_t h = ubatch->pos[i];
        int32_t w = h;
        if (in_block && !boi && (visual_id || is_mask)) {
            if (!ss.has_base) {
                ss.has_base = true;
                ss.base  = h;
                ss.row_h = h;
                ss.row_n = 0;
            }
            if (h != ss.row_h) {
                ss.row_h = h;
                ss.row_n = 0;
            }
            w = ss.base + ss.row_n++;
        }
        pos_data[0*n_tokens + i] = h;
        pos_data[1*n_tokens + i] = w;

        // Zone I FFN: vision FFN for image-side tokens, text FFN otherwise, the mean of both for interplay tokens
        wt[i] = is_img[i] ? 0.0f : 1.0f;
        wv[i] = is_img[i] ? 1.0f : 0.0f;
        if (is_inter[i]) {
            wt[i] = wv[i] = 0.5f;
        }
    }

    if (debug) {
        for (int64_t i = 0; i < n_tokens; ++i) {
            LLAMA_LOG_INFO("gestalt: %4d tok %6d h %4d w %4d img %d inter %d pad %d\n", (int) i, ubatch->token[i],
                pos_data[i], pos_data[n_tokens + i], is_img[i], is_inter[i], is_pad[i]);
        }
    }

    ggml_backend_tensor_set(pos,    pos_data.data(), 0, pos_data.size()*sizeof(int32_t));
    ggml_backend_tensor_set(w_text, wt.data(),       0, wt.size()*sizeof(float));
    ggml_backend_tensor_set(w_vis,  wv.data(),       0, wv.size()*sizeof(float));

    // blocked pairs get -9984 (the value the reference model applies in bf16, measured),
    // other sequences are not visible at all
    const float blocked = -9984.0f;

    const auto fill = [&](auto * data, bool isolated) {
        using T = std::remove_reference_t<decltype(*data)>;
        for (int64_t i1 = 0; i1 < n_tokens; ++i1) {
            const llama_seq_id s1 = ubatch->seq_id[i1][0];
            T * row = data + i1*n_kv;
            for (int64_t i0 = 0; i0 < n_kv; ++i0) {
                float v = -INFINITY;
                if (i0 < n_tokens && ubatch->seq_id[i0][0] == s1) {
                    bool allowed = !is_pad[i1] && !is_pad[i0];
                    if (isolated) {
                        allowed = allowed && (is_inter[i1] || is_inter[i0] || is_img[i1] == is_img[i0]);
                    }
                    v = allowed ? 0.0f : blocked;
                }
                row[i0] = llama_cast<T>(v);
            }
        }
    };

    for (ggml_tensor * mt : { mask_full, mask_iso }) {
        GGML_ASSERT(ggml_backend_buffer_is_host(mt->buffer));
        const bool isolated = mt == mask_iso;
        if (mt->type == GGML_TYPE_F16) {
            fill((ggml_fp16_t *) mt->data, isolated);
        } else {
            fill((float *) mt->data, isolated);
        }
    }
}

llama_model_gestalt::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const auto & gm = static_cast<const llama_model_gestalt &>(*params.model);

    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);
    GGML_ASSERT(hparams.n_pos_per_embd() == 4);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    input_gestalt * inp;
    {
        auto inp_ptr = std::make_unique<input_gestalt>(hparams, cparams, gm);

        // flash attention requires an f16 mask
        const auto    type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;
        const int64_t n_kv      = GGML_PAD(n_tokens, 256);

        inp_ptr->mask_full = ggml_new_tensor_4d(ctx0, type_mask, n_kv, n_tokens, 1, 1);
        ggml_set_input(inp_ptr->mask_full);
        cb(inp_ptr->mask_full, "self_kq_mask", -1);

        inp_ptr->mask_iso = ggml_new_tensor_4d(ctx0, type_mask, n_kv, n_tokens, 1, 1);
        ggml_set_input(inp_ptr->mask_iso);
        cb(inp_ptr->mask_iso, "self_kq_mask_iso", -1);

        inp_ptr->pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t) n_tokens*4);
        ggml_set_input(inp_ptr->pos);
        cb(inp_ptr->pos, "inp_pos_2d", -1);

        inp_ptr->w_text = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_tokens);
        ggml_set_input(inp_ptr->w_text);
        inp_ptr->w_vis  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_tokens);
        ggml_set_input(inp_ptr->w_vis);

        inp_ptr->self_attn_mask.raw = inp_ptr->mask_full;

        inp = (input_gestalt *) res->add_input(std::move(inp_ptr));
    }

    ggml_tensor * inp_pos     = inp->pos;
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        const bool zone1 = (uint32_t) il < gm.n_inter_layer;

        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        {
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            Qcur = build_rope(Qcur, inp_pos, il);
            Kcur = build_rope(Kcur, inp_pos, il);

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            // build_attn reads the mask tensor when the graph is built
            inp->self_attn_mask.raw = zone1 ? inp->mask_iso : inp->mask_full;

            cur = build_attn(inp,
                    model.layers[il].wo, NULL, model.layers[il].wo_s,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f / sqrtf(float(n_embd_head)), il);

            inp->self_attn_mask.raw = inp->mask_full;
        }
        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0, cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * ffn_norm = cur;

        cur = build_ffn(ffn_norm,
                model.layers[il].ffn_up,   NULL, NULL,
                model.layers[il].ffn_gate, NULL, NULL,
                model.layers[il].ffn_down, NULL, NULL,
                NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out_text", il);

        if (zone1) {
            ggml_tensor * vis = build_ffn(ffn_norm,
                    model.layers[il].visexp_ffn_up,   NULL, NULL,
                    model.layers[il].visexp_ffn_gate, NULL, NULL,
                    model.layers[il].visexp_ffn_down, NULL, NULL,
                    NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(vis, "ffn_out_vis", il);

            cur = ggml_add(ctx0, ggml_mul(ctx0, cur, inp->w_text), ggml_mul(ctx0, vis, inp->w_vis));
        }
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
