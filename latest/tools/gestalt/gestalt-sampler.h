// Gestalt (GeWu-Lab, arXiv 2610.00576) support, implemented from the published config, weights and the documented sampler behaviour
//
// The two Gestalt samplers over a llama.cpp context of a `gestalt` model:
//   t2i: text -> image codes. A masked canvas; each step predicts every still-masked cell with classifier-free
//        guidance, writes the samples, then masks again the least confident ones following a cosine schedule.
//   mmu: image + question -> text. A masked answer filled block by block; each step commits the most confident
//        predictions of the current block (temperature 0 only).
//
// No global state: one context can serve any number of requests, one at a time.
//
// Context requirements (see gestalt_context_tokens): non-causal (the model sets it), n_seq_max >= 2 for t2i with
// guidance, and n_ubatch == n_batch >= the tokens of one call (the whole sequence must be in one ubatch).
//
// Exactness: comparable with another implementation only at temperature 0. At temperature > 0 the Gumbel noise
// comes from std::mt19937_64 seeded with `seed`, so random draws can never match another implementation's.
//
// Deliberate differences, documented:
//  - the logits are f32 here (a bf16 implementation rounds them); bf16_sampler = true rounds the t2i sampler
//    arithmetic (guidance mix, probabilities, log-probabilities) to bf16 as a bf16 implementation would
//  - ties: argmax takes the first maximum; ranking ties (most / least confident) go to the lower position

#pragma once

#include "llama.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

// one JSON object per line: a header line, then one line per diffusion step
using gestalt_trace_cb = std::function<void(const std::string & json_line)>;

// testing hook: called after each step's forward with the logits the sampler is about to use (one row per masked
// cell, in cell order; t2i: codebook slice, mmu: full vocabulary; `guide` is empty for mmu or without guidance).
// It may replace them, e.g. to replay another implementation's logits and check the sampler logic alone.
using gestalt_logits_cb = std::function<void(int step, std::vector<std::vector<float>> & cond,
                                             std::vector<std::vector<float>> & guide)>;

struct gestalt_timings {
    int    steps       = 0;
    double ms_total    = 0;
    double ms_per_step = 0;
};

struct gestalt_t2i_params {
    std::string prompt;
    std::string system;              // empty by default
    int      lat_h       = 32;
    int      lat_w       = 32;
    int      steps       = 64;
    float    cfg         = 4.0f;     // 0 disables guidance (one sequence per step)
    float    temperature = 1.0f;     // 0 = deterministic
    uint64_t seed        = 0;
    bool     bf16_sampler = false;
    bool     two_forwards = false;   // run the guidance sequence in its own decode instead of one 2-sequence batch
    gestalt_trace_cb  trace;         // optional
    gestalt_logits_cb logits_hook;   // optional, testing
};

struct gestalt_mmu_params {
    std::vector<int32_t> image_codes; // raw codes 0..16383, row-major h*w
    int h = 32;
    int w = 32;
    std::string question;
    std::string system;               // empty -> the default MMU system prompt
    bool use_default_system = true;   // false: use `system` even if empty
    int gen_length   = 128;
    int steps        = 64;
    int block_length = 64;
    gestalt_trace_cb  trace;          // optional
    gestalt_logits_cb logits_hook;    // optional, testing
};

extern const char * GESTALT_DEFAULT_MMU_SYSTEM_PROMPT;

// upper bound of the tokens one decode needs (all sequences of a step), to size n_ctx / n_batch / n_ubatch
int64_t gestalt_context_tokens_t2i(const llama_model * model, const gestalt_t2i_params & p);
int64_t gestalt_context_tokens_mmu(const llama_model * model, const gestalt_mmu_params & p);

// codes_out: raw codes 0..16383, row-major lat_h*lat_w. Returns false on error (message on stderr / in err).
bool gestalt_t2i(llama_context * ctx, const llama_model * model, const gestalt_t2i_params & p,
                 std::vector<int32_t> & codes_out, gestalt_timings * t = nullptr, std::string * err = nullptr);

// answer_out: answer ids up to the first EOS; text_out: their text without special tokens.
bool gestalt_mmu(llama_context * ctx, const llama_model * model, const gestalt_mmu_params & p,
                 std::vector<llama_token> & answer_out, std::string & text_out,
                 gestalt_timings * t = nullptr, std::string * err = nullptr);
