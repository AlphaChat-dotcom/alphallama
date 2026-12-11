// [ai6] PrismML prism.hadamard (Ternary Bonsai): folded weights W_f = W D H need their input activations transformed,
// latent lookup tables (token_embd) need the inverse after the lookup. The fork's ternary mat-vec applies the forward
// transform itself, from a registry of weight byte ranges (ggml_cuda_tern_set_transform); this registers them and
// keeps the device sign vectors. Reference: PrismML llama.cpp load_hparams_hadamard / build_hadamard_input.
#pragma once

#include "core/weights.h"

namespace ai::prism {

// Reads prism.hadamard.* from `w` (after load), uploads the sign vectors, registers every folded weight.
// gdn_v_heads / gdn_k_heads: the GDN value / key head counts (ssm.time_step_rank / ssm.group_count), for the
// ssm_out value-head regrouping when prism.hadamard.gdn_v_grouped. Returns the number of folded weights (0 when the
// file has no prism.hadamard metadata). Throws on metadata it cannot honour.
int setup(const WeightSet & w, int gdn_v_heads, int gdn_k_heads);

// Device signs (or the identity marker) of a registered latent lookup table, nullptr when `table_data` is not one.
struct Latent { const float * signs; int width; };
const Latent * latent(const void * table_data);

// Register for the byte range [dst, dst + nbytes) the forward transform registered for the folded weight that contains
// `src` (a row-gathered copy of a folded weight, e.g. the ternary MTP draft head). False when `src` has none.
bool alias_transform(const void * src, const void * dst, size_t nbytes);

// x [width, rows] f32 in place: x <- D (H x) on `stream`
void inverse_rows(float * x, int width, long long rows, long long ld, const float * signs, void * stream);

}  // namespace ai::prism
