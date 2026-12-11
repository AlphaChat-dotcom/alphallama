#pragma once
// [ALPHA_TERN] see tern.cu
#include "common.cuh"
bool ggml_cuda_is_tern_type(int type);
// true when it computed dst (src0 PTQ1_0 / PQ2_0, f32 src1 of 1..8 contiguous columns); false to fall through
bool ggml_cuda_tern_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
// engine-facing (AlphaInfer): register a folded weight byte range with its prism.hadamard input transform
// (signs: device f32 [width] or null; perm_*: GDN value-head regrouping, rep <= 1 = none); clear them all;
// apply the inverse transform D (H x) in place to rows of a latent lookup table (token_embd)
GGML_BACKEND_API_C void ggml_cuda_tern_set_transform(const void * weight, size_t nbytes, const float * signs_dev, int width,
                                                     int perm_hd, int perm_nk, int perm_rep);
GGML_BACKEND_API_C void ggml_cuda_tern_clear_transforms(void);
GGML_BACKEND_API_C void ggml_cuda_tern_make_aq2(const void * weight, size_t nbytes, void * codes, void * scales, void * stream);
GGML_BACKEND_API_C void ggml_cuda_tern_inverse_rows(float * x, int width, int64_t rows, int64_t ld, const float * signs_dev, void * stream);
