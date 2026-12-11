// [ALPHA_TERN] PrismML PTQ1_0 (143) / PQ2_0 (142) matrix products (AlphaInfer 6, Ternary-Bonsai-2.5-27B).
//
// prism.hadamard: a folded weight is W_f = W D H, so W x = W_f (H (D (P x))), with D the +/-1 signs of the input
// width, H the normalised Sylvester Walsh-Hadamard on each 1024-block and P the optional GDN value-head regrouping
// (ssm_out: tiled [hd, nk, rep] -> grouped [hd, rep, nk]). The engine registers each folded weight's byte range with
// its transform (ggml_cuda_tern_set_transform); the transform runs here, fused into the activation preparation, so
// the model graph is unchanged. Weights with no registered transform take x as is.
//
// 1..8 columns: x -> (transform) -> int8 per 128-block in the order the weight bytes consume it -> each weight byte
// decoded ONCE through a constant LUT and reused for every column (dp4a).
// More columns: x -> (transform) -> f16; weights dequantised to f16 in row chunks; cuBLAS GEMM (f32 accumulate).
//
// Layouts (PrismML fork ggml-common.h / ggml-quants.c):
//   PTQ1_0 28 B: qs[24] 5 trits/byte, qh[2] 4 trits/byte, fp16 d. Element of trit n of byte k:
//     k < 16: k + 16n;  16 <= k < 24: 80 + (k-16) + 8n;  k = 24, 25: 120 + (k-24) + 2n.
//     trit n of byte b = (((uint8_t)(b * 3^n)) * 3) >> 8, weight = d * (trit - 1)
//   PQ2_0 34 B: fp16 d, qs[32]; element j = (qs[j/4] >> 2(j%4)) & 3, weight = d * (code - 1)
#include "tern.cuh"
#include "common.cuh"
#include "dequantize.cuh"
#include "tern_v3.cuh"
#include "tern_v4.cuh"
#include "tern_aq2.cuh"
#include "mmq.cuh"

#include <algorithm>
#include <map>
#include <mutex>

namespace {

constexpr int TQK = 128;

__constant__ uint32_t k_tern_lut4[256] = { 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0x00ffffffu, 0x00ffffffu, 0x00ffffffu, 0x01ffffffu, 0x01ffffffu, 0x01ffffffu, 0xff00ffffu, 0xff00ffffu, 0xff00ffffu, 0x0000ffffu, 0x0000ffffu, 0x0000ffffu, 0x0100ffffu, 0x0100ffffu, 0x0100ffffu, 0xff01ffffu, 0xff01ffffu, 0xff01ffffu, 0xff01ffffu, 0x0001ffffu, 0x0001ffffu, 0x0001ffffu, 0x0101ffffu, 0x0101ffffu, 0x0101ffffu, 0xffff00ffu, 0xffff00ffu, 0xffff00ffu, 0x00ff00ffu, 0x00ff00ffu, 0x00ff00ffu, 0x01ff00ffu, 0x01ff00ffu, 0x01ff00ffu, 0xff0000ffu, 0xff0000ffu, 0xff0000ffu, 0xff0000ffu, 0x000000ffu, 0x000000ffu, 0x000000ffu, 0x010000ffu, 0x010000ffu, 0x010000ffu, 0xff0100ffu, 0xff0100ffu, 0xff0100ffu, 0x000100ffu, 0x000100ffu, 0x000100ffu, 0x010100ffu, 0x010100ffu, 0x010100ffu, 0xffff01ffu, 0xffff01ffu, 0xffff01ffu, 0xffff01ffu, 0x00ff01ffu, 0x00ff01ffu, 0x00ff01ffu, 0x01ff01ffu, 0x01ff01ffu, 0x01ff01ffu, 0xff0001ffu, 0xff0001ffu, 0xff0001ffu, 0x000001ffu, 0x000001ffu, 0x000001ffu, 0x010001ffu, 0x010001ffu, 0x010001ffu, 0xff0101ffu, 0xff0101ffu, 0xff0101ffu, 0xff0101ffu, 0x000101ffu, 0x000101ffu, 0x000101ffu, 0x010101ffu, 0x010101ffu, 0x010101ffu, 0xffffff00u, 0xffffff00u, 0xffffff00u, 0x00ffff00u, 0x00ffff00u, 0x00ffff00u, 0x01ffff00u, 0x01ffff00u, 0x01ffff00u, 0xff00ff00u, 0xff00ff00u, 0xff00ff00u, 0x0000ff00u, 0x0000ff00u, 0x0000ff00u, 0x0000ff00u, 0x0100ff00u, 0x0100ff00u, 0x0100ff00u, 0xff01ff00u, 0xff01ff00u, 0xff01ff00u, 0x0001ff00u, 0x0001ff00u, 0x0001ff00u, 0x0101ff00u, 0x0101ff00u, 0x0101ff00u, 0xffff0000u, 0xffff0000u, 0xffff0000u, 0x00ff0000u, 0x00ff0000u, 0x00ff0000u, 0x00ff0000u, 0x01ff0000u, 0x01ff0000u, 0x01ff0000u, 0xff000000u, 0xff000000u, 0xff000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x01000000u, 0x01000000u, 0x01000000u, 0xff010000u, 0xff010000u, 0xff010000u, 0x00010000u, 0x00010000u, 0x00010000u, 0x00010000u, 0x01010000u, 0x01010000u, 0x01010000u, 0xffff0100u, 0xffff0100u, 0xffff0100u, 0x00ff0100u, 0x00ff0100u, 0x00ff0100u, 0x01ff0100u, 0x01ff0100u, 0x01ff0100u, 0xff000100u, 0xff000100u, 0xff000100u, 0x00000100u, 0x00000100u, 0x00000100u, 0x00000100u, 0x01000100u, 0x01000100u, 0x01000100u, 0xff010100u, 0xff010100u, 0xff010100u, 0x00010100u, 0x00010100u, 0x00010100u, 0x01010100u, 0x01010100u, 0x01010100u, 0xffffff01u, 0xffffff01u, 0xffffff01u, 0x00ffff01u, 0x00ffff01u, 0x00ffff01u, 0x01ffff01u, 0x01ffff01u, 0x01ffff01u, 0x01ffff01u, 0xff00ff01u, 0xff00ff01u, 0xff00ff01u, 0x0000ff01u, 0x0000ff01u, 0x0000ff01u, 0x0100ff01u, 0x0100ff01u, 0x0100ff01u, 0xff01ff01u, 0xff01ff01u, 0xff01ff01u, 0x0001ff01u, 0x0001ff01u, 0x0001ff01u, 0x0101ff01u, 0x0101ff01u, 0x0101ff01u, 0x0101ff01u, 0xffff0001u, 0xffff0001u, 0xffff0001u, 0x00ff0001u, 0x00ff0001u, 0x00ff0001u, 0x01ff0001u, 0x01ff0001u, 0x01ff0001u, 0xff000001u, 0xff000001u, 0xff000001u, 0x00000001u, 0x00000001u, 0x00000001u, 0x01000001u, 0x01000001u, 0x01000001u, 0x01000001u, 0xff010001u, 0xff010001u, 0xff010001u, 0x00010001u, 0x00010001u, 0x00010001u, 0x01010001u, 0x01010001u, 0x01010001u, 0xffff0101u, 0xffff0101u, 0xffff0101u, 0x00ff0101u, 0x00ff0101u, 0x00ff0101u, 0x01ff0101u, 0x01ff0101u, 0x01ff0101u, 0x01ff0101u, 0xff000101u, 0xff000101u, 0xff000101u, 0x00000101u, 0x00000101u, 0x00000101u, 0x01000101u, 0x01000101u, 0x01000101u, 0xff010101u, 0xff010101u, 0xff010101u, 0x00010101u, 0x00010101u, 0x00010101u, 0x01010101u, 0x01010101u, 0x01010101u };
__constant__ int8_t   k_tern_lut5[256] = { -1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1 };
__constant__ uint32_t k_tern_lut2[256] = { 0xffffffffu, 0xffffff00u, 0xffffff01u, 0xffffff02u, 0xffff00ffu, 0xffff0000u, 0xffff0001u, 0xffff0002u, 0xffff01ffu, 0xffff0100u, 0xffff0101u, 0xffff0102u, 0xffff02ffu, 0xffff0200u, 0xffff0201u, 0xffff0202u, 0xff00ffffu, 0xff00ff00u, 0xff00ff01u, 0xff00ff02u, 0xff0000ffu, 0xff000000u, 0xff000001u, 0xff000002u, 0xff0001ffu, 0xff000100u, 0xff000101u, 0xff000102u, 0xff0002ffu, 0xff000200u, 0xff000201u, 0xff000202u, 0xff01ffffu, 0xff01ff00u, 0xff01ff01u, 0xff01ff02u, 0xff0100ffu, 0xff010000u, 0xff010001u, 0xff010002u, 0xff0101ffu, 0xff010100u, 0xff010101u, 0xff010102u, 0xff0102ffu, 0xff010200u, 0xff010201u, 0xff010202u, 0xff02ffffu, 0xff02ff00u, 0xff02ff01u, 0xff02ff02u, 0xff0200ffu, 0xff020000u, 0xff020001u, 0xff020002u, 0xff0201ffu, 0xff020100u, 0xff020101u, 0xff020102u, 0xff0202ffu, 0xff020200u, 0xff020201u, 0xff020202u, 0x00ffffffu, 0x00ffff00u, 0x00ffff01u, 0x00ffff02u, 0x00ff00ffu, 0x00ff0000u, 0x00ff0001u, 0x00ff0002u, 0x00ff01ffu, 0x00ff0100u, 0x00ff0101u, 0x00ff0102u, 0x00ff02ffu, 0x00ff0200u, 0x00ff0201u, 0x00ff0202u, 0x0000ffffu, 0x0000ff00u, 0x0000ff01u, 0x0000ff02u, 0x000000ffu, 0x00000000u, 0x00000001u, 0x00000002u, 0x000001ffu, 0x00000100u, 0x00000101u, 0x00000102u, 0x000002ffu, 0x00000200u, 0x00000201u, 0x00000202u, 0x0001ffffu, 0x0001ff00u, 0x0001ff01u, 0x0001ff02u, 0x000100ffu, 0x00010000u, 0x00010001u, 0x00010002u, 0x000101ffu, 0x00010100u, 0x00010101u, 0x00010102u, 0x000102ffu, 0x00010200u, 0x00010201u, 0x00010202u, 0x0002ffffu, 0x0002ff00u, 0x0002ff01u, 0x0002ff02u, 0x000200ffu, 0x00020000u, 0x00020001u, 0x00020002u, 0x000201ffu, 0x00020100u, 0x00020101u, 0x00020102u, 0x000202ffu, 0x00020200u, 0x00020201u, 0x00020202u, 0x01ffffffu, 0x01ffff00u, 0x01ffff01u, 0x01ffff02u, 0x01ff00ffu, 0x01ff0000u, 0x01ff0001u, 0x01ff0002u, 0x01ff01ffu, 0x01ff0100u, 0x01ff0101u, 0x01ff0102u, 0x01ff02ffu, 0x01ff0200u, 0x01ff0201u, 0x01ff0202u, 0x0100ffffu, 0x0100ff00u, 0x0100ff01u, 0x0100ff02u, 0x010000ffu, 0x01000000u, 0x01000001u, 0x01000002u, 0x010001ffu, 0x01000100u, 0x01000101u, 0x01000102u, 0x010002ffu, 0x01000200u, 0x01000201u, 0x01000202u, 0x0101ffffu, 0x0101ff00u, 0x0101ff01u, 0x0101ff02u, 0x010100ffu, 0x01010000u, 0x01010001u, 0x01010002u, 0x010101ffu, 0x01010100u, 0x01010101u, 0x01010102u, 0x010102ffu, 0x01010200u, 0x01010201u, 0x01010202u, 0x0102ffffu, 0x0102ff00u, 0x0102ff01u, 0x0102ff02u, 0x010200ffu, 0x01020000u, 0x01020001u, 0x01020002u, 0x010201ffu, 0x01020100u, 0x01020101u, 0x01020102u, 0x010202ffu, 0x01020200u, 0x01020201u, 0x01020202u, 0x02ffffffu, 0x02ffff00u, 0x02ffff01u, 0x02ffff02u, 0x02ff00ffu, 0x02ff0000u, 0x02ff0001u, 0x02ff0002u, 0x02ff01ffu, 0x02ff0100u, 0x02ff0101u, 0x02ff0102u, 0x02ff02ffu, 0x02ff0200u, 0x02ff0201u, 0x02ff0202u, 0x0200ffffu, 0x0200ff00u, 0x0200ff01u, 0x0200ff02u, 0x020000ffu, 0x02000000u, 0x02000001u, 0x02000002u, 0x020001ffu, 0x02000100u, 0x02000101u, 0x02000102u, 0x020002ffu, 0x02000200u, 0x02000201u, 0x02000202u, 0x0201ffffu, 0x0201ff00u, 0x0201ff01u, 0x0201ff02u, 0x020100ffu, 0x02010000u, 0x02010001u, 0x02010002u, 0x020101ffu, 0x02010100u, 0x02010101u, 0x02010102u, 0x020102ffu, 0x02010200u, 0x02010201u, 0x02010202u, 0x0202ffffu, 0x0202ff00u, 0x0202ff01u, 0x0202ff02u, 0x020200ffu, 0x02020000u, 0x02020001u, 0x02020002u, 0x020201ffu, 0x02020100u, 0x02020101u, 0x02020102u, 0x020202ffu, 0x02020200u, 0x02020201u, 0x02020202u };
__device__ uint2 k_tern_lutg[256] = { {0xffffffffu, 0xffu}, {0xffffffffu, 0xffu}, {0xffffffffu, 0x00u}, {0xffffffffu, 0x01u}, {0x00ffffffu, 0xffu}, {0x00ffffffu, 0x00u}, {0x00ffffffu, 0x01u}, {0x01ffffffu, 0xffu}, {0x01ffffffu, 0x00u}, {0x01ffffffu, 0x01u}, {0xff00ffffu, 0xffu}, {0xff00ffffu, 0x00u}, {0xff00ffffu, 0x01u}, {0x0000ffffu, 0xffu}, {0x0000ffffu, 0x00u}, {0x0000ffffu, 0x01u}, {0x0100ffffu, 0xffu}, {0x0100ffffu, 0x00u}, {0x0100ffffu, 0x01u}, {0xff01ffffu, 0xffu}, {0xff01ffffu, 0xffu}, {0xff01ffffu, 0x00u}, {0xff01ffffu, 0x01u}, {0x0001ffffu, 0xffu}, {0x0001ffffu, 0x00u}, {0x0001ffffu, 0x01u}, {0x0101ffffu, 0xffu}, {0x0101ffffu, 0x00u}, {0x0101ffffu, 0x01u}, {0xffff00ffu, 0xffu}, {0xffff00ffu, 0x00u}, {0xffff00ffu, 0x01u}, {0x00ff00ffu, 0xffu}, {0x00ff00ffu, 0x00u}, {0x00ff00ffu, 0x01u}, {0x01ff00ffu, 0xffu}, {0x01ff00ffu, 0x00u}, {0x01ff00ffu, 0x01u}, {0xff0000ffu, 0xffu}, {0xff0000ffu, 0x00u}, {0xff0000ffu, 0x00u}, {0xff0000ffu, 0x01u}, {0x000000ffu, 0xffu}, {0x000000ffu, 0x00u}, {0x000000ffu, 0x01u}, {0x010000ffu, 0xffu}, {0x010000ffu, 0x00u}, {0x010000ffu, 0x01u}, {0xff0100ffu, 0xffu}, {0xff0100ffu, 0x00u}, {0xff0100ffu, 0x01u}, {0x000100ffu, 0xffu}, {0x000100ffu, 0x00u}, {0x000100ffu, 0x01u}, {0x010100ffu, 0xffu}, {0x010100ffu, 0x00u}, {0x010100ffu, 0x01u}, {0xffff01ffu, 0xffu}, {0xffff01ffu, 0x00u}, {0xffff01ffu, 0x01u}, {0xffff01ffu, 0x01u}, {0x00ff01ffu, 0xffu}, {0x00ff01ffu, 0x00u}, {0x00ff01ffu, 0x01u}, {0x01ff01ffu, 0xffu}, {0x01ff01ffu, 0x00u}, {0x01ff01ffu, 0x01u}, {0xff0001ffu, 0xffu}, {0xff0001ffu, 0x00u}, {0xff0001ffu, 0x01u}, {0x000001ffu, 0xffu}, {0x000001ffu, 0x00u}, {0x000001ffu, 0x01u}, {0x010001ffu, 0xffu}, {0x010001ffu, 0x00u}, {0x010001ffu, 0x01u}, {0xff0101ffu, 0xffu}, {0xff0101ffu, 0x00u}, {0xff0101ffu, 0x01u}, {0xff0101ffu, 0x01u}, {0x000101ffu, 0xffu}, {0x000101ffu, 0x00u}, {0x000101ffu, 0x01u}, {0x010101ffu, 0xffu}, {0x010101ffu, 0x00u}, {0x010101ffu, 0x01u}, {0xffffff00u, 0xffu}, {0xffffff00u, 0x00u}, {0xffffff00u, 0x01u}, {0x00ffff00u, 0xffu}, {0x00ffff00u, 0x00u}, {0x00ffff00u, 0x01u}, {0x01ffff00u, 0xffu}, {0x01ffff00u, 0x00u}, {0x01ffff00u, 0x01u}, {0xff00ff00u, 0xffu}, {0xff00ff00u, 0x00u}, {0xff00ff00u, 0x01u}, {0x0000ff00u, 0xffu}, {0x0000ff00u, 0xffu}, {0x0000ff00u, 0x00u}, {0x0000ff00u, 0x01u}, {0x0100ff00u, 0xffu}, {0x0100ff00u, 0x00u}, {0x0100ff00u, 0x01u}, {0xff01ff00u, 0xffu}, {0xff01ff00u, 0x00u}, {0xff01ff00u, 0x01u}, {0x0001ff00u, 0xffu}, {0x0001ff00u, 0x00u}, {0x0001ff00u, 0x01u}, {0x0101ff00u, 0xffu}, {0x0101ff00u, 0x00u}, {0x0101ff00u, 0x01u}, {0xffff0000u, 0xffu}, {0xffff0000u, 0x00u}, {0xffff0000u, 0x01u}, {0x00ff0000u, 0xffu}, {0x00ff0000u, 0x00u}, {0x00ff0000u, 0x00u}, {0x00ff0000u, 0x01u}, {0x01ff0000u, 0xffu}, {0x01ff0000u, 0x00u}, {0x01ff0000u, 0x01u}, {0xff000000u, 0xffu}, {0xff000000u, 0x00u}, {0xff000000u, 0x01u}, {0x00000000u, 0xffu}, {0x00000000u, 0x00u}, {0x00000000u, 0x01u}, {0x01000000u, 0xffu}, {0x01000000u, 0x00u}, {0x01000000u, 0x01u}, {0xff010000u, 0xffu}, {0xff010000u, 0x00u}, {0xff010000u, 0x01u}, {0x00010000u, 0xffu}, {0x00010000u, 0x00u}, {0x00010000u, 0x00u}, {0x00010000u, 0x01u}, {0x01010000u, 0xffu}, {0x01010000u, 0x00u}, {0x01010000u, 0x01u}, {0xffff0100u, 0xffu}, {0xffff0100u, 0x00u}, {0xffff0100u, 0x01u}, {0x00ff0100u, 0xffu}, {0x00ff0100u, 0x00u}, {0x00ff0100u, 0x01u}, {0x01ff0100u, 0xffu}, {0x01ff0100u, 0x00u}, {0x01ff0100u, 0x01u}, {0xff000100u, 0xffu}, {0xff000100u, 0x00u}, {0xff000100u, 0x01u}, {0x00000100u, 0xffu}, {0x00000100u, 0x00u}, {0x00000100u, 0x01u}, {0x00000100u, 0x01u}, {0x01000100u, 0xffu}, {0x01000100u, 0x00u}, {0x01000100u, 0x01u}, {0xff010100u, 0xffu}, {0xff010100u, 0x00u}, {0xff010100u, 0x01u}, {0x00010100u, 0xffu}, {0x00010100u, 0x00u}, {0x00010100u, 0x01u}, {0x01010100u, 0xffu}, {0x01010100u, 0x00u}, {0x01010100u, 0x01u}, {0xffffff01u, 0xffu}, {0xffffff01u, 0x00u}, {0xffffff01u, 0x01u}, {0x00ffff01u, 0xffu}, {0x00ffff01u, 0x00u}, {0x00ffff01u, 0x01u}, {0x01ffff01u, 0xffu}, {0x01ffff01u, 0xffu}, {0x01ffff01u, 0x00u}, {0x01ffff01u, 0x01u}, {0xff00ff01u, 0xffu}, {0xff00ff01u, 0x00u}, {0xff00ff01u, 0x01u}, {0x0000ff01u, 0xffu}, {0x0000ff01u, 0x00u}, {0x0000ff01u, 0x01u}, {0x0100ff01u, 0xffu}, {0x0100ff01u, 0x00u}, {0x0100ff01u, 0x01u}, {0xff01ff01u, 0xffu}, {0xff01ff01u, 0x00u}, {0xff01ff01u, 0x01u}, {0x0001ff01u, 0xffu}, {0x0001ff01u, 0x00u}, {0x0001ff01u, 0x01u}, {0x0101ff01u, 0xffu}, {0x0101ff01u, 0xffu}, {0x0101ff01u, 0x00u}, {0x0101ff01u, 0x01u}, {0xffff0001u, 0xffu}, {0xffff0001u, 0x00u}, {0xffff0001u, 0x01u}, {0x00ff0001u, 0xffu}, {0x00ff0001u, 0x00u}, {0x00ff0001u, 0x01u}, {0x01ff0001u, 0xffu}, {0x01ff0001u, 0x00u}, {0x01ff0001u, 0x01u}, {0xff000001u, 0xffu}, {0xff000001u, 0x00u}, {0xff000001u, 0x01u}, {0x00000001u, 0xffu}, {0x00000001u, 0x00u}, {0x00000001u, 0x01u}, {0x01000001u, 0xffu}, {0x01000001u, 0x00u}, {0x01000001u, 0x00u}, {0x01000001u, 0x01u}, {0xff010001u, 0xffu}, {0xff010001u, 0x00u}, {0xff010001u, 0x01u}, {0x00010001u, 0xffu}, {0x00010001u, 0x00u}, {0x00010001u, 0x01u}, {0x01010001u, 0xffu}, {0x01010001u, 0x00u}, {0x01010001u, 0x01u}, {0xffff0101u, 0xffu}, {0xffff0101u, 0x00u}, {0xffff0101u, 0x01u}, {0x00ff0101u, 0xffu}, {0x00ff0101u, 0x00u}, {0x00ff0101u, 0x01u}, {0x01ff0101u, 0xffu}, {0x01ff0101u, 0x00u}, {0x01ff0101u, 0x01u}, {0x01ff0101u, 0x01u}, {0xff000101u, 0xffu}, {0xff000101u, 0x00u}, {0xff000101u, 0x01u}, {0x00000101u, 0xffu}, {0x00000101u, 0x00u}, {0x00000101u, 0x01u}, {0x01000101u, 0xffu}, {0x01000101u, 0x00u}, {0x01000101u, 0x01u}, {0xff010101u, 0xffu}, {0xff010101u, 0x00u}, {0xff010101u, 0x01u}, {0x00010101u, 0xffu}, {0x00010101u, 0x00u}, {0x00010101u, 0x01u}, {0x01010101u, 0xffu}, {0x01010101u, 0x00u}, {0x01010101u, 0x01u} };   // v2 / v3: .x trits 0..3, .y trit 4

struct Xform {
    const char *  end;
    const float * signs;     // device, `width` values; null = no signs
    int           width;     // the input width the signs belong to (= K)
    int           hd, nk, rep;
};
std::mutex                         g_mu;
std::map<const char *, Xform>      g_xf;    // keyed by the weight's first byte
struct Aq2 { const char * end; const uint8_t * codes; const half * scales; };
std::map<const char *, Aq2>        g_aq2;   // [ALPHA_TERN_AQ2] 2-bit copies, keyed by the PTQ1_0 weight's first byte

bool find_xform(const void * p, Xform & out) {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_xf.upper_bound((const char *) p);
    if (it == g_xf.begin()) return false;
    --it;
    if ((const char *) p >= it->second.end) return false;
    out = it->second;
    return true;
}

static bool find_aq2(const void * p, size_t nbytes, Aq2 & out) {
    // any block-aligned byte range inside one registered run (a weight, a fused span of adjacent weights, a row view)
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_aq2.upper_bound((const char *) p);
    if (it == g_aq2.begin()) return false;
    --it;
    const char * c = (const char *) p;
    const size_t off = (size_t) (c - it->first);
    if (c + nbytes > it->second.end || off % 28 != 0) return false;
    out.end = it->second.end;
    out.codes  = it->second.codes + off / 28 * 32;
    out.scales = it->second.scales + off / 28;
    return true;
}

__device__ __forceinline__ int ptq_slot(int e) {      // byte offset of element e in the PTQ-order activation block
    int k, n;
    if (e < 80)       { k = e % 16;             n = e / 16; }
    else if (e < 120) { k = 16 + (e - 80) % 8;  n = (e - 80) / 8; }
    else              { k = 24 + (e - 120) % 2; n = (e - 120) / 2; }
    return n < 4 ? 4 * k + n : 104 + k;
}

// One CTA of 256 threads per (1024-chunk, column): P, D, H in shared memory, then either int8 per 128-block in the
// weight's consumption order (q, s) or f16 (h). The 1/32 normalisation of H is folded into the int8 scale / applied
// before the f16 store.
template <int MODE>   // 0: int8 PTQ order, 1: int8 natural order, 2: f16 natural order, 3: int8 V4 layout
__global__ void __launch_bounds__(256) tern_xform_k(const float * __restrict__ x, int K, int64_t ldx,
                                                     const float * __restrict__ signs, int hd, int nk, int rep,
                                                     int8_t * __restrict__ q, float * __restrict__ s, half * __restrict__ h, int qs) {
    __shared__ float buf[1024];
    const int chunk = blockIdx.x, col = blockIdx.y, tid = threadIdx.x;
    const float * xc = x + (int64_t) col * ldx;
    for (int i = tid; i < 1024; i += 256) {
        const int e = chunk * 1024 + i;
        int src = e;
        if (rep > 1) {
            const int a = e % hd, r = (e / hd) % rep, k = e / (hd * rep);
            src = a + hd * (k + nk * r);
        }
        float v = xc[src];
        if (signs) v *= signs[e];
        buf[i] = v;
    }
    __syncthreads();
#pragma unroll 1
    for (int len = 1; len < 1024; len <<= 1) {
        for (int i = tid; i < 512; i += 256) {
            const int lo = (i / len) * 2 * len + (i % len), hi = lo + len;
            const float a = buf[lo], b = buf[hi];
            buf[lo] = a + b; buf[hi] = a - b;
        }
        __syncthreads();
    }
    if (MODE == 2 || MODE == 5) {   // 2: f16, 5: f32 (natural order, for MMQ)
        for (int i = tid; i < 1024; i += 256) {
            const float v = buf[i] * (1.0f / 32.0f);
            if (MODE == 2) h[(int64_t) col * K + chunk * 1024 + i] = __float2half(v);
            else ((float *) h)[(int64_t) col * K + chunk * 1024 + i] = v;
        }
        return;
    }
    const int w = tid / 32, lane = tid % 32;
    float m = 0.f;
    for (int i = lane; i < 128; i += 32) m = fmaxf(m, fabsf(buf[w * 128 + i]));
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    const float inv = m > 0.f ? 127.0f / m : 0.f;
    const int nblk = K / TQK, blk = chunk * 8 + w;
    int8_t * qb = q + ((int64_t) col * nblk + blk) * qs;
    if (MODE == 4) {
        int * qc = (int *) q + (int64_t) col * tern_v5_colstride(nblk);
        for (int i = lane; i < TERN_V4_AW; i += 32) qc[tern_v5_word(blk, i)] = 0;
        __syncwarp();
        int sum = 0;
        for (int i = lane; i < 128; i += 32) { const int8_t a = (int8_t) __float2int_rn(buf[w * 128 + i] * inv); ((int8_t *) qc)[tern_v5_byte(blk, i)] = a; sum += a; }
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
        if (lane == 0) qc[tern_v5_word(blk, 34)] = sum;
    } else if (MODE == 3) {
        for (int i = lane; i < TERN_V4_AW; i += 32) ((int *) qb)[i] = 0;
        __syncwarp();
        int sum = 0;
        for (int i = lane; i < 128; i += 32) { const int8_t a = (int8_t) __float2int_rn(buf[w * 128 + i] * inv); qb[tern_v4_slot(i)] = a; sum += a; }
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
        if (lane == 0) ((int *) qb)[34] = sum;
    } else {
        for (int i = lane; i < 128; i += 32) qb[MODE == 0 ? ptq_slot(i) : i] = (int8_t) __float2int_rn(buf[w * 128 + i] * inv);
        for (int i = 128 + lane; i < qs; i += 32) qb[i] = 0;
    }
    if (lane == 0) s[(int64_t) col * nblk + blk] = m * (1.0f / 32.0f) / 127.0f;
}

// The CTA-per-chunk transform ran ~350 times per decoded token as 10 barrier-separated stages on 5..17 CTAs, a
// large share of the token's time. This one is a single warp per (1024-chunk, column) with no shared memory and no barrier:
// lane l holds elements 32 l .. 32 l + 31 (signs and the GDN regrouping applied on load); butterfly stages of length
// < 32 run in registers, stages of length >= 32 pair lane l with lane l ^ (len / 32) by shuffle. A 128-block is 4
// lanes, so its absmax / sum reduce over 2 shuffle steps. Writes the v5 layout (kernel 5) or the v3 layout (kernel 3).
template <bool V5>
__global__ void __launch_bounds__(128) tern_xform_warp_k(const float * __restrict__ x, int K, int64_t ldx,
                                                          const float * __restrict__ signs, int hd, int nk, int rep,
                                                          int8_t * __restrict__ q, float * __restrict__ s) {
    // lane l holds elements 32 r + l (coalesced loads): stages of length 1..16 pair lanes l, l ^ len (shuffles),
    // stages 32..512 pair registers r, r ^ (len / 32). Same stage order as tern_xform_k: identical floats.
    const int chunk = blockIdx.x * 4 + threadIdx.x / 32, col = blockIdx.y, lane = threadIdx.x % 32;
    if (chunk >= K / 1024) return;
    const float * xc = x + (int64_t) col * ldx;
    float v[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        const int e = chunk * 1024 + r * 32 + lane;
        int src = e;
        if (rep > 1) {
            const int a = e % hd, rr = (e / hd) % rep, k = e / (hd * rep);
            src = a + hd * (k + nk * rr);
        }
        float t = xc[src];
        if (signs) t *= signs[e];
        v[r] = t;
    }
#pragma unroll
    for (int lm = 1; lm < 32; lm <<= 1) {
        const bool hi = lane & lm;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            const float o = __shfl_xor_sync(0xffffffff, v[r], lm);
            v[r] = hi ? o - v[r] : v[r] + o;
        }
    }
#pragma unroll
    for (int len = 1; len < 32; len <<= 1) {
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            if (!(r & len)) { const float a = v[r], bb = v[r + len]; v[r] = a + bb; v[r + len] = a - bb; }
        }
    }
    const int nblk = K / TQK;
#pragma unroll
    for (int k = 0; k < 8; ++k) {              // 128-block k of this chunk = registers 4k .. 4k + 3 of all lanes
        float m = fmaxf(fmaxf(fabsf(v[4 * k]), fabsf(v[4 * k + 1])), fmaxf(fabsf(v[4 * k + 2]), fabsf(v[4 * k + 3])));
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        const float inv = m > 0.f ? 127.0f / m : 0.f;
        const int blk = chunk * 8 + k;
        if (V5) {
            int * qc = (int *) q + (int64_t) col * tern_v5_colstride(nblk);
            for (int w = lane; w < TERN_V4_AW; w += 32) qc[tern_v5_word(blk, w)] = 0;
            __syncwarp();
            int sum = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int8_t a = (int8_t) __float2int_rn(v[4 * k + j] * inv);
                ((int8_t *) qc)[tern_v5_byte(blk, j * 32 + lane)] = a;
                sum += a;
            }
#pragma unroll
            for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
            __syncwarp();
            if (lane == 0) qc[tern_v5_word(blk, 34)] = sum;
        } else {
            int8_t * qb = q + ((int64_t) col * nblk + blk) * (TERN_AW * 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) qb[ptq_slot(j * 32 + lane)] = (int8_t) __float2int_rn(v[4 * k + j] * inv);
            if (lane < 4) ((int *) (qb + 128))[lane] = 0;
        }
        if (lane == 0) s[(int64_t) col * nblk + blk] = m * (1.0f / 32.0f) / 127.0f;
    }
}

// [ai6] prep for the v5 / v6 layout, one element per thread: 1024 threads per (1024-chunk, column). Butterfly stages
// 1..16 by warp shuffle, 32..512 through double-buffered shared memory with one barrier each (5 instead of the CTA
// version's 10); same stage order, identical floats. 128-block = 4 warps: absmax / sum over the warp, then 4 warps.
template <int L>
__global__ void __launch_bounds__(1024) tern_xform1k_k(const float * __restrict__ x, int K, int64_t ldx,
                                                        const float * __restrict__ signs, int hd, int nk, int rep,
                                                        int8_t * __restrict__ q, float * __restrict__ s) {
    __shared__ float buf[2][1024];
    __shared__ float wmax[32];
    __shared__ int   wsum[32];
    const int chunk = blockIdx.x, col = blockIdx.y, tid = threadIdx.x, lane = tid % 32, w = tid / 32;
    const float * xc = x + (int64_t) col * ldx;
    const int e = chunk * 1024 + tid;
    int src = e;
    if (rep > 1) {
        const int a = e % hd, rr = (e / hd) % rep, k = e / (hd * rep);
        src = a + hd * (k + nk * rr);
    }
    float v = xc[src];
    if (signs) v *= signs[e];
#pragma unroll
    for (int lm = 1; lm < 32; lm <<= 1) {
        const float o = __shfl_xor_sync(0xffffffff, v, lm);
        v = (lane & lm) ? o - v : v + o;
    }
    int cur = 0;
    buf[0][tid] = v;
    __syncthreads();
#pragma unroll
    for (int len = 32; len < 1024; len <<= 1) {
        const float o = buf[cur][tid ^ len];
        v = (tid & len) ? o - v : v + o;
        cur ^= 1;
        buf[cur][tid] = v;
        __syncthreads();
    }
    // quantise per 128-block (warps 4b .. 4b + 3) into the v5 layout
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (lane == 0) wmax[w] = m;
    const int nblk = K / TQK, blk = chunk * 8 + tid / 128, lt = tid % 128;
    int * qc = (int *) q + (int64_t) col * tern_v5_colstride(nblk);
    if (L == 0 && lt < TERN_V4_AW) qc[tern_v5_word(blk, lt)] = 0;
    __syncthreads();
    const int wb = (tid / 128) * 4;
    m = fmaxf(fmaxf(wmax[wb], wmax[wb + 1]), fmaxf(wmax[wb + 2], wmax[wb + 3]));
    const float inv = m > 0.f ? 127.0f / m : 0.f;
    const int8_t a = (int8_t) __float2int_rn(v * inv);
    if (L == 2) {
        // [ALPHA_TERN_AQ2] natural K order, all columns in one buffer
        q[aq2_act_byte(blk, col, lt)] = a;
        if (lt == 0) s[(int64_t) col * nblk + blk] = m * (1.0f / 32.0f) / 127.0f;
        return;
    }
    if (L == 1) {
        // [ALPHA_TERN_V8] v7 layout (all columns share one buffer); the slots that meet the d bytes of word 6 are zeroed
        q[tern_v7_byte(blk, col, lt)] = a;
        if (lt < 8) q[(((int64_t) blk * TERN_V7_KW + 4 * (lt / 2) + 3) * 8 + col) * 4 + 2 + (lt % 2)] = 0;
        if (lt == 0) s[(int64_t) col * nblk + blk] = m * (1.0f / 32.0f) / 127.0f;
        return;
    }
    ((int8_t *) qc)[tern_v5_byte(blk, lt)] = a;
    int sm = a;
#pragma unroll
    for (int o = 16; o; o >>= 1) sm += __shfl_xor_sync(0xffffffff, sm, o);
    if (lane == 0) wsum[w] = sm;
    __syncthreads();
    if (lt == 0) {
        qc[tern_v5_word(blk, 34)] = wsum[wb] + wsum[wb + 1] + wsum[wb + 2] + wsum[wb + 3];
        s[(int64_t) col * nblk + blk] = m * (1.0f / 32.0f) / 127.0f;
    }
}

// [ALPHA_TERN_V8] no transform, v7 layout: one warp per 128-block
__global__ void tern_plain7_k(const float * __restrict__ x, int K, int64_t ldx, int8_t * __restrict__ q, float * __restrict__ s) {
    const int blk = blockIdx.x * 4 + threadIdx.x / 32, col = blockIdx.y, lane = threadIdx.x % 32, nblk = K / TQK;
    if (blk >= nblk) return;
    const float * xb = x + (int64_t) col * ldx + (int64_t) blk * TQK;
    float v[4], m = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) { v[i] = xb[lane + 32 * i]; m = fmaxf(m, fabsf(v[i])); }
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    const float inv = m > 0.f ? 127.0f / m : 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) q[tern_v7_byte(blk, col, lane + 32 * i)] = (int8_t) __float2int_rn(v[i] * inv);
    if (lane < 8) q[(((int64_t) blk * TERN_V7_KW + 4 * (lane / 2) + 3) * 8 + col) * 4 + 2 + (lane % 2)] = 0;
    if (lane == 0) s[(int64_t) col * nblk + blk] = m / 127.0f;
}

// [ALPHA_TERN_AQ2] no transform, AQ2 activation layout: one warp per 128-block
__global__ void tern_plain9_k(const float * __restrict__ x, int K, int64_t ldx, int8_t * __restrict__ q, float * __restrict__ s) {
    const int blk = blockIdx.x * 4 + threadIdx.x / 32, col = blockIdx.y, lane = threadIdx.x % 32, nblk = K / TQK;
    if (blk >= nblk) return;
    const float * xb = x + (int64_t) col * ldx + (int64_t) blk * TQK;
    float v[4], m = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) { v[i] = xb[lane + 32 * i]; m = fmaxf(m, fabsf(v[i])); }
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    const float inv = m > 0.f ? 127.0f / m : 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) q[aq2_act_byte(blk, col, lane + 32 * i)] = (int8_t) __float2int_rn(v[i] * inv);
    if (lane == 0) s[(int64_t) col * nblk + blk] = m / 127.0f;
}

// no transform: x f32 [K, T] -> int8 per 128-block (one warp per block) or f16
template <int MODE>
__global__ void tern_plain_k(const float * __restrict__ x, int K, int64_t ldx, int8_t * __restrict__ q, float * __restrict__ s,
                             half * __restrict__ h, int qs) {
    const int blk = blockIdx.x * 4 + threadIdx.x / 32, col = blockIdx.y, lane = threadIdx.x % 32;
    const int nblk = K / TQK;
    if (blk >= nblk) return;
    const float * xb = x + (int64_t) col * ldx + (int64_t) blk * TQK;
    float v[4], m = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) { v[i] = xb[lane + 32 * i]; m = fmaxf(m, fabsf(v[i])); }
    if (MODE == 2) {
#pragma unroll
        for (int i = 0; i < 4; ++i) h[(int64_t) col * K + (int64_t) blk * TQK + lane + 32 * i] = __float2half(v[i]);
        return;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    const float inv = m > 0.f ? 127.0f / m : 0.f;
    int8_t * qb = q + ((int64_t) col * nblk + blk) * qs;
    if (MODE == 4) {
        int * qc = (int *) q + (int64_t) col * tern_v5_colstride(nblk);
        for (int i = lane; i < TERN_V4_AW; i += 32) qc[tern_v5_word(blk, i)] = 0;
        __syncwarp();
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) { const int8_t a = (int8_t) __float2int_rn(v[i] * inv); ((int8_t *) qc)[tern_v5_byte(blk, lane + 32 * i)] = a; sum += a; }
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
        if (lane == 0) qc[tern_v5_word(blk, 34)] = sum;
    } else if (MODE == 3) {
        for (int i = lane; i < TERN_V4_AW; i += 32) ((int *) qb)[i] = 0;
        __syncwarp();
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) { const int8_t a = (int8_t) __float2int_rn(v[i] * inv); qb[tern_v4_slot(lane + 32 * i)] = a; sum += a; }
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
        if (lane == 0) ((int *) qb)[34] = sum;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = lane + 32 * i;
            qb[MODE == 0 ? ptq_slot(e) : e] = (int8_t) __float2int_rn(v[i] * inv);
        }
        for (int i = 128 + lane; i < qs; i += 32) qb[i] = 0;
    }
    if (lane == 0) s[(int64_t) col * nblk + blk] = m / 127.0f;
}

// One warp per output row; lane owns 128-blocks b = lane, lane + 32, ...
template <int T>
__global__ void __launch_bounds__(128) tern_ptq_k(const uint8_t * __restrict__ W, int64_t row_bytes, int K, int N,
                                                   const int8_t * __restrict__ q, const float * __restrict__ s,
                                                   float * __restrict__ y, int64_t ldy) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= N) return;
    const int nblk = K / TQK;
    const uint8_t * wr = W + (int64_t) row * row_bytes;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    for (int b = lane; b < nblk; b += 32) {
        const uint32_t * wb = (const uint32_t *) (wr + (int64_t) b * 28);
        uint32_t wv[7];
#pragma unroll
        for (int i = 0; i < 7; ++i) wv[i] = __ldg(wb + i);
        const float d = __half2float(__ushort_as_half((uint16_t) (wv[6] >> 16)));
        int isum[T];
#pragma unroll
        for (int t = 0; t < T; ++t) isum[t] = 0;
#pragma unroll
        for (int k = 0; k < 26; ++k) {
            const uint32_t byte = (wv[k >> 2] >> (8 * (k & 3))) & 0xff;
            const int l4 = (int) k_tern_lut4[byte];
            const int l5 = k < 24 ? (int) k_tern_lut5[byte] : 0;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int8_t * qb = q + ((int64_t) t * nblk + b) * TQK;
                isum[t] = __dp4a(l4, __ldg((const int *) qb + k), isum[t]);
                if (k < 24) isum[t] += l5 * (int) __ldg(qb + 104 + k);
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] += d * __ldg(s + (int64_t) t * nblk + b) * (float) isum[t];
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
#pragma unroll
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) y[(int64_t) t * ldy + row] = v;
    }
}

template <int T>
__global__ void __launch_bounds__(128) tern_pq2_k(const uint8_t * __restrict__ W, int64_t row_bytes, int K, int N,
                                                   const int8_t * __restrict__ q, const float * __restrict__ s,
                                                   float * __restrict__ y, int64_t ldy) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= N) return;
    const int nblk = K / TQK;
    const uint8_t * wr = W + (int64_t) row * row_bytes;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    for (int b = lane; b < nblk; b += 32) {
        const uint16_t * wb = (const uint16_t *) (wr + (int64_t) b * 34);   // 2-byte aligned
        const float d = __half2float(__ushort_as_half(__ldg(wb)));
        int isum[T];
#pragma unroll
        for (int t = 0; t < T; ++t) isum[t] = 0;
#pragma unroll
        for (int h = 0; h < 16; ++h) {
            const uint32_t two = __ldg(wb + 1 + h);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int l = (int) k_tern_lut2[(two >> (8 * j)) & 0xff];
#pragma unroll
                for (int t = 0; t < T; ++t)
                    isum[t] = __dp4a(l, __ldg((const int *) (q + ((int64_t) t * nblk + b) * TQK) + 2 * h + j), isum[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] += d * __ldg(s + (int64_t) t * nblk + b) * (float) isum[t];
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
#pragma unroll
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) y[(int64_t) t * ldy + row] = v;
    }
}

// rows [r0, r0 + nr) of W -> f16 [K, nr] (row-major by weight row = column-major for cuBLAS op_T)
template <bool PTQ>
__global__ void tern_dequant_rows_k(const uint8_t * __restrict__ W, int64_t row_bytes, int K, int64_t r0, int nr, half * __restrict__ out) {
    const int64_t i = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i >= (int64_t) K * nr) return;
    const int64_t r = i / K, e = i % K;
    const uint8_t * wr = W + (r0 + r) * row_bytes;
    float2 v;
    if (PTQ) dequantize_ptq1_0(wr, e / TQK, (int) (e % TQK), v);
    else     dequantize_pq2_0(wr, e / TQK, (int) (e % TQK), v);
    out[i] = __float2half(v.x);
    out[i + 1] = __float2half(v.y);
}

// in place, one CTA per (1024-chunk, row): x <- D (H x)
__global__ void __launch_bounds__(256) tern_inv_k(float * __restrict__ x, int64_t ld, const float * __restrict__ signs) {
    __shared__ float buf[1024];
    const int chunk = blockIdx.x, tid = threadIdx.x;
    float * xc = x + (int64_t) blockIdx.y * ld + (int64_t) chunk * 1024;
    for (int i = tid; i < 1024; i += 256) buf[i] = xc[i];
    __syncthreads();
#pragma unroll 1
    for (int len = 1; len < 1024; len <<= 1) {
        for (int i = tid; i < 512; i += 256) {
            const int lo = (i / len) * 2 * len + (i % len), hi = lo + len;
            const float a = buf[lo], b = buf[hi];
            buf[lo] = a + b; buf[hi] = a - b;
        }
        __syncthreads();
    }
    for (int i = tid; i < 1024; i += 256) {
        const float v = buf[i] * (1.0f / 32.0f);
        xc[i] = signs ? v * signs[chunk * 1024 + i] : v;
    }
}

template <int T>
void launch_t(bool ptq, const uint8_t * W, int64_t rb, int K, int N, const int8_t * q, const float * s, float * y,
              int64_t ldy, cudaStream_t st) {
    const dim3 g((N + 3) / 4);
    if (ptq) tern_ptq_k<T><<<g, 128, 0, st>>>(W, rb, K, N, q, s, y, ldy);
    else     tern_pq2_k<T><<<g, 128, 0, st>>>(W, rb, K, N, q, s, y, ldy);
}

template <int T>
void launch_v23_t(int kver, const uint8_t * W, int64_t rb, int K, int N, const int8_t * q, const float * s, float * y,
                  int64_t ldy, cudaStream_t st) {
    const int    nblk = K / TQK, kt = tern_kt(T, nblk);
    const size_t sm   = tern_smem(T, kt);
    static bool  attr2 = false, attr3 = false;
    uint2 * lut = nullptr;
    CUDA_CHECK(cudaGetSymbolAddress((void **) &lut, k_tern_lutg));
    if (kver == 2) {
        constexpr int ROWS = 16;
        if (!attr2) { CUDA_CHECK(cudaFuncSetAttribute(tern_v2_k<T, ROWS>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024)); attr2 = true; }
        tern_v2_k<T, ROWS><<<(N + ROWS - 1) / ROWS, 256, sm, st>>>(W, rb, K, N, q, s, lut, y, ldy, kt);
    } else {
        constexpr int RPW = T <= 2 ? 4 : 2;
        if (!attr3) { CUDA_CHECK(cudaFuncSetAttribute(tern_v3_k<T, RPW>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024)); attr3 = true; }
        tern_v3_k<T, RPW><<<(N + 8 * RPW - 1) / (8 * RPW), 256, sm, st>>>(W, rb, K, N, q, s, lut, y, ldy, kt);
    }
}

void launch_v6(int T, const uint8_t * W, int64_t rb, int K, int N, const int * q, const float * s, float * y, int64_t ldy,
               cudaStream_t st) {
    constexpr int RB = 4;
    const dim3 g((N + 8 * RB - 1) / (8 * RB));
    switch (T) {
        case 1: tern_v6_k<1, RB><<<g, 256, 0, st>>>(W, rb, K, N, q, s, y, ldy); break;
        case 2: tern_v6_k<2, RB><<<g, 256, 0, st>>>(W, rb, K, N, q, s, y, ldy); break;
        case 3: tern_v6_k<3, RB><<<g, 256, 0, st>>>(W, rb, K, N, q, s, y, ldy); break;
        default: tern_v6_k<4, RB><<<g, 256, 0, st>>>(W, rb, K, N, q, s, y, ldy); break;
    }
}

void launch_v5(int T, const uint8_t * W, int64_t rb, int K, int N, const int * q, const float * s, float * y, int64_t ldy,
               cudaStream_t st) {
    switch (T) {
        case 1: tern_v5_k<1, 4><<<(N + 31) / 32, 256, 0, st>>>(W, rb, K, N, q, s, y, ldy); break;
        case 2: tern_v5_k<2, 4><<<(N + 31) / 32, 256, 0, st>>>(W, rb, K, N, q, s, y, ldy); break;
        case 3: tern_v5_k<3, 2><<<(N + 15) / 16, 256, 0, st>>>(W, rb, K, N, q, s, y, ldy); break;
        case 4: tern_v5_k<4, 2><<<(N + 15) / 16, 256, 0, st>>>(W, rb, K, N, q, s, y, ldy); break;
        case 5: tern_v5_k<5, 2><<<(N + 15) / 16, 256, 0, st>>>(W, rb, K, N, q, s, y, ldy); break;
        case 6: tern_v5_k<6, 2><<<(N + 15) / 16, 256, 0, st>>>(W, rb, K, N, q, s, y, ldy); break;
        case 7: tern_v5_k<7, 2><<<(N + 15) / 16, 256, 0, st>>>(W, rb, K, N, q, s, y, ldy); break;
        default: tern_v5_k<8, 2><<<(N + 15) / 16, 256, 0, st>>>(W, rb, K, N, q, s, y, ldy); break;
    }
}

void launch_v4(int T, const uint8_t * W, int64_t rb, int K, int N, const int * q, const float * s, float * y, int64_t ldy,
               cudaStream_t st) {
    constexpr int RW = 16, CB = 8;
    const int warps = (N + RW - 1) / RW;
    const dim3 g((warps + 7) / 8);
    switch (T) {
        case 1: tern_v4_k<1, RW, CB><<<g, 256, 0, st>>>(W, rb, K, N, q, s, y, ldy); break;
        case 2: tern_v4_k<2, RW, CB><<<g, 256, 0, st>>>(W, rb, K, N, q, s, y, ldy); break;
        case 3: tern_v4_k<3, RW, CB><<<g, 256, 0, st>>>(W, rb, K, N, q, s, y, ldy); break;
        case 4: tern_v4_k<4, RW, CB><<<g, 256, 0, st>>>(W, rb, K, N, q, s, y, ldy); break;
        case 5: tern_v4_k<5, RW, CB><<<g, 256, 0, st>>>(W, rb, K, N, q, s, y, ldy); break;
        case 6: tern_v4_k<6, RW, CB><<<g, 256, 0, st>>>(W, rb, K, N, q, s, y, ldy); break;
        case 7: tern_v4_k<7, RW, CB><<<g, 256, 0, st>>>(W, rb, K, N, q, s, y, ldy); break;
        default: tern_v4_k<8, RW, CB><<<g, 256, 0, st>>>(W, rb, K, N, q, s, y, ldy); break;
    }
}

void launch_v23(int kver, int T, const uint8_t * W, int64_t rb, int K, int N, const int8_t * q, const float * s, float * y,
                int64_t ldy, cudaStream_t st) {
    switch (T) {
        case 1: launch_v23_t<1>(kver, W, rb, K, N, q, s, y, ldy, st); break;
        case 2: launch_v23_t<2>(kver, W, rb, K, N, q, s, y, ldy, st); break;
        case 3: launch_v23_t<3>(kver, W, rb, K, N, q, s, y, ldy, st); break;
        case 4: launch_v23_t<4>(kver, W, rb, K, N, q, s, y, ldy, st); break;
        case 5: launch_v23_t<5>(kver, W, rb, K, N, q, s, y, ldy, st); break;
        case 6: launch_v23_t<6>(kver, W, rb, K, N, q, s, y, ldy, st); break;
        case 7: launch_v23_t<7>(kver, W, rb, K, N, q, s, y, ldy, st); break;
        default: launch_v23_t<8>(kver, W, rb, K, N, q, s, y, ldy, st); break;
    }
}

}  // namespace

bool ggml_cuda_is_tern_type(int type) { return type == GGML_TYPE_PTQ1_0 || type == GGML_TYPE_PQ2_0; }

void ggml_cuda_tern_set_transform(const void * weight, size_t nbytes, const float * signs_dev, int width,
                                  int perm_hd, int perm_nk, int perm_rep) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_xf[(const char *) weight] = Xform{ (const char *) weight + nbytes, signs_dev, width, perm_hd, perm_nk, perm_rep };
}

void ggml_cuda_tern_make_aq2(const void * weight, size_t nbytes, void * codes, void * scales, void * stream) {
    // [ALPHA_TERN_AQ2] lossless PTQ1_0 -> lane-ordered 2-bit repack of one weight; codes nbytes / 28 * 32 B, scales nbytes / 28 * 2 B
    const int64_t nblocks = (int64_t) (nbytes / 28);
    aq2l_repack_ptq_k<<<(unsigned) ((nblocks + 255) / 256), 256, 0, (cudaStream_t) stream>>>((const uint8_t *) weight, nblocks,
                                                                                             (uint8_t *) codes, (half *) scales);
    CUDA_CHECK(cudaGetLastError());
    static const bool chk = getenv("ALPHA_TERN_AQ2_CHECK") && atoi(getenv("ALPHA_TERN_AQ2_CHECK")) != 0;
    if (chk) {
        // [ALPHA_TERN_AQ2_CHECK] decode both copies and count differing weights; totals printed per call
        static unsigned long long tot_w = 0, tot_bad = 0;
        unsigned long long * d = nullptr;
        CUDA_CHECK(cudaMalloc(&d, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d, 0, sizeof(unsigned long long)));
        aq2l_check_k<<<(unsigned) ((nblocks + 255) / 256), 256, 0, (cudaStream_t) stream>>>((const uint8_t *) weight, nblocks,
                                                                                           (const uint8_t *) codes, (const half *) scales, d);
        unsigned long long h = 0;
        CUDA_CHECK(cudaMemcpy(&h, d, sizeof h, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d));
        tot_w += (unsigned long long) nblocks * 128; tot_bad += h;
        fprintf(stderr, "[aq2-check] %lld blocks, %llu differing weights or scales (running: %llu weights checked, %llu differ)\n",
                (long long) nblocks, h, tot_w, tot_bad);
    }
    std::lock_guard<std::mutex> lk(g_mu);
    g_aq2[(const char *) weight] = Aq2{ (const char *) weight + nbytes, (const uint8_t *) codes, (const half *) scales };
}

void ggml_cuda_tern_clear_transforms() {
    std::lock_guard<std::mutex> lk(g_mu);
    g_xf.clear();
    g_aq2.clear();
}

void ggml_cuda_tern_inverse_rows(float * x, int width, int64_t rows, int64_t ld, const float * signs_dev, void * stream) {
    // x [width, rows] (row stride ld floats) in place: x <- D (H x), the inverse of D-then-H, for latent lookup tables
    if (width % 1024 != 0 || rows < 1) return;
    tern_inv_k<<<dim3((unsigned) (width / 1024), (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(x, ld, signs_dev);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_tern_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    static const bool off = [] { const char * e = getenv("ALPHA_TERN_OFF"); return e && atoi(e) != 0; }();
    if (off || !ggml_cuda_is_tern_type(src0->type) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    const int64_t K = src0->ne[0], N = src0->ne[1], T = src1->ne[1];
    if (src1->ne[2] * src1->ne[3] != 1 || src0->ne[2] * src0->ne[3] != 1 || K % TQK != 0) return false;
    if (src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) || src0->nb[0] != ggml_type_size(src0->type)) return false;
    Xform xf{};
    const bool has_xf = find_xform(src0->data, xf);
    if (has_xf && (xf.width != K || K % 1024 != 0)) {
        GGML_ABORT("ALPHA_TERN: folded weight %s has width %lld, transform registered for %d", src0->name, (long long) K, xf.width);
    }
    const bool    ptq = src0->type == GGML_TYPE_PTQ1_0;
    cudaStream_t  st  = ctx.stream();
    const int     nb  = (int) (K / TQK);
    const int64_t ldx = (int64_t) (src1->nb[1] / sizeof(float));
    const float * x   = (const float *) src1->data;
    const uint8_t * W = (const uint8_t *) src0->data;
    const int64_t rb  = (int64_t) src0->nb[1];
    float *       y   = (float *) dst->data;
    const int64_t ldy = (int64_t) (dst->nb[1] / sizeof(float));
    // [ALPHA_TERN_MMQ_MIN_T] products of at least this many columns go to the MMQ path (default 9 = mat-vec up to 8)
    static const int mmq_min_t = [] { const char * e = getenv("ALPHA_TERN_MMQ_MIN_T"); return e ? atoi(e) : 9; }();
    if (T >= 1 && T <= 8 && T < mmq_min_t) {
        // [ALPHA_TERN_KERNEL] PTQ1_0: 3 (default) = v3 block per lane over rows x blocks, 2 = v2 word per lane,
        // 1 = v1 (constant LUT, global activations). PQ2_0 always v1.
        // 6 (default) = auto: v5 for 1..2 columns (decode), v3 for 3..8 (verify): v5 runs near memory bandwidth at one
        // column, v3 is better from T = 3 (shared-memory activations). 4 = v4 (slow, kept for reference)
        static const int kenv = [] { const char * e = getenv("ALPHA_TERN_KERNEL"); return e ? atoi(e) : 6; }();
        // v6 (v5 layout, 4 rows per lane) is faster than v5 and v3 at T = 4 -> verify width
        // [ALPHA_TERN_V8] v8 (int8 mma, split-K) cost is flat over 1..8 columns; 8 columns ~ v6 at 4 -> 5..8 (0 = off)
        static const int v8_min = [] { const char * e = getenv("ALPHA_TERN_V8"); return e ? atoi(e) : 5; }();
        const int kver = kenv == 6 ? (T <= 2 ? 5 : (v8_min > 0 && T >= v8_min) ? 8 : T <= 4 ? 7 : 3) : kenv;   // 7 = v6, 8 = v8
        // [ALPHA_TERN_AQ2] the 2-bit lane-ordered verify (v10) beats v6 at 4 columns and stays
        // flat to 8; used for 2..8 columns when the weight has a 2-bit copy (ALPHA_TERN_AQ2_MIN, default 2; 0 = off)
        static const int aq2_min = [] { const char * e = getenv("ALPHA_TERN_AQ2_MIN"); return e ? atoi(e) : 2; }();
        Aq2 aq{};
        if (ptq && kenv == 6 && aq2_min > 0 && T >= aq2_min && rb == (int64_t) (K / TQK) * 28 &&
            find_aq2(src0->data, (size_t) rb * (size_t) N, aq)) {
            const int nb9 = (int) (K / TQK);
            ggml_cuda_pool_alloc<int8_t> q9(ctx.pool(), (size_t) nb9 * AQ2_KW * 8 * 4);
            ggml_cuda_pool_alloc<float>  s9(ctx.pool(), (size_t) nb9 * T);
            if (has_xf) tern_xform1k_k<2><<<dim3((unsigned) (K / 1024), (unsigned) T), 1024, 0, st>>>(x, (int) K, ldx, xf.signs, xf.hd, xf.nk, xf.rep, q9.get(), s9.get());
            else        tern_plain9_k<<<dim3((nb9 + 3) / 4, (unsigned) T), 128, 0, st>>>(x, (int) K, ldx, q9.get(), s9.get());
            // per shape at 4 columns: long K (ffn_down) v11<16,1,2> and wide N (the head) v11<8,1,4> beat v10; the rest
            // v10<8,2>
            const int * qq9 = (const int *) q9.get();
            if (K >= 16384)      aq2_v11_k<16, 1, 2><<<(unsigned) ((N + 31) / 32), 512, 0, st>>>(aq.codes, aq.scales, (int) K, (int) N, (int) T, qq9, s9.get(), y, ldy);
            else if (N > 100000) aq2_v11_k<8, 1, 4><<<(unsigned) ((N + 63) / 64), 256, 0, st>>>(aq.codes, aq.scales, (int) K, (int) N, (int) T, qq9, s9.get(), y, ldy);
            else                 aq2_v10_k<8, 2><<<(unsigned) ((N + 15) / 16), 256, 0, st>>>(aq.codes, aq.scales, (int) K, (int) N, (int) T, qq9, s9.get(), y, ldy);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        if (ptq && kver == 8) {
            const int nb7 = (int) (K / TQK);
            ggml_cuda_pool_alloc<int8_t> q7(ctx.pool(), (size_t) nb7 * TERN_V7_KW * 8 * 4);
            ggml_cuda_pool_alloc<float>  s7(ctx.pool(), (size_t) nb7 * T);
            if (has_xf) tern_xform1k_k<1><<<dim3((unsigned) (K / 1024), (unsigned) T), 1024, 0, st>>>(x, (int) K, ldx, xf.signs, xf.hd, xf.nk, xf.rep, q7.get(), s7.get());
            else        tern_plain7_k<<<dim3((nb7 + 3) / 4, (unsigned) T), 128, 0, st>>>(x, (int) K, ldx, q7.get(), s7.get());
            const int64_t rb7 = rb;
            const unsigned g7 = (unsigned) ((N + 15) / 16);
            const int * qq = (const int *) q7.get();
            if (K >= 16384)      tern_v8_k<8, 4><<<g7, 256, 0, st>>>(W, rb7, (int) K, (int) N, (int) T, qq, s7.get(), y, ldy);
            else if (N > 100000) tern_v8_k<4, 2><<<g7, 128, 0, st>>>(W, rb7, (int) K, (int) N, (int) T, qq, s7.get(), y, ldy);
            else                 tern_v8_k<8, 2><<<g7, 256, 0, st>>>(W, rb7, (int) K, (int) N, (int) T, qq, s7.get(), y, ldy);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        const bool v23 = ptq && kver >= 2;
        const int  qs  = v23 ? TERN_AW * 4 : TQK;
        const bool   v5l    = ptq && (kver == 5 || kver == 7);   // v5 / v6 share the warp-transposed layout
        const size_t qbytes = v5l ? (size_t) tern_v5_colstride(nb) * 4 * T : (size_t) nb * qs * T;
        ggml_cuda_pool_alloc<int8_t> q(ctx.pool(), qbytes);
        ggml_cuda_pool_alloc<float>  s(ctx.pool(), (size_t) nb * T);
        // [ALPHA_TERN_WARP_PREP] warp-level Hadamard prep: 1 (default) for the v3 verify layout, 2 also for v5 decode.
        // v5 decode is slightly faster with the CTA prep than the warp prep; verify about the same either way
        static const int warp_prep = [] { const char * e = getenv("ALPHA_TERN_WARP_PREP"); return e ? atoi(e) : 1; }();
        if (v5l) {
            static const bool prep1k = [] { const char * e = getenv("ALPHA_TERN_PREP1K"); return !e || atoi(e) != 0; }();
            if (has_xf && prep1k) tern_xform1k_k<0><<<dim3((unsigned) (K / 1024), (unsigned) T), 1024, 0, st>>>(x, (int) K, ldx, xf.signs, xf.hd, xf.nk, xf.rep, q.get(), s.get());
            else if (has_xf && warp_prep >= 2) tern_xform_warp_k<true><<<dim3((unsigned) ((K / 1024 + 3) / 4), (unsigned) T), 128, 0, st>>>(x, (int) K, ldx, xf.signs, xf.hd, xf.nk, xf.rep, q.get(), s.get());
            else if (has_xf) tern_xform_k<4><<<dim3((unsigned) (K / 1024), (unsigned) T), 256, 0, st>>>(x, (int) K, ldx, xf.signs, xf.hd, xf.nk, xf.rep, q.get(), s.get(), nullptr, qs);
            else        tern_plain_k<4><<<dim3((nb + 3) / 4, (unsigned) T), 128, 0, st>>>(x, (int) K, ldx, q.get(), s.get(), nullptr, qs);
            if (kver == 7) launch_v6((int) T, W, rb, (int) K, (int) N, (const int *) q.get(), s.get(), y, ldy, st);
            else           launch_v5((int) T, W, rb, (int) K, (int) N, (const int *) q.get(), s.get(), y, ldy, st);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        if (ptq && kver == 4) {
            if (has_xf) tern_xform_k<3><<<dim3((unsigned) (K / 1024), (unsigned) T), 256, 0, st>>>(x, (int) K, ldx, xf.signs, xf.hd, xf.nk, xf.rep, q.get(), s.get(), nullptr, qs);
            else        tern_plain_k<3><<<dim3((nb + 3) / 4, (unsigned) T), 128, 0, st>>>(x, (int) K, ldx, q.get(), s.get(), nullptr, qs);
            launch_v4((int) T, W, rb, (int) K, (int) N, (const int *) q.get(), s.get(), y, ldy, st);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        if (has_xf && warp_prep && v23) {
            tern_xform_warp_k<false><<<dim3((unsigned) ((K / 1024 + 3) / 4), (unsigned) T), 128, 0, st>>>(x, (int) K, ldx, xf.signs, xf.hd, xf.nk, xf.rep, q.get(), s.get());
        } else if (has_xf) {
            const dim3 g((unsigned) (K / 1024), (unsigned) T);
            if (ptq) tern_xform_k<0><<<g, 256, 0, st>>>(x, (int) K, ldx, xf.signs, xf.hd, xf.nk, xf.rep, q.get(), s.get(), nullptr, qs);
            else     tern_xform_k<1><<<g, 256, 0, st>>>(x, (int) K, ldx, xf.signs, xf.hd, xf.nk, xf.rep, q.get(), s.get(), nullptr, qs);
        } else {
            const dim3 g((nb + 3) / 4, (unsigned) T);
            if (ptq) tern_plain_k<0><<<g, 128, 0, st>>>(x, (int) K, ldx, q.get(), s.get(), nullptr, qs);
            else     tern_plain_k<1><<<g, 128, 0, st>>>(x, (int) K, ldx, q.get(), s.get(), nullptr, qs);
        }
        if (v23) {
            launch_v23(kver, (int) T, W, rb, (int) K, (int) N, q.get(), s.get(), y, ldy, st);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        switch (T) {
            case 1: launch_t<1>(ptq, W, rb, (int) K, (int) N, q.get(), s.get(), y, ldy, st); break;
            case 2: launch_t<2>(ptq, W, rb, (int) K, (int) N, q.get(), s.get(), y, ldy, st); break;
            case 3: launch_t<3>(ptq, W, rb, (int) K, (int) N, q.get(), s.get(), y, ldy, st); break;
            case 4: launch_t<4>(ptq, W, rb, (int) K, (int) N, q.get(), s.get(), y, ldy, st); break;
            case 5: launch_t<5>(ptq, W, rb, (int) K, (int) N, q.get(), s.get(), y, ldy, st); break;
            case 6: launch_t<6>(ptq, W, rb, (int) K, (int) N, q.get(), s.get(), y, ldy, st); break;
            case 7: launch_t<7>(ptq, W, rb, (int) K, (int) N, q.get(), s.get(), y, ldy, st); break;
            default: launch_t<8>(ptq, W, rb, (int) K, (int) N, q.get(), s.get(), y, ldy, st); break;
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    // [ALPHA_TERN_MMQ] wide, default: the fork's MMQ (int8 tensor cores) on the ternary tiles (patch_tern_mmq.py), on
    // the Hadamard-transformed activations. ALPHA_TERN_MMQ=0: dequant + cuBLAS below.
    static const bool use_mmq = [] { const char * e = getenv("ALPHA_TERN_MMQ"); return !e || atoi(e) != 0; }();
    if (use_mmq && K % 256 == 0) {
        if (!has_xf) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
            return true;
        }
        ggml_cuda_pool_alloc<float> xr(ctx.pool(), (size_t) K * T);
        tern_xform_k<5><<<dim3((unsigned) (K / 1024), (unsigned) T), 256, 0, st>>>(x, (int) K, ldx, xf.signs, xf.hd, xf.nk, xf.rep,
                                                                                    nullptr, nullptr, (half *) xr.get(), TQK);
        ggml_tensor s1r = *src1;
        s1r.data  = xr.get();
        s1r.nb[0] = sizeof(float);
        s1r.nb[1] = (size_t) K * sizeof(float);
        s1r.nb[2] = s1r.nb[1] * (size_t) T;
        s1r.nb[3] = s1r.nb[2];
        ggml_cuda_mul_mat_q(ctx, src0, &s1r, nullptr, dst);
        return true;
    }
    // wide: transformed f16 activations, weights dequantised in row chunks, cuBLAS (f32 accumulate)
    ggml_cuda_pool_alloc<half> xh(ctx.pool(), (size_t) K * T);
    if (has_xf) {
        tern_xform_k<2><<<dim3((unsigned) (K / 1024), (unsigned) T), 256, 0, st>>>(x, (int) K, ldx, xf.signs, xf.hd, xf.nk, xf.rep,
                                                                                    nullptr, nullptr, xh.get(), TQK);
    } else {
        tern_plain_k<2><<<dim3((nb + 3) / 4, (unsigned) T), 128, 0, st>>>(x, (int) K, ldx, nullptr, nullptr, xh.get(), TQK);
    }
    const int64_t chunk = std::max<int64_t>(256, std::min<int64_t>(N, ((int64_t) 64 << 20) / (K * 2)));   // <= 64 MiB of f16
    ggml_cuda_pool_alloc<half> wh(ctx.pool(), (size_t) K * chunk);
    cublasHandle_t hd = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(hd, st));
    const float alpha = 1.0f, beta = 0.0f;
    for (int64_t r0 = 0; r0 < N; r0 += chunk) {
        const int nr = (int) std::min<int64_t>(chunk, N - r0);
        const int64_t n2 = (int64_t) K * nr / 2;
        if (ptq) tern_dequant_rows_k<true><<<(unsigned) ((n2 + 255) / 256), 256, 0, st>>>(W, rb, (int) K, r0, nr, wh.get());
        else     tern_dequant_rows_k<false><<<(unsigned) ((n2 + 255) / 256), 256, 0, st>>>(W, rb, (int) K, r0, nr, wh.get());
        CUBLAS_CHECK(cublasGemmEx(hd, CUBLAS_OP_T, CUBLAS_OP_N, nr, (int) T, (int) K, &alpha,
                                  wh.get(), CUDA_R_16F, (int) K, xh.get(), CUDA_R_16F, (int) K, &beta,
                                  y + r0, CUDA_R_32F, (int) ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
