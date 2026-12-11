// ai6 ternary mat-vec kernels v2 / v3 (PTQ1_0), shared by the prototype bench and the fork's tern.cu.
// Needs before inclusion: <cuda_fp16.h>, <cstdint>.
//
// Activation layout (PTQ order + 16 B pad = 36 words per 128-block, per column): words 0..25 = the 4-trit groups of
// weight bytes 0..25, words 26..31 = the fifth trits of bytes 0..23 (byte 104 + k), words 32..35 = 0.
// LUT: uint2 per byte value: .x = trits 0..3 as int8 x4, .y low byte = trit 4.
#pragma once

#define TERN_AW 36

// v2: lane per weight word. grid N / ROWS, 256 threads (8 warps), warp w does rows w, w+8, ...
template <int T, int ROWS>
__global__ void __launch_bounds__(256) tern_v2_k(const uint8_t * __restrict__ W, int64_t row_bytes, int K, int N,
                                                 const int8_t * __restrict__ q, const float * __restrict__ s,
                                                 const uint2 * __restrict__ glut, float * __restrict__ y, int64_t ldy, int KT) {
    extern __shared__ __align__(16) unsigned char smem[];
    uint2 * lut = (uint2 *) smem;
    int *   act = (int *) (smem + 2048);
    float * sc  = (float *) (smem + 2048 + (size_t) T * KT * TERN_AW * 4);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, nblk = K / 128;
    lut[tid] = glut[tid];
    const int row0 = blockIdx.x * ROWS;
    constexpr int RPW = ROWS / 8;
    float acc[RPW][T];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    for (int b0 = 0; b0 < nblk; b0 += KT) {
        const int kt = min(KT, nblk - b0);
        __syncthreads();
        for (int i = tid; i < T * kt * (TERN_AW / 4); i += 256) {
            const int t = i / (kt * (TERN_AW / 4)), r = i % (kt * (TERN_AW / 4));
            ((int4 *) act)[t * KT * (TERN_AW / 4) + r] = ((const int4 *) q)[((size_t) t * nblk + b0) * (TERN_AW / 4) + r];
        }
        for (int i = tid; i < T * kt; i += 256) { const int t = i / kt, b = i % kt; sc[t * KT + b] = s[(size_t) t * nblk + b0 + b]; }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const int row = row0 + warp + 8 * r;
            if (row >= N) continue;
            const uint32_t * wr = (const uint32_t *) (W + (size_t) row * row_bytes) + (size_t) b0 * 7;
            for (int w = lane; w < kt * 7; w += 32) {
                const int b = w / 7, i = w - 7 * b;
                const uint32_t wv = __ldg(wr + w);
                const uint32_t dw = i == 6 ? wv : __ldg(wr + 7 * b + 6);
                const float d = __half2float(__ushort_as_half((uint16_t) (dw >> 16)));
                const uint2 l0 = lut[wv & 0xff], l1 = lut[(wv >> 8) & 0xff];
                uint2 l2 = make_uint2(0, 0), l3 = make_uint2(0, 0);
                if (i < 6) { l2 = lut[(wv >> 16) & 0xff]; l3 = lut[wv >> 24]; }
                const int five = (int) __byte_perm(__byte_perm(l0.y, l1.y, 0x0040), __byte_perm(l2.y, l3.y, 0x0040), 0x5410);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const int * ab = act + (t * KT + b) * TERN_AW;
                    const int4 a = *(const int4 *) (ab + 4 * i);
                    int is = __dp4a((int) l0.x, a.x, 0);
                    is = __dp4a((int) l1.x, a.y, is);
                    if (i < 6) {
                        is = __dp4a((int) l2.x, a.z, is);
                        is = __dp4a((int) l3.x, a.w, is);
                        is = __dp4a(five, ab[26 + i], is);
                    }
                    acc[r][t] += d * sc[t * KT + b] * (float) is;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int row = row0 + warp + 8 * r;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0 && row < N) y[(size_t) t * ldy + row] = v;
        }
    }
}

// v3: lane per (row, block) item over a flattened [RPW rows x kt blocks] space per warp; int sum per block, one float
// FMA per block per column. grid N / (8 * RPW), 256 threads.
template <int T, int RPW>
__global__ void __launch_bounds__(256) tern_v3_k(const uint8_t * __restrict__ W, int64_t row_bytes, int K, int N,
                                                 const int8_t * __restrict__ q, const float * __restrict__ s,
                                                 const uint2 * __restrict__ glut, float * __restrict__ y, int64_t ldy, int KT) {
    extern __shared__ __align__(16) unsigned char smem[];
    uint2 * lut = (uint2 *) smem;
    int *   act = (int *) (smem + 2048);
    float * sc  = (float *) (smem + 2048 + (size_t) T * KT * TERN_AW * 4);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, nblk = K / 128;
    lut[tid] = glut[tid];
    const int row0 = (blockIdx.x * 8 + warp) * RPW;
    float acc[RPW][T];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    for (int b0 = 0; b0 < nblk; b0 += KT) {
        const int kt = min(KT, nblk - b0);
        __syncthreads();
        for (int i = tid; i < T * kt * (TERN_AW / 4); i += 256) {
            const int t = i / (kt * (TERN_AW / 4)), r = i % (kt * (TERN_AW / 4));
            ((int4 *) act)[t * KT * (TERN_AW / 4) + r] = ((const int4 *) q)[((size_t) t * nblk + b0) * (TERN_AW / 4) + r];
        }
        for (int i = tid; i < T * kt; i += 256) { const int t = i / kt, b = i % kt; sc[t * KT + b] = s[(size_t) t * nblk + b0 + b]; }
        __syncthreads();
        for (int j = lane; j < RPW * kt; j += 32) {
            const int r = j / kt, b = j - r * kt, row = row0 + r;
            if (row >= N) continue;
            const uint32_t * wb = (const uint32_t *) (W + (size_t) row * row_bytes + (size_t) (b0 + b) * 28);
            uint32_t wv[7];
#pragma unroll
            for (int i = 0; i < 7; ++i) wv[i] = __ldg(wb + i);
            const float d = __half2float(__ushort_as_half((uint16_t) (wv[6] >> 16)));
            int is[T];
#pragma unroll
            for (int t = 0; t < T; ++t) is[t] = 0;
#pragma unroll
            for (int i = 0; i < 7; ++i) {
                const uint2 l0 = lut[wv[i] & 0xff], l1 = lut[(wv[i] >> 8) & 0xff];
                uint2 l2 = make_uint2(0, 0), l3 = make_uint2(0, 0);
                if (i < 6) { l2 = lut[(wv[i] >> 16) & 0xff]; l3 = lut[wv[i] >> 24]; }
                const int five = (int) __byte_perm(__byte_perm(l0.y, l1.y, 0x0040), __byte_perm(l2.y, l3.y, 0x0040), 0x5410);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const int * ab = act + (t * KT + b) * TERN_AW;
                    const int4 a = *(const int4 *) (ab + 4 * i);
                    is[t] = __dp4a((int) l0.x, a.x, is[t]);
                    is[t] = __dp4a((int) l1.x, a.y, is[t]);
                    if (i < 6) {
                        is[t] = __dp4a((int) l2.x, a.z, is[t]);
                        is[t] = __dp4a((int) l3.x, a.w, is[t]);
                        is[t] = __dp4a(five, ab[26 + i], is[t]);
                    }
                }
            }
#pragma unroll
            for (int rr = 0; rr < RPW; ++rr)
                if (rr == r) {
#pragma unroll
                    for (int t = 0; t < T; ++t) acc[rr][t] += d * sc[t * KT + b] * (float) is[t];
                }
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int row = row0 + r;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0 && row < N) y[(size_t) t * ldy + row] = v;
        }
    }
}

// shared memory for a K tile of kt blocks and T columns
inline size_t tern_smem(int T, int kt) { return 2048 + (size_t) T * kt * TERN_AW * 4 + (size_t) T * kt * 4; }
inline int tern_kt(int T, int nblk) { int kt = nblk; while (tern_smem(T, kt) > 96 * 1024) kt = (kt + 1) / 2; return kt; }
