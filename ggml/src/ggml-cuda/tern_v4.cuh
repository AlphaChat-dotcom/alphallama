// ai6 ternary mat-vec v4 (PTQ1_0): arithmetic trit decode + broadcast activations.
// Needs <cuda_fp16.h>, <cstdint> first.
//
// Decode: a weight word holds bytes k..k+3. Even bytes (k, k+2) and odd bytes (k+1, k+3) sit in 16-bit lanes after
// masking with 0x00ff00ff, so q_n = 3^n * byte mod 256 is one IMUL + AND per lane pair, and trit_n = (3 q_n) >> 8 lands
// in the high byte of each 16-bit lane. R_n = ((E_n >> 8) & 0x00ff00ff) | (O_n & 0xff00ff00) holds trit n (0..2) of
// the 4 bytes, ready for dp4a. The -1 offset is folded out with the per-block activation sum: sum (t - 1) a =
// sum t a - sum a.
//
// Activation layout V4 (per 128-block, per column, 36 words): word 5 i + n (i < 6, n < 5) = activations of trit n of
// weight bytes 4 i .. 4 i + 3; words 30 + n (n < 4) = trit n of bytes 24, 25 (qh) and two zero bytes (the d bytes of the
// weight word, whose "trits" must meet zero activations); word 34 = sum of the block's 128 activations (int);
// word 35 = 0. Scales stay in a separate f32 array.
//
// Mapping: a warp covers RW rows (RW = 32 / CG lanes per row group... see below) and walks the row's K in chunks of
// CB blocks; lane l handles row r = l % RW of the warp and chunk group g = l / RW (CG = 32 / RW groups). Lanes of one
// group read the same activation words (broadcast). Each lane loads CB consecutive 28-byte blocks (CB = 8: 224 B,
// 32-byte aligned because every row is a multiple of 32 bytes for nblk % 8 == 0 ... and otherwise still contiguous).
#pragma once

#define TERN_V4_AW 36

__device__ __forceinline__ void tern_v4_word(uint32_t w, int ntr, uint32_t R[5]) {
    uint32_t qe = w & 0x00ff00ffu, qo = (w >> 8) & 0x00ff00ffu;
#pragma unroll
    for (int n = 0; n < 5; ++n) {
        if (n < ntr) {
            const uint32_t E = qe * 3u, O = qo * 3u;          // trit n in bits 8..9 / 24..25 of each 16-bit lane
            R[n] = ((E >> 8) & 0x00ff00ffu) | (O & 0xff00ff00u);
            qe = (qe * 3u) & 0x00ff00ffu;                    // next power: 3^(n+1) * byte mod 256
            qo = (qo * 3u) & 0x00ff00ffu;
        }
    }
}

// grid: ceil(N / RW) / 8 CTAs of 256 threads; RW rows per warp, CB blocks per lane per chunk step.
template <int T, int RW, int CB>
__global__ void __launch_bounds__(256) tern_v4_k(const uint8_t * __restrict__ W, int64_t row_bytes, int K, int N,
                                                 const int * __restrict__ q, const float * __restrict__ s,
                                                 float * __restrict__ y, int64_t ldy) {
    constexpr int CG = 32 / RW;               // chunk groups per warp
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, nblk = K / 128;
    const int r = lane % RW, g = lane / RW;
    const int row = (blockIdx.x * 8 + warp) * RW + r;
    const bool live = row < N;
    const uint8_t * wr = W + (int64_t) (live ? row : 0) * row_bytes;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.f;
    for (int c0 = g * CB; c0 < nblk; c0 += CG * CB) {
#pragma unroll 2
        for (int bb = 0; bb < CB; ++bb) {
            const int b = c0 + bb;
            if (b >= nblk) break;
            const uint32_t * wb = (const uint32_t *) (wr + (int64_t) b * 28);
            uint32_t wv[7];
#pragma unroll
            for (int i = 0; i < 7; ++i) wv[i] = __ldg(wb + i);
            const float d = __half2float(__ushort_as_half((uint16_t) (wv[6] >> 16)));
            int is[T];
#pragma unroll
            for (int t = 0; t < T; ++t) is[t] = 0;
#pragma unroll
            for (int i = 0; i < 7; ++i) {
                uint32_t R[5];
                tern_v4_word(wv[i], i < 6 ? 5 : 4, R);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const int * ab = q + ((int64_t) t * nblk + b) * TERN_V4_AW;
#pragma unroll
                    for (int n = 0; n < 5; ++n) {
                        if (i < 6 || n < 4) is[t] = __dp4a((int) R[n], __ldg(ab + (i < 6 ? 5 * i + n : 30 + n)), is[t]);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int * ab = q + ((int64_t) t * nblk + b) * TERN_V4_AW;
                acc[t] += d * __ldg(s + (int64_t) t * nblk + b) * (float) (is[t] - __ldg(ab + 34));
            }
        }
    }
    // reduce the CG chunk groups of each row (lanes r, r + RW, ...): fixed order, deterministic
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float v = acc[t];
#pragma unroll
        for (int o = RW; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (g == 0 && live) y[(int64_t) t * ldy + row] = v;
    }
}

// slot of element e (0..127) in the V4 activation block (byte offset), or -1 for none
__host__ __device__ inline int tern_v4_slot(int e) {
    int k, n;
    if (e < 80)       { k = e % 16;             n = e / 16; }
    else if (e < 120) { k = 16 + (e - 80) % 8;  n = (e - 80) / 8; }
    else              { k = 24 + (e - 120) % 2; n = (e - 120) / 2; }
    const int i = k / 4, j = k % 4;
    return i < 6 ? 4 * (5 * i + n) + j : 4 * (30 + n) + j;
}

// ---- v5: v3's flattened (row, block) lane mapping + v4's arithmetic decode + activations read straight from global
// memory in a warp-transposed V4 layout: word w of block b of a column sits at
//   col_base + (b >> 5) * (TERN_V4_AW * 32) + w * 32 + (b & 31)
// so the 32 lanes of a warp (consecutive blocks of a row) read 32 consecutive words per activation load.
#define TERN_V5_GW (TERN_V4_AW * 32)

__host__ __device__ inline int64_t tern_v5_colstride(int nblk) { return (int64_t) ((nblk + 31) / 32) * TERN_V5_GW; }

template <int T, int RPW>
__global__ void __launch_bounds__(256) tern_v5_k(const uint8_t * __restrict__ W, int64_t row_bytes, int K, int N,
                                                 const int * __restrict__ q, const float * __restrict__ s,
                                                 float * __restrict__ y, int64_t ldy) {
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, nblk = K / 128;
    const int64_t cs = tern_v5_colstride(nblk);
    const int row0 = (blockIdx.x * 8 + warp) * RPW;
    float acc[RPW][T];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    for (int j = lane; j < RPW * nblk; j += 32) {
        const int r = j / nblk, b = j - r * nblk, row = row0 + r;
        if (row >= N) continue;
        const uint32_t * wb = (const uint32_t *) (W + (int64_t) row * row_bytes + (int64_t) b * 28);
        uint32_t wv[7];
#pragma unroll
        for (int i = 0; i < 7; ++i) wv[i] = __ldg(wb + i);
        const float d = __half2float(__ushort_as_half((uint16_t) (wv[6] >> 16)));
        const int * ab0 = q + (int64_t) (b >> 5) * TERN_V5_GW + (b & 31);
        int is[T];
#pragma unroll
        for (int t = 0; t < T; ++t) is[t] = 0;
#pragma unroll
        for (int i = 0; i < 7; ++i) {
            uint32_t R[5];
            tern_v4_word(wv[i], i < 6 ? 5 : 4, R);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int * ab = ab0 + t * cs;
#pragma unroll
                for (int n = 0; n < 5; ++n)
                    if (i < 6 || n < 4) is[t] = __dp4a((int) R[n], __ldg(ab + (i < 6 ? 5 * i + n : 30 + n) * 32), is[t]);
            }
        }
#pragma unroll
        for (int rr = 0; rr < RPW; ++rr)
            if (rr == r) {
#pragma unroll
                for (int t = 0; t < T; ++t)
                    acc[rr][t] += d * __ldg(s + (int64_t) t * nblk + b) * (float) (is[t] - __ldg(ab0 + t * cs + 34 * 32));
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
            if (lane == 0 && row < N) y[(int64_t) t * ldy + row] = v;
        }
    }
}

// byte address of element e of block b (one column) in the v5 layout; word 34 (block sum) at word index 34
__host__ __device__ inline int64_t tern_v5_byte(int b, int e) {
    const int sl = tern_v4_slot(e);
    return ((int64_t) (b >> 5) * TERN_V5_GW + (int64_t) (sl / 4) * 32 + (b & 31)) * 4 + sl % 4;
}
__host__ __device__ inline int64_t tern_v5_word(int b, int w) { return (int64_t) (b >> 5) * TERN_V5_GW + (int64_t) w * 32 + (b & 31); }

// ---- v6: v5 + register blocking over rows. A warp owns RB rows; lane l takes blocks b = l, l + 32, ... and, for each
// block, the same block of all RB rows: every activation word is loaded once per block and used for RB rows' trits,
// so activation traffic per weight byte drops by RB (v5 at T = 4 was bound by activation loads).
template <int T, int RB>
__global__ void __launch_bounds__(256) tern_v6_k(const uint8_t * __restrict__ W, int64_t row_bytes, int K, int N,
                                                 const int * __restrict__ q, const float * __restrict__ s,
                                                 float * __restrict__ y, int64_t ldy) {
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, nblk = K / 128;
    const int64_t cs = tern_v5_colstride(nblk);
    const int row0 = (blockIdx.x * 8 + warp) * RB;
    float acc[RB][T];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    for (int b = lane; b < nblk; b += 32) {
        const int * ab0 = q + (int64_t) (b >> 5) * TERN_V5_GW + (b & 31);
        int is[RB][T];
#pragma unroll
        for (int r = 0; r < RB; ++r)
#pragma unroll
            for (int t = 0; t < T; ++t) is[r][t] = 0;
        float d[RB];
        uint32_t wv[RB][7];
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const int row = min(row0 + r, N - 1);
            const uint32_t * wb = (const uint32_t *) (W + (int64_t) row * row_bytes + (int64_t) b * 28);
#pragma unroll
            for (int i = 0; i < 7; ++i) wv[r][i] = __ldg(wb + i);
            d[r] = __half2float(__ushort_as_half((uint16_t) (wv[r][6] >> 16)));
        }
#pragma unroll
        for (int i = 0; i < 7; ++i) {
            uint32_t R[RB][5];
#pragma unroll
            for (int r = 0; r < RB; ++r) tern_v4_word(wv[r][i], i < 6 ? 5 : 4, R[r]);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int * ab = ab0 + t * cs;
#pragma unroll
                for (int n = 0; n < 5; ++n) {
                    if (i < 6 || n < 4) {
                        const int a = __ldg(ab + (i < 6 ? 5 * i + n : 30 + n) * 32);
#pragma unroll
                        for (int r = 0; r < RB; ++r) is[r][t] = __dp4a((int) R[r][n], a, is[r][t]);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float sc = __ldg(s + (int64_t) t * nblk + b);
            const int   sm = __ldg(ab0 + t * cs + 34 * 32);
#pragma unroll
            for (int r = 0; r < RB; ++r) acc[r][t] += d[r] * sc * (float) (is[r][t] - sm);
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
        const int row = row0 + r;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0 && row < N) y[(int64_t) t * ldy + row] = v;
        }
    }
}

// ---- v7: verify width on int8 tensor cores (mma.sync m16n8k32 s8). A warp owns 16 rows; up to 8 columns.
// The 128 weights of a block are re-ordered (activations identically) so each lane decodes only its own weight words
// straight into A-fragment registers: K' = 4 j + tig (tig = lane % 4); tig 0..2 -> words 2 tig, 2 tig + 1 (trit n of
// word w -> j = (w % 2) * 5 + n), tig 3 -> word 6 (qh bytes, trits n = 0..3 -> j = n; j 4..9 zero). 40 K' groups of 4
// = 5 k-steps of 32. Activations: per block, [K' 0..39][col 0..7] int32 (int8 x4), zero for missing columns / slots;
// the d bytes of word 6 meet zero activations. Trits decoded signed (vsub4), so no sum correction.
#define TERN_V7_KW 40

__device__ __forceinline__ void tern_v7_word(uint32_t w, int ntr, int R[5]) {
    uint32_t qe = w & 0x00ff00ffu, qo = (w >> 8) & 0x00ff00ffu;
#pragma unroll
    for (int n = 0; n < 5; ++n) {
        const uint32_t E = qe * 3u, O = qo * 3u;
        R[n] = n < ntr ? (int) __vsub4(((E >> 8) & 0x00ff00ffu) | (O & 0xff00ff00u), 0x01010101u) : 0;
        qe = E & 0x00ff00ffu;
        qo = O & 0x00ff00ffu;
    }
}

__device__ __forceinline__ void tern_mma_s8(int c[4], const int a[4], const int b[2]) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

// byte offset of element e (0..127) of block b, column col in the v7 activation layout
__host__ __device__ inline int64_t tern_v7_byte(int b, int col, int e) {
    int k, n;
    if (e < 80)       { k = e % 16;             n = e / 16; }
    else if (e < 120) { k = 16 + (e - 80) % 8;  n = (e - 80) / 8; }
    else              { k = 24 + (e - 120) % 2; n = (e - 120) / 2; }
    const int w = k / 4, tig = w < 6 ? w / 2 : 3, j = w < 6 ? (w % 2) * 5 + n : n;
    const int kp = 4 * j + tig;
    return (((int64_t) b * TERN_V7_KW + kp) * 8 + col) * 4 + (k % 4);
}

// grid: ceil(N / (16 * WPB)) CTAs of 32 * WPB threads; y [T][ldy]; q: v7 layout (int words); s [T][nblk]
template <int WPB>
__global__ void __launch_bounds__(32 * WPB) tern_v7_k(const uint8_t * __restrict__ W, int64_t row_bytes, int K, int N,
                                                      int T, const int * __restrict__ q, const float * __restrict__ s,
                                                      float * __restrict__ y, int64_t ldy) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, tig = lane & 3, nblk = K / 128;
    const int row0 = (blockIdx.x * WPB + warp) * 16;
    if (row0 >= N) return;
    const int ra = min(row0 + g, N - 1), rb = min(row0 + g + 8, N - 1);
    const uint8_t * wa = W + (int64_t) ra * row_bytes;
    const uint8_t * wbp = W + (int64_t) rb * row_bytes;
    const int c0 = 2 * tig, c1 = 2 * tig + 1;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int b = 0; b < nblk; ++b) {
        const uint32_t * pa = (const uint32_t *) (wa + (int64_t) b * 28);
        const uint32_t * pb = (const uint32_t *) (wbp + (int64_t) b * 28);
        int Ra[10], Rb[10];
        uint32_t wa6 = 0, wb6 = 0;
        if (tig < 3) {
            tern_v7_word(__ldg(pa + 2 * tig), 5, Ra);     tern_v7_word(__ldg(pa + 2 * tig + 1), 5, Ra + 5);
            tern_v7_word(__ldg(pb + 2 * tig), 5, Rb);     tern_v7_word(__ldg(pb + 2 * tig + 1), 5, Rb + 5);
        } else {
            wa6 = __ldg(pa + 6); wb6 = __ldg(pb + 6);
            tern_v7_word(wa6, 4, Ra); tern_v7_word(wb6, 4, Rb);
#pragma unroll
            for (int j = 5; j < 10; ++j) { Ra[j] = 0; Rb[j] = 0; }
        }
        // block scales of rows g and g + 8 live in word 6 (lane tig 3 of this quad)
        const uint32_t da = __shfl_sync(0xffffffff, wa6, (lane & ~3) | 3), db = __shfl_sync(0xffffffff, wb6, (lane & ~3) | 3);
        const int * qb = q + (int64_t) b * TERN_V7_KW * 8;
        int c[4] = {0, 0, 0, 0};
#pragma unroll
        for (int st = 0; st < 5; ++st) {
            const int a[4] = {Ra[2 * st], Rb[2 * st], Ra[2 * st + 1], Rb[2 * st + 1]};
            const int bf[2] = {__ldg(qb + (8 * st + tig) * 8 + g), __ldg(qb + (8 * st + 4 + tig) * 8 + g)};
            tern_mma_s8(c, a, bf);
        }
        const float fa = __half2float(__ushort_as_half((uint16_t) (da >> 16)));
        const float fb = __half2float(__ushort_as_half((uint16_t) (db >> 16)));
        const float s0 = c0 < T ? __ldg(s + (int64_t) c0 * nblk + b) : 0.f;
        const float s1 = c1 < T ? __ldg(s + (int64_t) c1 * nblk + b) : 0.f;
        acc[0] += fa * s0 * (float) c[0];
        acc[1] += fa * s1 * (float) c[1];
        acc[2] += fb * s0 * (float) c[2];
        acc[3] += fb * s1 * (float) c[3];
    }
    if (row0 + g < N) {
        if (c0 < T) y[(int64_t) c0 * ldy + row0 + g] = acc[0];
        if (c1 < T) y[(int64_t) c1 * ldy + row0 + g] = acc[1];
    }
    if (row0 + g + 8 < N) {
        if (c0 < T) y[(int64_t) c0 * ldy + row0 + g + 8] = acc[2];
        if (c1 < T) y[(int64_t) c1 * ldy + row0 + g + 8] = acc[3];
    }
}

// ---- v8: v7's tensor-core block step with split-K across KS warps of one CTA (same 16 rows) and UNR blocks per
// iteration with all weight words loaded before any decode (more loads in flight). Partial sums reduced in smem.
template <int KS, int UNR>
__global__ void __launch_bounds__(32 * KS) tern_v8_k(const uint8_t * __restrict__ W, int64_t row_bytes, int K, int N,
                                                     int T, const int * __restrict__ q, const float * __restrict__ s,
                                                     float * __restrict__ y, int64_t ldy) {
    __shared__ float red[KS][32][4];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, tig = lane & 3, nblk = K / 128;
    const int row0 = blockIdx.x * 16;
    const int ra = min(row0 + g, N - 1), rb = min(row0 + g + 8, N - 1);
    const uint8_t * wa = W + (int64_t) ra * row_bytes;
    const uint8_t * wbp = W + (int64_t) rb * row_bytes;
    const int c0 = 2 * tig, c1 = 2 * tig + 1;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int b0 = warp * UNR; b0 < nblk; b0 += KS * UNR) {
        uint32_t xa[UNR][2], xb[UNR][2];
#pragma unroll
        for (int u = 0; u < UNR; ++u) {
            const int b = min(b0 + u, nblk - 1);
            const uint32_t * pa = (const uint32_t *) (wa + (int64_t) b * 28);
            const uint32_t * pb = (const uint32_t *) (wbp + (int64_t) b * 28);
            if (tig < 3) { xa[u][0] = __ldg(pa + 2 * tig); xa[u][1] = __ldg(pa + 2 * tig + 1);
                           xb[u][0] = __ldg(pb + 2 * tig); xb[u][1] = __ldg(pb + 2 * tig + 1); }
            else         { xa[u][0] = __ldg(pa + 6); xa[u][1] = 0; xb[u][0] = __ldg(pb + 6); xb[u][1] = 0; }
        }
#pragma unroll
        for (int u = 0; u < UNR; ++u) {
            const int b = b0 + u;
            if (b >= nblk) break;
            int Ra[10], Rb[10];
            if (tig < 3) {
                tern_v7_word(xa[u][0], 5, Ra); tern_v7_word(xa[u][1], 5, Ra + 5);
                tern_v7_word(xb[u][0], 5, Rb); tern_v7_word(xb[u][1], 5, Rb + 5);
            } else {
                tern_v7_word(xa[u][0], 4, Ra); tern_v7_word(xb[u][0], 4, Rb);
#pragma unroll
                for (int j = 5; j < 10; ++j) { Ra[j] = 0; Rb[j] = 0; }
            }
            const uint32_t da = __shfl_sync(0xffffffff, xa[u][0], (lane & ~3) | 3);
            const uint32_t db = __shfl_sync(0xffffffff, xb[u][0], (lane & ~3) | 3);
            const int * qb = q + (int64_t) b * TERN_V7_KW * 8;
            int c[4] = {0, 0, 0, 0};
#pragma unroll
            for (int st = 0; st < 5; ++st) {
                const int a[4] = {Ra[2 * st], Rb[2 * st], Ra[2 * st + 1], Rb[2 * st + 1]};
                const int bf[2] = {__ldg(qb + (8 * st + tig) * 8 + g), __ldg(qb + (8 * st + 4 + tig) * 8 + g)};
                tern_mma_s8(c, a, bf);
            }
            const float fa = __half2float(__ushort_as_half((uint16_t) (da >> 16)));
            const float fb = __half2float(__ushort_as_half((uint16_t) (db >> 16)));
            const float s0 = c0 < T ? __ldg(s + (int64_t) c0 * nblk + b) : 0.f;
            const float s1 = c1 < T ? __ldg(s + (int64_t) c1 * nblk + b) : 0.f;
            acc[0] += fa * s0 * (float) c[0];
            acc[1] += fa * s1 * (float) c[1];
            acc[2] += fb * s0 * (float) c[2];
            acc[3] += fb * s1 * (float) c[3];
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) red[warp][lane][i] = acc[i];
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int w = 1; w < KS; ++w)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] += red[w][lane][i];
    if (row0 + g < N) {
        if (c0 < T) y[(int64_t) c0 * ldy + row0 + g] = acc[0];
        if (c1 < T) y[(int64_t) c1 * ldy + row0 + g] = acc[1];
    }
    if (row0 + g + 8 < N) {
        if (c0 < T) y[(int64_t) c0 * ldy + row0 + g + 8] = acc[2];
        if (c1 < T) y[(int64_t) c1 * ldy + row0 + g + 8] = acc[3];
    }
}
