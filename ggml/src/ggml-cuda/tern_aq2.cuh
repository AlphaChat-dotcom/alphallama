#pragma once
// ---- ai6 AQ2: our in-VRAM 2-bit layout for ternary weights (lossless repack of PTQ1_0 or PQ2_0).
// Per row: codes [nblk][32 B] (element e of a block in byte e/4, bits 2*(e%4), value = code - 1, as PQ2_0),
// 32-byte aligned; scales separately as fp16 [N][nblk]. Verify kernel: int8 mma m16n8k32, natural K order, so the
// activation prep is a plain int8 quantise into [blk][kstep 4][half 2][tig 4][col 8] int32.
#include <cuda_fp16.h>
#include <cstdint>

#define AQ2_KW 32   // int32 activation words per (block, column): 128 int8

// 4 two-bit codes (one byte) -> int8 x4 of code - 1
__device__ __forceinline__ int aq2_byte(uint32_t c) {
    uint32_t x = c & 0xffu;
    x = (x | (x << 12)) & 0x000f000fu;   // codes 0,1 -> byte 0 nibble; 2,3 -> byte 2 nibble
    x = (x | (x << 6)) & 0x03030303u;    // one code per byte
    return (int) __vsub4(x, 0x01010101u);
}

__host__ __device__ inline int64_t aq2_act_byte(int b, int col, int e) {
    const int st = e / 32, r = e % 32, h = r / 16, tig = (r % 16) / 4;
    return ((((int64_t) b * 4 + st) * 2 + h) * 4 + tig) * 32 + col * 4 + (e % 4);
}

// codes: [N][nblk][32 B]; sc: [N][nblk] fp16; q: activation layout above; s [T][nblk] f32 scales
template <int KS, int UNR>
__global__ void __launch_bounds__(32 * KS) aq2_v9_k(const uint8_t * __restrict__ codes, const half * __restrict__ sc,
                                                     int K, int N, int T, const int * __restrict__ q,
                                                     const float * __restrict__ s, float * __restrict__ y, int64_t ldy) {
    __shared__ float red[KS][32][4];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, tig = lane & 3, nblk = K / 128;
    const int row0 = blockIdx.x * 16;
    const int ra = min(row0 + g, N - 1), rb = min(row0 + g + 8, N - 1);
    const uint4 * ca = (const uint4 *) (codes + (int64_t) ra * nblk * 32);
    const uint4 * cb = (const uint4 *) (codes + (int64_t) rb * nblk * 32);
    const half * sa = sc + (int64_t) ra * nblk;
    const half * sb = sc + (int64_t) rb * nblk;
    const int c0 = 2 * tig, c1 = 2 * tig + 1;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int b0 = warp * UNR; b0 < nblk; b0 += KS * UNR) {
        uint4 wa[UNR][2], wb[UNR][2];
#pragma unroll
        for (int u = 0; u < UNR; ++u) {
            const int b = min(b0 + u, nblk - 1);
            wa[u][0] = __ldg(ca + 2 * b); wa[u][1] = __ldg(ca + 2 * b + 1);
            wb[u][0] = __ldg(cb + 2 * b); wb[u][1] = __ldg(cb + 2 * b + 1);
        }
#pragma unroll
        for (int u = 0; u < UNR; ++u) {
            const int b = b0 + u;
            if (b >= nblk) break;
            // byte j of the block holds elements 4j..4j+3; k-step st, half h needs byte 8 st + 4 h + tig
            const uint32_t A[8] = {wa[u][0].x, wa[u][0].y, wa[u][0].z, wa[u][0].w, wa[u][1].x, wa[u][1].y, wa[u][1].z, wa[u][1].w};
            const uint32_t B[8] = {wb[u][0].x, wb[u][0].y, wb[u][0].z, wb[u][0].w, wb[u][1].x, wb[u][1].y, wb[u][1].z, wb[u][1].w};
            const int * qb = q + (int64_t) b * 4 * 2 * 4 * 8;
            int c[4] = {0, 0, 0, 0};
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                // byte 8 st + tig is in word 2 st, byte 8 st + 4 + tig in word 2 st + 1, both at byte position tig
                const int a[4] = {aq2_byte(A[2 * st] >> (8 * tig)), aq2_byte(B[2 * st] >> (8 * tig)),
                                  aq2_byte(A[2 * st + 1] >> (8 * tig)), aq2_byte(B[2 * st + 1] >> (8 * tig))};
                const int bf[2] = {__ldg(qb + ((st * 2 + 0) * 4 + tig) * 8 + g), __ldg(qb + ((st * 2 + 1) * 4 + tig) * 8 + g)};
                tern_mma_s8(c, a, bf);
            }
            const float fa = __half2float(sa[b]), fb = __half2float(sb[b]);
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

// one PTQ1_0 block (28 B) -> AQ2 codes (32 B) + scale; lossless
__global__ void aq2_repack_ptq_k(const uint8_t * __restrict__ src, int64_t nblocks, uint8_t * __restrict__ codes,
                                 half * __restrict__ sc) {
    const int64_t ib = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (ib >= nblocks) return;
    const uint8_t * b = src + ib * 28;
    uint8_t out[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) out[i] = 0;
    const int p3[5] = {1, 3, 9, 27, 81};
    for (int k = 0; k < 26; ++k)
        for (int n = 0; n < (k < 24 ? 5 : 4); ++n) {
            const uint8_t qq = (uint8_t) (b[k] * p3[n]);
            const int t = ((uint16_t) qq * 3) >> 8;   // 0..2 = trit, value t - 1
            const int e = k < 16 ? k + 16 * n : k < 24 ? 80 + (k - 16) + 8 * n : 120 + (k - 24) + 2 * n;
            out[e / 4] |= (uint8_t) (t << (2 * (e % 4)));
        }
    uint4 * o = (uint4 *) (codes + ib * 32);
    o[0] = *(const uint4 *) out; o[1] = *(const uint4 *) (out + 16);
    sc[ib] = *(const half *) (b + 26);
}

// ---- AQ2 lane order (v10): inside each 32-byte block the bytes are permuted so lane tig's 8 bytes are contiguous:
// stored byte 8 tig + 2 st + h = natural byte 8 st + 4 h + tig. One 8-byte load per row per block per lane, no
// redundant loads in a quad (v9 had every lane of a quad load the whole block).
__host__ __device__ inline int aq2l_pos(int natural_byte) {
    const int st = natural_byte / 8, h = (natural_byte % 8) / 4, tig = natural_byte % 4;
    return 8 * tig + 2 * st + h;
}

__global__ void aq2l_from_aq2_k(const uint8_t * __restrict__ in, int64_t nblocks, uint8_t * __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nblocks * 32) return;
    const int64_t b = i / 32; const int j = (int) (i % 32);
    out[b * 32 + aq2l_pos(j)] = in[i];
}

template <int KS, int UNR>
__global__ void __launch_bounds__(32 * KS) aq2_v10_k(const uint8_t * __restrict__ codes, const half * __restrict__ sc,
                                                      int K, int N, int T, const int * __restrict__ q,
                                                      const float * __restrict__ s, float * __restrict__ y, int64_t ldy) {
    __shared__ float red[KS][32][4];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, tig = lane & 3, nblk = K / 128;
    const int row0 = blockIdx.x * 16;
    const int ra = min(row0 + g, N - 1), rb = min(row0 + g + 8, N - 1);
    const uint2 * ca = (const uint2 *) (codes + (int64_t) ra * nblk * 32) + tig;
    const uint2 * cb = (const uint2 *) (codes + (int64_t) rb * nblk * 32) + tig;
    const half * sa = sc + (int64_t) ra * nblk;
    const half * sb = sc + (int64_t) rb * nblk;
    const int c0 = 2 * tig, c1 = 2 * tig + 1;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int b0 = warp * UNR; b0 < nblk; b0 += KS * UNR) {
        uint2 wa[UNR], wb[UNR];
        half ha[UNR], hb[UNR];
#pragma unroll
        for (int u = 0; u < UNR; ++u) {
            const int b = min(b0 + u, nblk - 1);
            wa[u] = __ldg(ca + 4 * b); wb[u] = __ldg(cb + 4 * b);
            ha[u] = sa[b]; hb[u] = sb[b];
        }
#pragma unroll
        for (int u = 0; u < UNR; ++u) {
            const int b = b0 + u;
            if (b >= nblk) break;
            const int * qb = q + (int64_t) b * 4 * 2 * 4 * 8;
            int c[4] = {0, 0, 0, 0};
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                const uint32_t xa = st < 2 ? wa[u].x : wa[u].y, xb = st < 2 ? wb[u].x : wb[u].y;
                const int sh = 16 * (st & 1);
                const int a[4] = {aq2_byte(xa >> sh), aq2_byte(xb >> sh), aq2_byte(xa >> (sh + 8)), aq2_byte(xb >> (sh + 8))};
                const int bf[2] = {__ldg(qb + ((st * 2 + 0) * 4 + tig) * 8 + g), __ldg(qb + ((st * 2 + 1) * 4 + tig) * 8 + g)};
                tern_mma_s8(c, a, bf);
            }
            const float fa = __half2float(ha[u]), fb = __half2float(hb[u]);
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

// one PTQ1_0 block (28 B) -> lane-ordered AQ2 codes (32 B) + fp16 scale, in one pass (lossless)
__global__ void aq2l_repack_ptq_k(const uint8_t * __restrict__ src, int64_t nblocks, uint8_t * __restrict__ codes,
                                  half * __restrict__ sc) {
    const int64_t ib = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (ib >= nblocks) return;
    const uint8_t * b = src + ib * 28;
    uint32_t out[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int p3[5] = {1, 3, 9, 27, 81};
    for (int k = 0; k < 26; ++k) {
        const int bk = b[k];
        for (int n = 0; n < (k < 24 ? 5 : 4); ++n) {
            const uint8_t qq = (uint8_t) (bk * p3[n]);
            const uint32_t t = ((uint32_t) qq * 3u) >> 8;
            const int e = k < 16 ? k + 16 * n : k < 24 ? 80 + (k - 16) + 8 * n : 120 + (k - 24) + 2 * n;
            const int pos = aq2l_pos(e / 4);
            out[pos / 4] |= t << (8 * (pos % 4) + 2 * (e % 4));
        }
    }
    uint4 * o = (uint4 *) (codes + ib * 32);
    o[0] = make_uint4(out[0], out[1], out[2], out[3]);
    o[1] = make_uint4(out[4], out[5], out[6], out[7]);
    sc[ib] = *(const half *) (b + 26);
}

// [ALPHA_TERN_AQ2_CHECK] losslessness proof: every weight of every block decoded from PTQ1_0 and from the AQ2 copy,
// counted where they differ (trit or scale bits); atomically summed into *bad
__global__ void aq2l_check_k(const uint8_t * __restrict__ src, int64_t nblocks, const uint8_t * __restrict__ codes,
                             const half * __restrict__ sc, unsigned long long * bad) {
    const int64_t ib = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (ib >= nblocks) return;
    const uint8_t * b = src + ib * 28;
    const uint8_t * c = codes + ib * 32;
    const int p3[5] = {1, 3, 9, 27, 81};
    unsigned n_bad = 0;
    for (int k = 0; k < 26; ++k)
        for (int n = 0; n < (k < 24 ? 5 : 4); ++n) {
            const uint8_t qq = (uint8_t) (b[k] * p3[n]);
            const int t = ((uint16_t) qq * 3) >> 8;
            const int e = k < 16 ? k + 16 * n : k < 24 ? 80 + (k - 16) + 8 * n : 120 + (k - 24) + 2 * n;
            const int code = (c[aq2l_pos(e / 4)] >> (2 * (e % 4))) & 3;
            n_bad += code != t;
        }
    n_bad += *(const uint16_t *) (b + 26) != *(const uint16_t *) (sc + ib);
    if (n_bad) atomicAdd(bad, (unsigned long long) n_bad);
}

// ---- v11: v10 with RT 16-row tiles per warp sharing each activation fragment (activation L2 traffic / RT)
template <int KS, int UNR, int RT>
__global__ void __launch_bounds__(32 * KS) aq2_v11_k(const uint8_t * __restrict__ codes, const half * __restrict__ sc,
                                                      int K, int N, int T, const int * __restrict__ q,
                                                      const float * __restrict__ s, float * __restrict__ y, int64_t ldy) {
    __shared__ float red[KS][RT][32][4];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, tig = lane & 3, nblk = K / 128;
    const int row0 = blockIdx.x * 16 * RT;
    const uint2 * ca[RT]; const uint2 * cb[RT]; const half * sa[RT]; const half * sb[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
        const int ra = min(row0 + 16 * r + g, N - 1), rb = min(row0 + 16 * r + g + 8, N - 1);
        ca[r] = (const uint2 *) (codes + (int64_t) ra * nblk * 32) + tig;
        cb[r] = (const uint2 *) (codes + (int64_t) rb * nblk * 32) + tig;
        sa[r] = sc + (int64_t) ra * nblk;
        sb[r] = sc + (int64_t) rb * nblk;
    }
    const int c0 = 2 * tig, c1 = 2 * tig + 1;
    float acc[RT][4];
#pragma unroll
    for (int r = 0; r < RT; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
    for (int b0 = warp * UNR; b0 < nblk; b0 += KS * UNR) {
        uint2 wa[UNR][RT], wb[UNR][RT];
        half ha[UNR][RT], hb[UNR][RT];
#pragma unroll
        for (int u = 0; u < UNR; ++u) {
            const int b = min(b0 + u, nblk - 1);
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                wa[u][r] = __ldg(ca[r] + 4 * b); wb[u][r] = __ldg(cb[r] + 4 * b);
                ha[u][r] = sa[r][b]; hb[u][r] = sb[r][b];
            }
        }
#pragma unroll
        for (int u = 0; u < UNR; ++u) {
            const int b = b0 + u;
            if (b >= nblk) break;
            const int * qb = q + (int64_t) b * 4 * 2 * 4 * 8;
            int c[RT][4];
#pragma unroll
            for (int r = 0; r < RT; ++r) c[r][0] = c[r][1] = c[r][2] = c[r][3] = 0;
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                const int bf[2] = {__ldg(qb + ((st * 2 + 0) * 4 + tig) * 8 + g), __ldg(qb + ((st * 2 + 1) * 4 + tig) * 8 + g)};
                const int sh = 16 * (st & 1);
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    const uint32_t xa = st < 2 ? wa[u][r].x : wa[u][r].y, xb = st < 2 ? wb[u][r].x : wb[u][r].y;
                    const int a[4] = {aq2_byte(xa >> sh), aq2_byte(xb >> sh), aq2_byte(xa >> (sh + 8)), aq2_byte(xb >> (sh + 8))};
                    tern_mma_s8(c[r], a, bf);
                }
            }
            const float s0 = c0 < T ? __ldg(s + (int64_t) c0 * nblk + b) : 0.f;
            const float s1 = c1 < T ? __ldg(s + (int64_t) c1 * nblk + b) : 0.f;
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                const float fa = __half2float(ha[u][r]), fb = __half2float(hb[u][r]);
                acc[r][0] += fa * s0 * (float) c[r][0];
                acc[r][1] += fa * s1 * (float) c[r][1];
                acc[r][2] += fb * s0 * (float) c[r][2];
                acc[r][3] += fb * s1 * (float) c[r][3];
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[warp][r][lane][i] = acc[r][i];
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int r = 0; r < RT; ++r) {
#pragma unroll
        for (int w = 1; w < KS; ++w)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[r][i] += red[w][r][lane][i];
        const int rg = row0 + 16 * r + g;
        if (rg < N) {
            if (c0 < T) y[(int64_t) c0 * ldy + rg] = acc[r][0];
            if (c1 < T) y[(int64_t) c1 * ldy + rg] = acc[r][1];
        }
        if (rg + 8 < N) {
            if (c0 < T) y[(int64_t) c0 * ldy + rg + 8] = acc[r][2];
            if (c1 < T) y[(int64_t) c1 * ldy + rg + 8] = acc[r][3];
        }
    }
}
