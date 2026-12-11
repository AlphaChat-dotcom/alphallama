#include "getrows.cuh"
#include "dequantize.cuh"
#include "convert.cuh"

template<int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static __global__ void k_get_rows(
        const void * __restrict__ src0, const int32_t * __restrict__ src1, dst_t * __restrict__ dst,
        const int64_t ne00, /*const int64_t ne01, const int64_t ne02, const int64_t ne03,*/
        /*const int64_t ne10,*/ const int64_t ne11, const int64_t ne12, /*const int64_t ne13,*/
        /*const size_t s0,*/ const size_t s1, const size_t s2, const size_t s3,
        /*const size_t nb00,*/ const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t s10, const size_t s11, const size_t s12/*, const size_t s13*/) {

    for (int64_t z = blockIdx.z; z < ne11*ne12; z += gridDim.z) {
        for (int64_t i00 = 2*(blockIdx.y*blockDim.x + threadIdx.x); i00 < ne00; i00 += gridDim.y*blockDim.x) {
            // The x and y dimensions of the grid are swapped because the maximum allowed grid size for x is higher.
            const int i10 =  blockIdx.x;
            const int i11 =  z / ne12; // TODO fastdiv
            const int i12 =  z % ne12;

            const int i01 = src1[i10*s10 + i11*s11 + i12*s12];

            dst_t * dst_row = dst + i10*s1 + i11*s2 + i12*s3;
            const void * src0_row = (const char *) src0 + i01*nb01 + i11*nb02 + i12*nb03;

            const int ib   =  i00/qk;      // block index
            const int iqs  = (i00%qk)/qr;  // quant index
            const int iybs = i00 - i00%qk; // dst block start index
            const int y_offset = qr == 1 ? 1 : qk/2;

            // dequantize
            float2 v;
            dequantize_kernel(src0_row, ib, iqs, v);

            dst_row[iybs + iqs + 0]        = ggml_cuda_cast<dst_t>(v.x);
            dst_row[iybs + iqs + y_offset] = ggml_cuda_cast<dst_t>(v.y);
        }
    }
}

// IQ4_XS rows (QK_K = 256 superblocks): one warp per superblock, 8 values per lane; same arithmetic as
// dequantize_row_iq4_xs (scale ls = 6 bits from scales_l/scales_h, value = d*(ls-32)*kvalues_iq4nl[nibble])
template<typename dst_t>
static __global__ void k_get_rows_iq4_xs(
        const void * __restrict__ src0, const int32_t * __restrict__ src1, dst_t * __restrict__ dst,
        const int64_t ne00, const int64_t ne11, const int64_t ne12,
        const size_t s1, const size_t s2, const size_t s3,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t s10, const size_t s11, const size_t s12) {
    const int64_t nsb = ne00 / QK_K;
    for (int64_t z = blockIdx.z; z < ne11*ne12; z += gridDim.z) {
        const int i10 = blockIdx.x;
        const int i11 = z / ne12;
        const int i12 = z % ne12;
        const int i01 = src1[i10*s10 + i11*s11 + i12*s12];
        dst_t * dst_row = dst + i10*s1 + i11*s2 + i12*s3;
        const block_iq4_xs * row = (const block_iq4_xs *) ((const char *) src0 + i01*nb01 + i11*nb02 + i12*nb03);
        for (int64_t ib = blockIdx.y*blockDim.y + threadIdx.y; ib < nsb; ib += gridDim.y*blockDim.y) {
            const block_iq4_xs & b = row[ib];
            const int lane = threadIdx.x;         // 32 lanes: sub-block (32 values) = lane/4, 8 values per lane
            const int sb   = lane / 4;            // 0..7
            const int part = lane % 4;            // which 4 bytes of the sub-block's 16 quant bytes
            const int ls = ((b.scales_l[sb/2] >> 4*(sb%2)) & 0xf) | (((b.scales_h >> 2*sb) & 3) << 4);
            const float dl = __half2float(b.d) * (ls - 32);
            const uint8_t * qs = b.qs + 16*sb + 4*part;
            dst_t * y = dst_row + ib*QK_K + 32*sb + 4*part;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                y[j]      = ggml_cuda_cast<dst_t>(dl * kvalues_iq4nl[qs[j] & 0xf]);
                y[j + 16] = ggml_cuda_cast<dst_t>(dl * kvalues_iq4nl[qs[j] >>  4]);
            }
        }
    }
}

template<typename src0_t, typename dst_t>
static __global__ void k_get_rows_float(
        const src0_t * __restrict__ src0, const int32_t * __restrict__ src1, dst_t * __restrict__ dst,
        const int64_t ne00, /*const int64_t ne01, const int64_t ne02, const int64_t ne03,*/
        /*const int64_t ne10,*/ const int64_t ne11, const int64_t ne12, /*const int64_t ne13,*/
        /*const size_t s0,*/ const size_t s1, const size_t s2, const size_t s3,
        /*const size_t nb00,*/ const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t s10, const size_t s11, const size_t s12/*, const size_t s13*/) {

    for (int64_t z = blockIdx.z; z < ne11*ne12; z += gridDim.z) {
        for (int64_t i00 = blockIdx.y*blockDim.x + threadIdx.x; i00 < ne00; i00 += gridDim.y*blockDim.x) {
            // The x and y dimensions of the grid are swapped because the maximum allowed grid size for x is higher.
            const int i10 = blockIdx.x;
            const int i11 = z / ne12; // TODO fastdiv
            const int i12 = z % ne12;

            if (i00 >= ne00) {
                return;
            }

            const int i01 = src1[i10*s10 + i11*s11 + i12*s12];

            dst_t * dst_row = dst + i10*s1 + i11*s2 + i12*s3;
            const src0_t * src0_row = (const src0_t *)((const char *) src0 + i01*nb01 + i11*nb02 + i12*nb03);

            dst_row[i00] = ggml_cuda_cast<dst_t>(src0_row[i00]);
        }
    }
}

// IQ3_S rows (QK_K = 256 superblocks; qwen4exp token_embd): one warp per superblock, 8 values per lane, the same
// arithmetic as dequantize_block_iq3_s (lane = 8*il + ib: sub-block ib, quarter il; d*(1 + 2*scale) * grid * sign)
template<typename dst_t>
static __global__ void k_get_rows_iq3_s(
        const void * __restrict__ src0, const int32_t * __restrict__ src1, dst_t * __restrict__ dst,
        const int64_t ne00, const int64_t ne11, const int64_t ne12,
        const size_t s1, const size_t s2, const size_t s3,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t s10, const size_t s11, const size_t s12) {
    const int64_t nsb = ne00 / QK_K;
    for (int64_t z = blockIdx.z; z < ne11*ne12; z += gridDim.z) {
        const int i10 = blockIdx.x;
        const int i11 = z / ne12;
        const int i12 = z % ne12;
        const int i01 = src1[i10*s10 + i11*s11 + i12*s12];
        dst_t * dst_row = dst + i10*s1 + i11*s2 + i12*s3;
        const block_iq3_s * row = (const block_iq3_s *) ((const char *) src0 + i01*nb01 + i11*nb02 + i12*nb03);
        for (int64_t i = blockIdx.y*blockDim.y + threadIdx.y; i < nsb; i += gridDim.y*blockDim.y) {
            const block_iq3_s & x = row[i];
            const int il = threadIdx.x / 8;   // 0..3
            const int ib = threadIdx.x % 8;   // 0..7
            dst_t * y = dst_row + i*QK_K + 32*ib + 8*il;
            const uint8_t * qs = x.qs + 8*ib;
            const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*il+0] | ((x.qh[ib] << (8-2*il)) & 256)));
            const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*il+1] | ((x.qh[ib] << (7-2*il)) & 256)));
            const float d = (float)x.d * (1 + 2*((x.scales[ib/2] >> 4*(ib%2)) & 0xf));
            const uint8_t signs = x.signs[4*ib + il];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                y[j+0] = ggml_cuda_cast<dst_t>(d * grid1[j] * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f));
                y[j+4] = ggml_cuda_cast<dst_t>(d * grid2[j] * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f));
            }
        }
    }
}

template<typename grad_t, typename dst_t>
static __global__ void k_get_rows_back_float(
        const grad_t * __restrict__ grad, const int32_t * __restrict__ rows, dst_t * __restrict__ dst, const int64_t ncols, const int64_t nrows_grad) {
    const int col = blockIdx.x*blockDim.x + threadIdx.x;

    if (col >= ncols) {
        return;
    }

    const int dst_row = blockIdx.y*blockDim.y + threadIdx.y;

    float sum = 0.0f;

    for (int64_t i = 0; i < nrows_grad; ++i) {
        if (rows[i] != dst_row) {
            continue;
        }
        sum += grad[i*ncols + col];
    }

    dst[dst_row*ncols + col] = sum;
}

template<int qk, int qr, dequantize_kernel_t dq, typename dst_t>
static void get_rows_cuda_q(
        const void * src0_d, const int32_t * src1_d, dst_t * dst_d,
        const int64_t ne00, const size_t nb01, const size_t nb02, const size_t nb03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {
    const dim3 block_dims(CUDA_GET_ROWS_BLOCK_SIZE, 1, 1);
    const int block_num_y = (ne00 + 2*CUDA_GET_ROWS_BLOCK_SIZE - 1) / (2*CUDA_GET_ROWS_BLOCK_SIZE);
    const dim3 block_nums(ne10, MIN(block_num_y, UINT16_MAX), MIN(ne11*ne12, UINT16_MAX));

    // strides in elements
    // const size_t s0 = nb0 / sizeof(dst_t);
    const size_t s1 = nb1 / sizeof(dst_t);
    const size_t s2 = nb2 / sizeof(dst_t);
    const size_t s3 = nb3 / sizeof(dst_t);

    const size_t s10 = nb10 / sizeof(int32_t);
    const size_t s11 = nb11 / sizeof(int32_t);
    const size_t s12 = nb12 / sizeof(int32_t);
    // const size_t s13 = nb13 / sizeof(int32_t);

    GGML_ASSERT(ne00 % 2 == 0);

    k_get_rows<qk, qr, dq><<<block_nums, block_dims, 0, stream>>>(
        src0_d, src1_d, dst_d,
        ne00, /*ne01, ne02, ne03,*/
        /*ne10,*/ ne11, ne12, /*ne13,*/
        /* s0,*/ s1, s2, s3,
        /* nb00,*/ nb01, nb02, nb03,
        s10, s11, s12/*, s13*/);
}

// ALPHA: F16 rows into F16 rows, a multiple of 8 halves long, 16-byte aligned: one warp per row, uint4 copies (ai4's
// gathered-attention K)
static __global__ void k_get_rows_f16_vec(
        const char * __restrict__ src0, const int32_t * __restrict__ src1, char * __restrict__ dst,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t n16,
        const size_t nb1, const size_t nb2, const size_t nb3,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t s10, const size_t s11, const size_t s12) {
    const int64_t row = (int64_t) blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    const int lane = threadIdx.x % WARP_SIZE;
    const int64_t nrows = ne10*ne11*ne12;
    if (row >= nrows) {
        return;
    }
    const int64_t i12 = row / (ne10*ne11);
    const int64_t i11 = (row - i12*ne10*ne11) / ne10;
    const int64_t i10 = row - i12*ne10*ne11 - i11*ne10;
    const int i01 = src1[i10*s10 + i11*s11 + i12*s12];
    const uint4 * s4 = (const uint4 *) (src0 + i01*nb01 + i11*nb02 + i12*nb03);
    uint4 * d4 = (uint4 *) (dst + i10*nb1 + i11*nb2 + i12*nb3);
    for (int64_t j = lane; j < n16; j += WARP_SIZE) {
        d4[j] = s4[j];
    }
}

// ALPHA: rows of a single element (the gathered-attention mask, ai4): one thread per row instead of a 256-thread block
template<typename src0_t, typename dst_t>
static __global__ void k_get_rows_scalar(
        const src0_t * __restrict__ src0, const int32_t * __restrict__ src1, dst_t * __restrict__ dst,
        const int64_t ne10, const int64_t ne11, const int64_t ne12,
        const size_t s1, const size_t s2, const size_t s3,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t s10, const size_t s11, const size_t s12) {
    const int64_t i10 = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i10 >= ne10) {
        return;
    }
    for (int64_t z = blockIdx.y; z < ne11*ne12; z += gridDim.y) {
        const int64_t i11 = z / ne12;
        const int64_t i12 = z % ne12;
        const int i01 = src1[i10*s10 + i11*s11 + i12*s12];
        const src0_t * src0_row = (const src0_t *)((const char *) src0 + i01*nb01 + i11*nb02 + i12*nb03);
        dst[i10*s1 + i11*s2 + i12*s3] = ggml_cuda_cast<dst_t>(src0_row[0]);
    }
}

template<typename src0_t, typename dst_t>
static void get_rows_cuda_float(
        const src0_t * src0_d, const int32_t * src1_d, dst_t * dst_d,
        const int64_t ne00, const size_t nb01, const size_t nb02, const size_t nb03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {
    const dim3 block_dims(CUDA_GET_ROWS_BLOCK_SIZE, 1, 1);
    const int block_num_y = (ne00 + CUDA_GET_ROWS_BLOCK_SIZE - 1) / CUDA_GET_ROWS_BLOCK_SIZE;
    const dim3 block_nums(ne10, MIN(block_num_y, UINT16_MAX), MIN(ne11*ne12, UINT16_MAX));

    // strides in elements
    // const size_t s0 = nb0 / sizeof(dst_t);
    const size_t s1 = nb1 / sizeof(dst_t);
    const size_t s2 = nb2 / sizeof(dst_t);
    const size_t s3 = nb3 / sizeof(dst_t);

    const size_t s10 = nb10 / sizeof(int32_t);
    const size_t s11 = nb11 / sizeof(int32_t);
    const size_t s12 = nb12 / sizeof(int32_t);
    // const size_t s13 = nb13 / sizeof(int32_t);

    if (ne00 == 1) {
        const dim3 grid_s((unsigned) ((ne10 + 255) / 256), (unsigned) MIN(ne11*ne12, (int64_t) UINT16_MAX), 1);
        k_get_rows_scalar<<<grid_s, 256, 0, stream>>>(src0_d, src1_d, dst_d, ne10, ne11, ne12, s1, s2, s3,
            nb01, nb02, nb03, s10, s11, s12);
        return;
    }

    k_get_rows_float<<<block_nums, block_dims, 0, stream>>>(
        src0_d, src1_d, dst_d,
        ne00, /*ne01, ne02, ne03,*/
        /*ne10,*/ ne11, ne12, /*ne13,*/
        /* s0,*/ s1, s2, s3,
        /* nb00,*/ nb01, nb02, nb03,
        s10, s11, s12/*, s13*/);
}

template <typename dst_t>
static void ggml_cuda_get_rows_switch_src0_type(
        const void * src0_d, const ggml_type src0_type, const int32_t * src1_d, dst_t * dst_d,
        const int64_t ne00, const size_t nb01, const size_t nb02, const size_t nb03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {
    switch (src0_type) {
        case GGML_TYPE_PTQ1_0:   // [ALPHA_TERN]
            get_rows_cuda_q<128, 1, dequantize_ptq1_0>(src0_d, src1_d, dst_d,
                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_PQ2_0:    // [ALPHA_TERN]
            get_rows_cuda_q<128, 1, dequantize_pq2_0>(src0_d, src1_d, dst_d,
                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_F16:
            get_rows_cuda_float((const half *) src0_d, src1_d, dst_d,
                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_F32:
            get_rows_cuda_float((const float *) src0_d, src1_d, dst_d,
                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_I32:
            get_rows_cuda_float((const int32_t *) src0_d, src1_d, dst_d,
                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_BF16:
            get_rows_cuda_float((const nv_bfloat16 *) src0_d, src1_d, dst_d,
                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_Q1_0:
            get_rows_cuda_q<QK1_0, QR1_0, dequantize_q1_0>(src0_d, src1_d, dst_d,
                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_Q2_0:
            get_rows_cuda_q<QK2_0, QR2_0, dequantize_q2_0>(src0_d, src1_d, dst_d,
                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_Q4_0:
            get_rows_cuda_q<QK4_0, QR4_0, dequantize_q4_0>(src0_d, src1_d, dst_d,
                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_Q4_1:
            get_rows_cuda_q<QK4_1, QR4_1, dequantize_q4_1>(src0_d, src1_d, dst_d,
                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_Q5_0:
            get_rows_cuda_q<QK5_0, QR5_0, dequantize_q5_0>(src0_d, src1_d, dst_d,
                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_Q5_1:
            get_rows_cuda_q<QK5_1, QR5_1, dequantize_q5_1>(src0_d, src1_d, dst_d,
                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_Q8_0:
            get_rows_cuda_q<QK8_0, QR8_0, dequantize_q8_0>(src0_d, src1_d, dst_d,
                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_IQ4_XS: {
            // GPU-side embedding gather for the device-chained MTP drafts (token_embd is IQ4_XS)
            GGML_ASSERT(ne00 % QK_K == 0);
            const dim3 block_dims(32, 4, 1);
            const int64_t nsb = ne00 / QK_K;
            const dim3 block_nums(ne10, MIN((nsb + 3) / 4, (int64_t) UINT16_MAX), MIN(ne11*ne12, (int64_t) UINT16_MAX));
            k_get_rows_iq4_xs<<<block_nums, block_dims, 0, stream>>>(src0_d, src1_d, dst_d, ne00, ne11, ne12,
                nb1 / sizeof(dst_t), nb2 / sizeof(dst_t), nb3 / sizeof(dst_t), nb01, nb02, nb03,
                nb10 / sizeof(int32_t), nb11 / sizeof(int32_t), nb12 / sizeof(int32_t));
            break;
        }
        case GGML_TYPE_IQ3_S: {   // token_embd gathered on the device (qwen4exp)
            GGML_ASSERT(ne00 % QK_K == 0);
            const dim3 block_dims(32, 4, 1);
            const int64_t nsb = ne00 / QK_K;
            const dim3 block_nums(ne10, MIN((nsb + 3) / 4, (int64_t) UINT16_MAX), MIN(ne11*ne12, (int64_t) UINT16_MAX));
            k_get_rows_iq3_s<<<block_nums, block_dims, 0, stream>>>(src0_d, src1_d, dst_d, ne00, ne11, ne12,
                nb1 / sizeof(dst_t), nb2 / sizeof(dst_t), nb3 / sizeof(dst_t), nb01, nb02, nb03,
                nb10 / sizeof(int32_t), nb11 / sizeof(int32_t), nb12 / sizeof(int32_t));
            break;
        }
        default:
            // TODO: k-quants
            GGML_ABORT("%s: unsupported src0 type: %s\n", __func__, ggml_type_name(src0_type));
            break;
    }
}

void get_rows_cuda(
        const void * src0_d, ggml_type src0_type, const int32_t * src1_d, void * dst_d, ggml_type dst_type,
        int64_t ne00, size_t nb01, size_t nb02, size_t nb03,
        int64_t ne10, int64_t ne11, int64_t ne12, size_t nb10, size_t nb11, size_t nb12,
        size_t nb1, size_t nb2, size_t nb3,
        cudaStream_t stream) {
    switch (dst_type) {
        case GGML_TYPE_F32:
            ggml_cuda_get_rows_switch_src0_type(src0_d, src0_type, src1_d, (float *) dst_d,
                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_I32:
            ggml_cuda_get_rows_switch_src0_type(src0_d, src0_type, src1_d, (int32_t *) dst_d,
                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_get_rows_switch_src0_type(src0_d, src0_type, src1_d, (half *) dst_d,
                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_get_rows_switch_src0_type(src0_d, src0_type, src1_d, (nv_bfloat16 *) dst_d,
                ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
            break;
        default:
            GGML_ABORT("%s: unsupported dst type: %s\n", __func__, ggml_type_name(dst_type));
            break;
    }
}

void ggml_cuda_op_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    cudaStream_t stream = ctx.stream();

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(src1->type == GGML_TYPE_I32);
    GGML_ASSERT(ne13 == 1);

    GGML_ASSERT(src0->nb[0] == ggml_type_size(src0->type));
    GGML_ASSERT(src1->nb[0] == ggml_type_size(src1->type));
    GGML_ASSERT(dst->nb[0]  == ggml_type_size(dst->type));

    // ai4: F16 -> F16 rows of 16-byte multiples with 16-byte aligned strides: warp-per-row vector copy
    if (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16 && (src0->ne[0] % 8) == 0 &&
        ((uintptr_t) src0->data % 16) == 0 && ((uintptr_t) dst->data % 16) == 0 &&
        src0->nb[1] % 16 == 0 && src0->nb[2] % 16 == 0 && src0->nb[3] % 16 == 0 &&
        dst->nb[1] % 16 == 0 && dst->nb[2] % 16 == 0 && dst->nb[3] % 16 == 0) {
        const int64_t nrows = src1->ne[0]*src1->ne[1]*src1->ne[2];
        const int rows_per_block = 8;
        const int64_t nblk = (nrows + rows_per_block - 1) / rows_per_block;
        if (nblk <= INT32_MAX) {
            k_get_rows_f16_vec<<<(unsigned) nblk, rows_per_block*WARP_SIZE, 0, ctx.stream()>>>(
                (const char *) src0->data, (const int32_t *) src1->data, (char *) dst->data,
                src1->ne[0], src1->ne[1], src1->ne[2], src0->ne[0] / 8,
                dst->nb[1], dst->nb[2], dst->nb[3], src0->nb[1], src0->nb[2], src0->nb[3],
                src1->nb[0] / sizeof(int32_t), src1->nb[1] / sizeof(int32_t), src1->nb[2] / sizeof(int32_t));
            return;
        }
    }
    get_rows_cuda(src0->data, src0->type, (const int32_t *) src1->data, dst->data, dst->type,
        ne00, nb01, nb02, nb03, ne10, ne11, ne12, nb10, nb11, nb12, nb1, nb2, nb3, stream);
}

void ggml_cuda_op_get_rows_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // gradients of forward pass output
    const ggml_tensor * src1 = dst->src[1]; // src1 in forward pass

    GGML_TENSOR_BINARY_OP_LOCALS

    const float   * src0_d = (const float   *) src0->data;
    const int32_t * src1_d = (const int32_t *) src1->data;
    float         * dst_d  = (float         *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_I32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(src1));
    GGML_ASSERT(ggml_is_contiguous(dst));

    GGML_ASSERT(ne02*ne03 == 1);
    GGML_ASSERT(ne12*ne13 == 1);
    GGML_ASSERT(ne2*ne3 == 1);

    const dim3 block_dims(CUDA_GET_ROWS_BACK_BLOCK_SIZE, 1, 1);
    const int block_num_x = (ne00 + CUDA_GET_ROWS_BACK_BLOCK_SIZE - 1) / CUDA_GET_ROWS_BACK_BLOCK_SIZE;
    const dim3 block_nums(block_num_x, ne1, 1);

    k_get_rows_back_float<<<block_nums, block_dims, 0, stream>>>(src0_d, src1_d, dst_d, ne00, ne10);
}
