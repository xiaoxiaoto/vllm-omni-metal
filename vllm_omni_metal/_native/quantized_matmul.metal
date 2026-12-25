// SPDX-License-Identifier: Apache-2.0
// Generic Torch-stream Metal affine group-64 W4A16 / W8A16 quantized matrix kernels.
//   - M == 1: 128-byte coalesced simdgroup QMV (4 rows/simd, 2 simds/TG)
//   - M >= 2: simdgroup_float8x8 tiled QMM (BM=8, BN=32, BK=64, 4 simds/TG)
//   - Device-side nonfinite_flag[0] catches any NaN/Inf input or output without per-layer CPU sync.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifndef QMV_ELT
#define QMV_ELT half
#endif

constant constexpr uint kGroupSize = 64;
constant constexpr uint kRowsPerSimd = 4;
constant constexpr uint kSimdsPerTg = 2;
constant constexpr uint kRowsPerTg = kRowsPerSimd * kSimdsPerTg;  // 8

// ---------------------------------------------------------------------------
// Single-token QMV (M == 1)
// ---------------------------------------------------------------------------

kernel void qmv_affine_w4_g64(
    device const QMV_ELT* x [[buffer(0)]],
    device const uint32_t* w_packed [[buffer(1)]],
    device const QMV_ELT* scales [[buffer(2)]],
    device const QMV_ELT* offsets [[buffer(3)]],
    device const QMV_ELT* bias [[buffer(4)]],
    device QMV_ELT* y [[buffer(5)]],
    device uint32_t* nonfinite_flag [[buffer(6)]],
    constant uint32_t& M [[buffer(7)]],
    constant uint32_t& N [[buffer(8)]],
    constant uint32_t& K [[buffer(9)]],
    constant uint32_t& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m = tgid.y;
    const uint sg = tid >> 5;
    const uint lane = tid & 31;
    const uint row_base = tgid.x * kRowsPerTg + sg * kRowsPerSimd;
    if (m >= M || row_base >= N) {
        return;
    }

    const uint num_groups = K / kGroupSize;
    const uint packed_stride = K / 8;
    const bool valid1 = (row_base + 1) < N;
    const bool valid2 = (row_base + 2) < N;
    const bool valid3 = (row_base + 3) < N;

    device const QMV_ELT* x_row = x + size_t(m) * size_t(K);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    bool bad = false;

    for (uint w_idx = lane; w_idx < packed_stride; w_idx += 32) {
        const uint g = w_idx >> 3;
        const uint k_base = w_idx << 3;
        device const vec<QMV_ELT, 4>* xv =
            reinterpret_cast<device const vec<QMV_ELT, 4>*>(x_row + k_base);
        const float4 xa = float4(xv[0]);
        const float4 xb = float4(xv[1]);
        const float sum_x = (xa.x + xa.y) + (xa.z + xa.w) + (xb.x + xb.y) + (xb.z + xb.w);
        if (!isfinite(sum_x)) {
            bad = true;
        }

        {
            const uint n = row_base;
            const uint32_t word = w_packed[size_t(n) * size_t(packed_stride) + w_idx];
            const float s = float(scales[size_t(n) * size_t(num_groups) + g]);
            const float b = float(offsets[size_t(n) * size_t(num_groups) + g]);
            float dq = xa.x * float(word & 0xFu);
            dq = fma(xa.y, float((word >> 4) & 0xFu), dq);
            dq = fma(xa.z, float((word >> 8) & 0xFu), dq);
            dq = fma(xa.w, float((word >> 12) & 0xFu), dq);
            dq = fma(xb.x, float((word >> 16) & 0xFu), dq);
            dq = fma(xb.y, float((word >> 20) & 0xFu), dq);
            dq = fma(xb.z, float((word >> 24) & 0xFu), dq);
            dq = fma(xb.w, float((word >> 28) & 0xFu), dq);
            acc0 += fma(dq, s, sum_x * b);
        }
        if (valid1) {
            const uint n = row_base + 1;
            const uint32_t word = w_packed[size_t(n) * size_t(packed_stride) + w_idx];
            const float s = float(scales[size_t(n) * size_t(num_groups) + g]);
            const float b = float(offsets[size_t(n) * size_t(num_groups) + g]);
            float dq = xa.x * float(word & 0xFu);
            dq = fma(xa.y, float((word >> 4) & 0xFu), dq);
            dq = fma(xa.z, float((word >> 8) & 0xFu), dq);
            dq = fma(xa.w, float((word >> 12) & 0xFu), dq);
            dq = fma(xb.x, float((word >> 16) & 0xFu), dq);
            dq = fma(xb.y, float((word >> 20) & 0xFu), dq);
            dq = fma(xb.z, float((word >> 24) & 0xFu), dq);
            dq = fma(xb.w, float((word >> 28) & 0xFu), dq);
            acc1 += fma(dq, s, sum_x * b);
        }
        if (valid2) {
            const uint n = row_base + 2;
            const uint32_t word = w_packed[size_t(n) * size_t(packed_stride) + w_idx];
            const float s = float(scales[size_t(n) * size_t(num_groups) + g]);
            const float b = float(offsets[size_t(n) * size_t(num_groups) + g]);
            float dq = xa.x * float(word & 0xFu);
            dq = fma(xa.y, float((word >> 4) & 0xFu), dq);
            dq = fma(xa.z, float((word >> 8) & 0xFu), dq);
            dq = fma(xa.w, float((word >> 12) & 0xFu), dq);
            dq = fma(xb.x, float((word >> 16) & 0xFu), dq);
            dq = fma(xb.y, float((word >> 20) & 0xFu), dq);
            dq = fma(xb.z, float((word >> 24) & 0xFu), dq);
            dq = fma(xb.w, float((word >> 28) & 0xFu), dq);
            acc2 += fma(dq, s, sum_x * b);
        }
        if (valid3) {
            const uint n = row_base + 3;
            const uint32_t word = w_packed[size_t(n) * size_t(packed_stride) + w_idx];
            const float s = float(scales[size_t(n) * size_t(num_groups) + g]);
            const float b = float(offsets[size_t(n) * size_t(num_groups) + g]);
            float dq = xa.x * float(word & 0xFu);
            dq = fma(xa.y, float((word >> 4) & 0xFu), dq);
            dq = fma(xa.z, float((word >> 8) & 0xFu), dq);
            dq = fma(xa.w, float((word >> 12) & 0xFu), dq);
            dq = fma(xb.x, float((word >> 16) & 0xFu), dq);
            dq = fma(xb.y, float((word >> 20) & 0xFu), dq);
            dq = fma(xb.z, float((word >> 24) & 0xFu), dq);
            dq = fma(xb.w, float((word >> 28) & 0xFu), dq);
            acc3 += fma(dq, s, sum_x * b);
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (bad) {
        nonfinite_flag[0] = 1u;
    }

    if (lane == 0) {
        device QMV_ELT* y_row = y + size_t(m) * size_t(N) + row_base;
        const float v0 = acc0 + (has_bias ? float(bias[row_base]) : 0.0f);
        const QMV_ELT o0 = QMV_ELT(v0);
        y_row[0] = o0;
        bool out_bad = !isfinite(float(o0));
        if (valid1) {
            const QMV_ELT o1 = QMV_ELT(acc1 + (has_bias ? float(bias[row_base + 1]) : 0.0f));
            y_row[1] = o1;
            out_bad = out_bad || !isfinite(float(o1));
        }
        if (valid2) {
            const QMV_ELT o2 = QMV_ELT(acc2 + (has_bias ? float(bias[row_base + 2]) : 0.0f));
            y_row[2] = o2;
            out_bad = out_bad || !isfinite(float(o2));
        }
        if (valid3) {
            const QMV_ELT o3 = QMV_ELT(acc3 + (has_bias ? float(bias[row_base + 3]) : 0.0f));
            y_row[3] = o3;
            out_bad = out_bad || !isfinite(float(o3));
        }
        if (out_bad) {
            nonfinite_flag[0] = 1u;
        }
    }
}

kernel void qmv_affine_w8_g64(
    device const QMV_ELT* x [[buffer(0)]],
    device const uint32_t* w_packed [[buffer(1)]],
    device const QMV_ELT* scales [[buffer(2)]],
    device const QMV_ELT* offsets [[buffer(3)]],
    device const QMV_ELT* bias [[buffer(4)]],
    device QMV_ELT* y [[buffer(5)]],
    device uint32_t* nonfinite_flag [[buffer(6)]],
    constant uint32_t& M [[buffer(7)]],
    constant uint32_t& N [[buffer(8)]],
    constant uint32_t& K [[buffer(9)]],
    constant uint32_t& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m = tgid.y;
    const uint sg = tid >> 5;
    const uint lane = tid & 31;
    const uint row_base = tgid.x * kRowsPerTg + sg * kRowsPerSimd;
    if (m >= M || row_base >= N) {
        return;
    }

    const uint num_groups = K / kGroupSize;
    const uint packed_stride = K / 4;
    const bool valid1 = (row_base + 1) < N;
    const bool valid2 = (row_base + 2) < N;
    const bool valid3 = (row_base + 3) < N;

    device const QMV_ELT* x_row = x + size_t(m) * size_t(K);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    bool bad = false;

    for (uint w_idx = lane; w_idx < packed_stride; w_idx += 32) {
        const uint g = w_idx >> 4;
        const uint k_base = w_idx << 2;
        const float4 xv =
            float4(*reinterpret_cast<device const vec<QMV_ELT, 4>*>(x_row + k_base));
        const float sum_x = (xv.x + xv.y) + (xv.z + xv.w);
        if (!isfinite(sum_x)) {
            bad = true;
        }

        {
            const uint n = row_base;
            const uint32_t word = w_packed[size_t(n) * size_t(packed_stride) + w_idx];
            const float s = float(scales[size_t(n) * size_t(num_groups) + g]);
            const float b = float(offsets[size_t(n) * size_t(num_groups) + g]);
            float dq = xv.x * float(word & 0xFFu);
            dq = fma(xv.y, float((word >> 8) & 0xFFu), dq);
            dq = fma(xv.z, float((word >> 16) & 0xFFu), dq);
            dq = fma(xv.w, float((word >> 24) & 0xFFu), dq);
            acc0 += fma(dq, s, sum_x * b);
        }
        if (valid1) {
            const uint n = row_base + 1;
            const uint32_t word = w_packed[size_t(n) * size_t(packed_stride) + w_idx];
            const float s = float(scales[size_t(n) * size_t(num_groups) + g]);
            const float b = float(offsets[size_t(n) * size_t(num_groups) + g]);
            float dq = xv.x * float(word & 0xFFu);
            dq = fma(xv.y, float((word >> 8) & 0xFFu), dq);
            dq = fma(xv.z, float((word >> 16) & 0xFFu), dq);
            dq = fma(xv.w, float((word >> 24) & 0xFFu), dq);
            acc1 += fma(dq, s, sum_x * b);
        }
        if (valid2) {
            const uint n = row_base + 2;
            const uint32_t word = w_packed[size_t(n) * size_t(packed_stride) + w_idx];
            const float s = float(scales[size_t(n) * size_t(num_groups) + g]);
            const float b = float(offsets[size_t(n) * size_t(num_groups) + g]);
            float dq = xv.x * float(word & 0xFFu);
            dq = fma(xv.y, float((word >> 8) & 0xFFu), dq);
            dq = fma(xv.z, float((word >> 16) & 0xFFu), dq);
            dq = fma(xv.w, float((word >> 24) & 0xFFu), dq);
            acc2 += fma(dq, s, sum_x * b);
        }
        if (valid3) {
            const uint n = row_base + 3;
            const uint32_t word = w_packed[size_t(n) * size_t(packed_stride) + w_idx];
            const float s = float(scales[size_t(n) * size_t(num_groups) + g]);
            const float b = float(offsets[size_t(n) * size_t(num_groups) + g]);
            float dq = xv.x * float(word & 0xFFu);
            dq = fma(xv.y, float((word >> 8) & 0xFFu), dq);
            dq = fma(xv.z, float((word >> 16) & 0xFFu), dq);
            dq = fma(xv.w, float((word >> 24) & 0xFFu), dq);
            acc3 += fma(dq, s, sum_x * b);
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);
    if (bad) {
        nonfinite_flag[0] = 1u;
    }

    if (lane == 0) {
        device QMV_ELT* y_row = y + size_t(m) * size_t(N) + row_base;
        const QMV_ELT o0 = QMV_ELT(acc0 + (has_bias ? float(bias[row_base]) : 0.0f));
        y_row[0] = o0;
        bool out_bad = !isfinite(float(o0));
        if (valid1) {
            const QMV_ELT o1 = QMV_ELT(acc1 + (has_bias ? float(bias[row_base + 1]) : 0.0f));
            y_row[1] = o1;
            out_bad = out_bad || !isfinite(float(o1));
        }
        if (valid2) {
            const QMV_ELT o2 = QMV_ELT(acc2 + (has_bias ? float(bias[row_base + 2]) : 0.0f));
            y_row[2] = o2;
            out_bad = out_bad || !isfinite(float(o2));
        }
        if (valid3) {
            const QMV_ELT o3 = QMV_ELT(acc3 + (has_bias ? float(bias[row_base + 3]) : 0.0f));
            y_row[3] = o3;
            out_bad = out_bad || !isfinite(float(o3));
        }
        if (out_bad) {
            nonfinite_flag[0] = 1u;
        }
    }
}

// ---------------------------------------------------------------------------
// Batched / Prefill simdgroup_float8x8 QMM (M >= 2)
// Tile: BM = 8, BN = 32, BK = 64 (= 1 affine group), 4 simdgroups = 128 threads.
// Each simdgroup owns one 8x8 output tile -> zero register spilling.
// ---------------------------------------------------------------------------

kernel void qmm_affine_w4_g64(
    device const QMV_ELT* x [[buffer(0)]],
    device const uint32_t* w_packed [[buffer(1)]],
    device const QMV_ELT* scales [[buffer(2)]],
    device const QMV_ELT* offsets [[buffer(3)]],
    device const QMV_ELT* bias [[buffer(4)]],
    device QMV_ELT* y [[buffer(5)]],
    device uint32_t* nonfinite_flag [[buffer(6)]],
    constant uint32_t& M [[buffer(7)]],
    constant uint32_t& N [[buffer(8)]],
    constant uint32_t& K [[buffer(9)]],
    constant uint32_t& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m_base = tgid.y * 8;
    const uint n_base = tgid.x * 32;
    if (m_base >= M || n_base >= N) {
        return;
    }

    const uint sg = tid >> 5;
    const uint num_groups = K / kGroupSize;
    const uint packed_stride = K / 8;

    threadgroup float As[8][64];
    threadgroup float Bs[32][64];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    bool bad = false;

    for (uint g = 0; g < num_groups; ++g) {
        const uint k_base = g * kGroupSize;

        // 128 threads load 8x64 = 512 elements of x (4 elements per thread).
        {
            const uint row = tid >> 4;        // 0..7
            const uint col4 = (tid & 15) * 4; // 0..60
            const uint gm = m_base + row;
            if (gm < M) {
                const float4 xv = float4(
                    *reinterpret_cast<device const vec<QMV_ELT, 4>*>(
                        x + size_t(gm) * size_t(K) + k_base + col4
                    )
                );
                if (!isfinite((xv.x + xv.y) + (xv.z + xv.w))) {
                    bad = true;
                }
                As[row][col4 + 0] = xv.x;
                As[row][col4 + 1] = xv.y;
                As[row][col4 + 2] = xv.z;
                As[row][col4 + 3] = xv.w;
            } else {
                As[row][col4 + 0] = 0.0f;
                As[row][col4 + 1] = 0.0f;
                As[row][col4 + 2] = 0.0f;
                As[row][col4 + 3] = 0.0f;
            }
        }

        // 128 threads load 32x8 = 256 uint32 words of W4 (2 words = 16 elements per thread).
        for (uint step = 0; step < 2; ++step) {
            const uint idx = tid + step * 128;  // 0..255
            const uint r = idx >> 3;            // 0..31
            const uint w_lane = idx & 7;        // 0..7
            const uint gn = n_base + r;
            const uint col = w_lane * 8;
            if (gn < N) {
                const uint32_t word = w_packed[size_t(gn) * size_t(packed_stride) + g * 8 + w_lane];
                const float s = float(scales[size_t(gn) * size_t(num_groups) + g]);
                const float b = float(offsets[size_t(gn) * size_t(num_groups) + g]);
                Bs[r][col + 0] = fma(float(word & 0xFu), s, b);
                Bs[r][col + 1] = fma(float((word >> 4) & 0xFu), s, b);
                Bs[r][col + 2] = fma(float((word >> 8) & 0xFu), s, b);
                Bs[r][col + 3] = fma(float((word >> 12) & 0xFu), s, b);
                Bs[r][col + 4] = fma(float((word >> 16) & 0xFu), s, b);
                Bs[r][col + 5] = fma(float((word >> 20) & 0xFu), s, b);
                Bs[r][col + 6] = fma(float((word >> 24) & 0xFu), s, b);
                Bs[r][col + 7] = fma(float((word >> 28) & 0xFu), s, b);
            } else {
                for (uint j = 0; j < 8; ++j) {
                    Bs[r][col + j] = 0.0f;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 8 steps of 8x8 hardware simdgroup_multiply_accumulate across BK=64.
        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_float8x8 a_mat;
            simdgroup_float8x8 b_mat;
            simdgroup_load(a_mat, &As[0][kk], 64);
            simdgroup_load(b_mat, &Bs[sg * 8][kk], 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a_mat, b_mat, acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store 4x (8x8) tiles into Bs[0..7][0..31] scratch and write back with bounds & finite check.
    threadgroup float* out_tile = &Bs[sg * 8][0];
    simdgroup_store(acc, out_tile, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads write 8x32 = 256 outputs (2 outputs per thread).
    for (uint step = 0; step < 2; ++step) {
        const uint idx = tid + step * 128;  // 0..255
        const uint r_m = idx >> 5;          // 0..7
        const uint r_n = idx & 31;          // 0..31
        const uint gm = m_base + r_m;
        const uint gn = n_base + r_n;
        if (gm < M && gn < N) {
            const uint tile_sg = r_n >> 3;
            const uint local_n = r_n & 7;
            float val = Bs[tile_sg * 8 + r_m][local_n];
            if (has_bias) {
                val += float(bias[gn]);
            }
            const QMV_ELT out_v = QMV_ELT(val);
            y[size_t(gm) * size_t(N) + gn] = out_v;
            if (!isfinite(float(out_v))) {
                bad = true;
            }
        }
    }
    if (bad) {
        nonfinite_flag[0] = 1u;
    }
}


kernel void qmm_affine_w8_g64(
    device const QMV_ELT* x [[buffer(0)]],
    device const uint32_t* w_packed [[buffer(1)]],
    device const QMV_ELT* scales [[buffer(2)]],
    device const QMV_ELT* offsets [[buffer(3)]],
    device const QMV_ELT* bias [[buffer(4)]],
    device QMV_ELT* y [[buffer(5)]],
    device uint32_t* nonfinite_flag [[buffer(6)]],
    constant uint32_t& M [[buffer(7)]],
    constant uint32_t& N [[buffer(8)]],
    constant uint32_t& K [[buffer(9)]],
    constant uint32_t& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m_base = tgid.y * 8;
    const uint n_base = tgid.x * 32;
    if (m_base >= M || n_base >= N) {
        return;
    }

    const uint sg = tid >> 5;
    const uint num_groups = K / kGroupSize;
    const uint packed_stride = K / 4;

    threadgroup float As[8][64];
    threadgroup float Bs[32][64];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    bool bad = false;

    for (uint g = 0; g < num_groups; ++g) {
        const uint k_base = g * kGroupSize;

        {
            const uint row = tid >> 4;
            const uint col4 = (tid & 15) * 4;
            const uint gm = m_base + row;
            if (gm < M) {
                const float4 xv = float4(
                    *reinterpret_cast<device const vec<QMV_ELT, 4>*>(
                        x + size_t(gm) * size_t(K) + k_base + col4
                    )
                );
                if (!isfinite((xv.x + xv.y) + (xv.z + xv.w))) {
                    bad = true;
                }
                As[row][col4 + 0] = xv.x;
                As[row][col4 + 1] = xv.y;
                As[row][col4 + 2] = xv.z;
                As[row][col4 + 3] = xv.w;
            } else {
                As[row][col4 + 0] = 0.0f;
                As[row][col4 + 1] = 0.0f;
                As[row][col4 + 2] = 0.0f;
                As[row][col4 + 3] = 0.0f;
            }
        }

        // 128 threads load 32x16 = 512 uint32 words of W8 (4 words = 16 elements per thread).
        for (uint step = 0; step < 4; ++step) {
            const uint idx = tid + step * 128;  // 0..511
            const uint r = idx >> 4;            // 0..31
            const uint w_lane = idx & 15;       // 0..15
            const uint gn = n_base + r;
            const uint col = w_lane * 4;
            if (gn < N) {
                const uint32_t word = w_packed[size_t(gn) * size_t(packed_stride) + g * 16 + w_lane];
                const float s = float(scales[size_t(gn) * size_t(num_groups) + g]);
                const float b = float(offsets[size_t(gn) * size_t(num_groups) + g]);
                Bs[r][col + 0] = fma(float(word & 0xFFu), s, b);
                Bs[r][col + 1] = fma(float((word >> 8) & 0xFFu), s, b);
                Bs[r][col + 2] = fma(float((word >> 16) & 0xFFu), s, b);
                Bs[r][col + 3] = fma(float((word >> 24) & 0xFFu), s, b);
            } else {
                Bs[r][col + 0] = 0.0f;
                Bs[r][col + 1] = 0.0f;
                Bs[r][col + 2] = 0.0f;
                Bs[r][col + 3] = 0.0f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_float8x8 a_mat;
            simdgroup_float8x8 b_mat;
            simdgroup_load(a_mat, &As[0][kk], 64);
            simdgroup_load(b_mat, &Bs[sg * 8][kk], 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, a_mat, b_mat, acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* out_tile = &Bs[sg * 8][0];
    simdgroup_store(acc, out_tile, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 0; step < 2; ++step) {
        const uint idx = tid + step * 128;
        const uint r_m = idx >> 5;
        const uint r_n = idx & 31;
        const uint gm = m_base + r_m;
        const uint gn = n_base + r_n;
        if (gm < M && gn < N) {
            const uint tile_sg = r_n >> 3;
            const uint local_n = r_n & 7;
            float val = Bs[tile_sg * 8 + r_m][local_n];
            if (has_bias) {
                val += float(bias[gn]);
            }
            const QMV_ELT out_v = QMV_ELT(val);
            y[size_t(gm) * size_t(N) + gn] = out_v;
            if (!isfinite(float(out_v))) {
                bad = true;
            }
        }
    }
    if (bad) {
        nonfinite_flag[0] = 1u;
    }
}

// ---------------------------------------------------------------------------
// Large-M Prefill simdgroup_float8x8 QMM (M >= 24)
// Tile: BM = 32, BN = 32, BK = 64 (= 1 affine group), 4 simdgroups = 128 threads.
// Each simdgroup owns a 16x16 output sub-tile (2x2 simdgroup_float8x8) -> 4x less
// weight traffic than BM=8 while staying within 16 KiB threadgroup memory.
// ---------------------------------------------------------------------------

kernel void qmm_large_affine_w4_g64(
    device const QMV_ELT* x [[buffer(0)]],
    device const uint32_t* w_packed [[buffer(1)]],
    device const QMV_ELT* scales [[buffer(2)]],
    device const QMV_ELT* offsets [[buffer(3)]],
    device const QMV_ELT* bias [[buffer(4)]],
    device QMV_ELT* y [[buffer(5)]],
    device uint32_t* nonfinite_flag [[buffer(6)]],
    constant uint32_t& M [[buffer(7)]],
    constant uint32_t& N [[buffer(8)]],
    constant uint32_t& K [[buffer(9)]],
    constant uint32_t& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m_base = tgid.y * 32;
    const uint n_base = tgid.x * 32;
    if (m_base >= M || n_base >= N) {
        return;
    }

    const uint sg = tid >> 5;       // 0..3 -> 2x2 grid of 16x16 sub-tiles
    const uint sg_m = (sg >> 1) * 16;
    const uint sg_n = (sg & 1) * 16;
    const uint num_groups = K / kGroupSize;
    const uint packed_stride = K / 8;

    threadgroup float As[32][64];
    threadgroup float Bs[32][64];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    bool bad = false;

    for (uint g = 0; g < num_groups; ++g) {
        const uint k_base = g * kGroupSize;

        // 128 threads load 32x64 = 2048 elements of x (4 float4 = 16 elements per thread).
        for (uint step = 0; step < 4; ++step) {
            const uint idx = tid + step * 128;  // 0..511
            const uint row = idx >> 4;          // 0..31
            const uint col4 = (idx & 15) * 4;   // 0..60
            const uint gm = m_base + row;
            if (gm < M) {
                const float4 xv = float4(
                    *reinterpret_cast<device const vec<QMV_ELT, 4>*>(
                        x + size_t(gm) * size_t(K) + k_base + col4
                    )
                );
                if (!isfinite((xv.x + xv.y) + (xv.z + xv.w))) {
                    bad = true;
                }
                As[row][col4 + 0] = xv.x;
                As[row][col4 + 1] = xv.y;
                As[row][col4 + 2] = xv.z;
                As[row][col4 + 3] = xv.w;
            } else {
                As[row][col4 + 0] = 0.0f;
                As[row][col4 + 1] = 0.0f;
                As[row][col4 + 2] = 0.0f;
                As[row][col4 + 3] = 0.0f;
            }
        }

        // 128 threads load 32x8 = 256 uint32 words of W4.
        for (uint step = 0; step < 2; ++step) {
            const uint idx = tid + step * 128;
            const uint r = idx >> 3;
            const uint w_lane = idx & 7;
            const uint gn = n_base + r;
            const uint col = w_lane * 8;
            if (gn < N) {
                const uint32_t word = w_packed[size_t(gn) * size_t(packed_stride) + g * 8 + w_lane];
                const float s = float(scales[size_t(gn) * size_t(num_groups) + g]);
                const float b = float(offsets[size_t(gn) * size_t(num_groups) + g]);
                Bs[r][col + 0] = fma(float(word & 0xFu), s, b);
                Bs[r][col + 1] = fma(float((word >> 4) & 0xFu), s, b);
                Bs[r][col + 2] = fma(float((word >> 8) & 0xFu), s, b);
                Bs[r][col + 3] = fma(float((word >> 12) & 0xFu), s, b);
                Bs[r][col + 4] = fma(float((word >> 16) & 0xFu), s, b);
                Bs[r][col + 5] = fma(float((word >> 20) & 0xFu), s, b);
                Bs[r][col + 6] = fma(float((word >> 24) & 0xFu), s, b);
                Bs[r][col + 7] = fma(float((word >> 28) & 0xFu), s, b);
            } else {
                for (uint j = 0; j < 8; ++j) {
                    Bs[r][col + j] = 0.0f;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[sg_m][kk], 64);
            simdgroup_load(a1, &As[sg_m + 8][kk], 64);
            simdgroup_load(b0, &Bs[sg_n][kk], 64, ulong2(0, 0), true);
            simdgroup_load(b1, &Bs[sg_n + 8][kk], 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse Bs[0..31][0..31] (stride 64) as 32x32 output staging buffer.
    simdgroup_store(acc00, &Bs[sg_m][sg_n], 64);
    simdgroup_store(acc01, &Bs[sg_m][sg_n + 8], 64);
    simdgroup_store(acc10, &Bs[sg_m + 8][sg_n], 64);
    simdgroup_store(acc11, &Bs[sg_m + 8][sg_n + 8], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads write 32x32 = 1024 outputs (8 outputs per thread).
    for (uint step = 0; step < 8; ++step) {
        const uint idx = tid + step * 128;  // 0..1023
        const uint r_m = idx >> 5;          // 0..31
        const uint r_n = idx & 31;          // 0..31
        const uint gm = m_base + r_m;
        const uint gn = n_base + r_n;
        if (gm < M && gn < N) {
            float val = Bs[r_m][r_n];
            if (has_bias) {
                val += float(bias[gn]);
            }
            const QMV_ELT out_v = QMV_ELT(val);
            y[size_t(gm) * size_t(N) + gn] = out_v;
            if (!isfinite(float(out_v))) {
                bad = true;
            }
        }
    }
    if (bad) {
        nonfinite_flag[0] = 1u;
    }
}

kernel void qmm_large_affine_w8_g64(
    device const QMV_ELT* x [[buffer(0)]],
    device const uint32_t* w_packed [[buffer(1)]],
    device const QMV_ELT* scales [[buffer(2)]],
    device const QMV_ELT* offsets [[buffer(3)]],
    device const QMV_ELT* bias [[buffer(4)]],
    device QMV_ELT* y [[buffer(5)]],
    device uint32_t* nonfinite_flag [[buffer(6)]],
    constant uint32_t& M [[buffer(7)]],
    constant uint32_t& N [[buffer(8)]],
    constant uint32_t& K [[buffer(9)]],
    constant uint32_t& has_bias [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint m_base = tgid.y * 32;
    const uint n_base = tgid.x * 32;
    if (m_base >= M || n_base >= N) {
        return;
    }

    const uint sg = tid >> 5;
    const uint sg_m = (sg >> 1) * 16;
    const uint sg_n = (sg & 1) * 16;
    const uint num_groups = K / kGroupSize;
    const uint packed_stride = K / 4;

    threadgroup float As[32][64];
    threadgroup float Bs[32][64];

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    bool bad = false;

    for (uint g = 0; g < num_groups; ++g) {
        const uint k_base = g * kGroupSize;

        for (uint step = 0; step < 4; ++step) {
            const uint idx = tid + step * 128;
            const uint row = idx >> 4;
            const uint col4 = (idx & 15) * 4;
            const uint gm = m_base + row;
            if (gm < M) {
                const float4 xv = float4(
                    *reinterpret_cast<device const vec<QMV_ELT, 4>*>(
                        x + size_t(gm) * size_t(K) + k_base + col4
                    )
                );
                if (!isfinite((xv.x + xv.y) + (xv.z + xv.w))) {
                    bad = true;
                }
                As[row][col4 + 0] = xv.x;
                As[row][col4 + 1] = xv.y;
                As[row][col4 + 2] = xv.z;
                As[row][col4 + 3] = xv.w;
            } else {
                As[row][col4 + 0] = 0.0f;
                As[row][col4 + 1] = 0.0f;
                As[row][col4 + 2] = 0.0f;
                As[row][col4 + 3] = 0.0f;
            }
        }

        for (uint step = 0; step < 4; ++step) {
            const uint idx = tid + step * 128;
            const uint r = idx >> 4;
            const uint w_lane = idx & 15;
            const uint gn = n_base + r;
            const uint col = w_lane * 4;
            if (gn < N) {
                const uint32_t word = w_packed[size_t(gn) * size_t(packed_stride) + g * 16 + w_lane];
                const float s = float(scales[size_t(gn) * size_t(num_groups) + g]);
                const float b = float(offsets[size_t(gn) * size_t(num_groups) + g]);
                Bs[r][col + 0] = fma(float(word & 0xFFu), s, b);
                Bs[r][col + 1] = fma(float((word >> 8) & 0xFFu), s, b);
                Bs[r][col + 2] = fma(float((word >> 16) & 0xFFu), s, b);
                Bs[r][col + 3] = fma(float((word >> 24) & 0xFFu), s, b);
            } else {
                Bs[r][col + 0] = 0.0f;
                Bs[r][col + 1] = 0.0f;
                Bs[r][col + 2] = 0.0f;
                Bs[r][col + 3] = 0.0f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 64; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[sg_m][kk], 64);
            simdgroup_load(a1, &As[sg_m + 8][kk], 64);
            simdgroup_load(b0, &Bs[sg_n][kk], 64, ulong2(0, 0), true);
            simdgroup_load(b1, &Bs[sg_n + 8][kk], 64, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &Bs[sg_m][sg_n], 64);
    simdgroup_store(acc01, &Bs[sg_m][sg_n + 8], 64);
    simdgroup_store(acc10, &Bs[sg_m + 8][sg_n], 64);
    simdgroup_store(acc11, &Bs[sg_m + 8][sg_n + 8], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 0; step < 8; ++step) {
        const uint idx = tid + step * 128;
        const uint r_m = idx >> 5;
        const uint r_n = idx & 31;
        const uint gm = m_base + r_m;
        const uint gn = n_base + r_n;
        if (gm < M && gn < N) {
            float val = Bs[r_m][r_n];
            if (has_bias) {
                val += float(bias[gn]);
            }
            const QMV_ELT out_v = QMV_ELT(val);
            y[size_t(gm) * size_t(N) + gn] = out_v;
            if (!isfinite(float(out_v))) {
                bad = true;
            }
        }
    }
    if (bad) {
        nonfinite_flag[0] = 1u;
    }
}
