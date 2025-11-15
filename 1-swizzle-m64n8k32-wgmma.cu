// TL+ {"platform": "h100"}
// TL+ {"header_files": ["tma-interface.cuh", "wgmma-interface.cuh"]}
// TL+ {"compile_flags": ["-lcuda"]}

#include <cuda.h>
#include <cuda_bf16.h>
#include <iostream>
#include <stdio.h>

#include "tma-interface.cuh"
#include "wgmma-interface.cuh"

typedef __nv_bfloat16 bf16;

/// <--- your code here --->
// Implement the 64B-swizzled WGMMA test for M=64, N=8, K=32 using two m64n8k16 ops.
// 64B swizzle for one 8x64B core matrix. Each row has 64B = 4x16B chunks.
// PTX figure mapping: within each row r, columns are permuted by c' = c ^ (r >> 1).
// We copy in 16B vectors to preserve alignment and bandwidth.
__device__ inline void swizzle_core_8x64(bf16 *dst, const bf16 *src) {
    const uint4 *src_vec = reinterpret_cast<const uint4 *>(src);
    uint4 *dst_vec = reinterpret_cast<uint4 *>(dst);
    // 8 rows * 4 chunks per row = 32 chunks total
    for (int u = threadIdx.x; u < 8 * 4; u += blockDim.x) {
        int row = u / 4;           // 0..7
        int col = u % 4;           // 0..3 (16B chunk)
        int src_col = col ^ (row >> 1);
        int dst_idx = row * 4 + col;
        int src_idx = row * 4 + src_col;
        dst_vec[dst_idx] = src_vec[src_idx];
    }
}

////////////////////////////////////////////////////////////////////////////////
// Part 0: 64B Swizzle WGGMA load for M = 64, N = 8, K = 32
////////////////////////////////////////////////////////////////////////////////

template <int TILE_M, int TILE_N, int TILE_K>
__global__ void swizzle_wgmma_m64n8k32(bf16 *a, bf16 *b, float *c) {

    // Raw (unswizzled) tiles in contiguous K-major rows
    __shared__ alignas(128) bf16 smem_a_raw[TILE_M * TILE_K];
    __shared__ alignas(128) bf16 smem_b_raw[TILE_N * TILE_K];
    // Swizzled destination tiles
    __shared__ alignas(128) bf16 smem_a_swizzled[TILE_M * TILE_K];
    __shared__ alignas(128) bf16 smem_b_swizzled[TILE_N * TILE_K];

    // Per-thread accumulators for m64n8
    float d[4] = {0.f, 0.f, 0.f, 0.f};

    const int tid = threadIdx.x;

    // Load A (M x K) into shared memory, K-major contiguous per row
    for (int idx = tid; idx < TILE_M * TILE_K; idx += blockDim.x) {
        smem_a_raw[idx] = a[idx];
    }
    // Load B (N x K) into shared memory, K-major contiguous per row
    for (int idx = tid; idx < TILE_N * TILE_K; idx += blockDim.x) {
        smem_b_raw[idx] = b[idx];
    }

    __syncthreads();
    async_proxy_fence();

    // Descriptor setup for 64B swizzle
    constexpr int CORE_ROWS   = 8;
    constexpr int CORE_BYTES  = 64;  // 32 bf16 * 2 bytes
    constexpr int CORE_STRIDE = CORE_ROWS * CORE_BYTES; // 512 bytes
    static_assert(CORE_STRIDE == 512, "CORE_STRIDE must be 512 bytes");
    constexpr int K_HALF = 16; // 16 bf16 = 32 bytes

    // Swizzle A: 8 cores stacked along M (64 rows / 8 rows per core)
    for (int core = 0; core < TILE_M / CORE_ROWS; ++core) {
        int elem_offset = (core * CORE_STRIDE) / sizeof(bf16); // 512B / 2B = 256 elements
        swizzle_core_8x64(smem_a_swizzled + elem_offset, smem_a_raw + elem_offset);
        __syncthreads();
    }
    // Swizzle B: single 8x64B core for N=8, K=32
    swizzle_core_8x64(smem_b_swizzled, smem_b_raw);
    __syncthreads();

    bf16 *a_swizzled_base = smem_a_swizzled;
    bf16 *b_swizzled_base = smem_b_swizzled;

    // For 64B-swizzled descriptors, leading byte offset is effectively ignored; use 1
    uint64_t a_desc_k0 = make_smem_desc<SWIZZLE_64B>(a_swizzled_base, /*leading_bytes=*/1, /*stride_bytes=*/CORE_STRIDE);
    uint64_t b_desc_k0 = make_smem_desc<SWIZZLE_64B>(b_swizzled_base, /*leading_bytes=*/1, /*stride_bytes=*/CORE_STRIDE);
    uint64_t a_desc_k1 = make_smem_desc<SWIZZLE_64B>(a_swizzled_base + K_HALF, /*leading_bytes=*/1, /*stride_bytes=*/CORE_STRIDE);
    uint64_t b_desc_k1 = make_smem_desc<SWIZZLE_64B>(b_swizzled_base + K_HALF, /*leading_bytes=*/1, /*stride_bytes=*/CORE_STRIDE);

    // Issue two m64n8k16 WGMMA calls
    warpgroup_arrive();
    wgmma_n8<0, 1, 1, 0, 0>(a_desc_k0, b_desc_k0, d); // clear D
    wgmma_n8<1, 1, 1, 0, 0>(a_desc_k1, b_desc_k1, d); // accumulate
    wgmma_commit();
    wgmma_wait<0>();

    // Store results back to global memory (column-major: c[n * M + m])
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;
    const int warp_in_group = warp_id % 4;
    const int m_idx_base = 16 * warp_in_group + (lane_id / 4);
    for (int i = 0; i < 4; i++) {
        int m_idx = m_idx_base + ((i / 2) * 8);
        int n_idx = (lane_id % 4) * 2 + (i % 2);
        if (m_idx < TILE_M && n_idx < TILE_N) {
            c[n_idx * TILE_M + m_idx] = d[i];
        }
    }

}

template <int TILE_M, int TILE_N, int TILE_K>
void launch_swizzle_wgmma_m64n8k32(bf16 *a, bf16 *b, float *c) {

    // Single warp-group launch
    swizzle_wgmma_m64n8k32<TILE_M, TILE_N, TILE_K><<<1, 128>>>(a, b, c);
}

////////////////////////////////////////////////////////////////////////////////
///          YOU DO NOT NEED TO MODIFY THE CODE BELOW HERE.                  ///
////////////////////////////////////////////////////////////////////////////////

int main() {
    const int M = 64;
    const int N = 8;
    const int K = 32;

    // Initialize source matrix on host
    bf16 *a = (bf16 *)malloc(M * K * sizeof(bf16));
    bf16 *b = (bf16 *)malloc(N * K * sizeof(bf16));
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            a[i * K + j] = (i + j) / 10.0f;
        }
    }
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < K; j++) {
            b[i * K + j] = (i + j) / 10.0f;
        }
    }

    float *d_c;
    bf16 *d_a, *d_b;
    cudaMalloc(&d_a, M * K * sizeof(bf16));
    cudaMalloc(&d_b, N * K * sizeof(bf16));
    cudaMalloc(&d_c, M * N * sizeof(float));
    cudaMemcpy(d_a, a, M * K * sizeof(bf16), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b, N * K * sizeof(bf16), cudaMemcpyHostToDevice);

    // Compute CPU reference
    float *cpu_output = (float *)malloc(M * N * sizeof(float));
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float temp = 0.0f;
            for (int k = 0; k < K; k++) {
                float a_row = (float)a[i * K + k];
                float a_col = (float)b[k + j * K];
                temp += a_row * a_col;
            }
            cpu_output[j * M + i] = temp;
        }
    }

    float *gpu_output = (float *)malloc(M * N * sizeof(float));
    for (int i = 0; i < M * N; i++) {
        gpu_output[i] = 0;
    }
    cudaMemcpy(d_c, gpu_output, M * N * sizeof(float), cudaMemcpyHostToDevice);

    printf("\n\nRunning Swizzle WGMMA M=64, N=8, K-32...\n\n");
    launch_swizzle_wgmma_m64n8k32<M, N, K>(d_a, d_b, d_c);
    cudaDeviceSynchronize();
    CUDA_CHECK(cudaGetLastError());

    cudaMemcpy(gpu_output, d_c, M * N * sizeof(float), cudaMemcpyDeviceToHost);

    // check results
    bool correct = true;
    for (int idx = 0; idx < M * N; idx++) {
        if (fabs(cpu_output[idx] - gpu_output[idx]) > 0.01f) {
            correct = false;
            int j = idx / M;
            int i = idx % M;
            printf(
                "\nFirst mismatch at (%d, %d): CPU=%.0f, GPU=%.0f\n",
                i,
                j,
                cpu_output[idx],
                gpu_output[idx]);
            break;
        }
    }

    printf("%s output!\n\n\n", correct ? "Correct" : "Incorrect");

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    free(a);
    free(b);

    return 0;
}
