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

////////////////////////////////////////////////////////////////////////////////
// Part 0: No Swizzle WGGMA load for M = 64, N = 8, K = 16
////////////////////////////////////////////////////////////////////////////////

template <int TILE_M, int TILE_N, int TILE_K>
__global__ void wgmma_m64n8k16(bf16 *a, bf16 *b, float *c) {
    // Allocate shared memory with enough space for reorganized data
    // Core matrix: 8 rows × 8 cols = 64 elements = 128 bytes
    // A: M=64, K=16 -> 8 core matrices in M, 2 in K
    // We need space with proper padding for stride
    __shared__ alignas(128) bf16 smem_a[8 * 256 / sizeof(bf16)];  // 8 core matrices × 256 bytes
    __shared__ alignas(128) bf16 smem_b[1 * 256 / sizeof(bf16)];  // 1 core matrix in N dimension
    
    // Output registers: M=64, N=8 -> each thread in warp group holds 4 floats
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    
    int tid = threadIdx.x;
    
    // Load and reorganize A matrix
    // A is stored row-major: a[m*K + k]
    // Reorganize into core matrices: each 8×8, with 128 byte leading offset, 256 byte stride
    for (int core_m = 0; core_m < 8; core_m++) {
        for (int core_k = 0; core_k < 2; core_k++) {
            // Process 64 elements per core matrix
            int local_tid = tid % 128;
            if (local_tid < 64) {
                int local_row = local_tid / 8;
                int local_col = local_tid % 8;
                int global_m = core_m * 8 + local_row;
                int global_k = core_k * 8 + local_col;
                
                // Load from global (row-major)
                bf16 val_a = a[global_m * TILE_K + global_k];
                
                // Store in shared memory with core matrix layout
                // Offset = core_m * 256 bytes + core_k * 128 bytes + local offset within core
                int dst_base = (core_m * 256 + core_k * 128) / sizeof(bf16);
                int dst_local = local_row * 8 + local_col;
                smem_a[dst_base + dst_local] = val_a;
            }
        }
    }
    
    // Load and reorganize B matrix  
    // B is stored as N×K row-major in global: b[n*K + k]
    // But we need K×N column-major view: element (k,n) at b[k*N + n]
    // For wgmma, B needs to be K-major (K inner), which is column-major
    // Reorganize similarly
    for (int core_n = 0; core_n < 1; core_n++) {
        for (int core_k = 0; core_k < 2; core_k++) {
            int local_tid = tid % 128;
            if (local_tid < 64) {
                int local_row = local_tid / 8;
                int local_col = local_tid % 8;
                int global_n = core_n * 8 + local_row;
                int global_k = core_k * 8 + local_col;
                
                // Load from global: b is N×K row-major, but we want K×N column-major view
                // Element (k,n) in K×N column-major = b[n*K + k] in N×K row-major
                // So: element (k,n) at b[global_n * K + global_k]
                bf16 val_b = b[global_n * TILE_K + global_k];
                
                // Store in shared memory with core matrix layout
                int dst_base = (core_n * 256 + core_k * 128) / sizeof(bf16);
                int dst_local = local_row * 8 + local_col;
                smem_b[dst_base + dst_local] = val_b;
            }
        }
    }
    
    __syncthreads();
    async_proxy_fence();
    
    // Create shared memory descriptors
    // Leading byte offset: 128 (spacing between core matrices in K dimension)
    // Stride byte offset: 256 (spacing between core matrices in M/N dimension)
    uint64_t desc_a = make_smem_desc<NO_SWIZZLE>(smem_a, 128, 256);
    uint64_t desc_b = make_smem_desc<NO_SWIZZLE>(smem_b, 128, 256);
    
    // Issue wgmma instruction
    warpgroup_arrive();
    wgmma_n8<0, 1, 1, 0, 0>(desc_a, desc_b, d);
    wgmma_commit();
    wgmma_wait<0>();
    
    // Write results back to global memory
    // Output is stored as N×M column-major: c[n*M + m]
    // Each thread has 4 values in d[0..3]
    // Layout: lane x in warp y (within warp group) handles specific (m, n) pairs
    int warp_id = tid / 32;
    int lane_id = tid % 32;
    int warp_in_group = warp_id % 4;
    
    // According to writeup: M = 16*warp_in_group + (0,8) + floor(lane_id/4)
    // For N=8, we need to figure out the N mapping for each of the 4 values
    // Each thread holds 4 values that span different M indices
    int m_idx_base = 16 * warp_in_group + (lane_id / 4);
    
    // For the 4 values: they cover m_idx_base and m_idx_base + 8
    // And different N values based on lane_id % 4
    // Based on the pattern, each thread covers 2 different M indices (spaced by 8)
    // and 2 different N values per M
    for (int i = 0; i < 4; i++) {
        int m_idx = m_idx_base + ((i / 2) * 8);
        // N index: for N=8, we have 8 values total, distributed across threads
        // Pattern: each set of 4 lanes handles N values where N/2 % 4 matches
        int n_idx = (lane_id % 4) * 2 + (i % 2);
        
        if (m_idx < TILE_M && n_idx < TILE_N) {
            c[n_idx * TILE_M + m_idx] = d[i];
        }
    }
} 

template <int TILE_M, int TILE_N, int TILE_K>
void launch_wgmma_m64n8k16(bf16 *a, bf16 *b, float *c) {
    // Launch with a single block containing 128 threads (warp group = 4 warps)
    wgmma_m64n8k16<TILE_M, TILE_N, TILE_K><<<1, 128>>>(a, b, c);
}


////////////////////////////////////////////////////////////////////////////////
///          YOU DO NOT NEED TO MODIFY THE CODE BELOW HERE.                  ///
////////////////////////////////////////////////////////////////////////////////

int main() {
    const int M = 64;
    const int N = 8;
    const int K = 16;

    // Initialize source matrix on host
    bf16 *a = (bf16 *)malloc(M * K * sizeof(bf16));
    bf16 *b = (bf16 *)malloc(N * K * sizeof(bf16));
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            a[i * K + j] = i + j;
        }
    }
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < K; j++) {
            b[i * K + j] = i + j;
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

    printf("\n\nRunning No Swizzle WGMMA M=%d, N=%d, K=%d...\n\n", M, N, K);
    launch_wgmma_m64n8k16<M, N, K>(d_a, d_b, d_c);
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
