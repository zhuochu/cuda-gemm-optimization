// kernel.cu
//
// 三个版本的 FP32 GEMM，用于对比优化路径：
//   v0  naive        —— 每个线程算一个输出元素，全部走全局内存
//   v1  tiled-32     —— 共享内存分块，32x32
//   v2  reg-tiled-64 —— 共享内存分块 + 寄存器分块，64x64 tile，每线程 4x4 输出
//
// 由 benchmark.py 调用 nvcc 编译成 libgemm.so：
//   nvcc -O3 --use_fast_math -shared -Xcompiler -fPIC kernel.cu -o libgemm.so
//
// 对外只暴露一个 C 接口 bench_gemm，Python 侧用 ctypes 调用，
// 传入的指针由 PyTorch 分配的显存提供。

#include <cuda_runtime.h>
#include <cstdio>

// ------------------------------------------------------------------ v0 naive
// 一个线程负责一个输出元素。A 按行访问（合并），B 按列访问（跨步访问，不合并）。
__global__ void gemm_naive(const float* __restrict__ A,
                           const float* __restrict__ B,
                           float* __restrict__ C,
                           int M, int N, int K) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
}

// --------------------------------------------------------------- v1 tiled-32
// 把 A、B 各取一个 32x32 的 tile 放进共享内存，块内 32x32 个线程复用这两个 tile。
// 每个元素从全局内存读 1 次，在共享内存里被复用 32 次。
#define TILE 32

__global__ void gemm_tiled(const float* __restrict__ A,
                           const float* __restrict__ B,
                           float* __restrict__ C,
                           int M, int N, int K) {
    __shared__ float As[TILE][TILE + 1];  // +1 填充，避免共享内存 bank conflict
    __shared__ float Bs[TILE][TILE + 1];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;

    for (int k0 = 0; k0 < K; k0 += TILE) {
        int aCol = k0 + threadIdx.x;
        int bRow = k0 + threadIdx.y;

        As[threadIdx.y][threadIdx.x] = (row < M && aCol < K) ? A[row * K + aCol] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (bRow < K && col < N) ? B[bRow * N + col] : 0.0f;
        __syncthreads();

        for (int k = 0; k < TILE; ++k) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// ---------------------------------------------------------- v2 reg-tiled-64
// 每个线程算 4x4 个输出元素，256 个线程拼成一个 64x64 的 block tile。
// 一次共享内存读取喂给 4 次 FMA，共享内存访问量再降一个量级。
#define BM 64
#define BN 64
#define BK 16
#define TM 4
#define TN 4
#define THREADS 256

__global__ void gemm_reg(const float* __restrict__ A,
                         const float* __restrict__ B,
                         float* __restrict__ C,
                         int M, int N, int K) {
    __shared__ float As[BK][BM + 4];
    __shared__ float Bs[BK][BN + 4];

    const int tx = threadIdx.x % (BN / TN);  // 0..15
    const int ty = threadIdx.x / (BN / TN);  // 0..15
    const int blockRow = blockIdx.y * BM;
    const int blockCol = blockIdx.x * BN;

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    const int tid = threadIdx.x;
    for (int k0 = 0; k0 < K; k0 += BK) {
        // 装载 A tile：64 行 x 16 列 = 1024 个元素，256 线程每人 4 个
        for (int i = tid; i < BM * BK; i += THREADS) {
            int r = i / BK;
            int c = i % BK;
            int gRow = blockRow + r;
            int gCol = k0 + c;
            As[c][r] = (gRow < M && gCol < K) ? A[gRow * K + gCol] : 0.0f;
        }
        // 装载 B tile：16 行 x 64 列 = 1024 个元素
        for (int i = tid; i < BK * BN; i += THREADS) {
            int r = i / BN;
            int c = i % BN;
            int gRow = k0 + r;
            int gCol = blockCol + c;
            Bs[r][c] = (gRow < K && gCol < N) ? B[gRow * N + gCol] : 0.0f;
        }
        __syncthreads();

        for (int k = 0; k < BK; ++k) {
            float aReg[TM];
            float bReg[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) aReg[i] = As[k][ty * TM + i];
#pragma unroll
            for (int j = 0; j < TN; ++j) bReg[j] = Bs[k][tx * TN + j];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] += aReg[i] * bReg[j];
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        int gRow = blockRow + ty * TM + i;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            int gCol = blockCol + tx * TN + j;
            if (gRow < M && gCol < N) {
                C[gRow * N + gCol] = acc[i][j];
            }
        }
    }
}

// ------------------------------------------------------------------ launcher
static int launch_gemm(int variant, const float* A, const float* B, float* C,
                       int M, int N, int K) {
    switch (variant) {
        case 0: {
            dim3 block(16, 16);
            dim3 grid((N + 15) / 16, (M + 15) / 16);
            gemm_naive<<<grid, block>>>(A, B, C, M, N, K);
            return 0;
        }
        case 1: {
            dim3 block(TILE, TILE);
            dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
            gemm_tiled<<<grid, block>>>(A, B, C, M, N, K);
            return 0;
        }
        case 2: {
            dim3 block(THREADS);
            dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
            gemm_reg<<<grid, block>>>(A, B, C, M, N, K);
            return 0;
        }
        default:
            return -1;
    }
}

// 返回平均耗时（毫秒）；出错返回 -1。
extern "C" float bench_gemm(int variant, const float* dA, const float* dB, float* dC,
                            int M, int N, int K, int iters) {
    if (iters < 1) iters = 1;

    // 预热：第一次 launch 包含 context / 指令缓存等开销，不计入
    if (launch_gemm(variant, dA, dB, dC, M, N, K) != 0) return -1.0f;
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "[kernel.cu] warmup failed: %s\n", cudaGetErrorString(err));
        return -1.0f;
    }

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < iters; ++i) {
        launch_gemm(variant, dA, dB, dC, M, N, K);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "[kernel.cu] launch failed: %s\n", cudaGetErrorString(err));
        return -1.0f;
    }
    return ms / (float)iters;
}
