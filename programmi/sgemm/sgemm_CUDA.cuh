#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cuda_tile.h>
#include <cstddef>

#define BLOCK_DIM 16
// moltiplicazione tra matrici in precisione singola (C = α AB + β C, operazione SGEMM) su GPU in CUDA in versione assegnando a ciascun thread il calcolo diretto di un singolo elemento di C tramite letture ripetute dalla memoria globale
__global__ void sgemm_gpu_kernel(const float *A, const float *B, float *C, int N, int M, int K, float alpha, float beta)
{
	int col = blockIdx.x * blockDim.x + threadIdx.x;
	int row = blockIdx.y * blockDim.y + threadIdx.y;

	float sum = 0.f;
	for (int i = 0; i < K; ++i) {
		sum += A[row * K + i] * B[i * M + col];
	}
	
	C[row * M + col] = alpha * sum + beta * C[row * M + col];
}
void sgemm_gpu(
	const float *A, const float *B, float *C, 
	int N, int M, int K, 
	float alpha, float beta)
{
	dim3 dimBlock(BLOCK_DIM, BLOCK_DIM);
	dim3 dimGrid(M / dimBlock.x, N / dimBlock.y);
	sgemm_gpu_kernel << < dimGrid, dimBlock >> > (A, B, C, N, M, K, alpha, beta);
}

//------------------------------------------------------
//tiling in shared memory, caricando sottomatrici (BLOCK_DIM × BLOCK_DIM) di A e B nella veloce memoria condivisa per massimizzare il riutilizzo dei dati e ridurre il traffico verso la memoria globale
__global__ void sgemm_gpu_tiling_kernel(
	const float *A, const float *B, float *C, 
	int M, int N, int K, 
	float alpha, float beta)
{
    int bid_x = blockIdx.x * blockDim.x;
    int bid_y = blockIdx.y * blockDim.y;
    int tid_x = threadIdx.x;
    int tid_y = threadIdx.y;

    float element_c = 0.f;
    __shared__ float s_tile_A[BLOCK_DIM][BLOCK_DIM];
    __shared__ float s_tile_B[BLOCK_DIM][BLOCK_DIM];

    // forward tile with tile size in matrix A
    for (int k = 0; k < K; k += BLOCK_DIM)
    {
        s_tile_A[tid_y][tid_x] = A[ (bid_y + tid_y) * K + tid_x + k ]; // Get sub-matrix from A
        s_tile_B[tid_y][tid_x] = B[ (k + tid_y) * N + bid_x + tid_x ]; // Get sub-matrix from B

        __syncthreads();

        // compute gemm operation with tiles
        for (int e = 0; e < BLOCK_DIM; e++)
            element_c += s_tile_A[tid_y][e] * s_tile_B[e][tid_x];
	    
	__syncthreads();
    }

    C[(bid_y + tid_y) * N + (bid_x + tid_x)] = \
        alpha * element_c + beta * C[(bid_y + tid_y) * N + (bid_x + tid_x)];
}
void sgemm_gpu_tiling(const float *A, const float *B, float *C, int N, int M, int K, float alpha, float beta)
{
	dim3 dimBlock(BLOCK_DIM, BLOCK_DIM);
	dim3 dimGrid(M / dimBlock.x, N / dimBlock.y);
	sgemm_gpu_tiling_kernel<< < dimGrid, dimBlock >> > (A, B, C, N, M, K, alpha, beta);
}

//------------------------------------------------------
//CUDA Tiles (cuda::tiles e __tile_global__), che sfrutta viste tensoriali con caricamento sicuro ai bordi (load_masked) e istruzioni di moltiplicazione-accumulo su tile (ct::mma) delegando al compilatore la gestione ottimale di shared memory, Tensor Core e sincronizzazioni.
template<unsigned int TILE_M, unsigned int TILE_N, unsigned int TILE_K>
__tile_global__ void gemm_tile(
	const float *__restrict__ A, const float *__restrict__ B, float *__restrict__ C,
	std::size_t M, std::size_t K, std::size_t N,
	float alpha, float beta)
{
	namespace ct = cuda::tiles;
	using namespace ct::literals;

	using AccTile = ct::tile<float, ct::shape<TILE_M, TILE_N>>;

	A = ct::assume_aligned(A, 16_ic);
	B = ct::assume_aligned(B, 16_ic);
	C = ct::assume_aligned(C, 16_ic);

	auto aView = ct::partition_view{
		ct::tensor_span{A, ct::extents{M, K}},
		ct::shape<TILE_M, TILE_K>{}};
	auto bView = ct::partition_view{
		ct::tensor_span{B, ct::extents{K, N}},
		ct::shape<TILE_K, TILE_N>{}};
	auto cView = ct::partition_view{
		ct::tensor_span{C, ct::extents{M, N}},
		ct::shape<TILE_M, TILE_N>{}};

	auto [bx, by, bz] = ct::bid();
	auto acc = ct::full<AccTile>(0.0f);

	std::size_t num_k = (K + TILE_K - 1) / TILE_K;

	for (auto k : ct::irange(std::size_t{0}, num_k))
	{
		acc = ct::mma(aView.load_masked(bx, k), bView.load_masked(k, by), acc);
	}
	auto initial_c = cView.load_masked(bx, by);
	cView.store_masked(alpha * acc + beta * initial_c, bx, by);
}

template<unsigned int TILE_M, unsigned int TILE_N, unsigned int TILE_K>
void sgemm_gpu_cuda_tile(
	const float *A, const float *B, float *C,
	int N, int M, int K, float alpha, float beta)
{
	dim3 grid(
		(N + TILE_M - 1) / TILE_M,
		(M + TILE_N - 1) / TILE_N);
	gemm_tile<TILE_M, TILE_N, TILE_K><<<grid, 1>>>(
		A, B, C, N, K, M, alpha, beta);
}

void sgemm_gpu_cuda_tile_32x32x16(
	const float *A, const float *B, float *C,
	int N, int M, int K, float alpha, float beta)
{
	sgemm_gpu_cuda_tile<32, 32, 16>(A, B, C, N, M, K, alpha, beta);
}

void sgemm_gpu_cuda_tile_64x64x16(
	const float *A, const float *B, float *C,
	int N, int M, int K, float alpha, float beta)
{
	sgemm_gpu_cuda_tile<64, 64, 16>(A, B, C, N, M, K, alpha, beta);
}