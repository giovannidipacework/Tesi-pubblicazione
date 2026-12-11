#include <cuda_runtime.h>
#include <cuda_tile.h>
#include <cstddef>

#define BLOCK_DIM   16
#define MAX_FILTER_LENGTH 128

__global__ void

//------------------------------------------------------
// convoluzione 2D su GPU in CUDA in versione naive (con zero-padding ai bordi), assegnando a ciascun thread il calcolo di un singolo pixel di output tramite letture ripetute dell'immagine e del filtro direttamente dalla memoria globale.
convolution_gpu_naive_kernel(float *d_output, float *d_input, float *d_filter, int num_row, int num_col, int filter_size)
{
    int idx_x = blockDim.x * blockIdx.x + threadIdx.x;
    int idx_y = blockDim.y * blockIdx.y + threadIdx.y;

    if (idx_x >= num_col || idx_y >= num_row)
        return;

    float result = 0.f;
    for (int filter_row = -filter_size / 2; filter_row <= filter_size / 2; ++filter_row)
    {
        for (int filter_col = -filter_size / 2; filter_col <= filter_size / 2; ++filter_col)
        {
            // Find the global position to apply the given filter
            int image_row = idx_y + filter_row;
            int image_col = idx_x + filter_col;

            float image_value = (image_row >= 0 && image_row < num_row && image_col >= 0 && image_col < num_col) ?
                                            d_input[image_row * num_col + image_col] : 0.f;
            float filter_value = d_filter[(filter_row + filter_size / 2) * filter_size + filter_col + filter_size / 2];

            result += image_value * filter_value;
        }
    }

    d_output[idx_y * num_col + idx_x] = result;
}

void convolution_gpu_naive(float *d_output, float *d_input, float *d_filter, int num_row, int num_col, int filter_size)
{
    dim3 dimBlock(BLOCK_DIM, BLOCK_DIM);
    dim3 dimGrid((num_col + BLOCK_DIM - 1) / BLOCK_DIM, (num_row + BLOCK_DIM - 1) / BLOCK_DIM);
    convolution_gpu_naive_kernel<<<dimGrid, dimBlock>>>(d_output, d_input, d_filter, num_row, num_col, filter_size);
}

//------------------------------------------------------
// caricamento del filtro nella memoria costante (__constant__), così da sfruttare la cache dedicata e il broadcasting hardware dato che tutti i thread leggono lo stesso peso ad ogni passo.
__constant__ float c_filter[MAX_FILTER_LENGTH * MAX_FILTER_LENGTH];

__global__ void
convolution_gpu_constant_mem_kernel(float *d_output, float *d_input, float *d_filter, int num_row, int num_col, int filter_size)
{
    int idx_x = blockDim.x * blockIdx.x + threadIdx.x;
    int idx_y = blockDim.y * blockIdx.y + threadIdx.y;

    if (idx_x >= num_col || idx_y >= num_row)
        return;

    float result = 0.f;
    for (int filter_row = -filter_size / 2; filter_row <= filter_size / 2; ++filter_row)
    {
        for (int filter_col = -filter_size / 2; filter_col <= filter_size / 2; ++filter_col)
        {
            int image_row = idx_y + filter_row;
            int image_col = idx_x + filter_col;

            float image_value = (image_row >= 0 && image_row < num_row && image_col >= 0 && image_col < num_col) ?
                                            d_input[image_row * num_col + image_col] : 0.f;
            float filter_value = c_filter[(filter_row + filter_size / 2) * filter_size + filter_col + filter_size / 2];

            result += image_value * filter_value;
        }
    }

    d_output[idx_y * num_col + idx_x] = result;
}
void convolution_gpu_constant_mem(float *d_output, float *d_input, float *d_filter, int num_row, int num_col, int filter_size)
{
    cudaMemcpyToSymbol(c_filter, d_filter, filter_size * filter_size * sizeof(float), 0, cudaMemcpyDeviceToDevice);

    dim3 dimBlock(BLOCK_DIM, BLOCK_DIM);
    dim3 dimGrid((num_col + BLOCK_DIM - 1) / BLOCK_DIM, (num_row + BLOCK_DIM - 1) / BLOCK_DIM);
    convolution_gpu_constant_mem_kernel<<<dimGrid, dimBlock>>>(d_output, d_input, d_filter, num_row, num_col, filter_size);
}

//------------------------------------------------------
// memoria costante (__constant__) per il filtro e il tiling in shared memory per l'immagine, caricando cooperativamente sia il blocco centrale sia i bordi circostanti (halo) nella veloce memoria condivisa per minimizzare le letture dalla memoria globale
__global__ void
convolution_gpu_tiling_kernel(float *d_output, float *d_input, float *d_filter, int num_row, int num_col, int filter_size)
{
    int idx_x = blockDim.x * blockIdx.x + threadIdx.x;
    int idx_y = blockDim.y * blockIdx.y + threadIdx.y;
    
    int pad_size = filter_size / 2;
    int tile_size = BLOCK_DIM + 2 * pad_size;

    extern __shared__ float s_input[];

    for (int row = 0; row <= tile_size / BLOCK_DIM; row++)
    {
        for (int col = 0; col <= tile_size / BLOCK_DIM; col++)
        {
            int idx_row = idx_y + BLOCK_DIM * row - pad_size;   // input data index row
            int idx_col = idx_x + BLOCK_DIM * col - pad_size;   // input data index column
            int fid_row = threadIdx.y + BLOCK_DIM * row; // filter index row
            int fid_col = threadIdx.x + BLOCK_DIM * col; // filter index column
            
            if (fid_row >= tile_size || fid_col >= tile_size)   continue;

            s_input[tile_size * fid_row + fid_col] = \
                (idx_row >= 0 && idx_row < num_row && idx_col >= 0 && idx_col < num_col) ? 
                    d_input[num_col * idx_row + idx_col] : 0.f;
        }
    }
    __syncthreads();
    float result = 0.f;

    for (int filter_row = -filter_size / 2; filter_row <= filter_size / 2; ++filter_row)
    {
        for (int filter_col = -filter_size / 2; filter_col <= filter_size / 2; ++filter_col)
        {
            // Find the global position to apply the given filter            
            int image_row = threadIdx.y + pad_size + filter_row;
            int image_col = threadIdx.x + pad_size + filter_col;

            float image_value  = s_input[tile_size * image_row + image_col];            
            float filter_value = c_filter[(filter_row + filter_size / 2) * filter_size + filter_col + filter_size / 2];

            result += image_value * filter_value;
        }
    }

    if (idx_x < num_col && idx_y < num_row)
        d_output[idx_y * num_col + idx_x] = result;
}
void convolution_gpu_tiling(float *d_output, float *d_input, float *d_filter, int num_row, int num_col, int filter_size)
{
    cudaMemcpyToSymbol(c_filter, d_filter, filter_size * filter_size * sizeof(float), 0, cudaMemcpyDeviceToDevice);

    dim3 dimBlock(BLOCK_DIM, BLOCK_DIM);
    dim3 dimGrid((num_col + BLOCK_DIM - 1) / BLOCK_DIM, (num_row + BLOCK_DIM - 1) / BLOCK_DIM);
    int shared_mem_size = (2*filter_size+BLOCK_DIM) * (2*filter_size+BLOCK_DIM) * sizeof(float);
    convolution_gpu_tiling_kernel<<<dimGrid, dimBlock, shared_mem_size, 0 >>>(d_output, d_input, d_filter, num_row, num_col, filter_size);
}

//------------------------------------------------------
// CUDA Tiles (cuda::tiles e __tile_global__), elaborando gruppi contigui (TILE_SIZE) di pixel di output linearizzati tramite operazioni vettoriali su tile (ct::iota), maschere booleane per il zero-padding ai bordi e caricamenti/salvataggi mascherati (ct::load_masked e store_masked).
template<unsigned int TILE_SIZE>
__tile_global__ void convolution_gpu_cuda_tile_kernel(
    const float* input,
    float* output,
    const float* filter,
    std::size_t num_row,
    std::size_t num_col,
    int filter_size)
{
    namespace ct = cuda::tiles;
    using IndexTile = ct::tile<long long, ct::shape<TILE_SIZE>>;
    using ValueTile = ct::tile<float, ct::shape<TILE_SIZE>>;

    auto [bx, by, bz] = ct::bid();
    const std::size_t element_count = num_row * num_col;
    auto offsets = static_cast<long long>(bx * TILE_SIZE) + ct::iota<IndexTile>();
    auto output_mask = offsets < static_cast<long long>(element_count);
    auto rows = offsets / static_cast<long long>(num_col);
    auto cols = offsets % static_cast<long long>(num_col);

    auto result = ct::full<ValueTile>(0.0f);
    const int radius = filter_size / 2;

    for (int fr = 0; fr < filter_size; ++fr) {
        for (int fc = 0; fc < filter_size; ++fc) {
            auto input_rows = rows + fr - radius;
            auto input_cols = cols + fc - radius;
            auto mask = output_mask &
                        (input_rows >= 0) &
                        (input_rows < static_cast<long long>(num_row)) &
                        (input_cols >= 0) &
                        (input_cols < static_cast<long long>(num_col));
            auto input_offsets = input_rows * static_cast<long long>(num_col) + input_cols;
            auto input_values =
                ct::load_masked(input + input_offsets, mask, 0.0f);
            const float filter_value = filter[fr * filter_size + fc];
            result = result + input_values * filter_value;
        }
    }

    auto output_view = ct::partition_view{
        ct::tensor_span{output, ct::extents{element_count}},
        ct::shape<TILE_SIZE>{}};
    output_view.store_masked(result, bx);
}

template<unsigned int TILE_SIZE>
void convolution_gpu_cuda_tile_impl(
    float* d_output,
    float* d_input,
    float* d_filter,
    int num_row,
    int num_col,
    int filter_size)
{
    const std::size_t element_count =
        static_cast<std::size_t>(num_row) * num_col;
    const std::size_t num_tiles =
        (element_count + TILE_SIZE - 1) / TILE_SIZE;

    convolution_gpu_cuda_tile_kernel<TILE_SIZE><<<num_tiles, 1>>>(
        d_input, d_output, d_filter,
        static_cast<std::size_t>(num_row),
        static_cast<std::size_t>(num_col),
        filter_size);
}

inline void convolution_gpu_cuda_tile(
    float* d_output, float* d_input, float* d_filter,
    int num_row, int num_col, int filter_size)
{
    convolution_gpu_cuda_tile_impl<256>(
        d_output, d_input, d_filter, num_row, num_col, filter_size);
}

inline void convolution_gpu_cuda_tile_512(
    float* d_output, float* d_input, float* d_filter,
    int num_row, int num_col, int filter_size)
{
    convolution_gpu_cuda_tile_impl<512>(
        d_output, d_input, d_filter, num_row, num_col, filter_size);
}

inline void convolution_gpu_cuda_tile_1024(
    float* d_output, float* d_input, float* d_filter,
    int num_row, int num_col, int filter_size)
{
    convolution_gpu_cuda_tile_impl<1024>(
        d_output, d_input, d_filter, num_row, num_col, filter_size);
}

inline void convolution_gpu_cuda_tile_2048(
    float* d_output, float* d_input, float* d_filter,
    int num_row, int num_col, int filter_size)
{
    convolution_gpu_cuda_tile_impl<2048>(
        d_output, d_input, d_filter, num_row, num_col, filter_size);
}