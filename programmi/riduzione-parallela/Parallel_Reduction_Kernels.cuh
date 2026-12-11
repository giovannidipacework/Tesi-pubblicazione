#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cuda_tile.h>

constexpr unsigned int NUM_LOAD = 4;

template <typename Kernel>
unsigned int parallel_reduction_occupancy_blocks( Kernel kernel, int n_threads, unsigned int size)
{
    int num_sms;
    int blocks_per_sm;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor( &blocks_per_sm, kernel, n_threads, n_threads * sizeof(float));

    const unsigned int input_blocks = (size + n_threads - 1) / n_threads;
    const unsigned int resident_blocks = blocks_per_sm * num_sms;
    return resident_blocks < input_blocks ? resident_blocks : input_blocks;
}

//------------------------------------------------------
//Il codice esegue la somma parallela degli elementi di un array su GPU in CUDA, dimezzando progressivamente il numero di coppie ad ogni iterazione tramite accessi diretti alla memoria globale.
__global__ void parallel_reduction_global_naive_kernel( float *data, unsigned int stride, unsigned int size)
{
    const unsigned int pair = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int index = pair * (2 * stride);

    if (index + stride < size)
        data[index] += data[index + stride];
}
void parallel_reduction_global_naive(float *data, int n_threads, unsigned int size)
{
    for (unsigned int stride = 1; stride < size; stride *= 2)
    {
        const unsigned int pair_count = (size + 2 * stride - 1) / (2 * stride);
        const unsigned int n_blocks = (pair_count + n_threads - 1) / n_threads;
        parallel_reduction_global_naive_kernel<<<n_blocks, n_threads>>>(
            data, stride, size);
    }
}

//------------------------------------------------------
// Il codice esegue una somma parallela su GPU in CUDA sfruttando la shared memory per ridurre i dati all'interno di ogni blocco e alternando due buffer temporanei (ping-pong) sull'host per combinare i risultati parziali fino alla somma finale.
__global__ void parallel_reduction_shared_kernel( float *output, const float *input, unsigned int size)
{
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    extern __shared__ float s_data[];

    s_data[threadIdx.x] = index < size ? input[index] : 0.0f;
    __syncthreads();

    for (unsigned int stride = 1; stride < blockDim.x; stride *= 2)
    {
        if (index % (2 * stride) == 0)
            s_data[threadIdx.x] += s_data[threadIdx.x + stride];
        __syncthreads();
    }

    if (threadIdx.x == 0)
        output[blockIdx.x] = s_data[0];
}
void parallel_reduction_shared(const float *input, float *partial_a, float *partial_b, int n_threads, unsigned int size, unsigned int, const float **result)
{
    const float *source = input;
    float *destination = partial_a;

    while (size > 1)
    {
        const unsigned int n_blocks = (size + n_threads - 1) / n_threads;
        parallel_reduction_shared_kernel<<<n_blocks, n_threads,
                                            n_threads * sizeof(float)>>>(
            destination, source, size);

        source = destination;
        size = n_blocks;
        destination = destination == partial_a ? partial_b : partial_a;
    }

    *result = source;
}

//------------------------------------------------------
// sostituisce la lenta operazione di modulo (%) con una più veloce maschera bitwise AND (&) per selezionare i thread attivi ad ogni iterazione.
__global__ void parallel_reduction_shared_bitwise_kernel( float *output, const float *input, unsigned int size)
{
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    extern __shared__ float s_data[];

    s_data[threadIdx.x] = index < size ? input[index] : 0.0f;
    __syncthreads();

    for (unsigned int stride = 1; stride < blockDim.x; stride *= 2)
    {
        if ((index & (2 * stride - 1)) == 0)
            s_data[threadIdx.x] += s_data[threadIdx.x + stride];
        __syncthreads();
    }

    if (threadIdx.x == 0)
        output[blockIdx.x] = s_data[0];
}
void parallel_reduction_shared_bitwise(const float *input, float *partial_a, float *partial_b, int n_threads, unsigned int size, unsigned int, const float **result)
{
    const float *source = input;
    float *destination = partial_a;

    while (size > 1)
    {
        const unsigned int n_blocks = (size + n_threads - 1) / n_threads;
        parallel_reduction_shared_bitwise_kernel<<<n_blocks, n_threads,
                                                    n_threads * sizeof(float)>>>(
            destination, source, size);

        source = destination;
        size = n_blocks;
        destination = destination == partial_a ? partial_b : partial_a;
    }

    *result = source;
}

//------------------------------------------------------
//raggruppando i thread attivi in modo contiguo (shared_index = 2 * stride * threadIdx.x) per eliminare la warp divergence, introducendo però dei bank conflicts negli accessi in memoria condivisa.
__global__ void parallel_reduction_shared_interleaved_kernel( float *output, const float *input, unsigned int size)
{
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    extern __shared__ float s_data[];

    s_data[threadIdx.x] = index < size ? input[index] : 0.0f;
    __syncthreads();

    for (unsigned int stride = 1; stride < blockDim.x; stride *= 2)
    {
        const unsigned int shared_index = 2 * stride * threadIdx.x;
        if (shared_index < blockDim.x)
            s_data[shared_index] += s_data[shared_index + stride];
        __syncthreads();
    }

    if (threadIdx.x == 0)
        output[blockIdx.x] = s_data[0];
}
void parallel_reduction_shared_interleaved(const float *input, float *partial_a, float *partial_b, int n_threads, unsigned int size, unsigned int, const float **result)
{
    const float *source = input;
    float *destination = partial_a;

    while (size > 1)
    {
        const unsigned int n_blocks = (size + n_threads - 1) / n_threads;
        parallel_reduction_shared_interleaved_kernel<<<n_blocks, n_threads,
                                                        n_threads * sizeof(float)>>>(
            destination, source, size);

        source = destination;
        size = n_blocks;
        destination = destination == partial_a ? partial_b : partial_a;
    }

    *result = source;
}

//------------------------------------------------------
// utilizzando l'indirizzamento sequenziale (stride dimezzato a partire da blockDim.x / 2 e threadIdx.x < stride), che elimina contemporaneamente sia la warp divergence sia i bank conflicts in memoria condivisa.
__global__ void parallel_reduction_shared_sequential_kernel(
    float *output, const float *input, unsigned int size)
{
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    extern __shared__ float s_data[];

    s_data[threadIdx.x] = index < size ? input[index] : 0.0f;
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
            s_data[threadIdx.x] += s_data[threadIdx.x + stride];
        __syncthreads();
    }

    if (threadIdx.x == 0)
        output[blockIdx.x] = s_data[0];
}
void parallel_reduction_shared_sequential(const float *input, float *partial_a, float *partial_b, int n_threads, unsigned int size, unsigned int, const float **result)
{
    const float *source = input;
    float *destination = partial_a;

    while (size > 1)
    {
        const unsigned int n_blocks = (size + n_threads - 1) / n_threads;
        parallel_reduction_shared_sequential_kernel<<<n_blocks, n_threads,
                                                       n_threads * sizeof(float)>>>(
            destination, source, size);

        source = destination;
        size = n_blocks;
        destination = destination == partial_a ? partial_b : partial_a;
    }

    *result = source;
}

//------------------------------------------------------
// utilizzando un grid-stride loop per far accumulare più elementi a ciascun thread in fase di lettura, permettendo di ridurre array di qualsiasi dimensione con soli due lanci di kernel fisse ed eliminando la necessità del ping-pong buffering.
__global__ void parallel_reduction_shared_grid_strided_kernel(
    float *output, const float *input, unsigned int size)
{
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    extern __shared__ float s_data[];

    float sum = 0.0f;
    for (unsigned int i = index; i < size; i += blockDim.x * gridDim.x)
        sum += input[i];
    s_data[threadIdx.x] = sum;
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
            s_data[threadIdx.x] += s_data[threadIdx.x + stride];
        __syncthreads();
    }

    if (threadIdx.x == 0)
        output[blockIdx.x] = s_data[0];
}
void parallel_reduction_shared_grid_strided( const float *input, float *partial_a, float *, int n_threads, unsigned int size, unsigned int n_blocks, const float **result)
{
    parallel_reduction_shared_grid_strided_kernel<<<n_blocks, n_threads, n_threads * sizeof(float)>>>(partial_a, input, size);
    parallel_reduction_shared_grid_strided_kernel<<<1, n_threads, n_threads * sizeof(float)>>>(partial_a, partial_a, n_blocks);
    *result = partial_a;
}

//------------------------------------------------------
// tramite il loop unrolling delle letture (NUM_LOAD) su più registri indipendenti per aumentare l'Instruction-Level Parallelism (ILP) e mascherare la latenza della memoria globale
__global__ void parallel_reduction_shared_i_o_kernel(float *output, const float *input, unsigned int size)
{
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int grid_stride = blockDim.x * gridDim.x;
    extern __shared__ float s_data[];

    float register_sums[NUM_LOAD] = {};
    for (unsigned int i = index; i < size; i += grid_stride * NUM_LOAD)
    {
        for (unsigned int step = 0; step < NUM_LOAD; ++step)
        {
            const unsigned int load_index = i + step * grid_stride;
            if (load_index < size)
                register_sums[step] += input[load_index];
        }
    }

    for (unsigned int step = 1; step < NUM_LOAD; ++step)
        register_sums[0] += register_sums[step];
    s_data[threadIdx.x] = register_sums[0];
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
            s_data[threadIdx.x] += s_data[threadIdx.x + stride];
        __syncthreads();
    }

    if (threadIdx.x == 0)
        output[blockIdx.x] = s_data[0];
}
void parallel_reduction_shared_i_o(const float *input, float *partial_a, float *, int n_threads, unsigned int size, unsigned int n_blocks, const float **result)
{
    parallel_reduction_shared_i_o_kernel<<<n_blocks, n_threads, n_threads * sizeof(float)>>>(partial_a, input, size);
    parallel_reduction_shared_i_o_kernel<<<1, n_threads, n_threads * sizeof(float)>>>(partial_a, partial_a, n_blocks);
    *result = partial_a;
}

//------------------------------------------------------
// adotta l'API moderna dei CUDA Cooperative Groups (cg::this_thread_block() e block.sync()) al posto delle primitive tradizionali per rendere la sincronizzazione dei thread più esplicita, modulare e sicura.
__global__ void parallel_reduction_shared_cooperative_groups_kernel( float *output, const float *input, unsigned int size)
{
    namespace cg = cooperative_groups;
    
    const cg::thread_block block = cg::this_thread_block();
    const unsigned int thread = block.thread_index().x;
    const unsigned int index = blockIdx.x * blockDim.x + thread;
    extern __shared__ float s_data[];

    float sum = 0.0f;
    for (unsigned int i = index; i < size; i += blockDim.x * gridDim.x)
        sum += input[i];
    s_data[thread] = sum;
    block.sync();

    for (unsigned int stride = block.group_dim().x / 2; stride > 0; stride >>= 1)
    {
        if (thread < stride)
            s_data[thread] += s_data[thread + stride];
        block.sync();
    }

    if (thread == 0)
        output[blockIdx.x] = s_data[0];
}
void parallel_reduction_shared_cooperative_groups( const float *input, float *partial_a, float *, int n_threads, unsigned int size, unsigned int n_blocks, const float **result)
{
    parallel_reduction_shared_cooperative_groups_kernel<<< n_blocks, n_threads, n_threads * sizeof(float)>>>(partial_a, input, size);
    parallel_reduction_shared_cooperative_groups_kernel<<< 1, n_threads, n_threads * sizeof(float)>>>(partial_a, partial_a, n_blocks);
    *result = partial_a;
}

//------------------------------------------------------
// modello di programmazione moderno CUDA Tiles (::cuda::tiles e __tile_global__), che astrae la gestione manuale di singoli thread, shared memory e sincronizzazioni trattando direttamente interi blocchi di dati (tile) tramite viste tensoriali (partition_view).
template<unsigned int TILE_SIZE>
__tile_global__ void reduce_tile(const float* input, float* partials, unsigned int input_size)
{
    namespace ct = ::cuda::tiles;
    using namespace ct::literals;

    // Get index of the current tile
    const auto bid = ct::bid().x;

    // Create a view of the input
    auto input_view = ct::partition_view{
        ct::tensor_span{input, ct::extents{input_size}},
        ct::shape<TILE_SIZE>{}
    };

    // Create a view of the partials
    auto partial_view = ct::partition_view{
        ct::tensor_span{partials, ct::extents{ct::num_blocks().x}},
        ct::shape<1>{}
    };

    // Load values from the input view into a tile and compute the sum
    auto values = input_view.load_masked(bid);
    auto sum = ct::sum(values, 0_ic);
    // Store the sum into the partials view
    partial_view.store(sum, bid);
}

template<unsigned int TILE_SIZE>
const float* reduce_tiles( const float* input, float* partial_a, float* partial_b, unsigned int size)
{
    const float* source = input;
    float* destination = partial_a;

    while (size > 1) {
        // Number of tiles needed to cover the input
        const unsigned int num_tiles = (size + TILE_SIZE - 1) / TILE_SIZE;
        reduce_tile<TILE_SIZE><<<num_tiles, 1>>>(source, destination, size);

        size = num_tiles;
        // Swap source and destination for the next iteration
        source = destination;
        destination = (destination == partial_a) ? partial_b : partial_a;
    }

    return source;
}