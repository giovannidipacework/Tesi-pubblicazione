# Tesi e programmi CUDA

Questa repository contiene i PDF finali della tesi e delle presentazioni, insieme ai sorgenti dei programmi usati negli esperimenti.

## Documenti

- [Tesi](documenti/tesi_Dipace.pdf)
- [Presentazione](documenti/slide_presentazione_Dipace.pdf)
- [Discussione](documenti/slide_discussione_Dipace.pdf)

## Programmi

- `programmi/convoluzione-2d/`: convoluzione 2D, implementazioni CPU e CUDA
- `programmi/riduzione-parallela/`: riduzione parallela, implementazioni CPU e CUDA
- `programmi/sgemm/`: SGEMM, implementazioni CPU e CUDA

I file `*_end_end.cu` e `*_end_to_end.cu` sono programmi autonomi, ciascuno con il proprio `main`.

## Compilazione

Le versioni CPU richiedono un compilatore C++17. Le versioni CUDA richiedono NVIDIA CUDA Toolkit con supporto CUDA Tile; i sorgenti CUDA Tile richiedono C++20 e l'opzione `-enable-tile`.

Esempi per GPU con architettura SM 8.6 (RTX 3060); sostituire `sm_86` con l'architettura della GPU in uso.

### Convoluzione 2D

```sh
cd programmi/convoluzione-2d
mkdir -p build
g++ -O3 -std=c++17 CPU_Convolution.cpp -o build/CPU_Convolution
nvcc -O3 -std=c++20 -enable-tile -arch=sm_86 -I. Convolution_CUDA.cu -o build/Convolution_CUDA
nvcc -O3 -std=c++20 -enable-tile -arch=sm_86 -I. Convolution_CUDA_end_end.cu -o build/Convolution_CUDA_end_end
```

### Riduzione parallela

```sh
cd programmi/riduzione-parallela
mkdir -p build
g++ -O3 -std=c++17 CPU_Reduction.cpp -o build/CPU_Reduction
nvcc -O3 -std=c++20 -enable-tile -arch=sm_86 -I. Parallel_Reduction_CUDA.cu -o build/Parallel_Reduction_CUDA
nvcc -O3 -std=c++20 -enable-tile -arch=sm_86 -I. Parallel_Reduction_CUDA_end_end.cu -o build/Parallel_Reduction_CUDA_end_end
```

### SGEMM

```sh
cd programmi/sgemm
mkdir -p build
g++ -O3 -std=c++17 CPU_sgemm.cpp -o build/CPU_sgemm
nvcc -O3 -std=c++20 -enable-tile -arch=sm_86 -I. sgemm_CUDA.cu -o build/sgemm_CUDA
nvcc -O3 -std=c++20 -enable-tile -arch=sm_86 -I. sgemm_CUDA_end_to_end.cu -o build/sgemm_CUDA_end_to_end
```

La compilazione dei sorgenti CPU e CUDA è stata verificata con GCC e CUDA Toolkit 13.5. Non è stato eseguito un benchmark completo.

## Academic Context

University: University of Pisa
Thesis year: 2026
Author: Giovanni Dipace

## License

This project is for academic use. Usage for educational or portfolio purposes is allowed.
