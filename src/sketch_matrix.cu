#include "sketch_matrix.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace mpqr {
namespace detail {
namespace {

void validate_sketch_parameters(int rows, int cols, int matrix_columns) {
    if (rows <= 0 || cols <= 0 || matrix_columns <= 0) {
        throw std::invalid_argument(
            "sketch matrix dimensions and matrix column count must be positive");
    }
}

std::size_t checked_sign_entry_count(int rows, int cols) {
    validate_sketch_parameters(rows, cols, 1);
    if (rows < kSignEntriesPerColumn) {
        throw std::invalid_argument(
            "sparse-sign sketch requires at least 8 sketch rows");
    }

    const std::size_t entry_count = checked_matrix_size(
        cols, kSignEntriesPerColumn, "sparse-sign entry count");
    if (entry_count >
        static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error(
            "sparse-sign entry count exceeds the 32-bit custom index range");
    }
    return entry_count;
}

std::size_t checked_sign_row_offset_count(int rows, int cols) {
    (void)checked_sign_entry_count(rows, cols);
    return static_cast<std::size_t>(rows) + 1;
}

std::size_t checked_sign_row_count(int rows, int cols) {
    (void)checked_sign_entry_count(rows, cols);
    return static_cast<std::size_t>(rows);
}

std::size_t checked_gaussian_storage_size(int rows, int cols) {
    std::size_t count =
        checked_matrix_size(rows, cols, "Gaussian sketch matrix");
    if ((count & 1U) != 0U) {
        if (count == std::numeric_limits<std::size_t>::max()) {
            throw std::overflow_error(
                "Gaussian sketch padded size overflows std::size_t");
        }
        ++count;
    }
    return count;
}

__device__ __forceinline__ std::uint64_t splitmix64(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

__device__ __forceinline__ std::uint64_t sign_random_word(
    std::uint64_t seed,
    int column,
    int entry,
    std::uint64_t stream) {
    std::uint64_t key = seed ^ stream;
    key ^= 0x9e3779b97f4a7c15ULL *
           (static_cast<std::uint64_t>(column) + 1ULL);
    key ^= 0xbf58476d1ce4e5b9ULL *
           (static_cast<std::uint64_t>(entry) + 1ULL);
    return splitmix64(key);
}

__device__ __forceinline__ int random_integer_below(std::uint64_t seed,
                                                     int column,
                                                     int entry,
                                                     int bound) {
    const std::uint64_t random = sign_random_word(
        seed, column, entry, 0x632be59bd9b4e019ULL);
    const std::uint32_t high_word = static_cast<std::uint32_t>(random >> 32);
    return static_cast<int>(
        (static_cast<std::uint64_t>(high_word) *
         static_cast<std::uint32_t>(bound)) >>
        32);
}

__device__ __forceinline__ int random_sign_value(std::uint64_t seed,
                                                  int column,
                                                  int entry) {
    const std::uint64_t random = sign_random_word(
        seed, column, entry, 0xd1b54a32d192ed03ULL);
    return (random & 1ULL) == 0ULL ? -1 : 1;
}

// Floyd's algorithm samples a uniform eight-element subset without
// replacement using only eight random integers and a tiny local array.
__device__ __forceinline__ void sample_distinct_sign_rows(
    std::uint64_t seed,
    int column,
    int rows,
    int* sampled_rows) {
#pragma unroll
    for (int entry = 0; entry < kSignEntriesPerColumn; ++entry) {
        const int upper = rows - kSignEntriesPerColumn + entry;
        const int candidate =
            random_integer_below(seed, column, entry, upper + 1);
        bool duplicate = false;
#pragma unroll
        for (int previous = 0; previous < kSignEntriesPerColumn; ++previous) {
            if (previous < entry && sampled_rows[previous] == candidate) {
                duplicate = true;
            }
        }
        sampled_rows[entry] = duplicate ? upper : candidate;
    }
}

__global__ void count_sign_rows_kernel(int* row_offsets,
                                       int rows,
                                       int cols,
                                       std::uint64_t seed) {
    for (int column = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
         column < cols;
         column += static_cast<int>(blockDim.x) * gridDim.x) {
        int sampled_rows[kSignEntriesPerColumn];
        sample_distinct_sign_rows(seed, column, rows, sampled_rows);
#pragma unroll
        for (int entry = 0; entry < kSignEntriesPerColumn; ++entry) {
            atomicAdd(row_offsets + sampled_rows[entry] + 1, 1);
        }
    }
}

__global__ void prefix_sum_sign_row_offsets_kernel(int* row_offsets,
                                                   int rows) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    int running_total = 0;
    for (int row = 0; row < rows; ++row) {
        const int row_count = row_offsets[row + 1];
        row_offsets[row] = running_total;
        running_total += row_count;
    }
    row_offsets[rows] = running_total;
}

template <typename T>
__global__ void fill_sign_csr_kernel(int* row_write_positions,
                                     int* column_indices,
                                     T* values,
                                     int rows,
                                     int cols,
                                     std::uint64_t seed,
                                     T scale) {
    for (int column = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
         column < cols;
         column += static_cast<int>(blockDim.x) * gridDim.x) {
        int sampled_rows[kSignEntriesPerColumn];
        sample_distinct_sign_rows(seed, column, rows, sampled_rows);
#pragma unroll
        for (int entry = 0; entry < kSignEntriesPerColumn; ++entry) {
            const int destination =
                atomicAdd(row_write_positions + sampled_rows[entry], 1);
            column_indices[destination] = column;
            values[destination] =
                static_cast<T>(random_sign_value(seed, column, entry)) * scale;
        }
    }
}

template <typename T>
__global__ void sparse_sign_spmm_kernel(const int* row_offsets,
                                        const int* column_indices,
                                        const T* values,
                                        int sketch_rows,
                                        const T* input,
                                        int input_rows,
                                        int dense_columns,
                                        T* output,
                                        std::size_t task_count) {
    constexpr int warp_size = 32;
    const int lane = static_cast<int>(threadIdx.x) & (warp_size - 1);
    const int warp_in_block = static_cast<int>(threadIdx.x) / warp_size;
    const int warps_per_block = static_cast<int>(blockDim.x) / warp_size;

    extern __shared__ unsigned char shared_storage[];
    int* shared_columns = reinterpret_cast<int*>(shared_storage);
    T* shared_values = reinterpret_cast<T*>(shared_columns + blockDim.x);

    for (std::size_t task = static_cast<std::size_t>(blockIdx.x);
         task < task_count;
         task += static_cast<std::size_t>(gridDim.x)) {
        const int row = static_cast<int>(task % sketch_rows);
        const int column_tile = static_cast<int>(task / sketch_rows);
        const int dense_column =
            column_tile * warps_per_block + warp_in_block;
        const int begin = row_offsets[row];
        const int end = row_offsets[row + 1];

        T sum = static_cast<T>(0);
        for (int base = begin; base < end;
             base += static_cast<int>(blockDim.x)) {
            const int sparse_entry = base + static_cast<int>(threadIdx.x);
            if (sparse_entry < end) {
                shared_columns[threadIdx.x] =
                    column_indices[sparse_entry];
                shared_values[threadIdx.x] = values[sparse_entry];
            }
            __syncthreads();

            const int remaining = end - base;
            const int entries_in_tile =
                remaining < static_cast<int>(blockDim.x)
                    ? remaining
                    : static_cast<int>(blockDim.x);
            if (dense_column < dense_columns) {
                for (int local_entry = lane;
                     local_entry < entries_in_tile;
                     local_entry += warp_size) {
                    const int input_row = shared_columns[local_entry];
                    sum += shared_values[local_entry] *
                           input[static_cast<std::size_t>(input_row) +
                                 static_cast<std::size_t>(dense_column) *
                                     input_rows];
                }
            }
            __syncthreads();
        }

        for (int offset = warp_size / 2; offset > 0; offset /= 2) {
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
        }
        if (lane == 0 && dense_column < dense_columns) {
            output[static_cast<std::size_t>(row) +
                   static_cast<std::size_t>(dense_column) * sketch_rows] = sum;
        }
        __syncthreads();
    }
}

template <typename T>
void apply_sparse_sign_sketch(CudaContext& context,
                              const int* row_offsets,
                              const int* column_indices,
                              const T* values,
                              int sketch_rows,
                              int input_rows,
                              int dense_columns,
                              const T* input,
                              T* output) {
    constexpr int threads = 256;
    constexpr int warps_per_block = threads / 32;
    const int column_tiles =
        (dense_columns + warps_per_block - 1) / warps_per_block;
    const std::size_t task_count = checked_matrix_size(
        sketch_rows, column_tiles, "custom sparse-sign multiplication tasks");
    const int blocks =
        static_cast<int>(std::min<std::size_t>(task_count, 65535));
    const std::size_t shared_bytes =
        static_cast<std::size_t>(threads) * (sizeof(int) + sizeof(T));

    sparse_sign_spmm_kernel<<<blocks,
                              threads,
                              shared_bytes,
                              context.stream.get()>>>(row_offsets,
                                                      column_indices,
                                                      values,
                                                      sketch_rows,
                                                      input,
                                                      input_rows,
                                                      dense_columns,
                                                      output,
                                                      task_count);
    CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void generate_gaussian_values(curandGenerator_t generator,
                              T* values,
                              std::size_t count);

template <>
void generate_gaussian_values<float>(curandGenerator_t generator,
                                     float* values,
                                     std::size_t count) {
    CURAND_CHECK(curandGenerateNormal(generator, values, count, 0.0f, 1.0f));
}

template <>
void generate_gaussian_values<double>(curandGenerator_t generator,
                                      double* values,
                                      std::size_t count) {
    CURAND_CHECK(
        curandGenerateNormalDouble(generator, values, count, 0.0, 1.0));
}

template <typename T>
void apply_gaussian_gemm(CudaContext& context,
                         int rows,
                         int cols,
                         int matrix_columns,
                         const T* sketch,
                         const T* input,
                         T* output) {
    const T one = static_cast<T>(1);
    const T zero = static_cast<T>(0);
    if constexpr (std::is_same<T, float>::value) {
        CUBLAS_CHECK(cublasSgemm(context.blas.get(),
                                 CUBLAS_OP_N,
                                 CUBLAS_OP_N,
                                 rows,
                                 matrix_columns,
                                 cols,
                                 &one,
                                 sketch,
                                 rows,
                                 input,
                                 cols,
                                 &zero,
                                 output,
                                 rows));
    } else {
        CUBLAS_CHECK(cublasDgemm(context.blas.get(),
                                 CUBLAS_OP_N,
                                 CUBLAS_OP_N,
                                 rows,
                                 matrix_columns,
                                 cols,
                                 &one,
                                 sketch,
                                 rows,
                                 input,
                                 cols,
                                 &zero,
                                 output,
                                 rows));
    }
}

} // namespace

template <typename T>
SignSketch<T>::SignSketch(CudaContext& context,
                          int rows,
                          int cols,
                          int matrix_columns,
                          std::uint64_t seed,
                          const T* input,
                          T* output)
    : rows_(rows),
      cols_(cols),
      matrix_columns_(matrix_columns),
      row_offsets_(checked_sign_row_offset_count(rows, cols)),
      column_indices_(checked_sign_entry_count(rows, cols)),
      values_(checked_sign_entry_count(rows, cols)),
      row_write_positions_(checked_sign_row_count(rows, cols)),
      input_(input),
      output_(output) {
    validate_sketch_parameters(rows_, cols_, matrix_columns_);
    if (input_ == nullptr || output_ == nullptr) {
        throw std::invalid_argument(
            "sparse-sign sketch input and output pointers must not be null");
    }

    CUDA_CHECK(cudaMemsetAsync(row_offsets_.get(),
                               0,
                               row_offsets_.size() * sizeof(int),
                               context.stream.get()));
    count_sign_rows_kernel<<<kernel_blocks(static_cast<std::size_t>(cols_)),
                             256,
                             0,
                             context.stream.get()>>>(
        row_offsets_.get(), rows_, cols_, seed);
    CUDA_CHECK(cudaGetLastError());

    prefix_sum_sign_row_offsets_kernel<<<1, 1, 0, context.stream.get()>>>(
        row_offsets_.get(), rows_);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpyAsync(row_write_positions_.get(),
                               row_offsets_.get(),
                               static_cast<std::size_t>(rows_) * sizeof(int),
                               cudaMemcpyDeviceToDevice,
                               context.stream.get()));

    const T scale =
        static_cast<T>(1.0 / std::sqrt(kSignEntriesPerColumn));
    fill_sign_csr_kernel<<<kernel_blocks(static_cast<std::size_t>(cols_)),
                           256,
                           0,
                           context.stream.get()>>>(row_write_positions_.get(),
                                                  column_indices_.get(),
                                                  values_.get(),
                                                  rows_,
                                                  cols_,
                                                  seed,
                                                  scale);
    CUDA_CHECK(cudaGetLastError());
}

template <typename T>
void SignSketch<T>::apply(CudaContext& context) {
    apply_sparse_sign_sketch(context,
                             row_offsets_.get(),
                             column_indices_.get(),
                             values_.get(),
                             rows_,
                             cols_,
                             matrix_columns_,
                             input_,
                             output_);
}

template <typename T>
GaussianSketch<T>::GaussianSketch(CudaContext& context,
                                  int rows,
                                  int cols,
                                  int matrix_columns,
                                  std::uint64_t seed,
                                  const T* input,
                                  T* output)
    : rows_(rows),
      cols_(cols),
      matrix_columns_(matrix_columns),
      generator_(context.stream.get(), seed),
      values_(checked_gaussian_storage_size(rows, cols)),
      input_(input),
      output_(output) {
    validate_sketch_parameters(rows_, cols_, matrix_columns_);
    if (input_ == nullptr || output_ == nullptr) {
        throw std::invalid_argument(
            "Gaussian sketch input and output pointers must not be null");
    }

    generate_gaussian_values<T>(
        generator_.get(), values_.get(), values_.size());
}

template <typename T>
void GaussianSketch<T>::apply(CudaContext& context) {
    apply_gaussian_gemm(context,
                        rows_,
                        cols_,
                        matrix_columns_,
                        values_.get(),
                        input_,
                        output_);
}

template class SignSketch<float>;
template class SignSketch<double>;
template class GaussianSketch<float>;
template class GaussianSketch<double>;

} // namespace detail
} // namespace mpqr
