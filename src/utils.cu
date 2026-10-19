#include "utils.hpp"

#include <sstream>

namespace mpqr {
namespace detail {
namespace {

const char* cublas_status_name(cublasStatus_t status) {
    switch (status) {
        case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
        case CUBLAS_STATUS_LICENSE_ERROR: return "CUBLAS_STATUS_LICENSE_ERROR";
        default: return "unknown cuBLAS status";
    }
}


const char* curand_status_name(curandStatus_t status) {
    switch (status) {
        case CURAND_STATUS_SUCCESS: return "CURAND_STATUS_SUCCESS";
        case CURAND_STATUS_VERSION_MISMATCH:
            return "CURAND_STATUS_VERSION_MISMATCH";
        case CURAND_STATUS_NOT_INITIALIZED:
            return "CURAND_STATUS_NOT_INITIALIZED";
        case CURAND_STATUS_ALLOCATION_FAILED:
            return "CURAND_STATUS_ALLOCATION_FAILED";
        case CURAND_STATUS_TYPE_ERROR: return "CURAND_STATUS_TYPE_ERROR";
        case CURAND_STATUS_OUT_OF_RANGE: return "CURAND_STATUS_OUT_OF_RANGE";
        case CURAND_STATUS_LENGTH_NOT_MULTIPLE:
            return "CURAND_STATUS_LENGTH_NOT_MULTIPLE";
        case CURAND_STATUS_DOUBLE_PRECISION_REQUIRED:
            return "CURAND_STATUS_DOUBLE_PRECISION_REQUIRED";
        case CURAND_STATUS_LAUNCH_FAILURE:
            return "CURAND_STATUS_LAUNCH_FAILURE";
        case CURAND_STATUS_PREEXISTING_FAILURE:
            return "CURAND_STATUS_PREEXISTING_FAILURE";
        case CURAND_STATUS_INITIALIZATION_FAILED:
            return "CURAND_STATUS_INITIALIZATION_FAILED";
        case CURAND_STATUS_ARCH_MISMATCH:
            return "CURAND_STATUS_ARCH_MISMATCH";
        case CURAND_STATUS_INTERNAL_ERROR:
            return "CURAND_STATUS_INTERNAL_ERROR";
        default: return "unknown cuRAND status";
    }
}

const char* cusolver_status_name(cusolverStatus_t status) {
    switch (status) {
        case CUSOLVER_STATUS_SUCCESS: return "CUSOLVER_STATUS_SUCCESS";
        case CUSOLVER_STATUS_NOT_INITIALIZED: return "CUSOLVER_STATUS_NOT_INITIALIZED";
        case CUSOLVER_STATUS_ALLOC_FAILED: return "CUSOLVER_STATUS_ALLOC_FAILED";
        case CUSOLVER_STATUS_INVALID_VALUE: return "CUSOLVER_STATUS_INVALID_VALUE";
        case CUSOLVER_STATUS_ARCH_MISMATCH: return "CUSOLVER_STATUS_ARCH_MISMATCH";
        case CUSOLVER_STATUS_MAPPING_ERROR: return "CUSOLVER_STATUS_MAPPING_ERROR";
        case CUSOLVER_STATUS_EXECUTION_FAILED: return "CUSOLVER_STATUS_EXECUTION_FAILED";
        case CUSOLVER_STATUS_INTERNAL_ERROR: return "CUSOLVER_STATUS_INTERNAL_ERROR";
        case CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED:
            return "CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED";
        case CUSOLVER_STATUS_NOT_SUPPORTED: return "CUSOLVER_STATUS_NOT_SUPPORTED";
        case CUSOLVER_STATUS_ZERO_PIVOT: return "CUSOLVER_STATUS_ZERO_PIVOT";
        case CUSOLVER_STATUS_INVALID_LICENSE: return "CUSOLVER_STATUS_INVALID_LICENSE";
        default: return "unknown cuSOLVER status";
    }
}

__global__ void cast_double_to_float_kernel(const double* source,
                                            float* destination,
                                            std::size_t count) {
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                             threadIdx.x;
         index < count;
         index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        destination[index] = static_cast<float>(source[index]);
    }
}

__global__ void cast_float_to_double_kernel(const float* source,
                                            double* destination,
                                            std::size_t count) {
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                             threadIdx.x;
         index < count;
         index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        destination[index] = static_cast<double>(source[index]);
    }
}

__global__ void convert_upper_triangle_float_to_double_kernel(
    const float* source,
    double* destination,
    int n,
    double diagonal_shift) {
    const std::size_t count = static_cast<std::size_t>(n) * n;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                             threadIdx.x;
         index < count;
         index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const int row = static_cast<int>(index % static_cast<std::size_t>(n));
        const int col = static_cast<int>(index / static_cast<std::size_t>(n));
        if (row <= col) {
            double value = static_cast<double>(source[index]);
            if (row == col) {
                value += diagonal_shift;
            }
            destination[index] = value;
        } else {
            destination[index] = 0.0;
        }
    }
}

__global__ void record_cusolver_info_kernel(const int* cusolver_info,
                                            int* algorithm_status,
                                            int status_base) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && cusolver_info[0] != 0) {
        atomicCAS(algorithm_status, 0, status_base + cusolver_info[0]);
    }
}

__global__ void condition_from_singular_values_kernel(
    const double* singular_values,
    int n,
    const int* algorithm_status,
    const int* svd_info,
    double* condition_number) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    if (algorithm_status[0] != 0 || svd_info[0] != 0) {
        condition_number[0] = NAN;
        return;
    }

    const double largest = singular_values[0];
    const double smallest = singular_values[n - 1];
    if (!isfinite(largest) || !isfinite(smallest) || smallest < 0.0) {
        condition_number[0] = NAN;
    } else if (smallest == 0.0) {
        condition_number[0] = INFINITY;
    } else {
        condition_number[0] = largest / smallest;
    }
}

__global__ void initialize_identity_matrix_kernel(double* matrix, int n) {
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < n;
         index += blockDim.x * gridDim.x) {
        matrix[static_cast<std::size_t>(index) +
               static_cast<std::size_t>(index) * n] = 1.0;
    }
}

__global__ void subtract_matrix_in_place_kernel(double* matrix,
                                                const double* subtrahend,
                                                std::size_t count) {
    for (std::size_t index =
             static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        matrix[index] -= subtrahend[index];
    }
}

__global__ void relative_error_from_singular_values_kernel(
    const double* singular_values,
    double original_norm_2,
    const int* algorithm_status,
    const int* svd_info,
    double* relative_error) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    const double residual_norm_2 = singular_values[0];
    if (algorithm_status[0] != 0 || svd_info[0] != 0 ||
        !isfinite(residual_norm_2) || residual_norm_2 < 0.0 ||
        !isfinite(original_norm_2) || original_norm_2 <= 0.0) {
        relative_error[0] = NAN;
    } else {
        relative_error[0] = residual_norm_2 / original_norm_2;
    }
}


} // namespace

[[noreturn]] void throw_cuda_error(cudaError_t status,
                                   const char* expression,
                                   const char* file,
                                   int line) {
    std::ostringstream message;
    message << expression << " failed at " << file << ':' << line << ": "
            << cudaGetErrorString(status);
    throw std::runtime_error(message.str());
}

[[noreturn]] void throw_cublas_error(cublasStatus_t status,
                                     const char* expression,
                                     const char* file,
                                     int line) {
    std::ostringstream message;
    message << expression << " failed at " << file << ':' << line << ": "
            << cublas_status_name(status);
    throw std::runtime_error(message.str());
}

[[noreturn]] void throw_cusolver_error(cusolverStatus_t status,
                                       const char* expression,
                                       const char* file,
                                       int line) {
    std::ostringstream message;
    message << expression << " failed at " << file << ':' << line << ": "
            << cusolver_status_name(status);
    throw std::runtime_error(message.str());
}


[[noreturn]] void throw_curand_error(curandStatus_t status,
                                     const char* expression,
                                     const char* file,
                                     int line) {
    std::ostringstream message;
    message << expression << " failed at " << file << ':' << line << ": "
            << curand_status_name(status);
    throw std::runtime_error(message.str());
}

std::size_t checked_matrix_size(int rows, int cols, const char* name) {
    if (rows <= 0 || cols <= 0) {
        throw std::invalid_argument(std::string(name) +
                                    " dimensions must be positive");
    }

    const std::size_t rows_size = static_cast<std::size_t>(rows);
    const std::size_t cols_size = static_cast<std::size_t>(cols);
    if (rows_size > std::numeric_limits<std::size_t>::max() / cols_size) {
        throw std::overflow_error(std::string(name) +
                                  " size overflows std::size_t");
    }
    return rows_size * cols_size;
}

int kernel_blocks(std::size_t count, int threads) {
    if (count == 0) {
        return 1;
    }
    const std::size_t blocks =
        (count + static_cast<std::size_t>(threads) - 1) /
        static_cast<std::size_t>(threads);
    return static_cast<int>(std::min<std::size_t>(blocks, 65535));
}

std::unique_ptr<CudaContext> create_cuda_context(int device) {
    CUDA_CHECK(cudaSetDevice(device));
    return std::make_unique<CudaContext>(device);
}

void cast_double_to_float(CudaContext& context,
                          const double* source,
                          float* destination,
                          std::size_t count) {
    cast_double_to_float_kernel<<<kernel_blocks(count),
                                  256,
                                  0,
                                  context.stream.get()>>>(
        source, destination, count);
    CUDA_CHECK(cudaGetLastError());
}

void cast_float_to_double(CudaContext& context,
                          const float* source,
                          double* destination,
                          std::size_t count) {
    cast_float_to_double_kernel<<<kernel_blocks(count),
                                  256,
                                  0,
                                  context.stream.get()>>>(
        source, destination, count);
    CUDA_CHECK(cudaGetLastError());
}

void convert_upper_triangle_float_to_double(CudaContext& context,
                                            const float* source,
                                            double* destination,
                                            int n,
                                            double diagonal_shift) {
    const std::size_t count =
        checked_matrix_size(n, n, "upper-triangular conversion");
    convert_upper_triangle_float_to_double_kernel<<<
        kernel_blocks(count), 256, 0, context.stream.get()>>>(
        source, destination, n, diagonal_shift);
    CUDA_CHECK(cudaGetLastError());
}

void record_cusolver_info(CudaContext& context,
                          const int* cusolver_info,
                          int* algorithm_status,
                          int status_base) {
    record_cusolver_info_kernel<<<1, 1, 0, context.stream.get()>>>(
        cusolver_info, algorithm_status, status_base);
    CUDA_CHECK(cudaGetLastError());
}

ConditionNumberWorkspace::ConditionNumberWorkspace(CudaContext& context,
                                                   int m,
                                                   int n)
    : matrix(checked_matrix_size(m, n, "condition matrix")),
      singular_values(static_cast<std::size_t>(n)),
      info(1),
      condition_number(1) {
    const signed char job = static_cast<signed char>('N');
    CUSOLVER_CHECK(cusolverDnCreateParams(&params));
    try {
        CUSOLVER_CHECK(cusolverDnXgesvd_bufferSize(
            context.solver.get(),
            params,
            job,
            job,
            static_cast<std::int64_t>(m),
            static_cast<std::int64_t>(n),
            CUDA_R_64F,
            matrix.get(),
            static_cast<std::int64_t>(m),
            CUDA_R_64F,
            singular_values.get(),
            CUDA_R_64F,
            nullptr,
            static_cast<std::int64_t>(m),
            CUDA_R_64F,
            nullptr,
            static_cast<std::int64_t>(n),
            CUDA_R_64F,
            &device_workspace_bytes,
            &host_workspace_bytes));
        work.allocate(device_workspace_bytes);
        host_work.resize(host_workspace_bytes);
    } catch (...) {
        cusolverDnDestroyParams(params);
        params = nullptr;
        throw;
    }
}

ConditionNumberWorkspace::~ConditionNumberWorkspace() {
    if (params != nullptr) {
        cusolverDnDestroyParams(params);
    }
}

FactorizationCheckWorkspace::FactorizationCheckWorkspace(
    int n,
    double original_norm_2_in)
    : accumulated_r_first(checked_matrix_size(n, n, "accumulated R")),
      accumulated_r_second(checked_matrix_size(n, n, "accumulated R temporary")),
      relative_error(1),
      original_norm_2(original_norm_2_in) {}

double* FactorizationCheckWorkspace::current_r() {
    return first_is_current ? accumulated_r_first.get()
                            : accumulated_r_second.get();
}

const double* FactorizationCheckWorkspace::current_r() const {
    return first_is_current ? accumulated_r_first.get()
                            : accumulated_r_second.get();
}

double* FactorizationCheckWorkspace::next_r() {
    return first_is_current ? accumulated_r_second.get()
                            : accumulated_r_first.get();
}

void FactorizationCheckWorkspace::swap_r_buffers() {
    first_is_current = !first_is_current;
}

double condition_number_2norm(CudaContext& context,
                               const double* X,
                               int m,
                               int n,
                               ConditionNumberWorkspace& workspace,
                               const int* algorithm_status,
                               const char* timing_method,
                               int sweep) {
    const std::size_t entries = checked_matrix_size(m, n, "condition input");
#ifdef GETTIME
    context.timer.start(context.stream.get());
#endif
    CUDA_CHECK(cudaMemcpyAsync(workspace.matrix.get(),
                               X,
                               entries * sizeof(double),
                               cudaMemcpyDeviceToDevice,
                               context.stream.get()));

    const signed char job = static_cast<signed char>('N');
    CUSOLVER_CHECK(cusolverDnXgesvd(
        context.solver.get(),
        workspace.params,
        job,
        job,
        static_cast<std::int64_t>(m),
        static_cast<std::int64_t>(n),
        CUDA_R_64F,
        workspace.matrix.get(),
        static_cast<std::int64_t>(m),
        CUDA_R_64F,
        workspace.singular_values.get(),
        CUDA_R_64F,
        nullptr,
        static_cast<std::int64_t>(m),
        CUDA_R_64F,
        nullptr,
        static_cast<std::int64_t>(n),
        CUDA_R_64F,
        workspace.work.get(),
        workspace.device_workspace_bytes,
        workspace.host_workspace_bytes == 0 ? nullptr
                                             : workspace.host_work.data(),
        workspace.host_workspace_bytes,
        workspace.info.get()));

    condition_from_singular_values_kernel<<<1, 1, 0, context.stream.get()>>>(
        workspace.singular_values.get(),
        n,
        algorithm_status,
        workspace.info.get(),
        workspace.condition_number.get());
    CUDA_CHECK(cudaGetLastError());

    double host_condition = std::numeric_limits<double>::quiet_NaN();
    CUDA_CHECK(cudaMemcpyAsync(&host_condition,
                               workspace.condition_number.get(),
                               sizeof(double),
                               cudaMemcpyDeviceToHost,
                               context.stream.get()));
#ifdef GETTIME
    const float milliseconds = context.timer.stop(context.stream.get());
    if (timing_method != nullptr) {
        mpqr::output::timing(timing_method, sweep,
                         "cond(X) (FP64 SVD + scalar D2H)",
                         milliseconds);
    }
#else
    (void)timing_method;
    (void)sweep;
    CUDA_CHECK(cudaStreamSynchronize(context.stream.get()));
#endif
    return host_condition;
}

void right_divide_upper_triangular(CudaContext& context,
                                   double* X,
                                   const double* R,
                                   int m,
                                   int n,
                                   int r_leading_dimension,
                                   const char* method,
                                   int sweep) {
#ifdef GETTIME
    context.timer.start(context.stream.get());
#endif

    const double one = 1.0;
    CUBLAS_CHECK(cublasDtrsm(context.blas.get(),
                             CUBLAS_SIDE_RIGHT,
                             CUBLAS_FILL_MODE_UPPER,
                             CUBLAS_OP_N,
                             CUBLAS_DIAG_NON_UNIT,
                             m,
                             n,
                             &one,
                             R,
                             r_leading_dimension,
                             X,
                             m));

#ifdef GETTIME
    mpqr::output::timing(method, sweep,
                         "X = X/Rtilde",
                         context.timer.stop(context.stream.get()));
#else
    (void)method;
    (void)sweep;
#endif
}

void reset_accumulated_r(CudaContext& context,
                         FactorizationCheckWorkspace& workspace,
                         int n) {
    const std::size_t nn = checked_matrix_size(n, n, "accumulated R reset");
    workspace.first_is_current = true;
    CUDA_CHECK(cudaMemsetAsync(workspace.accumulated_r_first.get(),
                               0,
                               nn * sizeof(double),
                               context.stream.get()));
    initialize_identity_matrix_kernel<<<
        kernel_blocks(static_cast<std::size_t>(n)),
        256,
        0,
        context.stream.get()>>>(workspace.accumulated_r_first.get(), n);
    CUDA_CHECK(cudaGetLastError());
}

void accumulate_upper_triangular_r(CudaContext& context,
                                   const double* R_local,
                                   int r_leading_dimension,
                                   int n,
                                   FactorizationCheckWorkspace& workspace,
                                   const char* method,
                                   int sweep) {
#ifndef GETTIME
    (void)method;
    (void)sweep;
#endif
#ifdef GETTIME
    context.timer.start(context.stream.get());
#endif

    const double one = 1.0;
    CUBLAS_CHECK(cublasDtrmm(context.blas.get(),
                             CUBLAS_SIDE_LEFT,
                             CUBLAS_FILL_MODE_UPPER,
                             CUBLAS_OP_N,
                             CUBLAS_DIAG_NON_UNIT,
                             n,
                             n,
                             &one,
                             R_local,
                             r_leading_dimension,
                             workspace.current_r(),
                             n,
                             workspace.next_r(),
                             n));
    workspace.swap_r_buffers();

#ifdef GETTIME
    mpqr::output::timing(method, sweep,
                         "R = Rtilde*R",
                         context.timer.stop(context.stream.get()));
#endif
}

double relative_reconstruction_error_2norm(
    CudaContext& context,
    const double* X,
    const double* A_original,
    int m,
    int n,
    ConditionNumberWorkspace& condition_workspace,
    FactorizationCheckWorkspace& check_workspace,
    const int* algorithm_status,
    const char* method,
    int sweep) {
    const std::size_t entries =
        checked_matrix_size(m, n, "reconstruction error input");
#ifdef GETTIME
    context.timer.start(context.stream.get());
#endif

    const double one = 1.0;
    const double zero = 0.0;
    CUBLAS_CHECK(cublasDgemm(context.blas.get(),
                             CUBLAS_OP_N,
                             CUBLAS_OP_N,
                             m,
                             n,
                             n,
                             &one,
                             X,
                             m,
                             check_workspace.current_r(),
                             n,
                             &zero,
                             condition_workspace.matrix.get(),
                             m));

    subtract_matrix_in_place_kernel<<<kernel_blocks(entries),
                                      256,
                                      0,
                                      context.stream.get()>>>(
        condition_workspace.matrix.get(), A_original, entries);
    CUDA_CHECK(cudaGetLastError());

    const signed char job = static_cast<signed char>('N');
    CUSOLVER_CHECK(cusolverDnXgesvd(
        context.solver.get(),
        condition_workspace.params,
        job,
        job,
        static_cast<std::int64_t>(m),
        static_cast<std::int64_t>(n),
        CUDA_R_64F,
        condition_workspace.matrix.get(),
        static_cast<std::int64_t>(m),
        CUDA_R_64F,
        condition_workspace.singular_values.get(),
        CUDA_R_64F,
        nullptr,
        static_cast<std::int64_t>(m),
        CUDA_R_64F,
        nullptr,
        static_cast<std::int64_t>(n),
        CUDA_R_64F,
        condition_workspace.work.get(),
        condition_workspace.device_workspace_bytes,
        condition_workspace.host_workspace_bytes == 0
            ? nullptr
            : condition_workspace.host_work.data(),
        condition_workspace.host_workspace_bytes,
        condition_workspace.info.get()));

    relative_error_from_singular_values_kernel<<<
        1, 1, 0, context.stream.get()>>>(
        condition_workspace.singular_values.get(),
        check_workspace.original_norm_2,
        algorithm_status,
        condition_workspace.info.get(),
        check_workspace.relative_error.get());
    CUDA_CHECK(cudaGetLastError());

    double host_relative_error =
        std::numeric_limits<double>::quiet_NaN();
    CUDA_CHECK(cudaMemcpyAsync(&host_relative_error,
                               check_workspace.relative_error.get(),
                               sizeof(double),
                               cudaMemcpyDeviceToHost,
                               context.stream.get()));
#ifdef GETTIME
    mpqr::output::timing(method, sweep,
                         "relative reconstruction error ||X*R-X1||_2/||X1||_2 (FP64 SVD + scalar D2H)",
                         context.timer.stop(context.stream.get()));
#else
    (void)method;
    (void)sweep;
    CUDA_CHECK(cudaStreamSynchronize(context.stream.get()));
#endif
    return host_relative_error;
}

} // namespace detail
} // namespace mpqr
