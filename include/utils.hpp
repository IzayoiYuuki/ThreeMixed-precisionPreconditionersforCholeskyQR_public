#ifndef UTILS_HPP
#define UTILS_HPP

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <curand.h>
#include <cusolverDn.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mpqr {
namespace output {

// Output metadata only; this does not affect any GPU computation or timer.
struct CsvContext {
    int m = 0;
    int n = 0;
    double target_kappa = 0.0;
    int repeat = 1;
};

inline CsvContext csv_context;

inline void begin_csv(int m, int n, double target_kappa) {
    csv_context = {m, n, target_kappa, 1};
    std::puts("RecordType,M,N,TargetKappa,Repeat,Algorithm,Sweep,Step,Value");
}

inline void write_csv_text(const char* text) {
    std::putchar('"');
    for (; *text != '\0'; ++text) {
        if (*text == '"') std::putchar('"');
        std::putchar(*text);
    }
    std::putchar('"');
}

inline void write_record(const char* type, const char* algorithm, int sweep,
                         const char* step, double value) {
    std::printf("%s,%d,%d,%.17g,%d,", type, csv_context.m, csv_context.n,
                csv_context.target_kappa, csv_context.repeat);
    write_csv_text(algorithm);
    std::printf(",%d,", sweep);
    write_csv_text(step);
    std::printf(",%.17g\n", value);
}

inline void timing(const char* algorithm, int sweep, const char* step,
                   double milliseconds) {
    write_record("timing", algorithm, sweep, step, milliseconds);
}

inline void sketch_timing(const char* algorithm, int sweep,
                          const char* description, double milliseconds) {
    const std::string step = std::string("step 1 (") + description + ")";
    timing(algorithm, sweep, step.c_str(), milliseconds);
}

inline void history(const char* algorithm, const std::vector<double>& condition,
                    const std::vector<double>& residual) {
    for (std::size_t sweep = 0; sweep < condition.size(); ++sweep) {
        write_record("condition", algorithm, static_cast<int>(sweep), "",
                     condition[sweep]);
    }
    for (std::size_t sweep = 0; sweep < residual.size(); ++sweep) {
        write_record("residual", algorithm, static_cast<int>(sweep), "",
                     residual[sweep]);
    }
}

} // namespace output

namespace detail {

[[noreturn]] void throw_cuda_error(cudaError_t status,
                                   const char* expression,
                                   const char* file,
                                   int line);

[[noreturn]] void throw_cublas_error(cublasStatus_t status,
                                     const char* expression,
                                     const char* file,
                                     int line);

[[noreturn]] void throw_cusolver_error(cusolverStatus_t status,
                                       const char* expression,
                                       const char* file,
                                       int line);


[[noreturn]] void throw_curand_error(curandStatus_t status,
                                     const char* expression,
                                     const char* file,
                                     int line);

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        const cudaError_t status_ = (call);                                    \
        if (status_ != cudaSuccess) {                                          \
            ::mpqr::detail::throw_cuda_error(                                \
                status_, #call, __FILE__, __LINE__);                           \
        }                                                                      \
    } while (false)

#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        const cublasStatus_t status_ = (call);                                 \
        if (status_ != CUBLAS_STATUS_SUCCESS) {                                \
            ::mpqr::detail::throw_cublas_error(                              \
                status_, #call, __FILE__, __LINE__);                           \
        }                                                                      \
    } while (false)

#define CUSOLVER_CHECK(call)                                                   \
    do {                                                                       \
        const cusolverStatus_t status_ = (call);                               \
        if (status_ != CUSOLVER_STATUS_SUCCESS) {                              \
            ::mpqr::detail::throw_cusolver_error(                            \
                status_, #call, __FILE__, __LINE__);                           \
        }                                                                      \
    } while (false)


#define CURAND_CHECK(call)                                                     \
    do {                                                                       \
        const curandStatus_t status_ = (call);                                 \
        if (status_ != CURAND_STATUS_SUCCESS) {                                \
            ::mpqr::detail::throw_curand_error(                              \
                status_, #call, __FILE__, __LINE__);                           \
        }                                                                      \
    } while (false)

std::size_t checked_matrix_size(int rows, int cols, const char* name);

int kernel_blocks(std::size_t count, int threads = 256);

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;

    explicit DeviceBuffer(std::size_t count) {
        allocate(count);
    }

    ~DeviceBuffer() {
        if (data_ != nullptr) {
            cudaFree(data_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : data_(other.data_), size_(other.size_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            if (data_ != nullptr) {
                cudaFree(data_);
            }
            data_ = other.data_;
            size_ = other.size_;
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    void allocate(std::size_t count) {
        if (data_ != nullptr) {
            throw std::logic_error("DeviceBuffer::allocate called twice");
        }
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::overflow_error("DeviceBuffer byte size overflows std::size_t");
        }
        size_ = count;
        if (count != 0) {
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(T)));
        }
    }

    T* get() {
        return data_;
    }

    const T* get() const {
        return data_;
    }

    std::size_t size() const {
        return size_;
    }

private:
    T* data_ = nullptr;
    std::size_t size_ = 0;
};


class CudaStream {
public:
    CudaStream() {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    }

    ~CudaStream() {
        if (stream_ != nullptr) {
            cudaStreamDestroy(stream_);
        }
    }

    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    cudaStream_t get() const {
        return stream_;
    }

private:
    cudaStream_t stream_ = nullptr;
};

class CublasHandle {
public:
    explicit CublasHandle(cudaStream_t stream) {
        CUBLAS_CHECK(cublasCreate(&handle_));
        try {
            CUBLAS_CHECK(cublasSetStream(handle_, stream));
            // The mixed-precision algorithms explicitly use IEEE FP32.
            // Pedantic mode prevents an implicit TF32 replacement of FP32 GEMMs.
            CUBLAS_CHECK(cublasSetMathMode(handle_, CUBLAS_PEDANTIC_MATH));
        } catch (...) {
            cublasDestroy(handle_);
            handle_ = nullptr;
            throw;
        }
    }

    ~CublasHandle() {
        if (handle_ != nullptr) {
            cublasDestroy(handle_);
        }
    }

    CublasHandle(const CublasHandle&) = delete;
    CublasHandle& operator=(const CublasHandle&) = delete;

    cublasHandle_t get() const {
        return handle_;
    }

private:
    cublasHandle_t handle_ = nullptr;
};


class CusolverHandle {
public:
    explicit CusolverHandle(cudaStream_t stream) {
        CUSOLVER_CHECK(cusolverDnCreate(&handle_));
        try {
            CUSOLVER_CHECK(cusolverDnSetStream(handle_, stream));
        } catch (...) {
            cusolverDnDestroy(handle_);
            handle_ = nullptr;
            throw;
        }
    }

    ~CusolverHandle() {
        if (handle_ != nullptr) {
            cusolverDnDestroy(handle_);
        }
    }

    CusolverHandle(const CusolverHandle&) = delete;
    CusolverHandle& operator=(const CusolverHandle&) = delete;

    cusolverDnHandle_t get() const {
        return handle_;
    }

private:
    cusolverDnHandle_t handle_ = nullptr;
};

class CurandGenerator {
public:
    CurandGenerator(cudaStream_t stream, std::uint64_t seed) {
        CURAND_CHECK(curandCreateGenerator(
            &generator_, CURAND_RNG_PSEUDO_PHILOX4_32_10));
        try {
            CURAND_CHECK(curandSetStream(generator_, stream));
            CURAND_CHECK(curandSetPseudoRandomGeneratorSeed(generator_, seed));
        } catch (...) {
            curandDestroyGenerator(generator_);
            generator_ = nullptr;
            throw;
        }
    }

    ~CurandGenerator() {
        if (generator_ != nullptr) {
            curandDestroyGenerator(generator_);
        }
    }

    CurandGenerator(const CurandGenerator&) = delete;
    CurandGenerator& operator=(const CurandGenerator&) = delete;

    curandGenerator_t get() const {
        return generator_;
    }

private:
    curandGenerator_t generator_ = nullptr;
};

#ifdef GETTIME
class CudaEventTimer {
public:
    CudaEventTimer() {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }

    ~CudaEventTimer() {
        if (start_ != nullptr) {
            cudaEventDestroy(start_);
        }
        if (stop_ != nullptr) {
            cudaEventDestroy(stop_);
        }
    }

    CudaEventTimer(const CudaEventTimer&) = delete;
    CudaEventTimer& operator=(const CudaEventTimer&) = delete;

    void start(cudaStream_t stream) {
        CUDA_CHECK(cudaEventRecord(start_, stream));
    }

    float stop(cudaStream_t stream) {
        CUDA_CHECK(cudaEventRecord(stop_, stream));
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float milliseconds = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start_, stop_));
        return milliseconds;
    }

private:
    cudaEvent_t start_ = nullptr;
    cudaEvent_t stop_ = nullptr;
};
#endif

struct CudaContext {
    explicit CudaContext(int device)
        : selected_device(device),
          stream(),
          blas(stream.get()),
          solver(stream.get()) {
        // cudaSetDevice has to precede the member constructors above.  The
        // factory below performs it before constructing this type.
    }

    int selected_device;
    CudaStream stream;
    CublasHandle blas;
    CusolverHandle solver;
#ifdef GETTIME
    // A single event pair is reused by all sequential timing sections.
    CudaEventTimer timer;
#endif
};

std::unique_ptr<CudaContext> create_cuda_context(int device);

void cast_double_to_float(CudaContext& context,
                          const double* source,
                          float* destination,
                          std::size_t count);

void cast_float_to_double(CudaContext& context,
                          const float* source,
                          double* destination,
                          std::size_t count);

// Convert the upper triangle to FP64, zero the strict lower triangle, and
// add diagonal_shift to the diagonal.
void convert_upper_triangle_float_to_double(CudaContext& context,
                                            const float* source,
                                            double* destination,
                                            int n,
                                            double diagonal_shift);

void record_cusolver_info(CudaContext& context,
                          const int* cusolver_info,
                          int* algorithm_status,
                          int status_base);

struct ConditionNumberWorkspace {
    ConditionNumberWorkspace(CudaContext& context, int m, int n);
    ~ConditionNumberWorkspace();

    // The matrix buffer is also reused temporarily when evaluating the
    // relative reconstruction error; the subsequent condition-number SVD
    // overwrites it again.
    DeviceBuffer<double> matrix;
    DeviceBuffer<double> singular_values;
    DeviceBuffer<unsigned char> work;
    std::vector<unsigned char> host_work;
    DeviceBuffer<int> info;
    DeviceBuffer<double> condition_number;
    cusolverDnParams_t params = nullptr;
    std::size_t device_workspace_bytes = 0;
    std::size_t host_workspace_bytes = 0;
};

struct AlgorithmHistory {
    std::vector<double> condition_number;
    std::vector<double> reconstruction_residual;
};

struct FactorizationCheckWorkspace {
    FactorizationCheckWorkspace(int n, double original_norm_2);

    double* current_r();
    const double* current_r() const;
    double* next_r();
    void swap_r_buffers();

    DeviceBuffer<double> accumulated_r_first;
    DeviceBuffer<double> accumulated_r_second;
    DeviceBuffer<double> relative_error;
    double original_norm_2 = std::numeric_limits<double>::quiet_NaN();
    bool first_is_current = true;
};

double condition_number_2norm(CudaContext& context,
                               const double* X,
                               int m,
                               int n,
                               ConditionNumberWorkspace& workspace,
                               const int* algorithm_status,
                               const char* timing_method,
                               int sweep);

void right_divide_upper_triangular(CudaContext& context,
                                   double* X,
                                   const double* R,
                                   int m,
                                   int n,
                                   int r_leading_dimension,
                                   const char* method,
                                   int sweep);

void reset_accumulated_r(CudaContext& context,
                         FactorizationCheckWorkspace& workspace,
                         int n);

// R_accumulated <- R_local*R_accumulated. Only the upper triangle of
// R_local is referenced, so this also accepts the packed output of GEQRF.
void accumulate_upper_triangular_r(CudaContext& context,
                                   const double* R_local,
                                   int r_leading_dimension,
                                   int n,
                                   FactorizationCheckWorkspace& workspace,
                                   const char* method,
                                   int sweep);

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
    int sweep);

AlgorithmHistory run_SCQR(
    CudaContext& context,
    const double* A_device,
    int m,
    int n,
    int max_sweeps,
    double shift,
    double initial_condition,
    ConditionNumberWorkspace& condition_workspace,
    FactorizationCheckWorkspace& check_workspace);

AlgorithmHistory run_mpSCQR(
    CudaContext& context,
    const double* A_device,
    int m,
    int n,
    int max_sweeps,
    double shift,
    double initial_condition,
    ConditionNumberWorkspace& condition_workspace,
    FactorizationCheckWorkspace& check_workspace);

AlgorithmHistory run_mpEVDQR(
    CudaContext& context,
    const double* A_device,
    int m,
    int n,
    int max_sweeps,
    double initial_condition,
    ConditionNumberWorkspace& condition_workspace,
    FactorizationCheckWorkspace& check_workspace);

AlgorithmHistory run_LUCQR(
    CudaContext& context,
    const double* A_device,
    int m,
    int n,
    int max_sweeps,
    double initial_condition,
    ConditionNumberWorkspace& condition_workspace,
    FactorizationCheckWorkspace& check_workspace);

AlgorithmHistory run_mpLUCQR(
    CudaContext& context,
    const double* A_device,
    int m,
    int n,
    int max_sweeps,
    double initial_condition,
    ConditionNumberWorkspace& condition_workspace,
    FactorizationCheckWorkspace& check_workspace);

AlgorithmHistory run_mpHQR(
    CudaContext& context,
    const double* A_device,
    int m,
    int n,
    int max_sweeps,
    double initial_condition,
    ConditionNumberWorkspace& condition_workspace,
    FactorizationCheckWorkspace& check_workspace);

AlgorithmHistory run_RCQR_sign(
    CudaContext& context,
    const double* A_device,
    int m,
    int n,
    int sketch_rows,
    std::uint64_t sketch_seed,
    int max_sweeps,
    double initial_condition,
    ConditionNumberWorkspace& condition_workspace,
    FactorizationCheckWorkspace& check_workspace);

AlgorithmHistory run_mpRCQR_sign(
    CudaContext& context,
    const double* A_device,
    int m,
    int n,
    int sketch_rows,
    std::uint64_t sketch_seed,
    int max_sweeps,
    double initial_condition,
    ConditionNumberWorkspace& condition_workspace,
    FactorizationCheckWorkspace& check_workspace);

AlgorithmHistory run_RCQR_gaussian(
    CudaContext& context,
    const double* A_device,
    int m,
    int n,
    int sketch_rows,
    std::uint64_t sketch_seed,
    int max_sweeps,
    double initial_condition,
    ConditionNumberWorkspace& condition_workspace,
    FactorizationCheckWorkspace& check_workspace);

AlgorithmHistory run_mpRCQR_gaussian(
    CudaContext& context,
    const double* A_device,
    int m,
    int n,
    int sketch_rows,
    std::uint64_t sketch_seed,
    int max_sweeps,
    double initial_condition,
    ConditionNumberWorkspace& condition_workspace,
    FactorizationCheckWorkspace& check_workspace);

} // namespace detail
} // namespace mpqr

#endif
