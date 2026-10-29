#include "mpqr.hpp"
#include "utils.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace mpqr_test {

void validate_randsvd_mode(int mode);
const char* randsvd_mode_description(int mode);
void make_randsvd_test_matrix(mpqr::detail::CudaContext& context,
                              double* X_device,
                              int m,
                              int n,
                              double kappa,
                              int mode,
                              std::uint64_t seed);

} // namespace mpqr_test

namespace {

int parse_positive_int(const char* text, const char* name) {
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value <= 0 ||
        value > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(std::string(name) + " must be a positive integer");
    }
    return static_cast<int>(value);
}

int parse_nonnegative_int(const char* text, const char* name) {
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < 0 ||
        value > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(std::string(name) + " must be a nonnegative integer");
    }
    return static_cast<int>(value);
}

double parse_positive_double(const char* text, const char* name) {
    char* end = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !(value > 0.0) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be positive and finite");
    }
    return value;
}

double parse_finite_double(const char* text, const char* name) {
    char* end = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be finite");
    }
    return value;
}

std::uint64_t parse_nonnegative_uint64(const char* text, const char* name) {
    if (text[0] == '-') {
        throw std::invalid_argument(std::string(name) + " must be nonnegative");
    }
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (end == text || *end != '\0') {
        throw std::invalid_argument(std::string(name) +
                                    " must be a nonnegative integer");
    }
    return static_cast<std::uint64_t>(value);
}

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + " failed: " +
                                 cudaGetErrorString(status));
    }
}

void warmup_gpu(int cuda_device) {
    constexpr std::size_t warmup_bytes = 16ULL * 1024ULL * 1024ULL;
    constexpr int warmup_passes = 16;

    check_cuda(cudaSetDevice(cuda_device), "cudaSetDevice during GPU warmup");

    void* device_buffer = nullptr;
    check_cuda(cudaMalloc(&device_buffer, warmup_bytes),
               "cudaMalloc during GPU warmup");

    cudaError_t work_status = cudaSuccess;
    for (int pass = 0; pass < warmup_passes && work_status == cudaSuccess;
         ++pass) {
        work_status = cudaMemsetAsync(device_buffer, pass, warmup_bytes);
    }
    if (work_status == cudaSuccess) {
        work_status = cudaDeviceSynchronize();
    }

    const cudaError_t free_status = cudaFree(device_buffer);
    check_cuda(work_status, "GPU warmup");
    check_cuda(free_status, "cudaFree after GPU warmup");
}

void print_history(const mpqr::MpqrConditionHistory& history) {
    mpqr::output::history("SCQR", history.SCQR,
                          history.SCQR_residual);
    mpqr::output::history("mpSCQR", history.mpSCQR,
                          history.mpSCQR_residual);
    mpqr::output::history("mpEVDQR", history.mpEVDQR,
                          history.mpEVDQR_residual);
    mpqr::output::history("LUCQR", history.LUCQR,
                          history.LUCQR_residual);
    mpqr::output::history("mpLUCQR", history.mpLUCQR,
                          history.mpLUCQR_residual);
    mpqr::output::history("mpHQR", history.mpHQR,
                          history.mpHQR_residual);
    mpqr::output::history("RCQR_Sign", history.RCQR_sign,
                          history.RCQR_sign_residual);
    mpqr::output::history("mpRCQR_Sign", history.mpRCQR_sign,
                          history.mpRCQR_sign_residual);
    mpqr::output::history("RCQR_Gaussian", history.RCQR_gaussian,
                          history.RCQR_gaussian_residual);
    mpqr::output::history("mpRCQR_Gaussian", history.mpRCQR_gaussian,
                          history.mpRCQR_gaussian_residual);
}

} // namespace

int main(int argc, char** argv) {
    try {
        int m = 1000;
        int n = 100;
        double kappa = 1.0e15;
        int repeat = 1;
        int mode = 1;
        mpqr::MpqrOptions options;

        if (argc > 1) m = parse_positive_int(argv[1], "m");
        if (argc > 2) n = parse_positive_int(argv[2], "n");
        if (argc > 3) kappa = parse_positive_double(argv[3], "kappa");
        if (argc > 4) options.max_sweeps = parse_nonnegative_int(argv[4], "max_sweeps");
        if (argc > 5) options.shift = parse_finite_double(argv[5], "shift");
        if (argc > 6) options.cuda_device = parse_nonnegative_int(argv[6], "cuda_device");
        if (argc > 7) options.mp_shift = parse_finite_double(argv[7], "mp_shift");
        if (argc > 8) {
            options.sketch_rows = parse_nonnegative_int(argv[8], "sketch_rows");
        }
        if (argc > 9) {
            options.sketch_seed =
                parse_nonnegative_uint64(argv[9], "sketch_seed");
        }
        if (argc > 10) {
            repeat = parse_positive_int(argv[10], "repeat");
        }
        if (argc > 11) {
            mode = parse_positive_int(argv[11], "mode");
        }
        if (argc > 12) {
            throw std::invalid_argument(
                "usage: test_MPQR_all.exe "
                "[m n kappa max_sweeps shift cuda_device mp_shift "
                "sketch_rows sketch_seed repeat mode]");
        }
        if (m < n) {
            throw std::invalid_argument("m must be greater than or equal to n");
        }
        if (kappa < 1.0) {
            throw std::invalid_argument("kappa must be at least 1");
        }
        mpqr_test::validate_randsvd_mode(mode);

        mpqr::output::begin_csv(m, n, kappa);

        std::cerr << "Generating a deterministic m-by-n test matrix directly on the GPU "
                     "with prescribed singular values...\n"
                  << "m=" << m << ", n=" << n << ", target kappa="
                  << std::scientific << std::setprecision(6) << kappa
                  << ", sweeps=" << options.max_sweeps
                  << ", shift=" << options.shift
                  << ", mp_shift=" << options.mp_shift
                  << ", sketch_rows="
                  << (options.sketch_rows == 0
                           ? 2LL * static_cast<long long>(n)
                           : static_cast<long long>(options.sketch_rows))
                  << ", sparse-sign nnz/column=8"
                  << ", sketch_seed=" << options.sketch_seed
                  << ", repeat=" << repeat
                  << ", mode=" << mode << " ("
                  << mpqr_test::randsvd_mode_description(mode) << ")"
                  << ", CUDA device=" << options.cuda_device << '\n';

        std::unique_ptr<mpqr::detail::CudaContext> generation_context =
            mpqr::detail::create_cuda_context(options.cuda_device);
        mpqr::detail::DeviceBuffer<double> A_device(
            mpqr::detail::checked_matrix_size(m, n, "test matrix A"));
        mpqr_test::make_randsvd_test_matrix(
            *generation_context, A_device.get(), m, n, kappa, mode, 0);
        generation_context.reset();

        std::cerr << "Warming up CUDA device " << options.cuda_device << "...\n";
        warmup_gpu(options.cuda_device);

        for (int run = 0; run < repeat; ++run) {
            mpqr::output::csv_context.repeat = run + 1;
            std::cerr << "\n========== repeat " << (run + 1) << '/' << repeat
                      << " ==========\n";
            const mpqr::MpqrConditionHistory history =
                mpqr::run_mpqr(A_device.get(), m, n, options);
            print_history(history);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
