#include "sketch_matrix.hpp"
#include "utils.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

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

constexpr int kMaxSweeps = 8;
constexpr double kShift = 1.0e-14;
constexpr std::array<double, 3> kMpShifts = {
    1.0e-6,
    1.0e-5,
    1.0e-4,
};
constexpr std::uint64_t kSketchSeed = 0;
constexpr int kMode = 3;

struct ConviterHistory {
    std::vector<double> SCQR;
    std::array<std::vector<double>, kMpShifts.size()> mpSCQR;
    std::vector<double> mpEVDQR;
    std::vector<double> LUCQR;
    std::vector<double> mpLUCQR;
    std::vector<double> mpHQR;
    std::vector<double> RCQR_sign;
    std::vector<double> mpRCQR_sign;
    std::vector<double> RCQR_gaussian;
    std::vector<double> mpRCQR_gaussian;

    std::vector<double> SCQR_residual;
    std::array<std::vector<double>, kMpShifts.size()> mpSCQR_residual;
    std::vector<double> mpEVDQR_residual;
    std::vector<double> LUCQR_residual;
    std::vector<double> mpLUCQR_residual;
    std::vector<double> mpHQR_residual;
    std::vector<double> RCQR_sign_residual;
    std::vector<double> mpRCQR_sign_residual;
    std::vector<double> RCQR_gaussian_residual;
    std::vector<double> mpRCQR_gaussian_residual;
};

int parse_positive_int(const char* text, const char* name) {
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value <= 0 ||
        value > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(std::string(name) +
                                    " must be a positive integer");
    }
    return static_cast<int>(value);
}

int parse_nonnegative_int(const char* text, const char* name) {
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < 0 ||
        value > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(std::string(name) +
                                    " must be a nonnegative integer");
    }
    return static_cast<int>(value);
}

double parse_positive_double(const char* text, const char* name) {
    char* end = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !(value > 0.0) ||
        !std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) +
                                    " must be positive and finite");
    }
    return value;
}

int default_sketch_rows(int n) {
    if (n > std::numeric_limits<int>::max() / 2) {
        throw std::overflow_error("2*n overflows int for sketch_rows");
    }
    const int sketch_rows = 2 * n;
    if (sketch_rows < mpqr::detail::kSignEntriesPerColumn) {
        throw std::invalid_argument(
            "2*n must be at least 8 for the sparse-sign sketch");
    }
    return sketch_rows;
}

ConviterHistory run_mpqr_conviter(const double* A_device,
                                  int m,
                                  int n,
                                  int cuda_device) {
    if (A_device == nullptr) {
        throw std::invalid_argument("A_device must not be null");
    }
    if (m <= 0 || n <= 0 || m < n) {
        throw std::invalid_argument(
            "run_mpqr_conviter requires m >= n > 0");
    }

    const int sketch_rows = default_sketch_rows(n);
    auto context_owner = mpqr::detail::create_cuda_context(cuda_device);
    mpqr::detail::CudaContext& context = *context_owner;

#ifdef GETTIME
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, cuda_device));
    std::fprintf(stderr, "[GETTIME] GPU: %s (cc %d.%d)\n",
                properties.name,
                properties.major,
                properties.minor);
#endif

    mpqr::detail::ConditionNumberWorkspace condition_workspace(context, m, n);
    mpqr::detail::DeviceBuffer<int> initial_status(1);
    CUDA_CHECK(cudaMemsetAsync(initial_status.get(),
                               0,
                               sizeof(int),
                               context.stream.get()));
    const double initial_condition =
        mpqr::detail::condition_number_2norm(context,
                                             A_device,
                                             m,
                                             n,
                                             condition_workspace,
                                             initial_status.get(),
                                             nullptr,
                                             0);

    double original_norm_2 = 0.0;
    CUDA_CHECK(cudaMemcpy(&original_norm_2,
                          condition_workspace.singular_values.get(),
                          sizeof(double),
                          cudaMemcpyDeviceToHost));
    mpqr::detail::FactorizationCheckWorkspace check_workspace(n,
                                                               original_norm_2);
    ConviterHistory history;

    mpqr::detail::AlgorithmHistory SCQR = mpqr::detail::run_SCQR(
        context,
        A_device,
        m,
        n,
        kMaxSweeps,
        kShift,
        initial_condition,
        condition_workspace,
        check_workspace);
    history.SCQR = std::move(SCQR.condition_number);
    history.SCQR_residual = std::move(SCQR.reconstruction_residual);

    for (std::size_t index = 0; index < kMpShifts.size(); ++index) {
        mpqr::detail::AlgorithmHistory mpSCQR = mpqr::detail::run_mpSCQR(
            context,
            A_device,
            m,
            n,
            kMaxSweeps,
            kMpShifts[index],
            initial_condition,
            condition_workspace,
            check_workspace);
        history.mpSCQR[index] = std::move(mpSCQR.condition_number);
        history.mpSCQR_residual[index] =
            std::move(mpSCQR.reconstruction_residual);
    }

    mpqr::detail::AlgorithmHistory mpEVDQR = mpqr::detail::run_mpEVDQR(
        context,
        A_device,
        m,
        n,
        kMaxSweeps,
        initial_condition,
        condition_workspace,
        check_workspace);
    history.mpEVDQR = std::move(mpEVDQR.condition_number);
    history.mpEVDQR_residual = std::move(mpEVDQR.reconstruction_residual);

    mpqr::detail::AlgorithmHistory LUCQR = mpqr::detail::run_LUCQR(
        context,
        A_device,
        m,
        n,
        kMaxSweeps,
        initial_condition,
        condition_workspace,
        check_workspace);
    history.LUCQR = std::move(LUCQR.condition_number);
    history.LUCQR_residual = std::move(LUCQR.reconstruction_residual);

    mpqr::detail::AlgorithmHistory mpLUCQR = mpqr::detail::run_mpLUCQR(
        context,
        A_device,
        m,
        n,
        kMaxSweeps,
        initial_condition,
        condition_workspace,
        check_workspace);
    history.mpLUCQR = std::move(mpLUCQR.condition_number);
    history.mpLUCQR_residual = std::move(mpLUCQR.reconstruction_residual);

    mpqr::detail::AlgorithmHistory mpHQR = mpqr::detail::run_mpHQR(
        context,
        A_device,
        m,
        n,
        kMaxSweeps,
        initial_condition,
        condition_workspace,
        check_workspace);
    history.mpHQR = std::move(mpHQR.condition_number);
    history.mpHQR_residual = std::move(mpHQR.reconstruction_residual);

    mpqr::detail::AlgorithmHistory RCQR_sign = mpqr::detail::run_RCQR_sign(
        context,
        A_device,
        m,
        n,
        sketch_rows,
        kSketchSeed,
        kMaxSweeps,
        initial_condition,
        condition_workspace,
        check_workspace);
    history.RCQR_sign = std::move(RCQR_sign.condition_number);
    history.RCQR_sign_residual =
        std::move(RCQR_sign.reconstruction_residual);

    const std::uint64_t mp_sketch_seed = kSketchSeed + 1;
    mpqr::detail::AlgorithmHistory mpRCQR_sign =
        mpqr::detail::run_mpRCQR_sign(context,
                                     A_device,
                                     m,
                                     n,
                                     sketch_rows,
                                     mp_sketch_seed,
                                     kMaxSweeps,
                                     initial_condition,
                                     condition_workspace,
                                     check_workspace);
    history.mpRCQR_sign = std::move(mpRCQR_sign.condition_number);
    history.mpRCQR_sign_residual =
        std::move(mpRCQR_sign.reconstruction_residual);

    mpqr::detail::AlgorithmHistory RCQR_gaussian =
        mpqr::detail::run_RCQR_gaussian(context,
                                        A_device,
                                        m,
                                        n,
                                        sketch_rows,
                                        kSketchSeed,
                                        kMaxSweeps,
                                        initial_condition,
                                        condition_workspace,
                                        check_workspace);
    history.RCQR_gaussian = std::move(RCQR_gaussian.condition_number);
    history.RCQR_gaussian_residual =
        std::move(RCQR_gaussian.reconstruction_residual);

    mpqr::detail::AlgorithmHistory mpRCQR_gaussian =
        mpqr::detail::run_mpRCQR_gaussian(context,
                                          A_device,
                                          m,
                                          n,
                                          sketch_rows,
                                          mp_sketch_seed,
                                          kMaxSweeps,
                                          initial_condition,
                                          condition_workspace,
                                          check_workspace);
    history.mpRCQR_gaussian = std::move(mpRCQR_gaussian.condition_number);
    history.mpRCQR_gaussian_residual =
        std::move(mpRCQR_gaussian.reconstruction_residual);

    return history;
}

void print_history(const ConviterHistory& history) {
    mpqr::output::history("SCQR", history.SCQR,
                          history.SCQR_residual);
    mpqr::output::history("mpSCQR(1e-6)", history.mpSCQR[0],
                          history.mpSCQR_residual[0]);
    mpqr::output::history("mpSCQR(1e-5)", history.mpSCQR[1],
                          history.mpSCQR_residual[1]);
    mpqr::output::history("mpSCQR(1e-4)", history.mpSCQR[2],
                          history.mpSCQR_residual[2]);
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
        int cuda_device = 0;

        if (argc > 1) m = parse_positive_int(argv[1], "m");
        if (argc > 2) n = parse_positive_int(argv[2], "n");
        if (argc > 3) kappa = parse_positive_double(argv[3], "kappa");
        if (argc > 4) {
            cuda_device = parse_nonnegative_int(argv[4], "cuda_device");
        }
        if (argc > 5) {
            throw std::invalid_argument(
                "usage: test_fig2_condhist.exe [m n kappa cuda_device]");
        }
        if (m < n) {
            throw std::invalid_argument("m must be greater than or equal to n");
        }
        if (kappa < 1.0) {
            throw std::invalid_argument("kappa must be at least 1");
        }
        mpqr_test::validate_randsvd_mode(kMode);

        const int sketch_rows = default_sketch_rows(n);
        mpqr::output::begin_csv(m, n, kappa);
        std::cerr << "Generating a deterministic m-by-n test matrix directly on the GPU "
                     "with prescribed singular values...\n"
                  << "m=" << m << ", n=" << n << ", target kappa="
                  << std::scientific << std::setprecision(6) << kappa
                  << ", sweeps=" << kMaxSweeps
                  << ", shift=" << kShift
                  << ", mp_shifts={" << kMpShifts[0] << ", "
                  << kMpShifts[1] << ", " << kMpShifts[2] << "}"
                  << ", sketch_rows=" << sketch_rows
                  << ", sparse-sign nnz/column=8"
                  << ", sketch_seed=" << kSketchSeed
                  << ", repeat=1"
                  << ", mode=" << kMode << " ("
                  << mpqr_test::randsvd_mode_description(kMode) << ")"
                  << ", CUDA device=" << cuda_device << '\n';

        std::unique_ptr<mpqr::detail::CudaContext> generation_context =
            mpqr::detail::create_cuda_context(cuda_device);
        mpqr::detail::DeviceBuffer<double> A_device(
            mpqr::detail::checked_matrix_size(m, n, "test matrix A"));
        mpqr_test::make_randsvd_test_matrix(*generation_context,
                                            A_device.get(),
                                            m,
                                            n,
                                            kappa,
                                            kMode,
                                            0);
        generation_context.reset();

        const ConviterHistory history =
            run_mpqr_conviter(A_device.get(), m, n, cuda_device);
        print_history(history);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
