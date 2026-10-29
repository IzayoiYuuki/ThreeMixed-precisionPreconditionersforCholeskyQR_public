#include "mpqr.hpp"
#include "sketch_matrix.hpp"
#include "utils.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <utility>

namespace mpqr {

MpqrConditionHistory run_mpqr(const double* A_device_col_major,
                              int m,
                              int n,
                              const MpqrOptions& options) {
    if (A_device_col_major == nullptr) {
        throw std::invalid_argument("A_device_col_major must not be null");
    }
    if (m <= 0 || n <= 0 || m < n) {
        throw std::invalid_argument("run_mpqr requires m >= n > 0");
    }
    if (options.max_sweeps < 0) {
        throw std::invalid_argument("max_sweeps must be nonnegative");
    }
    if (!std::isfinite(options.shift)) {
        throw std::invalid_argument("shift must be finite");
    }
    if (!std::isfinite(options.mp_shift)) {
        throw std::invalid_argument("mp_shift must be finite");
    }
    if (options.sketch_rows < 0) {
        throw std::invalid_argument("sketch_rows must be nonnegative");
    }

    int sketch_rows = options.sketch_rows;
    if (sketch_rows == 0) {
        if (n > std::numeric_limits<int>::max() / 2) {
            throw std::overflow_error("2*n overflows int for sketch_rows");
        }
        sketch_rows = 2 * n;
    }
    if (sketch_rows < n) {
        throw std::invalid_argument("sketch_rows must be at least n");
    }
    if (sketch_rows < detail::kSignEntriesPerColumn) {
        throw std::invalid_argument(
            "sketch_rows must be at least 8 for the sparse-sign sketch");
    }

    auto context_owner = detail::create_cuda_context(options.cuda_device);
    detail::CudaContext& context = *context_owner;

#ifdef GETTIME
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, options.cuda_device));
    std::fprintf(stderr, "[GETTIME] GPU: %s (cc %d.%d)\n",
                properties.name,
                properties.major,
                properties.minor);
#endif

    detail::ConditionNumberWorkspace condition_workspace(context, m, n);
    detail::DeviceBuffer<int> initial_status(1);
    CUDA_CHECK(cudaMemsetAsync(initial_status.get(),
                               0,
                               sizeof(int),
                               context.stream.get()));
    const double initial_condition =
        detail::condition_number_2norm(context,
                                       A_device_col_major,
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
    detail::FactorizationCheckWorkspace check_workspace(n, original_norm_2);
    MpqrConditionHistory history;

    detail::AlgorithmHistory SCQR = detail::run_SCQR(
        context,
        A_device_col_major,
        m,
        n,
        options.max_sweeps,
        options.shift,
        initial_condition,
        condition_workspace,
        check_workspace);
    history.SCQR = std::move(SCQR.condition_number);
    history.SCQR_residual = std::move(SCQR.reconstruction_residual);

    detail::AlgorithmHistory mpSCQR = detail::run_mpSCQR(
        context,
        A_device_col_major,
        m,
        n,
        options.max_sweeps,
        options.mp_shift,
        initial_condition,
        condition_workspace,
        check_workspace);
    history.mpSCQR = std::move(mpSCQR.condition_number);
    history.mpSCQR_residual = std::move(mpSCQR.reconstruction_residual);

    detail::AlgorithmHistory mpEVDQR = detail::run_mpEVDQR(
        context,
        A_device_col_major,
        m,
        n,
        options.max_sweeps,
        initial_condition,
        condition_workspace,
        check_workspace);
    history.mpEVDQR = std::move(mpEVDQR.condition_number);
    history.mpEVDQR_residual = std::move(mpEVDQR.reconstruction_residual);

    detail::AlgorithmHistory LUCQR = detail::run_LUCQR(
        context,
        A_device_col_major,
        m,
        n,
        options.max_sweeps,
        initial_condition,
        condition_workspace,
        check_workspace);
    history.LUCQR = std::move(LUCQR.condition_number);
    history.LUCQR_residual = std::move(LUCQR.reconstruction_residual);

    detail::AlgorithmHistory mpLUCQR = detail::run_mpLUCQR(
        context,
        A_device_col_major,
        m,
        n,
        options.max_sweeps,
        initial_condition,
        condition_workspace,
        check_workspace);
    history.mpLUCQR = std::move(mpLUCQR.condition_number);
    history.mpLUCQR_residual = std::move(mpLUCQR.reconstruction_residual);

    detail::AlgorithmHistory mpHQR = detail::run_mpHQR(
        context,
        A_device_col_major,
        m,
        n,
        options.max_sweeps,
        initial_condition,
        condition_workspace,
        check_workspace);
    history.mpHQR = std::move(mpHQR.condition_number);
    history.mpHQR_residual = std::move(mpHQR.reconstruction_residual);

    detail::AlgorithmHistory RCQR_sign = detail::run_RCQR_sign(
        context,
        A_device_col_major,
        m,
        n,
        sketch_rows,
        options.sketch_seed,
        options.max_sweeps,
        initial_condition,
        condition_workspace,
        check_workspace);
    history.RCQR_sign = std::move(RCQR_sign.condition_number);
    history.RCQR_sign_residual = std::move(RCQR_sign.reconstruction_residual);

    const std::uint64_t mp_sketch_seed = options.sketch_seed + 1;
    detail::AlgorithmHistory mpRCQR_sign = detail::run_mpRCQR_sign(
        context,
        A_device_col_major,
        m,
        n,
        sketch_rows,
        mp_sketch_seed,
        options.max_sweeps,
        initial_condition,
        condition_workspace,
        check_workspace);
    history.mpRCQR_sign = std::move(mpRCQR_sign.condition_number);
    history.mpRCQR_sign_residual =
        std::move(mpRCQR_sign.reconstruction_residual);

    detail::AlgorithmHistory RCQR_gaussian = detail::run_RCQR_gaussian(
        context,
        A_device_col_major,
        m,
        n,
        sketch_rows,
        options.sketch_seed,
        options.max_sweeps,
        initial_condition,
        condition_workspace,
        check_workspace);
    history.RCQR_gaussian = std::move(RCQR_gaussian.condition_number);
    history.RCQR_gaussian_residual =
        std::move(RCQR_gaussian.reconstruction_residual);

    detail::AlgorithmHistory mpRCQR_gaussian = detail::run_mpRCQR_gaussian(
        context,
        A_device_col_major,
        m,
        n,
        sketch_rows,
        mp_sketch_seed,
        options.max_sweeps,
        initial_condition,
        condition_workspace,
        check_workspace);
    history.mpRCQR_gaussian = std::move(mpRCQR_gaussian.condition_number);
    history.mpRCQR_gaussian_residual =
        std::move(mpRCQR_gaussian.reconstruction_residual);

    return history;
}

} // namespace mpqr
