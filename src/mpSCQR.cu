#include "utils.hpp"

namespace mpqr {
namespace detail {
namespace {

struct MpSCQRWorkspace {
    MpSCQRWorkspace(CudaContext& context, int m, int n)
        : X(checked_matrix_size(m, n, "mpSCQR X")),
          X_single(checked_matrix_size(m, n, "mpSCQR single X")),
          gram_single(checked_matrix_size(n, n, "mpSCQR single Gram")),
          R(checked_matrix_size(n, n, "mpSCQR R")),
          info(1),
          status(1) {
        CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(context.solver.get(),
                                                   CUBLAS_FILL_MODE_UPPER,
                                                   n,
                                                   R.get(),
                                                   n,
                                                   &potrf_lwork));
        potrf_work.allocate(static_cast<std::size_t>(potrf_lwork));
    }

    DeviceBuffer<double> X;
    DeviceBuffer<float> X_single;
    DeviceBuffer<float> gram_single;
    DeviceBuffer<double> R;
    DeviceBuffer<double> potrf_work;
    DeviceBuffer<int> info;
    DeviceBuffer<int> status;
    int potrf_lwork = 0;
};

void mpSCQR_preconditioner(CudaContext& context,
                           const double* X,
                           int m,
                           int n,
                           double shift,
                           MpSCQRWorkspace& workspace,
                           int sweep) {
#ifndef GETTIME
    (void)sweep;
#endif
    const std::size_t mn = checked_matrix_size(m, n, "mpSCQR input");
    CUDA_CHECK(cudaMemsetAsync(workspace.status.get(),
                               0,
                               sizeof(int),
                               context.stream.get()));

#ifdef GETTIME
    context.timer.start(context.stream.get());
#endif

    cast_double_to_float(context, X, workspace.X_single.get(), mn);

    const float one = 1.0f;
    const float zero = 0.0f;
    CUBLAS_CHECK(cublasSgemm(context.blas.get(),
                             CUBLAS_OP_T,
                             CUBLAS_OP_N,
                             n,
                             n,
                             m,
                             &one,
                             workspace.X_single.get(),
                             m,
                             workspace.X_single.get(),
                             m,
                             &zero,
                             workspace.gram_single.get(),
                             n));

    convert_upper_triangle_float_to_double(context,
                                           workspace.gram_single.get(),
                                           workspace.R.get(),
                                           n,
                                           shift);

#ifdef GETTIME
    mpqr::output::timing("mpSCQR", sweep,
                         "step 1 (FP64->FP32 + FP32 GEMM X^T X + FP32->FP64 + shift*I)",
                         context.timer.stop(context.stream.get()));
    context.timer.start(context.stream.get());
#endif

    CUSOLVER_CHECK(cusolverDnDpotrf(context.solver.get(),
                                    CUBLAS_FILL_MODE_UPPER,
                                    n,
                                    workspace.R.get(),
                                    n,
                                    workspace.potrf_work.get(),
                                    workspace.potrf_lwork,
                                    workspace.info.get()));
    record_cusolver_info(context,
                         workspace.info.get(),
                         workspace.status.get(),
                         4000);

#ifdef GETTIME
    mpqr::output::timing("mpSCQR", sweep,
                         "step 2 (FP64 Cholesky)",
                         context.timer.stop(context.stream.get()));
#endif
}

} // namespace

AlgorithmHistory run_mpSCQR(
    CudaContext& context,
    const double* A_device,
    int m,
    int n,
    int max_sweeps,
    double shift,
    double initial_condition,
    ConditionNumberWorkspace& condition_workspace,
    FactorizationCheckWorkspace& check_workspace) {
    const std::size_t mn =
        checked_matrix_size(m, n, "mpSCQR input matrix");
    AlgorithmHistory history{
        std::vector<double>(static_cast<std::size_t>(max_sweeps) + 1,
                            initial_condition),
        std::vector<double>(static_cast<std::size_t>(max_sweeps) + 1, 0.0)};

    MpSCQRWorkspace workspace(context, m, n);
    CUDA_CHECK(cudaMemcpyAsync(workspace.X.get(),
                               A_device,
                               mn * sizeof(double),
                               cudaMemcpyDeviceToDevice,
                               context.stream.get()));
    reset_accumulated_r(context, check_workspace, n);

    for (int sweep = 1; sweep <= max_sweeps; ++sweep) {
        mpSCQR_preconditioner(context,
                              workspace.X.get(),
                              m,
                              n,
                              shift,
                              workspace,
                              sweep);
        right_divide_upper_triangular(context,
                                      workspace.X.get(),
                                      workspace.R.get(),
                                      m,
                                      n,
                                      n,
                                      "mpSCQR",
                                      sweep);
        accumulate_upper_triangular_r(context,
                                      workspace.R.get(),
                                      n,
                                      n,
                                      check_workspace,
                                      "mpSCQR",
                                      sweep);

        history.reconstruction_residual[static_cast<std::size_t>(sweep)] =
            relative_reconstruction_error_2norm(context,
                                                workspace.X.get(),
                                                A_device,
                                                m,
                                                n,
                                                condition_workspace,
                                                check_workspace,
                                                workspace.status.get(),
                                                "mpSCQR",
                                                sweep);
        history.condition_number[static_cast<std::size_t>(sweep)] =
            condition_number_2norm(context,
                                   workspace.X.get(),
                                   m,
                                   n,
                                   condition_workspace,
                                   workspace.status.get(),
                                   "mpSCQR",
                                   sweep);
    }

    return history;
}

} // namespace detail
} // namespace mpqr
