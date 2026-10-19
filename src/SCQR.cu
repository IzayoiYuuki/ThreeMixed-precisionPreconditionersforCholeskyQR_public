#include "utils.hpp"

namespace mpqr {
namespace detail {
namespace {

__global__ void add_shift_to_diagonal_kernel(double* matrix, int n, double shift) {
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < n;
         index += blockDim.x * gridDim.x) {
        matrix[static_cast<std::size_t>(index) +
               static_cast<std::size_t>(index) * n] += shift;
    }
}

struct SCQRWorkspace {
    SCQRWorkspace(CudaContext& context, int m, int n)
        : X(checked_matrix_size(m, n, "SCQR X")),
          R(checked_matrix_size(n, n, "SCQR R")),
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
    DeviceBuffer<double> R;
    DeviceBuffer<double> potrf_work;
    DeviceBuffer<int> info;
    DeviceBuffer<int> status;
    int potrf_lwork = 0;
};

void SCQR_preconditioner(CudaContext& context,
                         const double* X,
                         int m,
                         int n,
                         double shift,
                         SCQRWorkspace& workspace,
                         int sweep) {
#ifndef GETTIME
    (void)sweep;
#endif
    CUDA_CHECK(cudaMemsetAsync(workspace.status.get(),
                               0,
                               sizeof(int),
                               context.stream.get()));

#ifdef GETTIME
    context.timer.start(context.stream.get());
#endif

    const double one = 1.0;
    const double zero = 0.0;
    CUBLAS_CHECK(cublasDgemm(context.blas.get(),
                             CUBLAS_OP_T,
                             CUBLAS_OP_N,
                             n,
                             n,
                             m,
                             &one,
                             X,
                             m,
                             X,
                             m,
                             &zero,
                             workspace.R.get(),
                             n));

    add_shift_to_diagonal_kernel<<<kernel_blocks(static_cast<std::size_t>(n)),
                                   256,
                                   0,
                                   context.stream.get()>>>(
        workspace.R.get(), n, shift);
    CUDA_CHECK(cudaGetLastError());

#ifdef GETTIME
    mpqr::output::timing("SCQR", sweep,
                         "step 1 (FP64 GEMM X^T X + shift*I)",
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
                         3000);

#ifdef GETTIME
    mpqr::output::timing("SCQR", sweep,
                         "step 2 (FP64 Cholesky)",
                         context.timer.stop(context.stream.get()));
#endif
}

} // namespace

AlgorithmHistory run_SCQR(
    CudaContext& context,
    const double* A_device,
    int m,
    int n,
    int max_sweeps,
    double shift,
    double initial_condition,
    ConditionNumberWorkspace& condition_workspace,
    FactorizationCheckWorkspace& check_workspace) {
    const std::size_t mn = checked_matrix_size(m, n, "SCQR input matrix");
    AlgorithmHistory history{
        std::vector<double>(static_cast<std::size_t>(max_sweeps) + 1,
                            initial_condition),
        std::vector<double>(static_cast<std::size_t>(max_sweeps) + 1, 0.0)};

    SCQRWorkspace workspace(context, m, n);
    CUDA_CHECK(cudaMemcpyAsync(workspace.X.get(),
                               A_device,
                               mn * sizeof(double),
                               cudaMemcpyDeviceToDevice,
                               context.stream.get()));
    reset_accumulated_r(context, check_workspace, n);

    for (int sweep = 1; sweep <= max_sweeps; ++sweep) {
        SCQR_preconditioner(context,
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
                                      "SCQR",
                                      sweep);
        accumulate_upper_triangular_r(context,
                                      workspace.R.get(),
                                      n,
                                      n,
                                      check_workspace,
                                      "SCQR",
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
                                                "SCQR",
                                                sweep);
        history.condition_number[static_cast<std::size_t>(sweep)] =
            condition_number_2norm(context,
                                   workspace.X.get(),
                                   m,
                                   n,
                                   condition_workspace,
                                   workspace.status.get(),
                                   "SCQR",
                                   sweep);
    }

    return history;
}

} // namespace detail
} // namespace mpqr
