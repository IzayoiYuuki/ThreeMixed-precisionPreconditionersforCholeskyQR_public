#include "utils.hpp"

namespace mpqr {
namespace detail {
namespace {

__global__ void form_l_in_place_and_extract_u_double_kernel(float* packed_lu,
                                                             double* U_double,
                                                             int m,
                                                             int n) {
    // GETRF already stores the strict lower part of L below the diagonal.
    // Only the leading n-by-n block has to be edited: copy U directly to
    // FP64, zero the strict upper part of packed_lu, and set diag(L)=1.
    const std::size_t count = static_cast<std::size_t>(n) * n;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                             threadIdx.x;
         index < count;
         index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const int row = static_cast<int>(index % static_cast<std::size_t>(n));
        const int col = static_cast<int>(index / static_cast<std::size_t>(n));
        const std::size_t packed_index =
            static_cast<std::size_t>(row) + static_cast<std::size_t>(col) * m;

        if (row <= col) {
            U_double[index] = static_cast<double>(packed_lu[packed_index]);
            packed_lu[packed_index] = row == col ? 1.0f : 0.0f;
        } else {
            U_double[index] = 0.0;
        }
    }
}

struct MpLUCQRWorkspace {
    MpLUCQRWorkspace(CudaContext& context, int m, int n)
        : X(checked_matrix_size(m, n, "mpLUCQR X")),
          packed_lu(checked_matrix_size(m, n, "mpLUCQR packed LU / L")),
          gram_single(checked_matrix_size(n, n, "mpLUCQR Gram")),
          cholesky(checked_matrix_size(n, n, "mpLUCQR Cholesky")),
          U_then_R(checked_matrix_size(n, n, "mpLUCQR U / R")),
          pivots(static_cast<std::size_t>(n)),
          info(1),
          status(1) {
        CUSOLVER_CHECK(cusolverDnSgetrf_bufferSize(context.solver.get(),
                                                   m,
                                                   n,
                                                   packed_lu.get(),
                                                   m,
                                                   &getrf_lwork));
        getrf_work.allocate(static_cast<std::size_t>(getrf_lwork));

        CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(context.solver.get(),
                                                   CUBLAS_FILL_MODE_UPPER,
                                                   n,
                                                   cholesky.get(),
                                                   n,
                                                   &potrf_lwork));
        potrf_work.allocate(static_cast<std::size_t>(potrf_lwork));
    }

    DeviceBuffer<double> X;
    DeviceBuffer<float> packed_lu;
    DeviceBuffer<float> gram_single;
    DeviceBuffer<double> cholesky;
    DeviceBuffer<double> U_then_R;
    DeviceBuffer<float> getrf_work;
    DeviceBuffer<double> potrf_work;
    DeviceBuffer<int> pivots;
    DeviceBuffer<int> info;
    DeviceBuffer<int> status;
    int getrf_lwork = 0;
    int potrf_lwork = 0;
};

void mpLUCQR_preconditioner(CudaContext& context,
                             const double* X,
                             int m,
                             int n,
                             MpLUCQRWorkspace& workspace,
                             int sweep) {
#ifndef GETTIME
    (void)sweep;
#endif
    const std::size_t mn = checked_matrix_size(m, n, "mpLUCQR input");
    const std::size_t nn = checked_matrix_size(n, n, "mpLUCQR square work");
    CUDA_CHECK(cudaMemsetAsync(workspace.status.get(),
                               0,
                               sizeof(int),
                               context.stream.get()));

#ifdef GETTIME
    context.timer.start(context.stream.get());
#endif

    cast_double_to_float(context, X, workspace.packed_lu.get(), mn);

    CUSOLVER_CHECK(cusolverDnSgetrf(context.solver.get(),
                                    m,
                                    n,
                                    workspace.packed_lu.get(),
                                    m,
                                    workspace.getrf_work.get(),
                                    workspace.pivots.get(),
                                    workspace.info.get()));
    record_cusolver_info(context,
                         workspace.info.get(),
                         workspace.status.get(),
                         1000);

    form_l_in_place_and_extract_u_double_kernel<<<kernel_blocks(nn),
                                                   256,
                                                   0,
                                                   context.stream.get()>>>(
        workspace.packed_lu.get(), workspace.U_then_R.get(), m, n);
    CUDA_CHECK(cudaGetLastError());

#ifdef GETTIME
    mpqr::output::timing("mpLUCQR", sweep,
                         "step 1 (FP64->FP32 + LU + form L in-place + extract FP64 U)",
                         context.timer.stop(context.stream.get()));
    context.timer.start(context.stream.get());
#endif

    const float alpha_single = 1.0f;
    const float beta_single = 0.0f;
    CUBLAS_CHECK(cublasSgemm(context.blas.get(),
                             CUBLAS_OP_T,
                             CUBLAS_OP_N,
                             n,
                             n,
                             m,
                             &alpha_single,
                             workspace.packed_lu.get(),
                             m,
                             workspace.packed_lu.get(),
                             m,
                             &beta_single,
                             workspace.gram_single.get(),
                             n));

#ifdef GETTIME
    mpqr::output::timing("mpLUCQR", sweep,
                         "step 2 (FP32 GEMM L^T L)",
                         context.timer.stop(context.stream.get()));
    context.timer.start(context.stream.get());
#endif

    convert_upper_triangle_float_to_double(context,
                                           workspace.gram_single.get(),
                                           workspace.cholesky.get(),
                                           n,
                                           0.0);

    CUSOLVER_CHECK(cusolverDnDpotrf(context.solver.get(),
                                    CUBLAS_FILL_MODE_UPPER,
                                    n,
                                    workspace.cholesky.get(),
                                    n,
                                    workspace.potrf_work.get(),
                                    workspace.potrf_lwork,
                                    workspace.info.get()));
    record_cusolver_info(context,
                         workspace.info.get(),
                         workspace.status.get(),
                         2000);

#ifdef GETTIME
    mpqr::output::timing("mpLUCQR", sweep,
                         "step 3 (FP32->FP64 + Cholesky)",
                         context.timer.stop(context.stream.get()));
    context.timer.start(context.stream.get());
#endif

    // cublasDtrmm supports B == C, so R overwrites the FP64 U buffer.
    const double one = 1.0;
    CUBLAS_CHECK(cublasDtrmm(context.blas.get(),
                             CUBLAS_SIDE_LEFT,
                             CUBLAS_FILL_MODE_UPPER,
                             CUBLAS_OP_N,
                             CUBLAS_DIAG_NON_UNIT,
                             n,
                             n,
                             &one,
                             workspace.cholesky.get(),
                             n,
                             workspace.U_then_R.get(),
                             n,
                             workspace.U_then_R.get(),
                             n));

#ifdef GETTIME
    mpqr::output::timing("mpLUCQR", sweep,
                         "step 4 (FP64 R = S*U)",
                         context.timer.stop(context.stream.get()));
#endif
}

} // namespace

AlgorithmHistory run_mpLUCQR(
    CudaContext& context,
    const double* A_device,
    int m,
    int n,
    int max_sweeps,
    double initial_condition,
    ConditionNumberWorkspace& condition_workspace,
    FactorizationCheckWorkspace& check_workspace) {
    const std::size_t mn = checked_matrix_size(m, n, "mpLUCQR input matrix");
    AlgorithmHistory history{
        std::vector<double>(static_cast<std::size_t>(max_sweeps) + 1,
                            initial_condition),
        std::vector<double>(static_cast<std::size_t>(max_sweeps) + 1, 0.0)};

    MpLUCQRWorkspace workspace(context, m, n);
    CUDA_CHECK(cudaMemcpyAsync(workspace.X.get(),
                               A_device,
                               mn * sizeof(double),
                               cudaMemcpyDeviceToDevice,
                               context.stream.get()));
    reset_accumulated_r(context, check_workspace, n);

    for (int sweep = 1; sweep <= max_sweeps; ++sweep) {
        mpLUCQR_preconditioner(context,
                                workspace.X.get(),
                                m,
                                n,
                                workspace,
                                sweep);
        right_divide_upper_triangular(context,
                                      workspace.X.get(),
                                      workspace.U_then_R.get(),
                                      m,
                                      n,
                                      n,
                                      "mpLUCQR",
                                      sweep);
        accumulate_upper_triangular_r(context,
                                      workspace.U_then_R.get(),
                                      n,
                                      n,
                                      check_workspace,
                                      "mpLUCQR",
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
                                                "mpLUCQR",
                                                sweep);
        history.condition_number[static_cast<std::size_t>(sweep)] =
            condition_number_2norm(context,
                                   workspace.X.get(),
                                   m,
                                   n,
                                   condition_workspace,
                                   workspace.status.get(),
                                   "mpLUCQR",
                                   sweep);
    }

    return history;
}

} // namespace detail
} // namespace mpqr
