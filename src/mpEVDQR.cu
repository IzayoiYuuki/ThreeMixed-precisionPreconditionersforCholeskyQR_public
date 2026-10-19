#include "utils.hpp"

namespace mpqr {
namespace detail {
namespace {

__global__ void convert_lower_triangle_float_to_double_kernel(
    const float* source,
    double* destination,
    int n) {
    const std::size_t count = static_cast<std::size_t>(n) * n;
    for (std::size_t index =
             static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const int row = static_cast<int>(index % static_cast<std::size_t>(n));
        const int col = static_cast<int>(index / static_cast<std::size_t>(n));
        destination[index] =
            row >= col ? static_cast<double>(source[index]) : 0.0;
    }
}

__global__ void prepare_absolute_eigenvalue_scalings_kernel(
    const double* eigenvalues,
    double* sqrt_absolute_eigenvalues,
    double* inverse_sqrt_absolute_eigenvalues,
    int* status,
    int n) {
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < n;
         index += blockDim.x * gridDim.x) {
        const double root = sqrt(fabs(eigenvalues[index]));
        sqrt_absolute_eigenvalues[index] = root;

        if (root > 0.0 && isfinite(root)) {
            inverse_sqrt_absolute_eigenvalues[index] = 1.0 / root;
        } else {
            inverse_sqrt_absolute_eigenvalues[index] = NAN;
            atomicCAS(status, 0, 2000 + index + 1);
        }
    }
}

__global__ void scale_matrix_columns_kernel(
    double* matrix,
    const double* diagonal,
    int rows,
    int columns) {
    const std::size_t count =
        static_cast<std::size_t>(rows) * columns;
    for (std::size_t index =
             static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const int column =
            static_cast<int>(index / static_cast<std::size_t>(rows));
        matrix[index] *= diagonal[column];
    }
}

__global__ void scale_matrix_rows_kernel(
    double* matrix,
    const double* diagonal,
    int n) {
    const std::size_t count = static_cast<std::size_t>(n) * n;
    for (std::size_t index =
             static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
        const int row = static_cast<int>(index % static_cast<std::size_t>(n));
        matrix[index] *= diagonal[row];
    }
}

struct MpEVDQRWorkspace {
    MpEVDQRWorkspace(CudaContext& context, int m, int n)
        : X(checked_matrix_size(m, n, "mpEVDQR X")),
          X_temporary(
              checked_matrix_size(m, n, "mpEVDQR X temporary")),
          X_single(checked_matrix_size(m, n, "mpEVDQR single X")),
          gram_single(checked_matrix_size(n, n, "mpEVDQR Gram")),
          eigenvectors(
              checked_matrix_size(n, n, "mpEVDQR eigenvectors")),
          eigenvalues(static_cast<std::size_t>(n)),
          sqrt_absolute_eigenvalues(static_cast<std::size_t>(n)),
          inverse_sqrt_absolute_eigenvalues(static_cast<std::size_t>(n)),
          info(1),
          status(1) {
        CUSOLVER_CHECK(cusolverDnDsyevd_bufferSize(
            context.solver.get(),
            CUSOLVER_EIG_MODE_VECTOR,
            CUBLAS_FILL_MODE_LOWER,
            n,
            eigenvectors.get(),
            n,
            eigenvalues.get(),
            &syevd_lwork));
        syevd_work.allocate(static_cast<std::size_t>(syevd_lwork));
    }

    DeviceBuffer<double> X;
    DeviceBuffer<double> X_temporary;
    DeviceBuffer<float> X_single;
    DeviceBuffer<float> gram_single;
    DeviceBuffer<double> eigenvectors;
    DeviceBuffer<double> eigenvalues;
    DeviceBuffer<double> sqrt_absolute_eigenvalues;
    DeviceBuffer<double> inverse_sqrt_absolute_eigenvalues;
    DeviceBuffer<double> syevd_work;
    DeviceBuffer<int> info;
    DeviceBuffer<int> status;
    int syevd_lwork = 0;
};

void mpEVDQR_preconditioner(CudaContext& context,
                            const double* X,
                            int m,
                            int n,
                            MpEVDQRWorkspace& workspace,
                            int sweep) {
#ifndef GETTIME
    (void)sweep;
#endif
    const std::size_t mn = checked_matrix_size(m, n, "mpEVDQR input");
    const std::size_t nn = checked_matrix_size(n, n, "mpEVDQR Gram");
    CUDA_CHECK(cudaMemsetAsync(workspace.status.get(),
                               0,
                               sizeof(int),
                               context.stream.get()));

#ifdef GETTIME
    context.timer.start(context.stream.get());
#endif

    cast_double_to_float(context, X, workspace.X_single.get(), mn);

    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasSgemm(context.blas.get(),
                             CUBLAS_OP_T,
                             CUBLAS_OP_N,
                             n,
                             n,
                             m,
                             &alpha,
                             workspace.X_single.get(),
                             m,
                             workspace.X_single.get(),
                             m,
                             &beta,
                             workspace.gram_single.get(),
                             n));

#ifdef GETTIME
    mpqr::output::timing("mpEVDQR", sweep,
                         "step 1 (FP64->FP32 + FP32 GEMM X^T X)",
                         context.timer.stop(context.stream.get()));
    context.timer.start(context.stream.get());
#endif

    convert_lower_triangle_float_to_double_kernel<<<
        kernel_blocks(nn), 256, 0, context.stream.get()>>>(
        workspace.gram_single.get(), workspace.eigenvectors.get(), n);
    CUDA_CHECK(cudaGetLastError());

    CUSOLVER_CHECK(cusolverDnDsyevd(context.solver.get(),
                                    CUSOLVER_EIG_MODE_VECTOR,
                                    CUBLAS_FILL_MODE_LOWER,
                                    n,
                                    workspace.eigenvectors.get(),
                                    n,
                                    workspace.eigenvalues.get(),
                                    workspace.syevd_work.get(),
                                    workspace.syevd_lwork,
                                    workspace.info.get()));
    record_cusolver_info(context,
                         workspace.info.get(),
                         workspace.status.get(),
                         1000);

    prepare_absolute_eigenvalue_scalings_kernel<<<
        kernel_blocks(static_cast<std::size_t>(n)),
        256,
        0,
        context.stream.get()>>>(
        workspace.eigenvalues.get(),
        workspace.sqrt_absolute_eigenvalues.get(),
        workspace.inverse_sqrt_absolute_eigenvalues.get(),
        workspace.status.get(),
        n);
    CUDA_CHECK(cudaGetLastError());

#ifdef GETTIME
    mpqr::output::timing("mpEVDQR", sweep,
                         "step 2 (FP64 symmetric eigendecomposition + sqrt(abs(D)))",
                         context.timer.stop(context.stream.get()));
#endif
}

void right_divide_mpEVDQR(CudaContext& context,
                          const double* X,
                          double* result,
                          int m,
                          int n,
                          const MpEVDQRWorkspace& workspace,
                          int sweep) {
#ifndef GETTIME
    (void)sweep;
#endif
#ifdef GETTIME
    context.timer.start(context.stream.get());
#endif

    // Rtilde = diag(sqrt(abs(D)))*V^T, hence
    // X/Rtilde = X*V*diag(1/sqrt(abs(D))).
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
                             workspace.eigenvectors.get(),
                             n,
                             &zero,
                             result,
                             m));

    const std::size_t mn =
        checked_matrix_size(m, n, "mpEVDQR right division");
    scale_matrix_columns_kernel<<<kernel_blocks(mn),
                                  256,
                                  0,
                                  context.stream.get()>>>(
        result,
        workspace.inverse_sqrt_absolute_eigenvalues.get(),
        m,
        n);
    CUDA_CHECK(cudaGetLastError());

#ifdef GETTIME
    mpqr::output::timing("mpEVDQR", sweep,
                         "X = X/Rtilde",
                         context.timer.stop(context.stream.get()));
#endif
}

void accumulate_mpEVDQR_r(CudaContext& context,
                          const MpEVDQRWorkspace& workspace,
                          int n,
                          FactorizationCheckWorkspace& check_workspace,
                          int sweep) {
#ifndef GETTIME
    (void)sweep;
#endif
#ifdef GETTIME
    context.timer.start(context.stream.get());
#endif

    // R_acc <- Rtilde*R_acc with
    // Rtilde = diag(sqrt(abs(D)))*V^T.
    const double one = 1.0;
    const double zero = 0.0;
    CUBLAS_CHECK(cublasDgemm(context.blas.get(),
                             CUBLAS_OP_T,
                             CUBLAS_OP_N,
                             n,
                             n,
                             n,
                             &one,
                             workspace.eigenvectors.get(),
                             n,
                             check_workspace.current_r(),
                             n,
                             &zero,
                             check_workspace.next_r(),
                             n));

    const std::size_t nn =
        checked_matrix_size(n, n, "mpEVDQR accumulated R");
    scale_matrix_rows_kernel<<<kernel_blocks(nn),
                               256,
                               0,
                               context.stream.get()>>>(
        check_workspace.next_r(),
        workspace.sqrt_absolute_eigenvalues.get(),
        n);
    CUDA_CHECK(cudaGetLastError());
    check_workspace.swap_r_buffers();

#ifdef GETTIME
    mpqr::output::timing("mpEVDQR", sweep,
                         "R = Rtilde*R (apply V^T and sqrt(abs(D)))",
                         context.timer.stop(context.stream.get()));
#endif
}

} // namespace

AlgorithmHistory run_mpEVDQR(
    CudaContext& context,
    const double* A_device,
    int m,
    int n,
    int max_sweeps,
    double initial_condition,
    ConditionNumberWorkspace& condition_workspace,
    FactorizationCheckWorkspace& check_workspace) {
    const std::size_t mn =
        checked_matrix_size(m, n, "mpEVDQR input matrix");
    AlgorithmHistory history{
        std::vector<double>(static_cast<std::size_t>(max_sweeps) + 1,
                            initial_condition),
        std::vector<double>(static_cast<std::size_t>(max_sweeps) + 1, 0.0)};

    MpEVDQRWorkspace workspace(context, m, n);
    CUDA_CHECK(cudaMemcpyAsync(workspace.X.get(),
                               A_device,
                               mn * sizeof(double),
                               cudaMemcpyDeviceToDevice,
                               context.stream.get()));
    reset_accumulated_r(context, check_workspace, n);

    double* X = workspace.X.get();
    double* X_temporary = workspace.X_temporary.get();
    for (int sweep = 1; sweep <= max_sweeps; ++sweep) {
        mpEVDQR_preconditioner(context, X, m, n, workspace, sweep);
        right_divide_mpEVDQR(context,
                             X,
                             X_temporary,
                             m,
                             n,
                             workspace,
                             sweep);
        std::swap(X, X_temporary);

        accumulate_mpEVDQR_r(context,
                             workspace,
                             n,
                             check_workspace,
                             sweep);
        history.reconstruction_residual[static_cast<std::size_t>(sweep)] =
            relative_reconstruction_error_2norm(context,
                                                X,
                                                A_device,
                                                m,
                                                n,
                                                condition_workspace,
                                                check_workspace,
                                                workspace.status.get(),
                                                "mpEVDQR",
                                                sweep);
        history.condition_number[static_cast<std::size_t>(sweep)] =
            condition_number_2norm(context,
                                   X,
                                   m,
                                   n,
                                   condition_workspace,
                                   workspace.status.get(),
                                   "mpEVDQR",
                                   sweep);
    }

    return history;
}

} // namespace detail
} // namespace mpqr
